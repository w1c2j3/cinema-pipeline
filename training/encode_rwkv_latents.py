"""Offline 3D-VAE + UMT5 (+ optional CLIP Vision) latent pre-encoder consuming `rwkv_datalake/manifest.jsonl`.

Pre-encodes QC-passed video clips into cached `.pt` shards containing:
    - `latent`: normalized Wan 2.2 3D-VAE video latent [C, T_lat, H_lat, W_lat] (BF16)
    - `cond_latent`: exact Diffusers Wan I2V 3D-VAE condition latent of `[first_frame_rgb, zeros...]`
      [C, T_lat, H_lat, W_lat] (BF16) — eliminates train/inference I2V conditioning mismatch!
    - `first_frame_latent`: normalized single-frame latent [C, 1, H_lat, W_lat] (BF16, for TI2V-5B)
    - `prompt_embeds`: UMT5 text embeddings [L_txt, D_txt] (BF16)
    - `image_embeds`: optional CLIP Vision first-frame embeddings if pipeline has `image_encoder`
    - `meta`: shot_id, prompt, resolution, num_frames

Supports single-GPU or multi-GPU `torchrun` execution on both CUDA (4x RTX PRO 6000)
and ROCm (4x MI250 8x64GB GCD BF16).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


_DEFAULT_VIDEO_NEG = (
    "blinding light, flashing, exposure flicker, lens flare, glowing particles, sparks, "
    "morphing, distorted face, static frozen image, slideshow, watermark, blurry"
)


def load_manifest_rows(manifest_path: Path | str) -> List[Dict[str, Any]]:
    """Parse either `rwkv_datalake/manifest.jsonl` or `wan22_dataset/train.jsonl`."""
    rows: List[Dict[str, Any]] = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("qc_passed") is False:
            continue
        clip = rec.get("clip_path") or rec.get("video")
        if clip:
            vid_prompt = rec.get("video_prompt") or rec.get("motion_prompt") or rec.get("prompt", "")
            vid_neg = rec.get("video_negative_prompt") or _DEFAULT_VIDEO_NEG
            rows.append(
                {
                    "shot_id": rec.get("shot_id") or Path(clip).stem,
                    "clip_path": clip,
                    "prompt": vid_prompt,
                    "negative_prompt": vid_neg,
                    "fps": int(rec.get("fps", 24)),
                    "qc_score": float(rec.get("qc_score", 1.0)),
                }
            )
    return rows


def extract_causal_prefix_frames(
    all_frames: List[Any],
    start_frame: int,
    max_prefix_frames: int = 17,
) -> tuple[Optional[Any], Optional[tuple[int, int]]]:
    """Extract a strictly causal `(4k + 1)`-frame history window ending at `start_frame` (inclusive).

    Allows at most the single shared anchor frame at `start_frame` and asserts that no
    frame strictly after `start_frame` can ever leak into the prefix state.
    """
    if start_frame <= 0 or not all_frames:
        return None, None
    prefix_end = min(int(start_frame), len(all_frames) - 1)
    avail = prefix_end + 1
    if avail < 5:
        return None, None
    cap = min(int(max_prefix_frames), avail)
    prefix_len = ((cap - 1) // 4) * 4 + 1
    if prefix_len < 5:
        return None, None
    prefix_start = prefix_end - prefix_len + 1
    assert prefix_end <= start_frame, (
        f"Causal prefix leakage detected: prefix_end={prefix_end} > start_frame={start_frame}"
    )
    try:
        import numpy as np  # type: ignore

        prefix_arr = np.stack(all_frames[prefix_start : prefix_end + 1], axis=0)
    except ImportError:
        prefix_arr = list(all_frames[prefix_start : prefix_end + 1])
    return prefix_arr, (prefix_start, prefix_end)


def _read_video_frames_and_windows(
    clip_path: Path,
    window_frames: int,
    stride_frames: int = 0,
    max_windows: int = 8,
) -> tuple[List[Any], List[tuple[int, Any]]]:
    """Stream full bounded frame list and one or multiple `window_frames` windows across the clip."""
    import imageio.v3 as iio
    import numpy as np

    max_read = window_frames if stride_frames <= 0 else (window_frames + stride_frames * max(1, max_windows))
    frames_list = []
    try:
        for frame in iio.imiter(str(clip_path)):
            frames_list.append(np.asarray(frame)[..., :3])
            if len(frames_list) >= max_read:
                break
    except Exception:
        raw = iio.imread(str(clip_path))
        arr = np.asarray(raw)
        if arr.ndim == 3:
            arr = arr[None, ...]
        frames_list = [arr[i, ..., :3] for i in range(min(len(arr), max_read))]

    if not frames_list:
        return [], []
    total = len(frames_list)
    if total <= window_frames or stride_frames <= 0:
        padded = list(frames_list[:window_frames])
        if len(padded) < window_frames:
            padded.extend([padded[-1]] * (window_frames - len(padded)))
        return frames_list, [(0, np.stack(padded, axis=0))]

    windows = []
    starts = list(range(0, max(1, total - window_frames + 1), stride_frames))
    if starts[-1] + window_frames < total and len(starts) < max_windows:
        starts.append(max(0, total - window_frames))
    for s_idx in starts[:max_windows]:
        chunk = list(frames_list[s_idx : s_idx + window_frames])
        if len(chunk) < window_frames:
            chunk.extend([chunk[-1]] * (window_frames - len(chunk)))
        windows.append((s_idx, np.stack(chunk, axis=0)))
    return frames_list, windows


def _read_video_windows(clip_path: Path, window_frames: int, stride_frames: int = 0, max_windows: int = 8):
    """Stream one or multiple `window_frames` windows across the full clip so active motion is fully covered."""
    _, windows = _read_video_frames_and_windows(
        clip_path=clip_path,
        window_frames=window_frames,
        stride_frames=stride_frames,
        max_windows=max_windows,
    )
    return windows


def _read_bounded_frames(clip_path: Path, max_frames: int):
    """Backward-compatible single-window frame reader for LoRA trainers."""
    wins = _read_video_windows(clip_path, window_frames=max_frames, stride_frames=0, max_windows=1)
    return wins[0][1] if wins else None


def clean_wan_prompt_text(text: str) -> str:
    """Match Diffusers `pipeline_wan_i2v.prompt_clean` whitespace & HTML unescaping."""
    import html
    import re

    out = str(text or "")
    try:
        import ftfy  # type: ignore

        out = ftfy.fix_text(out)
    except Exception:
        pass
    out = html.unescape(html.unescape(out))
    return re.sub(r"\s+", " ", out).strip()


def encode_wan_t5_prompt(
    text_encoder: Any,
    tokenizer: Any,
    prompt: str,
    device: Any,
    dtype: Any,
    max_length: int = 512,
) -> Any:
    """Encode UMT5 prompt AND zero out `<pad>` positions matching `WanImageToVideoPipeline._get_t5_prompt_embeds`.

    Crucial invariant: `WanTransformerBlock.attn2` receives `attention_mask=None` and relies strictly on
    `<pad>` positions being `0.0`! Leaving non-zero UMT5 pad vectors shifts cross-attention by >1.0 MSE on short prompts.
    """
    cleaned = clean_wan_prompt_text(prompt)
    tok = tokenizer(
        [cleaned],
        padding="max_length",
        max_length=max_length,
        truncation=True,
        add_special_tokens=True,
        return_attention_mask=True,
        return_tensors="pt",
    )
    input_ids = tok.input_ids.to(device)
    mask = tok.attention_mask.to(device)
    hidden = text_encoder(input_ids, mask)[0].to(device=device, dtype=dtype)
    # Zero out all padded positions after `seq_len = mask.gt(0).sum()` exactly like Diffusers!
    hidden = hidden * mask.gt(0).unsqueeze(-1).to(dtype=dtype)
    return hidden


def _resize_preserve_aspect_center_crop(frames_tchw, target_h: int, target_w: int):
    """Resize preserving aspect ratio + center crop so characters/props are never geometrically squashed."""
    import torch.nn.functional as F

    _, _, src_h, src_w = frames_tchw.shape
    if src_h == target_h and src_w == target_w:
        return frames_tchw
    scale = max(target_h / max(1, src_h), target_w / max(1, src_w))
    new_h = max(target_h, int(round(src_h * scale)))
    new_w = max(target_w, int(round(src_w * scale)))
    resized = F.interpolate(frames_tchw, size=(new_h, new_w), mode="bilinear", align_corners=False)
    top = max(0, (new_h - target_h) // 2)
    left = max(0, (new_w - target_w) // 2)
    return resized[:, :, top : top + target_h, left : left + target_w]


def encode_video_i2v_latents(vae: Any, vid_bcthw: Any, mean_t: Any, std_t: Any):
    """Encode `(latent, cond_latent, first_frame_latent)` matching Diffusers WanImageToVideoPipeline."""
    import torch

    lat = vae.encode(vid_bcthw).latent_dist.mode()
    # Full 3D-VAE conditioning video: [first_frame_rgb, zeros_{T-1}]
    vid_cond = torch.cat([vid_bcthw[:, :, :1, :, :], torch.zeros_like(vid_bcthw[:, :, 1:, :, :])], dim=2)
    cond_lat = vae.encode(vid_cond).latent_dist.mode()
    first_lat = vae.encode(vid_bcthw[:, :, :1, :, :]).latent_dist.mode()

    if mean_t is not None and std_t is not None:
        lat = (lat - mean_t) / std_t
        cond_lat = (cond_lat - mean_t) / std_t
        first_lat = (first_lat - mean_t) / std_t
    return lat, cond_lat, first_lat


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-encode RWKV DataLake clips with frozen Wan 2.2 3D-VAE + UMT5")
    parser.add_argument("--model-id", default=str(Path.home() / "cinema-models" / "wan2.2-i2v-a14b"))
    parser.add_argument("--manifest", required=True, help="Path to rwkv_datalake/manifest.jsonl or train.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory to write cached .pt latent shards")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-frames", type=int, default=49)
    parser.add_argument("--stride-frames", type=int, default=0, help="If >0, slice sliding windows across full clip")
    parser.add_argument("--max-windows-per-clip", type=int, default=6)
    parser.add_argument("--tag", default="", help="Optional suffix tag for shard filenames (e.g. '480p' or '720p')")
    parser.add_argument("--append-manifest", action="store_true", help="Append shards to existing latents_manifest.jsonl")
    parser.add_argument("--min-qc-score", type=float, default=0.70)
    parser.add_argument("--init-from-config", action="store_true")
    args = parser.parse_args()

    from PIL import Image
    import torch
    import torch.distributed as dist

    from workers.model_loader import load_wan22_encoders_only
    from workers.video_backends.base import snap_4k_plus_1_frames

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    rows = [r for r in load_manifest_rows(args.manifest) if r["qc_score"] >= args.min_qc_score]
    if not rows:
        raise RuntimeError(f"No QC-eligible clips found in {args.manifest}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_frames = snap_4k_plus_1_frames(args.max_frames, min_frames=17, max_frames=args.max_frames)

    enc_bundle = None
    if world_size > 1 and dist.is_initialized():
        import gc

        for load_r in range(world_size):
            if rank == load_r:
                enc_bundle = load_wan22_encoders_only(
                    str(Path(args.model_id).expanduser()),
                    device=device,
                    dtype=dtype,
                    init_from_config=args.init_from_config,
                )
                gc.collect()
            dist.barrier()
    else:
        enc_bundle = load_wan22_encoders_only(
            str(Path(args.model_id).expanduser()),
            device=device,
            dtype=dtype,
            init_from_config=args.init_from_config,
        )
    assert enc_bundle is not None
    vae = enc_bundle["vae"]
    text_encoder = enc_bundle["text_encoder"]
    tokenizer = enc_bundle["tokenizer"]
    image_encoder = enc_bundle["image_encoder"]
    image_processor = enc_bundle["image_processor"]

    latents_mean = getattr(vae.config, "latents_mean", None)
    latents_std = getattr(vae.config, "latents_std", None)
    mean_t = (
        torch.tensor(latents_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        if latents_mean is not None
        else None
    )
    std_t = (
        torch.tensor(latents_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        if latents_std is not None
        else None
    )

    my_rows = rows[rank::world_size]
    shard_records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    neg_cache: Dict[str, Any] = {}
    tag_suf = f"_{args.tag.strip()}" if args.tag.strip() else ""

    with torch.inference_mode():
        for idx, row in enumerate(my_rows):
            clip_p = Path(row["clip_path"])
            if not clip_p.exists():
                continue
            all_frames, windows = _read_video_frames_and_windows(
                clip_p,
                window_frames=target_frames,
                stride_frames=args.stride_frames,
                max_windows=args.max_windows_per_clip,
            )
            if not windows:
                continue

            emb_cpu = (
                encode_wan_t5_prompt(text_encoder, tokenizer, row["prompt"], device=device, dtype=dtype)
                .squeeze(0)
                .cpu()
            )

            neg_text = row.get("negative_prompt") or _DEFAULT_VIDEO_NEG
            if neg_text not in neg_cache:
                neg_cache[neg_text] = (
                    encode_wan_t5_prompt(text_encoder, tokenizer, neg_text, device=device, dtype=dtype)
                    .squeeze(0)
                    .cpu()
                )
            neg_emb_cpu = neg_cache[neg_text]

            for w_idx, (start_frame, frames) in enumerate(windows):
                arr = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1.0
                arr = _resize_preserve_aspect_center_crop(arr, args.height, args.width)
                vid = arr.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=torch.float32)

                lat, cond_lat, first_lat = encode_video_i2v_latents(vae, vid, mean_t, std_t)

                # Extract strictly causal prefix ending at `start_frame` (never past `start_frame`!)
                prefix_arr, prefix_range = extract_causal_prefix_frames(
                    all_frames, start_frame=start_frame, max_prefix_frames=17
                )
                prefix_lat_cpu = None
                prefix_cond_cpu = None
                prefix_ff_cpu = None
                if prefix_arr is not None and prefix_range is not None:
                    assert prefix_range[1] <= start_frame
                    p_arr = torch.from_numpy(prefix_arr).permute(0, 3, 1, 2).float() / 127.5 - 1.0
                    p_arr = _resize_preserve_aspect_center_crop(p_arr, args.height, args.width)
                    p_vid = p_arr.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=torch.float32)
                    p_lat, p_cond, p_ff = encode_video_i2v_latents(vae, p_vid, mean_t, std_t)
                    prefix_lat_cpu = p_lat.squeeze(0).to(dtype=dtype).cpu()
                    prefix_cond_cpu = p_cond.squeeze(0).to(dtype=dtype).cpu()
                    prefix_ff_cpu = p_ff.squeeze(0).to(dtype=dtype).cpu()

                img_emb_cpu = None
                if image_encoder is not None and image_processor is not None:
                    first_rgb_u8 = ((arr[0].permute(1, 2, 0).clamp(-1.0, 1.0) + 1.0) * 127.5).to(torch.uint8).cpu().numpy()
                    pil_first = Image.fromarray(first_rgb_u8)
                    clip_in = image_processor(images=pil_first, return_tensors="pt").to(device=device, dtype=dtype)
                    clip_out = image_encoder(**clip_in, output_hidden_states=True)
                    img_feat = (
                        clip_out.hidden_states[-2]
                        if getattr(clip_out, "hidden_states", None)
                        else clip_out[0]
                    )
                    img_emb_cpu = img_feat.squeeze(0).to(dtype=dtype).cpu()

                prefix_t_lat = int(prefix_lat_cpu.shape[1]) if prefix_lat_cpu is not None else 0
                shard_payload: Dict[str, Any] = {
                    "latent": lat.squeeze(0).to(dtype=dtype).cpu(),
                    "cond_latent": cond_lat.squeeze(0).to(dtype=dtype).cpu(),
                    "first_frame_latent": first_lat.squeeze(0).to(dtype=dtype).cpu(),
                    "prompt_embeds": emb_cpu,
                    "neg_prompt_embeds": neg_emb_cpu,
                    "meta": {
                        "shot_id": row["shot_id"],
                        "window_index": w_idx,
                        "start_frame": start_frame,
                        "prefix_frame_range": list(prefix_range) if prefix_range is not None else None,
                        "prefix_latent_frames": prefix_t_lat,
                        "prompt": row["prompt"],
                        "width": args.width,
                        "height": args.height,
                        "num_frames": target_frames,
                    },
                }
                if prefix_lat_cpu is not None and prefix_cond_cpu is not None and prefix_ff_cpu is not None:
                    shard_payload["prefix_latent"] = prefix_lat_cpu
                    shard_payload["prefix_cond_latent"] = prefix_cond_cpu
                    shard_payload["prefix_first_frame_latent"] = prefix_ff_cpu
                if img_emb_cpu is not None:
                    shard_payload["image_embeds"] = img_emb_cpu

                shard_path = out_dir / f"r{rank:02d}_{idx:05d}_w{w_idx:02d}_{row['shot_id']}{tag_suf}.pt"
                torch.save(shard_payload, str(shard_path))
                shard_records.append(
                    {
                        "shot_id": row["shot_id"],
                        "window_index": w_idx,
                        "start_frame": start_frame,
                        "prefix_frame_range": list(prefix_range) if prefix_range is not None else None,
                        "prefix_latent_frames": prefix_t_lat,
                        "has_prefix_state": "prefix_latent" in shard_payload,
                        "shard_path": str(shard_path.resolve()),
                        "width": args.width,
                        "height": args.height,
                        "num_frames": target_frames,
                    }
                )

    rank_manifest = out_dir / f".shards_rank_{rank}.jsonl"
    rank_manifest.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in shard_records) + ("\n" if shard_records else ""),
        encoding="utf-8",
    )

    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    if rank == 0:
        all_lines: List[str] = []
        for r in range(world_size):
            p = out_dir / f".shards_rank_{r}.jsonl"
            if p.exists():
                all_lines.extend(l for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
                p.unlink(missing_ok=True)
        final_manifest = out_dir / "latents_manifest.jsonl"
        if args.append_manifest and final_manifest.exists():
            prev_lines = [l for l in final_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
            all_lines = prev_lines + all_lines
        final_manifest.write_text("\n".join(all_lines) + ("\n" if all_lines else ""), encoding="utf-8")
        print(
            json.dumps(
                {
                    "encoded_shards": len(all_lines),
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "latents_manifest": str(final_manifest),
                },
                indent=2,
            )
        )

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
