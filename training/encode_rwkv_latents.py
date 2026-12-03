"""Offline 3D-VAE + UMT5 latent pre-encoder consuming `rwkv_datalake/manifest.jsonl`.

Pre-encodes QC-passed video clips into cached `.pt` shards containing:
    - `latent`: normalized Wan 2.2 3D-VAE latent [C, T_lat, H_lat, W_lat] (BF16)
    - `first_frame_latent`: normalized I2V conditioning latent [C, 1, H_lat, W_lat] (BF16)
    - `prompt_embeds`: UMT5 text embeddings [L_txt, D_txt] (BF16)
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


def load_manifest_rows(manifest_path: Path | str) -> List[Dict[str, Any]]:
    """Parse either `rwkv_datalake/manifest.jsonl` or `wan22_dataset/train.jsonl`."""
    rows: List[Dict[str, Any]] = []
    for line in Path(manifest_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        clip = rec.get("clip_path") or rec.get("video")
        if clip:
            rows.append(
                {
                    "shot_id": rec.get("shot_id") or Path(clip).stem,
                    "clip_path": clip,
                    "prompt": rec.get("prompt", ""),
                    "fps": int(rec.get("fps", 24)),
                    "qc_score": float(rec.get("qc_score", 1.0)),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-encode RWKV DataLake clips with frozen Wan 2.2 3D-VAE + UMT5")
    parser.add_argument("--model-id", default=str(Path.home() / "cinema-models" / "wan2.2-i2v-a14b"))
    parser.add_argument("--manifest", required=True, help="Path to rwkv_datalake/manifest.jsonl or train.jsonl")
    parser.add_argument("--output-dir", required=True, help="Directory to write cached .pt latent shards")
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--max-frames", type=int, default=49)
    parser.add_argument("--init-from-config", action="store_true")
    args = parser.parse_args()

    import imageio.v3 as iio
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    from workers.model_loader import load_wan22_i2v_pipeline
    from workers.video_backends.base import snap_4k_plus_1_frames

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    rows = load_manifest_rows(args.manifest)
    if not rows:
        raise RuntimeError(f"No clips found in {args.manifest}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_frames = snap_4k_plus_1_frames(args.max_frames, min_frames=17, max_frames=args.max_frames)

    pipe = load_wan22_i2v_pipeline(
        str(Path(args.model_id).expanduser()),
        device=device,
        dtype=dtype,
        init_from_config=args.init_from_config,
    )
    vae = pipe.vae.to(device=device, dtype=torch.float32).eval()
    text_encoder = pipe.text_encoder.to(device=device, dtype=dtype).eval()
    tokenizer = pipe.tokenizer
    del pipe.transformer
    if hasattr(pipe, "transformer_2"):
        del pipe.transformer_2
    torch.cuda.empty_cache()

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

    with torch.inference_mode():
        for idx, row in enumerate(my_rows):
            clip_p = Path(row["clip_path"])
            if not clip_p.exists():
                continue
            frames = iio.imread(str(clip_p))
            frames = frames[:target_frames]
            if len(frames) < target_frames and len(frames) > 0:
                pad = np.repeat(frames[-1:], target_frames - len(frames), axis=0)
                frames = np.concatenate([frames, pad], axis=0)

            arr = torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            arr = F.interpolate(arr, size=(args.height, args.width), mode="bilinear", align_corners=False)
            vid = arr.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=torch.float32)

            lat = vae.encode(vid).latent_dist.sample()
            first_lat = vae.encode(vid[:, :, :1, :, :]).latent_dist.sample()
            if mean_t is not None and std_t is not None:
                lat = (lat - mean_t) / std_t
                first_lat = (first_lat - mean_t) / std_t

            tok = tokenizer(
                row["prompt"],
                padding="max_length",
                max_length=512,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            emb = text_encoder(tok.input_ids, tok.attention_mask)[0]

            shard_path = out_dir / f"r{rank:02d}_{idx:05d}_{row['shot_id']}.pt"
            torch.save(
                {
                    "latent": lat.squeeze(0).to(dtype=dtype).cpu(),
                    "first_frame_latent": first_lat.squeeze(0).to(dtype=dtype).cpu(),
                    "prompt_embeds": emb.squeeze(0).to(dtype=dtype).cpu(),
                    "meta": {
                        "shot_id": row["shot_id"],
                        "prompt": row["prompt"],
                        "width": args.width,
                        "height": args.height,
                        "num_frames": target_frames,
                    },
                },
                str(shard_path),
            )
            shard_records.append(
                {
                    "shot_id": row["shot_id"],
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
