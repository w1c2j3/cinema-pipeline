"""Multi-GPU DDP BF16 Wan 2.2 LoRA Trainer (supports 16ch TI2V-5B and 36ch Dual-Expert MoE I2V-A14B)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-GPU DDP BF16 Wan 2.2 Video LoRA Trainer")
    parser.add_argument("--model-id", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-lora", required=True)
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--expert", default="low_noise", choices=["low_noise", "high_noise", "unified"])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=33)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.nn.parallel import DistributedDataParallel as DDP

    from models.rwkv_video.wan_surgery import prepare_wan_conditioning_step
    from training.encode_rwkv_latents import (
        _read_bounded_frames,
        _resize_preserve_aspect_center_crop,
        encode_video_i2v_latents,
    )
    from training.train_rwkv_video_fusion import sample_flow_shifted_sigmas
    from workers.model_loader import (
        inspect_wan22_pipeline_metadata,
        load_wan22_encoders_only,
        load_wan22_single_expert,
    )
    from workers.video_backends.base import snap_4k_plus_1_frames

    is_rocm = getattr(torch.version, "hip", None) is not None
    if not is_rocm:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
    torch.set_float32_matmul_precision("high")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    rows = [
        json.loads(l)
        for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if not rows:
        raise RuntimeError(f"No training clips found in {args.train_jsonl}")

    model_id = str(Path(args.model_id).expanduser())
    meta = inspect_wan22_pipeline_metadata(model_id)
    target_frames = snap_4k_plus_1_frames(args.max_frames, min_frames=17, max_frames=args.max_frames)

    # Step 1: Load ONLY encoders (~12 GB) to pre-encode training clips, then release completely
    enc = load_wan22_encoders_only(model_id, device=device, dtype=dtype, init_from_config=args.init_from_config)
    vae = enc["vae"]
    text_encoder = enc["text_encoder"]
    tokenizer = enc["tokenizer"]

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

    cached: List[Tuple[Any, Any, Any, Any]] = []
    with torch.inference_mode():
        for r in rows[:16]:
            vid_p = Path(r.get("video") or r.get("clip_path", ""))
            if not vid_p.exists():
                continue
            frames = _read_bounded_frames(vid_p, target_frames)
            if frames is None:
                continue
            arr = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            arr = _resize_preserve_aspect_center_crop(arr, args.height, args.width)
            vid = arr.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=torch.float32)
            lat, cond_lat, first_lat = encode_video_i2v_latents(vae, vid, mean_t, std_t)

            tok = tokenizer(
                r.get("prompt", ""),
                padding="max_length",
                max_length=512,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            emb = text_encoder(tok.input_ids, tok.attention_mask)[0]
            cached.append(
                (
                    lat.squeeze(0).to(dtype=dtype).cpu(),
                    cond_lat.squeeze(0).to(dtype=dtype).cpu(),
                    first_lat.squeeze(0).to(dtype=dtype).cpu(),
                    emb.squeeze(0).to(dtype=dtype).cpu(),
                )
            )

    del vae, text_encoder, tokenizer, enc
    torch.cuda.empty_cache()
    if not cached:
        raise RuntimeError(f"No readable training video files found in {args.train_jsonl}")

    # Step 2: Load ONLY the target DiT expert (`transformer_2` for low_noise on A14B MoE, else `transformer`)
    target_subfolder = (
        "transformer_2"
        if (meta["has_dual_moe"] and args.expert == "low_noise")
        else "transformer"
    )
    transformer, _ = load_wan22_single_expert(
        model_id=model_id,
        target_expert=target_subfolder,
        device=device,
        dtype=dtype,
        init_from_config=args.init_from_config,
    )
    transformer.requires_grad_(False)
    if args.grad_checkpoint and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    dit_lora = get_peft_model(transformer, lora_cfg).to(device=device, dtype=dtype)

    model = DDP(dit_lora, device_ids=[local_rank]) if world_size > 1 else dit_lora
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2, fused=(not is_rocm))

    b_ratio = float(meta["boundary_ratio"])
    f_shift = float(meta["flow_shift"])
    expand_t = bool(meta["expand_timesteps"])
    if args.expert == "high_noise":
        s_min, s_max = (b_ratio, 0.995) if meta["has_dual_moe"] else (0.50, 0.995)
    elif args.expert == "low_noise":
        s_min, s_max = (0.02, b_ratio) if meta["has_dual_moe"] else (0.02, 0.50)
    else:
        s_min, s_max = (0.02, 0.995)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses: List[float] = []
    model.train()

    for step in range(args.steps):
        idx_list = [
            (step * args.batch_size * world_size + rank * args.batch_size + b) % len(cached)
            for b in range(args.batch_size)
        ]
        lat_b = torch.stack([cached[i][0] for i in idx_list]).to(device=device, dtype=dtype)
        cond_b = torch.stack([cached[i][1] for i in idx_list]).to(device=device, dtype=dtype)
        ff_b = torch.stack([cached[i][2] for i in idx_list]).to(device=device, dtype=dtype)
        emb_b = torch.stack([cached[i][3] for i in idx_list]).to(device=device, dtype=dtype)
        noise = torch.randn_like(lat_b)

        sigma = sample_flow_shifted_sigmas(len(idx_list), s_min, s_max, flow_shift=f_shift, device=device)
        t_val = (sigma * 1000.0).to(dtype=dtype)
        s_view = sigma.view(-1, 1, 1, 1, 1).to(dtype=dtype)
        noisy = (1.0 - s_view) * lat_b + s_view * noise
        target = noise - lat_b

        model_in, model_t, loss_t0 = prepare_wan_conditioning_step(
            transformer,
            noisy_latents=noisy,
            timestep=t_val,
            first_frame_latent=ff_b,
            cond_latent=cond_b,
            expand_timesteps=expand_t,
        )
        pred = model(
            hidden_states=model_in,
            timestep=model_t,
            encoder_hidden_states=emb_b,
            return_dict=False,
        )[0]
        loss = F.mse_loss(pred[:, :, loss_t0:].float(), target[:, :, loss_t0:].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    if rank == 0:
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file

        raw_peft = model.module if isinstance(model, DDP) else model
        sd = {
            f"{target_subfolder}.{k.removeprefix('base_model.model.')}": v.detach().cpu().to(torch.bfloat16)
            for k, v in get_peft_model_state_dict(raw_peft).items()
        }
        out_lora = Path(args.output_lora)
        out_lora.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out_lora))
        metrics = {
            "model_id": args.model_id,
            "target_subfolder": target_subfolder,
            "weight_mode": "exact_arch_from_config_benchmark" if args.init_from_config else "pretrained_safetensors",
            "expert": args.expert,
            "world_size_gpus": world_size,
            "precision": "bf16",
            "batch_size": args.batch_size,
            "height": args.height,
            "width": args.width,
            "max_frames": target_frames,
            "steps": args.steps,
            "elapsed_sec": round(elapsed, 3),
            "steps_per_sec": round(args.steps / max(1e-6, elapsed), 3),
            "initial_loss": round(losses[0], 6),
            "final_loss": round(losses[-1], 6),
            "peak_vram_mb_rank0": round(peak_vram_mb, 1),
            "output_lora": str(out_lora),
            "lora_tensor_count": len(sd),
        }
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
