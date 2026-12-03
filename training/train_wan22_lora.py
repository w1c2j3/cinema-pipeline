"""4-GPU DDP BF16 Wan 2.2 LoRA Trainer (supports TI2V-5B and MoE 14B Low/High-Noise)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def main() -> None:
    parser = argparse.ArgumentParser(description="4-GPU DDP BF16 Wan 2.2 Video LoRA Trainer")
    parser.add_argument("--model-id", default="Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--output-lora", required=True)
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--expert", default="low_noise", choices=["low_noise", "high_noise", "unified"])
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--height", type=int, default=704)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--max-frames", type=int, default=33)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    args = parser.parse_args()

    import imageio.v3 as iio
    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from torch.nn.parallel import DistributedDataParallel as DDP

    from workers.model_loader import load_wan22_i2v_pipeline

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(True)
    torch.set_float32_matmul_precision("high")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    else:
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    rows = [
        json.loads(l)
        for l in Path(args.train_jsonl).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if not rows:
        raise RuntimeError(f"No training clips found in {args.train_jsonl}")

    pipe = load_wan22_i2v_pipeline(
        args.model_id,
        device=device,
        dtype=dtype,
        init_from_config=args.init_from_config,
    )
    vae = pipe.vae.to(device=device, dtype=dtype)
    text_encoder = pipe.text_encoder.to(device=device, dtype=dtype)
    tokenizer = pipe.tokenizer
    transformer = pipe.transformer.to(device=device, dtype=dtype)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    transformer.requires_grad_(False)
    if args.grad_checkpoint:
        transformer.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
    )
    dit_lora = get_peft_model(transformer, lora_cfg).to(device=device, dtype=dtype)

    cached: List[tuple[torch.Tensor, torch.Tensor]] = []
    with torch.no_grad():
        for r in rows[:8]:
            frames = iio.imread(r["video"])
            frames = frames[: args.max_frames]
            if len(frames) < args.max_frames and len(frames) > 0:
                pad_n = args.max_frames - len(frames)
                pad_frames = np.repeat(frames[-1:], pad_n, axis=0)
                frames = np.concatenate([frames, pad_frames], axis=0)
            arr = torch.from_numpy(np.asarray(frames)).permute(0, 3, 1, 2).float() / 127.5 - 1.0
            arr = F.interpolate(arr, size=(args.height, args.width), mode="bilinear", align_corners=False)
            vid = arr.permute(1, 0, 2, 3).unsqueeze(0).to(device=device, dtype=dtype)
            lat = vae.encode(vid).latent_dist.sample()
            latents_mean = getattr(vae.config, "latents_mean", None)
            latents_std = getattr(vae.config, "latents_std", None)
            if latents_mean is not None and latents_std is not None:
                mean_t = torch.tensor(latents_mean, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
                std_t = torch.tensor(latents_std, device=device, dtype=dtype).view(1, -1, 1, 1, 1)
                lat = (lat - mean_t) / std_t

            tok = tokenizer(
                r["prompt"],
                padding="max_length",
                max_length=512,
                truncation=True,
                return_tensors="pt",
            ).to(device)
            emb = text_encoder(tok.input_ids, tok.attention_mask)[0]
            cached.append((lat.squeeze(0), emb.squeeze(0)))

    del vae, text_encoder, pipe
    torch.cuda.empty_cache()

    model = DDP(dit_lora, device_ids=[local_rank]) if world_size > 1 else dit_lora
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2, fused=True)

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses: List[float] = []
    model.train()

    for step in range(args.steps):
        idx_list = [
            (step * args.batch_size * world_size + rank * args.batch_size + b) % len(cached)
            for b in range(args.batch_size)
        ]
        lat_b = torch.stack([cached[i][0] for i in idx_list])
        emb_b = torch.stack([cached[i][1] for i in idx_list])
        noise = torch.randn_like(lat_b)

        if args.expert == "high_noise":
            u = torch.empty((len(idx_list),), device=device).uniform_(0.5, 0.98)
        elif args.expert == "low_noise":
            u = torch.empty((len(idx_list),), device=device).uniform_(0.02, 0.5)
        else:
            u = torch.empty((len(idx_list),), device=device).uniform_(0.02, 0.98)
        t_val = (u * 1000.0).to(dtype=dtype)
        u_view = u.view(-1, 1, 1, 1, 1).to(dtype=dtype)
        noisy = (1.0 - u_view) * lat_b + u_view * noise
        target = noise - lat_b

        pred = model(
            hidden_states=noisy,
            timestep=t_val,
            encoder_hidden_states=emb_b,
            return_dict=False,
        )[0]
        loss = F.mse_loss(pred.float(), target.float())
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
            f"transformer.{k.removeprefix('base_model.model.')}": v.detach().cpu().to(torch.bfloat16)
            for k, v in get_peft_model_state_dict(raw_peft).items()
        }
        out_lora = Path(args.output_lora)
        out_lora.parent.mkdir(parents=True, exist_ok=True)
        save_file(sd, str(out_lora))
        metrics = {
            "model_id": args.model_id,
            "weight_mode": "exact_arch_from_config_benchmark" if args.init_from_config else "pretrained_safetensors",
            "expert": args.expert,
            "world_size_gpus": world_size,
            "precision": "bf16",
            "batch_size": args.batch_size,
            "height": args.height,
            "width": args.width,
            "max_frames": args.max_frames,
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
