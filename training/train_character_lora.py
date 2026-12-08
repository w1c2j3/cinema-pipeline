"""4-GPU DDP BF16 Character LoRA Trainer for Animagine-XL 4.0 / Illustrious-XL."""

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
    parser = argparse.ArgumentParser(description="4-GPU DDP BF16 SDXL/Animagine Character LoRA Trainer")
    parser.add_argument("--model-id", default="cagliostrolab/animagine-xl-4.0")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-lora", required=True)
    parser.add_argument("--metrics-out", required=True)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    args = parser.parse_args()

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from peft import LoraConfig, get_peft_model
    from PIL import Image
    from torch.nn.parallel import DistributedDataParallel as DDP

    from workers.model_loader import load_sdxl_pipeline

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

    if world_size > 1 and not dist.is_initialized():
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    else:
        torch.cuda.set_device(local_rank)

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    dataset_dir = Path(args.dataset_dir)
    meta_lines = [
        json.loads(line)
        for line in (dataset_dir / "metadata.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not meta_lines:
        raise RuntimeError(f"Empty metadata.jsonl in {dataset_dir}")

    pipe = load_sdxl_pipeline(
        args.model_id,
        device=device,
        dtype=dtype,
        init_from_config=args.init_from_config,
    )
    vae: AutoencoderKL = pipe.vae.to(device=device, dtype=dtype)
    text_encoder_one = pipe.text_encoder.to(device=device, dtype=dtype)
    text_encoder_two = pipe.text_encoder_2.to(device=device, dtype=dtype)
    tokenizer_one = pipe.tokenizer
    tokenizer_two = pipe.tokenizer_2
    unet: UNet2DConditionModel = pipe.unet.to(device=device, dtype=dtype)
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    unet.requires_grad_(False)
    if args.grad_checkpoint:
        unet.enable_gradient_checkpointing()

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        init_lora_weights="gaussian",
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
    )
    unet_lora = get_peft_model(unet, lora_cfg).to(device=device, dtype=dtype)

    cached_samples: List[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    add_time_ids = torch.tensor(
        [[args.resolution, args.resolution, 0, 0, args.resolution, args.resolution]],
        device=device,
        dtype=dtype,
    )

    with torch.no_grad():
        for start in range(0, len(meta_lines), 4):
            chunk = meta_lines[start : start + 4]
            px_list = []
            prompts = []
            for item in chunk:
                im = Image.open(item["image_path"]).convert("RGB")
                im = im.resize((args.resolution, args.resolution), Image.Resampling.BICUBIC)
                arr = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
                px_list.append(torch.from_numpy(arr).permute(2, 0, 1))
                prompts.append(item["caption"])
            px_batch = torch.stack(px_list).to(device=device, dtype=dtype)
            lat_batch = vae.encode(px_batch).latent_dist.sample() * vae.config.scaling_factor

            t1 = tokenizer_one(
                prompts,
                padding="max_length",
                max_length=tokenizer_one.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)
            t2 = tokenizer_two(
                prompts,
                padding="max_length",
                max_length=tokenizer_two.model_max_length,
                truncation=True,
                return_tensors="pt",
            ).input_ids.to(device)

            enc1 = text_encoder_one(t1, output_hidden_states=True)
            enc2 = text_encoder_two(t2, output_hidden_states=True)
            prompt_embeds = torch.cat([enc1.hidden_states[-2], enc2.hidden_states[-2]], dim=-1)
            pooled_embeds = enc2[0]
            for idx_in_chunk in range(len(chunk)):
                cached_samples.append(
                    (lat_batch[idx_in_chunk], prompt_embeds[idx_in_chunk], pooled_embeds[idx_in_chunk])
                )

    del vae, text_encoder_one, text_encoder_two, pipe
    torch.cuda.empty_cache()

    model = DDP(unet_lora, device_ids=[local_rank]) if world_size > 1 else unet_lora
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2, fused=(not is_rocm))

    torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()
    losses: List[float] = []

    model.train()
    n_samples = len(cached_samples)
    for step in range(args.steps):
        idx_list = [
            (step * args.batch_size * world_size + rank * args.batch_size + b) % n_samples
            for b in range(args.batch_size)
        ]
        lat_b = torch.stack([cached_samples[i][0] for i in idx_list])
        emb_b = torch.stack([cached_samples[i][1] for i in idx_list])
        pool_b = torch.stack([cached_samples[i][2] for i in idx_list])
        tid_b = add_time_ids.repeat(len(idx_list), 1)

        noise = torch.randn_like(lat_b)
        timesteps = torch.randint(
            0, noise_scheduler.config.num_train_timesteps, (lat_b.shape[0],), device=device
        ).long()
        noisy_latents = noise_scheduler.add_noise(lat_b, noise, timesteps)

        pred = model(
            noisy_latents,
            timesteps,
            encoder_hidden_states=emb_b,
            added_cond_kwargs={"text_embeds": pool_b, "time_ids": tid_b},
            return_dict=False,
        )[0]
        loss = F.mse_loss(pred.float(), noise.float(), reduction="mean")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t_start
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    if rank == 0:
        from peft.utils import get_peft_model_state_dict
        from safetensors.torch import save_file

        raw_peft = model.module if isinstance(model, DDP) else model
        peft_sd = get_peft_model_state_dict(raw_peft)
        diffusers_sd = {}
        for k, v in peft_sd.items():
            clean_k = k.removeprefix("base_model.model.")
            diffusers_sd[f"unet.{clean_k}"] = v.detach().cpu().to(torch.bfloat16)

        out_lora = Path(args.output_lora)
        out_lora.parent.mkdir(parents=True, exist_ok=True)
        save_file(diffusers_sd, str(out_lora))

        metrics = {
            "model_id": args.model_id,
            "weight_mode": "exact_arch_from_config_benchmark" if args.init_from_config else "pretrained_safetensors",
            "world_size_gpus": world_size,
            "precision": "bf16",
            "rank": args.rank,
            "steps": args.steps,
            "dataset_images": n_samples,
            "elapsed_sec": round(elapsed, 3),
            "steps_per_sec": round(args.steps / max(1e-6, elapsed), 3),
            "initial_loss": round(losses[0], 6),
            "final_loss": round(losses[-1], 6),
            "mean_first_quarter_loss": round(
                sum(losses[: max(1, len(losses) // 4)]) / max(1, len(losses) // 4), 6
            ),
            "mean_last_quarter_loss": round(
                sum(losses[-max(1, len(losses) // 4) :]) / max(1, len(losses) // 4), 6
            ),
            "peak_vram_mb_rank0": round(peak_vram_mb, 1),
            "output_lora": str(out_lora),
            "lora_tensor_count": len(diffusers_sd),
        }
        Path(args.metrics_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
