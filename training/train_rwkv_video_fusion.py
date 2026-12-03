"""Multi-GPU BF16 Wan 2.2 -> RWKV-7 Video Fusion Trainer (Stage 1 Layer Alignment + Stage 2 Flow Matching).

Supports:
  - 4x NVIDIA RTX PRO 6000 Blackwell (CUDA SM120) via `torchrun --nproc_per_node=4`
  - 4x AMD Instinct MI250 (8x 64GB GCD ROCm BF16) via `torchrun --nproc_per_node=8`

Two-stage training workflow:
  Stage 1 (`--stage align`):
      Freeze Wan 2.2 Teacher and all non-RWKV weights in Student; align every replaced
      `block.attn1` RWKV-7 output against Teacher 3D Self-Attention using MSE + Cosine loss.
  Stage 2 (`--stage flow`):
      Resume Stage 1 fused RWKV weights and train end-to-end Rectified Flow velocity matching
      (optionally with teacher velocity distillation) in pre-encoded 3D-VAE latent space.

Outputs compact delta checkpoint:
  `<output_dir>/rwkv_video_fusion.safetensors` + `<output_dir>/rwkv_fusion_config.json`
which can be loaded directly by `scripts/run_gpu_e2e.py --video-backend rwkv_hybrid --rwkv-checkpoint <output_dir>`.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.rwkv_video.config import FusionMode, KernelBackend, RWKVVideoConfig, SpatialScanMode, TemporalMode


def compute_layer_alignment_loss(student_h: Any, teacher_h: Any, cosine_weight: float = 0.25) -> Any:
    """Compute MSE + Cosine alignment loss between RWKV-7 student and Attention teacher hidden states."""
    import torch.nn.functional as F

    s_f = student_h.float()
    t_f = teacher_h.float().detach()
    mse = F.mse_loss(s_f, t_f)
    cos = 1.0 - F.cosine_similarity(s_f, t_f, dim=-1).mean()
    return mse + cosine_weight * cos


def main() -> None:
    parser = argparse.ArgumentParser(description="Wan 2.2 -> RWKV-7 Video Fusion Trainer (CUDA & ROCm BF16)")
    parser.add_argument("--model-id", default=str(Path.home() / "cinema-models" / "wan2.2-i2v-a14b"))
    parser.add_argument("--latents-manifest", required=True, help="Path to latents_manifest.jsonl from encode_rwkv_latents.py")
    parser.add_argument("--output-dir", required=True, help="Directory to save rwkv_video_fusion.safetensors + config")
    parser.add_argument("--stage", default="align", choices=["align", "flow"])
    parser.add_argument("--fusion-mode", default="hybrid_3_1", choices=["hybrid_3_1", "hybrid_1_1", "pure_rwkv"])
    parser.add_argument("--spatial-scan", default="quad_alternating", choices=["bidirectional", "quad_alternating"])
    parser.add_argument("--temporal-mode", default="chunk_causal", choices=["chunk_causal", "bidirectional"])
    parser.add_argument("--kernel-backend", default="auto", choices=["auto", "fla", "torch"])
    parser.add_argument("--resume-rwkv-checkpoint", default="", help="Optional Stage 1 checkpoint dir to resume")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cosine-weight", type=float, default=0.25)
    parser.add_argument("--distill-weight", type=float, default=0.2, help="Teacher velocity distillation weight in Stage 2")
    parser.add_argument("--unfreeze-all", action="store_true", help="Unfreeze non-RWKV weights during Stage 2 flow training")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--init-from-config", action="store_true")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch.nn.parallel import DistributedDataParallel as DDP

    from models.rwkv_video.wan_surgery import (
        fuse_rwkv7_into_wan_transformer,
        load_fused_rwkv_weights,
        save_fused_rwkv_weights,
    )
    from workers.model_loader import detect_wan_native_fps, load_wan22_i2v_pipeline

    is_rocm = getattr(torch.version, "hip", None) is not None
    if not is_rocm:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
    torch.set_float32_matmul_precision("high")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    torch.cuda.set_device(local_rank)
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")

    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16

    shard_rows = [
        json.loads(l)
        for l in Path(args.latents_manifest).read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    if not shard_rows:
        raise RuntimeError(f"No latent shards found in {args.latents_manifest}")

    # Load pre-encoded latent tensors into CPU RAM cache
    cached_samples: List[Dict[str, Any]] = [
        torch.load(r["shard_path"], map_location="cpu", weights_only=False)
        for r in shard_rows
    ]

    model_id = str(Path(args.model_id).expanduser())
    pipe = load_wan22_i2v_pipeline(
        model_id,
        device=device,
        dtype=dtype,
        init_from_config=args.init_from_config,
    )
    base_transformer = pipe.transformer.to(device=device, dtype=dtype)
    del pipe.vae, pipe.text_encoder, pipe
    torch.cuda.empty_cache()

    need_teacher = (args.stage == "align") or (args.stage == "flow" and args.distill_weight > 0.0)
    teacher = copy.deepcopy(base_transformer).eval() if need_teacher else None
    if teacher is not None:
        teacher.requires_grad_(False)

    rwkv_cfg = RWKVVideoConfig(
        fusion_mode=FusionMode(args.fusion_mode),
        spatial_scan=SpatialScanMode(args.spatial_scan),
        temporal_mode=TemporalMode(args.temporal_mode),
        kernel_backend=KernelBackend(args.kernel_backend),
        base_model_id=model_id,
        native_fps=detect_wan_native_fps(model_id),
    )

    freeze_non_rwkv = True if args.stage == "align" else (not args.unfreeze_all)
    student, state_bank, fusion_summary = fuse_rwkv7_into_wan_transformer(
        base_transformer,
        config=rwkv_cfg,
        freeze_non_rwkv=freeze_non_rwkv,
    )
    if args.resume_rwkv_checkpoint.strip():
        load_fused_rwkv_weights(student, Path(args.resume_rwkv_checkpoint).expanduser(), strict=False)
    if args.grad_checkpoint and hasattr(student, "enable_gradient_checkpointing"):
        student.enable_gradient_checkpointing()

    # Register layer-wise hidden capture hooks for Stage 1 alignment
    teacher_acts: Dict[int, torch.Tensor] = {}
    student_acts: Dict[int, torch.Tensor] = {}
    if args.stage == "align" and teacher is not None:
        for layer_idx in fusion_summary.replaced_layers:
            def _make_hook(store: Dict[int, torch.Tensor], li: int):
                def _hook(_mod: Any, _inp: Any, out: Any) -> None:
                    store[li] = out[0] if isinstance(out, tuple) else out
                return _hook

            teacher.blocks[layer_idx].attn1.register_forward_hook(_make_hook(teacher_acts, layer_idx))
            student.blocks[layer_idx].attn1.register_forward_hook(_make_hook(student_acts, layer_idx))

    ddp_model = DDP(student, device_ids=[local_rank], find_unused_parameters=False) if world_size > 1 else student
    trainable_params = [p for p in ddp_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2, fused=(not is_rocm))

    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    losses: List[float] = []
    ddp_model.train()

    for step in range(args.steps):
        state_bank.reset()
        idx_list = [
            (step * args.batch_size * world_size + rank * args.batch_size + b) % len(cached_samples)
            for b in range(args.batch_size)
        ]
        lat_b = torch.stack([cached_samples[i]["latent"] for i in idx_list]).to(device=device, dtype=dtype)
        emb_b = torch.stack([cached_samples[i]["prompt_embeds"] for i in idx_list]).to(device=device, dtype=dtype)
        noise = torch.randn_like(lat_b)
        u = torch.empty((len(idx_list),), device=device).uniform_(0.02, 0.98)
        t_val = (u * 1000.0).to(dtype=dtype)
        u_view = u.view(-1, 1, 1, 1, 1).to(dtype=dtype)
        noisy = (1.0 - u_view) * lat_b + u_view * noise
        target = noise - lat_b

        teacher_acts.clear()
        student_acts.clear()

        teacher_pred = None
        if teacher is not None:
            with torch.no_grad():
                teacher_pred = teacher(
                    hidden_states=noisy,
                    timestep=t_val,
                    encoder_hidden_states=emb_b,
                    return_dict=False,
                )[0]

        student_pred = ddp_model(
            hidden_states=noisy,
            timestep=t_val,
            encoder_hidden_states=emb_b,
            return_dict=False,
        )[0]

        if args.stage == "align":
            layer_losses = [
                compute_layer_alignment_loss(student_acts[li], teacher_acts[li], cosine_weight=args.cosine_weight)
                for li in fusion_summary.replaced_layers
                if li in student_acts and li in teacher_acts
            ]
            if not layer_losses:
                raise RuntimeError("No layer activations captured during Stage 1 alignment.")
            loss = sum(layer_losses) / len(layer_losses)
        else:
            flow_loss = F.mse_loss(student_pred.float(), target.float())
            if teacher_pred is not None and args.distill_weight > 0.0:
                distill_loss = F.mse_loss(student_pred.float(), teacher_pred.float().detach())
                loss = flow_loss + args.distill_weight * distill_loss
            else:
                loss = flow_loss

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        losses.append(float(loss.detach().item()))

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

    if rank == 0:
        raw_student = ddp_model.module if isinstance(ddp_model, DDP) else ddp_model
        out_dir = Path(args.output_dir)
        weights_path, cfg_path = save_fused_rwkv_weights(raw_student, rwkv_cfg, out_dir)
        metrics = {
            "stage": args.stage,
            "backend": "rocm_bf16" if is_rocm else "cuda_bf16",
            "world_size_gpus": world_size,
            "fusion_summary": fusion_summary.to_dict(),
            "steps": args.steps,
            "elapsed_sec": round(elapsed, 2),
            "steps_per_sec": round(args.steps / max(1e-6, elapsed), 3),
            "initial_loss": round(losses[0], 6),
            "final_loss": round(losses[-1], 6),
            "peak_vram_mb_rank0": round(peak_vram_mb, 1),
            "weights_path": str(weights_path),
            "config_path": str(cfg_path),
        }
        (out_dir / f"metrics_{args.stage}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(json.dumps(metrics, indent=2))

    if world_size > 1 and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
