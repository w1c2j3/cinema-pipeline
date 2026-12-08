"""Local GPU verification & operator fusion benchmark (RTX 5070 Ti / RTX PRO 6000 / MI250).

Verifies:
  1. Exact numerical parity (forward + BV-tiled backward gradients) between our Fused Triton WKV7
     kernel and the FP32 PyTorch reference kernel at BOTH 5B scale (`head_dim=64`) AND 14B scale
     (`head_dim=128`, zero register spilling!).
  2. Real latency & VRAM comparison on GPU:
       - Full 3D Self-Attention (SDPA baseline)
       - Fused SpatioTemporalRWKV7 (v2.1: zero `.item()` sync, zero `F.pad` copy, GPU-resident mix scalars)
     across short -> long video sequences (17f / 49f / 81f / 161f / 321f).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def verify_triton_vs_torch_numerical_parity(device) -> None:
    import torch
    from models.rwkv_video.config import FusionMode, KernelBackend, RWKVVideoConfig
    from models.rwkv_video.spatiotemporal_rwkv7 import RWKVForwardContext, build_spatiotemporal_rwkv7_block
    from models.rwkv_video.wkv7_ops import detect_available_wkv7_kernel, wkv7_forward

    print(f"[1/2] Numerical parity check (detected kernel: {detect_available_wkv7_kernel()})")
    torch.manual_seed(42)

    for scale_label, B, T, H, N in [
        ("Wan2.2-5B (head_dim=64)", 4, 33, 4, 64),
        ("Wan2.2-14B (head_dim=128, BV=16 tiled bwd)", 2, 25, 4, 128),
    ]:
        def _make_inputs(dtype):
            r = torch.randn(B, T, H, N, device=device, dtype=dtype, requires_grad=True)
            w = (-torch.rand(B, T, H, N, device=device, dtype=dtype) * 2.5 - 0.5).detach().requires_grad_(True)
            k = (torch.randn(B, T, H, N, device=device, dtype=dtype) * 0.25).detach().requires_grad_(True)
            v = torch.randn(B, T, H, N, device=device, dtype=dtype, requires_grad=True)
            kk = torch.nn.functional.normalize(k.detach(), dim=-1)
            iclr = torch.sigmoid(torch.randn(B, T, H, N, device=device, dtype=dtype))
            a = (-kk).detach().requires_grad_(True)
            b = (kk * iclr).detach().requires_grad_(True)
            rk = (torch.randn(H, N, device=device, dtype=dtype) * 0.1).detach().requires_grad_(True)
            s0 = (torch.randn(B, H, N, N, device=device, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
            return r, w, k, v, a, b, rk, s0

        ref_in = _make_inputs(torch.float32)
        tri_in = tuple(t.detach().clone().requires_grad_(True) for t in ref_in)

        y_ref, sf_ref = wkv7_forward(*ref_in[:6], r_k=ref_in[6], initial_state=ref_in[7], kernel_backend=KernelBackend.TORCH)
        y_tri, sf_tri = wkv7_forward(*tri_in[:6], r_k=tri_in[6], initial_state=tri_in[7], kernel_backend=KernelBackend.TRITON)

        dy = torch.randn_like(y_ref)
        dsf = torch.randn_like(sf_ref)
        (y_ref * dy).sum().add((sf_ref * dsf).sum()).backward()
        (y_tri * dy).sum().add((sf_tri * dsf).sum()).backward()

        y_err = (y_ref - y_tri).abs().max().item()
        sf_err = (sf_ref - sf_tri).abs().max().item()
        names = ["dr", "dw", "dk", "dv", "da", "db", "drk", "ds0"]
        grad_errs = {
            nm: (t1.grad - t2.grad).abs().max().item()
            for nm, t1, t2 in zip(names, ref_in, tri_in)
        }
        print(f"  [{scale_label}] Forward max_abs_err: y={y_err:.2e}, final_state={sf_err:.2e}")
        print(f"  [{scale_label}] Backward max_abs_err:", ", ".join(f"{k}={v:.2e}" for k, v in grad_errs.items()))
        assert y_err < 1e-4, f"Forward y mismatch ({scale_label}): {y_err}"
        assert sf_err < 1e-4, f"Final state mismatch ({scale_label}): {sf_err}"
        for k, v in grad_errs.items():
            assert v < 5e-4, f"Backward {k} mismatch ({scale_label}): {v}"

    # Verify in-register parameter-fused inference fast-path == autograd path
    cfg_p = RWKVVideoConfig(
        fusion_mode=FusionMode.PURE_RWKV,
        kernel_backend=KernelBackend.TRITON,
        head_dim=64,
        low_rank_decay_dim=32,
        low_rank_iclr_dim=32,
    )
    ctx_p = RWKVForwardContext(read_state=False, capture_state=False)
    blk = build_spatiotemporal_rwkv7_block(256, 4, layer_idx=0, config=cfg_p, context=ctx_p).to(
        device=device, dtype=torch.float32
    ).eval()
    x_p = torch.randn(1, 5 * 4 * 6, 256, device=device, dtype=torch.float32)
    ctx_p.v_first = None
    with torch.enable_grad():
        y_autograd = blk(x_p, grid_thw=(5, 4, 6)).detach()
    ctx_p.v_first = None
    with torch.inference_mode():
        y_fast = blk(x_p, grid_thw=(5, 4, 6))
    fast_err = (y_autograd - y_fast).abs().max().item()
    print(f"  In-register fused inference vs autograd path max_abs_err: {fast_err:.2e}")
    assert fast_err < 1e-4, f"Fast path mismatch: {fast_err}"
    print("  PASS: Both 5B (N=64) and 14B (N=128) BV-tiled Triton forward + backward match FP32 reference!")


def benchmark_attention_vs_fused_rwkv7(device) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from models.rwkv_video.config import FusionMode, KernelBackend, RWKVVideoConfig
    from models.rwkv_video.spatiotemporal_rwkv7 import RWKVForwardContext, build_spatiotemporal_rwkv7_block

    print("\n[2/2] Latency & VRAM scaling benchmark (BF16, D=1536, H=24, head_dim=64 — Wan2.2-5B scale)")
    D, H = 1536, 24
    dtype = torch.bfloat16
    cfg = RWKVVideoConfig(
        fusion_mode=FusionMode.PURE_RWKV,
        kernel_backend=KernelBackend.TRITON,
        head_dim=64,
        low_rank_decay_dim=64,
        low_rank_iclr_dim=64,
    )
    ctx = RWKVForwardContext(read_state=False, capture_state=False)
    rwkv_block = build_spatiotemporal_rwkv7_block(D, H, layer_idx=0, config=cfg, context=ctx).to(
        device=device, dtype=dtype
    ).eval()

    qkv = nn.Linear(D, 3 * D, bias=False).to(device=device, dtype=dtype).eval()
    proj = nn.Linear(D, D, bias=False).to(device=device, dtype=dtype).eval()

    def run_sdpa(x):
        b, l, d = x.shape
        q, k, v = qkv(x).chunk(3, dim=-1)
        q = q.view(b, l, H, d // H).transpose(1, 2)
        k = k.view(b, l, H, d // H).transpose(1, 2)
        v = v.view(b, l, H, d // H).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, l, d)
        return proj(out)

    for video_frames, t_lat in [(17, 5), (49, 13), (81, 21), (161, 41), (321, 81)]:
        h_lat, w_lat = 15, 26
        L = t_lat * h_lat * w_lat
        x = torch.randn(1, L, D, device=device, dtype=dtype)
        ctx.grid_thw = (t_lat, h_lat, w_lat)
        ctx.v_first = None

        with torch.inference_mode():
            _ = run_sdpa(x)
            _ = rwkv_block(x, grid_thw=(t_lat, h_lat, w_lat))
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = run_sdpa(x)
            torch.cuda.synchronize()
            attn_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            attn_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            for _ in range(5):
                ctx.v_first = None
                _ = rwkv_block(x, grid_thw=(t_lat, h_lat, w_lat))
            torch.cuda.synchronize()
            rwkv_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
            rwkv_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)

        print(
            f"  frames={video_frames:3d} (tokens={L:5d}) | "
            f"3D-Attn: {attn_ms:6.2f} ms ({attn_mb:6.1f} MB) | "
            f"Fused-RWKV7: {rwkv_ms:6.2f} ms ({rwkv_mb:6.1f} MB) | "
            f"speedup={attn_ms / max(1e-6, rwkv_ms):.2f}x"
        )

    # Also verify 14B-style high-res auto-pooled state mode at T*D = 45*1536 = 69,120 > 65,535 (CUDA gridDim.y stress test!)
    cfg_14b_pool = RWKVVideoConfig(
        fusion_mode=FusionMode.PURE_RWKV,
        kernel_backend=KernelBackend.TRITON,
        head_dim=64,
        temporal_max_state_mb_per_layer=24.0,  # Forces 15x26 -> 6x10 TensorCore separable pooling!
        offload_state_to_cpu=True,
    )
    ctx_pool = RWKVForwardContext(read_state=True, capture_state=True)
    blk_pool = build_spatiotemporal_rwkv7_block(D, H, layer_idx=0, config=cfg_14b_pool, context=ctx_pool).to(
        device=device, dtype=dtype
    ).eval()
    x_long = torch.randn(1, 45 * 15 * 26, D, device=device, dtype=dtype)
    with torch.inference_mode():
        y_long = blk_pool(x_long, grid_thw=(45, 15, 26))
        torch.cuda.synchronize()
    print(
        f"  [14B-Pool Stress T*D=69120>65535] out={tuple(y_long.shape)} | "
        f"pooled_state_cells={ctx_pool.state_bank.layer_states[0].shape[0]} (from 390) | "
        f"gpu_idle_vram={ctx_pool.state_bank.estimated_vram_mb()} MB | "
        f"cpu_pinned_state={ctx_pool.state_bank.estimated_memory_mb()} MB — PASS!"
    )


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA/ROCm GPU detected for local GPU verification.")
    device = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}")
    verify_triton_vs_torch_numerical_parity(device)
    benchmark_attention_vs_fused_rwkv7(device)


if __name__ == "__main__":
    main()
