"""Preflight & smoke verification script for AMD ROCm (MI250 8x64GB GCD) and CUDA servers.

Usage on MI250 (or 157 server):
  python scripts/verify_rocm_mi250.py
  python scripts/verify_rocm_mi250.py --check-rccl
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


def _check_single_device_bf16_and_wkv7(device: Any) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    from models.rwkv_video.config import KernelBackend
    from models.rwkv_video.wkv7_ops import detect_available_wkv7_kernel, wkv7_forward

    t0 = time.perf_counter()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    # 1. BF16 GEMM + SDPA sanity
    a = torch.randn(256, 256, device=device, dtype=dtype)
    b = torch.randn(256, 256, device=device, dtype=dtype)
    c = a @ b
    assert torch.isfinite(c).all(), "Non-finite value in BF16 matmul"

    q = torch.randn(1, 4, 32, 64, device=device, dtype=dtype)
    k = torch.randn(1, 4, 32, 64, device=device, dtype=dtype)
    v = torch.randn(1, 4, 32, 64, device=device, dtype=dtype)
    sdpa_out = F.scaled_dot_product_attention(q, k, v)
    assert torch.isfinite(sdpa_out).all(), "Non-finite value in SDPA"

    # 2. WKV7 forward + backward numerical check
    bsz, seq_len, heads, dim = 1, 16, 4, 32
    r = torch.randn(bsz, seq_len, heads, dim, device=device, dtype=dtype, requires_grad=True)
    w = (-torch.rand(bsz, seq_len, heads, dim, device=device, dtype=dtype) - 0.5).detach().requires_grad_(True)
    kk = F.normalize(torch.randn(bsz, seq_len, heads, dim, device=device, dtype=dtype), dim=-1).detach().requires_grad_(True)
    vv = torch.randn(bsz, seq_len, heads, dim, device=device, dtype=dtype, requires_grad=True)
    aa = (-kk.detach()).requires_grad_(True)
    bb = (kk.detach() * 0.5).requires_grad_(True)
    rk = torch.zeros(heads, dim, device=device, dtype=dtype, requires_grad=True)

    y, sf = wkv7_forward(
        r=r,
        w=w,
        k=kk,
        v=vv,
        a=aa,
        b=bb,
        r_k=rk,
        output_final_state=True,
        kernel_backend=KernelBackend.AUTO,
    )
    loss = y.float().pow(2).mean() + sf.float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(y).all() and torch.isfinite(sf).all(), "Non-finite WKV7 forward output"
    assert r.grad is not None and torch.isfinite(r.grad).all(), "Non-finite WKV7 backward grad"

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "device": str(device),
        "dtype": str(dtype),
        "wkv7_kernel": detect_available_wkv7_kernel(),
        "wkv7_loss": round(float(loss.item()), 6),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "status": "ok",
    }


def _rccl_worker(rank: int, world_size: int, port: int, result_queue: Any) -> None:
    import torch
    import torch.distributed as dist

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        t = torch.tensor([float(rank + 1)], device=f"cuda:{rank}", dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        expected = float(world_size * (world_size + 1) // 2)
        ok = abs(float(t.item()) - expected) < 1e-4
        bcast = torch.tensor([42.0 if rank == 0 else 0.0], device=f"cuda:{rank}", dtype=torch.float32)
        dist.broadcast(bcast, src=0)
        ok = ok and abs(float(bcast.item()) - 42.0) < 1e-4
        result_queue.put({"rank": rank, "ok": ok, "all_reduce_sum": float(t.item())})
    finally:
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify AMD ROCm / MI250 (or CUDA) readiness for cinema-pipeline.")
    parser.add_argument("--check-rccl", action="store_true", help="Run 2-GPU RCCL/NCCL all_reduce + broadcast test.")
    parser.add_argument("--allow-cpu", action="store_true", help="Allow running smoke test on CPU if no GPU is present.")
    parser.add_argument("--port", type=int, default=29651)
    args = parser.parse_args()

    import torch
    from qc_and_post.lut_and_ffmpeg import resolve_ffmpeg_executable
    from workers.gpu_runtime import select_available_gpu_ids

    is_rocm = getattr(torch.version, "hip", None) is not None
    has_gpu = torch.cuda.is_available()
    dev_count = torch.cuda.device_count() if has_gpu else 0

    gpus: List[Dict[str, Any]] = []
    for gid in range(dev_count):
        props = torch.cuda.get_device_properties(gid)
        try:
            free_b, total_b = torch.cuda.mem_get_info(gid)
        except Exception:
            free_b, total_b = 0, props.total_memory
        gpus.append(
            {
                "id": gid,
                "name": props.name,
                "arch": getattr(props, "gcnArchName", f"sm_{props.major}{props.minor}"),
                "free_gb": round(free_b / (1024.0 ** 3), 2),
                "total_gb": round(total_b / (1024.0 ** 3), 2),
            }
        )

    report: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "is_rocm": is_rocm,
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_version": getattr(torch.version, "cuda", None),
        "env_visibility": {
            "HIP_VISIBLE_DEVICES": os.environ.get("HIP_VISIBLE_DEVICES"),
            "ROCR_VISIBLE_DEVICES": os.environ.get("ROCR_VISIBLE_DEVICES"),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "gpu_count": dev_count,
        "gpus": gpus,
        "auto_selected_gpu_ids": select_available_gpu_ids("auto", min_free_gb=40.0) if dev_count > 0 else [],
        "ffmpeg": resolve_ffmpeg_executable(),
    }

    if not has_gpu:
        if not args.allow_cpu:
            print(json.dumps(report, indent=2, ensure_ascii=False))
            raise SystemExit("No ROCm/CUDA GPU detected (pass --allow-cpu to test CPU path).")
        report["smoke"] = _check_single_device_bf16_and_wkv7(torch.device("cpu"))
    else:
        report["smoke"] = _check_single_device_bf16_and_wkv7(torch.device("cuda:0"))
        if args.check_rccl:
            if dev_count < 2:
                report["rccl_check"] = {"status": "skipped", "reason": f"need >=2 GPUs, found {dev_count}"}
            else:
                import torch.multiprocessing as mp

                ctx = mp.get_context("spawn")
                q = ctx.Queue()
                mp.spawn(_rccl_worker, args=(2, args.port, q), nprocs=2, join=True)
                res_list = [q.get() for _ in range(2)]
                all_ok = all(r["ok"] for r in res_list)
                report["rccl_check"] = {"status": "ok" if all_ok else "failed", "ranks": res_list}
                if not all_ok:
                    print(json.dumps(report, indent=2, ensure_ascii=False))
                    raise SystemExit("RCCL/NCCL collective verification failed.")

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
