"""RWKV-7 (Goose) generalized delta-rule WKV7 operator dispatcher.

Priority order in `KernelBackend.AUTO`:
  1. `fla.ops.rwkv7.chunk_rwkv7` (flash-linear-attention Triton chunk kernel, CUDA & ROCm)
  2. Built-in `triton_fused_wkv7` (FP32 SRAM register state + fused `r_k` bonus + exact bwd, CUDA & ROCm)
  3. Exact PyTorch FP32-state recurrence (CPU & GPU universal reference)

Critical numerical invariant:
    The recurrent state S_t is ALWAYS accumulated in float32, even when activations
    (r, w, k, v, a, b) are bfloat16, preventing long-horizon video drift (>100 frames)
    on both NVIDIA Blackwell SM120 (CUDA) and AMD MI250 CDNA2 (ROCm).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from models.rwkv_video.config import KernelBackend
from models.rwkv_video.triton_fused_wkv7 import is_triton_available, triton_fused_wkv7


def detect_available_wkv7_kernel() -> str:
    """Inspect runtime environment and return the fastest available WKV7 kernel backend."""
    try:
        import fla.ops.rwkv7  # type: ignore # noqa: F401

        return "fla"
    except Exception:
        pass
    if is_triton_available():
        return "triton"
    try:
        import torch  # noqa: F401

        return "torch"
    except Exception:
        return "python_ref"


def wkv7_step_python_ref(
    state: List[List[float]],
    r: List[float],
    w_decay: List[float],
    k: List[float],
    v: List[float],
    a: List[float],
    b: List[float],
    r_k: Optional[List[float]] = None,
) -> Tuple[List[float], List[List[float]]]:
    """Pure-Python single-head reference implementation of one RWKV-7 delta-rule step.

    Update: S_new = S * diag(w_decay) + (S @ a) (outer) b + v (outer) k
            y     = S_new @ r + (sum(r * k * r_k)) * v
    """
    n = len(r)
    sa = [sum(state[i][j] * a[j] for j in range(n)) for i in range(n)]
    bonus = sum(r[j] * k[j] * r_k[j] for j in range(n)) if r_k is not None else 0.0
    next_state: List[List[float]] = []
    out = [0.0] * n
    for i in range(n):
        row = [
            state[i][j] * w_decay[j] + sa[i] * b[j] + v[i] * k[j]
            for j in range(n)
        ]
        next_state.append(row)
        out[i] = sum(row[j] * r[j] for j in range(n)) + bonus * v[i]
    return out, next_state


def wkv7_forward(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    r_k: Optional[Any] = None,
    initial_state: Optional[Any] = None,
    output_final_state: bool = True,
    reverse: bool = False,
    kernel_backend: KernelBackend = KernelBackend.AUTO,
) -> Tuple[Any, Optional[Any]]:
    """Run RWKV-7 WKV7 recurrence over sequence tensor [B, T, H, N] with optional fused `r_k` bonus."""
    import torch

    # 1) Try FLA Triton kernel if requested / auto on GPU
    use_fla = False
    if kernel_backend in (KernelBackend.AUTO, KernelBackend.FLA):
        try:
            from fla.ops.rwkv7 import chunk_rwkv7  # type: ignore

            if r.is_cuda:
                use_fla = True
            elif kernel_backend == KernelBackend.FLA:
                raise RuntimeError("KernelBackend.FLA requires a CUDA/ROCm GPU tensor.")
        except ImportError:
            if kernel_backend == KernelBackend.FLA:
                raise ImportError(
                    "KernelBackend.FLA requested, but `flash-linear-attention` (fla) is not installed."
                )

    if use_fla:
        from fla.ops.rwkv7 import chunk_rwkv7  # type: ignore

        init_fp32 = initial_state.to(dtype=torch.float32) if initial_state is not None else None
        if reverse:
            r_in, w_in, k_in, v_in, a_in, b_in = (
                torch.flip(r, dims=[1]),
                torch.flip(w, dims=[1]),
                torch.flip(k, dims=[1]),
                torch.flip(v, dims=[1]),
                torch.flip(a, dims=[1]),
                torch.flip(b, dims=[1]),
            )
        else:
            r_in, w_in, k_in, v_in, a_in, b_in = r, w, k, v, a, b
        out, final_state = chunk_rwkv7(
            r=r_in,
            w=w_in,
            k=k_in,
            v=v_in,
            a=a_in,
            b=b_in,
            initial_state=init_fp32,
            output_final_state=output_final_state,
            head_first=False,
        )
        if reverse:
            out = torch.flip(out, dims=[1])
        if r_k is not None:
            bonus = (r * k * r_k.view(1, 1, r.shape[2], r.shape[3])).sum(dim=-1, keepdim=True) * v
            out = out + bonus
        if final_state is not None:
            final_state = final_state.to(dtype=torch.float32)
        return out.to(dtype=r.dtype), final_state

    # 2) Try built-in BV-tiled zero-copy strided fused Triton kernel (CUDA & ROCm)
    head_dim = int(r.shape[-1])
    if kernel_backend in (KernelBackend.AUTO, KernelBackend.TRITON):
        if r.is_cuda and is_triton_available() and head_dim in (16, 32, 64, 128):
            return triton_fused_wkv7(
                r=r,
                w=w,
                k=k,
                v=v,
                a=a,
                b=b,
                r_k=r_k,
                initial_state=initial_state,
                output_final_state=output_final_state,
                reverse=reverse,
            )
        if kernel_backend == KernelBackend.TRITON:
            raise RuntimeError(
                f"KernelBackend.TRITON requires CUDA/ROCm GPU + Triton + head_dim in (16,32,64,128), got cuda={r.is_cuda}, head_dim={head_dim}"
            )

    # 3) Exact PyTorch FP32-state fallback (CPU / GPU universal reference)
    orig_dtype = r.dtype
    bsz, seq_len, num_heads, n_dim = r.shape
    r_f = r.float()
    w_decay = torch.exp(w.float().clamp(min=-30.0, max=0.0))
    k_f = k.float()
    v_f = v.float()
    a_f = a.float()
    b_f = b.float()
    rk_f = r_k.float().view(1, num_heads, n_dim) if r_k is not None else None

    if initial_state is not None:
        state = initial_state.float().clone()
    else:
        state = torch.zeros((bsz, num_heads, n_dim, n_dim), device=r.device, dtype=torch.float32)

    out_steps = [None] * seq_len
    step_iter = range(seq_len - 1, -1, -1) if reverse else range(seq_len)
    for t in step_iter:
        rt = r_f[:, t]
        wt = w_decay[:, t]
        kt = k_f[:, t]
        vt = v_f[:, t]
        at = a_f[:, t]
        bt = b_f[:, t]

        sa = torch.einsum("bhij,bhj->bhi", state, at)
        state = (
            state * wt.unsqueeze(-2)
            + sa.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        yt = torch.einsum("bhij,bhj->bhi", state, rt)
        if rk_f is not None:
            bonus_s = (rt * kt * rk_f).sum(dim=-1, keepdim=True)
            yt = yt + bonus_s * vt
        out_steps[t] = yt

    outputs = torch.stack(out_steps, dim=1)
    final_state = state if output_final_state else None
    return outputs.to(dtype=orig_dtype), final_state
