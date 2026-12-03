"""RWKV-7 (Goose) generalized delta-rule WKV7 operator with Triton/FLA + PyTorch FP32-state fallback.

Mathematical definition per head (d_head = N):
    S_t = S_{t-1} * (diag(exp(w_t)) - kk_t^T (a_t * kk_t)) + v_t^T * k_t
    y_t = S_t @ r_t

Critical numerical invariant:
    The recurrent state S_t is ALWAYS accumulated in float32, even when activations
    (r, w, k, v, a, b) are bfloat16, preventing long-horizon video drift (>100 frames)
    on both NVIDIA Blackwell SM120 (CUDA) and AMD MI250 CDNA2 (ROCm).
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from models.rwkv_video.config import KernelBackend


def detect_available_wkv7_kernel() -> str:
    """Inspect runtime environment and return the fastest available WKV7 kernel backend."""
    try:
        import fla.ops.rwkv7  # type: ignore # noqa: F401

        return "fla"
    except Exception:
        pass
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
) -> Tuple[List[float], List[List[float]]]:
    """Pure-Python single-head reference implementation of one RWKV-7 delta-rule step.

    Used for offline mathematical verification when PyTorch/GPU is not installed locally.
    State S has shape [N][N] where S[i][j] maps input key dim j to value dim i.
    Update: S_new = S * diag(w_decay) + (S @ a) (outer) b + v (outer) k
            y     = S_new @ r
    """
    n = len(r)
    # sa[i] = sum_j S[i][j] * a[j]
    sa = [sum(state[i][j] * a[j] for j in range(n)) for i in range(n)]
    next_state: List[List[float]] = []
    out = [0.0] * n
    for i in range(n):
        row = [
            state[i][j] * w_decay[j] + sa[i] * b[j] + v[i] * k[j]
            for j in range(n)
        ]
        next_state.append(row)
        out[i] = sum(row[j] * r[j] for j in range(n))
    return out, next_state


def wkv7_forward(
    r: Any,
    w: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    initial_state: Optional[Any] = None,
    output_final_state: bool = True,
    kernel_backend: KernelBackend = KernelBackend.AUTO,
) -> Tuple[Any, Optional[Any]]:
    """Run RWKV-7 WKV7 recurrence over sequence tensor [B, T, H, N].

    Args:
        r: Receptance [B, T, H, N]
        w: Log-decay (negative values, decay = exp(w)) [B, T, H, N]
        k: Key [B, T, H, N]
        v: Value [B, T, H, N]
        a: Removal key (-kk) [B, T, H, N]
        b: Removal scale (kk * iclr) [B, T, H, N]
        initial_state: Optional FP32 state [B, H, N, N]
        output_final_state: Whether to return final FP32 state [B, H, N, N]
        kernel_backend: AUTO | FLA | TORCH

    Returns:
        (y [B, T, H, N] in input dtype, final_state [B, H, N, N] in float32 or None)
    """
    import torch

    use_fla = False
    if kernel_backend in (KernelBackend.AUTO, KernelBackend.FLA):
        try:
            from fla.ops.rwkv7 import chunk_rwkv7  # type: ignore

            # FLA Triton kernels require CUDA/ROCm tensors
            if r.is_cuda:
                use_fla = True
            elif kernel_backend == KernelBackend.FLA:
                raise RuntimeError("KernelBackend.FLA requires a CUDA/ROCm GPU tensor.")
        except ImportError:
            if kernel_backend == KernelBackend.FLA:
                raise ImportError(
                    "KernelBackend.FLA requested, but `flash-linear-attention` (fla) is not installed. "
                    "Install via `pip install flash-linear-attention` on CUDA or ROCm."
                )

    if use_fla:
        from fla.ops.rwkv7 import chunk_rwkv7  # type: ignore

        init_fp32 = initial_state.to(dtype=torch.float32) if initial_state is not None else None
        out, final_state = chunk_rwkv7(
            r=r,
            w=w,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state=init_fp32,
            output_final_state=output_final_state,
            head_first=False,
        )
        if final_state is not None:
            final_state = final_state.to(dtype=torch.float32)
        return out.to(dtype=r.dtype), final_state

    # Numerically exact PyTorch FP32-state fallback (supports CPU, CUDA SM120, ROCm MI250, torch.compile)
    orig_dtype = r.dtype
    bsz, seq_len, num_heads, head_dim = r.shape
    r_f = r.float()
    w_decay = torch.exp(w.float().clamp(min=-30.0, max=0.0))
    k_f = k.float()
    v_f = v.float()
    a_f = a.float()
    b_f = b.float()

    if initial_state is not None:
        state = initial_state.float().clone()
    else:
        state = torch.zeros((bsz, num_heads, head_dim, head_dim), device=r.device, dtype=torch.float32)

    outputs = torch.empty((bsz, seq_len, num_heads, head_dim), device=r.device, dtype=torch.float32)

    for t in range(seq_len):
        rt = r_f[:, t]       # [B, H, N]
        wt = w_decay[:, t]   # [B, H, N]
        kt = k_f[:, t]       # [B, H, N]
        vt = v_f[:, t]       # [B, H, N]
        at = a_f[:, t]       # [B, H, N]
        bt = b_f[:, t]       # [B, H, N]

        # sa = S @ a  -> [B, H, N]
        sa = torch.einsum("bhij,bhj->bhi", state, at)
        # S = S * diag(w) + outer(sa, b) + outer(v, k)
        state = (
            state * wt.unsqueeze(-2)
            + sa.unsqueeze(-1) * bt.unsqueeze(-2)
            + vt.unsqueeze(-1) * kt.unsqueeze(-2)
        )
        # y_t = S @ r_t -> [B, H, N]
        outputs[:, t] = torch.einsum("bhij,bhj->bhi", state, rt)

    final_state = state if output_final_state else None
    return outputs.to(dtype=orig_dtype), final_state
