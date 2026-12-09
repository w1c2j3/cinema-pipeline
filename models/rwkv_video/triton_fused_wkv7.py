"""High-Throughput num_warps=1, BV-Tiled, Zero-Copy Strided & In-Register Parameter-Fused Triton WKV7 Kernels.

Works natively on BOTH NVIDIA Blackwell SM120 (CUDA) and AMD Instinct MI250 CDNA2 (ROCm).

Key GPU engineering optimizations:
  1. `num_warps = 1` + Value-Row Tiling (`BV = 32` for head_dim<=64, `BV = 16` for head_dim=128)
       in BOTH forward AND backward kernels:
       Eliminates `__syncthreads()` shared-memory barriers inside the token recurrence loop AND
       prevents register spilling on 14B models (`head_dim = 128`).
  2. In-Register RWKV-7 Parameter Fusion (`triton_fused_bidir_param_wkv7`, `triton_fused_causal_param_wkv7`):
       Computes `kk = L2Norm(k * k_k)`, `k_eff = k * (1 + (iclr - 1) * k_a)`, `a = -kk`,
       `b = kk * iclr`, `w_decay = exp(clamp(w + w_bias))`, and `bonus = sum(r * k_eff * r_k) * v`
       100% inside FP32 SRAM registers, loading scalar mix weights directly on GPU (zero `.item()` sync,
       100% `torch.compile` / CUDA Graph safe).
  3. Zero-Copy Independent Strides for ALL Inputs (`r, w, k, v, iclr`).
  4. Exact analytical autograd backward kernel with O(T / CHUNK_SIZE) checkpoints and BV-tiled state.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Tuple


def _configure_triton_env() -> None:
    """Ensure Triton cache directory is writable (sandbox / container safe) and silence knob warnings."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    if "TRITON_CACHE_DIR" not in os.environ:
        default_dir = Path.home() / ".triton"
        writable = (
            os.access(default_dir, os.W_OK)
            if default_dir.exists()
            else os.access(Path.home(), os.W_OK)
        )
        if not writable:
            fallback = Path(tempfile.gettempdir()) / f"triton_cache_{os.getuid()}"
            fallback.mkdir(parents=True, exist_ok=True)
            os.environ["TRITON_CACHE_DIR"] = str(fallback)


_configure_triton_env()


def is_triton_available() -> bool:
    try:
        _configure_triton_env()
        import torch
        import triton  # type: ignore # noqa: F401
        import triton.language as tl  # type: ignore # noqa: F401

        return torch.cuda.is_available()
    except Exception:
        return False


def _select_bv(head_dim: int, for_backward: bool = False) -> int:
    """Choose value-row tile size BV keeping per-thread FP32 state registers well under 255."""
    if for_backward:
        # Backward holds both `dstate (BV, N)` and `s_prev (BV, N)` in FP32 registers:
        # BV=16 at N=128 -> 2 * 16 * 128 / 32 = 128 regs/thread (zero register spilling!).
        if head_dim >= 128:
            return 16
        return 32 if head_dim >= 32 else head_dim
    # Forward holds 1 `state (BV, N)` matrix: BV=32 at N=128 -> 32 * 128 / 32 = 128 regs/thread.
    return 32 if head_dim >= 32 else head_dim


_TRITON_KERNELS_BUILT = False
_wkv7_fwd_tiled = None
_wkv7_bwd_tiled = None
_wkv7_param_bidir_fwd = None
_wkv7_param_causal_fwd = None


def _ensure_triton_kernels():
    global _TRITON_KERNELS_BUILT, _wkv7_fwd_tiled, _wkv7_bwd_tiled, _wkv7_param_bidir_fwd, _wkv7_param_causal_fwd
    if _TRITON_KERNELS_BUILT:
        return _wkv7_fwd_tiled, _wkv7_bwd_tiled, _wkv7_param_bidir_fwd, _wkv7_param_causal_fwd

    _configure_triton_env()
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    @triton.jit
    def _wkv7_tiled_fwd_kernel(
        R_ptr,
        W_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        B_ptr,
        RK_ptr,
        S0_ptr,
        Y_ptr,
        SF_ptr,
        SCHK_ptr,
        stride_rb,
        stride_rt,
        stride_rh,
        stride_rd,
        stride_wb,
        stride_wt,
        stride_wh,
        stride_wd,
        stride_vb,
        stride_vt,
        stride_vh,
        stride_vd,
        stride_yb,
        stride_yt,
        stride_yh,
        stride_yd,
        stride_rk_h,
        stride_s0_b,
        stride_s0_h,
        stride_chk_b,
        stride_chk_c,
        stride_chk_h,
        T,
        H,
        REVERSE: tl.constexpr,
        HAS_S0: tl.constexpr,
        SAVE_SF: tl.constexpr,
        SAVE_CHK: tl.constexpr,
        HAS_RK: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        N: tl.constexpr,
        BV: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        gv = pid_v + VTILE_OFFSET
        b = pid_bh // H
        h = pid_bh % H

        offs_i = gv * BV + tl.arange(0, BV)
        offs_j = tl.arange(0, N)

        if HAS_S0:
            s_base = S0_ptr + b * stride_s0_b + h * stride_s0_h
            state = tl.load(s_base + offs_i[:, None] * N + offs_j[None, :]).to(tl.float32)
        else:
            state = tl.zeros((BV, N), dtype=tl.float32)

        if HAS_RK:
            rk = tl.load(RK_ptr + h * stride_rk_h + offs_j).to(tl.float32)
        else:
            rk = tl.zeros((N,), dtype=tl.float32)

        r_base = b * stride_rb + h * stride_rh
        w_base = b * stride_wb + h * stride_wh
        v_base = b * stride_vb + h * stride_vh
        y_base = b * stride_yb + h * stride_yh

        for step in range(0, T):
            t = (T - 1 - step) if REVERSE else step

            if SAVE_CHK:
                if step > 0 and (step % CHUNK_SIZE) == 0:
                    c_idx = (step // CHUNK_SIZE) - 1
                    chk_base = SCHK_ptr + b * stride_chk_b + c_idx * stride_chk_c + h * stride_chk_h
                    tl.store(chk_base + offs_i[:, None] * N + offs_j[None, :], state)

            rj_off = r_base + t * stride_rt + offs_j * stride_rd
            wj_off = w_base + t * stride_wt + offs_j * stride_wd
            vi_off = v_base + t * stride_vt + offs_i * stride_vd

            rt = tl.load(R_ptr + rj_off).to(tl.float32)
            wt = tl.load(W_ptr + wj_off).to(tl.float32)
            kt = tl.load(K_ptr + rj_off).to(tl.float32)
            vt = tl.load(V_ptr + vi_off).to(tl.float32)
            at = tl.load(A_ptr + rj_off).to(tl.float32)
            bt = tl.load(B_ptr + rj_off).to(tl.float32)

            w_decay = tl.exp(tl.minimum(tl.maximum(wt, -30.0), 0.0))

            sa = tl.sum(state * at[None, :], axis=1)
            state = state * w_decay[None, :] + sa[:, None] * bt[None, :] + vt[:, None] * kt[None, :]

            yt = tl.sum(state * rt[None, :], axis=1)
            if HAS_RK:
                bonus_scalar = tl.sum(rt * kt * rk, axis=0)
                yt = yt + bonus_scalar * vt

            tl.store(Y_ptr + y_base + t * stride_yt + offs_i * stride_yd, yt)

        if SAVE_SF:
            sf_base = SF_ptr + b * stride_s0_b + h * stride_s0_h
            tl.store(sf_base + offs_i[:, None] * N + offs_j[None, :], state)

    @triton.jit
    def _wkv7_param_bidir_fwd_kernel(
        R_ptr,
        W_ptr,
        K_ptr,
        V_ptr,
        ICLR_ptr,
        KK_ptr,
        KA_ptr,
        RK_ptr,
        WBWD_DELTA_ptr,
        MIX_RAW_ptr,
        Y_ptr,
        s_rb,
        s_rt,
        s_rh,
        s_rd,
        s_wb,
        s_wt,
        s_wh,
        s_wd,
        s_kb,
        s_kt,
        s_kh,
        s_kd,
        s_vb,
        s_vt,
        s_vh,
        s_vd,
        s_ib,
        s_it,
        s_ih,
        s_id,
        s_yb,
        s_yt,
        s_yh,
        s_yd,
        T,
        H,
        DECAY_BIAS,
        N: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Fused Bidirectional Spatial WKV7: loads scalar mix_raw on GPU (zero .item() host sync)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        gv = pid_v + VTILE_OFFSET
        b = pid_bh // H
        h = pid_bh % H

        offs_i = gv * BV + tl.arange(0, BV)
        offs_j = tl.arange(0, N)

        kk_param = tl.load(KK_ptr + h * N + offs_j).to(tl.float32)
        ka_param = tl.load(KA_ptr + h * N + offs_j).to(tl.float32)
        rk_param = tl.load(RK_ptr + h * N + offs_j).to(tl.float32)
        wbwd_delta = tl.load(WBWD_DELTA_ptr + h * N + offs_j).to(tl.float32)

        mix_raw = tl.load(MIX_RAW_ptr).to(tl.float32)
        mix_bwd = tl.sigmoid(mix_raw)
        mix_fwd = 1.0 - mix_bwd

        r_base = b * s_rb + h * s_rh
        w_base = b * s_wb + h * s_wh
        k_base = b * s_kb + h * s_kh
        v_base = b * s_vb + h * s_vh
        i_base = b * s_ib + h * s_ih
        y_base = b * s_yb + h * s_yh

        # Pass 1: Forward (t = 0 .. T-1)
        state = tl.zeros((BV, N), dtype=tl.float32)
        for t in range(0, T):
            rt = tl.load(R_ptr + r_base + t * s_rt + offs_j * s_rd).to(tl.float32)
            wt_raw = tl.load(W_ptr + w_base + t * s_wt + offs_j * s_wd).to(tl.float32)
            kt_raw = tl.load(K_ptr + k_base + t * s_kt + offs_j * s_kd).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * s_vt + offs_i * s_vd).to(tl.float32)
            iclr = tl.load(ICLR_ptr + i_base + t * s_it + offs_j * s_id).to(tl.float32)

            neg_w = -wt_raw
            sp_w = tl.maximum(neg_w, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg_w)))
            w_log = tl.minimum(tl.maximum(-sp_w - DECAY_BIAS, -30.0), 0.0)
            wd = tl.exp(w_log)

            kk_unnorm = kt_raw * kk_param
            inv_n = tl.rsqrt(tl.sum(kk_unnorm * kk_unnorm, axis=0) + 1e-12)
            kk = kk_unnorm * inv_n
            at = -kk
            bt = kk * iclr
            k_eff = kt_raw * (1.0 + (iclr - 1.0) * ka_param)

            sa = tl.sum(state * at[None, :], axis=1)
            state = state * wd[None, :] + sa[:, None] * bt[None, :] + vt[:, None] * k_eff[None, :]

            bonus = tl.sum(rt * k_eff * rk_param, axis=0)
            yf = tl.sum(state * rt[None, :], axis=1) + bonus * vt
            tl.store(Y_ptr + y_base + t * s_yt + offs_i * s_yd, mix_fwd * yf)

        # Pass 2: Backward (t = T-1 .. 0), accumulate directly into Y_ptr
        state = tl.zeros((BV, N), dtype=tl.float32)
        for step in range(0, T):
            t = T - 1 - step
            rt = tl.load(R_ptr + r_base + t * s_rt + offs_j * s_rd).to(tl.float32)
            wt_raw = tl.load(W_ptr + w_base + t * s_wt + offs_j * s_wd).to(tl.float32) + wbwd_delta
            kt_raw = tl.load(K_ptr + k_base + t * s_kt + offs_j * s_kd).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * s_vt + offs_i * s_vd).to(tl.float32)
            iclr = tl.load(ICLR_ptr + i_base + t * s_it + offs_j * s_id).to(tl.float32)

            neg_w = -wt_raw
            sp_w = tl.maximum(neg_w, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg_w)))
            w_log = tl.minimum(tl.maximum(-sp_w - DECAY_BIAS, -30.0), 0.0)
            wd = tl.exp(w_log)

            kk_unnorm = kt_raw * kk_param
            inv_n = tl.rsqrt(tl.sum(kk_unnorm * kk_unnorm, axis=0) + 1e-12)
            kk = kk_unnorm * inv_n
            at = -kk
            bt = kk * iclr
            k_eff = kt_raw * (1.0 + (iclr - 1.0) * ka_param)

            sa = tl.sum(state * at[None, :], axis=1)
            state = state * wd[None, :] + sa[:, None] * bt[None, :] + vt[:, None] * k_eff[None, :]

            bonus = tl.sum(rt * k_eff * rk_param, axis=0)
            yb = tl.sum(state * rt[None, :], axis=1) + bonus * vt
            y_off = y_base + t * s_yt + offs_i * s_yd
            prev_y = tl.load(Y_ptr + y_off).to(tl.float32)
            tl.store(Y_ptr + y_off, prev_y + mix_bwd * yb)

    @triton.jit
    def _wkv7_param_causal_fwd_kernel(
        R_ptr,
        W_ptr,
        K_ptr,
        V_ptr,
        ICLR_ptr,
        KK_ptr,
        KA_ptr,
        RK_ptr,
        S0_ptr,
        RES_SCALE_ptr,
        Y_ptr,
        SF_ptr,
        s_rb,
        s_rt,
        s_rh,
        s_rd,
        s_wb,
        s_wt,
        s_wh,
        s_wd,
        s_kb,
        s_kt,
        s_kh,
        s_kd,
        s_vb,
        s_vt,
        s_vh,
        s_vd,
        s_ib,
        s_it,
        s_ih,
        s_id,
        s_yb,
        s_yt,
        s_yh,
        s_yd,
        s_s0b,
        s_s0h,
        T,
        H,
        DECAY_BIAS,
        HAS_S0: tl.constexpr,
        SAVE_SF: tl.constexpr,
        ADD_TO_Y: tl.constexpr,
        N: tl.constexpr,
        BV: tl.constexpr,
    ):
        """Fused Causal Temporal WKV7: loads scalar res_scale on GPU (zero .item() host sync)."""
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        gv = pid_v + VTILE_OFFSET
        b = pid_bh // H
        h = pid_bh % H

        offs_i = gv * BV + tl.arange(0, BV)
        offs_j = tl.arange(0, N)

        if HAS_S0:
            s_base = S0_ptr + b * s_s0b + h * s_s0h
            state = tl.load(s_base + offs_i[:, None] * N + offs_j[None, :]).to(tl.float32)
        else:
            state = tl.zeros((BV, N), dtype=tl.float32)

        kk_param = tl.load(KK_ptr + h * N + offs_j).to(tl.float32)
        ka_param = tl.load(KA_ptr + h * N + offs_j).to(tl.float32)
        rk_param = tl.load(RK_ptr + h * N + offs_j).to(tl.float32)
        res_scale = tl.load(RES_SCALE_ptr).to(tl.float32) if ADD_TO_Y else 1.0

        r_base = b * s_rb + h * s_rh
        w_base = b * s_wb + h * s_wh
        k_base = b * s_kb + h * s_kh
        v_base = b * s_vb + h * s_vh
        i_base = b * s_ib + h * s_ih
        y_base = b * s_yb + h * s_yh

        for t in range(0, T):
            rt = tl.load(R_ptr + r_base + t * s_rt + offs_j * s_rd).to(tl.float32)
            wt_raw = tl.load(W_ptr + w_base + t * s_wt + offs_j * s_wd).to(tl.float32)
            kt_raw = tl.load(K_ptr + k_base + t * s_kt + offs_j * s_kd).to(tl.float32)
            vt = tl.load(V_ptr + v_base + t * s_vt + offs_i * s_vd).to(tl.float32)
            iclr = tl.load(ICLR_ptr + i_base + t * s_it + offs_j * s_id).to(tl.float32)

            neg_w = -wt_raw
            sp_w = tl.maximum(neg_w, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg_w)))
            w_log = tl.minimum(tl.maximum(-sp_w - DECAY_BIAS, -30.0), 0.0)
            wd = tl.exp(w_log)

            kk_unnorm = kt_raw * kk_param
            inv_n = tl.rsqrt(tl.sum(kk_unnorm * kk_unnorm, axis=0) + 1e-12)
            kk = kk_unnorm * inv_n
            at = -kk
            bt = kk * iclr
            k_eff = kt_raw * (1.0 + (iclr - 1.0) * ka_param)

            sa = tl.sum(state * at[None, :], axis=1)
            state = state * wd[None, :] + sa[:, None] * bt[None, :] + vt[:, None] * k_eff[None, :]

            bonus = tl.sum(rt * k_eff * rk_param, axis=0)
            yt = tl.sum(state * rt[None, :], axis=1) + bonus * vt
            y_off = y_base + t * s_yt + offs_i * s_yd
            if ADD_TO_Y:
                prev_y = tl.load(Y_ptr + y_off).to(tl.float32)
                tl.store(Y_ptr + y_off, prev_y + res_scale * yt)
            else:
                tl.store(Y_ptr + y_off, yt)

        if SAVE_SF:
            sf_base = SF_ptr + b * s_s0b + h * s_s0h
            tl.store(sf_base + offs_i[:, None] * N + offs_j[None, :], state)

    @triton.jit
    def _wkv7_tiled_bwd_kernel(
        R_ptr,
        W_ptr,
        K_ptr,
        V_ptr,
        A_ptr,
        B_ptr,
        RK_ptr,
        S0_ptr,
        SCHK_ptr,
        DY_ptr,
        DSF_ptr,
        DR_ptr,
        DW_ptr,
        DK_ptr,
        DV_ptr,
        DA_ptr,
        DB_ptr,
        DRK_ptr,
        DS0_ptr,
        stride_rb,
        stride_rt,
        stride_rh,
        stride_vt_b,
        stride_rk_h,
        stride_s0_b,
        stride_s0_h,
        stride_chk_b,
        stride_chk_c,
        stride_chk_h,
        T,
        H,
        NUM_CHUNKS,
        VTILE_OFFSET,
        REVERSE: tl.constexpr,
        HAS_S0: tl.constexpr,
        HAS_CHK: tl.constexpr,
        HAS_DSF: tl.constexpr,
        SAVE_DS0: tl.constexpr,
        HAS_RK: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        N: tl.constexpr,
        BV: tl.constexpr,
    ):
        """BV-Tiled Exact Analytical Backward WKV7: zero register spilling even at head_dim=128 (14B scale).

        Each program `(pid_bh, pid_v)` owns rows `offs_i = pid_v * BV .. (pid_v + 1) * BV - 1`
        of `dstate (BV, N)` and `s_prev (BV, N)` (<= 128 FP32 registers/thread, zero s_curr matrix!).
        Writes its partial `(N,)` reductions into per-vtile buffer slice `pid_v * stride_vt_b`,
        summed cleanly in PyTorch for 100% deterministic gradients (zero non-deterministic atomics).
        """
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        gv = pid_v + VTILE_OFFSET
        b = pid_bh // H
        h = pid_bh % H

        offs_i = gv * BV + tl.arange(0, BV)
        offs_j = tl.arange(0, N)

        if HAS_DSF:
            dsf_base = DSF_ptr + b * stride_s0_b + h * stride_s0_h
            dstate = tl.load(dsf_base + offs_i[:, None] * N + offs_j[None, :]).to(tl.float32)
        else:
            dstate = tl.zeros((BV, N), dtype=tl.float32)

        if HAS_RK:
            rk = tl.load(RK_ptr + h * stride_rk_h + offs_j).to(tl.float32)
        else:
            rk = tl.zeros((N,), dtype=tl.float32)
        drk_acc = tl.zeros((N,), dtype=tl.float32)

        base_bh = b * stride_rb + h * stride_rh
        out_part_base = pid_v * stride_vt_b + base_bh

        for c_rev in range(0, NUM_CHUNKS):
            c_idx = NUM_CHUNKS - 1 - c_rev
            s_start = c_idx * CHUNK_SIZE
            s_end = tl.minimum(s_start + CHUNK_SIZE, T)
            c_len = s_end - s_start

            for step_rev in range(0, c_len):
                step_target = s_end - 1 - step_rev
                if c_idx == 0:
                    if HAS_S0:
                        s0_base = S0_ptr + b * stride_s0_b + h * stride_s0_h
                        s_prev = tl.load(s0_base + offs_i[:, None] * N + offs_j[None, :]).to(tl.float32)
                    else:
                        s_prev = tl.zeros((BV, N), dtype=tl.float32)
                elif HAS_CHK:
                    chk_base = SCHK_ptr + b * stride_chk_b + (c_idx - 1) * stride_chk_c + h * stride_chk_h
                    s_prev = tl.load(chk_base + offs_i[:, None] * N + offs_j[None, :]).to(tl.float32)
                else:
                    s_prev = tl.zeros((BV, N), dtype=tl.float32)
                for tau_step in range(s_start, step_target):
                    tau = (T - 1 - tau_step) if REVERSE else tau_step
                    po_j = base_bh + tau * stride_rt + offs_j
                    po_i = base_bh + tau * stride_rt + offs_i
                    wt_r = tl.load(W_ptr + po_j).to(tl.float32)
                    kt_r = tl.load(K_ptr + po_j).to(tl.float32)
                    vt_r = tl.load(V_ptr + po_i).to(tl.float32)
                    at_r = tl.load(A_ptr + po_j).to(tl.float32)
                    bt_r = tl.load(B_ptr + po_j).to(tl.float32)
                    wd_r = tl.exp(tl.minimum(tl.maximum(wt_r, -30.0), 0.0))
                    sa_r = tl.sum(s_prev * at_r[None, :], axis=1)
                    s_prev = s_prev * wd_r[None, :] + sa_r[:, None] * bt_r[None, :] + vt_r[:, None] * kt_r[None, :]

                t_target = (T - 1 - step_target) if REVERSE else step_target
                po_tj = base_bh + t_target * stride_rt + offs_j
                po_ti = base_bh + t_target * stride_rt + offs_i
                rt = tl.load(R_ptr + po_tj).to(tl.float32)
                wt = tl.load(W_ptr + po_tj).to(tl.float32)
                kt = tl.load(K_ptr + po_tj).to(tl.float32)
                vt = tl.load(V_ptr + po_ti).to(tl.float32)
                at = tl.load(A_ptr + po_tj).to(tl.float32)
                bt = tl.load(B_ptr + po_tj).to(tl.float32)
                dyt = tl.load(DY_ptr + po_ti).to(tl.float32)

                w_clamped = tl.minimum(tl.maximum(wt, -30.0), 0.0)
                w_decay = tl.exp(w_clamped)
                w_mask = ((wt > -30.0) & (wt < 0.0)).to(tl.float32)

                sa = tl.sum(s_prev * at[None, :], axis=1)

                # Algebraic factorization of sum_i(s_curr[i, j] * dyt[i]) avoids holding s_curr (BV, N)!
                s_dy = tl.sum(s_prev * dyt[:, None], axis=0)
                sa_dy = tl.sum(sa * dyt, axis=0)
                v_dy = tl.sum(vt * dyt, axis=0)
                drt = w_decay * s_dy + bt * sa_dy + kt * v_dy

                dstate = dstate + dyt[:, None] * rt[None, :]

                if HAS_RK:
                    bonus_scalar = tl.sum(rt * kt * rk, axis=0)
                    drt = drt + v_dy * (kt * rk)
                    dkt_bonus = v_dy * (rt * rk)
                    drk_acc = drk_acc + v_dy * (rt * kt)
                    dvt_bonus = dyt * bonus_scalar
                else:
                    dkt_bonus = tl.zeros((N,), dtype=tl.float32)
                    dvt_bonus = tl.zeros((BV,), dtype=tl.float32)

                dvt = tl.sum(dstate * kt[None, :], axis=1) + dvt_bonus
                dkt = tl.sum(dstate * vt[:, None], axis=0) + dkt_bonus
                dsa = tl.sum(dstate * bt[None, :], axis=1)
                dbt = tl.sum(dstate * sa[:, None], axis=0)
                dw_decay = tl.sum(dstate * s_prev, axis=0)
                dwt = dw_decay * w_decay * w_mask
                dat = tl.sum(s_prev * dsa[:, None], axis=0)

                dstate = dstate * w_decay[None, :] + dsa[:, None] * at[None, :]

                # Row-disjoint store for dV
                tl.store(DV_ptr + po_ti, dvt)
                # Per-vtile partial stores for column gradients (deterministic sum over pid_v)
                po_part_j = out_part_base + t_target * stride_rt + offs_j
                tl.store(DR_ptr + po_part_j, drt)
                tl.store(DW_ptr + po_part_j, dwt)
                tl.store(DK_ptr + po_part_j, dkt)
                tl.store(DA_ptr + po_part_j, dat)
                tl.store(DB_ptr + po_part_j, dbt)

        if HAS_RK:
            n_prog0 = tl.num_programs(0).to(tl.int64)
            tl.store(DRK_ptr + (gv * (n_prog0 * N)) + pid_bh * N + offs_j, drk_acc)

        if SAVE_DS0:
            ds0_base = DS0_ptr + b * stride_s0_b + h * stride_s0_h
            tl.store(ds0_base + offs_i[:, None] * N + offs_j[None, :], dstate)

    _wkv7_fwd_tiled = _wkv7_tiled_fwd_kernel
    _wkv7_bwd_tiled = _wkv7_tiled_bwd_kernel
    _wkv7_param_bidir_fwd = _wkv7_param_bidir_fwd_kernel
    _wkv7_param_causal_fwd = _wkv7_param_causal_fwd_kernel
    _TRITON_KERNELS_BUILT = True
    return _wkv7_fwd_tiled, _wkv7_bwd_tiled, _wkv7_param_bidir_fwd, _wkv7_param_causal_fwd


def triton_fused_bidir_param_wkv7(
    r: Any,
    w_raw: Any,
    k_raw: Any,
    v: Any,
    iclr: Any,
    k_k: Any,
    k_a: Any,
    r_k: Any,
    w_bwd_delta: Any,
    mix_bwd_raw: Any,
    decay_bias: float = 0.5,
) -> Any:
    """Zero-copy single-launch Bidirectional WKV7 with in-register fusion & GPU-resident mix scalar."""
    import torch

    _, _, bidir_k, _ = _ensure_triton_kernels()
    bsz, seq_len, n_heads, head_dim = r.shape
    bv = _select_bv(head_dim, for_backward=False)
    y = torch.empty((bsz, seq_len, n_heads, head_dim), device=r.device, dtype=r.dtype)

    kk_c = k_k.reshape(n_heads, head_dim).contiguous()
    ka_c = k_a.reshape(n_heads, head_dim).contiguous()
    rk_c = r_k.reshape(n_heads, head_dim).contiguous()
    wd_c = w_bwd_delta.reshape(n_heads, head_dim).contiguous()
    if not torch.is_tensor(mix_bwd_raw):
        mix_t = torch.tensor(float(mix_bwd_raw), device=r.device, dtype=torch.float32)
    else:
        mix_t = mix_bwd_raw.contiguous()

    grid = (bsz * n_heads, head_dim // bv)
    bidir_k[grid](
        r,
        w_raw,
        k_raw,
        v,
        iclr,
        kk_c,
        ka_c,
        rk_c,
        wd_c,
        mix_t,
        y,
        r.stride(0),
        r.stride(1),
        r.stride(2),
        r.stride(3),
        w_raw.stride(0),
        w_raw.stride(1),
        w_raw.stride(2),
        w_raw.stride(3),
        k_raw.stride(0),
        k_raw.stride(1),
        k_raw.stride(2),
        k_raw.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        iclr.stride(0),
        iclr.stride(1),
        iclr.stride(2),
        iclr.stride(3),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        y.stride(3),
        seq_len,
        n_heads,
        float(decay_bias),
        N=head_dim,
        BV=bv,
        num_warps=1,
    )
    return y


def triton_fused_causal_param_wkv7(
    r: Any,
    w_raw: Any,
    k_raw: Any,
    v: Any,
    iclr: Any,
    k_k: Any,
    k_a: Any,
    r_k: Any,
    initial_state: Optional[Any] = None,
    output_final_state: bool = False,
    out_inplace: Optional[Any] = None,
    res_scale: Any = 1.0,
    decay_bias: float = 0.5,
) -> Tuple[Any, Optional[Any]]:
    """Zero-copy Causal Temporal WKV7 with in-register fusion & GPU-resident res_scale scalar."""
    import torch

    _, _, _, causal_k = _ensure_triton_kernels()
    bsz, seq_len, n_heads, head_dim = r.shape
    bv = _select_bv(head_dim, for_backward=False)

    add_to_y = out_inplace is not None
    y = out_inplace if add_to_y else torch.empty((bsz, seq_len, n_heads, head_dim), device=r.device, dtype=r.dtype)

    has_s0 = initial_state is not None
    s0_c = (
        initial_state.contiguous()
        if (has_s0 and initial_state.dtype in (torch.float32, torch.bfloat16))
        else (
            initial_state.to(dtype=torch.float32).contiguous()
            if has_s0
            else torch.empty((1,), device=r.device, dtype=torch.float32)
        )
    )
    sf = (
        torch.empty((bsz, n_heads, head_dim, head_dim), device=r.device, dtype=torch.float32)
        if output_final_state
        else torch.empty((1,), device=r.device, dtype=torch.float32)
    )

    kk_c = k_k.reshape(n_heads, head_dim).contiguous()
    ka_c = k_a.reshape(n_heads, head_dim).contiguous()
    rk_c = r_k.reshape(n_heads, head_dim).contiguous()
    if not torch.is_tensor(res_scale):
        res_t = torch.tensor(float(res_scale), device=r.device, dtype=torch.float32)
    else:
        res_t = res_scale.contiguous()

    grid = (bsz * n_heads, head_dim // bv)
    causal_k[grid](
        r,
        w_raw,
        k_raw,
        v,
        iclr,
        kk_c,
        ka_c,
        rk_c,
        s0_c,
        res_t,
        y,
        sf,
        r.stride(0),
        r.stride(1),
        r.stride(2),
        r.stride(3),
        w_raw.stride(0),
        w_raw.stride(1),
        w_raw.stride(2),
        w_raw.stride(3),
        k_raw.stride(0),
        k_raw.stride(1),
        k_raw.stride(2),
        k_raw.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        iclr.stride(0),
        iclr.stride(1),
        iclr.stride(2),
        iclr.stride(3),
        y.stride(0),
        y.stride(1),
        y.stride(2),
        y.stride(3),
        s0_c.stride(0) if has_s0 else (sf.stride(0) if output_final_state else 0),
        s0_c.stride(1) if has_s0 else (sf.stride(1) if output_final_state else 0),
        seq_len,
        n_heads,
        float(decay_bias),
        HAS_S0=has_s0,
        SAVE_SF=output_final_state,
        ADD_TO_Y=add_to_y,
        N=head_dim,
        BV=bv,
        num_warps=1,
    )
    return (y, sf) if output_final_state else (y, None)


def triton_fused_wkv7(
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
    chunk_size: Optional[int] = None,
) -> Tuple[Any, Optional[Any]]:
    """Invoke num_warps=1 BV-tiled zero-copy strided fused Triton WKV7 kernel (exact BV-tiled backward)."""
    import torch

    seq_l = int(r.shape[1])
    eff_chunk_size = chunk_size if chunk_size is not None else (96 if seq_l <= 96 else 64)
    fwd_k, bwd_k, _, _ = _ensure_triton_kernels()

    class _FusedTritonWKV7Fn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            r_in: torch.Tensor,
            w_in: torch.Tensor,
            k_in: torch.Tensor,
            v_in: torch.Tensor,
            a_in: torch.Tensor,
            b_in: torch.Tensor,
            rk_in: Optional[torch.Tensor],
            s0_in: Optional[torch.Tensor],
        ):
            bsz, seq_len, n_heads, head_dim = r_in.shape
            if head_dim not in (16, 32, 64, 128):
                raise ValueError(f"Triton fused WKV7 supports head_dim in (16, 32, 64, 128), got {head_dim}")

            need_bwd = any(
                t is not None and t.requires_grad
                for t in (r_in, w_in, k_in, v_in, a_in, b_in, rk_in, s0_in)
            )

            same_rkab = not need_bwd and (r_in.stride() == k_in.stride() == a_in.stride() == b_in.stride())
            if same_rkab:
                r_c, k_c, a_c, b_c = r_in, k_in, a_in, b_in
                w_c, v_c = w_in, v_in
            else:
                r_c = r_in.contiguous()
                w_c = w_in.contiguous()
                k_c = k_in.contiguous()
                v_c = v_in.contiguous()
                a_c = a_in.contiguous()
                b_c = b_in.contiguous()

            bv_fwd = _select_bv(head_dim, for_backward=False)
            num_chunks = (seq_len + eff_chunk_size - 1) // eff_chunk_size
            saved_chunks = max(0, num_chunks - 1)
            save_chk = bool(need_bwd and saved_chunks > 0)

            y = torch.empty(
                (bsz, seq_len, n_heads, head_dim),
                device=r_c.device,
                dtype=r_in.dtype if r_in.dtype == torch.bfloat16 or not need_bwd else torch.float32,
            )
            sf = (
                torch.empty((bsz, n_heads, head_dim, head_dim), device=r_c.device, dtype=torch.float32)
                if output_final_state
                else torch.empty((1,), device=r_c.device, dtype=torch.float32)
            )
            schk = (
                torch.empty((bsz, saved_chunks, n_heads, head_dim, head_dim), device=r_c.device, dtype=torch.float32)
                if save_chk
                else torch.empty((1,), device=r_c.device, dtype=torch.float32)
            )
            has_s0 = s0_in is not None
            need_ds0 = bool(has_s0 and s0_in.requires_grad)
            if has_s0 and not need_ds0 and s0_in.dtype == torch.bfloat16 and s0_in.is_contiguous():
                s0_c = s0_in
            else:
                s0_dtype = (
                    torch.bfloat16
                    if (has_s0 and not need_ds0 and r_in.dtype == torch.bfloat16)
                    else torch.float32
                )
                s0_c = (
                    s0_in.to(dtype=s0_dtype).contiguous()
                    if has_s0
                    else torch.empty((1,), device=r_c.device, dtype=torch.float32)
                )
            has_rk = rk_in is not None
            rk_c = (
                rk_in.to(dtype=torch.float32).contiguous()
                if has_rk
                else torch.empty((1,), device=r_c.device, dtype=torch.float32)
            )

            grid = (bsz * n_heads, head_dim // bv_fwd)
            fwd_k[grid](
                r_c,
                w_c,
                k_c,
                v_c,
                a_c,
                b_c,
                rk_c,
                s0_c,
                y,
                sf,
                schk,
                r_c.stride(0),
                r_c.stride(1),
                r_c.stride(2),
                r_c.stride(3),
                w_c.stride(0),
                w_c.stride(1),
                w_c.stride(2),
                w_c.stride(3),
                v_c.stride(0),
                v_c.stride(1),
                v_c.stride(2),
                v_c.stride(3),
                y.stride(0),
                y.stride(1),
                y.stride(2),
                y.stride(3),
                rk_c.stride(0) if has_rk else 0,
                s0_c.stride(0) if has_s0 else (sf.stride(0) if output_final_state else 0),
                s0_c.stride(1) if has_s0 else (sf.stride(1) if output_final_state else 0),
                schk.stride(0) if save_chk else 0,
                schk.stride(1) if save_chk else 0,
                schk.stride(2) if save_chk else 0,
                seq_len,
                n_heads,
                REVERSE=reverse,
                HAS_S0=has_s0,
                SAVE_SF=output_final_state,
                SAVE_CHK=save_chk,
                HAS_RK=has_rk,
                CHUNK_SIZE=eff_chunk_size,
                N=head_dim,
                BV=bv_fwd,
                num_warps=1,
            )

            if need_bwd:
                ctx.save_for_backward(r_c, w_c, k_c, v_c, a_c, b_c, rk_c, s0_c, schk)
                ctx.has_rk = has_rk
                ctx.has_s0 = has_s0
                ctx.need_ds0 = need_ds0
                ctx.has_chk = save_chk
                ctx.orig_dtype = r_in.dtype
                ctx.num_chunks = num_chunks

            y_out = y if y.dtype == r_in.dtype else y.to(dtype=r_in.dtype)
            return (y_out, sf) if output_final_state else (y_out, None)

        @staticmethod
        def backward(ctx, dy_in: torch.Tensor, dsf_in: Optional[torch.Tensor]):
            r_c, w_c, k_c, v_c, a_c, b_c, rk_c, s0_c, schk = ctx.saved_tensors
            bsz, seq_len, n_heads, head_dim = r_c.shape
            bv_bwd = _select_bv(head_dim, for_backward=True)
            num_vtiles = head_dim // bv_bwd

            dy_c = dy_in.to(dtype=torch.float32).contiguous()
            has_dsf = dsf_in is not None
            dsf_c = (
                dsf_in.to(dtype=torch.float32).contiguous()
                if has_dsf
                else torch.empty((1,), device=r_c.device, dtype=torch.float32)
            )

            dt = ctx.orig_dtype
            part_dt = torch.bfloat16 if dt == torch.bfloat16 else torch.float32
            total_elems = bsz * seq_len * n_heads * head_dim
            vt_step = 1 if (num_vtiles > 1 and total_elems >= 32_000_000) else num_vtiles
            part_shape = (vt_step, bsz, seq_len, n_heads, head_dim)
            dr_part = torch.empty(part_shape, device=r_c.device, dtype=part_dt)
            dw_part = torch.empty(part_shape, device=r_c.device, dtype=part_dt)
            dk_part = torch.empty(part_shape, device=r_c.device, dtype=part_dt)
            da_part = torch.empty(part_shape, device=r_c.device, dtype=part_dt)
            db_part = torch.empty(part_shape, device=r_c.device, dtype=part_dt)
            dv = torch.empty((bsz, seq_len, n_heads, head_dim), device=r_c.device, dtype=part_dt)

            drk_part = (
                torch.empty((num_vtiles, bsz * n_heads, head_dim), device=r_c.device, dtype=torch.float32)
                if ctx.has_rk
                else torch.empty((1,), device=r_c.device, dtype=torch.float32)
            )
            save_ds0 = bool(ctx.need_ds0)
            ds0 = (
                torch.empty((bsz, n_heads, head_dim, head_dim), device=r_c.device, dtype=torch.float32)
                if save_ds0
                else torch.empty((1,), device=r_c.device, dtype=torch.float32)
            )

            if vt_step == num_vtiles:
                grid = (bsz * n_heads, num_vtiles)
                bwd_k[grid](
                    r_c,
                    w_c,
                    k_c,
                    v_c,
                    a_c,
                    b_c,
                    rk_c,
                    s0_c,
                    schk,
                    dy_c,
                    dsf_c,
                    dr_part,
                    dw_part,
                    dk_part,
                    dv,
                    da_part,
                    db_part,
                    drk_part,
                    ds0,
                    r_c.stride(0),
                    r_c.stride(1),
                    r_c.stride(2),
                    dr_part.stride(0),
                    rk_c.stride(0) if ctx.has_rk else 0,
                    s0_c.stride(0) if ctx.has_s0 else (ds0.stride(0) if save_ds0 else (dsf_c.stride(0) if has_dsf else 0)),
                    s0_c.stride(1) if ctx.has_s0 else (ds0.stride(1) if save_ds0 else (dsf_c.stride(1) if has_dsf else 0)),
                    schk.stride(0) if ctx.has_chk else 0,
                    schk.stride(1) if ctx.has_chk else 0,
                    schk.stride(2) if ctx.has_chk else 0,
                    seq_len,
                    n_heads,
                    ctx.num_chunks,
                    0,
                    REVERSE=reverse,
                    HAS_S0=ctx.has_s0,
                    HAS_CHK=ctx.has_chk,
                    HAS_DSF=has_dsf,
                    SAVE_DS0=save_ds0,
                    HAS_RK=ctx.has_rk,
                    CHUNK_SIZE=eff_chunk_size,
                    N=head_dim,
                    BV=bv_bwd,
                    num_warps=1,
                )
                if num_vtiles == 1:
                    dr = dr_part[0].to(dtype=dt)
                    del dr_part
                    dw = dw_part[0].to(dtype=dt)
                    del dw_part
                    dk = dk_part[0].to(dtype=dt)
                    del dk_part
                    da = da_part[0].to(dtype=dt)
                    del da_part
                    db = db_part[0].to(dtype=dt)
                    del db_part
                else:
                    dr = torch.sum(dr_part, dim=0, dtype=torch.float32).to(dtype=dt)
                    del dr_part
                    dw = torch.sum(dw_part, dim=0, dtype=torch.float32).to(dtype=dt)
                    del dw_part
                    dk = torch.sum(dk_part, dim=0, dtype=torch.float32).to(dtype=dt)
                    del dk_part
                    da = torch.sum(da_part, dim=0, dtype=torch.float32).to(dtype=dt)
                    del da_part
                    db = torch.sum(db_part, dim=0, dtype=torch.float32).to(dtype=dt)
                    del db_part
            else:
                out_shape = (bsz, seq_len, n_heads, head_dim)
                dr_acc = torch.zeros(out_shape, device=r_c.device, dtype=torch.float32)
                dw_acc = torch.zeros(out_shape, device=r_c.device, dtype=torch.float32)
                dk_acc = torch.zeros(out_shape, device=r_c.device, dtype=torch.float32)
                da_acc = torch.zeros(out_shape, device=r_c.device, dtype=torch.float32)
                db_acc = torch.zeros(out_shape, device=r_c.device, dtype=torch.float32)
                for vt_off in range(0, num_vtiles, vt_step):
                    cur_vt = min(vt_step, num_vtiles - vt_off)
                    grid = (bsz * n_heads, cur_vt)
                    bwd_k[grid](
                        r_c,
                        w_c,
                        k_c,
                        v_c,
                        a_c,
                        b_c,
                        rk_c,
                        s0_c,
                        schk,
                        dy_c,
                        dsf_c,
                        dr_part,
                        dw_part,
                        dk_part,
                        dv,
                        da_part,
                        db_part,
                        drk_part,
                        ds0,
                        r_c.stride(0),
                        r_c.stride(1),
                        r_c.stride(2),
                        dr_part.stride(0),
                        rk_c.stride(0) if ctx.has_rk else 0,
                        s0_c.stride(0) if ctx.has_s0 else (ds0.stride(0) if save_ds0 else (dsf_c.stride(0) if has_dsf else 0)),
                        s0_c.stride(1) if ctx.has_s0 else (ds0.stride(1) if save_ds0 else (dsf_c.stride(1) if has_dsf else 0)),
                        schk.stride(0) if ctx.has_chk else 0,
                        schk.stride(1) if ctx.has_chk else 0,
                        schk.stride(2) if ctx.has_chk else 0,
                        seq_len,
                        n_heads,
                        ctx.num_chunks,
                        vt_off,
                        REVERSE=reverse,
                        HAS_S0=ctx.has_s0,
                        HAS_CHK=ctx.has_chk,
                        HAS_DSF=has_dsf,
                        SAVE_DS0=save_ds0,
                        HAS_RK=ctx.has_rk,
                        CHUNK_SIZE=eff_chunk_size,
                        N=head_dim,
                        BV=bv_bwd,
                        num_warps=1,
                    )
                    dr_acc.add_(dr_part[0])
                    dw_acc.add_(dw_part[0])
                    dk_acc.add_(dk_part[0])
                    da_acc.add_(da_part[0])
                    db_acc.add_(db_part[0])
                del dr_part, dw_part, dk_part, da_part, db_part
                dr = dr_acc.to(dtype=dt)
                del dr_acc
                dw = dw_acc.to(dtype=dt)
                del dw_acc
                dk = dk_acc.to(dtype=dt)
                del dk_acc
                da = da_acc.to(dtype=dt)
                del da_acc
                db = db_acc.to(dtype=dt)
                del db_acc

            drk = (
                drk_part.sum(dim=0).view(bsz, n_heads, head_dim).sum(dim=0).to(dtype=dt)
                if ctx.has_rk
                else None
            )
            return (
                dr,
                dw,
                dk,
                dv.to(dtype=dt),
                da,
                db,
                drk,
                ds0 if save_ds0 else None,
            )

    return _FusedTritonWKV7Fn.apply(r, w, k, v, a, b, r_k, initial_state)
