"""SM120 Blackwell Fused Inference Kernels for 14B Spatiotemporal RWKV-7 Video Generation.

Accelerates `SpatioTemporalRWKV7TimeMix` inference on NVIDIA Blackwell SM120 (and Ampere/Ada/Hopper CUDA GPUs):
  1. `triton_chunk16_bidir_2d_wkv7`:
       Chunk-16 (`BC=16, BV=64, num_warps=4`) TensorCore `tl.dot` Bidirectional Spatial WKV7 operating
       DIRECTLY on 5D `[B_outer, H, W, Heads, HeadDim]` for both `row` and `col` scans (zero 2.88 GB/layer
       `.permute().reshape()` / `.contiguous()` DRAM copies, >2.1x faster on SM120).
  2. `triton_chunk16_causal_wkv7`:
       Chunk-16 TensorCore `tl.dot` Causal Temporal WKV7 with FP32 state recurrence, optional `initial_state`,
       optional `output_final_state`, and zero-read in-place residual `v_inplace += res_scale * y_tmp`.
  3. `triton_apply_wan_rope_pair`:
       Single-launch dual-tensor (`r_norm` + `k_norm`) 3D Axial RoPE kernel supporting both `(cos, sin)` tuples
       and complex frequency tensors (`~1.3 ms` vs `24.4 ms`, zero 12.4 GB/layer FP32 allocations).
  4. `triton_fused_3d_token_shift`:
       Direct NDHWC (`[B, T, H, W, D]`) Causal-T / Symmetric-HW `(2, 3, 3)` depthwise 3D token shift + residual
       (`~1.5 ms` vs `8.6 ms` NCDHW cuDNN grouped Conv3d, zero 1.92 GB/layer permute copies).
  5. `triton_fused_groupnorm_gate_scale`:
       Single-pass Per-Head GroupNorm (`ln_x`) + `sigmoid(g_raw)` strided gate + `out_scale` pre-scaling
       before `o_proj` (`~0.9 ms` vs `4.8 ms`).
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Tuple

from models.rwkv_video.triton_fused_wkv7 import (
    _configure_triton_env,
    is_triton_available,
    triton_fused_bidir_param_wkv7,
    triton_fused_causal_param_wkv7,
)


def _dynamo_disable(fn: Callable) -> Callable:
    """Mark custom Triton launch wrappers opaque to TorchDynamo so `torch.compile` compiles surrounding blocks cleanly."""
    try:
        import torch

        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "disable"):
            return torch._dynamo.disable(fn)
    except Exception:
        pass
    return fn


_SM120_KERNELS_BUILT = False
_k_chunk16_bidir = None
_k_chunk16_causal = None
_k_rope_pair = None
_k_shift_3d = None
_k_gn_gate_scale = None


def _ensure_sm120_kernels():
    global _SM120_KERNELS_BUILT, _k_chunk16_bidir, _k_chunk16_causal, _k_rope_pair, _k_shift_3d, _k_gn_gate_scale
    if _SM120_KERNELS_BUILT:
        return _k_chunk16_bidir, _k_chunk16_causal, _k_rope_pair, _k_shift_3d, _k_gn_gate_scale

    _configure_triton_env()
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    @triton.jit
    def _wkv7_chunk16_bidir_tc_kernel(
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
        s_rbo,
        s_rbi,
        s_rt,
        s_rh,
        s_rd,
        s_wbo,
        s_wbi,
        s_wt,
        s_wh,
        s_wd,
        s_kbo,
        s_kbi,
        s_kt,
        s_kh,
        s_kd,
        s_vbo,
        s_vbi,
        s_vt,
        s_vh,
        s_vd,
        s_ibo,
        s_ibi,
        s_it,
        s_ih,
        s_id,
        s_ybo,
        s_ybi,
        s_yt,
        s_yh,
        s_yd,
        B_INNER,
        T_LEN,
        H_HEADS,
        DECAY_BIAS,
        N: tl.constexpr,
        BV: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        b = pid_bh // H_HEADS
        h = pid_bh % H_HEADS
        bo = b // B_INNER
        bi = b % B_INNER

        offs_i = pid_v * BV + tl.arange(0, BV)
        offs_j = tl.arange(0, N)
        offs_c = tl.arange(0, BC)

        kk_param = tl.load(KK_ptr + h * N + offs_j)[None, :].to(tl.float32)
        ka_param = tl.load(KA_ptr + h * N + offs_j)[None, :].to(tl.float32)
        rk_param = tl.load(RK_ptr + h * N + offs_j)[None, :].to(tl.float32)
        wbwd_delta = tl.load(WBWD_DELTA_ptr + h * N + offs_j)[None, :].to(tl.float32)
        mix_bwd = tl.sigmoid(tl.load(MIX_RAW_ptr).to(tl.float32))
        mix_fwd = 1.0 - mix_bwd

        r_base = bo * s_rbo + bi * s_rbi + h * s_rh
        w_base = bo * s_wbo + bi * s_wbi + h * s_wh
        k_base = bo * s_kbo + bi * s_kbi + h * s_kh
        v_base = bo * s_vbo + bi * s_vbi + h * s_vh
        i_base = bo * s_ibo + bi * s_ibi + h * s_ih
        y_base = bo * s_ybo + bi * s_ybi + h * s_yh

        num_chunks = tl.cdiv(T_LEN, BC)
        causal_strict = offs_c[:, None] > offs_c[None, :]
        causal_incl = offs_c[:, None] >= offs_c[None, :]
        eye = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)

        # Pass 1: Forward (t = 0 .. T_LEN - 1)
        state = tl.zeros((BV, N), dtype=tl.float32)
        for c in range(0, num_chunks):
            t_idx = c * BC + offs_c
            mask_t = t_idx < T_LEN

            r_c = tl.load(R_ptr + r_base + t_idx[:, None] * s_rt + offs_j[None, :] * s_rd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            w_raw = tl.load(W_ptr + w_base + t_idx[:, None] * s_wt + offs_j[None, :] * s_wd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            k_raw = tl.load(K_ptr + k_base + t_idx[:, None] * s_kt + offs_j[None, :] * s_kd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            v_c = tl.load(V_ptr + v_base + t_idx[:, None] * s_vt + offs_i[None, :] * s_vd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            iclr = tl.load(ICLR_ptr + i_base + t_idx[:, None] * s_it + offs_j[None, :] * s_id, mask=mask_t[:, None], other=0.0).to(tl.float32)

            neg_w = -w_raw
            sp_w = tl.maximum(neg_w, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg_w)))
            w_log = tl.where(mask_t[:, None], tl.minimum(tl.maximum(-sp_w - DECAY_BIAS, -9.5), 0.0), 0.0)

            kk_un = k_raw * kk_param
            inv_n = tl.rsqrt(tl.sum(kk_un * kk_un, axis=1, keep_dims=True) + 1e-12)
            kk = tl.where(mask_t[:, None], kk_un * inv_n, 0.0)
            a_c = -kk
            b_c = kk * iclr
            k_eff = tl.where(mask_t[:, None], k_raw * (1.0 + (iclr - 1.0) * ka_param), 0.0)

            g_inc = tl.cumsum(w_log, axis=0)
            g_exc = g_inc - w_log
            g_last = tl.sum(tl.where(offs_c[:, None] == (BC - 1), g_inc, 0.0), axis=0)
            g_mid = 0.5 * g_last[None, :]

            # TF32 10-bit mantissa on 16x16 intra-chunk coupling prevents exponential cancellation error
            a_mid = a_c * tl.exp(g_exc - g_mid)
            r_mid = r_c * tl.exp(g_inc - g_mid)
            b_inv = b_c * tl.exp(g_mid - g_inc)
            k_inv = k_eff * tl.exp(g_mid - g_inc)

            M_ba = tl.where(causal_strict, tl.dot(a_mid, tl.trans(b_inv)), 0.0)
            M_ka = tl.where(causal_strict, tl.dot(a_mid, tl.trans(k_inv)), 0.0)
            M_br = tl.where(causal_incl, tl.dot(r_mid, tl.trans(b_inv)), 0.0)
            M_kr = tl.where(causal_incl, tl.dot(r_mid, tl.trans(k_inv)), 0.0)

            M2 = tl.dot(M_ba, M_ba, input_precision="ieee")
            M4 = tl.dot(M2, M2, input_precision="ieee")
            M8 = tl.dot(M4, M4, input_precision="ieee")
            L_inv = tl.dot(
                tl.dot(eye + M_ba, eye + M2, input_precision="ieee"),
                tl.dot(eye + M4, eye + M8, input_precision="ieee"),
                input_precision="ieee",
            )

            # BF16 TensorCore MMA with FP32 accumulator on heavy [16, 128] x [128, BV] state matmuls
            state_bf = tl.trans(state.to(tl.bfloat16))
            a_s0 = (a_c * tl.exp(g_exc)).to(tl.bfloat16)
            r_s0 = (r_c * tl.exp(g_inc)).to(tl.bfloat16)
            v_bf = v_c.to(tl.bfloat16)

            sa0 = tl.dot(a_s0, state_bf)
            uka = tl.dot(M_ka.to(tl.bfloat16), v_bf)
            h_c = tl.dot(L_inv, sa0 + uka, input_precision="ieee")
            h_bf = h_c.to(tl.bfloat16)

            sr0 = tl.dot(r_s0, state_bf)
            bonus = tl.sum(r_c * k_eff * rk_param, axis=1, keep_dims=True)
            y_c = sr0 + tl.dot(M_br.to(tl.bfloat16), h_bf) + tl.dot(M_kr.to(tl.bfloat16), v_bf) + bonus * v_c
            tl.store(
                Y_ptr + y_base + t_idx[:, None] * s_yt + offs_i[None, :] * s_yd,
                mix_fwd * y_c,
                mask=mask_t[:, None],
            )

            exp_end = tl.exp(g_last[None, :] - g_inc)
            b_end = (b_c * exp_end).to(tl.bfloat16)
            k_end = (k_eff * exp_end).to(tl.bfloat16)
            state = state * tl.exp(g_last)[None, :] + tl.dot(tl.trans(h_bf), b_end) + tl.dot(tl.trans(v_bf), k_end)

        # Pass 2: Backward (t = T_LEN - 1 .. 0), accumulate into Y_ptr
        state = tl.zeros((BV, N), dtype=tl.float32)
        for c in range(0, num_chunks):
            step_idx = c * BC + offs_c
            mask_t = step_idx < T_LEN
            t_idx = tl.where(mask_t, T_LEN - 1 - step_idx, 0)

            r_c = tl.load(R_ptr + r_base + t_idx[:, None] * s_rt + offs_j[None, :] * s_rd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            w_raw = tl.load(W_ptr + w_base + t_idx[:, None] * s_wt + offs_j[None, :] * s_wd, mask=mask_t[:, None], other=0.0).to(tl.float32) + wbwd_delta
            k_raw = tl.load(K_ptr + k_base + t_idx[:, None] * s_kt + offs_j[None, :] * s_kd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            v_c = tl.load(V_ptr + v_base + t_idx[:, None] * s_vt + offs_i[None, :] * s_vd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            iclr = tl.load(ICLR_ptr + i_base + t_idx[:, None] * s_it + offs_j[None, :] * s_id, mask=mask_t[:, None], other=0.0).to(tl.float32)

            neg_w = -w_raw
            sp_w = tl.maximum(neg_w, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg_w)))
            w_log = tl.where(mask_t[:, None], tl.minimum(tl.maximum(-sp_w - DECAY_BIAS, -9.5), 0.0), 0.0)

            kk_un = k_raw * kk_param
            inv_n = tl.rsqrt(tl.sum(kk_un * kk_un, axis=1, keep_dims=True) + 1e-12)
            kk = tl.where(mask_t[:, None], kk_un * inv_n, 0.0)
            a_c = -kk
            b_c = kk * iclr
            k_eff = tl.where(mask_t[:, None], k_raw * (1.0 + (iclr - 1.0) * ka_param), 0.0)

            g_inc = tl.cumsum(w_log, axis=0)
            g_exc = g_inc - w_log
            g_last = tl.sum(tl.where(offs_c[:, None] == (BC - 1), g_inc, 0.0), axis=0)
            g_mid = 0.5 * g_last[None, :]

            a_mid = a_c * tl.exp(g_exc - g_mid)
            r_mid = r_c * tl.exp(g_inc - g_mid)
            b_inv = b_c * tl.exp(g_mid - g_inc)
            k_inv = k_eff * tl.exp(g_mid - g_inc)

            M_ba = tl.where(causal_strict, tl.dot(a_mid, tl.trans(b_inv)), 0.0)
            M_ka = tl.where(causal_strict, tl.dot(a_mid, tl.trans(k_inv)), 0.0)
            M_br = tl.where(causal_incl, tl.dot(r_mid, tl.trans(b_inv)), 0.0)
            M_kr = tl.where(causal_incl, tl.dot(r_mid, tl.trans(k_inv)), 0.0)

            M2 = tl.dot(M_ba, M_ba, input_precision="ieee")
            M4 = tl.dot(M2, M2, input_precision="ieee")
            M8 = tl.dot(M4, M4, input_precision="ieee")
            L_inv = tl.dot(
                tl.dot(eye + M_ba, eye + M2, input_precision="ieee"),
                tl.dot(eye + M4, eye + M8, input_precision="ieee"),
                input_precision="ieee",
            )

            state_bf = tl.trans(state.to(tl.bfloat16))
            a_s0 = (a_c * tl.exp(g_exc)).to(tl.bfloat16)
            r_s0 = (r_c * tl.exp(g_inc)).to(tl.bfloat16)
            v_bf = v_c.to(tl.bfloat16)

            sa0 = tl.dot(a_s0, state_bf)
            uka = tl.dot(M_ka.to(tl.bfloat16), v_bf)
            h_c = tl.dot(L_inv, sa0 + uka, input_precision="ieee")
            h_bf = h_c.to(tl.bfloat16)

            sr0 = tl.dot(r_s0, state_bf)
            bonus = tl.sum(r_c * k_eff * rk_param, axis=1, keep_dims=True)
            y_c = sr0 + tl.dot(M_br.to(tl.bfloat16), h_bf) + tl.dot(M_kr.to(tl.bfloat16), v_bf) + bonus * v_c
            y_off = y_base + t_idx[:, None] * s_yt + offs_i[None, :] * s_yd
            prev_y = tl.load(Y_ptr + y_off, mask=mask_t[:, None], other=0.0).to(tl.float32)
            tl.store(Y_ptr + y_off, prev_y + mix_bwd * y_c, mask=mask_t[:, None])

            exp_end = tl.exp(g_last[None, :] - g_inc)
            b_end = (b_c * exp_end).to(tl.bfloat16)
            k_end = (k_eff * exp_end).to(tl.bfloat16)
            state = state * tl.exp(g_last)[None, :] + tl.dot(tl.trans(h_bf), b_end) + tl.dot(tl.trans(v_bf), k_end)

    @triton.jit
    def _wkv7_chunk16_causal_tc_kernel(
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
        T_LEN,
        H_HEADS,
        DECAY_BIAS,
        HAS_S0: tl.constexpr,
        SAVE_SF: tl.constexpr,
        ADD_TO_Y: tl.constexpr,
        Y_IS_V: tl.constexpr,
        N: tl.constexpr,
        BV: tl.constexpr,
        BC: tl.constexpr,
    ):
        pid_bh = tl.program_id(0).to(tl.int64)
        pid_v = tl.program_id(1).to(tl.int64)
        b = pid_bh // H_HEADS
        h = pid_bh % H_HEADS

        offs_i = pid_v * BV + tl.arange(0, BV)
        offs_j = tl.arange(0, N)
        offs_c = tl.arange(0, BC)

        if HAS_S0:
            s_base = S0_ptr + b * s_s0b + h * s_s0h
            state = tl.load(s_base + offs_i[:, None] * N + offs_j[None, :]).to(tl.float32)
        else:
            state = tl.zeros((BV, N), dtype=tl.float32)

        kk_param = tl.load(KK_ptr + h * N + offs_j)[None, :].to(tl.float32)
        ka_param = tl.load(KA_ptr + h * N + offs_j)[None, :].to(tl.float32)
        rk_param = tl.load(RK_ptr + h * N + offs_j)[None, :].to(tl.float32)
        res_scale = tl.load(RES_SCALE_ptr).to(tl.float32) if ADD_TO_Y else 1.0

        r_base = b * s_rb + h * s_rh
        w_base = b * s_wb + h * s_wh
        k_base = b * s_kb + h * s_kh
        v_base = b * s_vb + h * s_vh
        i_base = b * s_ib + h * s_ih
        y_base = b * s_yb + h * s_yh

        num_chunks = tl.cdiv(T_LEN, BC)
        causal_strict = offs_c[:, None] > offs_c[None, :]
        causal_incl = offs_c[:, None] >= offs_c[None, :]
        eye = (offs_c[:, None] == offs_c[None, :]).to(tl.float32)

        for c in range(0, num_chunks):
            t_idx = c * BC + offs_c
            mask_t = t_idx < T_LEN

            r_c = tl.load(R_ptr + r_base + t_idx[:, None] * s_rt + offs_j[None, :] * s_rd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            w_raw = tl.load(W_ptr + w_base + t_idx[:, None] * s_wt + offs_j[None, :] * s_wd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            k_raw = tl.load(K_ptr + k_base + t_idx[:, None] * s_kt + offs_j[None, :] * s_kd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            v_c = tl.load(V_ptr + v_base + t_idx[:, None] * s_vt + offs_i[None, :] * s_vd, mask=mask_t[:, None], other=0.0).to(tl.float32)
            iclr = tl.load(ICLR_ptr + i_base + t_idx[:, None] * s_it + offs_j[None, :] * s_id, mask=mask_t[:, None], other=0.0).to(tl.float32)

            neg_w = -w_raw
            sp_w = tl.maximum(neg_w, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(neg_w)))
            w_log = tl.where(mask_t[:, None], tl.minimum(tl.maximum(-sp_w - DECAY_BIAS, -9.5), 0.0), 0.0)

            kk_un = k_raw * kk_param
            inv_n = tl.rsqrt(tl.sum(kk_un * kk_un, axis=1, keep_dims=True) + 1e-12)
            kk = tl.where(mask_t[:, None], kk_un * inv_n, 0.0)
            a_c = -kk
            b_c = kk * iclr
            k_eff = tl.where(mask_t[:, None], k_raw * (1.0 + (iclr - 1.0) * ka_param), 0.0)

            g_inc = tl.cumsum(w_log, axis=0)
            g_exc = g_inc - w_log
            g_last = tl.sum(tl.where(offs_c[:, None] == (BC - 1), g_inc, 0.0), axis=0)
            g_mid = 0.5 * g_last[None, :]

            a_mid = a_c * tl.exp(g_exc - g_mid)
            r_mid = r_c * tl.exp(g_inc - g_mid)
            b_inv = b_c * tl.exp(g_mid - g_inc)
            k_inv = k_eff * tl.exp(g_mid - g_inc)

            M_ba = tl.where(causal_strict, tl.dot(a_mid, tl.trans(b_inv)), 0.0)
            M_ka = tl.where(causal_strict, tl.dot(a_mid, tl.trans(k_inv)), 0.0)
            M_br = tl.where(causal_incl, tl.dot(r_mid, tl.trans(b_inv)), 0.0)
            M_kr = tl.where(causal_incl, tl.dot(r_mid, tl.trans(k_inv)), 0.0)

            M2 = tl.dot(M_ba, M_ba, input_precision="ieee")
            M4 = tl.dot(M2, M2, input_precision="ieee")
            M8 = tl.dot(M4, M4, input_precision="ieee")
            L_inv = tl.dot(
                tl.dot(eye + M_ba, eye + M2, input_precision="ieee"),
                tl.dot(eye + M4, eye + M8, input_precision="ieee"),
                input_precision="ieee",
            )

            state_bf = tl.trans(state.to(tl.bfloat16))
            a_s0 = (a_c * tl.exp(g_exc)).to(tl.bfloat16)
            r_s0 = (r_c * tl.exp(g_inc)).to(tl.bfloat16)
            v_bf = v_c.to(tl.bfloat16)

            sa0 = tl.dot(a_s0, state_bf)
            uka = tl.dot(M_ka.to(tl.bfloat16), v_bf)
            h_c = tl.dot(L_inv, sa0 + uka, input_precision="ieee")
            h_bf = h_c.to(tl.bfloat16)

            sr0 = tl.dot(r_s0, state_bf)
            bonus = tl.sum(r_c * k_eff * rk_param, axis=1, keep_dims=True)
            y_c = sr0 + tl.dot(M_br.to(tl.bfloat16), h_bf) + tl.dot(M_kr.to(tl.bfloat16), v_bf) + bonus * v_c
            y_off = y_base + t_idx[:, None] * s_yt + offs_i[None, :] * s_yd
            if ADD_TO_Y:
                if Y_IS_V:
                    tl.store(y_off + Y_ptr, v_c + res_scale * y_c, mask=mask_t[:, None])
                else:
                    prev_y = tl.load(Y_ptr + y_off, mask=mask_t[:, None], other=0.0).to(tl.float32)
                    tl.store(Y_ptr + y_off, prev_y + res_scale * y_c, mask=mask_t[:, None])
            else:
                tl.store(Y_ptr + y_off, y_c, mask=mask_t[:, None])

            exp_end = tl.exp(g_last[None, :] - g_inc)
            b_end = (b_c * exp_end).to(tl.bfloat16)
            k_end = (k_eff * exp_end).to(tl.bfloat16)
            state = state * tl.exp(g_last)[None, :] + tl.dot(tl.trans(h_bf), b_end) + tl.dot(tl.trans(v_bf), k_end)

        if SAVE_SF:
            sf_base = SF_ptr + b * s_s0b + h * s_s0h
            tl.store(sf_base + offs_i[:, None] * N + offs_j[None, :], state)

    @triton.jit
    def _wan_rope_pair_kernel(
        R_ptr,
        K_ptr,
        COS_ptr,
        SIN_ptr,
        RO_ptr,
        KO_ptr,
        s_rb,
        s_rl,
        s_rh,
        s_rd,
        s_kb,
        s_kl,
        s_kh,
        s_kd,
        s_cb,
        s_cl,
        s_ch,
        s_cp,
        s_sb,
        s_sl,
        s_sh,
        s_sp,
        s_ob,
        s_ol,
        s_oh,
        SEQ_LEN,
        H_HEADS,
        HALF_D: tl.constexpr,
        INTERLEAVED_CS: tl.constexpr,
        CONJUGATE: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % H_HEADS
        bl = pid // H_HEADS
        b = bl // SEQ_LEN
        l_idx = bl % SEQ_LEN

        offs_p = tl.arange(0, HALF_D)
        offs_e = offs_p * 2
        offs_o = offs_e + 1

        r_base = b * s_rb + l_idx * s_rl + h * s_rh
        k_base = b * s_kb + l_idx * s_kl + h * s_kh
        c_base = b * s_cb + l_idx * s_cl + h * s_ch
        sn_base = b * s_sb + l_idx * s_sl + h * s_sh
        o_base = b * s_ob + l_idx * s_ol + h * s_oh

        re = tl.load(R_ptr + r_base + offs_e * s_rd).to(tl.float32)
        ro = tl.load(R_ptr + r_base + offs_o * s_rd).to(tl.float32)
        ke = tl.load(K_ptr + k_base + offs_e * s_kd).to(tl.float32)
        ko = tl.load(K_ptr + k_base + offs_o * s_kd).to(tl.float32)

        if INTERLEAVED_CS:
            # cos/sin has full head_dim (even/odd entries `[c0, c1, ...]`)
            ce = tl.load(COS_ptr + c_base + offs_e * s_cp).to(tl.float32)
            co = tl.load(COS_ptr + c_base + offs_o * s_cp).to(tl.float32)
            se = tl.load(SIN_ptr + sn_base + offs_e * s_sp).to(tl.float32)
            so = tl.load(SIN_ptr + sn_base + offs_o * s_sp).to(tl.float32)
        else:
            # cos/sin has HALF_D pairs (e.g. view_as_real(complex_freqs) or un-repeated cos/sin)
            ce = tl.load(COS_ptr + c_base + offs_p * s_cp).to(tl.float32)
            co = ce
            se = tl.load(SIN_ptr + sn_base + offs_p * s_sp).to(tl.float32)
            so = se

        if CONJUGATE:
            r_out_e = re * ce + ro * so
            r_out_o = ro * co - re * se
            k_out_e = ke * ce + ko * so
            k_out_o = ko * co - ke * se
        else:
            r_out_e = re * ce - ro * se
            r_out_o = ro * co + re * so
            k_out_e = ke * ce - ko * se
            k_out_o = ko * co + ke * so

        tl.store(RO_ptr + o_base + offs_e, r_out_e)
        tl.store(RO_ptr + o_base + offs_o, r_out_o)
        tl.store(KO_ptr + o_base + offs_e, k_out_e)
        tl.store(KO_ptr + o_base + offs_o, k_out_o)

    @triton.jit
    def _ndhwc_3d_token_shift_kernel(
        X_ptr,
        W_ptr,
        PREV_ptr,
        OUT_ptr,
        T_LEN,
        H_LEN,
        W_LEN,
        D_DIM,
        s_prev_b,
        s_prev_d,
        s_prev_h,
        s_prev_w,
        HAS_PREV: tl.constexpr,
        BD: tl.constexpr,
    ):
        pid_sp = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1).to(tl.int64)

        offs_d = pid_d * BD + tl.arange(0, BD)
        mask_d = offs_d < D_DIM

        w_idx = pid_sp % W_LEN
        thb = pid_sp // W_LEN
        h_idx = thb % H_LEN
        tb = thb // H_LEN
        t_idx = tb % T_LEN
        b_idx = tb // T_LEN

        hw = H_LEN * W_LEN
        thw = T_LEN * hw
        center_base = ((b_idx * thw + t_idx * hw + h_idx * W_LEN + w_idx) * D_DIM) + offs_d
        acc = tl.load(X_ptr + center_base, mask=mask_d, other=0.0).to(tl.float32)

        # Kernel shape: [D_DIM, 1, 2, 3, 3] -> stride along d is 18
        w_base = offs_d * 18

        for kt in tl.static_range(0, 2):
            src_t = t_idx + kt - 1
            for kh in tl.static_range(0, 3):
                src_h = h_idx + kh - 1
                valid_h = (src_h >= 0) & (src_h < H_LEN)
                for kw in tl.static_range(0, 3):
                    src_w = w_idx + kw - 1
                    valid_hw = valid_h & (src_w >= 0) & (src_w < W_LEN)
                    k_off = kt * 9 + kh * 3 + kw
                    w_val = tl.load(W_ptr + w_base + k_off, mask=mask_d, other=0.0).to(tl.float32)
                    if kt == 0:
                        if HAS_PREV:
                            from_prev = (t_idx == 0) & valid_hw
                            from_curr = (t_idx > 0) & valid_hw
                            p_off = b_idx * s_prev_b + offs_d * s_prev_d + src_h * s_prev_h + src_w * s_prev_w
                            c_off = ((b_idx * thw + src_t * hw + src_h * W_LEN + src_w) * D_DIM) + offs_d
                            val_p = tl.load(PREV_ptr + p_off, mask=mask_d & from_prev, other=0.0).to(tl.float32)
                            val_c = tl.load(X_ptr + c_off, mask=mask_d & from_curr, other=0.0).to(tl.float32)
                            acc += (val_p + val_c) * w_val
                        else:
                            valid = (t_idx > 0) & valid_hw
                            c_off = ((b_idx * thw + src_t * hw + src_h * W_LEN + src_w) * D_DIM) + offs_d
                            val_c = tl.load(X_ptr + c_off, mask=mask_d & valid, other=0.0).to(tl.float32)
                            acc += val_c * w_val
                    else:
                        c_off = ((b_idx * thw + t_idx * hw + src_h * W_LEN + src_w) * D_DIM) + offs_d
                        val_c = tl.load(X_ptr + c_off, mask=mask_d & valid_hw, other=0.0).to(tl.float32)
                        acc += val_c * w_val

        tl.store(OUT_ptr + center_base, acc, mask=mask_d)

    @triton.jit
    def _groupnorm_gate_scale_kernel(
        X_ptr,
        G_ptr,
        GNW_ptr,
        GNB_ptr,
        SCALE_ptr,
        OUT_ptr,
        s_gb,
        s_gl,
        s_gd,
        SEQ_LEN,
        H_HEADS,
        EPS,
        HAS_GNB: tl.constexpr,
        N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h = pid % H_HEADS
        bl = pid // H_HEADS
        b = bl // SEQ_LEN
        l_idx = bl % SEQ_LEN

        offs_j = tl.arange(0, N)
        d_offs = h * N + offs_j
        flat_off = pid * N + offs_j

        x = tl.load(X_ptr + flat_off).to(tl.float32)
        mean = tl.sum(x, axis=0) / N
        xc = x - mean
        rstd = tl.rsqrt(tl.sum(xc * xc, axis=0) / N + EPS)

        gn_w = tl.load(GNW_ptr + d_offs).to(tl.float32)
        y = xc * rstd * gn_w
        if HAS_GNB:
            gn_b = tl.load(GNB_ptr + d_offs).to(tl.float32)
            y = y + gn_b

        g_off = b * s_gb + l_idx * s_gl + d_offs * s_gd
        g = tl.load(G_ptr + g_off).to(tl.float32)
        out_s = tl.load(SCALE_ptr).to(tl.float32)
        tl.store(OUT_ptr + flat_off, y * tl.sigmoid(g) * out_s)

    _k_chunk16_bidir = _wkv7_chunk16_bidir_tc_kernel
    _k_chunk16_causal = _wkv7_chunk16_causal_tc_kernel
    _k_rope_pair = _wan_rope_pair_kernel
    _k_shift_3d = _ndhwc_3d_token_shift_kernel
    _k_gn_gate_scale = _groupnorm_gate_scale_kernel
    _SM120_KERNELS_BUILT = True
    return _k_chunk16_bidir, _k_chunk16_causal, _k_rope_pair, _k_shift_3d, _k_gn_gate_scale


@_dynamo_disable
def triton_chunk16_bidir_2d_wkv7(
    r_5d: Any,
    w_5d: Any,
    k_5d: Any,
    v_5d: Any,
    i_5d: Any,
    k_k: Any,
    k_a: Any,
    r_k: Any,
    w_bwd_delta: Any,
    mix_bwd_raw: Any,
    scan_axis: str = "row",
    decay_bias: float = 0.5,
) -> Any:
    """Zero-copy 2D-strided `[B_outer, H, W, Heads, HeadDim]` Spatial Bidirectional WKV7 on SM120 TensorCores."""
    import torch

    b_outer, h_len, w_len, n_heads, head_dim = r_5d.shape
    is_rocm = getattr(torch.version, "hip", None) is not None
    seq_len = h_len if scan_axis == "col" else w_len

    # Fallback to num_warps=1 scalar kernel on ROCm or small head_dim (<64) where tl.dot [16, 16] tiles don't fit
    if is_rocm or head_dim not in (64, 128) or seq_len < 16:
        if scan_axis == "col":
            r_ax = r_5d.permute(0, 2, 1, 3, 4).reshape(b_outer * w_len, h_len, n_heads, head_dim)
            w_ax = w_5d.permute(0, 2, 1, 3, 4).reshape(b_outer * w_len, h_len, n_heads, head_dim)
            k_ax = k_5d.permute(0, 2, 1, 3, 4).reshape(b_outer * w_len, h_len, n_heads, head_dim)
            v_ax = v_5d.permute(0, 2, 1, 3, 4).reshape(b_outer * w_len, h_len, n_heads, head_dim)
            i_ax = i_5d.permute(0, 2, 1, 3, 4).reshape(b_outer * w_len, h_len, n_heads, head_dim)
            y_ax = triton_fused_bidir_param_wkv7(
                r_ax, w_ax, k_ax, v_ax, i_ax, k_k, k_a, r_k, w_bwd_delta, mix_bwd_raw, decay_bias=decay_bias
            )
            return y_ax.view(b_outer, w_len, h_len, n_heads, head_dim).permute(0, 2, 1, 3, 4).contiguous()
        y_ax = triton_fused_bidir_param_wkv7(
            r_5d.reshape(b_outer * h_len, w_len, n_heads, head_dim),
            w_5d.reshape(b_outer * h_len, w_len, n_heads, head_dim),
            k_5d.reshape(b_outer * h_len, w_len, n_heads, head_dim),
            v_5d.reshape(b_outer * h_len, w_len, n_heads, head_dim),
            i_5d.reshape(b_outer * h_len, w_len, n_heads, head_dim),
            k_k,
            k_a,
            r_k,
            w_bwd_delta,
            mix_bwd_raw,
            decay_bias=decay_bias,
        )
        return y_ax.view(b_outer, h_len, w_len, n_heads, head_dim)

    k_bidir, _, _, _, _ = _ensure_sm120_kernels()
    y_5d = torch.empty((b_outer, h_len, w_len, n_heads, head_dim), device=r_5d.device, dtype=r_5d.dtype)

    kk_c = k_k.reshape(n_heads, head_dim).contiguous()
    ka_c = k_a.reshape(n_heads, head_dim).contiguous()
    rk_c = r_k.reshape(n_heads, head_dim).contiguous()
    wd_c = w_bwd_delta.reshape(n_heads, head_dim).contiguous()
    mix_t = (
        mix_bwd_raw.contiguous()
        if torch.is_tensor(mix_bwd_raw)
        else torch.tensor(float(mix_bwd_raw), device=r_5d.device, dtype=torch.float32)
    )

    if scan_axis == "col":
        b_inner, t_axis, bi_axis = w_len, 1, 2
    else:
        b_inner, t_axis, bi_axis = h_len, 2, 1

    bv = 64
    grid = (b_outer * b_inner * n_heads, head_dim // bv)
    k_bidir[grid](
        r_5d,
        w_5d,
        k_5d,
        v_5d,
        i_5d,
        kk_c,
        ka_c,
        rk_c,
        wd_c,
        mix_t,
        y_5d,
        r_5d.stride(0),
        r_5d.stride(bi_axis),
        r_5d.stride(t_axis),
        r_5d.stride(3),
        r_5d.stride(4),
        w_5d.stride(0),
        w_5d.stride(bi_axis),
        w_5d.stride(t_axis),
        w_5d.stride(3),
        w_5d.stride(4),
        k_5d.stride(0),
        k_5d.stride(bi_axis),
        k_5d.stride(t_axis),
        k_5d.stride(3),
        k_5d.stride(4),
        v_5d.stride(0),
        v_5d.stride(bi_axis),
        v_5d.stride(t_axis),
        v_5d.stride(3),
        v_5d.stride(4),
        i_5d.stride(0),
        i_5d.stride(bi_axis),
        i_5d.stride(t_axis),
        i_5d.stride(3),
        i_5d.stride(4),
        y_5d.stride(0),
        y_5d.stride(bi_axis),
        y_5d.stride(t_axis),
        y_5d.stride(3),
        y_5d.stride(4),
        b_inner,
        seq_len,
        n_heads,
        float(decay_bias),
        N=head_dim,
        BV=bv,
        BC=16,
        num_warps=4,
    )
    return y_5d


@_dynamo_disable
def triton_chunk16_causal_wkv7(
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
    """Chunk-16 SM120 TensorCore Causal Temporal WKV7 with zero-read in-place residual & FP32 state."""
    import torch

    bsz, seq_len, n_heads, head_dim = r.shape
    is_rocm = getattr(torch.version, "hip", None) is not None
    if is_rocm or head_dim not in (64, 128) or seq_len < 4:
        return triton_fused_causal_param_wkv7(
            r=r,
            w_raw=w_raw,
            k_raw=k_raw,
            v=v,
            iclr=iclr,
            k_k=k_k,
            k_a=k_a,
            r_k=r_k,
            initial_state=initial_state,
            output_final_state=output_final_state,
            out_inplace=out_inplace,
            res_scale=res_scale,
            decay_bias=decay_bias,
        )

    _, k_causal, _, _, _ = _ensure_sm120_kernels()
    add_to_y = out_inplace is not None
    y_is_v = bool(add_to_y and out_inplace.data_ptr() == v.data_ptr() and out_inplace.stride() == v.stride())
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
    res_t = (
        res_scale.contiguous()
        if torch.is_tensor(res_scale)
        else torch.tensor(float(res_scale), device=r.device, dtype=torch.float32)
    )

    bv = 64
    grid = (bsz * n_heads, head_dim // bv)
    k_causal[grid](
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
        Y_IS_V=y_is_v,
        N=head_dim,
        BV=bv,
        BC=16,
        num_warps=4,
    )
    return (y, sf) if output_final_state else (y, None)


def _normalize_rope_4d(t: Any, bsz: int, seq_len: int, n_heads: int) -> Optional[Any]:
    if t is None:
        return None
    if t.ndim == 2:
        t = t.unsqueeze(0).unsqueeze(2)
    elif t.ndim == 3:
        t = t.unsqueeze(2)
    elif t.ndim == 4 and t.shape[1] != seq_len and t.shape[2] == seq_len:
        t = t.transpose(1, 2)
    if t.ndim != 4 or t.shape[1] != seq_len:
        return None
    b_dim = bsz if t.shape[0] == bsz else (1 if t.shape[0] == 1 else -1)
    h_dim = n_heads if t.shape[2] == n_heads else (1 if t.shape[2] == 1 else -1)
    if b_dim < 0 or h_dim < 0:
        return None
    return t.expand(bsz, seq_len, n_heads, t.shape[-1])


def _extract_rope_cos_sin_4d(
    rotary_emb: Any,
    bsz: int,
    seq_len: int,
    n_heads: int,
    head_dim: int,
) -> Optional[Tuple[Any, Any, bool]]:
    import torch

    half_d = head_dim // 2
    if head_dim % 2 != 0 or (half_d & (half_d - 1)) != 0:
        return None
    if isinstance(rotary_emb, (tuple, list)) and len(rotary_emb) == 2:
        c_raw, s_raw = rotary_emb
        if c_raw is None or s_raw is None:
            return None
        c4 = _normalize_rope_4d(c_raw, bsz, seq_len, n_heads)
        s4 = _normalize_rope_4d(s_raw, bsz, seq_len, n_heads)
        if c4 is None or s4 is None:
            return None
        if c4.shape[-1] == head_dim and s4.shape[-1] == head_dim:
            return c4, s4, True
        if c4.shape[-1] == half_d and s4.shape[-1] == half_d:
            return c4, s4, False
        return None
    if torch.is_tensor(rotary_emb) and torch.is_complex(rotary_emb):
        f4 = _normalize_rope_4d(rotary_emb, bsz, seq_len, n_heads)
        if f4 is None or f4.shape[-1] != half_d:
            return None
        real_pair = torch.view_as_real(f4)
        return real_pair[..., 0], real_pair[..., 1], False
    return None


def _launch_wan_rope_pair(
    r_bh: Any,
    k_bh: Any,
    cos_4d: Any,
    sin_4d: Any,
    interleaved: bool,
    conjugate: bool = False,
) -> Tuple[Any, Any]:
    import torch

    bsz, seq_len, n_heads, head_dim = r_bh.shape
    half_d = head_dim // 2
    _, _, k_rope, _, _ = _ensure_sm120_kernels()
    r_out = torch.empty((bsz, seq_len, n_heads, head_dim), device=r_bh.device, dtype=r_bh.dtype)
    k_out = torch.empty((bsz, seq_len, n_heads, head_dim), device=k_bh.device, dtype=k_bh.dtype)

    grid = (bsz * seq_len * n_heads,)
    k_rope[grid](
        r_bh,
        k_bh,
        cos_4d,
        sin_4d,
        r_out,
        k_out,
        r_bh.stride(0),
        r_bh.stride(1),
        r_bh.stride(2),
        r_bh.stride(3),
        k_bh.stride(0),
        k_bh.stride(1),
        k_bh.stride(2),
        k_bh.stride(3),
        cos_4d.stride(0),
        cos_4d.stride(1),
        cos_4d.stride(2),
        cos_4d.stride(3),
        sin_4d.stride(0),
        sin_4d.stride(1),
        sin_4d.stride(2),
        sin_4d.stride(3),
        r_out.stride(0),
        r_out.stride(1),
        r_out.stride(2),
        seq_len,
        n_heads,
        HALF_D=half_d,
        INTERLEAVED_CS=interleaved,
        CONJUGATE=conjugate,
        num_warps=2 if head_dim >= 128 else 1,
    )
    return r_out, k_out


@_dynamo_disable
def triton_apply_wan_rope_pair(r_bh: Any, k_bh: Any, rotary_emb: Any) -> Optional[Tuple[Any, Any]]:
    """Single-launch fused 3D Axial RoPE for `(r_bh, k_bh)` (supports BOTH inference and exact autograd backward!)."""
    import torch

    if rotary_emb is None or not is_triton_available() or not r_bh.is_cuda:
        return None
    bsz, seq_len, n_heads, head_dim = r_bh.shape
    parsed = _extract_rope_cos_sin_4d(rotary_emb, bsz, seq_len, n_heads, head_dim)
    if parsed is None:
        return None
    cos_4d, sin_4d, interleaved = parsed

    need_grad = torch.is_grad_enabled() and (r_bh.requires_grad or k_bh.requires_grad)
    if not need_grad:
        return _launch_wan_rope_pair(r_bh, k_bh, cos_4d, sin_4d, interleaved, conjugate=False)

    class _WanRopePairFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, r_in: torch.Tensor, k_in: torch.Tensor, c_in: torch.Tensor, s_in: torch.Tensor):
            ctx.save_for_backward(c_in, s_in)
            ctx.interleaved = interleaved
            return _launch_wan_rope_pair(r_in, k_in, c_in, s_in, interleaved, conjugate=False)

        @staticmethod
        def backward(ctx, dr_out: torch.Tensor, dk_out: torch.Tensor):
            c_in, s_in = ctx.saved_tensors
            dr_in, dk_in = _launch_wan_rope_pair(dr_out, dk_out, c_in, s_in, ctx.interleaved, conjugate=True)
            return dr_in, dk_in, None, None

    return _WanRopePairFn.apply(r_bh, k_bh, cos_4d.detach(), sin_4d.detach())


@_dynamo_disable
def triton_fused_3d_token_shift(
    x: Any,
    weight_5d: Any,
    bsz: int,
    t_len: int,
    h_len: int,
    w_len: int,
    prev_shift_5d: Optional[Any] = None,
) -> Any:
    """Direct NDHWC `[B, T*H*W, D]` Causal-T / Symmetric-HW `(2, 3, 3)` depthwise 3D token shift + residual."""
    import torch

    _, _, _, k_shift, _ = _ensure_sm120_kernels()
    x_c = x if x.is_contiguous() else x.contiguous()
    w_c = weight_5d if weight_5d.is_contiguous() else weight_5d.contiguous()
    dim = int(x_c.shape[-1])
    out = torch.empty_like(x_c)

    has_prev = prev_shift_5d is not None
    if has_prev:
        # `prev_shift_5d` has shape `[B, D, 1, H, W]`
        p_t = prev_shift_5d[:, :, 0, :, :]
        s_pb, s_pd, s_ph, s_pw = p_t.stride(0), p_t.stride(1), p_t.stride(2), p_t.stride(3)
    else:
        p_t = torch.empty((1,), device=x_c.device, dtype=x_c.dtype)
        s_pb = s_pd = s_ph = s_pw = 0

    bd = 128 if dim >= 128 else 64
    grid = (bsz * t_len * h_len * w_len, (dim + bd - 1) // bd)
    k_shift[grid](
        x_c,
        w_c,
        p_t,
        out,
        t_len,
        h_len,
        w_len,
        dim,
        s_pb,
        s_pd,
        s_ph,
        s_pw,
        HAS_PREV=has_prev,
        BD=bd,
        num_warps=4,
    )
    return out


@_dynamo_disable
def triton_fused_groupnorm_gate_scale(
    combined_6d: Any,
    gn_module: Any,
    g_raw: Any,
    out_scale: Any,
    bsz: int,
    seq_len: int,
    num_heads: int,
    head_dim: int,
) -> Any:
    """Fused Per-Head GroupNorm (`ln_x`) + `sigmoid(g_raw)` + `out_scale` pre-multiplication."""
    import torch

    _, _, _, _, k_gn = _ensure_sm120_kernels()
    x_c = combined_6d if combined_6d.is_contiguous() else combined_6d.contiguous()
    dim = num_heads * head_dim
    out = torch.empty((bsz, seq_len, dim), device=x_c.device, dtype=x_c.dtype)

    gn_w = gn_module.weight.contiguous()
    gn_b = gn_module.bias
    has_gnb = gn_b is not None
    gnb_c = gn_b.contiguous() if has_gnb else torch.empty((1,), device=x_c.device, dtype=x_c.dtype)
    scale_c = (
        out_scale.contiguous()
        if torch.is_tensor(out_scale)
        else torch.tensor(float(out_scale), device=x_c.device, dtype=torch.float32)
    )

    grid = (bsz * seq_len * num_heads,)
    k_gn[grid](
        x_c,
        g_raw,
        gn_w,
        gnb_c,
        scale_c,
        out,
        g_raw.stride(0),
        g_raw.stride(1),
        g_raw.stride(2),
        seq_len,
        num_heads,
        float(gn_module.eps),
        HAS_GNB=has_gnb,
        N=head_dim,
        num_warps=2 if head_dim >= 128 else 1,
    )
    return out
