"""Fused Spatiotemporal RWKV-7 TimeMix (v2) — Drop-in replacement for Wan 2.2 3D Self-Attention.

Operator & architectural fusion upgrades over naive multi-branch RWKV:
  1. Single Fused In-Projection `rkvg_proj: D -> 4*D` (1 GEMM instead of 9 separate GEMMs).
  2. Zero-initialized 3D Causal-T / Symmetric-HW Depthwise Token Shift (`Conv3d`, groups=D).
  3. Exact preservation of Wan 2.2 `norm_q`/`norm_k` (RMSNorm) and 3D Axial RoPE (`rotary_emb`) on (r, k).
  4. RWKV-7 Goose cross-layer `v_first` value residual propagated via `RWKVForwardContext`.
  5. Single Batched Bidirectional Spatial WKV7 launch (`cat([fwd, bwd], dim=0)` in 1 Triton kernel).
  6. CFG-safe broadcast & clean-latent t=0-only Temporal FP32 State Passing (`ctx.capture_state`).
  7. RWKV-7 data-dependent sigmoid output gate `g` + GroupNorm + warm-started `o_proj`.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from models.rwkv_video.config import KernelBackend, RWKVVideoConfig, TemporalMode
from models.rwkv_video.triton_fused_wkv7 import (
    is_triton_available,
    triton_fused_bidir_param_wkv7,
    triton_fused_causal_param_wkv7,
)
from models.rwkv_video.wkv7_ops import wkv7_forward


@dataclass
class RWKVStateBank:
    """Holds constant-size FP32 WKV7 temporal hidden states across video chunks.

    One state tensor per RWKV-replaced layer:
        shape = [B_base * H_lat * W_lat, num_heads, head_dim, head_dim], dtype = float32
    Memory footprint is strictly independent of video duration T.
    """

    layer_states: Dict[int, Any] = field(default_factory=dict)
    base_batch_size: int = 1
    active_grid_thw: Optional[Tuple[int, int, int]] = None
    chunks_processed: int = 0
    total_latent_frames: int = 0

    def get(self, layer_idx: int) -> Optional[Any]:
        return self.layer_states.get(layer_idx)

    def set(self, layer_idx: int, state: Any, base_batch_size: int = 1) -> None:
        self.layer_states[layer_idx] = state
        self.base_batch_size = base_batch_size

    def detach_clone(self) -> "RWKVStateBank":
        cloned: Dict[int, Any] = {}
        for k, v in self.layer_states.items():
            if hasattr(v, "detach"):
                cloned[k] = v.detach().clone()
            else:
                cloned[k] = v
        return RWKVStateBank(
            layer_states=cloned,
            base_batch_size=self.base_batch_size,
            active_grid_thw=self.active_grid_thw,
            chunks_processed=self.chunks_processed,
            total_latent_frames=self.total_latent_frames,
        )

    def reset(self) -> None:
        self.layer_states.clear()
        self.chunks_processed = 0
        self.total_latent_frames = 0

    def estimated_vram_mb(self) -> float:
        total_bytes = 0
        for v in self.layer_states.values():
            if hasattr(v, "numel") and hasattr(v, "element_size"):
                total_bytes += int(v.numel()) * int(v.element_size())
        return round(total_bytes / (1024.0 * 1024.0), 2)


@dataclass
class RWKVForwardContext:
    """Transformer-wide execution context shared across all fused RWKV-7 blocks in one forward pass."""

    state_bank: RWKVStateBank = field(default_factory=RWKVStateBank)
    grid_thw: Optional[Tuple[int, int, int]] = None
    v_first: Optional[Any] = None
    read_state: bool = True
    capture_state: bool = False  # Only True during clean t=0 state-extraction pass (prevents CFG corruption!)
    capture_bridge_pairs: bool = False
    bridge_captures: Dict[int, Tuple[Any, Any]] = field(default_factory=dict)

    def begin_forward(self) -> None:
        """Reset per-forward ephemeral caches (`v_first`, `bridge_captures`) before block 0 runs."""
        self.v_first = None
        if self.capture_bridge_pairs:
            self.bridge_captures.clear()


def _infer_grid_thw(seq_len: int, explicit_thw: Optional[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    """Resolve (T, H, W) latent patch grid matching seq_len."""
    if explicit_thw is not None:
        t, h, w = explicit_thw
        if t * h * w == seq_len:
            return (t, h, w)
    h = int(math.isqrt(seq_len))
    while h > 1 and (seq_len % h) != 0:
        h -= 1
    w = seq_len // max(1, h)
    return (1, h, w)


def _apply_wan_rotary_emb(x_bh: Any, rotary_emb: Any) -> Any:
    """Apply Wan 2.2 3D Axial RoPE to tensor `x_bh` of shape [B, L, H, D_head].

    Supports both Diffusers Wan formats:
      - Complex freqs tensor (e.g. shape [1, L, 1, D_head//2] or [L, D_head//2] or [B, L, 1, D_head//2])
      - (cos, sin) real tensor tuple (each shape broadcastable to [B, L, H, D_head] or [B, L, 1, D_head])
    """
    import torch

    if rotary_emb is None:
        return x_bh

    orig_dtype = x_bh.dtype
    bsz, seq_len, n_heads, head_dim = x_bh.shape

    if isinstance(rotary_emb, (tuple, list)) and len(rotary_emb) == 2:
        cos, sin = rotary_emb
        if cos is None or sin is None:
            return x_bh
        # Align shapes to [*, L, *, D_head]
        if cos.ndim == 2:
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        elif cos.ndim == 3:
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        elif cos.ndim == 4 and cos.shape[1] != seq_len and cos.shape[2] == seq_len:
            # [B, H/1, L, D] -> [B, L, H/1, D]
            cos = cos.transpose(1, 2)
            sin = sin.transpose(1, 2)

        if cos.shape[-1] == head_dim // 2:
            cos = cos.repeat_interleave(2, dim=-1)
            sin = sin.repeat_interleave(2, dim=-1)

        if cos.shape[-1] != head_dim or cos.shape[1] != seq_len:
            return x_bh

        x_f = x_bh.float()
        x_even = x_f[..., 0::2]
        x_odd = x_f[..., 1::2]
        x_rot = torch.stack((-x_odd, x_even), dim=-1).flatten(-2)
        out = x_f * cos.float() + x_rot * sin.float()
        return out.to(dtype=orig_dtype)

    if torch.is_tensor(rotary_emb) and torch.is_complex(rotary_emb):
        freqs = rotary_emb
        if freqs.ndim == 2:
            freqs = freqs.unsqueeze(0).unsqueeze(2)
        elif freqs.ndim == 3:
            freqs = freqs.unsqueeze(2)
        elif freqs.ndim == 4 and freqs.shape[1] != seq_len and freqs.shape[2] == seq_len:
            freqs = freqs.transpose(1, 2)

        if freqs.shape[1] != seq_len or freqs.shape[-1] != head_dim // 2:
            return x_bh

        x_c = torch.view_as_complex(x_bh.float().reshape(bsz, seq_len, n_heads, head_dim // 2, 2))
        out = torch.view_as_real(x_c * freqs).flatten(-2)
        return out.to(dtype=orig_dtype)

    return x_bh


def build_spatiotemporal_rwkv7_block(
    hidden_size: int,
    num_heads: int,
    layer_idx: int,
    config: RWKVVideoConfig,
    context: Optional[RWKVForwardContext] = None,
    state_bank: Optional[RWKVStateBank] = None,
):
    """Instantiate a fused v2 SpatioTemporalRWKV7TimeMix PyTorch module (lazy torch import)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    head_dim = hidden_size // num_heads
    if head_dim * num_heads != hidden_size:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")

    if context is None:
        context = RWKVForwardContext(state_bank=state_bank or RWKVStateBank())

    class _RMSNormCompat(nn.Module):
        """Lightweight RMSNorm matching Diffusers Wan `norm_q`/`norm_k` semantics."""

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig = x.dtype
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(dtype=orig) * self.weight

    class SpatioTemporalRWKV7TimeMix(nn.Module):
        """Fused RWKV-7 Goose Spatiotemporal TimeMix replacing Wan 2.2 `block.attn1`.

        Key operator fusions:
          - 1 fused `rkvg_proj` (D -> 4D) instead of 9 separate branch linears
          - 1 batched bidirectional spatial WKV7 Triton launch (`2*B*T` batch)
          - Preserves Wan 2.2 `norm_q`/`norm_k` RMSNorm + 3D Axial RoPE (`rotary_emb`)
          - Cross-layer `v_first` value residual + zero-init 3D causal-T depthwise token shift
          - CFG-safe broadcast & clean-latent t=0-only FP32 temporal state capture
        """

        is_rwkv7_fused = True

        def __init__(self):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = head_dim
            self.layer_idx = layer_idx
            self.config = config
            self.scan_axis = config.scan_orientation_for_layer(layer_idx)
            self._context = context

            lw = min(config.low_rank_decay_dim, hidden_size)
            la = min(config.low_rank_iclr_dim, hidden_size)

            # 1) Zero-init 3D causal-T / symmetric-HW depthwise token shift
            self.token_shift_3d = (
                nn.Conv3d(hidden_size, hidden_size, kernel_size=(2, 3, 3), groups=hidden_size, bias=False)
                if config.enable_3d_token_shift
                else None
            )
            if self.token_shift_3d is not None:
                nn.init.zeros_(self.token_shift_3d.weight)

            # 2) Single fused projection for [r, k, v, g] (1 GEMM!)
            self.rkvg_proj = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

            # Warm-startable Q/K RMSNorm (replaced with exact copy of Wan norm_q/norm_k when warm-starting)
            self.norm_r: nn.Module = _RMSNormCompat(hidden_size, eps=1e-6)
            self.norm_k: nn.Module = _RMSNormCompat(hidden_size, eps=1e-6)

            # 3) Fused low-rank parameterization for spatial & temporal decay + iclr + v_first gate
            self.w_lora_down = nn.Linear(hidden_size, lw, bias=False)
            self.w_sp_up = nn.Linear(lw, hidden_size, bias=False)
            self.w_tmp_up = nn.Linear(lw, hidden_size, bias=False)
            nn.init.zeros_(self.w_sp_up.weight)
            nn.init.zeros_(self.w_tmp_up.weight)
            self.w0_sp = nn.Parameter(torch.full((hidden_size,), -1.8))
            self.w0_sp_bwd_delta = nn.Parameter(torch.zeros(hidden_size))
            self.w0_tmp = nn.Parameter(torch.full((hidden_size,), -1.2))

            self.a_lora_down = nn.Linear(hidden_size, la, bias=False)
            self.a_lora_up = nn.Linear(la, hidden_size, bias=False)
            nn.init.zeros_(self.a_lora_up.weight)
            self.a0 = nn.Parameter(torch.zeros(hidden_size))

            # Cross-layer v_first value residual gate (RWKV-7 Goose)
            if config.enable_v_first:
                lv = min(la, hidden_size)
                self.v_lora_down = nn.Linear(hidden_size, lv, bias=False)
                self.v_lora_up = nn.Linear(lv, hidden_size, bias=False)
                nn.init.zeros_(self.v_lora_up.weight)
                self.v0 = nn.Parameter(torch.full((hidden_size,), -2.0))
            else:
                self.v_lora_down = None
                self.v_lora_up = None
                self.v0 = None

            # RWKV-7 delta-rule key scaling & bonus weights
            self.k_k = nn.Parameter(torch.full((1, 1, hidden_size), 0.85))
            self.k_a = nn.Parameter(torch.full((1, 1, hidden_size), 1.0))
            self.r_k_sp = nn.Parameter(torch.zeros(num_heads, head_dim))
            self.r_k_tmp = nn.Parameter(torch.zeros(num_heads, head_dim))

            self.spatial_bwd_mix = nn.Parameter(torch.tensor(0.0))  # sigmoid(0) = 0.5 balanced fwd/bwd
            self.temporal_mix = nn.Parameter(torch.tensor(0.25))

            # 4) GroupNorm + gated output projection
            self.ln_x = nn.GroupNorm(num_heads, hidden_size, eps=64e-5)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_scale = nn.Parameter(torch.ones(1))

        def attach_context(self, ctx: RWKVForwardContext) -> None:
            self._context = ctx

        def attach_state_bank(self, bank: Optional[RWKVStateBank]) -> None:
            if bank is not None:
                self._context.state_bank = bank

        @torch.no_grad()
        def init_from_wan_attention(self, wan_attn: nn.Module) -> bool:
            """Warm-start fused rkvg_proj, norm_r/norm_k, and o_proj from pretrained Wan 2.2 Attention."""
            to_q = getattr(wan_attn, "to_q", None)
            to_k = getattr(wan_attn, "to_k", None)
            to_v = getattr(wan_attn, "to_v", None)
            to_out = getattr(wan_attn, "to_out", None)
            out_lin = (
                to_out[0]
                if isinstance(to_out, (nn.ModuleList, nn.Sequential)) and len(to_out) > 0
                else to_out
            )

            if not all(isinstance(m, nn.Linear) for m in (to_q, to_k, to_v, out_lin)):
                return False
            d = self.hidden_size
            if to_q.weight.shape != (d, d):
                return False

            # Copy [Q, K, V] directly into fused [r, k, v, g] slices; keep g initialized gently positive
            self.rkvg_proj.weight[0:d].copy_(to_q.weight)
            self.rkvg_proj.weight[d : 2 * d].copy_(to_k.weight)
            self.rkvg_proj.weight[2 * d : 3 * d].copy_(to_v.weight)
            nn.init.normal_(self.rkvg_proj.weight[3 * d : 4 * d], mean=0.0, std=0.02)

            self.o_proj.weight.copy_(out_lin.weight)

            # Copy Wan 2.2's exact norm_q / norm_k (RMSNorm) if present!
            wn_q = getattr(wan_attn, "norm_q", None)
            wn_k = getattr(wan_attn, "norm_k", None)
            if wn_q is not None and wn_k is not None:
                self.norm_r = copy.deepcopy(wn_q).to(
                    device=self.rkvg_proj.weight.device,
                    dtype=self.rkvg_proj.weight.dtype,
                )
                self.norm_k = copy.deepcopy(wn_k).to(
                    device=self.rkvg_proj.weight.device,
                    dtype=self.rkvg_proj.weight.dtype,
                )
            return True

        def _apply_3d_shift(self, x: torch.Tensor, bsz: int, t_len: int, h_len: int, w_len: int) -> torch.Tensor:
            if self.token_shift_3d is None or (t_len == 1 and h_len == 1 and w_len == 1):
                return x
            # x: [B, T*H*W, D] -> [B, D, T, H, W], causal pad T=(1,0), symmetric pad H=(1,1), W=(1,1)
            x_5d = x.view(bsz, t_len, h_len, w_len, self.hidden_size).permute(0, 4, 1, 2, 3).contiguous()
            x_pad = F.pad(x_5d, (1, 1, 1, 1, 1, 0))
            delta = self.token_shift_3d(x_pad)
            return x + delta.permute(0, 2, 3, 4, 1).reshape(bsz, t_len * h_len * w_len, self.hidden_size)

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            rotary_emb: Optional[Any] = None,
            grid_thw: Optional[Tuple[int, int, int]] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            del encoder_hidden_states, attention_mask, kwargs

            bsz, seq_len, dim = hidden_states.shape
            ctx = self._context
            active_thw = grid_thw or ctx.grid_thw or ctx.state_bank.active_grid_thw
            t_len, h_len, w_len = _infer_grid_thw(seq_len, active_thw)

            # 1) Zero-init causal-T / symmetric-HW 3D token shift
            x_in = self._apply_3d_shift(hidden_states, bsz, t_len, h_len, w_len)

            # 2) Single fused GEMM -> [r, k, v, g]
            rkvg = self.rkvg_proj(x_in)
            r_raw, k_raw, v, g_raw = rkvg.chunk(4, dim=-1)

            # Preserve Wan 2.2 Q/K RMSNorm
            r = self.norm_r(r_raw)
            k = self.norm_k(k_raw)

            # 3) RWKV-7 Goose cross-layer v_first value residual
            if self.config.enable_v_first and self.v_lora_down is not None and self.v_lora_up is not None and self.v0 is not None:
                if ctx.v_first is None or ctx.v_first.shape != v.shape:
                    ctx.v_first = v
                else:
                    v_gate = torch.sigmoid(self.v0 + self.v_lora_up(torch.tanh(self.v_lora_down(x_in))))
                    v = torch.lerp(v, ctx.v_first, v_gate)

            # 4) Preserve Wan 2.2 3D Axial RoPE on (r, k) before WKV7!
            r_h = r.view(bsz, seq_len, self.num_heads, self.head_dim)
            k_h = k.view(bsz, seq_len, self.num_heads, self.head_dim)
            if self.config.preserve_3d_rope and rotary_emb is not None:
                r_h = _apply_wan_rotary_emb(r_h, rotary_emb)
                k_h = _apply_wan_rotary_emb(k_h, rotary_emb)
                r = r_h.reshape(bsz, seq_len, dim)
                k = k_h.reshape(bsz, seq_len, dim)

            # 5) Fused low-rank decays & delta-rule in-context learning rate (iclr)
            w_mid = torch.tanh(self.w_lora_down(x_in))
            w_sp_raw = self.w0_sp + self.w_sp_up(w_mid)
            w_tmp_raw = self.w0_tmp + self.w_tmp_up(w_mid)
            iclr = torch.sigmoid(self.a0 + self.a_lora_up(self.a_lora_down(x_in)))
            v_h = v.view(bsz, seq_len, self.num_heads, self.head_dim)
            iclr_h = iclr.view(bsz, seq_len, self.num_heads, self.head_dim)

            use_param_triton = (
                not torch.is_grad_enabled()
                and r_h.is_cuda
                and self.config.kernel_backend in (KernelBackend.AUTO, KernelBackend.TRITON)
                and is_triton_available()
                and self.head_dim in (16, 32, 64, 128)
                and self.config.temporal_mode != TemporalMode.BIDIRECTIONAL
            )

            if use_param_triton:
                # ULTRA-FAST ZERO-COPY IN-REGISTER FUSED TRITON PATH (zero kk/k_eff/a/b/w_bwd/tmp HBM buffers!)
                r_6d = r_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                k_6d = k_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                v_6d = v_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                i_6d = iclr_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                wsp_6d = w_sp_raw.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                wtmp_6d = w_tmp_raw.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)

                mix_bwd = float(torch.sigmoid(self.spatial_bwd_mix).item())
                if self.scan_axis == "col":
                    r_ax = r_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    k_ax = k_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    v_ax = v_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    i_ax = i_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    w_ax = wsp_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                else:
                    # 100% ZERO-COPY views!
                    r_ax = r_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    k_ax = k_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    v_ax = v_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    i_ax = i_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    w_ax = wsp_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)

                sp_h = triton_fused_bidir_param_wkv7(
                    r=r_ax,
                    w_raw=w_ax,
                    k_raw=k_ax,
                    v=v_ax,
                    iclr=i_ax,
                    k_k=self.k_k,
                    k_a=self.k_a,
                    r_k=self.r_k_sp,
                    w_bwd_delta=self.w0_sp_bwd_delta,
                    mix_bwd=mix_bwd,
                )
                if self.scan_axis == "col":
                    sp_6d = sp_h.view(bsz, t_len, w_len, h_len, self.num_heads, self.head_dim).permute(
                        0, 1, 3, 2, 4, 5
                    ).contiguous()
                else:
                    sp_6d = sp_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)

                if t_len > 1 or (self.config.enable_temporal_state_passing and (ctx.read_state or ctx.capture_state)):
                    if bsz == 1:
                        # 100% ZERO-COPY strided views + IN-PLACE residual accumulation into sp_6d!
                        r_tm = r_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        k_tm = k_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        v_tm = sp_6d.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        i_tm = iclr_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        w_tm = wtmp_6d.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        out_in = v_tm
                    else:
                        r_tm = r_h.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        k_tm = k_h.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        v_tm = sp_6d.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        i_tm = iclr_h.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        w_tm = wtmp_6d.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        out_in = None

                    prev_state = None
                    if self.config.enable_temporal_state_passing and ctx.read_state:
                        raw_prev = ctx.state_bank.get(self.layer_idx)
                        if raw_prev is not None:
                            expected_hw = h_len * w_len
                            if raw_prev.shape[0] == bsz * expected_hw:
                                prev_state = raw_prev
                            elif raw_prev.shape[0] == expected_hw and bsz > 1:
                                prev_state = raw_prev.unsqueeze(0).expand(bsz, -1, -1, -1, -1).reshape(
                                    bsz * expected_hw, self.num_heads, self.head_dim, self.head_dim
                                )

                    want_capture = bool(self.config.enable_temporal_state_passing and ctx.capture_state)
                    tmp_out, next_state = triton_fused_causal_param_wkv7(
                        r=r_tm,
                        w_raw=w_tm,
                        k_raw=k_tm,
                        v=v_tm,
                        iclr=i_tm,
                        k_k=self.k_k,
                        k_a=self.k_a,
                        r_k=self.r_k_tmp,
                        initial_state=prev_state,
                        output_final_state=want_capture,
                        out_inplace=out_in,
                        res_scale=float(self.temporal_mix.item()),
                    )
                    if want_capture and next_state is not None:
                        ctx.state_bank.set(self.layer_idx, next_state.detach(), base_batch_size=bsz)

                    if out_in is not None:
                        combined_6d = sp_6d  # Updated in-place with zero extra allocation!
                    else:
                        tmp_6d = tmp_out.view(bsz, h_len, w_len, t_len, self.num_heads, self.head_dim).permute(
                            0, 3, 1, 2, 4, 5
                        ).contiguous()
                        combined_6d = sp_6d + self.temporal_mix * tmp_6d
                else:
                    combined_6d = sp_6d
            else:
                # Exact autograd path (training / CPU / FLA / bidirectional temporal)
                w_sp_fwd = -F.softplus(-w_sp_raw) - 0.5
                w_sp_bwd = -F.softplus(-(w_sp_raw + self.w0_sp_bwd_delta)) - 0.5
                w_tmp = -F.softplus(-w_tmp_raw) - 0.5

                kk = F.normalize((k * self.k_k).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, p=2.0)
                k_eff = (k * (1.0 + (iclr - 1.0) * self.k_a)).view(bsz, seq_len, self.num_heads, self.head_dim)
                a_h = -kk
                b_h = kk * iclr_h

                r_6d = r_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                k_6d = k_eff.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                v_6d = v_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                a_6d = a_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                b_6d = b_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                w_spf_6d = w_sp_fwd.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                w_spb_6d = w_sp_bwd.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)

                mix_sp = torch.sigmoid(self.spatial_bwd_mix)

                if self.scan_axis == "col":
                    r_ax = r_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    k_ax = k_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    v_ax = v_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    a_ax = a_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    b_ax = b_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    wf_ax = w_spf_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                    wb_ax = w_spb_6d.permute(0, 1, 3, 2, 4, 5).reshape(bsz * t_len * w_len, h_len, self.num_heads, self.head_dim)
                else:
                    r_ax = r_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    k_ax = k_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    v_ax = v_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    a_ax = a_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    b_ax = b_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    wf_ax = w_spf_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)
                    wb_ax = w_spb_6d.view(bsz * t_len * h_len, w_len, self.num_heads, self.head_dim)

                y_fwd, _ = wkv7_forward(
                    r=r_ax,
                    w=wf_ax,
                    k=k_ax,
                    v=v_ax,
                    a=a_ax,
                    b=b_ax,
                    r_k=self.r_k_sp,
                    initial_state=None,
                    output_final_state=False,
                    reverse=False,
                    kernel_backend=self.config.kernel_backend,
                )
                y_bwd, _ = wkv7_forward(
                    r=r_ax,
                    w=wb_ax,
                    k=k_ax,
                    v=v_ax,
                    a=a_ax,
                    b=b_ax,
                    r_k=self.r_k_sp,
                    initial_state=None,
                    output_final_state=False,
                    reverse=True,
                    kernel_backend=self.config.kernel_backend,
                )
                sp_h = (1.0 - mix_sp) * y_fwd + mix_sp * y_bwd

                if self.scan_axis == "col":
                    sp_6d = sp_h.view(bsz, t_len, w_len, h_len, self.num_heads, self.head_dim).permute(
                        0, 1, 3, 2, 4, 5
                    ).contiguous()
                else:
                    sp_6d = sp_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)

                if t_len > 1 or (self.config.enable_temporal_state_passing and (ctx.read_state or ctx.capture_state)):
                    if bsz == 1:
                        r_tm = r_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        k_tm = k_eff.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        v_tm = sp_6d.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        a_tm = a_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        b_tm = b_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        w_tm = w_tmp.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                    else:
                        def _to_temporal(t4: torch.Tensor) -> torch.Tensor:
                            return (
                                t4.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim)
                                .transpose(1, 2)
                                .contiguous()
                                .view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                            )

                        r_tm = _to_temporal(r_h)
                        k_tm = _to_temporal(k_eff)
                        v_tm = _to_temporal(sp_6d.reshape(bsz, seq_len, self.num_heads, self.head_dim))
                        a_tm = _to_temporal(a_h)
                        b_tm = _to_temporal(b_h)
                        w_tm = _to_temporal(w_tmp.view(bsz, seq_len, self.num_heads, self.head_dim))

                    prev_state = None
                    if self.config.enable_temporal_state_passing and ctx.read_state:
                        raw_prev = ctx.state_bank.get(self.layer_idx)
                        if raw_prev is not None:
                            expected_hw = h_len * w_len
                            if raw_prev.shape[0] == bsz * expected_hw:
                                prev_state = raw_prev
                            elif raw_prev.shape[0] == expected_hw and bsz > 1:
                                prev_state = raw_prev.unsqueeze(0).expand(bsz, -1, -1, -1, -1).reshape(
                                    bsz * expected_hw, self.num_heads, self.head_dim, self.head_dim
                                )

                    want_capture = bool(self.config.enable_temporal_state_passing and ctx.capture_state)

                    if self.config.temporal_mode == TemporalMode.BIDIRECTIONAL and not want_capture:
                        yf, _ = wkv7_forward(
                            r=r_tm,
                            w=w_tm,
                            k=k_tm,
                            v=v_tm,
                            a=a_tm,
                            b=b_tm,
                            r_k=self.r_k_tmp,
                            initial_state=None,
                            output_final_state=False,
                            reverse=False,
                            kernel_backend=self.config.kernel_backend,
                        )
                        yb, _ = wkv7_forward(
                            r=r_tm,
                            w=w_tm,
                            k=k_tm,
                            v=v_tm,
                            a=a_tm,
                            b=b_tm,
                            r_k=self.r_k_tmp,
                            initial_state=None,
                            output_final_state=False,
                            reverse=True,
                            kernel_backend=self.config.kernel_backend,
                        )
                        tmp_h = 0.5 * (yf + yb)
                    else:
                        tmp_h, next_state = wkv7_forward(
                            r=r_tm,
                            w=w_tm,
                            k=k_tm,
                            v=v_tm,
                            a=a_tm,
                            b=b_tm,
                            r_k=self.r_k_tmp,
                            initial_state=prev_state,
                            output_final_state=want_capture,
                            reverse=False,
                            kernel_backend=self.config.kernel_backend,
                        )
                        if want_capture and next_state is not None:
                            ctx.state_bank.set(self.layer_idx, next_state.detach(), base_batch_size=bsz)

                    tmp_6d = tmp_h.view(bsz, h_len, w_len, t_len, self.num_heads, self.head_dim).permute(
                        0, 3, 1, 2, 4, 5
                    ).contiguous()
                    combined_6d = sp_6d + self.temporal_mix * tmp_6d
                else:
                    combined_6d = sp_6d

            # 8) GroupNorm + RWKV-7 data-dependent sigmoid output gate g + warm-started o_proj
            y = combined_6d.reshape(bsz * seq_len, dim)
            y = self.ln_x(y).view(bsz, seq_len, dim)
            y = y * torch.sigmoid(g_raw)
            return self.out_scale * self.o_proj(y)

    return SpatioTemporalRWKV7TimeMix()
