"""Spatiotemporal RWKV-7 TimeMix block designed as a drop-in replacement for Wan 2.2 3D Self-Attention.

Architecture:
    Input hidden_states [B, T*H*W, D]
      -> Optional 3D grid inference (T, H, W) from active context or sequence length
      -> Spatial Pass: Bidirectional WKV7 along alternating 2D spatial scan axes (row / col)
      -> Temporal Pass: Chunk-Causal (or Bidirectional) WKV7 along T per spatial token,
         with explicit constant-size FP32 state caching in RWKVStateBank for infinite-length streaming!
      -> Residual gated output projection back to [B, T*H*W, D]
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from models.rwkv_video.config import KernelBackend, RWKVVideoConfig, TemporalMode
from models.rwkv_video.wkv7_ops import wkv7_forward


@dataclass
class RWKVStateBank:
    """Holds constant-size FP32 WKV7 temporal hidden states across video chunks.

    One state tensor per RWKV-replaced layer:
        shape = [B * H_lat * W_lat, num_heads, head_dim, head_dim], dtype = float32
    Memory footprint is strictly independent of video duration T.
    """

    layer_states: Dict[int, Any] = field(default_factory=dict)
    active_grid_thw: Optional[Tuple[int, int, int]] = None
    chunks_processed: int = 0
    total_latent_frames: int = 0

    def get(self, layer_idx: int) -> Optional[Any]:
        return self.layer_states.get(layer_idx)

    def set(self, layer_idx: int, state: Any) -> None:
        self.layer_states[layer_idx] = state

    def detach_clone(self) -> "RWKVStateBank":
        cloned: Dict[int, Any] = {}
        for k, v in self.layer_states.items():
            if hasattr(v, "detach"):
                cloned[k] = v.detach().clone()
            else:
                cloned[k] = v
        return RWKVStateBank(
            layer_states=cloned,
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


def _infer_grid_thw(seq_len: int, explicit_thw: Optional[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    """Resolve (T, H, W) latent patch grid matching seq_len."""
    if explicit_thw is not None:
        t, h, w = explicit_thw
        if t * h * w == seq_len:
            return (t, h, w)
    # Safe fallback: treat sequence as single temporal frame with square-ish spatial grid
    h = int(math.isqrt(seq_len))
    while h > 1 and (seq_len % h) != 0:
        h -= 1
    w = seq_len // max(1, h)
    return (1, h, w)


def build_spatiotemporal_rwkv7_block(
    hidden_size: int,
    num_heads: int,
    layer_idx: int,
    config: RWKVVideoConfig,
    state_bank: Optional[RWKVStateBank] = None,
):
    """Instantiate a PyTorch SpatioTemporalRWKV7TimeMix module (lazy torch import)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    head_dim = hidden_size // num_heads
    if head_dim * num_heads != hidden_size:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")

    class _WKV7HeadProj(nn.Module):
        """Reusable RWKV-7 parameterization generating (r, w, k, v, a, b) from input x [B, L, D]."""

        def __init__(self, d_model: int, n_heads: int, low_rank_w: int, low_rank_a: int):
            super().__init__()
            self.d_model = d_model
            self.n_heads = n_heads
            self.head_dim = d_model // n_heads

            self.r_proj = nn.Linear(d_model, d_model, bias=False)
            self.k_proj = nn.Linear(d_model, d_model, bias=False)
            self.v_proj = nn.Linear(d_model, d_model, bias=False)

            # Low-rank data-dependent log-decay w = -softplus(w0 + tanh(x @ w1) @ w2) - 0.5
            self.w0 = nn.Parameter(torch.full((d_model,), -2.0))
            self.w1 = nn.Linear(d_model, low_rank_w, bias=False)
            self.w2 = nn.Linear(low_rank_w, d_model, bias=False)
            nn.init.zeros_(self.w2.weight)

            # Low-rank in-context learning rate (iclr) a_gate = sigmoid(a0 + (x @ a1) @ a2)
            self.a0 = nn.Parameter(torch.zeros(d_model))
            self.a1 = nn.Linear(d_model, low_rank_a, bias=False)
            self.a2 = nn.Linear(low_rank_a, d_model, bias=False)
            nn.init.zeros_(self.a2.weight)

            # Key scaling for delta-rule stability
            self.k_k = nn.Parameter(torch.full((1, 1, d_model), 0.85))
            self.k_a = nn.Parameter(torch.full((1, 1, d_model), 1.0))
            self.r_k = nn.Parameter(torch.zeros(n_heads, self.head_dim))

            self.ln_x = nn.GroupNorm(n_heads, d_model, eps=64e-5)
            self.o_proj = nn.Linear(d_model, d_model, bias=False)

        def forward(
            self,
            x: torch.Tensor,
            initial_state: Optional[torch.Tensor] = None,
            output_final_state: bool = False,
            kernel_backend: KernelBackend = KernelBackend.AUTO,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            bsz, seq_len, dim = x.shape
            r = self.r_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)

            # Negative log-decay strictly bounded in (-inf, -0.05] for stability
            w_raw = self.w0 + self.w2(torch.tanh(self.w1(x)))
            w = -F.softplus(-w_raw) - 0.5

            iclr = torch.sigmoid(self.a0 + self.a2(self.a1(x)))
            kk = F.normalize((k * self.k_k).view(bsz, seq_len, self.n_heads, self.head_dim), dim=-1, p=2.0)
            k_eff = (k * (1.0 + (iclr - 1.0) * self.k_a)).view(bsz, seq_len, self.n_heads, self.head_dim)
            r_h = r.view(bsz, seq_len, self.n_heads, self.head_dim)
            w_h = w.view(bsz, seq_len, self.n_heads, self.head_dim)
            v_h = v.view(bsz, seq_len, self.n_heads, self.head_dim)
            iclr_h = iclr.view(bsz, seq_len, self.n_heads, self.head_dim)

            a_in = -kk
            b_in = kk * iclr_h

            y_h, next_state = wkv7_forward(
                r=r_h,
                w=w_h,
                k=k_eff,
                v=v_h,
                a=a_in,
                b=b_in,
                initial_state=initial_state,
                output_final_state=output_final_state,
                kernel_backend=kernel_backend,
            )

            # RWKV-7 bonus term: (r * k * r_k).sum(-1, keepdim=True) * v
            bonus = (r_h * k_eff * self.r_k.view(1, 1, self.n_heads, self.head_dim)).sum(dim=-1, keepdim=True) * v_h
            y = (y_h + bonus).reshape(bsz * seq_len, dim)
            y = self.ln_x(y).view(bsz, seq_len, dim)
            return self.o_proj(y), next_state

    class SpatioTemporalRWKV7TimeMix(nn.Module):
        """Drop-in replacement for Wan 2.2 3D Self-Attention (`block.attn1`).

        Accepts the exact Diffusers WanAttention call signature:
            forward(hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None, ...)
        so `WanTransformerBlock.forward` works with zero modifications to Diffusers internals.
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
            self._state_bank = state_bank

            lw = min(config.low_rank_decay_dim, hidden_size)
            la = min(config.low_rank_iclr_dim, hidden_size)

            # Spatial bidirectional RWKV-7 branch
            self.spatial_fwd = _WKV7HeadProj(hidden_size, num_heads, lw, la)
            self.spatial_bwd = _WKV7HeadProj(hidden_size, num_heads, lw, la)
            self.spatial_gate = nn.Parameter(torch.tensor(0.5))

            # Temporal RWKV-7 branch (causal with State Passing or bidirectional)
            self.temporal_norm = nn.LayerNorm(hidden_size, eps=1e-6)
            self.temporal_fwd = _WKV7HeadProj(hidden_size, num_heads, lw, la)
            self.temporal_bwd = (
                _WKV7HeadProj(hidden_size, num_heads, lw, la)
                if config.temporal_mode == TemporalMode.BIDIRECTIONAL
                else None
            )
            self.temporal_scale = nn.Parameter(torch.tensor(0.25))

        def attach_state_bank(self, bank: Optional[RWKVStateBank]) -> None:
            self._state_bank = bank

        @torch.no_grad()
        def init_from_wan_attention(self, wan_attn: nn.Module) -> bool:
            """Warm-start spatial & temporal R/K/V/O projections from original Wan 2.2 Attention weights."""
            to_q = getattr(wan_attn, "to_q", None)
            to_k = getattr(wan_attn, "to_k", None)
            to_v = getattr(wan_attn, "to_v", None)
            to_out = getattr(wan_attn, "to_out", None)
            out_lin = to_out[0] if isinstance(to_out, (nn.ModuleList, nn.Sequential)) and len(to_out) > 0 else to_out

            if not all(isinstance(m, nn.Linear) for m in (to_q, to_k, to_v, out_lin)):
                return False
            if to_q.weight.shape != self.spatial_fwd.r_proj.weight.shape:
                return False

            for branch in (self.spatial_fwd, self.spatial_bwd, self.temporal_fwd):
                branch.r_proj.weight.copy_(to_q.weight)
                branch.k_proj.weight.copy_(to_k.weight)
                branch.v_proj.weight.copy_(to_v.weight)
                branch.o_proj.weight.copy_(out_lin.weight)
            if self.temporal_bwd is not None:
                self.temporal_bwd.r_proj.weight.copy_(to_q.weight)
                self.temporal_bwd.k_proj.weight.copy_(to_k.weight)
                self.temporal_bwd.v_proj.weight.copy_(to_v.weight)
                self.temporal_bwd.o_proj.weight.copy_(out_lin.weight)
            return True

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            rotary_emb: Optional[Any] = None,
            grid_thw: Optional[Tuple[int, int, int]] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            del encoder_hidden_states, attention_mask, rotary_emb, kwargs

            bsz, seq_len, dim = hidden_states.shape
            active_thw = grid_thw or (self._state_bank.active_grid_thw if self._state_bank is not None else None)
            t_len, h_len, w_len = _infer_grid_thw(seq_len, active_thw)

            # 1) Spatial Pass: [B, T, H, W, D] -> [B*T, H*W, D]
            x_5d = hidden_states.view(bsz, t_len, h_len, w_len, dim)
            if self.scan_axis == "col":
                x_sp = x_5d.permute(0, 1, 3, 2, 4).reshape(bsz * t_len, w_len * h_len, dim)
            else:
                x_sp = x_5d.reshape(bsz * t_len, h_len * w_len, dim)

            sp_fwd, _ = self.spatial_fwd(
                x_sp,
                initial_state=None,
                output_final_state=False,
                kernel_backend=self.config.kernel_backend,
            )
            sp_bwd_rev, _ = self.spatial_bwd(
                torch.flip(x_sp, dims=[1]),
                initial_state=None,
                output_final_state=False,
                kernel_backend=self.config.kernel_backend,
            )
            sp_bwd = torch.flip(sp_bwd_rev, dims=[1])
            g = torch.sigmoid(self.spatial_gate)
            sp_out = g * sp_fwd + (1.0 - g) * sp_bwd

            if self.scan_axis == "col":
                sp_5d = sp_out.view(bsz, t_len, w_len, h_len, dim).permute(0, 1, 3, 2, 4).contiguous()
            else:
                sp_5d = sp_out.view(bsz, t_len, h_len, w_len, dim)

            # 2) Temporal Pass: [B, H, W, T, D] -> [B*H*W, T, D]
            if t_len > 1 or (self._state_bank is not None and self.config.enable_temporal_state_passing):
                x_tmp = self.temporal_norm(sp_5d).permute(0, 2, 3, 1, 4).reshape(bsz * h_len * w_len, t_len, dim)
                use_state = self.config.enable_temporal_state_passing and self._state_bank is not None
                prev_state = self._state_bank.get(self.layer_idx) if use_state else None
                if prev_state is not None and prev_state.shape[0] != x_tmp.shape[0]:
                    # Resolution changed between shots; cleanly reset state for this layer
                    prev_state = None

                tmp_fwd, next_state = self.temporal_fwd(
                    x_tmp,
                    initial_state=prev_state,
                    output_final_state=use_state,
                    kernel_backend=self.config.kernel_backend,
                )
                if use_state and next_state is not None and self._state_bank is not None:
                    self._state_bank.set(self.layer_idx, next_state)

                if self.temporal_bwd is not None:
                    tmp_bwd_rev, _ = self.temporal_bwd(
                        torch.flip(x_tmp, dims=[1]),
                        initial_state=None,
                        output_final_state=False,
                        kernel_backend=self.config.kernel_backend,
                    )
                    tmp_out = 0.5 * (tmp_fwd + torch.flip(tmp_bwd_rev, dims=[1]))
                else:
                    tmp_out = tmp_fwd

                tmp_5d = tmp_out.view(bsz, h_len, w_len, t_len, dim).permute(0, 3, 1, 2, 4).contiguous()
                fused_5d = sp_5d + self.temporal_scale * tmp_5d
            else:
                fused_5d = sp_5d

            return fused_5d.reshape(bsz, seq_len, dim)

    return SpatioTemporalRWKV7TimeMix()
