"""Fused Spatiotemporal RWKV-7 TimeMix (v2.2) — Drop-in replacement for Wan 2.2 3D Self-Attention.

Upgrades in v2.2 (14B Wan2.2-I2V-A14B Hardware-Verified):
  1. Single Fused In-Projection `rkvg_proj: D -> 4*D`.
  2. Zero-copy 3D Causal-T / Symmetric-HW Depthwise Token Shift + cross-chunk `shift_states` continuity.
  3. Exact preservation of Wan 2.2 `norm_q`/`norm_k` (`rms_norm_across_heads`) and 3D Axial RoPE on spatial (r, k),
     while keeping temporal WKV7 RoPE-free by default (`temporal_use_rope=False`) to prevent cross-chunk phase jumps.
  4. 100% `torch.utils.checkpoint` (`--grad-checkpoint`) recomputation determinism:
     tracks `v_first_layer_idx` and `self.training` so forward and backward recomputation never diverge.
  5. Bounded Regional Spatial-Pooled Temporal WKV7 (`temporal_grid_max_h=6, temporal_grid_max_w=10`) + Pinned-CPU
     State Offload: slashes 14B 720p 30-layer FP32 temporal state from 263.7 GB -> 4.5 GB (and <0.2 GB when offloaded),
     while accelerating Temporal WKV7 60x and preserving 100% full-resolution Spatial Bi-WKV7 detail!
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from models.rwkv_video.config import KernelBackend, RWKVVideoConfig, TemporalMode
from models.rwkv_video.triton_fused_wkv7 import (
    is_triton_available,
    triton_fused_bidir_param_wkv7,
    triton_fused_causal_param_wkv7,
)
from models.rwkv_video.triton_sm120_fusion import (
    triton_apply_wan_rope_pair,
    triton_chunk16_bidir_2d_wkv7,
    triton_chunk16_causal_wkv7,
    triton_fused_3d_token_shift,
    triton_fused_groupnorm_gate_scale,
)
from models.rwkv_video.wkv7_ops import wkv7_forward


@dataclass
class RWKVStateBank:
    """Holds bounded FP32 WKV7 temporal hidden states + causal 3D token-shift frames across video chunks.

    Temporal WKV7 state tensor per RWKV-replaced layer:
        shape = [B_base * H_g * W_g, num_heads, head_dim, head_dim], dtype = float32
        where H_g = min(H_lat, temporal_grid_max_h), W_g = min(W_lat, temporal_grid_max_w).
    Supports `.offload_to_cpu()` / `.to_device(device)` so multi-clip / dual-expert states consume
    near-zero idle GPU VRAM while utilizing abundant host RAM (e.g. 471 GiB on 82 server).
    """

    layer_states: Dict[int, Any] = field(default_factory=dict)
    shift_states: Dict[int, Any] = field(default_factory=dict)
    base_batch_size: int = 1
    active_grid_thw: Optional[Tuple[int, int, int]] = None
    chunks_processed: int = 0
    total_latent_frames: int = 0

    def get(self, layer_idx: int, target_device: Optional[Any] = None) -> Optional[Any]:
        st = self.layer_states.get(layer_idx)
        if st is not None and target_device is not None and hasattr(st, "device") and st.device != target_device:
            # Transfer offloaded BF16 state directly to GPU without 2x FP32 expansion (Triton upcasts in SRAM registers!)
            return st.to(device=target_device, non_blocking=True)
        return st

    def set(self, layer_idx: int, state: Any, base_batch_size: int = 1, offload_cpu: bool = False) -> None:
        import torch

        if offload_cpu and hasattr(state, "is_cuda") and state.is_cuda:
            # Store offloaded CPU host snapshot in compact BF16 WITHOUT dynamic `pin_memory()`
            # (`cudaHostRegister` on multi-GB buffers stalls Linux page tables for 2-3s/layer!).
            self.layer_states[layer_idx] = state.detach().to(device="cpu", dtype=torch.bfloat16, non_blocking=False)
        else:
            self.layer_states[layer_idx] = state
        self.base_batch_size = base_batch_size

    def get_shift(self, layer_idx: int, target_device: Optional[Any] = None, target_dtype: Optional[Any] = None) -> Optional[Any]:
        sh = self.shift_states.get(layer_idx)
        if sh is not None and hasattr(sh, "to"):
            if (target_device is not None and sh.device != target_device) or (
                target_dtype is not None and sh.dtype != target_dtype
            ):
                return sh.to(
                    device=target_device if target_device is not None else sh.device,
                    dtype=target_dtype if target_dtype is not None else sh.dtype,
                    non_blocking=True,
                )
        return sh

    def set_shift(self, layer_idx: int, last_frame_5d: Any, offload_cpu: bool = False) -> None:
        if offload_cpu and hasattr(last_frame_5d, "is_cuda") and last_frame_5d.is_cuda:
            self.shift_states[layer_idx] = last_frame_5d.detach().to(device="cpu", non_blocking=False)
        else:
            self.shift_states[layer_idx] = last_frame_5d

    def offload_to_cpu(self, pin: bool = False) -> "RWKVStateBank":
        """Move all stored layer_states and shift_states off GPU into host RAM."""
        import torch

        for idx_d, d in enumerate((self.layer_states, self.shift_states)):
            for k, v in list(d.items()):
                if hasattr(v, "is_cuda") and v.is_cuda:
                    dt = torch.bfloat16 if idx_d == 0 else v.dtype
                    cv = v.detach().to(device="cpu", dtype=dt)
                    if pin and cv.numel() * cv.element_size() <= 64 * 1024 * 1024:
                        try:
                            cv = cv.pin_memory()
                        except Exception:
                            pass
                    d[k] = cv
        return self

    def detach_clone(self, offload_cpu: bool = False) -> "RWKVStateBank":
        cloned: Dict[int, Any] = {}
        for k, v in self.layer_states.items():
            if hasattr(v, "detach"):
                t = v.detach().to("cpu") if offload_cpu else v.detach().clone()
                cloned[k] = t
            else:
                cloned[k] = v
        cloned_shift: Dict[int, Any] = {}
        for k, v in self.shift_states.items():
            if hasattr(v, "detach"):
                t = v.detach().to("cpu") if offload_cpu else v.detach().clone()
                cloned_shift[k] = t
            else:
                cloned_shift[k] = v
        return RWKVStateBank(
            layer_states=cloned,
            shift_states=cloned_shift,
            base_batch_size=self.base_batch_size,
            active_grid_thw=self.active_grid_thw,
            chunks_processed=self.chunks_processed,
            total_latent_frames=self.total_latent_frames,
        )

    def reset(self) -> None:
        self.layer_states.clear()
        self.shift_states.clear()
        self.chunks_processed = 0
        self.total_latent_frames = 0

    def estimated_memory_mb(self, gpu_only: bool = False) -> float:
        total_bytes = 0
        for d in (self.layer_states, self.shift_states):
            for v in d.values():
                if hasattr(v, "numel") and hasattr(v, "element_size"):
                    if gpu_only and hasattr(v, "is_cuda") and not v.is_cuda:
                        continue
                    total_bytes += int(v.numel()) * int(v.element_size())
        return round(total_bytes / (1024.0 * 1024.0), 2)

    def estimated_vram_mb(self) -> float:
        return self.estimated_memory_mb(gpu_only=True)


@dataclass
class RWKVForwardContext:
    """Transformer-wide execution context shared across all fused RWKV-7 blocks in one forward pass."""

    state_bank: RWKVStateBank = field(default_factory=RWKVStateBank)
    grid_thw: Optional[Tuple[int, int, int]] = None
    current_sigma: Optional[Any] = None  # 0-D GPU/CPU float tensor in [0, 1] for noise-gated State Passing
    v_first: Optional[Any] = None
    v_first_layer_idx: Optional[int] = None  # Guarantees deterministic branch selection under torch.utils.checkpoint!
    read_state: bool = True
    capture_state: bool = False  # Only True during clean t=0 state-extraction pass (prevents CFG corruption!)
    capture_bridge_pairs: bool = False
    force_teacher_only: bool = False  # Used for zero-deepcopy teacher velocity pass in Stage 2
    immediate_layer_backward_fn: Optional[Callable[[int, Any, Any], float]] = None
    immediate_layer_losses: List[float] = field(default_factory=list)
    bridge_captures: Dict[int, Tuple[Any, Any]] = field(default_factory=dict)

    def begin_forward(self) -> None:
        """Reset per-forward ephemeral caches before block 0 runs."""
        self.v_first = None
        self.v_first_layer_idx = None
        if self.capture_bridge_pairs:
            self.bridge_captures.clear()
        if self.immediate_layer_backward_fn is not None:
            self.immediate_layer_losses.clear()


def _infer_grid_thw(seq_len: int, explicit_thw: Optional[Tuple[int, int, int]]) -> Tuple[int, int, int]:
    """Resolve and strictly validate (T, H, W) latent patch grid matching seq_len."""
    if explicit_thw is not None:
        t, h, w = explicit_thw
        if t * h * w == seq_len:
            return (t, h, w)
        raise ValueError(
            f"Explicit grid_thw={explicit_thw} (product={t * h * w}) does not match seq_len={seq_len}. "
            "Refusing to silently flatten temporal dimension T=1."
        )
    h = int(math.isqrt(seq_len))
    while h > 1 and (seq_len % h) != 0:
        h -= 1
    w = seq_len // max(1, h)
    return (1, h, w)


def _apply_wan_rotary_emb(x_bh: Any, rotary_emb: Any) -> Any:
    """Apply Wan 2.2 3D Axial RoPE to tensor `x_bh` of shape [B, L, H, D_head]."""
    import torch

    if rotary_emb is None:
        return x_bh

    orig_dtype = x_bh.dtype
    bsz, seq_len, n_heads, head_dim = x_bh.shape

    if isinstance(rotary_emb, (tuple, list)) and len(rotary_emb) == 2:
        cos, sin = rotary_emb
        if cos is None or sin is None:
            return x_bh
        if cos.ndim == 2:
            cos = cos.unsqueeze(0).unsqueeze(2)
            sin = sin.unsqueeze(0).unsqueeze(2)
        elif cos.ndim == 3:
            cos = cos.unsqueeze(2)
            sin = sin.unsqueeze(2)
        elif cos.ndim == 4 and cos.shape[1] != seq_len and cos.shape[2] == seq_len:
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


_CACHED_RWKV7_CLASSES: Optional[Tuple[Any, Any]] = None


def _get_rwkv7_module_classes() -> Tuple[Any, Any]:
    """Build single module-scoped (_RMSNormCompat, SpatioTemporalRWKV7TimeMix) classes once so torch.compile sees 1 type_id across all 40 blocks."""
    global _CACHED_RWKV7_CLASSES
    if _CACHED_RWKV7_CLASSES is not None:
        return _CACHED_RWKV7_CLASSES

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _RMSNormCompat(nn.Module):
        """Lightweight RMSNorm matching Diffusers Wan `norm_q`/`norm_k` (`rms_norm_across_heads`)."""

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if hasattr(F, "rms_norm"):
                return F.rms_norm(x, (x.shape[-1],), self.weight, self.eps)
            orig = x.dtype
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
            return (xf * inv_rms).to(dtype=orig) * self.weight

    class SpatioTemporalRWKV7TimeMix(nn.Module):
        """Fused RWKV-7 Goose Spatiotemporal TimeMix replacing Wan 2.2 `block.attn1`."""

        is_rwkv7_fused = True

        def __init__(
            self,
            hidden_size: int,
            num_heads: int,
            head_dim: int,
            layer_idx: int,
            config: RWKVVideoConfig,
            context: RWKVForwardContext,
            is_first_rwkv_layer: bool = False,
        ):
            super().__init__()
            self.hidden_size = hidden_size
            self.num_heads = num_heads
            self.head_dim = head_dim
            self.layer_idx = layer_idx
            self.config = config
            self.is_first_rwkv_layer = bool(is_first_rwkv_layer)
            self.scan_axis = config.scan_orientation_for_layer(layer_idx)
            self._context = context
            stride_sp = max(1, int(getattr(config, "state_pass_layer_stride", 1)))
            replaced_all = config.replaced_layer_indices(max(layer_idx + 1, 40))
            ord_idx = replaced_all.index(layer_idx) if layer_idx in replaced_all else layer_idx
            self.carries_cross_chunk_state = bool(
                config.enable_temporal_state_passing and ((ord_idx % stride_sp) == 0)
            )
            self.has_kf_state = bool(getattr(config, "enable_keyframe_rwkv_state", False) and (layer_idx % 4 == 3))

            lw = min(config.low_rank_decay_dim, hidden_size)
            la = min(config.low_rank_iclr_dim, hidden_size)

            # 1) Zero-init 3D causal-T / symmetric-HW depthwise token shift (native padding=(1,1,1) -> zero F.pad copy!)
            self.token_shift_3d = (
                nn.Conv3d(
                    hidden_size,
                    hidden_size,
                    kernel_size=(2, 3, 3),
                    padding=(1, 1, 1),
                    groups=hidden_size,
                    bias=False,
                )
                if config.enable_3d_token_shift
                else None
            )
            self._shift_known_zero = False
            if self.token_shift_3d is not None:
                nn.init.zeros_(self.token_shift_3d.weight)
                self._shift_known_zero = True

            # 2) Single fused projection for [r, k, v, g] (1 GEMM)
            self.rkvg_proj = nn.Linear(hidden_size, 4 * hidden_size, bias=False)

            # Warm-startable Q/K RMSNorm
            self.norm_r: nn.Module = _RMSNormCompat(hidden_size, eps=1e-6)
            self.norm_k: nn.Module = _RMSNormCompat(hidden_size, eps=1e-6)

            # 3) Low-rank parameterization for spatial & temporal decay + iclr + v_first gate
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

            # Cross-layer v_first value residual gate (RWKV-7 Goose: omitted on first RWKV layer so 0 unused DDP params!)
            if config.enable_v_first and not is_first_rwkv_layer:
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
            self.kf_mix = nn.Parameter(torch.zeros(num_heads)) if self.has_kf_state else None

            # 4) GroupNorm + gated output projection
            self.ln_x = nn.GroupNorm(num_heads, hidden_size, eps=64e-5)
            self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            self.out_scale = nn.Parameter(torch.ones(1))

            def _on_load_state_dict(_mod, *_args):
                _mod._shift_known_zero = False

            self.register_load_state_dict_post_hook(_on_load_state_dict)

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

            self.rkvg_proj.weight[0:d].copy_(to_q.weight)
            self.rkvg_proj.weight[d : 2 * d].copy_(to_k.weight)
            self.rkvg_proj.weight[2 * d : 3 * d].copy_(to_v.weight)
            nn.init.normal_(self.rkvg_proj.weight[3 * d : 4 * d], mean=0.0, std=0.02)

            self.o_proj.weight.copy_(out_lin.weight)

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

        def _apply_3d_shift(
            self,
            x: torch.Tensor,
            bsz: int,
            t_len: int,
            h_len: int,
            w_len: int,
            ctx: RWKVForwardContext,
        ) -> torch.Tensor:
            if self.token_shift_3d is None or (t_len == 1 and h_len == 1 and w_len == 1):
                return x
            # Note: checking `self.training` ensures torch.utils.checkpoint's no_grad forward and
            # enable_grad backward recomputation take the EXACT same branch!
            if self.training or torch.is_grad_enabled():
                self._shift_known_zero = False
            elif self._shift_known_zero and not ctx.capture_state:
                return x

            use_fast_shift = (
                not self.training
                and not torch.is_grad_enabled()
                and x.is_cuda
                and self.config.kernel_backend in (KernelBackend.AUTO, KernelBackend.TRITON)
                and is_triton_available()
            )
            if use_fast_shift:
                prev_shift = None
                if self.config.enable_temporal_state_passing and ctx.read_state:
                    raw_prev_shift = ctx.state_bank.get_shift(
                        self.layer_idx,
                        target_device=x.device,
                        target_dtype=x.dtype,
                    )
                    if raw_prev_shift is not None and raw_prev_shift.shape[2:] == (1, h_len, w_len):
                        if raw_prev_shift.shape[0] == bsz:
                            prev_shift = raw_prev_shift
                        elif raw_prev_shift.shape[0] == 1 and bsz > 1:
                            prev_shift = raw_prev_shift.expand(bsz, -1, -1, -1, -1)

                if self.config.enable_temporal_state_passing and ctx.capture_state:
                    last_f = (
                        x.view(bsz, t_len, h_len, w_len, self.hidden_size)[:, -1:, :, :, :]
                        .permute(0, 4, 1, 2, 3)
                        .contiguous()
                    )
                    ctx.state_bank.set_shift(
                        self.layer_idx,
                        last_f.detach(),
                        offload_cpu=self.config.offload_state_to_cpu,
                    )

                if self._shift_known_zero:
                    return x
                return triton_fused_3d_token_shift(
                    x=x,
                    weight_5d=self.token_shift_3d.weight,
                    bsz=bsz,
                    t_len=t_len,
                    h_len=h_len,
                    w_len=w_len,
                    prev_shift_5d=prev_shift,
                )

            x_5d = x.view(bsz, t_len, h_len, w_len, self.hidden_size).permute(0, 4, 1, 2, 3).contiguous()

            prev_shift = None
            if self.config.enable_temporal_state_passing and ctx.read_state:
                raw_prev_shift = ctx.state_bank.get_shift(
                    self.layer_idx,
                    target_device=x_5d.device,
                    target_dtype=x_5d.dtype,
                )
                if raw_prev_shift is not None and raw_prev_shift.shape[2:] == (1, h_len, w_len):
                    if raw_prev_shift.shape[0] == bsz:
                        prev_shift = raw_prev_shift
                    elif raw_prev_shift.shape[0] == 1 and bsz > 1:
                        prev_shift = raw_prev_shift.expand(bsz, -1, -1, -1, -1)

            if self.config.enable_temporal_state_passing and ctx.capture_state:
                ctx.state_bank.set_shift(
                    self.layer_idx,
                    x_5d[:, :, -1:, :, :].detach(),
                    offload_cpu=self.config.offload_state_to_cpu,
                )

            w_3d = self.token_shift_3d.weight
            # Decompose depthwise Conv3d(kernel=(2,3,3), groups=C) into two 2D depthwise convs:
            # 100% mathematically identical & checkpoint-compatible, while avoiding ROCm MIOpen
            # Conv3d workspace explosion (6-18 GiB on 720p).
            w_prev = w_3d[:, :, 0]
            w_curr = w_3d[:, :, 1]

            def _dw2d_t(z_bcthw: torch.Tensor, w_c133: torch.Tensor) -> torch.Tensor:
                b_d, c_d, t_d, h_d, w_d = z_bcthw.shape
                y_2d = F.conv2d(
                    z_bcthw.permute(0, 2, 1, 3, 4).reshape(b_d * t_d, c_d, h_d, w_d),
                    w_c133,
                    bias=None,
                    stride=1,
                    padding=1,
                    groups=c_d,
                )
                return y_2d.reshape(b_d, t_d, c_d, h_d, w_d).permute(0, 2, 1, 3, 4)

            if prev_shift is not None:
                x_prev = torch.cat([prev_shift, x_5d[:, :, :-1, :, :]], dim=2)
                delta = _dw2d_t(x_prev, w_prev) + _dw2d_t(x_5d, w_curr)
            else:
                delta = _dw2d_t(x_5d, w_curr)
                if t_len > 1:
                    delta_prev = _dw2d_t(x_5d[:, :, :-1, :, :], w_prev)
                    delta = torch.cat([delta[:, :, :1, :, :], delta[:, :, 1:, :, :] + delta_prev], dim=2)

            return x + delta.permute(0, 2, 3, 4, 1).reshape(bsz, t_len * h_len * w_len, self.hidden_size)

        @staticmethod
        def _resolve_temporal_grid(
            h_len: int,
            w_len: int,
            n_heads: int,
            h_dim: int,
            max_h: int,
            max_w: int,
            max_mb: float,
        ) -> Tuple[int, int]:
            th = min(h_len, max(1, int(max_h)))
            tw = min(w_len, max(1, int(max_w)))
            bytes_per_cell = n_heads * h_dim * h_dim * 4
            max_cells = max(1, int((max_mb * 1024.0 * 1024.0) // max(1, bytes_per_cell)))
            if th * tw > max_cells:
                scale = math.sqrt(max_cells / float(th * tw))
                th = max(1, min(th, int(math.floor(th * scale))))
                tw = max(1, min(tw, int(math.floor(tw * scale))))
            return th, tw

        @staticmethod
        def _build_1d_resample_matrix(src_n: int, dst_n: int, device: Any, dtype: Any):
            """Construct exact 1D linear resampling matrix `[dst_n, src_n]` on TensorCores (zero 2D gridDim.y 65535 bug!)."""
            import torch

            if src_n == dst_n:
                return torch.eye(src_n, device=device, dtype=dtype)
            # Map destination bin centers smoothly onto source coordinates (align_corners=False semantics)
            dst_coords = (torch.arange(dst_n, device=device, dtype=torch.float32) + 0.5) * (src_n / float(dst_n)) - 0.5
            if dst_n < src_n:
                # Area-averaging box filter of radius `0.5 * (src_n / dst_n)`
                src_idx = torch.arange(src_n, device=device, dtype=torch.float32).unsqueeze(0)
                lo = torch.arange(dst_n, device=device, dtype=torch.float32).unsqueeze(1) * (src_n / float(dst_n))
                hi = (torch.arange(dst_n, device=device, dtype=torch.float32).unsqueeze(1) + 1.0) * (src_n / float(dst_n))
                overlap = (torch.minimum(hi, src_idx + 1.0) - torch.maximum(lo, src_idx)).clamp(min=0.0)
                mat = overlap / overlap.sum(dim=1, keepdim=True).clamp(min=1e-6)
                return mat.to(dtype=dtype)
            # Linear interpolation upsampling
            c_clamped = dst_coords.clamp(0.0, float(src_n - 1))
            i0 = torch.floor(c_clamped).long()
            i1 = (i0 + 1).clamp(max=src_n - 1)
            w1 = (c_clamped - i0.float()).unsqueeze(1)
            mat = torch.zeros((dst_n, src_n), device=device, dtype=torch.float32)
            mat.scatter_add_(1, i0.unsqueeze(1), 1.0 - w1)
            mat.scatter_add_(1, i1.unsqueeze(1), w1)
            return mat.to(dtype=dtype)

        @classmethod
        def _pool_spatial_for_temporal(
            cls,
            t4: torch.Tensor,
            bsz: int,
            t_len: int,
            h_len: int,
            w_len: int,
            th: int,
            tw: int,
            dim: int,
            n_heads: int,
            h_dim: int,
            mh_down: Any,
            mw_down: Any,
        ) -> torch.Tensor:
            """FP32-safe separable matmul pooling `(H, W) -> (th, tw)` -> `[B*th*tw, T, H_heads, D_head]`."""
            import torch

            orig_dt = t4.dtype
            x_hwd = t4.reshape(bsz * t_len, h_len, w_len * dim).float()
            p_h = torch.matmul(mh_down.float(), x_hwd).view(bsz * t_len * th, w_len, dim)
            p_hw = torch.matmul(mw_down.float(), p_h).to(dtype=orig_dt).view(bsz, t_len, th * tw, dim)
            return p_hw.transpose(1, 2).contiguous().view(bsz * th * tw, t_len, n_heads, h_dim)

        @classmethod
        def _upsample_temporal_to_spatial(
            cls,
            tmp_out: torch.Tensor,
            bsz: int,
            t_len: int,
            th: int,
            tw: int,
            h_len: int,
            w_len: int,
            dim: int,
            n_heads: int,
            h_dim: int,
            mh_up: Any,
            mw_up: Any,
        ) -> torch.Tensor:
            """FP32-safe separable bilinear upsampling `[B*th*tw, T, H_heads, D_head]` -> `[B, T, H, W, H_heads, D_head]`."""
            import torch

            orig_dt = tmp_out.dtype
            y_thw = tmp_out.view(bsz, th * tw, t_len, dim).transpose(1, 2).contiguous().view(bsz * t_len, th, tw * dim).float()
            u_h = torch.matmul(mh_up.float(), y_thw).view(bsz * t_len * h_len, tw, dim)
            u_hw = torch.matmul(mw_up.float(), u_h).to(dtype=orig_dt).view(bsz, t_len, h_len, w_len, n_heads, h_dim)
            return u_hw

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

            # Auto-bounded regional temporal grid `(th, tw)` keeps 5B/480p 100% zero-copy unpooled while capping
            # 14B/720p per-layer FP32 temporal state to <= 256MB (~240MB instead of 8.79GB!)
            th, tw = self._resolve_temporal_grid(
                h_len=h_len,
                w_len=w_len,
                n_heads=self.num_heads,
                h_dim=self.head_dim,
                max_h=self.config.temporal_grid_max_h,
                max_w=self.config.temporal_grid_max_w,
                max_mb=self.config.temporal_max_state_mb_per_layer,
            )
            use_spatial_pool = (th < h_len) or (tw < w_len)
            mh_down = mw_down = mh_up = mw_up = None
            if use_spatial_pool:
                mh_down = self._build_1d_resample_matrix(h_len, th, hidden_states.device, hidden_states.dtype)
                mw_down = self._build_1d_resample_matrix(w_len, tw, hidden_states.device, hidden_states.dtype)
                mh_up = self._build_1d_resample_matrix(th, h_len, hidden_states.device, hidden_states.dtype)
                mw_up = self._build_1d_resample_matrix(tw, w_len, hidden_states.device, hidden_states.dtype)

            # 1) Zero-copy causal-T / symmetric-HW 3D token shift
            x_in = self._apply_3d_shift(hidden_states, bsz, t_len, h_len, w_len, ctx)

            # 2) Single fused GEMM -> [r, k, v, g]
            rkvg = self.rkvg_proj(x_in)
            r_raw, k_raw, v, g_raw = rkvg.chunk(4, dim=-1)

            # Preserve Wan 2.2 Q/K RMSNorm
            r_norm = self.norm_r(r_raw)
            k_norm = self.norm_k(k_raw)

            # 3) RWKV-7 Goose cross-layer v_first value residual (checkpoint-recompute deterministic via v_first_layer_idx!)
            if self.config.enable_v_first:
                if self.is_first_rwkv_layer or ctx.v_first is None or ctx.v_first_layer_idx == self.layer_idx or ctx.v_first.shape != v.shape:
                    ctx.v_first = v.detach() if self.training else v
                    ctx.v_first_layer_idx = self.layer_idx
                elif self.v_lora_down is not None and self.v_lora_up is not None and self.v0 is not None:
                    v_gate = torch.sigmoid(self.v0 + self.v_lora_up(torch.tanh(self.v_lora_down(x_in))))
                    v = torch.lerp(v, ctx.v_first, v_gate)

            # `not self.training` guarantees torch.utils.checkpoint's no_grad forward & enable_grad recompute
            # execute the exact same autograd path!
            use_param_triton = (
                not self.training
                and not torch.is_grad_enabled()
                and hidden_states.is_cuda
                and self.config.kernel_backend in (KernelBackend.AUTO, KernelBackend.TRITON)
                and is_triton_available()
                and self.head_dim in (16, 32, 64, 128)
                and self.config.temporal_mode != TemporalMode.BIDIRECTIONAL
            )

            # 4) Spatial (r, k) gets 3D Axial RoPE; Temporal (r, k) stays RoPE-free by default
            r_h_unrot = r_norm.view(bsz, seq_len, self.num_heads, self.head_dim)
            k_h_unrot = k_norm.view(bsz, seq_len, self.num_heads, self.head_dim)
            if self.config.preserve_3d_rope and rotary_emb is not None:
                use_triton_rope = (
                    hidden_states.is_cuda
                    and self.config.kernel_backend in (KernelBackend.AUTO, KernelBackend.TRITON)
                    and is_triton_available()
                )
                rope_pair = (
                    triton_apply_wan_rope_pair(r_h_unrot, k_h_unrot, rotary_emb)
                    if use_triton_rope
                    else None
                )
                if rope_pair is not None:
                    r_sp_h, k_sp_h = rope_pair
                else:
                    r_sp_h = _apply_wan_rotary_emb(r_h_unrot, rotary_emb)
                    k_sp_h = _apply_wan_rotary_emb(k_h_unrot, rotary_emb)
            else:
                r_sp_h = r_h_unrot
                k_sp_h = k_h_unrot

            r_tm_src_h, k_tm_src_h = (r_sp_h, k_sp_h) if self.config.temporal_use_rope else (r_h_unrot, k_h_unrot)

            # 5) Low-rank decays & delta-rule in-context learning rate (iclr)
            w_mid = torch.tanh(self.w_lora_down(x_in))
            w_sp_raw = self.w0_sp + self.w_sp_up(w_mid)
            w_tmp_raw = self.w0_tmp + self.w_tmp_up(w_mid)
            iclr = torch.sigmoid(self.a0 + self.a_lora_up(self.a_lora_down(x_in)))
            v_h = (
                v.unflatten(-1, (self.num_heads, self.head_dim))
                if use_param_triton
                else v.contiguous().view(bsz, seq_len, self.num_heads, self.head_dim)
            )
            iclr_h = iclr.view(bsz, seq_len, self.num_heads, self.head_dim)
            decay_bias = float(getattr(self.config, "decay_floor_bias", 0.5))
            do_kf_state = bool(self.has_kf_state and self.kf_mix is not None and t_len > 1)

            if use_param_triton:
                bt_outer = bsz * t_len
                r_5d = r_sp_h.view(bt_outer, h_len, w_len, self.num_heads, self.head_dim)
                k_5d = k_sp_h.view(bt_outer, h_len, w_len, self.num_heads, self.head_dim)
                i_5d = iclr_h.view(bt_outer, h_len, w_len, self.num_heads, self.head_dim)
                wsp_5d = w_sp_raw.view(bt_outer, h_len, w_len, self.num_heads, self.head_dim)
                if v_h.is_contiguous():
                    v_5d = v_h.view(bt_outer, h_len, w_len, self.num_heads, self.head_dim)
                else:
                    # Zero-copy 5D strided view directly over `rkvg` slice (saves 480 MB DRAM copy/layer!)
                    s_l = v.stride(1)
                    v_5d = torch.as_strided(
                        v,
                        size=(bt_outer, h_len, w_len, self.num_heads, self.head_dim),
                        stride=(h_len * w_len * s_l, w_len * s_l, s_l, self.head_dim * v.stride(2), v.stride(2)),
                    )

                sp_5d = triton_chunk16_bidir_2d_wkv7(
                    r_5d=r_5d,
                    w_5d=wsp_5d,
                    k_5d=k_5d,
                    v_5d=v_5d,
                    i_5d=i_5d,
                    k_k=self.k_k,
                    k_a=self.k_a,
                    r_k=self.r_k_sp,
                    w_bwd_delta=self.w0_sp_bwd_delta,
                    mix_bwd_raw=self.spatial_bwd_mix,
                    scan_axis=self.scan_axis,
                    decay_bias=decay_bias,
                )
                sp_6d = sp_5d.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                v_kf0 = sp_6d[:, 0].clone().view(bsz * h_len, w_len, self.num_heads, self.head_dim) if do_kf_state else None

                if t_len > 1 or (self.config.enable_temporal_state_passing and (ctx.read_state or ctx.capture_state)):
                    if use_spatial_pool:
                        r_tm = self._pool_spatial_for_temporal(r_tm_src_h, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        k_tm = self._pool_spatial_for_temporal(k_tm_src_h, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        v_tm = self._pool_spatial_for_temporal(sp_6d, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        i_tm = self._pool_spatial_for_temporal(iclr_h, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        w_tm = self._pool_spatial_for_temporal(w_tmp_raw, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        out_in = None
                    elif bsz == 1:
                        r_tm = r_tm_src_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        k_tm = k_tm_src_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        v_tm = sp_6d.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        i_tm = iclr_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        w_tm = w_tmp_raw.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        out_in = v_tm
                    else:
                        r_tm = r_tm_src_h.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        k_tm = k_tm_src_h.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        v_tm = sp_6d.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        i_tm = iclr_h.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        w_tm = w_tmp_raw.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous().view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                        out_in = None

                    prev_state = None
                    if self.carries_cross_chunk_state and ctx.read_state:
                        raw_prev = ctx.state_bank.get(self.layer_idx, target_device=r_tm.device)
                        if raw_prev is not None:
                            expected_cells = th * tw
                            if raw_prev.shape[0] == bsz * expected_cells:
                                prev_state = raw_prev
                            elif raw_prev.shape[0] == expected_cells and bsz > 1:
                                prev_state = raw_prev.unsqueeze(0).expand(bsz, -1, -1, -1, -1).reshape(
                                    bsz * expected_cells, self.num_heads, self.head_dim, self.head_dim
                                )
                        if prev_state is not None and not ctx.capture_state and ctx.current_sigma is not None:
                            sig = ctx.current_sigma.to(device=prev_state.device, dtype=torch.float32)
                            gate_s = float(self.config.state_pass_scale) * (1.0 - sig).clamp(0.0, 1.0).pow(2)
                            if gate_s.ndim == 1:
                                if gate_s.shape[0] == bsz:
                                    gate_s = gate_s.repeat_interleave(expected_cells).view(
                                        bsz * expected_cells, 1, 1, 1
                                    )
                                elif gate_s.shape[0] == 1:
                                    gate_s = gate_s.view(1, 1, 1, 1)
                                else:
                                    gate_s = gate_s.mean().view(1, 1, 1, 1)
                            if not prev_state.requires_grad and raw_prev is not ctx.state_bank.layer_states.get(self.layer_idx):
                                prev_state.mul_(gate_s.to(dtype=prev_state.dtype))
                            else:
                                prev_state = prev_state * gate_s.to(dtype=prev_state.dtype)
                        del raw_prev

                    want_capture = bool(self.carries_cross_chunk_state and ctx.capture_state)
                    tmp_out, next_state = triton_chunk16_causal_wkv7(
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
                        res_scale=self.temporal_mix,
                        decay_bias=decay_bias,
                    )
                    if want_capture and next_state is not None:
                        ctx.state_bank.set(
                            self.layer_idx,
                            next_state.detach(),
                            base_batch_size=bsz,
                            offload_cpu=self.config.offload_state_to_cpu,
                        )

                    if out_in is not None:
                        combined_6d = sp_6d
                    elif use_spatial_pool:
                        tmp_6d = self._upsample_temporal_to_spatial(
                            tmp_out, bsz, t_len, th, tw, h_len, w_len, dim, self.num_heads, self.head_dim, mh_up, mw_up
                        )
                        combined_6d = sp_6d + self.temporal_mix * tmp_6d
                    else:
                        tmp_6d = tmp_out.view(bsz, h_len, w_len, t_len, self.num_heads, self.head_dim).permute(
                            0, 3, 1, 2, 4, 5
                        ).contiguous()
                        combined_6d = sp_6d + self.temporal_mix * tmp_6d
                else:
                    combined_6d = sp_6d

                if do_kf_state and v_kf0 is not None and self.kf_mix is not None:
                    hw = h_len * w_len
                    r_kf0 = r_h_unrot[:, :hw].reshape(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    k_kf0 = k_h_unrot[:, :hw].reshape(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    i_kf0 = iclr_h[:, :hw].reshape(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    w_kf0 = w_sp_raw.view(bsz, seq_len, self.num_heads, self.head_dim)[:, :hw].reshape(
                        bsz * h_len, w_len, self.num_heads, self.head_dim
                    )
                    _, s_rows = triton_chunk16_causal_wkv7(
                        r=r_kf0,
                        w_raw=w_kf0,
                        k_raw=k_kf0,
                        v=v_kf0,
                        iclr=i_kf0,
                        k_k=self.k_k,
                        k_a=self.k_a,
                        r_k=self.r_k_sp,
                        initial_state=None,
                        output_final_state=True,
                        decay_bias=decay_bias,
                    )
                    assert s_rows is not None
                    s_kf = s_rows.view(bsz, h_len, self.num_heads, self.head_dim, self.head_dim).mean(dim=1)
                    l_rest = (t_len - 1) * hw
                    r_rest = r_h_unrot[:, hw:].reshape(bsz, l_rest, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
                    y_kf = (
                        torch.matmul(r_rest, s_kf.to(dtype=r_rest.dtype).transpose(-1, -2))
                        .permute(0, 2, 1, 3)
                        .reshape(bsz, t_len - 1, h_len, w_len, self.num_heads, self.head_dim)
                    )
                    kf_gate = self.kf_mix.to(dtype=y_kf.dtype).view(1, 1, 1, 1, self.num_heads, 1)
                    combined_6d[:, 1:].add_(kf_gate * y_kf)

                y_scaled = triton_fused_groupnorm_gate_scale(
                    combined_6d=combined_6d,
                    gn_module=self.ln_x,
                    g_raw=g_raw,
                    out_scale=self.out_scale,
                    bsz=bsz,
                    seq_len=seq_len,
                    num_heads=self.num_heads,
                    head_dim=self.head_dim,
                )
                return self.o_proj(y_scaled)
            else:
                # Exact autograd path (training / CPU / FLA / bidirectional temporal)
                w_sp_fwd = -F.softplus(-w_sp_raw) - decay_bias
                w_sp_bwd = -F.softplus(-(w_sp_raw + self.w0_sp_bwd_delta)) - decay_bias

                k_sp_flat = k_sp_h.reshape(bsz, seq_len, dim)
                kk_sp = F.normalize((k_sp_flat * self.k_k).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, p=2.0)
                k_eff_sp = (k_sp_flat * (1.0 + (iclr - 1.0) * self.k_a)).view(bsz, seq_len, self.num_heads, self.head_dim)
                a_sp_h = -kk_sp
                b_sp_h = kk_sp * iclr_h

                r_6d = r_sp_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                k_6d = k_eff_sp.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                v_6d = v_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                a_6d = a_sp_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
                b_6d = b_sp_h.view(bsz, t_len, h_len, w_len, self.num_heads, self.head_dim)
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
                    if use_spatial_pool:
                        # Pool raw (r, k, v=sp_6d, iclr, w_tmp_raw) BEFORE non-linear L2Norm/softplus so fast-path & autograd-path match bit-for-bit!
                        r_tm = self._pool_spatial_for_temporal(r_tm_src_h, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        k_raw_tm = self._pool_spatial_for_temporal(k_tm_src_h, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        v_tm = self._pool_spatial_for_temporal(sp_6d, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        i_tm = self._pool_spatial_for_temporal(iclr_h, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)
                        w_raw_tm = self._pool_spatial_for_temporal(w_tmp_raw, bsz, t_len, h_len, w_len, th, tw, dim, self.num_heads, self.head_dim, mh_down, mw_down)

                        w_tm = -F.softplus(-w_raw_tm) - decay_bias
                        kk_p = self.k_k.view(1, 1, self.num_heads, self.head_dim)
                        ka_p = self.k_a.view(1, 1, self.num_heads, self.head_dim)
                        kk_tm = F.normalize(k_raw_tm * kk_p, dim=-1, p=2.0)
                        k_tm = k_raw_tm * (1.0 + (i_tm - 1.0) * ka_p)
                        a_tm = -kk_tm
                        b_tm = kk_tm * i_tm
                    else:
                        w_tmp = -F.softplus(-w_tmp_raw) - decay_bias
                        if r_tm_src_h is r_sp_h:
                            k_eff_tm, a_tm_src_h, b_tm_src_h = k_eff_sp, a_sp_h, b_sp_h
                        else:
                            k_tm_flat = k_tm_src_h.reshape(bsz, seq_len, dim)
                            kk_tm_f = F.normalize((k_tm_flat * self.k_k).view(bsz, seq_len, self.num_heads, self.head_dim), dim=-1, p=2.0)
                            k_eff_tm = (k_tm_flat * (1.0 + (iclr - 1.0) * self.k_a)).view(bsz, seq_len, self.num_heads, self.head_dim)
                            a_tm_src_h = -kk_tm_f
                            b_tm_src_h = kk_tm_f * iclr_h

                        if bsz == 1:
                            r_tm = r_tm_src_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                            k_tm = k_eff_tm.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                            v_tm = sp_6d.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                            a_tm = a_tm_src_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                            b_tm = b_tm_src_h.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                            w_tm = w_tmp.view(t_len, h_len * w_len, self.num_heads, self.head_dim).transpose(0, 1)
                        else:
                            def _to_temporal(t4: torch.Tensor) -> torch.Tensor:
                                return (
                                    t4.view(bsz, t_len, h_len * w_len, self.num_heads, self.head_dim)
                                    .transpose(1, 2)
                                    .contiguous()
                                    .view(bsz * h_len * w_len, t_len, self.num_heads, self.head_dim)
                                )

                            r_tm = _to_temporal(r_tm_src_h)
                            k_tm = _to_temporal(k_eff_tm)
                            v_tm = _to_temporal(sp_6d.reshape(bsz, seq_len, self.num_heads, self.head_dim))
                            a_tm = _to_temporal(a_tm_src_h)
                            b_tm = _to_temporal(b_tm_src_h)
                            w_tm = _to_temporal(w_tmp.view(bsz, seq_len, self.num_heads, self.head_dim))

                    prev_state = None
                    if self.carries_cross_chunk_state and ctx.read_state:
                        raw_prev = ctx.state_bank.get(self.layer_idx, target_device=r_tm.device)
                        if raw_prev is not None:
                            expected_cells = th * tw
                            if raw_prev.shape[0] == bsz * expected_cells:
                                prev_state = raw_prev
                            elif raw_prev.shape[0] == expected_cells and bsz > 1:
                                prev_state = raw_prev.unsqueeze(0).expand(bsz, -1, -1, -1, -1).reshape(
                                    bsz * expected_cells, self.num_heads, self.head_dim, self.head_dim
                                )
                        if prev_state is not None and not ctx.capture_state and ctx.current_sigma is not None:
                            sig = ctx.current_sigma.to(device=prev_state.device, dtype=torch.float32)
                            gate_s = float(self.config.state_pass_scale) * (1.0 - sig).clamp(0.0, 1.0).pow(2)
                            if gate_s.ndim == 1:
                                if gate_s.shape[0] == bsz:
                                    gate_s = gate_s.repeat_interleave(expected_cells).view(
                                        bsz * expected_cells, 1, 1, 1
                                    )
                                elif gate_s.shape[0] == 1:
                                    gate_s = gate_s.view(1, 1, 1, 1)
                                else:
                                    gate_s = gate_s.mean().view(1, 1, 1, 1)
                            if not prev_state.requires_grad and raw_prev is not ctx.state_bank.layer_states.get(self.layer_idx):
                                prev_state.mul_(gate_s.to(dtype=prev_state.dtype))
                            else:
                                prev_state = prev_state * gate_s.to(dtype=prev_state.dtype)
                        del raw_prev

                    want_capture = bool(self.carries_cross_chunk_state and ctx.capture_state)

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
                            ctx.state_bank.set(
                                self.layer_idx,
                                next_state.detach(),
                                base_batch_size=bsz,
                                offload_cpu=self.config.offload_state_to_cpu,
                            )

                    if use_spatial_pool:
                        tmp_6d = self._upsample_temporal_to_spatial(
                            tmp_h, bsz, t_len, th, tw, h_len, w_len, dim, self.num_heads, self.head_dim, mh_up, mw_up
                        )
                    else:
                        tmp_6d = tmp_h.view(bsz, h_len, w_len, t_len, self.num_heads, self.head_dim).permute(
                            0, 3, 1, 2, 4, 5
                        ).contiguous()
                    combined_6d = sp_6d + self.temporal_mix * tmp_6d
                else:
                    combined_6d = sp_6d

                if do_kf_state and self.kf_mix is not None:
                    hw = h_len * w_len
                    r_kf0 = r_h_unrot[:, :hw].reshape(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    k_kf0_raw = k_h_unrot[:, :hw].reshape(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    v_kf0 = sp_6d[:, 0].contiguous().view(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    i_kf0 = iclr_h[:, :hw].reshape(bsz * h_len, w_len, self.num_heads, self.head_dim)
                    w_kf0 = w_sp_fwd.view(bsz, seq_len, self.num_heads, self.head_dim)[:, :hw].reshape(
                        bsz * h_len, w_len, self.num_heads, self.head_dim
                    )
                    kk_p = self.k_k.view(1, 1, self.num_heads, self.head_dim)
                    ka_p = self.k_a.view(1, 1, self.num_heads, self.head_dim)
                    kk_kf0 = F.normalize(k_kf0_raw * kk_p, dim=-1, p=2.0)
                    k_kf0 = k_kf0_raw * (1.0 + (i_kf0 - 1.0) * ka_p)
                    _, s_rows = wkv7_forward(
                        r=r_kf0,
                        w=w_kf0,
                        k=k_kf0,
                        v=v_kf0,
                        a=-kk_kf0,
                        b=kk_kf0 * i_kf0,
                        r_k=self.r_k_sp,
                        initial_state=None,
                        output_final_state=True,
                        reverse=False,
                        kernel_backend=self.config.kernel_backend,
                    )
                    assert s_rows is not None
                    s_kf = s_rows.view(bsz, h_len, self.num_heads, self.head_dim, self.head_dim).mean(dim=1)
                    l_rest = (t_len - 1) * hw
                    r_rest = r_h_unrot[:, hw:].reshape(bsz, l_rest, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
                    y_kf = (
                        torch.matmul(r_rest, s_kf.to(dtype=r_rest.dtype).transpose(-1, -2))
                        .permute(0, 2, 1, 3)
                        .reshape(bsz, t_len - 1, h_len, w_len, self.num_heads, self.head_dim)
                    )
                    kf_gate = self.kf_mix.to(dtype=y_kf.dtype).view(1, 1, 1, 1, self.num_heads, 1)
                    combined_6d = torch.cat([combined_6d[:, :1], combined_6d[:, 1:] + kf_gate * y_kf], dim=1)

            # GroupNorm + RWKV-7 data-dependent sigmoid output gate g + warm-started o_proj
            y = combined_6d.reshape(bsz * seq_len, dim)
            y = self.ln_x(y).view(bsz, seq_len, dim)
            y = y * torch.sigmoid(g_raw)
            return self.out_scale * self.o_proj(y)

    _CACHED_RWKV7_CLASSES = (_RMSNormCompat, SpatioTemporalRWKV7TimeMix)
    return _CACHED_RWKV7_CLASSES


def build_spatiotemporal_rwkv7_block(
    hidden_size: int,
    num_heads: int,
    layer_idx: int,
    config: RWKVVideoConfig,
    context: Optional[RWKVForwardContext] = None,
    state_bank: Optional[RWKVStateBank] = None,
    is_first_rwkv_layer: bool = False,
):
    """Instantiate a fused SpatioTemporalRWKV7TimeMix PyTorch module (single shared class for torch.compile)."""
    head_dim = hidden_size // num_heads
    if head_dim * num_heads != hidden_size:
        raise ValueError(f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})")

    if context is None:
        context = RWKVForwardContext(state_bank=state_bank or RWKVStateBank())

    _, cls_rwkv = _get_rwkv7_module_classes()
    return cls_rwkv(
        hidden_size=hidden_size,
        num_heads=num_heads,
        head_dim=head_dim,
        layer_idx=layer_idx,
        config=config,
        context=context,
        is_first_rwkv_layer=is_first_rwkv_layer,
    )
