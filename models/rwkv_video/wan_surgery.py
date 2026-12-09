"""Surgical Attention-to-RWKV-7 fusion into WanTransformer3DModel & full Wan 2.2 Pipelines.

Upgrades in v2.1:
  - `ProgressiveAttentionRWKVBridge`: `(1 - alpha) * wan_attn(x) + alpha * rwkv7(x)`
      * Zero `.item()` GPU syncs in `forward()` (`torch.compile` / CUDA Graph safe)
      * Gradient-safe at `alpha = 0.0` during training + `ctx.force_teacher_only` zero-deepcopy teacher velocity pass
      * Eliminates 28GB teacher `deepcopy` in BOTH Stage 1 (layer alignment) and Stage 2 (velocity distillation)
  - Dual-hook 3D grid `(T, H, W)` capture (5D input pre-hook + `patch_embedding` output hook)
  - Full Dual-Transformer MoE checkpoint merging (`expert_prefix` + `merge_existing=True`) so training
    `transformer` and `transformer_2` sequentially merges cleanly into one dual-expert checkpoint.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from models.rwkv_video.config import RWKVVideoConfig
from models.rwkv_video.spatiotemporal_rwkv7 import (
    RWKVForwardContext,
    RWKVStateBank,
    build_spatiotemporal_rwkv7_block,
)


@dataclass
class FusionSummary:
    """Audit report returned after fusing RWKV-7 into a video transformer."""

    fusion_mode: str
    use_progressive_bridge: bool
    bridge_alpha: float
    total_layers: int
    replaced_layers: List[int]
    kept_attention_layers: List[int]
    warm_started_layers: int
    total_params: int
    rwkv_params: int
    trainable_params: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fusion_mode": self.fusion_mode,
            "use_progressive_bridge": self.use_progressive_bridge,
            "bridge_alpha": self.bridge_alpha,
            "total_layers": self.total_layers,
            "replaced_layers": self.replaced_layers,
            "kept_attention_layers": self.kept_attention_layers,
            "warm_started_layers": self.warm_started_layers,
            "rwkv_ratio": round(len(self.replaced_layers) / max(1, self.total_layers), 4),
            "total_params": self.total_params,
            "rwkv_params": self.rwkv_params,
            "trainable_params": self.trainable_params,
        }


def _infer_block_dims(block: Any, transformer: Any) -> Tuple[int, int]:
    """Infer (hidden_size, num_heads) from a WanTransformerBlock and its parent transformer."""
    attn = getattr(block, "attn1", None)
    if getattr(attn, "is_rwkv7_bridge", False):
        attn = attn.teacher_attn
    hidden_size = None
    num_heads = None

    if attn is not None:
        to_q = getattr(attn, "to_q", None)
        if to_q is not None and hasattr(to_q, "in_features"):
            hidden_size = int(to_q.in_features)
        if hasattr(attn, "heads"):
            num_heads = int(attn.heads)
        elif hasattr(attn, "num_heads"):
            num_heads = int(attn.num_heads)

    cfg = getattr(transformer, "config", None)
    if hidden_size is None and cfg is not None:
        nh = getattr(cfg, "num_attention_heads", None)
        hd = getattr(cfg, "attention_head_dim", None)
        if nh and hd:
            hidden_size = int(nh) * int(hd)
            num_heads = int(nh)
    if num_heads is None and hidden_size is not None:
        num_heads = max(1, hidden_size // 64)

    if hidden_size is None or num_heads is None:
        raise ValueError("Unable to infer (hidden_size, num_heads) from transformer block.")
    return hidden_size, num_heads


def _build_progressive_bridge(
    teacher_attn: Any,
    rwkv_mod: Any,
    layer_idx: int,
    context: RWKVForwardContext,
    initial_alpha: float = 0.0,
):
    """Build ProgressiveAttentionRWKVBridge wrapping frozen Wan attn1 + trainable RWKV-7."""
    import torch
    import torch.nn as nn

    clamped_init = float(max(0.0, min(1.0, initial_alpha)))

    class ProgressiveAttentionRWKVBridge(nn.Module):
        is_rwkv7_fused = True
        is_rwkv7_bridge = True

        def __init__(self):
            super().__init__()
            self.layer_idx = layer_idx
            self.teacher_attn = teacher_attn
            self.rwkv = rwkv_mod
            self._context = context
            self._alpha_val: float = clamped_init
            self.register_buffer("alpha", torch.tensor(clamped_init, dtype=torch.float32))
            for p in self.teacher_attn.parameters():
                p.requires_grad_(False)

            def _sync_alpha_on_load(_mod, *_args):
                _mod._alpha_val = float(max(0.0, min(1.0, float(_mod.alpha.detach().cpu().item()))))

            self.register_load_state_dict_post_hook(_sync_alpha_on_load)

        def set_alpha(self, alpha: float) -> None:
            val = float(max(0.0, min(1.0, alpha)))
            self._alpha_val = val
            self.alpha.fill_(val)

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            rotary_emb: Optional[Any] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if self._context.force_teacher_only:
                with torch.no_grad():
                    t_only = self.teacher_attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        rotary_emb=rotary_emb,
                        **kwargs,
                    )
                    return t_only[0] if isinstance(t_only, tuple) else t_only

            a = self._alpha_val
            if self._context.immediate_layer_backward_fn is not None and a <= 0.0:
                with torch.no_grad():
                    t_imm = self.teacher_attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        rotary_emb=rotary_emb,
                        **kwargs,
                    )
                    if isinstance(t_imm, tuple):
                        t_imm = t_imm[0]
                if not any(p.requires_grad for p in self.rwkv.parameters()):
                    return t_imm
                with torch.enable_grad():
                    hs_det = hidden_states.detach()
                    s_imm = self.rwkv(
                        hs_det,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        rotary_emb=rotary_emb,
                        **kwargs,
                    )
                    l_val = self._context.immediate_layer_backward_fn(self.layer_idx, s_imm, t_imm)
                    self._context.immediate_layer_losses.append(float(l_val))
                    del s_imm
                return t_imm

            grad_on = torch.is_grad_enabled() and self.training
            need_teacher = (a < 1.0) or self._context.capture_bridge_pairs
            need_student = (a > 0.0) or self._context.capture_bridge_pairs or grad_on

            teacher_out = None
            if need_teacher:
                with torch.no_grad():
                    teacher_out = self.teacher_attn(
                        hidden_states,
                        encoder_hidden_states=encoder_hidden_states,
                        attention_mask=attention_mask,
                        rotary_emb=rotary_emb,
                        **kwargs,
                    )
                    if isinstance(teacher_out, tuple):
                        teacher_out = teacher_out[0]

            student_out = None
            if need_student:
                student_out = self.rwkv(
                    hidden_states,
                    encoder_hidden_states=encoder_hidden_states,
                    attention_mask=attention_mask,
                    rotary_emb=rotary_emb,
                    **kwargs,
                )

            if self._context.capture_bridge_pairs and student_out is not None and teacher_out is not None:
                self._context.bridge_captures[self.layer_idx] = (student_out, teacher_out)

            if a <= 0.0:
                assert teacher_out is not None
                if grad_on and not self._context.capture_bridge_pairs and student_out is not None:
                    # Keep valid autograd graph connected even if Stage 2 starts annealing from alpha=0.0
                    eff_a = 1e-2
                    return ((1.0 - eff_a) * teacher_out.float() + eff_a * student_out.float()).to(
                        dtype=hidden_states.dtype
                    )
                return teacher_out
            if a >= 1.0:
                assert student_out is not None
                return student_out
            assert teacher_out is not None and student_out is not None
            return ((1.0 - a) * teacher_out.float() + a * student_out.float()).to(dtype=hidden_states.dtype)

    return ProgressiveAttentionRWKVBridge()


def _infer_patch_stride(transformer: Any) -> Tuple[int, int, int]:
    """Infer 3D patch stride (p_t, p_h, p_w) from transformer.patch_embedding or transformer.config."""
    pe = getattr(transformer, "patch_embedding", None)
    stride = getattr(pe, "stride", None)
    if isinstance(stride, (tuple, list)) and len(stride) == 3:
        return (max(1, int(stride[0])), max(1, int(stride[1])), max(1, int(stride[2])))
    cfg = getattr(transformer, "config", None)
    ps = getattr(cfg, "patch_size", None)
    if isinstance(ps, (tuple, list)) and len(ps) == 3:
        return (max(1, int(ps[0])), max(1, int(ps[1])), max(1, int(ps[2])))
    return (1, 1, 1)


def prepare_wan_model_input(
    transformer: Any,
    noisy_latents: Any,
    first_frame_latent: Optional[Any] = None,
    cond_latent: Optional[Any] = None,
) -> Any:
    """Build exact channel-aligned input for Wan 2.2 T2V (16ch) / I2V-A14B (36ch) / custom I2V."""
    import torch

    in_ch = int(getattr(getattr(transformer, "config", None), "in_channels", noisy_latents.shape[1]))
    lat_ch = int(noisy_latents.shape[1])
    if in_ch == lat_ch:
        return noisy_latents

    bsz, _, t_lat, h_lat, w_lat = noisy_latents.shape
    device, dtype = noisy_latents.device, noisy_latents.dtype

    if cond_latent is not None and cond_latent.shape[2] >= t_lat:
        cond = cond_latent[:, :, :t_lat, :, :].to(device=device, dtype=dtype)
        if cond.shape[0] == 1 and bsz > 1:
            cond = cond.expand(bsz, -1, -1, -1, -1)
    else:
        cond = torch.zeros((bsz, lat_ch, t_lat, h_lat, w_lat), device=device, dtype=dtype)
        if cond_latent is not None:
            c_t = min(t_lat, int(cond_latent.shape[2]))
            cond[:, :, :c_t] = cond_latent[:, :, :c_t].to(device=device, dtype=dtype)
        elif first_frame_latent is not None:
            cond[:, :, :1, :, :] = first_frame_latent.to(device=device, dtype=dtype)[:, :, :1, :, :]

    extra_ch = in_ch - lat_ch
    if extra_ch == lat_ch + 4:
        # Wan2.2-I2V-A14B: [noisy(16), mask(4), cond_3d_vae(16)] = 36ch
        mask = torch.zeros((bsz, 4, t_lat, h_lat, w_lat), device=device, dtype=dtype)
        mask[:, :, :1, :, :] = 1.0
        return torch.cat([noisy_latents, mask, cond], dim=1)
    if extra_ch > 0:
        pad = torch.zeros((bsz, extra_ch, t_lat, h_lat, w_lat), device=device, dtype=dtype)
        if extra_ch >= lat_ch:
            pad[:, -lat_ch:] = cond
        return torch.cat([noisy_latents, pad], dim=1)
    return noisy_latents


def prepare_wan_conditioning_step(
    transformer: Any,
    noisy_latents: Any,
    timestep: Any,
    first_frame_latent: Optional[Any] = None,
    cond_latent: Optional[Any] = None,
    expand_timesteps: bool = False,
) -> Tuple[Any, Any, int]:
    """Build exact `(model_input, model_timestep, loss_frame_start)` for both I2V-A14B (36ch) and TI2V-5B (16ch).

    - On 36ch `Wan2.2-I2V-A14B`: concatenates `[noisy, 4ch_mask, full_3d_vae_cond_latent]`, scalar `timestep`, `loss_frame_start=0`.
    - On 16ch `Wan2.2-TI2V-5B` (`expand_timesteps=True`): anchors `t_lat=0` with clean `first_frame_latent`,
      expands `timestep` per patch token (`t=0` on first frame tokens, `t_val` on remaining tokens), and sets `loss_frame_start=1`.
    """
    import torch

    in_ch = int(getattr(getattr(transformer, "config", None), "in_channels", noisy_latents.shape[1]))
    lat_ch = int(noisy_latents.shape[1])

    if in_ch == lat_ch and expand_timesteps and first_frame_latent is not None and noisy_latents.shape[2] > 1:
        bsz, _, t_lat, h_lat, w_lat = noisy_latents.shape
        device, dtype = noisy_latents.device, noisy_latents.dtype
        model_in = noisy_latents.clone()
        model_in[:, :, :1, :, :] = first_frame_latent.to(device=device, dtype=dtype)[:, :, :1, :, :]

        p_t, p_h, p_w = _infer_patch_stride(transformer)
        t_patches = max(1, t_lat // p_t)
        hw_patches = max(1, (h_lat // p_h) * (w_lat // p_w))
        t_seq = timestep.view(bsz, 1).expand(bsz, t_patches * hw_patches).clone()
        t_seq[:, :hw_patches] = 0
        return model_in, t_seq, 1

    model_in = prepare_wan_model_input(
        transformer=transformer,
        noisy_latents=noisy_latents,
        first_frame_latent=first_frame_latent,
        cond_latent=cond_latent,
    )
    return model_in, timestep, 0


def _install_transformer_hooks(transformer: Any, context: RWKVForwardContext) -> None:
    """Install forward hooks to reset per-pass `v_first` and reliably capture 3D latent `(T, H, W)` grid."""
    if not getattr(transformer, "_rwkv_pre_hook_installed", False):
        p_t, p_h, p_w = _infer_patch_stride(transformer)

        def _begin_pass(mod: Any, args: Any, kwargs: Any) -> None:
            active_ctx = getattr(mod, "_rwkv_context", context)
            active_ctx.begin_forward()
            hs = args[0] if args else kwargs.get("hidden_states")
            ts = args[1] if len(args) > 1 else kwargs.get("timestep")
            if ts is not None and hasattr(ts, "float"):
                active_ctx.current_sigma = (ts.detach().float().mean() / 1000.0).clamp(0.0, 1.0)
            else:
                active_ctx.current_sigma = None
            if hasattr(hs, "ndim") and hs.ndim == 5:
                thw = (
                    max(1, int(hs.shape[2]) // p_t),
                    max(1, int(hs.shape[3]) // p_h),
                    max(1, int(hs.shape[4]) // p_w),
                )
                active_ctx.grid_thw = thw
                active_ctx.state_bank.active_grid_thw = thw

        transformer.register_forward_pre_hook(_begin_pass, with_kwargs=True)
        transformer._rwkv_pre_hook_installed = True

    patch_embed = getattr(transformer, "patch_embedding", None)
    if patch_embed is not None and not getattr(transformer, "_rwkv_grid_hook_installed", False):
        def _capture_grid(_mod: Any, _inputs: Any, output: Any) -> None:
            active_ctx = getattr(transformer, "_rwkv_context", context)
            if hasattr(output, "ndim") and output.ndim == 5:
                thw = (int(output.shape[2]), int(output.shape[3]), int(output.shape[4]))
                active_ctx.grid_thw = thw
                active_ctx.state_bank.active_grid_thw = thw

        patch_embed.register_forward_hook(_capture_grid)
        transformer._rwkv_grid_hook_installed = True


def _get_rwkv_submodule(attn1: Any) -> Optional[Any]:
    if getattr(attn1, "is_rwkv7_bridge", False):
        return attn1.rwkv
    if getattr(attn1, "is_rwkv7_fused", False):
        return attn1
    return None


def fuse_rwkv7_into_wan_transformer(
    transformer: Any,
    config: RWKVVideoConfig,
    freeze_non_rwkv: bool = False,
) -> Tuple[Any, RWKVStateBank, FusionSummary]:
    """Perform surgical Attention -> Fused SpatioTemporalRWKV7TimeMix fusion in-place on `transformer`."""
    blocks = getattr(transformer, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise ValueError("Expected `transformer.blocks` to be a non-empty ModuleList.")

    total_layers = len(blocks)
    replaced = config.replaced_layer_indices(total_layers)
    replaced_set = set(replaced)
    kept = [i for i in range(total_layers) if i not in replaced_set]

    context = RWKVForwardContext()
    warm_started = 0

    first_param = next(transformer.parameters(), None)
    target_device = first_param.device if first_param is not None else None
    target_dtype = first_param.dtype if first_param is not None else None
    was_training = bool(getattr(transformer, "training", True))

    if freeze_non_rwkv:
        for p in transformer.parameters():
            p.requires_grad_(False)

    first_rwkv_idx = replaced[0] if replaced else -1
    for idx in replaced:
        block = blocks[idx]
        orig_attn = getattr(block, "attn1", None)
        if orig_attn is None:
            raise ValueError(f"Transformer block {idx} has no `attn1` attribute to replace.")

        hidden_size, num_heads = _infer_block_dims(block, transformer)
        rwkv_mod = build_spatiotemporal_rwkv7_block(
            hidden_size=hidden_size,
            num_heads=num_heads,
            layer_idx=idx,
            config=config,
            context=context,
            is_first_rwkv_layer=(idx == first_rwkv_idx),
        )
        orig_to_q = getattr(orig_attn, "to_q", None)
        block_device = orig_to_q.weight.device if (orig_to_q is not None and hasattr(orig_to_q, "weight")) else target_device
        block_dtype = orig_to_q.weight.dtype if (orig_to_q is not None and hasattr(orig_to_q, "weight")) else target_dtype
        if block_device is not None or block_dtype is not None:
            rwkv_mod = rwkv_mod.to(device=block_device, dtype=block_dtype)

        if config.warm_start_from_wan and rwkv_mod.init_from_wan_attention(orig_attn):
            warm_started += 1

        if freeze_non_rwkv:
            for p in rwkv_mod.parameters():
                p.requires_grad_(True)

        rwkv_mod.train(was_training)
        if config.use_progressive_bridge:
            bridge = _build_progressive_bridge(
                teacher_attn=orig_attn,
                rwkv_mod=rwkv_mod,
                layer_idx=idx,
                context=context,
                initial_alpha=config.bridge_alpha,
            )
            if target_device is not None:
                bridge = bridge.to(device=target_device)
            bridge.train(was_training)
            block.attn1 = bridge
        else:
            block.attn1 = rwkv_mod
            del orig_attn

    local_cfg = config.model_copy(deep=True)
    _install_transformer_hooks(transformer, context)
    transformer._rwkv_config = local_cfg
    transformer._rwkv_context = context
    transformer._rwkv_state_bank = context.state_bank

    summary = inspect_fusion_summary(
        transformer=transformer,
        config=local_cfg,
        replaced=replaced,
        kept=kept,
        warm_started=warm_started,
    )
    return transformer, context.state_bank, summary


def set_bridge_alpha(
    transformer: Any,
    alpha: float,
    pinned_min_alpha_layers: Optional[set[int]] = None,
    pinned_min_alpha: float = 0.85,
) -> int:
    """Update annealing blend factor `alpha` in [0.0, 1.0] across all ProgressiveAttentionRWKVBridge blocks."""
    updated = 0
    base_a = float(max(0.0, min(1.0, alpha)))
    pin_a = float(max(base_a, min(1.0, pinned_min_alpha)))
    for idx, block in enumerate(getattr(transformer, "blocks", [])):
        attn1 = getattr(block, "attn1", None)
        if getattr(attn1, "is_rwkv7_bridge", False):
            eff_a = pin_a if (pinned_min_alpha_layers and idx in pinned_min_alpha_layers) else base_a
            attn1.set_alpha(eff_a)
            updated += 1
    if hasattr(transformer, "_rwkv_config"):
        transformer._rwkv_config.bridge_alpha = base_a
    return updated


def prune_attention_bridges(transformer: Any) -> int:
    """Permanently remove frozen teacher Attention from all bridges after annealing reaches alpha=1.0."""
    pruned = 0
    for block in getattr(transformer, "blocks", []):
        attn1 = getattr(block, "attn1", None)
        if getattr(attn1, "is_rwkv7_bridge", False):
            block.attn1 = attn1.rwkv
            pruned += 1
    if hasattr(transformer, "_rwkv_config"):
        transformer._rwkv_config.use_progressive_bridge = False
        transformer._rwkv_config.bridge_alpha = 1.0
    return pruned


def get_rwkv_context(transformer: Any) -> Optional[RWKVForwardContext]:
    return getattr(transformer, "_rwkv_context", None)


def inspect_fusion_summary(
    transformer: Any,
    config: RWKVVideoConfig,
    replaced: Optional[List[int]] = None,
    kept: Optional[List[int]] = None,
    warm_started: int = 0,
) -> FusionSummary:
    blocks = getattr(transformer, "blocks", [])
    total_layers = len(blocks)
    if replaced is None:
        replaced = [i for i, b in enumerate(blocks) if _get_rwkv_submodule(getattr(b, "attn1", None)) is not None]
    if kept is None:
        rset = set(replaced)
        kept = [i for i in range(total_layers) if i not in rset]

    total_params = sum(int(p.numel()) for p in transformer.parameters())
    trainable_params = sum(int(p.numel()) for p in transformer.parameters() if p.requires_grad)
    rwkv_params = 0
    for i in replaced:
        rmod = _get_rwkv_submodule(blocks[i].attn1)
        if rmod is not None:
            rwkv_params += sum(int(p.numel()) for p in rmod.parameters())

    return FusionSummary(
        fusion_mode=config.fusion_mode.value,
        use_progressive_bridge=config.use_progressive_bridge,
        bridge_alpha=config.bridge_alpha,
        total_layers=total_layers,
        replaced_layers=replaced,
        kept_attention_layers=kept,
        warm_started_layers=warm_started,
        total_params=total_params,
        rwkv_params=rwkv_params,
        trainable_params=trainable_params,
    )


def extract_fused_rwkv_state_dict(transformer: Any, prefix: str = "") -> Dict[str, Any]:
    """Extract ONLY the fused RWKV-7 parameters (works transparently for both bridged & pruned models)."""
    blocks = getattr(transformer, "blocks", [])
    delta: Dict[str, Any] = {}
    pre = f"{prefix}." if prefix else ""
    for idx, block in enumerate(blocks):
        rmod = _get_rwkv_submodule(getattr(block, "attn1", None))
        if rmod is not None:
            for name, tensor in rmod.state_dict().items():
                delta[f"{pre}blocks.{idx}.attn1.{name}"] = tensor.detach().cpu()
    return delta


def _read_raw_checkpoint_dict(ckpt_dir_or_file: Path) -> Optional[Dict[str, Any]]:
    import torch

    ckpt = ckpt_dir_or_file
    if ckpt.is_dir():
        st = ckpt / "rwkv_video_fusion.safetensors"
        pt = ckpt / "rwkv_video_fusion.pt"
        ckpt = st if st.exists() else pt
    if not ckpt.exists():
        return None
    if ckpt.suffix == ".safetensors":
        from safetensors.torch import load_file  # type: ignore

        return load_file(str(ckpt))
    return torch.load(str(ckpt), map_location="cpu", weights_only=True)


def inspect_checkpoint_layer_indices(checkpoint_path: Path | str, target_expert: str = "transformer") -> List[int]:
    """Return sorted block indices present in `checkpoint_path` for `target_expert`."""
    delta = _read_raw_checkpoint_dict(Path(checkpoint_path))
    if not delta:
        return []
    has_prefixed = any(k.startswith("transformer.") or k.startswith("transformer_2.") for k in delta)
    indices: set[int] = set()
    pref = f"{target_expert}."
    for k in delta.keys():
        sub_k = k
        if has_prefixed:
            if k.startswith(pref):
                sub_k = k.removeprefix(pref)
            elif target_expert == "transformer" and not k.startswith("transformer_2.") and k.startswith("blocks."):
                sub_k = k
            else:
                continue
        parts = sub_k.split(".", 3)
        if len(parts) >= 3 and parts[0] == "blocks" and parts[2] == "attn1":
            try:
                indices.add(int(parts[1]))
            except ValueError:
                pass
    return sorted(indices)


def inspect_checkpoint_experts(checkpoint_path: Path | str) -> List[str]:
    """Inspect a saved RWKV fusion checkpoint and return which MoE experts it contains.

    Returns subset of `['transformer', 'transformer_2']`, enabling partial single-expert
    MoE fusion (e.g. fusing only `transformer_2` covering 75% of steps while keeping
    `transformer` as original Wan 2.2 Attention).
    """
    delta = _read_raw_checkpoint_dict(Path(checkpoint_path))
    if not delta:
        raise FileNotFoundError(f"RWKV fusion checkpoint not found or empty: {checkpoint_path}")

    has_t1 = any(k.startswith("transformer.") for k in delta)
    has_t2 = any(k.startswith("transformer_2.") for k in delta)
    has_unprefixed = any(k.startswith("blocks.") for k in delta)

    experts: List[str] = []
    if has_t1 or has_unprefixed:
        experts.append("transformer")
    if has_t2:
        experts.append("transformer_2")
    return experts


def save_fused_rwkv_weights(
    transformer: Any,
    config: RWKVVideoConfig,
    output_dir: Path | str,
    transformer_2: Optional[Any] = None,
    expert_prefix: str = "",
    merge_existing: bool = True,
) -> Tuple[Path, Path]:
    """Save compact RWKV-7 fused weights (single or dual MoE transformers) + config JSON.

    When training dual-expert MoE models one expert at a time (`expert_prefix='transformer'` or
    `expert_prefix='transformer_2'`), `merge_existing=True` preserves previously saved weights
    for the sibling expert in `output_dir` instead of overwriting them.
    """
    import torch

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    delta: Dict[str, Any] = {}
    if transformer_2 is not None:
        delta.update(extract_fused_rwkv_state_dict(transformer, prefix="transformer"))
        delta.update(extract_fused_rwkv_state_dict(transformer_2, prefix="transformer_2"))
    else:
        if merge_existing and expert_prefix in ("transformer", "transformer_2"):
            existing = _read_raw_checkpoint_dict(out)
            if existing:
                other_prefix = "transformer_2." if expert_prefix == "transformer" else "transformer."
                for k, v in existing.items():
                    if k.startswith(other_prefix):
                        delta[k] = v
                    elif not k.startswith("transformer.") and not k.startswith("transformer_2.") and expert_prefix == "transformer_2":
                        # Upgrade legacy unprefixed primary weights to `transformer.*` when merging expert 2
                        delta[f"transformer.{k}"] = v
        delta.update(extract_fused_rwkv_state_dict(transformer, prefix=expert_prefix))

    cfg_to_save = config.model_copy(deep=True)
    live_bridges = [
        getattr(b, "attn1", None)
        for m in (transformer, transformer_2)
        if m is not None
        for b in getattr(m, "blocks", [])
        if getattr(getattr(b, "attn1", None), "is_rwkv7_bridge", False)
    ]
    if live_bridges:
        live_alpha = float(getattr(live_bridges[0], "_alpha_val", cfg_to_save.bridge_alpha))
        cfg_to_save.use_progressive_bridge = True
        cfg_to_save.bridge_alpha = live_alpha
    else:
        cfg_to_save.use_progressive_bridge = False
        cfg_to_save.bridge_alpha = 1.0

    cfg_path = cfg_to_save.save_json(out / "rwkv_fusion_config.json")

    try:
        from safetensors.torch import save_file  # type: ignore

        weights_path = out / "rwkv_video_fusion.safetensors"
        save_file({k: v.contiguous() for k, v in delta.items()}, str(weights_path))
    except ImportError:
        weights_path = out / "rwkv_video_fusion.pt"
        torch.save(delta, str(weights_path))
    return weights_path, cfg_path


def _load_into_single_transformer(
    transformer: Any,
    sub_delta: Dict[str, Any],
    strict: bool,
) -> Tuple[int, List[str], List[str]]:
    blocks = getattr(transformer, "blocks", [])
    per_block: Dict[int, Dict[str, Any]] = {}
    unexpected: List[str] = []
    missing: List[str] = []
    loaded = 0

    for k, v in sub_delta.items():
        parts = k.split(".", 3)
        if len(parts) == 4 and parts[0] == "blocks" and parts[2] == "attn1":
            per_block.setdefault(int(parts[1]), {})[parts[3]] = v
        else:
            unexpected.append(k)

    for idx, block in enumerate(blocks):
        rmod = _get_rwkv_submodule(getattr(block, "attn1", None))
        if idx not in per_block:
            if strict and rmod is not None:
                missing.extend(f"blocks.{idx}.attn1.{m}" for m in rmod.state_dict().keys())
            continue
        if rmod is None:
            unexpected.extend(f"blocks.{idx}.attn1.{sk}" for sk in per_block[idx])
            continue
        sub_sd = per_block[idx]
        res = rmod.load_state_dict(sub_sd, strict=strict)
        missing.extend(f"blocks.{idx}.attn1.{m}" for m in res.missing_keys)
        unexpected.extend(f"blocks.{idx}.attn1.{u}" for u in res.unexpected_keys)
        loaded += len(sub_sd)

    for idx, sub_sd in per_block.items():
        if idx < 0 or idx >= len(blocks):
            unexpected.extend(f"blocks.{idx}.attn1.{sk}" for sk in sub_sd)

    return loaded, missing, unexpected


def load_fused_rwkv_weights(
    transformer: Any,
    checkpoint_path: Path | str,
    strict: bool = True,
    transformer_2: Optional[Any] = None,
    target_expert: Optional[str] = None,
) -> Dict[str, Any]:
    """Load a compact RWKV-7 delta checkpoint into single or dual fused transformers."""
    ckpt = Path(checkpoint_path)
    if ckpt.is_dir():
        st = ckpt / "rwkv_video_fusion.safetensors"
        pt = ckpt / "rwkv_video_fusion.pt"
        ckpt = st if st.exists() else pt

    delta = _read_raw_checkpoint_dict(ckpt)
    if delta is None:
        raise FileNotFoundError(f"RWKV fusion checkpoint not found: {ckpt}")

    has_prefixed = any(k.startswith("transformer.") or k.startswith("transformer_2.") for k in delta)
    warnings: List[str] = []

    if transformer_2 is None and target_expert in ("transformer", "transformer_2") and has_prefixed:
        # Single-expert training resume from a prefixed / dual-expert checkpoint
        pref = f"{target_expert}."
        sub = {k.removeprefix(pref): v for k, v in delta.items() if k.startswith(pref)}
        if not sub and target_expert == "transformer":
            sub = {k: v for k, v in delta.items() if not k.startswith("transformer_2.")}
        loaded, missing, unexpected = _load_into_single_transformer(transformer, sub, strict=strict)
        return {
            "checkpoint": str(ckpt),
            "loaded_tensors": loaded,
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "warnings": warnings,
        }

    if has_prefixed:
        d1 = {k.removeprefix("transformer."): v for k, v in delta.items() if k.startswith("transformer.")}
        d2 = {k.removeprefix("transformer_2."): v for k, v in delta.items() if k.startswith("transformer_2.")}
    else:
        d1 = delta
        d2 = {}

    loaded, missing, unexpected = _load_into_single_transformer(transformer, d1, strict=strict)
    if transformer_2 is not None:
        if d2:
            l2, m2, u2 = _load_into_single_transformer(transformer_2, d2, strict=strict)
            loaded += l2
            missing.extend(f"transformer_2.{x}" for x in m2)
            unexpected.extend(f"transformer_2.{x}" for x in u2)
        else:
            warnings.append(
                "Dual-expert MoE pipeline has `transformer_2`, but checkpoint contains no `transformer_2.*` weights! "
                "Train `--target-expert transformer_2` into the same checkpoint directory before full MoE inference."
            )
            if strict:
                _, m2, _ = _load_into_single_transformer(transformer_2, {}, strict=True)
                missing.extend(f"transformer_2.{x}" for x in m2)

    return {
        "checkpoint": str(ckpt),
        "loaded_tensors": loaded,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "warnings": warnings,
    }
