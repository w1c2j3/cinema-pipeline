"""Surgical Attention-to-RWKV-7 fusion into WanTransformer3DModel & full Wan 2.2 Pipelines.

Upgrades in v2:
  - `ProgressiveAttentionRWKVBridge`: `(1 - alpha) * wan_attn(x) + alpha * rwkv7(x)`
      * Guarantees bit-exact Wan 2.2 equivalence at `alpha = 0.0` (zero quality shock!)
      * Eliminates 28GB teacher `deepcopy` during Stage 1 alignment distillation
      * Smoothly anneals `alpha: 0 -> 1`, then `prune_attention_bridges()` removes `wan_attn` cleanly
  - Full `RWKVForwardContext` attached to the transformer (automatic `v_first` reset + `grid_thw` hook)
  - Full Dual-Transformer MoE support (`pipe.transformer` + `pipe.transformer_2` for Wan2.2-I2V-A14B)
  - Compact delta-checkpoint save/load supporting both single and dual transformers.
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

    class ProgressiveAttentionRWKVBridge(nn.Module):
        is_rwkv7_fused = True
        is_rwkv7_bridge = True

        def __init__(self):
            super().__init__()
            self.layer_idx = layer_idx
            self.teacher_attn = teacher_attn
            self.rwkv = rwkv_mod
            self._context = context
            self.register_buffer("alpha", torch.tensor(float(initial_alpha), dtype=torch.float32))
            for p in self.teacher_attn.parameters():
                p.requires_grad_(False)

        def set_alpha(self, alpha: float) -> None:
            self.alpha.fill_(float(max(0.0, min(1.0, alpha))))

        def forward(
            self,
            hidden_states: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
            rotary_emb: Optional[Any] = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            a = float(self.alpha.item())
            need_teacher = (a < 1.0) or self._context.capture_bridge_pairs
            need_student = (a > 0.0) or self._context.capture_bridge_pairs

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
                return teacher_out
            if a >= 1.0:
                assert student_out is not None
                return student_out
            assert teacher_out is not None and student_out is not None
            return ((1.0 - a) * teacher_out.float() + a * student_out.float()).to(dtype=hidden_states.dtype)

    return ProgressiveAttentionRWKVBridge()


def _install_transformer_hooks(transformer: Any, context: RWKVForwardContext) -> None:
    """Install forward hooks to reset per-pass `v_first` and capture 3D latent `(T, H, W)` grid."""
    if not getattr(transformer, "_rwkv_pre_hook_installed", False):
        def _begin_pass(_mod: Any, _inputs: Any) -> None:
            context.begin_forward()

        transformer.register_forward_pre_hook(_begin_pass)
        transformer._rwkv_pre_hook_installed = True

    patch_embed = getattr(transformer, "patch_embedding", None)
    if patch_embed is not None and not getattr(transformer, "_rwkv_grid_hook_installed", False):
        def _capture_grid(_mod: Any, _inputs: Any, output: Any) -> None:
            if hasattr(output, "ndim") and output.ndim == 5:
                thw = (int(output.shape[2]), int(output.shape[3]), int(output.shape[4]))
                context.grid_thw = thw
                context.state_bank.active_grid_thw = thw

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
    """Perform surgical Attention -> Fused SpatioTemporalRWKV7TimeMix fusion in-place on `transformer`.

    When `config.use_progressive_bridge=True`, wraps original `attn1` and `rwkv7` in
    `ProgressiveAttentionRWKVBridge` so output starts at exact Wan 2.2 equivalence (`alpha=0`)
    and Stage 1 alignment needs ZERO duplicate 28GB teacher transformer in VRAM.
    """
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

    if freeze_non_rwkv:
        for p in transformer.parameters():
            p.requires_grad_(False)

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
        )
        if target_device is not None or target_dtype is not None:
            rwkv_mod = rwkv_mod.to(device=target_device, dtype=target_dtype)

        if config.warm_start_from_wan and rwkv_mod.init_from_wan_attention(orig_attn):
            warm_started += 1

        if freeze_non_rwkv:
            for p in rwkv_mod.parameters():
                p.requires_grad_(True)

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
            block.attn1 = bridge
        else:
            block.attn1 = rwkv_mod

    _install_transformer_hooks(transformer, context)
    transformer._rwkv_config = config
    transformer._rwkv_context = context
    transformer._rwkv_state_bank = context.state_bank

    summary = inspect_fusion_summary(
        transformer=transformer,
        config=config,
        replaced=replaced,
        kept=kept,
        warm_started=warm_started,
    )
    return transformer, context.state_bank, summary


def set_bridge_alpha(transformer: Any, alpha: float) -> int:
    """Update annealing blend factor `alpha` in [0.0, 1.0] across all ProgressiveAttentionRWKVBridge blocks."""
    updated = 0
    for block in getattr(transformer, "blocks", []):
        attn1 = getattr(block, "attn1", None)
        if getattr(attn1, "is_rwkv7_bridge", False):
            attn1.set_alpha(alpha)
            updated += 1
    if hasattr(transformer, "_rwkv_config"):
        transformer._rwkv_config.bridge_alpha = float(max(0.0, min(1.0, alpha)))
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


def save_fused_rwkv_weights(
    transformer: Any,
    config: RWKVVideoConfig,
    output_dir: Path | str,
    transformer_2: Optional[Any] = None,
) -> Tuple[Path, Path]:
    """Save compact RWKV-7 fused weights (single or dual MoE transformers) + config JSON."""
    import torch

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = config.save_json(out / "rwkv_fusion_config.json")

    if transformer_2 is not None:
        delta = extract_fused_rwkv_state_dict(transformer, prefix="transformer")
        delta.update(extract_fused_rwkv_state_dict(transformer_2, prefix="transformer_2"))
    else:
        delta = extract_fused_rwkv_state_dict(transformer, prefix="")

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

    for idx, sub_sd in per_block.items():
        if idx < 0 or idx >= len(blocks):
            unexpected.extend(f"blocks.{idx}.attn1.{sk}" for sk in sub_sd)
            continue
        rmod = _get_rwkv_submodule(getattr(blocks[idx], "attn1", None))
        if rmod is None:
            unexpected.extend(f"blocks.{idx}.attn1.{sk}" for sk in sub_sd)
            continue
        res = rmod.load_state_dict(sub_sd, strict=strict)
        missing.extend(f"blocks.{idx}.attn1.{m}" for m in res.missing_keys)
        unexpected.extend(f"blocks.{idx}.attn1.{u}" for u in res.unexpected_keys)
        loaded += len(sub_sd)
    return loaded, missing, unexpected


def load_fused_rwkv_weights(
    transformer: Any,
    checkpoint_path: Path | str,
    strict: bool = True,
    transformer_2: Optional[Any] = None,
) -> Dict[str, Any]:
    """Load a compact RWKV-7 delta checkpoint into single or dual fused transformers."""
    import torch

    ckpt = Path(checkpoint_path)
    if ckpt.is_dir():
        st = ckpt / "rwkv_video_fusion.safetensors"
        pt = ckpt / "rwkv_video_fusion.pt"
        ckpt = st if st.exists() else pt

    if not ckpt.exists():
        raise FileNotFoundError(f"RWKV fusion checkpoint not found: {ckpt}")

    if ckpt.suffix == ".safetensors":
        from safetensors.torch import load_file  # type: ignore

        delta = load_file(str(ckpt))
    else:
        delta = torch.load(str(ckpt), map_location="cpu", weights_only=True)

    has_prefixed = any(k.startswith("transformer.") or k.startswith("transformer_2.") for k in delta)
    if has_prefixed:
        d1 = {k.removeprefix("transformer."): v for k, v in delta.items() if k.startswith("transformer.")}
        d2 = {k.removeprefix("transformer_2."): v for k, v in delta.items() if k.startswith("transformer_2.")}
    else:
        d1 = delta
        d2 = {}

    loaded, missing, unexpected = _load_into_single_transformer(transformer, d1, strict=strict)
    if transformer_2 is not None and d2:
        l2, m2, u2 = _load_into_single_transformer(transformer_2, d2, strict=strict)
        loaded += l2
        missing.extend(f"transformer_2.{x}" for x in m2)
        unexpected.extend(f"transformer_2.{x}" for x in u2)

    return {
        "checkpoint": str(ckpt),
        "loaded_tensors": loaded,
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
