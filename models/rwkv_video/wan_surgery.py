"""Surgical Attention-to-RWKV-7 fusion into WanTransformer3DModel (Wan 2.2 5B / A14B).

Replaces `block.attn1` (3D Full Self-Attention) on configured transformer blocks with
`SpatioTemporalRWKV7TimeMix`, while keeping Wan 2.2's Cross-Attention (`attn2`), FFN,
AdaLN, PatchEmbed, and 3D Causal VAE completely intact.

Also provides compact delta-checkpoint save/load (`rwkv_video_fusion.safetensors` +
`rwkv_fusion_config.json`) so fused models never duplicate the 28GB Wan base weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from models.rwkv_video.config import RWKVVideoConfig
from models.rwkv_video.spatiotemporal_rwkv7 import RWKVStateBank, build_spatiotemporal_rwkv7_block


@dataclass
class FusionSummary:
    """Audit report returned after fusing RWKV-7 into a video transformer."""

    fusion_mode: str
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


def _install_grid_thw_hook(transformer: Any, state_bank: RWKVStateBank) -> None:
    """Register a lightweight forward pre-hook on `transformer.patch_embedding` to capture (T, H, W)."""
    patch_embed = getattr(transformer, "patch_embedding", None)
    if patch_embed is None or getattr(transformer, "_rwkv_grid_hook_installed", False):
        return

    def _capture_grid(_mod: Any, _inputs: Any, output: Any) -> None:
        # Wan patch_embedding (Conv3d) outputs [B, D, T_p, H_p, W_p]
        if hasattr(output, "ndim") and output.ndim == 5:
            state_bank.active_grid_thw = (int(output.shape[2]), int(output.shape[3]), int(output.shape[4]))

    patch_embed.register_forward_hook(_capture_grid)
    transformer._rwkv_grid_hook_installed = True


def fuse_rwkv7_into_wan_transformer(
    transformer: Any,
    config: RWKVVideoConfig,
    freeze_non_rwkv: bool = False,
) -> Tuple[Any, RWKVStateBank, FusionSummary]:
    """Perform surgical Attention -> SpatioTemporalRWKV7TimeMix fusion in-place on `transformer`.

    Args:
        transformer: Loaded `WanTransformer3DModel` (or compatible block-list transformer)
        config: `RWKVVideoConfig` controlling fusion_mode, scan topology, temporal mode, and kernel
        freeze_non_rwkv: If True, freeze all original Wan weights and leave only fused RWKV blocks trainable

    Returns:
        (fused_transformer, state_bank, FusionSummary)
    """
    blocks = getattr(transformer, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise ValueError("Expected `transformer.blocks` to be a non-empty ModuleList.")

    total_layers = len(blocks)
    replaced = config.replaced_layer_indices(total_layers)
    replaced_set = set(replaced)
    kept = [i for i in range(total_layers) if i not in replaced_set]

    state_bank = RWKVStateBank()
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
            state_bank=state_bank,
        )
        if target_device is not None or target_dtype is not None:
            rwkv_mod = rwkv_mod.to(device=target_device, dtype=target_dtype)

        if config.warm_start_from_wan and rwkv_mod.init_from_wan_attention(orig_attn):
            warm_started += 1

        if freeze_non_rwkv:
            for p in rwkv_mod.parameters():
                p.requires_grad_(True)

        block.attn1 = rwkv_mod

    _install_grid_thw_hook(transformer, state_bank)
    transformer._rwkv_config = config
    transformer._rwkv_state_bank = state_bank

    summary = inspect_fusion_summary(
        transformer=transformer,
        config=config,
        replaced=replaced,
        kept=kept,
        warm_started=warm_started,
    )
    return transformer, state_bank, summary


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
        replaced = [i for i, b in enumerate(blocks) if getattr(getattr(b, "attn1", None), "is_rwkv7_fused", False)]
    if kept is None:
        rset = set(replaced)
        kept = [i for i in range(total_layers) if i not in rset]

    total_params = sum(int(p.numel()) for p in transformer.parameters())
    trainable_params = sum(int(p.numel()) for p in transformer.parameters() if p.requires_grad)
    rwkv_params = sum(
        int(p.numel())
        for i in replaced
        for p in blocks[i].attn1.parameters()
    )
    return FusionSummary(
        fusion_mode=config.fusion_mode.value,
        total_layers=total_layers,
        replaced_layers=replaced,
        kept_attention_layers=kept,
        warm_started_layers=warm_started,
        total_params=total_params,
        rwkv_params=rwkv_params,
        trainable_params=trainable_params,
    )


def extract_fused_rwkv_state_dict(transformer: Any) -> Dict[str, Any]:
    """Extract ONLY the fused RWKV-7 parameters (compact delta checkpoint)."""
    blocks = getattr(transformer, "blocks", [])
    delta: Dict[str, Any] = {}
    for idx, block in enumerate(blocks):
        attn1 = getattr(block, "attn1", None)
        if getattr(attn1, "is_rwkv7_fused", False):
            for name, tensor in attn1.state_dict().items():
                delta[f"blocks.{idx}.attn1.{name}"] = tensor.detach().cpu()
    return delta


def save_fused_rwkv_weights(
    transformer: Any,
    config: RWKVVideoConfig,
    output_dir: Path | str,
) -> Tuple[Path, Path]:
    """Save compact RWKV-7 fused weights + config JSON into `output_dir`."""
    import torch

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = config.save_json(out / "rwkv_fusion_config.json")
    delta = extract_fused_rwkv_state_dict(transformer)

    try:
        from safetensors.torch import save_file  # type: ignore

        weights_path = out / "rwkv_video_fusion.safetensors"
        save_file({k: v.contiguous() for k, v in delta.items()}, str(weights_path))
    except ImportError:
        weights_path = out / "rwkv_video_fusion.pt"
        torch.save(delta, str(weights_path))
    return weights_path, cfg_path


def load_fused_rwkv_weights(
    transformer: Any,
    checkpoint_path: Path | str,
    strict: bool = True,
) -> Dict[str, Any]:
    """Load a compact RWKV-7 delta checkpoint into an already-fused transformer."""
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

    missing_keys: List[str] = []
    unexpected_keys: List[str] = []
    loaded = 0

    blocks = getattr(transformer, "blocks", [])
    per_block: Dict[int, Dict[str, Any]] = {}
    for k, v in delta.items():
        parts = k.split(".", 3)
        if len(parts) == 4 and parts[0] == "blocks" and parts[2] == "attn1":
            per_block.setdefault(int(parts[1]), {})[parts[3]] = v
        else:
            unexpected_keys.append(k)

    for idx, sub_sd in per_block.items():
        if idx < 0 or idx >= len(blocks):
            unexpected_keys.extend(f"blocks.{idx}.attn1.{sk}" for sk in sub_sd)
            continue
        attn1 = blocks[idx].attn1
        res = attn1.load_state_dict(sub_sd, strict=strict)
        missing_keys.extend(f"blocks.{idx}.attn1.{m}" for m in res.missing_keys)
        unexpected_keys.extend(f"blocks.{idx}.attn1.{u}" for u in res.unexpected_keys)
        loaded += len(sub_sd)

    return {
        "checkpoint": str(ckpt),
        "loaded_tensors": loaded,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }
