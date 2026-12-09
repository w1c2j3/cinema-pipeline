"""Configuration contracts for Wan 2.2 -> RWKV-7 spatiotemporal video fusion."""

from __future__ import annotations

import json
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class FusionMode(str, Enum):
    """How aggressively 3D Self-Attention blocks are replaced by RWKV-7 TimeMix."""

    HYBRID_3_1 = "hybrid_3_1"   # 75% RWKV-7, keep every 4th layer as Attention anchor (recommended Phase 1)
    HYBRID_1_1 = "hybrid_1_1"   # 50% RWKV-7 interleaved with 50% Attention
    PURE_RWKV = "pure_rwkv"     # 100% RWKV-7, zero 3D self-attention (DiT-Free linear complexity)


class SpatialScanMode(str, Enum):
    """2D spatial scanning topology inside each spatiotemporal RWKV-7 block."""

    BIDIRECTIONAL = "bidirectional"          # Forward + backward raster scan
    QUAD_ALTERNATING = "quad_alternating"    # Alternates row/col + reverse across layers (zero directional bias)


class TemporalMode(str, Enum):
    """Temporal recurrence topology across frame dimension T."""

    CHUNK_CAUSAL = "chunk_causal"      # Causal along T with explicit FP32 State Passing across chunks
    BIDIRECTIONAL = "bidirectional"    # Non-causal bidirectional T scan (fixed-length clips only)


class KernelBackend(str, Enum):
    """Execution kernel selector for WKV7 recurrence."""

    AUTO = "auto"      # Prefer FLA Triton -> Built-in Fused Triton -> PyTorch FP32-state fallback
    FLA = "fla"        # Require flash-linear-attention Triton WKV7 kernel
    TRITON = "triton"  # Require built-in fused Triton WKV7 forward/backward kernel (CUDA & ROCm)
    TORCH = "torch"    # Pure PyTorch FP32-state recurrence (CPU/GPU reference)


class RWKVVideoConfig(BaseModel):
    """Full structural configuration for RWKV-7 video backbone fusion."""

    fusion_mode: FusionMode = FusionMode.HYBRID_3_1
    spatial_scan: SpatialScanMode = SpatialScanMode.QUAD_ALTERNATING
    temporal_mode: TemporalMode = TemporalMode.CHUNK_CAUSAL
    kernel_backend: KernelBackend = KernelBackend.AUTO
    state_dtype: str = Field(default="float32", description="Internal WKV7 state dtype; must stay float32.")
    head_dim: int = Field(default=64, ge=16, le=256)
    low_rank_decay_dim: int = Field(default=64, ge=16, le=512)
    low_rank_iclr_dim: int = Field(default=64, ge=16, le=512)
    warm_start_from_wan: bool = Field(
        default=True,
        description="Copy Q/K/V/O + norm_q/norm_k projections from original Wan 2.2 attn1 weights before distillation.",
    )
    use_progressive_bridge: bool = Field(
        default=False,
        description="Wrap replaced attn1 in (1-alpha)*Attn + alpha*RWKV7 bridge for zero-shock progressive distillation.",
    )
    bridge_alpha: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Initial blend factor alpha in [0, 1] when use_progressive_bridge=True.",
    )
    preserve_3d_rope: bool = Field(
        default=True,
        description="Apply Wan 2.2 3D Axial RoPE (rotary_emb) to spatial RWKV-7 r/k before WKV7.",
    )
    temporal_use_rope: bool = Field(
        default=False,
        description="Apply chunk-local RoPE to temporal WKV7; keep False when streaming states to avoid phase resets.",
    )
    enable_3d_token_shift: bool = Field(
        default=True,
        description="Enable zero-init causal-T / symmetric-HW depthwise 3D token shift before fused projection.",
    )
    enable_v_first: bool = Field(
        default=True,
        description="Enable RWKV-7 Goose cross-layer v_first value residual across all fused layers.",
    )
    enable_temporal_state_passing: bool = Field(
        default=True,
        description="Expose constant-size FP32 WKV7 temporal state for drift-free multi-chunk streaming.",
    )
    temporal_grid_max_h: int = Field(
        default=256,
        ge=1,
        le=512,
        description="Optional explicit cap on pooled spatial height for Temporal WKV7 state (256 = 100% unpooled at 480p/720p/1080p).",
    )
    temporal_grid_max_w: int = Field(
        default=256,
        ge=1,
        le=512,
        description="Optional explicit cap on pooled spatial width for Temporal WKV7 state (256 = 100% unpooled at 480p/720p/1080p).",
    )
    temporal_max_state_mb_per_layer: float = Field(
        default=16384.0,
        ge=1.0,
        le=65536.0,
        description="Keep Temporal WKV7 100% unpooled at native patch resolution up to this per-layer budget (avoids coarse spatial blurring on moving faces/hands).",
    )
    state_pass_scale: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Base strength of cross-segment clean t=0 temporal state prior, modulated by (1 - sigma)^2 during denoising.",
    )
    state_pass_layer_stride: int = Field(
        default=5,
        ge=1,
        le=40,
        description="Carry cross-chunk RWKVStateBank on every N-th replaced RWKV layer (1=all layers, 5=6 anchor layers -> 5x faster PCIe & 5x lower RAM while keeping 100% unpooled intra-chunk Temporal WKV7 on all 30 layers!).",
    )
    decay_floor_bias: float = Field(
        default=0.5,
        ge=0.001,
        le=2.0,
        description="Positive log-decay floor c in `log_w = -softplus(-w_raw) - c` (0.5 legacy Hybrid default; 0.02 for Pure RWKV-7 unlocks exp(-0.02)=0.9802 long-range spatial/temporal retention).",
    )
    enable_keyframe_rwkv_state: bool = Field(
        default=False,
        description="On every 4th RWKV layer (anchor layers), summarize frame t=0 into a translation-invariant O(1) RWKV-7 delta-rule associative state S_kf [B, H, D, D] and query from frames t>=1 (100% Pure RWKV-7, zero self-attention).",
    )
    offload_state_to_cpu: bool = Field(
        default=True,
        description="Offload RWKVStateBank tensors to pinned CPU RAM between clips/experts to save GPU VRAM.",
    )
    base_model_id: str = Field(default="Wan-AI/Wan2.2-I2V-A14B-Diffusers")
    native_fps: int = Field(default=16, ge=8, le=60)
    custom_layer_indices: Optional[List[int]] = Field(
        default=None,
        description="Optional explicit override of transformer block indices to replace with RWKV-7.",
    )

    @model_validator(mode="after")
    def _validate_invariants(self) -> "RWKVVideoConfig":
        if self.state_dtype != "float32":
            raise ValueError(
                f"WKV7 internal state_dtype must be 'float32' to prevent BF16 long-horizon drift, got '{self.state_dtype}'"
            )
        if self.temporal_mode == TemporalMode.BIDIRECTIONAL and self.enable_temporal_state_passing:
            # Bidirectional temporal scan cannot stream causal hidden states across chunks
            self.enable_temporal_state_passing = False
        return self

    def replaced_layer_indices(self, total_layers: int) -> List[int]:
        """Compute sorted block indices replaced by RWKV-7 TimeMix for a transformer of `total_layers`."""
        if total_layers <= 0:
            return []
        if self.custom_layer_indices is not None:
            return sorted({i for i in self.custom_layer_indices if 0 <= i < total_layers})
        if self.fusion_mode == FusionMode.PURE_RWKV:
            return list(range(total_layers))
        if self.fusion_mode == FusionMode.HYBRID_1_1:
            return [i for i in range(total_layers) if i % 2 == 0]
        # HYBRID_3_1: keep layers 3, 7, 11, ... (every 4th layer) as global attention anchors
        return [i for i in range(total_layers) if (i + 1) % 4 != 0]

    def scan_orientation_for_layer(self, layer_idx: int) -> str:
        """Return spatial scan axis ('row' or 'col') for a given layer index."""
        if self.spatial_scan == SpatialScanMode.QUAD_ALTERNATING and (layer_idx % 2 == 1):
            return "col"
        return "row"

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> "RWKVVideoConfig":
        return cls.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))
