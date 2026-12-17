"""Unified VideoGeneratorBackend protocol supporting both Wan 2.2 and RWKV-7 State Passing."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from models.rwkv_video.config import FusionMode, KernelBackend, RWKVVideoConfig


class VideoBackendKind(str, Enum):
    """Selectable video generation backend for cinema-pipeline."""

    WAN22 = "wan22"              # Original Diffusers Wan 2.2 baseline (last-frame pixel chaining)
    RWKV_HYBRID = "rwkv_hybrid"  # Fused Wan 2.2 + RWKV-7 Hybrid 3:1 with FP32 State Passing
    RWKV_PURE = "rwkv_pure"      # Fused Wan 2.2 + 100% Pure RWKV-7 (DiT-Free) with FP32 State Passing
    MOCK = "mock"                # Lightweight deterministic backend for offline CI & integration tests


def snap_4k_plus_1_frames(raw_frames: int, min_frames: int = 25, max_frames: int = 81) -> int:
    """Snap frame count UP to 4*k + 1 within `[min_frames, max_frames]` for 4x temporal 3D Causal VAE.

    Rounding up avoids under-generating frames in batch mode and avoids triggering an extra
    25-frame segment just to cover 1-2 remaining frames in single-shot mode.
    """
    min_4k1 = 4 * max(1, math.ceil((min_frames - 1) / 4)) + 1
    max_4k1 = 4 * max(1, (max_frames - 1) // 4) + 1
    if max_4k1 < min_4k1:
        max_4k1 = min_4k1
    if raw_frames <= min_4k1:
        return min_4k1
    if raw_frames >= max_4k1:
        return max_4k1
    k = math.ceil((raw_frames - 1) / 4)
    return min(max_4k1, 4 * k + 1)


@dataclass
class VideoBackendConfig:
    """Configuration passed to any VideoGeneratorBackend instance."""

    backend: VideoBackendKind = VideoBackendKind.WAN22
    model_id: str = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
    rwkv_checkpoint: Optional[str] = None
    rwkv_config: Optional[RWKVVideoConfig] = None
    kernel_backend: KernelBackend = KernelBackend.AUTO
    compile_model: bool = False
    init_from_config: bool = False
    enable_vae_tiling: bool = True
    bf16_locked: bool = False  # True on AMD MI250 8x64GB GCD ROCm


@dataclass
class VideoGenRequest:
    """Single-shot video generation request passed from the multi-GPU worker."""

    shot_id: str
    start_image: Any  # PIL.Image.Image (or RGB bytes/placeholder in Mock)
    prompt: str
    negative_prompt: str
    width: int
    height: int
    target_frames: int
    max_seg_frames: int
    steps: int
    guidance_scale: float
    seed: int
    out_path: Path
    prev_state: Optional[Any] = None  # Constant-size FP32 RWKVStateBank when streaming across shots


@dataclass
class VideoGenResult:
    """Structured result from generating one video shot."""

    shot_id: str
    out_path: Path
    num_frames: int
    fps: int
    last_frame: Any
    next_state: Optional[Any] = None
    segments: int = 1
    used_state_passing: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class VideoGeneratorBackend(Protocol):
    """Unified interface implemented by Wan 2.2, RWKV-7 Fused, and Mock backends."""

    backend_kind: VideoBackendKind
    native_fps: int
    supports_state_passing: bool
    supports_batching: bool

    def load(self, device: Any, dtype: Any) -> Dict[str, Any]:
        """Load model weights onto `device` with `dtype` and return load/fusion diagnostics."""
        ...

    def generate_clip(self, req: VideoGenRequest) -> VideoGenResult:
        """Render a single shot clip (multi-segment chained if longer than max_seg_frames)."""
        ...

    def generate_batch(self, reqs: List[VideoGenRequest]) -> List[VideoGenResult]:
        """Optional batched generation for short non-chained clips of identical shape."""
        ...

    def reset_state(self) -> None:
        """Clear any resident streaming hidden state between unrelated scenes."""
        ...

    def unload(self) -> None:
        """Release GPU memory cleanly."""
        ...


def build_default_rwkv_config(
    backend: VideoBackendKind,
    model_id: str,
    kernel_backend: KernelBackend = KernelBackend.AUTO,
) -> RWKVVideoConfig:
    """Construct a default RWKVVideoConfig matching `rwkv_hybrid` or `rwkv_pure`."""
    from workers.model_loader import detect_wan_native_fps

    mode = FusionMode.PURE_RWKV if backend == VideoBackendKind.RWKV_PURE else FusionMode.HYBRID_3_1
    return RWKVVideoConfig(
        fusion_mode=mode,
        kernel_backend=kernel_backend,
        base_model_id=model_id,
        native_fps=detect_wan_native_fps(model_id),
    )


def create_video_backend(config: VideoBackendConfig) -> VideoGeneratorBackend:
    """Factory instantiating the requested VideoGeneratorBackend."""
    if config.backend == VideoBackendKind.WAN22:
        from workers.video_backends.wan22_backend import Wan22VideoBackend

        return Wan22VideoBackend(config)
    if config.backend in (VideoBackendKind.RWKV_HYBRID, VideoBackendKind.RWKV_PURE):
        from workers.video_backends.rwkv_backend import RWKVVideoBackend

        return RWKVVideoBackend(config)
    if config.backend == VideoBackendKind.MOCK:
        from workers.video_backends.mock_backend import MockVideoBackend

        return MockVideoBackend(config)
    raise ValueError(f"Unsupported video backend: {config.backend}")
