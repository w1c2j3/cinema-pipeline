"""Pluggable multi-GPU video generation backends (Wan 2.2 baseline, RWKV-7 Hybrid/Pure, Mock)."""

from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    VideoGenResult,
    VideoGeneratorBackend,
    create_video_backend,
    snap_4k_plus_1_frames,
)

__all__ = [
    "VideoBackendConfig",
    "VideoBackendKind",
    "VideoGenRequest",
    "VideoGenResult",
    "VideoGeneratorBackend",
    "create_video_backend",
    "snap_4k_plus_1_frames",
]
