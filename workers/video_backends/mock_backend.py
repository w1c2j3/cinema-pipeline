"""Deterministic zero-dependency Mock video backend for offline CI and state-passing contract tests."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from models.rwkv_video.spatiotemporal_rwkv7 import RWKVStateBank
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    VideoGenResult,
    snap_4k_plus_1_frames,
)


class MockVideoBackend:
    """Offline mock backend simulating RWKV-7 multi-chunk State Passing without PyTorch/GPU."""

    backend_kind = VideoBackendKind.MOCK
    native_fps = 24
    supports_state_passing = True
    supports_batching = True

    def __init__(self, config: VideoBackendConfig):
        self.config = config
        self.loaded = False
        self.state_bank = RWKVStateBank()

    def load(self, device: Any, dtype: Any) -> Dict[str, Any]:
        del device, dtype
        self.loaded = True
        return {
            "backend": self.backend_kind.value,
            "model_id": self.config.model_id,
            "native_fps": self.native_fps,
            "supports_state_passing": True,
        }

    def generate_clip(self, req: VideoGenRequest) -> VideoGenResult:
        if isinstance(req.prev_state, RWKVStateBank):
            self.state_bank = req.prev_state.detach_clone()
        else:
            self.state_bank.reset()

        collected = 0
        seg_idx = 0
        while collected < req.target_frames:
            remaining = req.target_frames - collected
            raw_need = remaining if seg_idx == 0 else remaining + 1
            seg_frames = snap_4k_plus_1_frames(raw_need, min_frames=25, max_frames=req.max_seg_frames)
            collected += seg_frames if seg_idx == 0 else max(1, seg_frames - 1)
            seg_idx += 1
            self.state_bank.chunks_processed += 1
            self.state_bank.total_latent_frames += max(1, (seg_frames - 1) // 4 + 1)
            self.state_bank.set(0, {"shot_id": req.shot_id, "seg": seg_idx, "seed": req.seed})

        req.out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mock_video": True,
            "shot_id": req.shot_id,
            "frames": req.target_frames,
            "fps": self.native_fps,
            "segments": seg_idx,
            "chunks_processed_cumulative": self.state_bank.chunks_processed,
            "continued_from_prev_state": req.prev_state is not None,
        }
        req.out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return VideoGenResult(
            shot_id=req.shot_id,
            out_path=req.out_path,
            num_frames=req.target_frames,
            fps=self.native_fps,
            last_frame=req.start_image,
            next_state=self.state_bank.detach_clone(),
            segments=seg_idx,
            used_state_passing=True,
            metadata=payload,
        )

    def generate_batch(self, reqs: List[VideoGenRequest]) -> List[VideoGenResult]:
        return [self.generate_clip(r) for r in reqs]

    def reset_state(self) -> None:
        self.state_bank.reset()

    def unload(self) -> None:
        self.reset_state()
        self.loaded = False
