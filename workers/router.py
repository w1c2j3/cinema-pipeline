"""Intelligent shot router dispatching model, LoRA, resolution, and precision."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from schemas.storyboard import PrecisionMode, ProjectMeta, RenderStage, Shot, ShotType
from workers.pb_wire import BackendKind, PrecisionKind


@dataclass(frozen=True)
class RouteDecision:
    """Concrete model & hyperparameter selection for a single shot render."""

    model_id: str
    lora_ids: List[str]
    precision: PrecisionKind
    steps: int
    cfg_scale: float
    width: int
    height: int
    video_backend: str = "wan22"

    def affinity_key(self) -> tuple[str, tuple[str, ...]]:
        """Key used by the scheduler to batch shots onto GPUs with warm weights."""
        return (f"{self.video_backend}:{self.model_id}", tuple(sorted(self.lora_ids)))


_BASE_MODEL_BY_SHOT_TYPE = {
    ShotType.DIALOGUE: "anime-dialogue-i2v-v1",
    ShotType.ACTION: "anime-action-dit-14b",
    ShotType.ANIME_KEY: "anime-cel-dit-14b",
    ShotType.TRANSITION: "anime-flf-transition-14b",
}

_RWKV_MODEL_BY_BACKEND = {
    "rwkv_hybrid": "rwkv7-hybrid-3to1-i2v",
    "rwkv_pure": "rwkv7-pure-i2v",
}


def _to_proto_precision(mode: PrecisionMode) -> PrecisionKind:
    return {
        PrecisionMode.BF16: PrecisionKind.BF16,
        PrecisionMode.FP8: PrecisionKind.FP8,
        PrecisionMode.FP16: PrecisionKind.FP16,
    }[mode]


def route_shot(
    shot: Shot,
    project_meta: ProjectMeta,
    stage: RenderStage,
    backend_kind: BackendKind,
    bf16_locked: bool,
) -> RouteDecision:
    """Select model, precision, and stage hyperparameters for a shot."""
    v_backend = getattr(shot.render_policy, "video_backend", "wan22") or "wan22"
    if shot.render_policy.model_override:
        model_id = shot.render_policy.model_override
    elif v_backend in _RWKV_MODEL_BY_BACKEND:
        model_id = _RWKV_MODEL_BY_BACKEND[v_backend]
    else:
        model_id = _BASE_MODEL_BY_SHOT_TYPE[shot.shot_type]

    if bf16_locked or backend_kind == BackendKind.ROCM:
        # 4x MI250 (8x 64GB GCD) strictly runs full-precision BF16
        precision = PrecisionKind.BF16
    else:
        precision = _to_proto_precision(shot.render_policy.precision)

    if stage == RenderStage.ANIMATIC:
        # Fast layout/rhythm preview at half dimensions and low step count
        width = max(256, (project_meta.width // 2 // 16) * 16)
        height = max(256, (project_meta.height // 2 // 16) * 16)
        steps = min(12, shot.render_policy.steps)
        cfg_scale = shot.render_policy.cfg_scale
    else:
        width = project_meta.width
        height = project_meta.height
        steps = max(28, shot.render_policy.steps)
        if shot.shot_type == ShotType.ACTION:
            steps = max(steps, 36)
        cfg_scale = shot.render_policy.cfg_scale

    return RouteDecision(
        model_id=model_id,
        lora_ids=list(shot.render_policy.lora_ids),
        precision=precision,
        steps=steps,
        cfg_scale=cfg_scale,
        width=width,
        height=height,
        video_backend=v_backend,
    )
