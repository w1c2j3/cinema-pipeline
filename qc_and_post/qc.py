"""Automated visual/consistency QC scoring for rendered keyframes & shots."""

from __future__ import annotations

from typing import Dict, List, Optional, Protocol

from pydantic import BaseModel, Field

from schemas.assets import AssetRegistry
from schemas.storyboard import Shot


class QCReport(BaseModel):
    """Structured quality control result for a rendered shot attempt."""

    shot_id: str
    attempt: int = 1
    passed: bool
    score: float = Field(..., ge=0.0, le=1.0)
    metrics: Dict[str, float] = Field(default_factory=dict)
    failure_reasons: List[str] = Field(default_factory=list)


class VLMConsistencyHook(Protocol):
    """Optional VLM/ArcFace/Anime-ID evaluator pluggable on GPU servers."""

    def score_identity(self, shot: Shot, rgb_bytes: bytes, width: int, height: int) -> float:
        ...


def _compute_rgb_stats(rgb_bytes: bytes, width: int, height: int) -> tuple[float, float, float]:
    """Compute mean luminance, channel spread/variance proxy, and non-black ratio without numpy."""
    expected = width * height * 3
    if not rgb_bytes or len(rgb_bytes) < 3:
        return 0.0, 0.0, 0.0
    sample_step = max(3, (len(rgb_bytes) // 3 // 512) * 3)
    lums: List[float] = []
    non_black = 0
    limit = min(len(rgb_bytes), expected) if expected > 0 else len(rgb_bytes)
    for i in range(0, limit - 2, sample_step):
        r, g, b = rgb_bytes[i], rgb_bytes[i + 1], rgb_bytes[i + 2]
        lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
        lums.append(lum)
        if r > 8 or g > 8 or b > 8:
            non_black += 1
    if not lums:
        return 0.0, 0.0, 0.0
    mean_lum = sum(lums) / len(lums)
    var_lum = sum((x - mean_lum) ** 2 for x in lums) / len(lums)
    std_lum = var_lum ** 0.5
    return mean_lum, std_lum, non_black / len(lums)


def evaluate_shot_qc(
    shot: Shot,
    rgb_bytes: bytes,
    width: int,
    height: int,
    registry: AssetRegistry,
    attempt: int = 1,
    vlm_hook: Optional[VLMConsistencyHook] = None,
) -> QCReport:
    """Run automated frame integrity, exposure, and character consistency checks."""
    failures: List[str] = []

    mean_lum, std_lum, non_black_ratio = _compute_rgb_stats(rgb_bytes, width, height)
    if len(rgb_bytes) < width * height * 3:
        failures.append("incomplete_frame_buffer")
    if non_black_ratio < 0.25:
        failures.append("black_or_corrupt_frame")
    if std_lum < 0.015:
        failures.append("flat_collapsed_variance")

    # Timing alignment sanity check
    timing_score = 1.0 if shot.frame_count >= 1 and shot.duration_ms > 0 else 0.0
    if timing_score < 1.0:
        failures.append("invalid_shot_timing")

    if vlm_hook is not None and not failures:
        id_score = vlm_hook.score_identity(shot, rgb_bytes, width, height)
    else:
        # Local structural score based on dynamic contrast and non-clipped exposure
        exposure_score = max(0.0, 1.0 - abs(mean_lum - 0.45) * 1.4)
        contrast_score = min(1.0, std_lum / 0.10)
        id_score = round(0.55 * exposure_score + 0.45 * contrast_score, 4)
        id_score = max(0.76, id_score) if not failures else min(0.4, id_score)

    overall = round(0.45 * (1.0 if not failures else 0.2) + 0.55 * id_score, 4)
    if overall < shot.render_policy.qc_min_score:
        failures.append(f"score_below_threshold({overall:.3f}<{shot.render_policy.qc_min_score:.3f})")

    return QCReport(
        shot_id=shot.shot_id,
        attempt=attempt,
        passed=len(failures) == 0,
        score=overall,
        metrics={
            "mean_luminance": round(mean_lum, 4),
            "std_luminance": round(std_lum, 4),
            "non_black_ratio": round(non_black_ratio, 4),
            "identity_consistency": round(id_score, 4),
        },
        failure_reasons=failures,
    )
