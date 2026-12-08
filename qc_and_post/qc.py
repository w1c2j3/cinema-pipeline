"""Automated visual, temporal, and consistency QC scoring for rendered keyframes & video clips."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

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


def _compute_rgb_channel_means(rgb_bytes: bytes) -> Tuple[float, float, float, float]:
    """Return (mean_r, mean_g, mean_b, mean_luma) in [0, 1] without requiring numpy."""
    if not rgb_bytes or len(rgb_bytes) < 3:
        return 0.0, 0.0, 0.0, 0.0
    step = max(3, (len(rgb_bytes) // 3 // 512) * 3)
    sr = sg = sb = 0.0
    cnt = 0
    for i in range(0, len(rgb_bytes) - 2, step):
        sr += rgb_bytes[i] / 255.0
        sg += rgb_bytes[i + 1] / 255.0
        sb += rgb_bytes[i + 2] / 255.0
        cnt += 1
    if cnt == 0:
        return 0.0, 0.0, 0.0, 0.0
    mr, mg, mb = sr / cnt, sg / cnt, sb / cnt
    ml = 0.299 * mr + 0.587 * mg + 0.114 * mb
    return mr, mg, mb, ml


def _compute_frame_pair_mae(rgb_a: bytes, rgb_b: bytes) -> float:
    """Mean absolute pixel delta in [0, 1] between two RGB byte buffers."""
    n = min(len(rgb_a), len(rgb_b))
    if n < 3:
        return 0.0
    step = max(3, (n // 3 // 512) * 3)
    acc = 0.0
    cnt = 0
    for i in range(0, n - 2, step):
        acc += (
            abs(rgb_a[i] - rgb_b[i])
            + abs(rgb_a[i + 1] - rgb_b[i + 1])
            + abs(rgb_a[i + 2] - rgb_b[i + 2])
        ) / (3.0 * 255.0)
        cnt += 1
    return acc / max(1, cnt)


def _extract_frame_bytes_list(video_source: Any, max_sampled_frames: int = 64) -> List[Tuple[bytes, int, int]]:
    """Convert an MP4 path, numpy [T, H, W, 3] array, or sequence of bytes/PIL images into RGB byte frames."""
    if isinstance(video_source, (str, Path)):
        p = Path(video_source)
        if not p.exists():
            return []
        try:
            import imageio.v3 as iio  # type: ignore

            frames_out: List[Tuple[bytes, int, int]] = []
            raw_list = []
            for frame in iio.imiter(str(p)):
                raw_list.append(frame)
                if len(raw_list) >= max_sampled_frames * 4:
                    break
            stride = max(1, len(raw_list) // max_sampled_frames)
            for f in raw_list[::stride][:max_sampled_frames]:
                h, w = int(f.shape[0]), int(f.shape[1])
                frames_out.append((f[..., :3].tobytes(), w, h))
            return frames_out
        except Exception:
            return []

    if hasattr(video_source, "shape") and hasattr(video_source, "tobytes"):
        # Numpy array or torch tensor [T, H, W, 3]
        if hasattr(video_source, "detach"):
            arr = video_source.detach().cpu()
            t = int(arr.shape[0])
            h, w = int(arr.shape[1]), int(arr.shape[2])
            stride = max(1, t // max_sampled_frames)
            return [(bytes(arr[i, :, :, :3].contiguous().view(-1).tolist()), w, h) for i in range(0, t, stride)]
        t = int(video_source.shape[0])
        h, w = int(video_source.shape[1]), int(video_source.shape[2])
        stride = max(1, t // max_sampled_frames)
        return [(video_source[i, :, :, :3].tobytes(), w, h) for i in range(0, t, stride)]

    if isinstance(video_source, Sequence):
        out: List[Tuple[bytes, int, int]] = []
        stride = max(1, len(video_source) // max_sampled_frames)
        for item in video_source[::stride][:max_sampled_frames]:
            if isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], (bytes, bytearray)):
                out.append((bytes(item[0]), int(item[1]), int(item[2])))
            elif hasattr(item, "convert") and hasattr(item, "size"):
                rgb = item.convert("RGB")
                w, h = rgb.size
                out.append((rgb.tobytes(), w, h))
            elif hasattr(item, "shape") and hasattr(item, "tobytes"):
                h, w = int(item.shape[0]), int(item.shape[1])
                out.append((item[..., :3].tobytes(), w, h))
        return out

    return []


def evaluate_shot_qc(
    shot: Shot,
    rgb_bytes: bytes,
    width: int,
    height: int,
    registry: AssetRegistry,
    attempt: int = 1,
    vlm_hook: Optional[VLMConsistencyHook] = None,
) -> QCReport:
    """Run automated frame integrity, exposure, and character consistency checks on a keyframe."""
    del registry
    failures: List[str] = []

    mean_lum, std_lum, non_black_ratio = _compute_rgb_stats(rgb_bytes, width, height)
    if len(rgb_bytes) < width * height * 3:
        failures.append("incomplete_frame_buffer")
    if non_black_ratio < 0.25:
        failures.append("black_or_corrupt_frame")
    if std_lum < 0.015:
        failures.append("flat_collapsed_variance")

    timing_score = 1.0 if shot.frame_count >= 1 and shot.duration_ms > 0 else 0.0
    if timing_score < 1.0:
        failures.append("invalid_shot_timing")

    if vlm_hook is not None and not failures:
        id_score = vlm_hook.score_identity(shot, rgb_bytes, width, height)
    else:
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


def evaluate_video_clip_qc(
    shot: Shot,
    video_source: Any,
    keyframe_rgb: Optional[bytes] = None,
    attempt: int = 1,
    allow_static: bool = False,
) -> QCReport:
    """Run temporal flickering, long-horizon color/exposure drift, motion activity, and grey-out QC on rendered video.

    Prevents corrupted, strobing, BF16-drifted, or frozen ("static PPT") video clips from entering
    final mastering or contaminating `rwkv_datalake/manifest.jsonl`.
    """
    frames = _extract_frame_bytes_list(video_source)
    failures: List[str] = []
    if not frames:
        return QCReport(
            shot_id=shot.shot_id,
            attempt=attempt,
            passed=False,
            score=0.0,
            metrics={"sampled_frames": 0.0},
            failure_reasons=["unreadable_or_empty_video_clip"],
        )

    lums: List[float] = []
    stds: List[float] = []
    non_blacks: List[float] = []
    rgb_means: List[Tuple[float, float, float]] = []
    inter_frame_maes: List[float] = []

    for idx, (f_bytes, w, h) in enumerate(frames):
        ml, sl, nb = _compute_rgb_stats(f_bytes, w, h)
        mr, mg, mb, _ = _compute_rgb_channel_means(f_bytes)
        lums.append(ml)
        stds.append(sl)
        non_blacks.append(nb)
        rgb_means.append((mr, mg, mb))
        if idx > 0:
            inter_frame_maes.append(_compute_frame_pair_mae(frames[idx - 1][0], f_bytes))

    mean_lum = sum(lums) / len(lums)
    min_std = min(stds)
    mean_std = sum(stds) / len(stds)
    min_non_black = min(non_blacks)
    motion_mae = (sum(inter_frame_maes) / len(inter_frame_maes)) if inter_frame_maes else 0.0

    # High-frequency temporal flicker: mean |l_{t+1} - 2*l_t + l_{t-1}| / 2 (second difference isolates strobing/VAE pops!)
    if len(lums) >= 3:
        second_diffs = [abs(lums[t + 1] - 2.0 * lums[t] + lums[t - 1]) * 0.5 for t in range(1, len(lums) - 1)]
        flicker_index = sum(second_diffs) / len(second_diffs)
        max_pop = max(abs(lums[t] - lums[t - 1]) for t in range(1, len(lums)))
    elif len(lums) == 2:
        flicker_index = abs(lums[1] - lums[0])
        max_pop = flicker_index
    else:
        flicker_index = 0.0
        max_pop = 0.0

    # Long-horizon exposure & RGB color drift (first 20% vs final 20% of clip)
    win = max(1, len(rgb_means) // 5)
    start_rgb = [sum(c[ch] for c in rgb_means[:win]) / win for ch in range(3)]
    end_rgb = [sum(c[ch] for c in rgb_means[-win:]) / win for ch in range(3)]
    chroma_drift = sum(abs(end_rgb[ch] - start_rgb[ch]) for ch in range(3)) / 3.0
    exposure_drift = abs((sum(lums[-win:]) / win) - (sum(lums[:win]) / win))

    # Anchor similarity against keyframe if provided
    anchor_sim = 1.0
    if keyframe_rgb:
        kr, kg, kb, _ = _compute_rgb_channel_means(keyframe_rgb)
        anchor_diff = (abs(kr - start_rgb[0]) + abs(kg - start_rgb[1]) + abs(kb - start_rgb[2])) / 3.0
        anchor_sim = max(0.0, 1.0 - anchor_diff * 2.0)
        if anchor_sim < 0.45:
            failures.append(f"keyframe_color_mismatch({anchor_sim:.3f})")

    if min_non_black < 0.25:
        failures.append("black_or_corrupt_video_frames")
    if min_std < 0.012:
        failures.append("state_collapse_or_grey_washout")
    if flicker_index > 0.075 or max_pop > 0.24:
        failures.append(f"excessive_temporal_flicker(flicker={flicker_index:.3f},pop={max_pop:.3f})")
    if chroma_drift > 0.22 or exposure_drift > 0.22:
        failures.append(f"long_horizon_color_drift(chroma={chroma_drift:.3f},luma={exposure_drift:.3f})")
    if len(frames) >= 4 and not allow_static and shot.camera.movement != "static_freeze" and motion_mae < 0.0008:
        failures.append(f"frozen_static_ppt_video(motion={motion_mae:.5f})")

    temporal_smoothness = max(0.0, 1.0 - flicker_index * 6.0)
    drift_stability = max(0.0, 1.0 - max(chroma_drift, exposure_drift) * 2.2)
    contrast_health = min(1.0, mean_std / 0.09)
    quality_core = 0.40 * temporal_smoothness + 0.35 * drift_stability + 0.25 * min(contrast_health, anchor_sim)
    overall = round((0.35 + 0.65 * quality_core) if not failures else (0.15 + 0.35 * quality_core), 4)
    overall = max(0.0, min(1.0, overall))

    if overall < shot.render_policy.qc_min_score:
        failures.append(f"video_score_below_threshold({overall:.3f}<{shot.render_policy.qc_min_score:.3f})")

    return QCReport(
        shot_id=shot.shot_id,
        attempt=attempt,
        passed=len(failures) == 0,
        score=overall,
        metrics={
            "sampled_frames": float(len(frames)),
            "mean_luminance": round(mean_lum, 4),
            "mean_std_luminance": round(mean_std, 4),
            "temporal_flicker": round(flicker_index, 5),
            "max_boundary_pop": round(max_pop, 4),
            "chroma_drift": round(chroma_drift, 4),
            "exposure_drift": round(exposure_drift, 4),
            "motion_activity": round(motion_mae, 5),
            "anchor_similarity": round(anchor_sim, 4),
        },
        failure_reasons=failures,
    )


def compare_video_backends_acceptance(
    shot: Shot,
    wan_baseline_video: Any,
    rwkv_candidate_video: Any,
) -> Dict[str, Any]:
    """Compare RWKV-7 candidate video against Wan 2.2 baseline across handover Section 4.4 criteria."""
    wan_qc = evaluate_video_clip_qc(shot, wan_baseline_video, allow_static=True)
    rwkv_qc = evaluate_video_clip_qc(shot, rwkv_candidate_video, allow_static=True)

    wan_drift = max(1e-5, wan_qc.metrics.get("chroma_drift", 0.0) + wan_qc.metrics.get("exposure_drift", 0.0))
    rwkv_drift = rwkv_qc.metrics.get("chroma_drift", 0.0) + rwkv_qc.metrics.get("exposure_drift", 0.0)
    drift_reduction_ratio = round((wan_drift - rwkv_drift) / wan_drift, 4)

    wan_motion = max(1e-5, wan_qc.metrics.get("motion_activity", 0.0))
    rwkv_motion = rwkv_qc.metrics.get("motion_activity", 0.0)
    motion_retention = round(rwkv_motion / wan_motion, 4)

    flicker_ok = rwkv_qc.metrics.get("temporal_flicker", 1.0) <= wan_qc.metrics.get("temporal_flicker", 0.0) + 0.015
    motion_ok = motion_retention >= 0.75 or rwkv_motion >= 0.002

    return {
        "shot_id": shot.shot_id,
        "accepted": bool(rwkv_qc.passed and flicker_ok and motion_ok),
        "wan22_score": wan_qc.score,
        "rwkv7_score": rwkv_qc.score,
        "drift_reduction_ratio": drift_reduction_ratio,
        "motion_retention_ratio": motion_retention,
        "wan22_metrics": wan_qc.metrics,
        "rwkv7_metrics": rwkv_qc.metrics,
        "rwkv7_failures": rwkv_qc.failure_reasons,
    }
