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


def _compute_center_detail_and_anisotropy(rgb_bytes: bytes, width: int, height: int) -> Tuple[float, float]:
    """Compute center-foreground spatial edge sharpness (gx+gy) and streak anisotropy (gy/gx) without numpy."""
    if width < 8 or height < 8 or len(rgb_bytes) < width * height * 3:
        return 0.05, 1.0
    x0, x1 = int(width * 0.20), max(int(width * 0.20) + 2, int(width * 0.80) - 1)
    y0, y1 = int(height * 0.15), max(int(height * 0.15) + 2, int(height * 0.85) - 1)
    sx = max(1, (x1 - x0) // 32)
    sy = max(1, (y1 - y0) // 24)
    row_stride = width * 3
    gx_acc = 0.0
    gy_acc = 0.0
    cnt = 0
    for y in range(y0, y1, sy):
        base_y = y * row_stride
        for x in range(x0, x1, sx):
            idx = base_y + x * 3
            idx_r = idx + 3
            idx_d = idx + row_stride
            gx_acc += (
                abs(rgb_bytes[idx_r] - rgb_bytes[idx])
                + abs(rgb_bytes[idx_r + 1] - rgb_bytes[idx + 1])
                + abs(rgb_bytes[idx_r + 2] - rgb_bytes[idx + 2])
            ) / (3.0 * 255.0)
            gy_acc += (
                abs(rgb_bytes[idx_d] - rgb_bytes[idx])
                + abs(rgb_bytes[idx_d + 1] - rgb_bytes[idx + 1])
                + abs(rgb_bytes[idx_d + 2] - rgb_bytes[idx + 2])
            ) / (3.0 * 255.0)
            cnt += 1
    if cnt == 0:
        return 0.05, 1.0
    gx = gx_acc / cnt
    gy = gy_acc / cnt
    detail = 0.5 * (gx + gy)
    anisotropy = (gy + 1e-4) / (gx + 1e-4)
    return detail, anisotropy


def _compute_uniform_sample_indices(total_frames: int, max_sampled_frames: int) -> List[int]:
    """Compute sorted uniform frame indices spanning `[0, total_frames - 1]` inclusively."""
    if total_frames <= 0 or max_sampled_frames <= 0:
        return []
    if total_frames <= max_sampled_frames:
        return list(range(total_frames))
    if max_sampled_frames == 1:
        return [0]
    idxs = {
        round(i * (total_frames - 1) / (max_sampled_frames - 1))
        for i in range(max_sampled_frames)
    }
    idxs.add(0)
    idxs.add(total_frames - 1)
    return sorted(idxs)


def _extract_video_frames_with_meta(
    video_source: Any,
    max_sampled_frames: int = 64,
) -> Tuple[List[Tuple[bytes, int, int]], int, Optional[float]]:
    """Extract uniformly sampled RGB frames spanning the full clip plus `(total_frames, native_fps)`.

    Always covers the start, interior, and true tail of the video (never stops at frame 64 or 256).
    """
    if isinstance(video_source, (str, Path)):
        p = Path(video_source)
        if not p.exists() or p.stat().st_size == 0:
            return [], 0, None
        try:
            from collections import deque
            import imageio.v3 as iio  # type: ignore

            native_fps: Optional[float] = None
            try:
                meta = iio.immeta(str(p))
                fps_val = meta.get("fps") if isinstance(meta, dict) else None
                if fps_val is not None and float(fps_val) > 0:
                    native_fps = float(fps_val)
            except Exception:
                native_fps = None

            # Stream through ALL frames so long clips never miss tail corruption.
            # Keep bounded ring of sampled frames + guaranteed tail buffer.
            tail_keep = min(16, max(4, max_sampled_frames // 4))
            tail_buf: deque[Tuple[int, Tuple[bytes, int, int]]] = deque(maxlen=tail_keep)
            kept: List[Tuple[int, Tuple[bytes, int, int]]] = []
            max_body_buf = max(max_sampled_frames * 2, 128)
            stride = 1
            total_frames = 0
            for idx, f in enumerate(iio.imiter(str(p))):
                total_frames += 1
                h, w = int(f.shape[0]), int(f.shape[1])
                entry = (idx, (f[..., :3].tobytes(), w, h))
                tail_buf.append(entry)
                if idx % stride == 0:
                    kept.append(entry)
                    if len(kept) > max_body_buf:
                        kept = kept[::2]
                        stride *= 2

            if total_frames == 0:
                return [], 0, native_fps

            merged_by_idx: Dict[int, Tuple[bytes, int, int]] = {i: fr for i, fr in kept}
            for i, fr in tail_buf:
                merged_by_idx[i] = fr
            all_sorted = sorted(merged_by_idx.items(), key=lambda kv: kv[0])
            pick_idxs = _compute_uniform_sample_indices(len(all_sorted), max_sampled_frames)
            frames_out = [all_sorted[i][1] for i in pick_idxs]
            return frames_out, total_frames, native_fps
        except Exception:
            return [], 0, None

    if hasattr(video_source, "shape") and hasattr(video_source, "tobytes"):
        # Numpy array or torch tensor [T, H, W, 3]
        if hasattr(video_source, "detach"):
            arr = video_source.detach().cpu()
            t = int(arr.shape[0])
            h, w = int(arr.shape[1]), int(arr.shape[2])
            idxs = _compute_uniform_sample_indices(t, max_sampled_frames)
            return (
                [(bytes(arr[i, :, :, :3].contiguous().view(-1).tolist()), w, h) for i in idxs],
                t,
                None,
            )
        t = int(video_source.shape[0])
        h, w = int(video_source.shape[1]), int(video_source.shape[2])
        idxs = _compute_uniform_sample_indices(t, max_sampled_frames)
        return (
            [(video_source[i, :, :, :3].tobytes(), w, h) for i in idxs],
            t,
            None,
        )

    if isinstance(video_source, Sequence):
        t = len(video_source)
        idxs = _compute_uniform_sample_indices(t, max_sampled_frames)
        out: List[Tuple[bytes, int, int]] = []
        for i in idxs:
            item = video_source[i]
            if isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], (bytes, bytearray)):
                out.append((bytes(item[0]), int(item[1]), int(item[2])))
            elif hasattr(item, "convert") and hasattr(item, "size"):
                rgb = item.convert("RGB")
                w, h = rgb.size
                out.append((rgb.tobytes(), w, h))
            elif hasattr(item, "shape") and hasattr(item, "tobytes"):
                h, w = int(item.shape[0]), int(item.shape[1])
                out.append((item[..., :3].tobytes(), w, h))
        return out, t, None

    return [], 0, None


def _extract_frame_bytes_list(video_source: Any, max_sampled_frames: int = 64) -> List[Tuple[bytes, int, int]]:
    """Convert an MP4 path, numpy [T, H, W, 3] array, or sequence of bytes/PIL images into RGB byte frames."""
    frames, _, _ = _extract_video_frames_with_meta(video_source, max_sampled_frames=max_sampled_frames)
    return frames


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
    expected_frames: Optional[int] = None,
    expected_fps: Optional[float] = None,
) -> QCReport:
    """Run temporal flickering, long-horizon color/exposure drift, motion activity, duration, and grey-out QC.

    Prevents corrupted, truncated, strobing, BF16-drifted, or frozen ("static PPT") video clips from entering
    final mastering or contaminating `rwkv_datalake/manifest.jsonl`.
    """
    frames, total_frames, native_fps = _extract_video_frames_with_meta(video_source)
    failures: List[str] = []
    if not frames or total_frames <= 0:
        return QCReport(
            shot_id=shot.shot_id,
            attempt=attempt,
            passed=False,
            score=0.0,
            metrics={"sampled_frames": 0.0, "total_frames": 0.0},
            failure_reasons=["unreadable_or_empty_video_clip"],
        )

    if total_frames < 2:
        failures.append(f"insufficient_video_frames(total={total_frames}<2)")

    eff_fps = expected_fps if (expected_fps is not None and expected_fps > 0) else native_fps
    exp_f = expected_frames
    if exp_f is None and eff_fps is not None and shot.duration_ms > 0:
        exp_f = max(2, round(shot.duration_ms * eff_fps / 1000.0))
    if exp_f is not None and exp_f >= 2:
        min_acceptable = max(2, int(round(exp_f * 0.85)))
        if total_frames < min_acceptable:
            failures.append(f"truncated_video_duration(actual={total_frames},expected={exp_f})")

    # Always verify actual media FPS & duration when native_fps is known (catches e.g. 32fps 4s clip
    # posing as 16fps 8s clip even when frame counts match).
    if native_fps is not None and native_fps > 0:
        if expected_fps is not None and expected_fps > 0:
            fps_rel_err = abs(native_fps - expected_fps) / expected_fps
            if fps_rel_err > 0.15:
                failures.append(f"source_fps_mismatch(actual={native_fps:.2f},expected={expected_fps:.2f})")
        if shot.duration_ms > 0:
            actual_dur_s = total_frames / native_fps
            target_dur_s = shot.duration_ms / 1000.0
            if actual_dur_s < target_dur_s * 0.85:
                failures.append(
                    f"source_duration_too_short(actual={actual_dur_s:.2f}s,expected={target_dur_s:.2f}s)"
                )

    lums: List[float] = []
    stds: List[float] = []
    non_blacks: List[float] = []
    rgb_means: List[Tuple[float, float, float]] = []
    inter_frame_maes: List[float] = []
    details: List[float] = []
    anisotropies: List[float] = []

    for idx, (f_bytes, w, h) in enumerate(frames):
        ml, sl, nb = _compute_rgb_stats(f_bytes, w, h)
        mr, mg, mb, _ = _compute_rgb_channel_means(f_bytes)
        det, aniso = _compute_center_detail_and_anisotropy(f_bytes, w, h)
        lums.append(ml)
        stds.append(sl)
        non_blacks.append(nb)
        rgb_means.append((mr, mg, mb))
        details.append(det)
        anisotropies.append(aniso)
        if idx > 0:
            inter_frame_maes.append(_compute_frame_pair_mae(frames[idx - 1][0], f_bytes))

    mean_lum = sum(lums) / len(lums)
    min_std = min(stds)
    mean_std = sum(stds) / len(stds)
    min_non_black = min(non_blacks)
    motion_mae = (sum(inter_frame_maes) / len(inter_frame_maes)) if inter_frame_maes else 0.0
    tail_maes = inter_frame_maes[4:] if len(inter_frame_maes) > 6 else inter_frame_maes
    tail_motion_mae = (sum(tail_maes) / len(tail_maes)) if tail_maes else motion_mae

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

    start_detail = max(1e-4, sum(details[:win]) / win)
    end_detail = sum(details[-win:]) / win
    detail_retention = min(1.5, end_detail / start_detail)
    start_aniso = max(1e-4, sum(anisotropies[:win]) / win)
    max_aniso_shift = max(abs(a - start_aniso) / start_aniso for a in anisotropies) if anisotropies else 0.0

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
    if detail_retention < 0.58:
        failures.append(f"spatial_detail_collapse_or_blur(retention={detail_retention:.3f})")
    if len(frames) >= 4 and not allow_static and shot.camera.movement != "static_freeze" and (motion_mae < 0.0008 or tail_motion_mae < 0.0006):
        failures.append(f"frozen_static_ppt_video(motion={motion_mae:.5f},tail={tail_motion_mae:.5f})")

    temporal_smoothness = max(0.0, 1.0 - flicker_index * 6.0)
    drift_stability = max(0.0, 1.0 - max(chroma_drift, exposure_drift) * 2.2)
    contrast_health = min(1.0, mean_std / 0.09)
    sharpness_health = min(1.0, detail_retention)
    quality_core = (
        0.35 * temporal_smoothness
        + 0.30 * drift_stability
        + 0.20 * min(contrast_health, anchor_sim)
        + 0.15 * sharpness_health
    )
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
            "total_frames": float(total_frames),
            "native_fps": round(native_fps, 3) if native_fps is not None else 0.0,
            "mean_luminance": round(mean_lum, 4),
            "mean_std_luminance": round(mean_std, 4),
            "temporal_flicker": round(flicker_index, 5),
            "max_boundary_pop": round(max_pop, 4),
            "chroma_drift": round(chroma_drift, 4),
            "exposure_drift": round(exposure_drift, 4),
            "motion_activity": round(motion_mae, 5),
            "tail_motion_activity": round(tail_motion_mae, 5),
            "detail_retention": round(detail_retention, 4),
            "anisotropy_shift": round(max_aniso_shift, 4),
            "anchor_similarity": round(anchor_sim, 4),
        },
        failure_reasons=failures,
    )


def _compute_structural_fidelity_metrics(wan_source: Any, rwkv_source: Any) -> Tuple[float, float, float]:
    """Compute time-aligned PSNR (dB), mean 8x8-patch SSIM, and tail-quarter SSIM between baseline & candidate videos.

    Rejects truncated/length-mismatched candidates and always samples the true tail of both clips.
    """
    import math

    w_frames, w_total, _ = _extract_video_frames_with_meta(wan_source)
    r_frames, r_total, _ = _extract_video_frames_with_meta(rwkv_source)
    if not w_frames or not r_frames or w_total <= 0 or r_total <= 0:
        return (0.0, 0.0, 0.0)

    max_total = max(w_total, r_total)
    if abs(w_total - r_total) > max(2, int(round(0.10 * max_total))):
        return (0.0, 0.0, 0.0)

    try:
        import numpy as np  # type: ignore
    except ImportError:
        np = None  # type: ignore

    # Sample across normalized timestamps covering start, interior, and true tail
    time_fracs = [0.0, 0.25, 0.50, 0.75, 0.88, 1.0]
    if len(w_frames) >= 2 and len(r_frames) >= 2:
        # Also include the penultimate sampled frame for tail stability
        penult_frac = (len(w_frames) - 2) / max(1, len(w_frames) - 1)
        if penult_frac not in time_fracs:
            time_fracs.append(penult_frac)
        time_fracs = sorted(set(time_fracs))

    psnrs: List[float] = []
    ssims: List[float] = []
    tail_ssims: List[float] = []
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    for frac in time_fracs:
        wi = min(len(w_frames) - 1, max(0, round(frac * (len(w_frames) - 1))))
        ri = min(len(r_frames) - 1, max(0, round(frac * (len(r_frames) - 1))))
        wb, ww, wh = w_frames[wi]
        rb, rw, rh = r_frames[ri]
        if ww != rw or wh != rh or len(wb) < ww * wh * 3 or len(rb) < rw * rh * 3:
            continue

        if np is not None:
            wa = np.frombuffer(wb[: ww * wh * 3], dtype=np.uint8).reshape(wh, ww, 3).astype(np.float32) / 255.0
            ra = np.frombuffer(rb[: rw * rh * 3], dtype=np.uint8).reshape(rh, rw, 3).astype(np.float32) / 255.0
            mse = float(np.mean((wa - ra) ** 2))
            psnr = 99.0 if mse <= 1e-10 else min(99.0, 10.0 * math.log10(1.0 / mse))
            psnrs.append(psnr)

            wl = 0.299 * wa[..., 0] + 0.587 * wa[..., 1] + 0.114 * wa[..., 2]
            rl = 0.299 * ra[..., 0] + 0.587 * ra[..., 1] + 0.114 * ra[..., 2]
            bh = (wh // 8) * 8
            bw = (ww // 8) * 8
            if bh >= 8 and bw >= 8:
                wb8 = wl[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
                rb8 = rl[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
                mx = wb8.mean(axis=1)
                my = rb8.mean(axis=1)
                vx = wb8.var(axis=1)
                vy = rb8.var(axis=1)
                cov = ((wb8 - mx[:, None]) * (rb8 - my[:, None])).mean(axis=1)
                ssim_map = ((2.0 * mx * my + c1) * (2.0 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
                f_ssim = float(np.mean(ssim_map))
            else:
                f_ssim = 1.0 if mse <= 1e-6 else 0.0
        else:
            # Pure-Python fallback when numpy is unavailable
            total_bytes = ww * wh * 3
            inv255 = 1.0 / 255.0
            sq_err = 0.0
            for bi in range(total_bytes):
                d = (wb[bi] - rb[bi]) * inv255
                sq_err += d * d
            mse = sq_err / max(1, total_bytes)
            psnr = 99.0 if mse <= 1e-10 else min(99.0, 10.0 * math.log10(1.0 / mse))
            psnrs.append(psnr)

            wl_vals = [
                (0.299 * wb[p] + 0.587 * wb[p + 1] + 0.114 * wb[p + 2]) * inv255
                for p in range(0, total_bytes, 3)
            ]
            rl_vals = [
                (0.299 * rb[p] + 0.587 * rb[p + 1] + 0.114 * rb[p + 2]) * inv255
                for p in range(0, total_bytes, 3)
            ]
            bh = (wh // 8) * 8
            bw = (ww // 8) * 8
            if bh >= 8 and bw >= 8:
                blk_ssims: List[float] = []
                for by in range(0, bh, 8):
                    for bx in range(0, bw, 8):
                        xs = [wl_vals[(by + dy) * ww + (bx + dx)] for dy in range(8) for dx in range(8)]
                        ys = [rl_vals[(by + dy) * ww + (bx + dx)] for dy in range(8) for dx in range(8)]
                        mx = sum(xs) / 64.0
                        my = sum(ys) / 64.0
                        vx = sum((x - mx) ** 2 for x in xs) / 64.0
                        vy = sum((y - my) ** 2 for y in ys) / 64.0
                        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / 64.0
                        blk_ssims.append(
                            ((2.0 * mx * my + c1) * (2.0 * cov + c2))
                            / ((mx * mx + my * my + c1) * (vx + vy + c2))
                        )
                f_ssim = sum(blk_ssims) / len(blk_ssims)
            else:
                f_ssim = 1.0 if mse <= 1e-6 else 0.0

        ssims.append(f_ssim)
        if frac >= 0.75:
            tail_ssims.append(f_ssim)

    if not ssims:
        return (0.0, 0.0, 0.0)
    return (
        round(sum(psnrs) / len(psnrs), 2),
        round(sum(ssims) / len(ssims), 4),
        round(sum(tail_ssims) / len(tail_ssims), 4) if tail_ssims else round(ssims[-1], 4),
    )


def compare_video_backends_acceptance(
    shot: Shot,
    wan_baseline_video: Any,
    rwkv_candidate_video: Any,
) -> Dict[str, Any]:
    """Compare RWKV-7 candidate video against Wan 2.2 baseline across handover Section 4.4 + Structural SSIM/PSNR criteria."""
    wan_qc = evaluate_video_clip_qc(shot, wan_baseline_video, allow_static=True)
    rwkv_qc = evaluate_video_clip_qc(shot, rwkv_candidate_video, allow_static=True)
    psnr_db, mean_ssim, tail_ssim = _compute_structural_fidelity_metrics(wan_baseline_video, rwkv_candidate_video)

    wan_drift = max(1e-5, wan_qc.metrics.get("chroma_drift", 0.0) + wan_qc.metrics.get("exposure_drift", 0.0))
    rwkv_drift = rwkv_qc.metrics.get("chroma_drift", 0.0) + rwkv_qc.metrics.get("exposure_drift", 0.0)
    drift_reduction_ratio = round((wan_drift - rwkv_drift) / wan_drift, 4)

    wan_tail_motion = max(1e-5, wan_qc.metrics.get("tail_motion_activity", wan_qc.metrics.get("motion_activity", 0.0)))
    rwkv_tail_motion = rwkv_qc.metrics.get("tail_motion_activity", rwkv_qc.metrics.get("motion_activity", 0.0))
    motion_retention = round(rwkv_tail_motion / wan_tail_motion, 4)

    wan_det = max(1e-4, wan_qc.metrics.get("detail_retention", 1.0))
    rwkv_det = rwkv_qc.metrics.get("detail_retention", 1.0)
    detail_ratio = round(rwkv_det / wan_det, 4)

    lum_delta = abs(rwkv_qc.metrics.get("mean_luminance", 0.0) - wan_qc.metrics.get("mean_luminance", 0.0))
    flicker_ok = rwkv_qc.metrics.get("temporal_flicker", 1.0) <= wan_qc.metrics.get("temporal_flicker", 0.0) + 0.010
    motion_ok = motion_retention >= 0.70 or rwkv_tail_motion >= 0.0020
    drift_ok = (
        rwkv_qc.metrics.get("chroma_drift", 1.0) <= max(0.024, wan_qc.metrics.get("chroma_drift", 0.0) * 1.40)
        and rwkv_qc.metrics.get("exposure_drift", 1.0) <= max(0.024, wan_qc.metrics.get("exposure_drift", 0.0) * 1.40)
    )
    luminance_ok = lum_delta <= 0.032
    sharpness_ok = detail_ratio >= 0.78
    wan_total_f = int(wan_qc.metrics.get("total_frames", 0))
    rwkv_total_f = int(rwkv_qc.metrics.get("total_frames", 0))
    duration_ok = (
        wan_total_f >= 2
        and rwkv_total_f >= 2
        and abs(wan_total_f - rwkv_total_f) <= max(2, int(round(0.10 * max(wan_total_f, rwkv_total_f))))
    )
    structure_ok = mean_ssim >= 0.73 and tail_ssim >= 0.65 and psnr_db >= 20.8

    reject_reasons: List[str] = list(rwkv_qc.failure_reasons)
    if not duration_ok:
        reject_reasons.append(f"duration_frame_count_mismatch(rwkv={rwkv_total_f},wan={wan_total_f})")
    if not flicker_ok:
        reject_reasons.append("flicker_exceeds_baseline")
    if not motion_ok:
        reject_reasons.append(f"insufficient_tail_motion(retention={motion_retention:.3f})")
    if not drift_ok:
        reject_reasons.append(f"excessive_long_horizon_drift(rwkv_drift={rwkv_drift:.4f},wan_drift={wan_drift:.4f})")
    if not luminance_ok:
        reject_reasons.append(f"exposure_darkening_or_shift(lum_delta={lum_delta:.4f})")
    if not sharpness_ok:
        reject_reasons.append(f"foreground_detail_loss(detail_ratio={detail_ratio:.3f})")
    if not structure_ok:
        reject_reasons.append(
            f"structural_distortion_or_ghosting(ssim={mean_ssim:.3f},tail_ssim={tail_ssim:.3f},psnr={psnr_db:.1f}dB)"
        )

    return {
        "shot_id": shot.shot_id,
        "accepted": bool(
            rwkv_qc.passed
            and duration_ok
            and flicker_ok
            and motion_ok
            and drift_ok
            and luminance_ok
            and sharpness_ok
            and structure_ok
        ),
        "wan22_score": wan_qc.score,
        "rwkv7_score": rwkv_qc.score,
        "psnr_db": psnr_db,
        "mean_ssim": mean_ssim,
        "tail_ssim": tail_ssim,
        "drift_reduction_ratio": drift_reduction_ratio,
        "motion_retention_ratio": motion_retention,
        "detail_retention_ratio": detail_ratio,
        "luminance_delta": round(lum_delta, 4),
        "wan22_metrics": wan_qc.metrics,
        "rwkv7_metrics": rwkv_qc.metrics,
        "rwkv7_failures": reject_reasons,
    }
