"""Unified media probing & integrity validation shared by cache, QC, mastering, and dataset exporters."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

MediaProbeStatus = Literal["ok", "missing", "empty", "decode_error", "decoder_unavailable"]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}


@dataclass(frozen=True)
class MediaProbeResult:
    """Structured result from probing a video or image artifact on disk."""

    status: MediaProbeStatus
    path: str
    file_size: int
    file_fingerprint: str
    fps: Optional[float] = None
    width: Optional[int] = None
    height: Optional[int] = None
    frame_count: Optional[int] = None
    duration_sec: Optional[float] = None
    error: Optional[str] = None

    @property
    def is_valid(self) -> bool:
        return self.status == "ok"


def compute_file_fingerprint(path: Path | str) -> str:
    """Return lightweight `size:mtime_ns` fingerprint for binding QC/cache to an exact file state."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    try:
        st = p.stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return ""


def _probe_video_with_ffprobe(path: Path, file_size: int, fp: str) -> Optional[MediaProbeResult]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return None
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=width,height,r_frame_rate,avg_frame_rate,nb_read_frames,nb_frames,duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode != 0:
            return MediaProbeResult(
                status="decode_error",
                path=str(path),
                file_size=file_size,
                file_fingerprint=fp,
                error=(proc.stderr or f"ffprobe exit {proc.returncode}")[:240],
            )
        data = json.loads(proc.stdout or "{}")
        streams = data.get("streams") or []
        if not streams:
            return MediaProbeResult(
                status="decode_error",
                path=str(path),
                file_size=file_size,
                file_fingerprint=fp,
                error="no_video_stream",
            )
        st = streams[0]
        w = int(st.get("width") or 0)
        h = int(st.get("height") or 0)
        nb_raw = st.get("nb_read_frames") or st.get("nb_frames")
        fc = int(nb_raw) if (nb_raw is not None and str(nb_raw).isdigit()) else 0
        fps: Optional[float] = None
        for rate_key in ("avg_frame_rate", "r_frame_rate"):
            rv = str(st.get(rate_key) or "")
            if "/" in rv:
                num_s, den_s = rv.split("/", 1)
                try:
                    num, den = float(num_s), float(den_s)
                    if num > 0 and den > 0:
                        fps = num / den
                        break
                except ValueError:
                    pass
        dur: Optional[float] = None
        if st.get("duration") not in (None, "N/A"):
            try:
                dur = float(st["duration"])
            except (TypeError, ValueError):
                dur = None
        if dur is None and fps and fps > 0 and fc > 0:
            dur = fc / fps
        if fc <= 0 or w <= 0 or h <= 0:
            return MediaProbeResult(
                status="decode_error",
                path=str(path),
                file_size=file_size,
                file_fingerprint=fp,
                error=f"invalid_video_geometry(frames={fc},w={w},h={h})",
            )
        return MediaProbeResult(
            status="ok",
            path=str(path),
            file_size=file_size,
            file_fingerprint=fp,
            fps=fps,
            width=w,
            height=h,
            frame_count=fc,
            duration_sec=dur,
        )
    except Exception as exc:
        return MediaProbeResult(
            status="decode_error",
            path=str(path),
            file_size=file_size,
            file_fingerprint=fp,
            error=f"{type(exc).__name__}: {exc}",
        )


def _probe_video_with_ffmpeg(path: Path, file_size: int, fp: str, ffmpeg_bin: str) -> MediaProbeResult:
    try:
        proc = subprocess.run(
            [ffmpeg_bin, "-v", "info", "-i", str(path), "-map", "0:v:0", "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            return MediaProbeResult(
                status="decode_error",
                path=str(path),
                file_size=file_size,
                file_fingerprint=fp,
                error=(proc.stderr or f"ffmpeg exit {proc.returncode}")[-240:],
            )
        stderr = proc.stderr or ""
        f_matches = re.findall(r"frame=\s*(\d+)", stderr)
        fc = int(f_matches[-1]) if f_matches else 0
        fps_m = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr)
        fps = float(fps_m.group(1)) if fps_m else None
        dim_m = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr)
        w = int(dim_m.group(1)) if dim_m else None
        h = int(dim_m.group(2)) if dim_m else None
        if fc <= 0:
            return MediaProbeResult(
                status="decode_error",
                path=str(path),
                file_size=file_size,
                file_fingerprint=fp,
                error="zero_decoded_frames",
            )
        dur = (fc / fps) if (fps and fps > 0) else None
        return MediaProbeResult(
            status="ok",
            path=str(path),
            file_size=file_size,
            file_fingerprint=fp,
            fps=fps,
            width=w,
            height=h,
            frame_count=fc,
            duration_sec=dur,
        )
    except Exception as exc:
        return MediaProbeResult(
            status="decode_error",
            path=str(path),
            file_size=file_size,
            file_fingerprint=fp,
            error=f"{type(exc).__name__}: {exc}",
        )


def probe_media_file(
    path: Path | str,
    *,
    is_video: Optional[bool] = None,
    ffmpeg_bin: Optional[str] = None,
) -> MediaProbeResult:
    """Strictly probe an on-disk video or image file.

    Distinguishes `missing`, `empty`, `decode_error`, `decoder_unavailable`, and `ok`.
    Never treats an undecodable truncated MP4 (even with an `ftyp` header) as `ok`.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        return MediaProbeResult(
            status="missing",
            path=str(p),
            file_size=0,
            file_fingerprint="",
            error="file_not_found",
        )
    try:
        st = p.stat()
    except OSError as exc:
        return MediaProbeResult(
            status="missing",
            path=str(p),
            file_size=0,
            file_fingerprint="",
            error=str(exc),
        )
    fp = f"{st.st_size}:{st.st_mtime_ns}"
    if st.st_size <= 0:
        return MediaProbeResult(
            status="empty",
            path=str(p),
            file_size=0,
            file_fingerprint=fp,
            error="zero_byte_file",
        )

    want_video = (p.suffix.lower() in VIDEO_EXTENSIONS) if is_video is None else bool(is_video)
    if not want_video:
        try:
            from PIL import Image

            with Image.open(p) as im:
                im.load()
                w, h = im.size
            if w <= 0 or h <= 0:
                return MediaProbeResult(
                    status="decode_error",
                    path=str(p),
                    file_size=st.st_size,
                    file_fingerprint=fp,
                    error="invalid_image_dimensions",
                )
            return MediaProbeResult(
                status="ok",
                path=str(p),
                file_size=st.st_size,
                file_fingerprint=fp,
                width=int(w),
                height=int(h),
                frame_count=1,
            )
        except ImportError:
            head = p.read_bytes()[:16]
            if head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"P6") or head.startswith(b"P3") or head.startswith(b"\xff\xd8\xff"):
                return MediaProbeResult(
                    status="ok",
                    path=str(p),
                    file_size=st.st_size,
                    file_fingerprint=fp,
                    frame_count=1,
                )
            return MediaProbeResult(
                status="decode_error",
                path=str(p),
                file_size=st.st_size,
                file_fingerprint=fp,
                error="unrecognized_image_header",
            )
        except Exception as exc:
            return MediaProbeResult(
                status="decode_error",
                path=str(p),
                file_size=st.st_size,
                file_fingerprint=fp,
                error=f"{type(exc).__name__}: {exc}",
            )

    # Video probing: prefer imageio.v3 -> ffprobe -> ffmpeg; never trust raw `ftyp` bytes alone.
    try:
        import imageio.v3 as iio  # type: ignore

        try:
            fps_val: Optional[float] = None
            try:
                meta = iio.immeta(str(p))
                if isinstance(meta, dict) and meta.get("fps") and float(meta["fps"]) > 0:
                    fps_val = float(meta["fps"])
            except Exception:
                fps_val = None

            fc = 0
            w = 0
            h = 0
            for frame in iio.imiter(str(p)):
                if fc == 0:
                    h, w = int(frame.shape[0]), int(frame.shape[1])
                fc += 1
            if fc <= 0 or w <= 0 or h <= 0:
                return MediaProbeResult(
                    status="decode_error",
                    path=str(p),
                    file_size=st.st_size,
                    file_fingerprint=fp,
                    error="zero_decoded_frames",
                )
            dur = (fc / fps_val) if (fps_val and fps_val > 0) else None
            return MediaProbeResult(
                status="ok",
                path=str(p),
                file_size=st.st_size,
                file_fingerprint=fp,
                fps=fps_val,
                width=w,
                height=h,
                frame_count=fc,
                duration_sec=dur,
            )
        except Exception as exc:
            return MediaProbeResult(
                status="decode_error",
                path=str(p),
                file_size=st.st_size,
                file_fingerprint=fp,
                error=f"{type(exc).__name__}: {exc}",
            )
    except ImportError:
        pass

    ffprobe_res = _probe_video_with_ffprobe(p, st.st_size, fp)
    if ffprobe_res is not None:
        return ffprobe_res

    eff_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if eff_ffmpeg:
        return _probe_video_with_ffmpeg(p, st.st_size, fp, eff_ffmpeg)

    return MediaProbeResult(
        status="decoder_unavailable",
        path=str(p),
        file_size=st.st_size,
        file_fingerprint=fp,
        error="no_video_decoder_installed",
    )
