"""Unified 3D LUT color grading, SRT subtitle generation, and FFmpeg mastering."""

from __future__ import annotations

import shlex
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

from pydantic import BaseModel, Field

from schemas.storyboard import DialogueCue, RenderStage, Storyboard

if TYPE_CHECKING:
    from workers.scheduler import StageRunSummary


class PostManifest(BaseModel):
    """Structured output record of post-production & FFmpeg mastering."""

    project_id: str
    stage: str
    status: str
    ffmpeg_available: bool
    ffmpeg_binary: str = ""
    video_encoder: str = "libx264"
    lut_path: str
    subtitles_srt_path: str
    master_script_path: str
    output_video_path: str
    total_duration_ms: int
    fps: int
    shot_clips: List[str] = Field(default_factory=list)


def resolve_ffmpeg_executable() -> Optional[str]:
    """Locate FFmpeg from PATH or imageio-ffmpeg bundled binary."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        if bundled and Path(bundled).exists():
            return bundled
    except Exception:
        pass
    return None


def _probe_ffmpeg_features(ffmpeg_bin: Optional[str]) -> tuple[bool, bool]:
    """Return (has_subtitles_filter, has_nvenc)."""
    if not ffmpeg_bin:
        return False, False
    has_sub = False
    has_nvenc = False
    try:
        f_out = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=5,
        ).stdout
        has_sub = " subtitles " in f_out or "\nsubtitles " in f_out
        # Verify NVENC actually encodes a 2-frame dummy stream on this driver
        nv_test = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=128x128:d=0.1",
                "-c:v",
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        has_nvenc = nv_test.returncode == 0
    except Exception:
        pass
    return has_sub, has_nvenc


def _ms_to_srt_timestamp(ms: int) -> str:
    hours = ms // 3_600_000
    rem = ms % 3_600_000
    minutes = rem // 60_000
    rem %= 60_000
    seconds = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{millis:03d}"


def generate_srt_subtitles(cues: List[DialogueCue], out_srt: Path) -> Path:
    """Emit UTF-8 SRT subtitles strictly aligned to Audio-First DialogueCues."""
    out_srt.parent.mkdir(parents=True, exist_ok=True)
    blocks: List[str] = []
    for idx, cue in enumerate(sorted(cues, key=lambda c: c.start_ms), start=1):
        blocks.append(
            f"{idx}\n"
            f"{_ms_to_srt_timestamp(cue.start_ms)} --> {_ms_to_srt_timestamp(cue.end_ms)}\n"
            f"{cue.text}\n"
        )
    out_srt.write_text("\n".join(blocks), encoding="utf-8")
    return out_srt


def validate_cube_lut(lut_path: Path) -> bool:
    """Verify a .cube 3D LUT header and entry count exist and are valid."""
    if not lut_path.exists():
        return False
    size = 0
    data_rows = 0
    for raw in lut_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("TITLE") or line.startswith("DOMAIN_"):
            continue
        if line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
            continue
        parts = line.split()
        if len(parts) == 3:
            data_rows += 1
    return size >= 2 and data_rows == size ** 3


def master_project_video(
    storyboard: Storyboard,
    run_summary: StageRunSummary,
    project_dir: Path | str,
    stage: RenderStage = RenderStage.FINAL,
    execute_ffmpeg: bool = True,
    allow_failed_qc: bool = False,
    raise_on_failure: bool = False,
) -> PostManifest:
    """Generate SRT subtitles, FFmpeg LUT+loudnorm mastering script, and render MP4 if FFmpeg exists.

    For `RenderStage.FINAL`, refuses to produce a production master when any shot failed QC
    unless `allow_failed_qc=True`, in which case it writes a separate `review_preview` output.
    """
    proj_root = Path(project_dir)
    post_dir = proj_root / "post"
    post_dir.mkdir(parents=True, exist_ok=True)

    result_by_id = {r.shot_id: r for r in run_summary.results}
    failed_shots = [
        s.shot_id
        for s in storyboard.shots
        if (
            s.shot_id not in result_by_id
            or not result_by_id[s.shot_id].qc_report.passed
            or result_by_id[s.shot_id].needs_human_review
        )
    ]
    if stage == RenderStage.FINAL and failed_shots and not allow_failed_qc and execute_ffmpeg:
        raise ValueError(
            f"Refusing to master FINAL video with QC-failed or unverified shots: {failed_shots}. "
            "Pass allow_failed_qc=True to export a separate review preview."
        )
    is_review_preview = bool(stage == RenderStage.FINAL and failed_shots)

    style = storyboard.asset_registry.styles[storyboard.project_meta.style_asset_id]
    lut_path = Path(style.lut_path)
    if not validate_cube_lut(lut_path):
        raise ValueError(f"Invalid or missing 3D LUT: {lut_path}")

    srt_path = post_dir / "subtitles.srt"
    generate_srt_subtitles(storyboard.audio_timeline.dialogue_cues, srt_path)

    ffmpeg_bin = resolve_ffmpeg_executable()
    has_sub_filter, has_nvenc = _probe_ffmpeg_features(ffmpeg_bin)
    vcodec = "h264_nvenc" if has_nvenc else "libx264"

    shot_artifacts: List[str] = []
    w = storyboard.project_meta.width
    h = storyboard.project_meta.height
    fps = storyboard.project_meta.fps

    # Normalize each shot artifact (still image or Wan 2.2 MP4 clip) cleanly via per-shot filtergraph
    # so mixed durations and frame rates never drift from Audio-First timeline.
    ffmpeg_inputs: List[str] = []
    shot_v_chains: List[str] = []
    shot_v_labels: List[str] = []
    input_idx = 0

    for shot in storyboard.shots:
        res = result_by_id[shot.shot_id]
        art = Path(res.artifact_path).resolve()
        shot_artifacts.append(str(art))
        dur_s = shot.duration_ms / 1000.0
        is_video = art.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"}
        if is_video:
            ffmpeg_inputs.append(f"-i {shlex.quote(str(art))}")
        else:
            ffmpeg_inputs.append(f"-loop 1 -t {dur_s + 0.500:.3f} -i {shlex.quote(str(art))}")
        lbl = f"v{input_idx}"
        if is_video:
            cadence_filter = (
                f"fps=12,fps={fps}"
                if (style.anime_cadence == "on_twos_strict" and stage == RenderStage.FINAL)
                else f"fps={fps}"
            )
            # Convert to project FPS FIRST, pad tail clone, then trim by EXACT `shot.frame_count`
            # so 16fps -> 24fps conversion never accumulates frame/ms drift across shots.
            shot_v_chains.append(
                f"[{input_idx}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
                f"{cadence_filter},tpad=stop_mode=clone:stop_duration=2.000,"
                f"trim=end_frame={shot.frame_count},setpts=PTS-STARTPTS,format=yuv420p[{lbl}]"
            )
        else:
            shot_v_chains.append(
                f"[{input_idx}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps},"
                f"trim=end_frame={shot.frame_count},setpts=PTS-STARTPTS,format=yuv420p[{lbl}]"
            )
        shot_v_labels.append(f"[{lbl}]")
        input_idx += 1

    concat_filter = (
        ";".join(shot_v_chains)
        + f";{''.join(shot_v_labels)}concat=n={len(shot_v_labels)}:v=1:a=0,setpts=N/({fps}*TB)[vcat]"
    )
    lut_spec = shlex.quote(str(lut_path.resolve()))
    has_nonempty_srt = bool(
        srt_path.exists()
        and srt_path.stat().st_size > 0
        and srt_path.read_text(encoding="utf-8").strip()
    )
    if has_sub_filter and has_nonempty_srt:
        srt_esc = str(srt_path.resolve()).replace(":", "\\:")
        video_chain = f"{concat_filter};[vcat]lut3d=file={lut_spec},subtitles={shlex.quote(srt_esc)}[vout]"
    else:
        video_chain = f"{concat_filter};[vcat]lut3d=file={lut_spec}[vout]"

    audio_filters: List[str] = []
    mix_labels: List[str] = []
    for cue in storyboard.audio_timeline.dialogue_cues:
        wav = Path(cue.wav_path).resolve()
        if wav.exists():
            ffmpeg_inputs.append(f"-i {shlex.quote(str(wav))}")
            lbl = f"d{input_idx}"
            audio_filters.append(f"[{input_idx}:a]adelay={cue.start_ms}|{cue.start_ms}[{lbl}]")
            mix_labels.append(f"[{lbl}]")
            input_idx += 1
        else:
            print(f"[WARN] Missing dialogue WAV for cue '{cue.cue_id}': {wav}")

    for bgm in storyboard.audio_timeline.bgm_cues:
        asset = storyboard.asset_registry.audio.get(bgm.asset_id)
        if asset and Path(asset.path).exists():
            ffmpeg_inputs.append(f"-stream_loop -1 -i {shlex.quote(str(Path(asset.path).resolve()))}")
            lbl = f"b{input_idx}"
            bgm_dur_s = max(0.001, (bgm.end_ms - bgm.start_ms) / 1000.0)
            delay_part = f",adelay={bgm.start_ms}|{bgm.start_ms}" if bgm.start_ms > 0 else ""
            audio_filters.append(
                f"[{input_idx}:a]atrim=0:{bgm_dur_s:.3f},asetpts=PTS-STARTPTS,"
                f"volume={bgm.gain_db}dB{delay_part}[{lbl}]"
            )
            mix_labels.append(f"[{lbl}]")
            input_idx += 1
        else:
            print(f"[WARN] Missing BGM audio file for cue '{bgm.cue_id}' (asset_id='{bgm.asset_id}')")

    for sfx in storyboard.audio_timeline.sfx_cues:
        asset = storyboard.asset_registry.audio.get(sfx.asset_id)
        if asset and Path(asset.path).exists():
            ffmpeg_inputs.append(f"-i {shlex.quote(str(Path(asset.path).resolve()))}")
            lbl = f"s{input_idx}"
            sfx_dur_s = max(0.001, (sfx.end_ms - sfx.start_ms) / 1000.0)
            delay_part = f",adelay={sfx.start_ms}|{sfx.start_ms}" if sfx.start_ms > 0 else ""
            audio_filters.append(
                f"[{input_idx}:a]atrim=0:{sfx_dur_s:.3f},asetpts=PTS-STARTPTS,"
                f"volume={sfx.gain_db}dB{delay_part}[{lbl}]"
            )
            mix_labels.append(f"[{lbl}]")
            input_idx += 1
        else:
            print(f"[WARN] Missing SFX audio file for cue '{sfx.cue_id}' (asset_id='{sfx.asset_id}')")

    sub_input_idx: Optional[int] = None
    if not has_sub_filter and has_nonempty_srt:
        ffmpeg_inputs.append(f"-i {shlex.quote(str(srt_path.resolve()))}")
        sub_input_idx = input_idx
        input_idx += 1

    if mix_labels:
        audio_chain = ";".join(audio_filters) + ";" + (
            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:normalize=0,"
            f"loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
        )
        filter_complex = f"{video_chain};{audio_chain}"
        map_args = '-map "[vout]" -map "[aout]" -c:a aac -b:a 192k'
    else:
        filter_complex = video_chain
        map_args = '-map "[vout]" -an'

    if sub_input_idx is not None:
        map_args += f" -map {sub_input_idx}:0 -c:s mov_text"

    project_slug = storyboard.project_meta.project_id.replace("/", "_")
    if is_review_preview:
        output_video = post_dir / f"{project_slug}_{stage.value}_review_preview.mp4"
    else:
        output_video = post_dir / f"{project_slug}_{stage.value}.mp4"
    script_path = post_dir / f"render_master_{stage.value}.sh"
    # Also maintain default render_master.sh alias
    alias_script = post_dir / "render_master.sh"

    enc_flags = (
        "-c:v h264_nvenc -preset p5 -cq 16 -pix_fmt yuv420p"
        if has_nvenc
        else "-c:v libx264 -pix_fmt yuv420p -crf 14 -preset medium"
    )
    ffmpeg_cmd_bin = shlex.quote(ffmpeg_bin) if ffmpeg_bin else "ffmpeg"

    cmd_lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"{ffmpeg_cmd_bin} -y \\",
        *[f"  {inp} \\" for inp in ffmpeg_inputs],
        f'  -filter_complex "{filter_complex}" \\',
        f"  {map_args} \\",
        f"  {enc_flags} \\",
        f"  {shlex.quote(str(output_video.resolve()))}",
        "",
    ]
    script_text = "\n".join(cmd_lines)
    script_path.write_text(script_text, encoding="utf-8")
    script_path.chmod(0o755)
    alias_script.write_text(script_text, encoding="utf-8")
    alias_script.chmod(0o755)

    expected_total_frames = sum(s.frame_count for s in storyboard.shots)
    status = "script_ready_ffmpeg_not_installed" if execute_ffmpeg else "script_only"
    if ffmpeg_bin and execute_ffmpeg:
        proc = subprocess.run(["bash", str(script_path)], capture_output=True, text=True)
        if proc.returncode == 0 and output_video.exists() and output_video.stat().st_size > 0:
            from qc_and_post.media_probe import probe_media_file

            out_probe = probe_media_file(output_video, is_video=True, ffmpeg_bin=ffmpeg_bin)
            if not out_probe.is_valid:
                status = f"ffmpeg_output_unreadable:{out_probe.status}:{out_probe.error or ''}"
            elif (
                out_probe.frame_count is not None
                and out_probe.frame_count != expected_total_frames
            ):
                status = (
                    f"ffmpeg_frame_count_mismatch:"
                    f"actual={out_probe.frame_count},expected={expected_total_frames}"
                )
            else:
                status = "review_preview_mp4" if is_review_preview else "mastered_mp4"
        else:
            status = f"ffmpeg_failed:{proc.returncode}:{proc.stderr[-300:]}"

    manifest = PostManifest(
        project_id=storyboard.project_meta.project_id,
        stage=stage.value,
        status=status,
        ffmpeg_available=bool(ffmpeg_bin),
        ffmpeg_binary=ffmpeg_bin or "",
        video_encoder=vcodec,
        lut_path=str(lut_path),
        subtitles_srt_path=str(srt_path),
        master_script_path=str(script_path),
        output_video_path=str(output_video),
        total_duration_ms=storyboard.audio_timeline.total_duration_ms,
        fps=fps,
        shot_clips=shot_artifacts,
    )
    (post_dir / f"post_manifest_{stage.value}.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    (post_dir / "post_manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    if execute_ffmpeg and raise_on_failure and status not in ("mastered_mp4", "review_preview_mp4"):
        raise RuntimeError(
            f"FFmpeg mastering failed for {storyboard.project_meta.project_id}: {status}"
        )
    return manifest
