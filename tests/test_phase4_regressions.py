"""Phase 4 regression tests: #14, #15, #16, #17, #19, #20."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assets.bootstrap import bootstrap_global_assets, write_ambient_bgm_wav
from ingestion.audio_first import PlannedBeat, build_audio_first_timeline
from ingestion.zero_track import compile_zero_to_storyboard
from qc_and_post.lut_and_ffmpeg import master_project_video, resolve_ffmpeg_executable
from qc_and_post.qc import QCReport
from schemas.assets import AssetKind, AudioAsset, StyleAsset
from schemas.storyboard import (
    AudioTimeline,
    BackendProfile,
    BgmCue,
    ProjectMeta,
    RenderStage,
    SfxCue,
    ShotSourceRef,
    ShotType,
    SourceTrack,
    Storyboard,
)
from schemas.world_bible import WorldBible, create_default_demo_world_bible
from workers.gpu_runtime import _extract_beat_action, _resolve_style_aesthetic
from workers.scheduler import RenderJobResult, StageRunSummary


class Phase4RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_phase4_"))
        self.reg = bootstrap_global_assets(self.tmp / "assets")

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # #14, #15, #16: Frame-exact trim, empty SRT guard, BGM/SFX mixing
    # ------------------------------------------------------------------
    def test_14_15_16_ffmpeg_script_uses_exact_frame_trim_skips_empty_srt_and_mixes_bgm_sfx(self) -> None:
        # Build a 2-shot silent storyboard (0 dialogue cues) with bounded BGM [500..1000] and SFX [300..400]
        sfx_wav = self.tmp / "assets" / "audio_bank" / "sfx_click.wav"
        sfx_sha = write_ambient_bgm_wav(sfx_wav, duration_ms=500)
        self.reg.audio["sfx_click"] = AudioAsset(
            id="sfx_click",
            kind=AssetKind.SFX,
            path=str(sfx_wav),
            duration_ms=500,
            mood="impact",
            sha256=sfx_sha,
        )

        beats = [
            PlannedBeat(
                shot_id="s01",
                shot_type=ShotType.ANIME_KEY,
                scene_asset_id="scene_neon_rooftop",
                prompt_core="rainy skyline",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=1),
                min_duration_ms=1000,
            ),
            PlannedBeat(
                shot_id="s02",
                shot_type=ShotType.ACTION,
                scene_asset_id="scene_neon_rooftop",
                prompt_core="spark flash",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=2),
                min_duration_ms=1000,
            ),
        ]
        timeline, shots = build_audio_first_timeline(
            beats=beats,
            registry=self.reg,
            style_asset_id="style_anime_cel_v1",
            project_audio_dir=self.tmp / "audio",
            fps=24,
            tts_provider=None,
        )
        timeline.bgm_cues = [
            BgmCue(cue_id="bgm_mid", asset_id="bgm_cyber_rain", start_ms=500, end_ms=1000, gain_db=-12.0)
        ]
        timeline.sfx_cues = [
            SfxCue(cue_id="sfx_hit", asset_id="sfx_click", start_ms=300, end_ms=400, gain_db=-3.0)
        ]
        sb = Storyboard(
            project_meta=ProjectMeta(
                project_id="p4_ffmpeg",
                title="P4 FFmpeg",
                source_track=SourceTrack.ZERO_TO_VIDEO,
                width=640,
                height=360,
                fps=24,
                style_asset_id="style_anime_cel_v1",
                lut_asset_id="style_anime_cel_v1",
                backend_profile=BackendProfile.CUDA_PRO6000_4X,
            ),
            asset_registry=self.reg,
            audio_timeline=timeline,
            shots=shots,
        )

        dummy_mp4_1 = self.tmp / "s01.mp4"
        dummy_mp4_2 = self.tmp / "s02.mp4"
        dummy_mp4_1.write_bytes(b"mp4")
        dummy_mp4_2.write_bytes(b"mp4")
        summary = StageRunSummary(
            project_id="p4_ffmpeg",
            stage="final",
            backend="cuda",
            logical_gpu_count=1,
            full_precision_bf16_locked=False,
            total_shots=2,
            cache_hits=0,
            rendered_count=2,
            needs_human_review_count=0,
            results=[
                RenderJobResult(
                    shot_id=s.shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="wan22",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=s.shot_id, passed=True, score=0.95),
                    needs_human_review=False,
                    artifact_path=str(p),
                    render_hash="h",
                    elapsed_ms=10,
                )
                for s, p in zip(shots, (dummy_mp4_1, dummy_mp4_2))
            ],
        )

        manifest = master_project_video(sb, summary, self.tmp / "proj_p4", stage=RenderStage.FINAL, execute_ffmpeg=False)
        script = Path(manifest.master_script_path).read_text(encoding="utf-8")

        # #14: fps=24 MUST appear BEFORE trim=end_frame=<frame_count> and concat resets PTS
        for s in shots:
            self.assertIn(f"fps=24,tpad=stop_mode=clone:stop_duration=2.000,trim=end_frame={s.frame_count}", script)
        self.assertIn("setpts=N/(24*TB)[vcat]", script)

        # #15: Empty SRT must NOT be loaded via subtitles filter or subtitle track
        self.assertNotIn("subtitles=", script)
        self.assertNotIn("-c:s mov_text", script)

        # #16: BGM trimmed to 0.500s and delayed by 500ms; SFX trimmed to 0.100s, delayed by 300ms, and mixed
        self.assertIn("atrim=0:0.500,asetpts=PTS-STARTPTS,volume=-12.0dB,adelay=500|500", script)
        self.assertIn("atrim=0:0.100,asetpts=PTS-STARTPTS,volume=-3.0dB,adelay=300|300", script)
        self.assertIn("amix=inputs=2:normalize=0", script)

    def test_14_15_real_ffmpeg_16fps_to_24fps_zero_frame_drift_and_silent_master(self) -> None:
        ffmpeg_bin = resolve_ffmpeg_executable()
        if not ffmpeg_bin:
            self.skipTest("FFmpeg not available in this environment")

        # Reproduce exact audit scenario: 10 silent shots of 43 frames (1792ms) + 1 shot of 48 frames (2000ms) = 478 frames
        # fed with 16fps 2-second test MP4 clips.
        src_16fps = self.tmp / "src_16fps.mp4"
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x90:rate=16:duration=2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(src_16fps),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            self.skipTest(f"FFmpeg testsrc generation failed: {proc.stderr[:200]}")

        beats = [
            PlannedBeat(
                shot_id=f"d_{i:02d}",
                shot_type=ShotType.ANIME_KEY,
                scene_asset_id="scene_neon_rooftop",
                prompt_core="frame count check",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=i + 1),
                min_duration_ms=1792 if i < 10 else 2000,
            )
            for i in range(11)
        ]
        timeline, shots = build_audio_first_timeline(
            beats=beats,
            registry=self.reg,
            style_asset_id="style_anime_cel_v1",
            project_audio_dir=self.tmp / "audio_478",
            fps=24,
            tts_provider=None,
        )
        expected_total_frames = sum(s.frame_count for s in shots)
        sb = Storyboard(
            project_meta=ProjectMeta(
                project_id="p4_drift",
                title="P4 Drift",
                source_track=SourceTrack.ZERO_TO_VIDEO,
                width=512,
                height=288,
                fps=24,
                style_asset_id="style_anime_cel_v1",
                lut_asset_id="style_anime_cel_v1",
                backend_profile=BackendProfile.CUDA_PRO6000_4X,
            ),
            asset_registry=self.reg,
            audio_timeline=timeline,
            shots=shots,
        )
        summary = StageRunSummary(
            project_id="p4_drift",
            stage="final",
            backend="cuda",
            logical_gpu_count=1,
            full_precision_bf16_locked=False,
            total_shots=len(shots),
            cache_hits=0,
            rendered_count=len(shots),
            needs_human_review_count=0,
            results=[
                RenderJobResult(
                    shot_id=s.shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="wan22",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=s.shot_id, passed=True, score=0.95),
                    needs_human_review=False,
                    artifact_path=str(src_16fps),
                    render_hash="h",
                    elapsed_ms=10,
                )
                for s in shots
            ],
        )

        # Silent project (0 dialogue cues -> empty SRT) must succeed with exact expected_total_frames!
        manifest = master_project_video(
            sb, summary, self.tmp / "proj_drift", stage=RenderStage.FINAL, execute_ffmpeg=True, raise_on_failure=True
        )
        self.assertEqual(manifest.status, "mastered_mp4")

        # Count decoded frames with ffmpeg null muxer
        cnt_proc = subprocess.run(
            [ffmpeg_bin, "-i", manifest.output_video_path, "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
            capture_output=True,
            text=True,
        )
        import re

        matches = re.findall(r"frame=\s*(\d+)", cnt_proc.stderr)
        self.assertTrue(matches, f"Could not parse frame count from ffmpeg output: {cnt_proc.stderr[-300:]}")
        actual_frames = int(matches[-1])
        self.assertEqual(actual_frames, expected_total_frames)

    # ------------------------------------------------------------------
    # #17: Storyboard contract rejects overlapping/contradictory timelines
    # ------------------------------------------------------------------
    def test_17_storyboard_rejects_overlapping_shots_bad_total_duration_and_dup_index(self) -> None:
        world = create_default_demo_world_bible()
        reg, brief = world.compile_to_assets_and_brief(self.tmp / "sb_assets", "sb17", "SB17")
        sb = compile_zero_to_storyboard(brief, reg, self.tmp / "sb_proj", style_asset_id="style_sb17")
        raw = sb.model_dump(mode="json")

        # 1. Overlapping shot 2 starting at 0ms -> must raise
        bad_overlap = sb.model_dump(mode="json")
        dur1 = bad_overlap["shots"][1]["duration_ms"]
        bad_overlap["shots"][1]["start_ms"] = 0
        bad_overlap["shots"][1]["end_ms"] = dur1
        with self.assertRaises(ValueError):
            Storyboard.model_validate(bad_overlap)

        # 2. Contradictory total_duration_ms = 1 -> must raise
        bad_total = sb.model_dump(mode="json")
        bad_total["audio_timeline"]["total_duration_ms"] = 1
        with self.assertRaises(ValueError):
            Storyboard.model_validate(bad_total)

        # 3. Duplicate shot index -> must raise
        bad_idx = sb.model_dump(mode="json")
        bad_idx["shots"][1]["index"] = bad_idx["shots"][0]["index"]
        with self.assertRaises(ValueError):
            Storyboard.model_validate(bad_idx)

        # Valid copy still passes
        Storyboard.model_validate(raw)

    # ------------------------------------------------------------------
    # #19: Style prompt_prefix resolved properly (no hardcoded 3D PBR fallback)
    # ------------------------------------------------------------------
    def test_19_resolve_style_aesthetic_reads_prompt_prefix(self) -> None:
        world = create_default_demo_world_bible()
        reg, brief = world.compile_to_assets_and_brief(self.tmp / "st_assets", "st19", "ST19")
        reg.styles["style_2d_cel"] = StyleAsset(
            id="style_2d_cel",
            name="2D Hand-Drawn Cel",
            version="1.0.0",
            sha256="a" * 64,
            lut_path=reg.styles["style_anime_cel_v1"].lut_path,
            prompt_prefix="2d hand-drawn cel animation, crisp ink outlines, ghibli gouache sky",
        )
        sb = compile_zero_to_storyboard(brief, reg, self.tmp / "st_proj", style_asset_id="style_2d_cel")
        resolved = _resolve_style_aesthetic(sb)
        self.assertIn("2d hand-drawn cel animation", resolved)
        self.assertNotIn("3D anime cutscene render", resolved)

        action = _extract_beat_action(sb.shots[0], sb)
        self.assertIn("rain streaks", action)

    # ------------------------------------------------------------------
    # #20: Zero-track honors target_duration_sec and WorldBible bgm_preset
    # ------------------------------------------------------------------
    def test_20_zero_track_honors_target_duration_and_world_bgm(self) -> None:
        world_json = ROOT_DIR / "projects" / "chronolith" / "world" / "world_bible.json"
        world = (
            WorldBible.model_validate_json(world_json.read_text(encoding="utf-8"))
            if world_json.exists()
            else create_default_demo_world_bible()
        )
        reg, brief = world.compile_to_assets_and_brief(self.tmp / "z_assets", "z20", "Z20")

        brief_short = brief.model_copy(update={"target_duration_sec": 6})
        brief_long = brief.model_copy(update={"target_duration_sec": 60})

        sb_short = compile_zero_to_storyboard(
            brief_short,
            reg,
            self.tmp / "z_short",
            style_asset_id="style_z20",
            tts_provider=None,
        )
        sb_long = compile_zero_to_storyboard(
            brief_long,
            reg,
            self.tmp / "z_long",
            style_asset_id="style_z20",
            tts_provider=None,
        )

        self.assertLess(len(sb_short.shots), len(sb_long.shots))
        self.assertLess(sb_short.audio_timeline.total_duration_ms, 12000)
        self.assertGreaterEqual(sb_long.audio_timeline.total_duration_ms, 55000)

        if world.worldview.bgm_preset:
            self.assertEqual(sb_short.audio_timeline.bgm_cues[0].asset_id, world.worldview.bgm_preset)
            self.assertEqual(sb_long.audio_timeline.bgm_cues[0].asset_id, world.worldview.bgm_preset)


if __name__ == "__main__":
    unittest.main()
