"""Comprehensive unit & live C++ Protobuf/SHM integration test suite."""

from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assets.bootstrap import bootstrap_global_assets
from ingestion.manga_track import MangaPanelSpec, compile_manga_to_storyboard
from ingestion.script_track import compile_script_to_storyboard, parse_markdown_script
from ingestion.zero_track import CreativeBrief, compile_zero_to_storyboard
from qc_and_post.lut_and_ffmpeg import master_project_video, validate_cube_lut
from qc_and_post.qc import QCReport
from schemas.storyboard import BackendProfile, PrecisionMode, RenderStage, ShotType, Storyboard
from schemas.world_bible import WorldBible, create_chronolith_world_bible, create_default_demo_world_bible
from training.dataset_builder import (
    build_character_lora_dataset,
    build_wan22_video_dataset,
    export_rwkv_datalake_manifest,
)
from workers.ipc_client import EngineIpcClient, EngineProcessManager, read_shm_bytes
from workers.model_loader import detect_image_pipeline_kind, detect_wan_native_fps
from workers.pb_wire import BackendKind, PrecisionKind
from workers.router import route_shot
from workers.scheduler import RenderJobResult, StageRunSummary, render_storyboard_stage

SERVER_BIN = ROOT_DIR / "engine" / "build" / "cinema_engine_server"


class CinemaPipelineTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_test_"))
        self.assets_dir = self.tmp / "assets"
        self.registry = bootstrap_global_assets(self.assets_dir)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_three_tracks_and_schema_invariants(self) -> None:
        # Track 1: Manga
        manga_sb = compile_manga_to_storyboard(
            project_id="t_manga",
            title="Manga Test",
            panels=[
                MangaPanelSpec(
                    page=1,
                    panel_index=1,
                    scene_asset_id="scene_neon_rooftop",
                    visual_summary="Wide rain shot",
                    shot_type=ShotType.ANIME_KEY,
                    actor_ids=["char_akira"],
                ),
                MangaPanelSpec(
                    page=1,
                    panel_index=2,
                    scene_asset_id="scene_neon_rooftop",
                    visual_summary="Akira speaks",
                    shot_type=ShotType.DIALOGUE,
                    speaker_character_id="char_akira",
                    dialogue_bubble="测试对白锁定。",
                ),
            ],
            registry=self.registry,
            project_dir=self.tmp / "p_manga",
        )
        self.assertEqual(manga_sb.project_meta.source_track.value, "manga_to_anime")
        self.assertTrue(Path(manga_sb.audio_timeline.dialogue_cues[0].wav_path).exists())

        # Track 2: Script
        beats = parse_markdown_script(
            "[SCENE: scene_shrine_alley]\n[ACTION] Blade clash.\nchar_ren(cold): 来吧。\n",
            default_scene_asset_id="scene_shrine_alley",
        )
        script_sb = compile_script_to_storyboard(
            project_id="t_script",
            title="Script Test",
            beats_spec=beats,
            registry=self.registry,
            project_dir=self.tmp / "p_script",
        )
        self.assertEqual(script_sb.project_meta.source_track.value, "script_to_cinema")

        # Track 3: Zero-to-Video (also test auto-registration of new char/scene)
        zero_sb = compile_zero_to_storyboard(
            brief=CreativeBrief(
                project_id="t_zero",
                title="Zero Test",
                idea="Cyber exorcists duel in neon rain",
                protagonist_id="char_new_hero",
                primary_scene_id="scene_new_tower",
            ),
            registry=self.registry,
            project_dir=self.tmp / "p_zero",
        )
        self.assertIn("char_new_hero", zero_sb.asset_registry.characters)
        self.assertIn("scene_new_tower", zero_sb.asset_registry.scenes)
        shot_types = {s.shot_type for s in zero_sb.shots}
        self.assertEqual(
            shot_types,
            {ShotType.ANIME_KEY, ShotType.DIALOGUE, ShotType.ACTION, ShotType.TRANSITION},
        )

        # Invariant rejection: broken frame_count & missing character
        bad_dict = zero_sb.model_dump(mode="python")
        bad_dict["shots"][0]["frame_count"] = 9999
        with self.assertRaises(ValidationError):
            Storyboard.model_validate(bad_dict)

        bad_asset = zero_sb.model_dump(mode="python")
        bad_asset["shots"][0]["scene_asset_id"] = "scene_does_not_exist"
        with self.assertRaises(ValidationError):
            Storyboard.model_validate(bad_asset)

    def test_cpp_ipc_rocm_8gcd_bf16_lock_and_shm(self) -> None:
        sock = self.tmp / "rocm.sock"
        with EngineProcessManager(SERVER_BIN, sock, topology="rocm_mi250_8gcd_bf16"):
            with EngineIpcClient(sock) as client:
                info = client.get_cluster_info()
                self.assertEqual(info.backend, BackendKind.ROCM)
                self.assertTrue(info.full_precision_bf16_locked)
                self.assertEqual(len(info.devices), 8)
                self.assertEqual(info.devices[7].physical_gpu_id, 3)
                self.assertEqual(info.devices[7].gcd_index, 1)

                # ROCm MI250 strictly rejects FP8
                with self.assertRaises(RuntimeError):
                    client.load_model(0, "anime-cel-dit-14b", precision=PrecisionKind.FP8)

                m1 = client.load_model(0, "anime-cel-dit-14b", ["lora_akira"], PrecisionKind.BF16)
                self.assertFalse(m1.cache_hit)
                m2 = client.load_model(0, "anime-cel-dit-14b", ["lora_akira"], PrecisionKind.BF16)
                self.assertTrue(m2.cache_hit)

                # Live render + POSIX SHM zero-copy readback
                r = client.render_shot(
                    logical_device_id=3,
                    shot_id="s_shm_test",
                    shot_type="action",
                    stage="final",
                    model_id="anime-action-dit-14b",
                    lora_ids=[],
                    prompt="anime sword clash",
                    negative_prompt="blurry",
                    width=1920,
                    height=1080,
                    frame_count=48,
                    fps=24,
                    seed=777,
                    steps=36,
                    cfg_scale=6.0,
                    precision=PrecisionKind.BF16,
                    output_dir=str(self.tmp / "out_shm"),
                )
                self.assertTrue(r.ok)
                self.assertIsNotNone(r.keyframe_shm)
                shm_bytes = read_shm_bytes(r.keyframe_shm)
                self.assertEqual(len(shm_bytes), r.keyframe_shm.byte_length)
                self.assertTrue(Path(r.output_artifact_path).exists())

    def test_cuda_pro6000_4x_topology_and_router(self) -> None:
        sock = self.tmp / "cuda.sock"
        with EngineProcessManager(SERVER_BIN, sock, topology="cuda_pro6000_4x"):
            with EngineIpcClient(sock) as client:
                info = client.get_cluster_info()
                self.assertEqual(info.backend, BackendKind.CUDA)
                self.assertFalse(info.full_precision_bf16_locked)
                self.assertEqual(len(info.devices), 4)
                self.assertEqual(info.devices[0].total_vram_mb, 98304)

        sb = compile_zero_to_storyboard(
            brief=CreativeBrief(project_id="t_route", title="Route", idea="Cyber duel"),
            registry=self.registry,
            project_dir=self.tmp / "p_route",
            backend_profile=BackendProfile.CUDA_PRO6000_4X,
        )
        sb.shots[0].render_policy.precision = PrecisionMode.FP8
        dec_rocm = route_shot(sb.shots[0], sb.project_meta, RenderStage.FINAL, BackendKind.ROCM, True)
        self.assertEqual(dec_rocm.precision, PrecisionKind.BF16)
        dec_cuda = route_shot(sb.shots[0], sb.project_meta, RenderStage.FINAL, BackendKind.CUDA, False)
        self.assertEqual(dec_cuda.precision, PrecisionKind.FP8)

    def test_scheduler_caching_single_shot_rerender_and_qc_retry(self) -> None:
        proj_dir = self.tmp / "p_sched"
        sb = compile_zero_to_storyboard(
            brief=CreativeBrief(project_id="t_sched", title="Sched", idea="Cyber duel on rooftop"),
            registry=self.registry,
            project_dir=proj_dir,
        )
        sock = self.tmp / "sched.sock"
        with EngineProcessManager(SERVER_BIN, sock, topology="rocm_mi250_8gcd_bf16"):
            # First run renders all 6 shots across logical GPUs
            s1 = render_storyboard_stage(sb, sock, proj_dir, RenderStage.ANIMATIC)
            self.assertEqual(s1.logical_gpu_count, 8)
            self.assertEqual(s1.rendered_count, len(sb.shots))
            self.assertEqual(s1.cache_hits, 0)

            # Second run with no changes hits cache for 100% of shots
            s2 = render_storyboard_stage(sb, sock, proj_dir, RenderStage.ANIMATIC)
            self.assertEqual(s2.cache_hits, len(sb.shots))
            self.assertEqual(s2.rendered_count, 0)

            # Modify 1 shot prompt => only 1 shot re-renders!
            sb.shots[2].prompt += ", intense rim glow"
            s3 = render_storyboard_stage(sb, sock, proj_dir, RenderStage.ANIMATIC)
            self.assertEqual(s3.cache_hits, len(sb.shots) - 1)
            self.assertEqual(s3.rendered_count, 1)

            # Test QC retry loop: fail first 2 attempts of shot 0, pass on attempt 3; exhaust shot 1
            sb.shots[0].render_policy.max_retries = 3
            sb.shots[1].render_policy.max_retries = 1

            def injected_qc(shot, rgb_bytes, w, h, attempt) -> QCReport:
                if shot.shot_id == sb.shots[0].shot_id and attempt < 3:
                    return QCReport(
                        shot_id=shot.shot_id,
                        attempt=attempt,
                        passed=False,
                        score=0.41,
                        failure_reasons=["injected_face_drift"],
                    )
                if shot.shot_id == sb.shots[1].shot_id:
                    return QCReport(
                        shot_id=shot.shot_id,
                        attempt=attempt,
                        passed=False,
                        score=0.35,
                        failure_reasons=["injected_persistent_distortion"],
                    )
                return QCReport(shot_id=shot.shot_id, attempt=attempt, passed=True, score=0.92)

            s4 = render_storyboard_stage(sb, sock, proj_dir, RenderStage.FINAL, qc_hook=injected_qc)
            by_id = {r.shot_id: r for r in s4.results}
            self.assertEqual(by_id[sb.shots[0].shot_id].attempts, 3)
            self.assertFalse(by_id[sb.shots[0].shot_id].needs_human_review)
            self.assertEqual(by_id[sb.shots[1].shot_id].attempts, 2)
            self.assertTrue(by_id[sb.shots[1].shot_id].needs_human_review)
            self.assertEqual(s4.needs_human_review_count, 1)

        # Verify LUT + SRT + FFmpeg mastering script generation
        lut_file = Path(self.registry.styles["style_anime_cel_v1"].lut_path)
        self.assertTrue(validate_cube_lut(lut_file))
        manifest = master_project_video(sb, s4, proj_dir, stage=RenderStage.FINAL, execute_ffmpeg=False)
        self.assertTrue(Path(manifest.subtitles_srt_path).exists())
        self.assertTrue(Path(manifest.master_script_path).exists())
        self.assertIn("lut3d=", Path(manifest.master_script_path).read_text(encoding="utf-8"))
        self.assertIn("loudnorm=", Path(manifest.master_script_path).read_text(encoding="utf-8"))

    def test_world_bible_and_training_datasets(self) -> None:
        world = create_default_demo_world_bible()
        reg, brief = world.compile_to_assets_and_brief(
            assets_dir=self.tmp / "wb_assets",
            project_id="wb_demo",
            title="WB Demo",
        )
        sb = compile_zero_to_storyboard(
            brief=brief,
            registry=reg,
            project_dir=self.tmp / "wb_proj",
            style_asset_id="style_wb_demo",
        )
        ds = build_character_lora_dataset(world.characters[0], world, self.tmp / "wb_ds")
        self.assertEqual(len(ds.samples), 16)
        self.assertTrue((self.tmp / "wb_ds" / "metadata.jsonl").exists())
        wan_jsonl = build_wan22_video_dataset(
            sb,
            [self.tmp / f"{s.shot_id}.mp4" for s in sb.shots],
            self.tmp / "wb_wan_ds",
        )
        self.assertTrue(wan_jsonl.exists())

    def test_chronolith_world_script_and_rwkv_datalake(self) -> None:
        import json

        world_json = ROOT_DIR / "projects" / "chronolith" / "world" / "world_bible.json"
        self.assertTrue(world_json.exists())
        world = WorldBible.model_validate_json(world_json.read_text(encoding="utf-8"))
        reg, _ = world.compile_to_assets_and_brief(
            assets_dir=self.tmp / "ch_assets",
            project_id="chronolith/ep01",
            title="热茶与白灰",
        )
        style = reg.styles["style_chronolith_ep01"]
        self.assertTrue(style.lut_path.endswith("chronolith_35mm_fma.cube"))
        self.assertTrue(validate_cube_lut(Path(style.lut_path)))
        self.assertIn("bgm_chronolith_winter", reg.audio)
        self.assertTrue(Path(reg.audio["bgm_chronolith_winter"].path).exists())

        act01_path = ROOT_DIR / "projects" / "chronolith" / "ep01" / "scripts" / "act01.md"
        act01_beats = parse_markdown_script(
            act01_path.read_text(encoding="utf-8"),
            default_scene_asset_id=world.scenes[0].scene_id,
        )
        self.assertEqual(len(act01_beats), 16)
        act01_sb = compile_script_to_storyboard(
            project_id="chronolith/ep01",
            title="第一幕：风雪高架桥",
            beats_spec=act01_beats,
            registry=reg,
            project_dir=self.tmp / "ch_act01",
            style_asset_id="style_chronolith_ep01",
            backend_profile=BackendProfile.CUDA_PRO6000_4X,
            bgm_asset_id=world.worldview.bgm_preset,
        )
        self.assertEqual(act01_sb.audio_timeline.bgm_cues[0].asset_id, "bgm_chronolith_winter")
        self.assertNotIn("snow", act01_sb.shots[-1].prompt.lower())

        # Verify highlight roll-off LUT caps white output < 0.96 (zero blinding clip)
        lut_lines = [
            l.strip()
            for l in Path(style.lut_path).read_text(encoding="utf-8").splitlines()
            if l.strip() and not l.startswith(("#", "TITLE", "LUT_", "DOMAIN_"))
        ]
        white_rgb = [float(x) for x in lut_lines[-1].split()]
        self.assertTrue(all(v < 0.96 for v in white_rgb), f"LUT clipped white: {white_rgb}")

        # Verify flagship model detectors + 5-shot decoupled dining script + nested project_id mastering
        self.assertEqual(detect_image_pipeline_kind("black-forest-labs/FLUX.1-Kontext-dev"), "flux_kontext")
        self.assertEqual(detect_image_pipeline_kind("cagliostrolab/animagine-xl-4.0"), "sdxl")
        self.assertEqual(detect_wan_native_fps("Wan-AI/Wan2.2-I2V-A14B-Diffusers"), 16)
        self.assertEqual(detect_wan_native_fps("Wan-AI/Wan2.2-TI2V-5B-Diffusers"), 24)

        flagship_path = ROOT_DIR / "projects" / "chronolith" / "ep01" / "scripts" / "dining_scene.md"
        f_beats = parse_markdown_script(
            flagship_path.read_text(encoding="utf-8"),
            default_scene_asset_id="scene_train_dining",
        )
        self.assertEqual(len(f_beats), 5)
        self.assertTrue(all(b.motion_prompt for b in f_beats))
        f_sb = compile_script_to_storyboard(
            project_id="chronolith/ep01",
            title="餐车热茶旗舰",
            beats_spec=f_beats,
            registry=reg,
            project_dir=self.tmp / "f_proj",
            style_asset_id="style_chronolith_ep01",
            backend_profile=BackendProfile.CUDA_PRO6000_4X,
            bgm_asset_id=world.worldview.bgm_preset,
        )
        self.assertEqual(len(f_sb.shots), 5)
        self.assertTrue(all(s.motion_prompt for s in f_sb.shots))
        self.assertTrue(f_sb.shots[1].prompt.startswith("solo,"))
        self.assertNotIn("snow", f_sb.shots[0].prompt.lower())

        f_sum = StageRunSummary(
            project_id="chronolith/ep01",
            stage="final",
            backend="cuda",
            logical_gpu_count=4,
            full_precision_bf16_locked=False,
            total_shots=len(f_sb.shots),
            cache_hits=0,
            rendered_count=len(f_sb.shots),
            needs_human_review_count=0,
            results=[
                RenderJobResult(
                    shot_id=s.shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=s.shot_id, attempt=1, passed=True, score=0.92),
                    needs_human_review=False,
                    artifact_path=str(self.tmp / "f_proj" / "final" / f"{s.shot_id}.mp4"),
                    render_hash=s.content_hash(stage_override=RenderStage.FINAL),
                    elapsed_ms=100,
                )
                for s in f_sb.shots
            ],
        )
        f_post = master_project_video(f_sb, f_sum, self.tmp / "f_proj", stage=RenderStage.FINAL, execute_ffmpeg=False)
        self.assertTrue(f_post.output_video_path.endswith("post/chronolith_ep01_final.mp4"))
        master_sh = Path(f_post.master_script_path).read_text(encoding="utf-8")
        self.assertNotIn("-stream_loop -1 -t", master_sh)
        for vid in f_post.shot_clips:
            self.assertIn(f"  -i {Path(vid).resolve()}", master_sh)
        self.assertIn("tpad=stop_mode=clone", master_sh)
        self.assertNotIn("fps=12,fps=24", master_sh)
        self.assertIn("-crf 14", master_sh)

        ds = build_character_lora_dataset(world.characters[0], world, self.tmp / "ch_ds")
        self.assertEqual(len(ds.samples), 16)
        for sample in ds.samples:
            cap_low = sample.caption.lower()
            self.assertNotIn("cyberpunk", cap_low)
            self.assertNotIn("neon", cap_low)
            self.assertIn("solo", cap_low)

        manifest = export_rwkv_datalake_manifest(f_sb, f_sum, self.tmp / "rwkv_datalake")
        self.assertTrue(manifest.exists())
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertEqual(len(rows), 5)
        self.assertTrue(all(r["ready_for_rwkv_vae_encode"] is True for r in rows))


if __name__ == "__main__":
    unittest.main()
