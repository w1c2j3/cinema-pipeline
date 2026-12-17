"""Phase 2 regression tests: #3, #4, #5, #6, #7, #21, #22, #23."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingestion.zero_track import compile_zero_to_storyboard
from qc_and_post.lut_and_ffmpeg import master_project_video
from qc_and_post.qc import (
    QCReport,
    compare_video_backends_acceptance,
    evaluate_video_clip_qc,
)
from schemas.storyboard import RenderStage
from schemas.world_bible import create_default_demo_world_bible
from training.dataset_builder import (
    build_wan22_video_dataset,
    export_rwkv_datalake_manifest,
)
from workers.gpu_runtime import (
    _build_predecessor_map,
    _compute_gpu_render_hash,
    _group_chain_shots,
    _plan_flux_plates,
    render_storyboard_4gpu,
)
from workers.scheduler import RenderJobResult, StageRunSummary, is_better_qc_report
from workers.video_backends.base import VideoGenRequest, snap_4k_plus_1_frames
from workers.video_backends.wan22_backend import Wan22VideoBackend


def _make_textured_frame(width: int, height: int, phase: int) -> tuple[bytes, int, int]:
    """Build a deterministic non-black textured RGB frame that moves with `phase`."""
    buf = bytearray(width * height * 3)
    for y in range(height):
        for x in range(width):
            i = (y * width + x) * 3
            v = ((x * 7 + y * 5 + phase * 11) % 180) + 40
            buf[i] = v
            buf[i + 1] = ((x * 3 + y * 9 + phase * 7) % 160) + 50
            buf[i + 2] = ((x * 5 + y * 4 + phase * 13) % 170) + 45
    return (bytes(buf), width, height)


def _make_black_frame(width: int, height: int) -> tuple[bytes, int, int]:
    return (bytes(width * height * 3), width, height)


class Phase2RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_phase2_"))
        self.world = create_default_demo_world_bible()
        self.reg, self.brief = self.world.compile_to_assets_and_brief(
            assets_dir=self.tmp / "assets",
            project_id="phase2_test",
            title="Phase 2 Test",
        )
        self.sb = compile_zero_to_storyboard(
            brief=self.brief,
            registry=self.reg,
            project_dir=self.tmp / "proj",
            style_asset_id="style_phase2_test",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # #3: Chained shot predecessor binding & hash propagation
    # ------------------------------------------------------------------
    def test_03_chain_grouping_never_attaches_C_to_A_when_B_cached(self) -> None:
        # Storyboard order: A, B, C where ONLY C has chain_from_prev=True (chained to B)
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:3]
        sb.shots[0].chain_from_prev = False
        sb.shots[1].chain_from_prev = False
        sb.shots[2].chain_from_prev = True

        pred_map = _build_predecessor_map(sb)
        self.assertIsNone(pred_map[sb.shots[0].shot_id])
        self.assertIsNone(pred_map[sb.shots[1].shot_id])
        self.assertEqual(pred_map[sb.shots[2].shot_id], sb.shots[1].shot_id)

        # Simulate B hitting cache so only [A, C] remain in shots_to_render
        groups = _group_chain_shots([sb.shots[0], sb.shots[2]], pred_map)
        self.assertEqual(len(groups), 2, "C must NOT be grouped with A when B was cached")
        self.assertEqual([s.shot_id for s in groups[0]], [sb.shots[0].shot_id])
        self.assertEqual([s.shot_id for s in groups[1]], [sb.shots[2].shot_id])

        # Modifying B must change C's render hash via prev_render_hash
        h_b1 = _compute_gpu_render_hash(
            sb.shots[1], RenderStage.FINAL, "img", "vid", "wan22", None, wan_steps=24
        )
        h_c1 = _compute_gpu_render_hash(
            sb.shots[2], RenderStage.FINAL, "img", "vid", "wan22", None, wan_steps=24, prev_render_hash=h_b1
        )
        sb.shots[1].prompt += ", snowstorm"
        h_b2 = _compute_gpu_render_hash(
            sb.shots[1], RenderStage.FINAL, "img", "vid", "wan22", None, wan_steps=24
        )
        h_c2 = _compute_gpu_render_hash(
            sb.shots[2], RenderStage.FINAL, "img", "vid", "wan22", None, wan_steps=24, prev_render_hash=h_b2
        )
        self.assertNotEqual(h_b1, h_b2)
        self.assertNotEqual(h_c1, h_c2, "C's cache hash must invalidate when predecessor B changes")

    # ------------------------------------------------------------------
    # #4: Complete cache keys & --only-shots must NOT pass empty MP4s
    # ------------------------------------------------------------------
    def test_04_render_hash_tracks_steps_max_frames_init_from_config_and_lora(self) -> None:
        shot = self.sb.shots[0]
        lora_file = self.tmp / "char_lora.safetensors"
        lora_file.write_bytes(b"v1_weights")

        h_base = _compute_gpu_render_hash(
            shot,
            RenderStage.FINAL,
            "img",
            "vid",
            "wan22",
            None,
            width=1920,
            height=1080,
            wan_steps=24,
            wan_max_frames=49,
            init_from_config=False,
            lora_paths=[lora_file],
        )
        h_steps = _compute_gpu_render_hash(
            shot,
            RenderStage.FINAL,
            "img",
            "vid",
            "wan22",
            None,
            width=1920,
            height=1080,
            wan_steps=40,
            wan_max_frames=49,
            init_from_config=False,
            lora_paths=[lora_file],
        )
        h_init = _compute_gpu_render_hash(
            shot,
            RenderStage.FINAL,
            "img",
            "vid",
            "wan22",
            None,
            width=1920,
            height=1080,
            wan_steps=24,
            wan_max_frames=49,
            init_from_config=True,
            lora_paths=[lora_file],
        )
        h_portrait = _compute_gpu_render_hash(
            shot,
            RenderStage.FINAL,
            "img",
            "vid",
            "wan22",
            None,
            width=1080,
            height=1920,
            wan_steps=24,
            wan_max_frames=49,
            init_from_config=False,
            lora_paths=[lora_file],
        )
        lora_file.write_bytes(b"v2_longer_weights_updated")
        h_lora = _compute_gpu_render_hash(
            shot,
            RenderStage.FINAL,
            "img",
            "vid",
            "wan22",
            None,
            width=1920,
            height=1080,
            wan_steps=24,
            wan_max_frames=49,
            init_from_config=False,
            lora_paths=[lora_file],
        )
        self.assertEqual(len({h_base, h_steps, h_init, h_portrait, h_lora}), 5)

    def test_04_only_shots_empty_mp4_never_gets_passed_qc_or_enters_datalake(self) -> None:
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:3]
        proj_dir = self.tmp / "only_shots_proj"
        final_dir = proj_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)

        # Create 3 empty 0-byte MP4s and NO render_cache.json
        for s in sb.shots:
            (final_dir / f"{s.shot_id}.mp4").write_bytes(b"")

        # Pass only_shot_ids containing a non-existent ID so all 3 shots are skipped
        summary, _ = render_storyboard_4gpu(
            storyboard=sb,
            socket_path=None,
            project_dir=proj_dir,
            stage=RenderStage.FINAL,
            only_shot_ids={"nonexistent_shot"},
            num_gpus=1,
        )
        for res in summary.results:
            self.assertFalse(res.qc_report.passed, f"Empty MP4 for {res.shot_id} must NOT pass QC")
            self.assertTrue(res.needs_human_review)
            self.assertEqual(res.qc_report.score, 0.0)

        # Verify none of them enter RWKV datalake manifest
        manifest_path = export_rwkv_datalake_manifest(sb, summary, self.tmp / "datalake_empty")
        self.assertEqual(manifest_path.read_text(encoding="utf-8").strip(), "")

    def test_04_flux_plates_invalidate_when_model_or_style_changes(self) -> None:
        stage_dir = self.tmp / "plates_stage"
        stage_dir.mkdir(parents=True, exist_ok=True)
        st1, ct1, _, _ = _plan_flux_plates(
            self.sb, self.sb.shots[:2], stage_dir, image_model_id="flux-v1", plate_width=1280, plate_height=720
        )
        self.assertGreater(len(st1), 0)
        # Write dummy non-empty PNGs and register completed plate hashes (as parent does after generation)
        pm = {}
        for t in st1 + ct1:
            Path(t["out_path"]).write_bytes(b"\x89PNG\r\n\x1a\nstub")
            pm[t["plate_name"]] = t["plate_hash"]
        (stage_dir / "flux_plates_meta.json").write_text(json.dumps(pm), encoding="utf-8")

        # Same config -> plates should be reused (0 tasks)
        st2, ct2, _, _ = _plan_flux_plates(
            self.sb, self.sb.shots[:2], stage_dir, image_model_id="flux-v1", plate_width=1280, plate_height=720
        )
        self.assertEqual(len(st2), 0)
        self.assertEqual(len(ct2), 0)

        # Changed image_model_id -> plates MUST be invalidated and replanned
        st3, _, _, _ = _plan_flux_plates(
            self.sb, self.sb.shots[:2], stage_dir, image_model_id="flux-v2", plate_width=1280, plate_height=720
        )
        self.assertGreater(len(st3), 0)

    # ------------------------------------------------------------------
    # #5: Video QC tail corruption, truncation, and 1-frame rejection
    # ------------------------------------------------------------------
    def test_05_video_qc_catches_black_tail_truncated_clip_and_single_frame(self) -> None:
        shot = self.sb.shots[0]
        # 100-frame healthy baseline vs 100-frame candidate with last 36 frames black
        baseline = [_make_textured_frame(32, 32, i) for i in range(100)]
        black_tail = baseline[:64] + [_make_black_frame(32, 32) for _ in range(36)]

        cmp_black = compare_video_backends_acceptance(shot, baseline, black_tail)
        self.assertFalse(cmp_black["accepted"], "Black tail (frames 64..99) must be rejected")
        self.assertLess(cmp_black["tail_ssim"], 0.65)

        # Truncated 16-frame candidate vs 100-frame baseline
        truncated = baseline[:16]
        cmp_trunc = compare_video_backends_acceptance(shot, baseline, truncated)
        self.assertFalse(cmp_trunc["accepted"], "Truncated 16-frame clip must be rejected")

        # Single-frame clip must NOT pass video QC
        single_qc = evaluate_video_clip_qc(shot, [baseline[0]])
        self.assertFalse(single_qc.passed, "1-frame clip must fail video QC")

    # ------------------------------------------------------------------
    # #6: Failed QC blocked from FINAL master & Wan22 LoRA dataset
    # ------------------------------------------------------------------
    def test_06_failed_qc_blocked_from_final_master_and_wan22_dataset(self) -> None:
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:2]
        ok_mp4 = self.tmp / "s0.mp4"
        ok_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)
        fail_png = self.tmp / "s1_keyframe.png"
        fail_png.write_bytes(b"\x89PNG\r\n\x1a\nstub")

        summary = StageRunSummary(
            project_id=sb.project_meta.project_id,
            stage=RenderStage.FINAL.value,
            backend="cuda",
            logical_gpu_count=1,
            full_precision_bf16_locked=False,
            total_shots=2,
            cache_hits=0,
            rendered_count=2,
            needs_human_review_count=1,
            results=[
                RenderJobResult(
                    shot_id=sb.shots[0].shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="wan22:test",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=sb.shots[0].shot_id, passed=True, score=0.92),
                    needs_human_review=False,
                    artifact_path=str(ok_mp4),
                    render_hash="h0",
                    elapsed_ms=10,
                    source_fps=16,
                    source_width=1280,
                    source_height=720,
                    source_frame_count=33,
                    video_backend="wan22",
                ),
                RenderJobResult(
                    shot_id=sb.shots[1].shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="wan22:test",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=sb.shots[1].shot_id, passed=False, score=0.2),
                    needs_human_review=True,
                    artifact_path=str(fail_png),
                    render_hash="h1",
                    elapsed_ms=10,
                ),
            ],
        )

        # FINAL master refuses when any shot failed QC and execute_ffmpeg=True
        with self.assertRaises(ValueError):
            master_project_video(sb, summary, self.tmp / "proj_fail", stage=RenderStage.FINAL, execute_ffmpeg=True)

        # allow_failed_qc=True produces a separate review_preview filename
        preview = master_project_video(
            sb, summary, self.tmp / "proj_fail", stage=RenderStage.FINAL, execute_ffmpeg=False, allow_failed_qc=True
        )
        self.assertIn("review_preview", preview.output_video_path)

        # Wan22 dataset keeps ONLY passed MP4 shot, matched by shot_id (mock probe for unit stub)
        from qc_and_post.media_probe import MediaProbeResult

        fake_ok_probe = MediaProbeResult(
            status="ok",
            path=str(ok_mp4),
            file_size=116,
            file_fingerprint="116:1",
            fps=16.0,
            width=1280,
            height=720,
            frame_count=33,
            duration_sec=33 / 16.0,
        )
        with mock.patch("training.dataset_builder.probe_media_file", return_value=fake_ok_probe):
            wan_jsonl = build_wan22_video_dataset(
                sb,
                [r.artifact_path for r in summary.results],
                self.tmp / "wan_ds",
                run_summary=summary,
                require_existing=True,
            )
        lines = [json.loads(l) for l in wan_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(Path(lines[0]["video"]).name, "s0.mp4")
        self.assertEqual(lines[0]["fps"], 16)
        self.assertEqual(lines[0]["resolution"], "1280x720")

    # ------------------------------------------------------------------
    # #7 & #21: RWKV state tail alignment & 4k+1 ceil snapping
    # ------------------------------------------------------------------
    def test_21_snap_4k_plus_1_rounds_up_and_never_underdelivers(self) -> None:
        self.assertEqual(snap_4k_plus_1_frames(30, min_frames=25, max_frames=49), 33)
        self.assertEqual(snap_4k_plus_1_frames(48, min_frames=25, max_frames=81), 49)
        self.assertEqual(snap_4k_plus_1_frames(20, min_frames=25, max_frames=81), 25)
        self.assertEqual(snap_4k_plus_1_frames(120, min_frames=25, max_frames=81), 81)
        self.assertEqual(snap_4k_plus_1_frames(48, min_frames=17, max_frames=48), 45)

    def test_07_rwkv_extracted_state_uses_retained_tail_frames_not_discarded_future(self) -> None:
        import torch
        from workers.video_backends import rwkv_backend as rb_mod
        from workers.video_backends.base import VideoBackendConfig, VideoBackendKind

        # Pure-Python minimal numpy stub supporting concatenate & shape for frame-ID tracking
        class _FakeArr:
            def __init__(self, ids: list[int]) -> None:
                self.ids = list(ids)
                self.shape = (len(self.ids), 4, 4, 3)

            def __getitem__(self, sl):
                if isinstance(sl, slice):
                    return _FakeArr(self.ids[sl])
                return self.ids[sl]

        fake_np = types.SimpleNamespace(
            concatenate=lambda arrs, axis=0: _FakeArr([x for a in arrs for x in a.ids]),
        )
        fake_pil_img = types.SimpleNamespace(fromarray=lambda x: x)
        fake_pil = types.SimpleNamespace(Image=fake_pil_img)

        extracted_history: list[list[int]] = []

        class _FakePipe:
            def __call__(self, *, image, num_frames, **_kw):
                start_id = int(image)
                ids = list(range(start_id, start_id + num_frames))
                return types.SimpleNamespace(frames=[_FakeArr(ids)])

        class _FakeBank:
            def reset(self):
                pass

            def detach_clone(self, offload_cpu=True):
                return {"cloned": True}

            def estimated_memory_mb(self):
                return 1.0

        cfg = VideoBackendConfig(backend=VideoBackendKind.RWKV_HYBRID)
        backend = rb_mod.RWKVVideoBackend(cfg)
        backend.pipe = _FakePipe()
        backend.device = torch.device("cpu")
        backend.context_1 = types.SimpleNamespace(state_bank=_FakeBank(), read_state=False, capture_state=False)

        def _fake_extract(state_frames, _prompt):
            extracted_history.append(list(state_frames.ids))
            return True, None

        def _fake_write_mp4(arr, out_path, fps, target_frames):
            out_path.write_bytes(b"mp4")
            return len(arr.ids), arr.ids[-1]

        class _FakeGen:
            def __init__(self, device=None):
                pass

            def manual_seed(self, _s):
                return self

        req = VideoGenRequest(
            shot_id="shot_50f",
            start_image=0,
            prompt="test",
            negative_prompt="",
            width=64,
            height=64,
            target_frames=50,
            max_seg_frames=49,
            steps=4,
            guidance_scale=3.5,
            seed=42,
            out_path=self.tmp / "shot_50f.mp4",
        )

        with (
            mock.patch.dict(sys.modules, {"numpy": fake_np, "PIL": fake_pil, "PIL.Image": fake_pil_img}),
            mock.patch.object(torch, "Generator", _FakeGen),
            mock.patch.object(rb_mod, "_to_uint8_frames", side_effect=lambda x: x),
            mock.patch.object(rb_mod, "_write_mp4_clip", side_effect=_fake_write_mp4),
            mock.patch.object(backend, "_extract_clean_state", side_effect=_fake_extract),
        ):
            res = backend.generate_clip(req)

        self.assertEqual(res.num_frames, 50)
        self.assertEqual(res.last_frame, 49)
        # Final extracted state MUST end on frame 49 (frames 33..49), NOT discarded future frames 56..72!
        self.assertEqual(extracted_history[-1], list(range(33, 50)))
        self.assertTrue(res.metadata["extracted_next_state"])
        self.assertFalse(res.metadata["used_input_state"])

    # ------------------------------------------------------------------
    # #22: Retry selection prefers passed over higher-scoring failed
    # ------------------------------------------------------------------
    def test_22_is_better_qc_report_prefers_passed_over_higher_scoring_failed(self) -> None:
        failed_high = QCReport(shot_id="s1", attempt=1, passed=False, score=0.95)
        passed_lower = QCReport(shot_id="s1", attempt=2, passed=True, score=0.91)
        self.assertTrue(is_better_qc_report(passed_lower, failed_high))
        self.assertFalse(is_better_qc_report(failed_high, passed_lower))

    # ------------------------------------------------------------------
    # #23: RWKV datalake manifest separates raw source vs delivery params
    # ------------------------------------------------------------------
    def test_23_rwkv_datalake_manifest_records_raw_source_and_delivery_metadata(self) -> None:
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:1]
        mp4 = self.tmp / "raw16fps.mp4"
        mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 100)

        summary = StageRunSummary(
            project_id=sb.project_meta.project_id,
            stage="final",
            backend="cuda",
            logical_gpu_count=1,
            full_precision_bf16_locked=False,
            total_shots=1,
            cache_hits=0,
            rendered_count=1,
            needs_human_review_count=0,
            results=[
                RenderJobResult(
                    shot_id=sb.shots[0].shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="rwkv_hybrid:Wan2.2-I2V-A14B",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=sb.shots[0].shot_id, passed=True, score=0.94),
                    needs_human_review=False,
                    artifact_path=str(mp4),
                    render_hash="h_raw",
                    elapsed_ms=20,
                    source_fps=16,
                    source_width=1280,
                    source_height=720,
                    source_frame_count=33,
                    video_backend="rwkv_hybrid",
                    rwkv_checkpoint="/ckpts/rwkv_ep1",
                )
            ],
        )

        from qc_and_post.media_probe import MediaProbeResult

        fake_probe = MediaProbeResult(
            status="ok",
            path=str(mp4),
            file_size=116,
            file_fingerprint="116:1",
            fps=16.0,
            width=1280,
            height=720,
            frame_count=33,
            duration_sec=33 / 16.0,
        )
        with mock.patch("training.dataset_builder.probe_media_file", return_value=fake_probe):
            manifest_path = export_rwkv_datalake_manifest(sb, summary, self.tmp / "dl23", verify_media=True)
        rec = json.loads(manifest_path.read_text(encoding="utf-8").strip())
        # Raw source params
        self.assertEqual(rec["fps"], 16)
        self.assertEqual(rec["source_fps"], 16)
        self.assertEqual(rec["resolution"], "1280x720")
        self.assertEqual(rec["source_resolution"], "1280x720")
        self.assertEqual(rec["frame_count"], 33)
        self.assertEqual(rec["source_frame_count"], 33)
        self.assertEqual(rec["video_backend"], "rwkv_hybrid")
        self.assertEqual(rec["source_model"], "rwkv_hybrid:Wan2.2-I2V-A14B")
        self.assertEqual(rec["rwkv_checkpoint"], "/ckpts/rwkv_ep1")
        # Delivery params preserved separately
        self.assertEqual(rec["delivery_fps"], sb.project_meta.fps)
        self.assertEqual(
            rec["delivery_resolution"],
            f"{sb.project_meta.width}x{sb.project_meta.height}",
        )
        self.assertEqual(rec["delivery_frame_count"], sb.shots[0].frame_count)


if __name__ == "__main__":
    unittest.main()
