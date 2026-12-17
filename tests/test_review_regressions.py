"""Follow-up review regression tests covering all 9 issues from cinema-pipeline-修改复审.md."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn

from assets.bootstrap import bootstrap_global_assets
from ingestion.zero_track import compile_zero_to_storyboard
from models.rwkv_video.config import FusionMode, KernelBackend, RWKVVideoConfig
from models.rwkv_video.wan_surgery import (
    fuse_rwkv7_into_wan_transformer,
    inspect_checkpoint_layer_indices,
    load_fused_rwkv_weights,
    save_fused_rwkv_weights,
)
from qc_and_post.lut_and_ffmpeg import master_project_video
from qc_and_post.media_probe import MediaProbeResult, probe_media_file
from qc_and_post.qc import QCReport, evaluate_video_clip_qc
from schemas.storyboard import RenderStage
from schemas.world_bible import create_default_demo_world_bible
from training.dataset_builder import build_wan22_video_dataset, export_rwkv_datalake_manifest
from workers.gpu_runtime import (
    _checkpoint_fingerprint,
    _plan_flux_plates,
    render_storyboard_4gpu,
)
from workers.scheduler import RenderJobResult, StageRunSummary


class _ToyAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.heads = num_heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Dropout(0.0)])

    def forward(self, hidden_states, **_kw):
        return self.to_out[0](0.25 * (self.to_q(hidden_states) + self.to_k(hidden_states) + self.to_v(hidden_states)))


class _ToyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn1 = _ToyAttn(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x):
        return x + self.ffn(x + self.attn1(x))


class _ToyWan(nn.Module):
    def __init__(self, dim: int = 64, num_layers: int = 2) -> None:
        super().__init__()
        self.patch_embedding = nn.Conv3d(4, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.blocks = nn.ModuleList([_ToyBlock(dim) for _ in range(num_layers)])
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, hidden_states, timestep=None, **_kw):
        h = self.patch_embedding(hidden_states)
        b, c, t, hh, ww = h.shape
        x = h.permute(0, 2, 3, 4, 1).reshape(b, t * hh * ww, c)
        for blk in self.blocks:
            x = blk(x)
        return self.proj_out(x)


class FollowUpReviewRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_review_"))
        self.world = create_default_demo_world_bible()
        self.reg, self.brief = self.world.compile_to_assets_and_brief(
            assets_dir=self.tmp / "assets",
            project_id="review_test",
            title="Review Test",
        )
        self.sb = compile_zero_to_storyboard(
            brief=self.brief,
            registry=self.reg,
            project_dir=self.tmp / "proj",
            style_asset_id="style_review_test",
        )

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # R1: Full -> edit B -> only-shots C -> full re-renders BOTH B and C
    # ------------------------------------------------------------------
    def test_r1_partial_rerender_after_editing_B_invalidates_C_on_next_full_run(self) -> None:
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:3]
        sb.shots[0].chain_from_prev = False
        sb.shots[1].chain_from_prev = False
        sb.shots[2].chain_from_prev = True
        proj_dir = self.tmp / "r1_proj"
        stage_dir = proj_dir / "final"
        stage_dir.mkdir(parents=True, exist_ok=True)

        rendered_runs: list[list[str]] = []

        class _FakeProc:
            def __init__(self, target, args):
                self.args = args
                self.exitcode = 0

            def start(self):
                shot_shards = self.args[1]
                out_q = self.args[-1]
                rendered_runs.append([sd["shot_id"] for sd in shot_shards])
                results = []
                for sd in shot_shards:
                    mp4 = stage_dir / f"{sd['shot_id']}.mp4"
                    mp4.write_bytes(f"video:{sd['shot_id']}:{sd['_expected_render_hash']}".encode("utf-8"))
                    qc_passed = not bool(sd.get("_stale_predecessor", False))
                    results.append(
                        {
                            "shot_id": sd["shot_id"],
                            "stage": "final",
                            "logical_device_id": 0,
                            "model_id": "wan22:test",
                            "effective_precision": "bf16",
                            "cache_hit": False,
                            "attempts": 1,
                            "qc_report": QCReport(shot_id=sd["shot_id"], passed=qc_passed, score=0.95).model_dump(
                                mode="json"
                            ),
                            "needs_human_review": not qc_passed,
                            "artifact_path": str(mp4),
                            "render_hash": sd["_expected_render_hash"],
                            "keyframe_hash": sd["_expected_keyframe_hash"],
                            "elapsed_ms": 5,
                            "video_prompt": sd["prompt"],
                        }
                    )
                out_q.put({"gpu_id": 0, "video_frames": 30, "results": results})

            def is_alive(self):
                return False

            def join(self, timeout=None):
                pass

        class _FakeCtx:
            def Queue(self):
                import queue

                return queue.Queue()

            def Barrier(self, n):
                import threading

                return threading.Barrier(n)

            def Process(self, target, args):
                return _FakeProc(target, args)

        def _fake_probe(path, is_video=True, **_kw):
            p = Path(path)
            if not p.exists():
                return MediaProbeResult(status="missing", path=str(p), file_size=0, file_fingerprint="")
            st = p.stat()
            return MediaProbeResult(
                status="ok",
                path=str(p),
                file_size=st.st_size,
                file_fingerprint=f"{st.st_size}:{st.st_mtime_ns}",
                fps=16.0,
                width=1280,
                height=720,
                frame_count=33,
                duration_sec=33 / 16.0,
            )

        with (
            mock.patch("workers.gpu_runtime.mp.get_context", return_value=_FakeCtx()),
            mock.patch("workers.gpu_runtime.probe_media_file", side_effect=_fake_probe),
            mock.patch("workers.gpu_runtime._is_media_artifact_readable", return_value=True),
        ):
            # 1) Full run: renders A, B, C
            s1, _ = render_storyboard_4gpu(sb, None, proj_dir, RenderStage.FINAL, num_gpus=1)
            self.assertEqual(rendered_runs[-1], [sb.shots[0].shot_id, sb.shots[1].shot_id, sb.shots[2].shot_id])
            self.assertEqual(s1.needs_human_review_count, 0)

            # 2) Modify B, run --only-shots C
            sb.shots[1].prompt += ", blizzard"
            s2, _ = render_storyboard_4gpu(
                sb, None, proj_dir, RenderStage.FINAL, only_shot_ids={sb.shots[2].shot_id}, num_gpus=1
            )
            self.assertEqual(rendered_runs[-1], [sb.shots[2].shot_id])
            by_id2 = {r.shot_id: r for r in s2.results}
            # B is stale (not re-rendered) -> MUST be marked needs_human_review
            self.assertTrue(by_id2[sb.shots[1].shot_id].needs_human_review)
            # C chained from stale B -> MUST ALSO be marked needs_human_review
            self.assertTrue(by_id2[sb.shots[2].shot_id].needs_human_review)

            # 3) Next full run: BOTH B and C MUST re-render (C was bound to OLD B's hash!)
            s3, _ = render_storyboard_4gpu(sb, None, proj_dir, RenderStage.FINAL, num_gpus=1)
            self.assertEqual(rendered_runs[-1], [sb.shots[1].shot_id, sb.shots[2].shot_id])
            self.assertEqual(s3.needs_human_review_count, 0)

    # ------------------------------------------------------------------
    # R2: Truncated 128-byte MP4 & deleted MP4 rejected by probe & both exporters
    # ------------------------------------------------------------------
    def test_r2_truncated_128b_mp4_and_missing_file_rejected(self) -> None:
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:2]
        trunc_mp4 = self.tmp / "trunc.mp4"
        trunc_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 112)
        missing_mp4 = self.tmp / "deleted.mp4"

        self.assertFalse(probe_media_file(trunc_mp4, is_video=True).is_valid)
        self.assertEqual(probe_media_file(missing_mp4, is_video=True).status, "missing")

        summary = StageRunSummary(
            project_id=sb.project_meta.project_id,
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
                    shot_id=sb.shots[0].shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="wan22",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=sb.shots[0].shot_id, passed=True, score=0.95),
                    needs_human_review=False,
                    artifact_path=str(trunc_mp4),
                    render_hash="h0",
                    elapsed_ms=10,
                ),
                RenderJobResult(
                    shot_id=sb.shots[1].shot_id,
                    stage="final",
                    logical_device_id=0,
                    model_id="wan22",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=sb.shots[1].shot_id, passed=True, score=0.95),
                    needs_human_review=False,
                    artifact_path=str(missing_mp4),
                    render_hash="h1",
                    elapsed_ms=10,
                ),
            ],
        )

        wan_jsonl = build_wan22_video_dataset(
            sb, [str(trunc_mp4), str(missing_mp4)], self.tmp / "wan_r2", run_summary=summary, require_existing=True
        )
        self.assertEqual(wan_jsonl.read_text(encoding="utf-8").strip(), "")

        rwkv_manifest = export_rwkv_datalake_manifest(sb, summary, self.tmp / "rwkv_r2", verify_media=True)
        self.assertEqual(rwkv_manifest.read_text(encoding="utf-8").strip(), "")

    # ------------------------------------------------------------------
    # R4: Full-finetune -> freeze backbone -> re-save preserves backbone weights
    # ------------------------------------------------------------------
    def test_r4_freeze_continuation_preserves_previously_finetuned_backbone_weights(self) -> None:
        torch.manual_seed(42)
        base_sd = _ToyWan(dim=64, num_layers=2).state_dict()
        cfg = RWKVVideoConfig(fusion_mode=FusionMode.PURE_RWKV, kernel_backend=KernelBackend.AUTO, use_progressive_bridge=False)

        # Stage A: full finetune (shift proj_out.bias by +1.0)
        m1 = _ToyWan(dim=64, num_layers=2)
        m1.load_state_dict(base_sd)
        m1, _, _ = fuse_rwkv7_into_wan_transformer(m1, config=cfg, freeze_non_rwkv=False)
        with torch.no_grad():
            m1.proj_out.bias.add_(1.0)
        x = torch.randn(1, 4, 2, 4, 4)
        t = torch.tensor([500.0])
        m1.eval()
        with torch.no_grad():
            ref_out = m1(x, timestep=t)

        ckpt1 = self.tmp / "ckpt_full"
        save_fused_rwkv_weights(m1, cfg, ckpt1, include_all_trainable=True)

        # Stage B: resume with FROZEN backbone, then re-save with include_all_trainable=False
        m2 = _ToyWan(dim=64, num_layers=2)
        m2.load_state_dict(base_sd)
        m2, _, _ = fuse_rwkv7_into_wan_transformer(m2, config=cfg, freeze_non_rwkv=True)
        load_fused_rwkv_weights(m2, ckpt1, strict=True)
        ckpt2 = self.tmp / "ckpt_frozen_cont"
        save_fused_rwkv_weights(m2, cfg, ckpt2, include_all_trainable=False)

        # Stage C: reload ckpt2 onto fresh base model -> must STILL match ref_out!
        m3 = _ToyWan(dim=64, num_layers=2)
        m3.load_state_dict(base_sd)
        m3, _, _ = fuse_rwkv7_into_wan_transformer(m3, config=cfg, freeze_non_rwkv=True)
        load_fused_rwkv_weights(m3, ckpt2, strict=True)
        m3.eval()
        with torch.no_grad():
            out3 = m3(x, timestep=t)
        self.assertLess((ref_out - out3).abs().max().item(), 1e-6)

    # ------------------------------------------------------------------
    # R5: 32fps 128-frame (4s) clip fails QC for 8s (16fps, 128-frame) shot
    # ------------------------------------------------------------------
    def test_r5_qc_rejects_fps_and_duration_mismatch_even_when_frame_count_matches(self) -> None:
        shot = self.sb.shots[0].model_copy(update={"duration_ms": 8000, "end_ms": self.sb.shots[0].start_ms + 8000})
        # Simulate 128 frames at 32fps (4.0s actual duration vs 8.0s expected)
        buf = bytes([((i * 13) % 200) + 30 for i in range(16 * 16 * 3)])
        frames = [(buf, 16, 16) for _ in range(16)]
        with mock.patch("qc_and_post.qc._extract_video_frames_with_meta", return_value=(frames, 128, 32.0)):
            rep = evaluate_video_clip_qc(
                shot,
                "fake.mp4",
                allow_static=True,
                expected_frames=128,
                expected_fps=16.0,
            )
        self.assertFalse(rep.passed)
        reasons = " ".join(rep.failure_reasons)
        self.assertIn("source_fps_mismatch", reasons)
        self.assertIn("source_duration_too_short", reasons)

    # ------------------------------------------------------------------
    # R6: FLUX plates NOT registered before generation; config digest tracked
    # ------------------------------------------------------------------
    def test_r6_flux_plate_meta_not_written_during_planning_and_config_digest_tracked(self) -> None:
        stage_dir = self.tmp / "r6_plates"
        stage_dir.mkdir(parents=True, exist_ok=True)
        st1, _, _, _ = _plan_flux_plates(self.sb, self.sb.shots[:2], stage_dir, image_model_id="flux-v1")
        self.assertGreater(len(st1), 0)
        # Planning must NOT write flux_plates_meta.json before generation completes
        self.assertFalse((stage_dir / "flux_plates_meta.json").exists())
        # Even if old plate file exists on disk, re-planning after crash still returns the task!
        Path(st1[0]["out_path"]).write_bytes(b"\x89PNG\r\n\x1a\nold")
        st2, _, _, _ = _plan_flux_plates(self.sb, self.sb.shots[:2], stage_dir, image_model_id="flux-v1")
        self.assertEqual(len(st2), len(st1))

        # Checkpoint fingerprint tracks rwkv_fusion_config.json changes
        ckpt_dir = self.tmp / "r6_ckpt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "rwkv_video_fusion.pt").write_bytes(b"weights")
        (ckpt_dir / "rwkv_fusion_config.json").write_text('{"state_pass_scale": 0.5}', encoding="utf-8")
        fp1 = _checkpoint_fingerprint(str(ckpt_dir))
        (ckpt_dir / "rwkv_fusion_config.json").write_text('{"state_pass_scale": 0.8}', encoding="utf-8")
        fp2 = _checkpoint_fingerprint(str(ckpt_dir))
        self.assertNotEqual(fp1, fp2)

    # ------------------------------------------------------------------
    # R7: Hybrid full-finetune does NOT misclassify plain Attention as RWKV;
    #     dual-expert strict=True fails when transformer_2 missing
    # ------------------------------------------------------------------
    def test_r7_hybrid_attention_not_counted_as_rwkv_and_dual_strict_raises(self) -> None:
        torch.manual_seed(77)
        cfg_h = RWKVVideoConfig(
            fusion_mode=FusionMode.HYBRID_1_1, kernel_backend=KernelBackend.AUTO, use_progressive_bridge=False
        )
        m_h = _ToyWan(dim=64, num_layers=2)
        m_h, _, _ = fuse_rwkv7_into_wan_transformer(m_h, config=cfg_h, freeze_non_rwkv=False)
        ckpt_h = self.tmp / "ckpt_hybrid"
        save_fused_rwkv_weights(m_h, cfg_h, ckpt_h, include_all_trainable=True)

        # Only layer 0 is RWKV; layer 1 is plain Attention
        self.assertEqual(inspect_checkpoint_layer_indices(ckpt_h), [0])

        # Loading into pure RWKV (layers 0 & 1) reports loaded_rwkv_layers=[0] and missing_layers=[1]
        cfg_p = RWKVVideoConfig(
            fusion_mode=FusionMode.PURE_RWKV, kernel_backend=KernelBackend.AUTO, use_progressive_bridge=False
        )
        m_p = _ToyWan(dim=64, num_layers=2)
        m_p, _, _ = fuse_rwkv7_into_wan_transformer(m_p, config=cfg_p, freeze_non_rwkv=True)
        rep = load_fused_rwkv_weights(m_p, ckpt_h, strict=False)
        self.assertEqual(rep["loaded_rwkv_layers"], [0])
        self.assertEqual(rep["missing_layers"], [1])

        # Dual-expert strict=True MUST raise ValueError when transformer_2 is missing
        m_p2 = _ToyWan(dim=64, num_layers=2)
        m_p2, _, _ = fuse_rwkv7_into_wan_transformer(m_p2, config=cfg_p, freeze_non_rwkv=True)
        with self.assertRaises(ValueError):
            load_fused_rwkv_weights(m_p, ckpt_h, strict=True, transformer_2=m_p2)

    # ------------------------------------------------------------------
    # R8: Duration budget stays accurate across 10s, 22s, 23s, 60s, 120s
    # ------------------------------------------------------------------
    def test_r8_zero_track_duration_budget_bounded_for_short_and_long_targets(self) -> None:
        for target_sec in (10, 22, 23, 60, 120):
            brief_t = self.brief.model_copy(update={"target_duration_sec": target_sec})
            sb_t = compile_zero_to_storyboard(
                brief_t, self.reg, self.tmp / f"dur_{target_sec}", style_asset_id="style_review_test"
            )
            actual_sec = sb_t.audio_timeline.total_duration_ms / 1000.0
            self.assertGreaterEqual(actual_sec, target_sec * 0.75, f"target={target_sec}s too short: {actual_sec}s")
            self.assertLessEqual(actual_sec, target_sec * 1.25, f"target={target_sec}s too long: {actual_sec}s")

    # ------------------------------------------------------------------
    # R9: Missing FFmpeg with execute_ffmpeg=True & raise_on_failure=True raises
    # ------------------------------------------------------------------
    def test_r9_missing_ffmpeg_strict_mode_raises(self) -> None:
        sb = self.sb.model_copy(deep=True)
        sb.shots = sb.shots[:1]
        sb.audio_timeline.total_duration_ms = sb.shots[0].end_ms
        sb.audio_timeline.dialogue_cues = []
        sb.audio_timeline.bgm_cues = []
        art = self.tmp / "s0.png"
        art.write_bytes(b"\x89PNG\r\n\x1a\nstub")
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
                    model_id="img",
                    effective_precision="bf16",
                    cache_hit=False,
                    attempts=1,
                    qc_report=QCReport(shot_id=sb.shots[0].shot_id, passed=True, score=0.95),
                    needs_human_review=False,
                    artifact_path=str(art),
                    render_hash="h",
                    elapsed_ms=5,
                )
            ],
        )
        with mock.patch("qc_and_post.lut_and_ffmpeg.resolve_ffmpeg_executable", return_value=None):
            with self.assertRaises(RuntimeError):
                master_project_video(
                    sb, summary, self.tmp / "proj_r9", stage=RenderStage.FINAL, execute_ffmpeg=True, raise_on_failure=True
                )


if __name__ == "__main__":
    unittest.main()
