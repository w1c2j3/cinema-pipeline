"""Unit & integration tests for RWKV-7 video module fusion, WKV7 math, and pluggable backends."""

from __future__ import annotations

import importlib.util
import json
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
from ingestion.zero_track import CreativeBrief, compile_zero_to_storyboard
from models.rwkv_video.config import (
    FusionMode,
    KernelBackend,
    RWKVVideoConfig,
    SpatialScanMode,
    TemporalMode,
)
from models.rwkv_video.wkv7_ops import detect_available_wkv7_kernel, wkv7_step_python_ref
from schemas.storyboard import RenderStage
from training.encode_rwkv_latents import load_manifest_rows
from workers.pb_wire import BackendKind
from workers.router import route_shot
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    create_video_backend,
    snap_4k_plus_1_frames,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class RWKVFusionTestSuite(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_rwkv_test_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rwkv_video_config_layers_and_invariants(self) -> None:
        cfg_h31 = RWKVVideoConfig(fusion_mode=FusionMode.HYBRID_3_1)
        # 12 layers -> keep 3, 7, 11 as Attention anchors; replace 9 layers (75%)
        replaced_31 = cfg_h31.replaced_layer_indices(12)
        self.assertEqual(replaced_31, [0, 1, 2, 4, 5, 6, 8, 9, 10])
        self.assertEqual(cfg_h31.scan_orientation_for_layer(0), "row")
        self.assertEqual(cfg_h31.scan_orientation_for_layer(1), "col")

        cfg_h11 = RWKVVideoConfig(fusion_mode=FusionMode.HYBRID_1_1)
        self.assertEqual(cfg_h11.replaced_layer_indices(8), [0, 2, 4, 6])

        cfg_pure = RWKVVideoConfig(fusion_mode=FusionMode.PURE_RWKV)
        self.assertEqual(cfg_pure.replaced_layer_indices(8), list(range(8)))

        # Must reject non-fp32 state_dtype
        with self.assertRaises(ValidationError):
            RWKVVideoConfig(state_dtype="bfloat16")

        # Bidirectional temporal mode automatically disables causal state passing
        cfg_bi = RWKVVideoConfig(
            temporal_mode=TemporalMode.BIDIRECTIONAL,
            enable_temporal_state_passing=True,
        )
        self.assertFalse(cfg_bi.enable_temporal_state_passing)

        # JSON save / load roundtrip
        p = cfg_h31.save_json(self.tmp / "rwkv_fusion_config.json")
        reloaded = RWKVVideoConfig.load_json(p)
        self.assertEqual(reloaded.fusion_mode, FusionMode.HYBRID_3_1)
        self.assertEqual(reloaded.state_dtype, "float32")

    def test_wkv7_delta_rule_python_reference(self) -> None:
        # 2D head state: start from zero, write v=[2, 4] at k=[1, 0], read with r=[1, 0] -> y=[2, 4]
        s0 = [[0.0, 0.0], [0.0, 0.0]]
        y1, s1 = wkv7_step_python_ref(
            state=s0,
            r=[1.0, 0.0],
            w_decay=[0.9, 0.9],
            k=[1.0, 0.0],
            v=[2.0, 4.0],
            a=[0.0, 0.0],
            b=[0.0, 0.0],
        )
        self.assertAlmostEqual(y1[0], 2.0, places=6)
        self.assertAlmostEqual(y1[1], 4.0, places=6)

        # Step 2: decay by 0.5 with zero new write -> y=[1.0, 2.0]
        y2, s2 = wkv7_step_python_ref(
            state=s1,
            r=[1.0, 0.0],
            w_decay=[0.5, 0.5],
            k=[0.0, 0.0],
            v=[0.0, 0.0],
            a=[0.0, 0.0],
            b=[0.0, 0.0],
        )
        self.assertAlmostEqual(y2[0], 1.0, places=6)
        self.assertAlmostEqual(y2[1], 2.0, places=6)
        self.assertIn(detect_available_wkv7_kernel(), {"fla", "torch", "python_ref"})

    def test_video_backend_factory_and_state_passing_contract(self) -> None:
        self.assertEqual(snap_4k_plus_1_frames(48, 25, 81), 49)
        self.assertEqual(snap_4k_plus_1_frames(20, 25, 81), 25)
        self.assertEqual(snap_4k_plus_1_frames(120, 25, 81), 81)

        # Verify all registered backends instantiate cleanly without needing GPU at init time
        for kind in (VideoBackendKind.WAN22, VideoBackendKind.RWKV_HYBRID, VideoBackendKind.RWKV_PURE, VideoBackendKind.MOCK):
            backend = create_video_backend(VideoBackendConfig(backend=kind, model_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers"))
            self.assertEqual(backend.backend_kind, kind)
            if kind in (VideoBackendKind.RWKV_HYBRID, VideoBackendKind.RWKV_PURE, VideoBackendKind.MOCK):
                self.assertTrue(backend.supports_state_passing)
            else:
                self.assertFalse(backend.supports_state_passing)

        # Exercise MockVideoBackend multi-segment + cross-shot state passing
        mock_backend = create_video_backend(VideoBackendConfig(backend=VideoBackendKind.MOCK))
        info = mock_backend.load(device="cpu", dtype="bf16")
        self.assertTrue(info["supports_state_passing"])

        res1 = mock_backend.generate_clip(
            VideoGenRequest(
                shot_id="shot_01",
                start_image="img_01",
                prompt="camera pans slowly",
                negative_prompt="",
                width=1280,
                height=720,
                target_frames=96,
                max_seg_frames=49,
                steps=12,
                guidance_scale=3.5,
                seed=42,
                out_path=self.tmp / "shot_01.mp4",
                prev_state=None,
            )
        )
        self.assertEqual(res1.segments, 2)
        self.assertTrue(res1.used_state_passing)
        self.assertIsNotNone(res1.next_state)
        self.assertEqual(res1.next_state.chunks_processed, 2)

        # Chain shot_02 using res1.next_state
        res2 = mock_backend.generate_clip(
            VideoGenRequest(
                shot_id="shot_02",
                start_image=res1.last_frame,
                prompt="character turns toward window",
                negative_prompt="",
                width=1280,
                height=720,
                target_frames=49,
                max_seg_frames=49,
                steps=12,
                guidance_scale=3.5,
                seed=99,
                out_path=self.tmp / "shot_02.mp4",
                prev_state=res1.next_state,
            )
        )
        self.assertTrue(res2.metadata["continued_from_prev_state"])
        self.assertEqual(res2.next_state.chunks_processed, 3)

    def test_router_and_content_hash_with_rwkv_backend(self) -> None:
        reg = bootstrap_global_assets(self.tmp / "assets")
        sb = compile_zero_to_storyboard(
            brief=CreativeBrief(
                project_id="rwkv_route_test",
                title="RWKV Route",
                idea="Snow train dialogue",
                target_duration_sec=12,
            ),
            registry=reg,
            project_dir=self.tmp / "proj",
        )
        shot = sb.shots[0]
        h_wan = shot.content_hash(stage_override=RenderStage.FINAL)
        r_wan = route_shot(shot, sb.project_meta, RenderStage.FINAL, BackendKind.CUDA, bf16_locked=False)
        self.assertEqual(r_wan.video_backend, "wan22")

        shot.render_policy.video_backend = "rwkv_hybrid"
        h_rwkv = shot.content_hash(stage_override=RenderStage.FINAL)
        r_rwkv = route_shot(shot, sb.project_meta, RenderStage.FINAL, BackendKind.ROCM, bf16_locked=True)
        self.assertNotEqual(h_wan, h_rwkv)
        self.assertEqual(r_rwkv.video_backend, "rwkv_hybrid")
        self.assertEqual(r_rwkv.model_id, "rwkv7-hybrid-3to1-i2v")

    def test_manifest_loader_supports_datalake_and_wan_formats(self) -> None:
        m1 = self.tmp / "manifest.jsonl"
        m1.write_text(
            json.dumps({"shot_id": "s1", "clip_path": "/tmp/s1.mp4", "prompt": "p1", "fps": 24}) + "\n"
            + json.dumps({"video": "/tmp/s2.mp4", "prompt": "p2", "fps": 16}) + "\n",
            encoding="utf-8",
        )
        rows = load_manifest_rows(m1)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["shot_id"], "s1")
        self.assertEqual(rows[1]["shot_id"], "s2")

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local offline venv")
    def test_torch_wan_surgery_forward_backward_state_and_checkpoint(self) -> None:
        import torch
        import torch.nn as nn
        from models.rwkv_video.wan_surgery import (
            fuse_rwkv7_into_wan_transformer,
            load_fused_rwkv_weights,
            save_fused_rwkv_weights,
        )

        class _DummyWanAttn(nn.Module):
            def __init__(self, dim: int, heads: int):
                super().__init__()
                self.heads = heads
                self.to_q = nn.Linear(dim, dim, bias=False)
                self.to_k = nn.Linear(dim, dim, bias=False)
                self.to_v = nn.Linear(dim, dim, bias=False)
                self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])

            def forward(self, hidden_states, **kwargs):
                return self.to_out[0](self.to_v(hidden_states))

        class _DummyWanBlock(nn.Module):
            def __init__(self, dim: int, heads: int):
                super().__init__()
                self.attn1 = _DummyWanAttn(dim, heads)
                self.ffn = nn.Linear(dim, dim)

            def forward(self, x):
                x = x + self.attn1(x)
                return x + self.ffn(x)

        class _DummyWanTransformer(nn.Module):
            def __init__(self, dim: int = 64, heads: int = 2, depth: int = 4):
                super().__init__()
                self.patch_embedding = nn.Conv3d(4, dim, kernel_size=1)
                self.blocks = nn.ModuleList([_DummyWanBlock(dim, heads) for _ in range(depth)])

            def forward(self, lat):
                h = self.patch_embedding(lat)  # [B, D, T, H, W]
                b, d, t, hh, ww = h.shape
                seq = h.permute(0, 2, 3, 4, 1).reshape(b, t * hh * ww, d)
                for blk in self.blocks:
                    seq = blk(seq)
                return seq

        model = _DummyWanTransformer(dim=64, heads=2, depth=4)
        cfg = RWKVVideoConfig(
            fusion_mode=FusionMode.HYBRID_3_1,
            spatial_scan=SpatialScanMode.QUAD_ALTERNATING,
            temporal_mode=TemporalMode.CHUNK_CAUSAL,
            kernel_backend=KernelBackend.TORCH,
            head_dim=32,
            low_rank_decay_dim=16,
            low_rank_iclr_dim=16,
        )
        fused, bank, summary = fuse_rwkv7_into_wan_transformer(model, cfg, freeze_non_rwkv=True)
        self.assertEqual(summary.replaced_layers, [0, 1, 2])
        self.assertEqual(summary.kept_attention_layers, [3])
        self.assertEqual(summary.warm_started_layers, 3)

        # Forward + backward + FP32 state verification across 2 chunks
        x1 = torch.randn(1, 4, 3, 2, 2)
        out1 = fused(x1)
        self.assertEqual(out1.shape, (1, 12, 64))
        self.assertIn(0, bank.layer_states)
        self.assertEqual(bank.layer_states[0].dtype, torch.float32)

        loss = out1.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(fused.blocks[0].attn1.spatial_fwd.r_proj.weight.grad)
        self.assertIsNone(fused.blocks[3].attn1.to_q.weight.grad)

        # Save & reload compact delta checkpoint
        w_path, c_path = save_fused_rwkv_weights(fused, cfg, self.tmp / "ckpt")
        self.assertTrue(w_path.exists() and c_path.exists())
        rep = load_fused_rwkv_weights(fused, self.tmp / "ckpt", strict=True)
        self.assertEqual(rep["missing_keys"], [])
        self.assertEqual(rep["unexpected_keys"], [])


if __name__ == "__main__":
    unittest.main()
