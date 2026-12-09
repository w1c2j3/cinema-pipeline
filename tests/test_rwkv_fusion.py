"""Comprehensive local unit & GPU verification suite for RWKV-7 Video Fusion v2.1."""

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
from qc_and_post.qc import compare_video_backends_acceptance, evaluate_video_clip_qc
from schemas.storyboard import RenderStage
from training.encode_rwkv_latents import load_manifest_rows
from training.train_rwkv_video_fusion import resolve_expert_timestep_bounds, sample_flow_shifted_sigmas
from workers.gpu_runtime import _plan_flux_plates, select_available_gpu_ids
from workers.model_loader import inspect_wan22_pipeline_metadata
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
        replaced_31 = cfg_h31.replaced_layer_indices(12)
        self.assertEqual(replaced_31, [0, 1, 2, 4, 5, 6, 8, 9, 10])
        self.assertEqual(cfg_h31.scan_orientation_for_layer(0), "row")
        self.assertEqual(cfg_h31.scan_orientation_for_layer(1), "col")
        self.assertTrue(cfg_h31.preserve_3d_rope)
        self.assertFalse(cfg_h31.temporal_use_rope)
        self.assertTrue(cfg_h31.enable_3d_token_shift)
        self.assertTrue(cfg_h31.enable_v_first)

        cfg_h11 = RWKVVideoConfig(fusion_mode=FusionMode.HYBRID_1_1)
        self.assertEqual(cfg_h11.replaced_layer_indices(8), [0, 2, 4, 6])

        cfg_pure = RWKVVideoConfig(fusion_mode=FusionMode.PURE_RWKV)
        self.assertEqual(cfg_pure.replaced_layer_indices(8), list(range(8)))

        with self.assertRaises(ValidationError):
            RWKVVideoConfig(state_dtype="bfloat16")

        cfg_bi = RWKVVideoConfig(
            temporal_mode=TemporalMode.BIDIRECTIONAL,
            enable_temporal_state_passing=True,
        )
        self.assertFalse(cfg_bi.enable_temporal_state_passing)

        p = cfg_h31.save_json(self.tmp / "rwkv_fusion_config.json")
        reloaded = RWKVVideoConfig.load_json(p)
        self.assertEqual(reloaded.fusion_mode, FusionMode.HYBRID_3_1)
        self.assertEqual(reloaded.state_dtype, "float32")

    def test_wkv7_delta_rule_python_reference(self) -> None:
        s0 = [[0.0, 0.0], [0.0, 0.0]]
        y1, s1 = wkv7_step_python_ref(
            state=s0,
            r=[1.0, 0.0],
            w_decay=[0.9, 0.9],
            k=[1.0, 0.0],
            v=[2.0, 4.0],
            a=[0.0, 0.0],
            b=[0.0, 0.0],
            r_k=[0.5, 0.0],
        )
        self.assertAlmostEqual(y1[0], 3.0, places=6)
        self.assertAlmostEqual(y1[1], 6.0, places=6)

        y2, _ = wkv7_step_python_ref(
            state=s1,
            r=[1.0, 0.0],
            w_decay=[0.5, 0.5],
            k=[0.0, 0.0],
            v=[0.0, 0.0],
            a=[0.0, 0.0],
            b=[0.0, 0.0],
            r_k=[0.5, 0.0],
        )
        self.assertAlmostEqual(y2[0], 1.0, places=6)
        self.assertAlmostEqual(y2[1], 2.0, places=6)
        self.assertIn(detect_available_wkv7_kernel(), {"fla", "triton", "torch", "python_ref"})

    def test_video_backend_factory_and_state_passing_contract(self) -> None:
        self.assertEqual(snap_4k_plus_1_frames(48, 25, 81), 49)
        self.assertEqual(snap_4k_plus_1_frames(20, 25, 81), 25)
        self.assertEqual(snap_4k_plus_1_frames(120, 25, 81), 81)

        for kind in (
            VideoBackendKind.WAN22,
            VideoBackendKind.RWKV_HYBRID,
            VideoBackendKind.RWKV_PURE,
            VideoBackendKind.MOCK,
        ):
            backend = create_video_backend(
                VideoBackendConfig(backend=kind, model_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers")
            )
            self.assertEqual(backend.backend_kind, kind)
            if kind in (VideoBackendKind.RWKV_HYBRID, VideoBackendKind.RWKV_PURE, VideoBackendKind.MOCK):
                self.assertTrue(backend.supports_state_passing)
            else:
                self.assertFalse(backend.supports_state_passing)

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
        self.assertEqual(res1.next_state.chunks_processed, 2)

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

    def test_router_data_driven_prompts_and_temporal_video_qc(self) -> None:
        reg = bootstrap_global_assets(self.tmp / "assets")
        sb = compile_zero_to_storyboard(
            brief=CreativeBrief(
                project_id="rwkv_route_test",
                title="RWKV Route",
                idea="Cyberpunk rooftop confrontation",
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

        # Verify data-driven FLUX prompt planner contains ZERO hardcoded dining-car / teacup / ledger strings
        scene_tasks, char_tasks, _, _ = _plan_flux_plates(sb, sb.shots, self.tmp / "stage")
        all_prompts = " ".join(t["t5_prompt"] for t in scene_tasks + char_tasks).lower()
        self.assertNotIn("mahogany train dining", all_prompts)
        self.assertNotIn("porcelain teacup", all_prompts)
        self.assertNotIn("leather ledger", all_prompts)

        # Verify temporal video QC catches healthy motion vs strobing flicker vs frozen PPT
        w, h = 16, 16
        healthy_frames = []
        flicker_frames = []
        frozen_frames = []
        for t in range(8):
            healthy_bytes = bytes([min(240, max(20, 70 + ((i * 37 + t * 4) % 120))) for i in range(w * h * 3)])
            healthy_frames.append((healthy_bytes, w, h))

            lum_alt = 25 if (t % 2 == 0) else 235
            flicker_bytes = bytes([min(250, lum_alt + (i % 15)) for i in range(w * h * 3)])
            flicker_frames.append((flicker_bytes, w, h))

            frozen_bytes = bytes([60 + ((i * 37) % 120) for i in range(w * h * 3)])
            frozen_frames.append((frozen_bytes, w, h))

        qc_ok = evaluate_video_clip_qc(shot, healthy_frames)
        self.assertTrue(qc_ok.passed, msg=f"Healthy clip failed QC: {qc_ok.failure_reasons}")

        qc_flicker = evaluate_video_clip_qc(shot, flicker_frames)
        self.assertFalse(qc_flicker.passed)
        self.assertTrue(any("excessive_temporal_flicker" in r for r in qc_flicker.failure_reasons))

        qc_frozen = evaluate_video_clip_qc(shot, frozen_frames)
        self.assertFalse(qc_frozen.passed)
        self.assertTrue(any("frozen_static_ppt_video" in r for r in qc_frozen.failure_reasons))

        cmp_rep = compare_video_backends_acceptance(shot, healthy_frames, healthy_frames)
        self.assertTrue(cmp_rep["accepted"])

    def test_manifest_loader_and_moe_timestep_intervals(self) -> None:
        m1 = self.tmp / "manifest.jsonl"
        m1.write_text(
            json.dumps({"shot_id": "s1", "clip_path": "/tmp/s1.mp4", "prompt": "p1", "fps": 24})
            + "\n"
            + json.dumps({"video": "/tmp/s2.mp4", "prompt": "p2", "fps": 16})
            + "\n"
            + json.dumps({"shot_id": "s_bad", "clip_path": "/tmp/s3.mp4", "qc_passed": False})
            + "\n",
            encoding="utf-8",
        )
        rows = load_manifest_rows(m1)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["shot_id"], "s1")
        self.assertEqual(rows[1]["shot_id"], "s2")

        # Dual-expert MoE high/low noise bounds (matching Wan2.2-I2V-A14B boundary_ratio=0.90 + low-noise tail 0.005)
        self.assertEqual(resolve_expert_timestep_bounds("transformer", has_dual_moe=True, moe_boundary=0.90), (0.90, 0.9995))
        self.assertEqual(resolve_expert_timestep_bounds("transformer_2", has_dual_moe=True, moe_boundary=0.90), (0.005, 0.90))
        self.assertEqual(resolve_expert_timestep_bounds("transformer", has_dual_moe=False, moe_boundary=0.90), (0.005, 0.9995))

        # Verify lightweight JSON metadata inspector against real Wan2.2-I2V-A14B layout (zero weight loading!)
        fake_m = self.tmp / "wan2.2-i2v-a14b"
        (fake_m / "scheduler").mkdir(parents=True)
        (fake_m / "transformer_2").mkdir(parents=True)
        (fake_m / "model_index.json").write_text(
            json.dumps({"_class_name": "WanImageToVideoPipeline", "boundary_ratio": 0.9, "image_encoder": [None, None]}),
            encoding="utf-8",
        )
        (fake_m / "scheduler" / "scheduler_config.json").write_text(
            json.dumps({"flow_shift": 3.0}),
            encoding="utf-8",
        )
        meta = inspect_wan22_pipeline_metadata(str(fake_m))
        self.assertTrue(meta["has_dual_moe"])
        self.assertAlmostEqual(meta["boundary_ratio"], 0.90)
        self.assertAlmostEqual(meta["flow_shift"], 3.0)
        self.assertFalse(meta["has_image_encoder"])
        if HAS_TORCH:
            gids = select_available_gpu_ids("auto", min_free_gb=40.0)
            self.assertIsInstance(gids, list)

    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local offline venv")
    def test_torch_v2_bridge_stage2_velocity_14b_bwd_ti2v_and_moe_merge(self) -> None:
        import copy
        import types
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from models.rwkv_video.spatiotemporal_rwkv7 import _infer_grid_thw
        from models.rwkv_video.wan_surgery import (
            fuse_rwkv7_into_wan_transformer,
            get_rwkv_context,
            load_fused_rwkv_weights,
            prepare_wan_conditioning_step,
            prepare_wan_model_input,
            prune_attention_bridges,
            save_fused_rwkv_weights,
            set_bridge_alpha,
        )
        from models.rwkv_video.wkv7_ops import wkv7_forward
        from training.train_rwkv_video_fusion import compute_layer_alignment_loss

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Strict grid_thw mismatch check (must NOT silently degrade to T=1!)
        with self.assertRaises(ValueError):
            _infer_grid_thw(24, (5, 2, 2))

        # 14B-scale head_dim=128 BV-tiled backward gradient parity check
        if device.type == "cuda":
            torch.manual_seed(7)
            B14, T14, H14, N14 = 2, 9, 2, 128
            r14 = torch.randn(B14, T14, H14, N14, device=device, dtype=torch.float32, requires_grad=True)
            w14 = (-torch.rand(B14, T14, H14, N14, device=device, dtype=torch.float32) * 2.0 - 0.5).detach().requires_grad_(True)
            k14 = (torch.randn(B14, T14, H14, N14, device=device, dtype=torch.float32) * 0.2).detach().requires_grad_(True)
            v14 = torch.randn(B14, T14, H14, N14, device=device, dtype=torch.float32, requires_grad=True)
            kk14 = F.normalize(k14.detach(), dim=-1)
            a14 = (-kk14).detach().requires_grad_(True)
            b14 = (kk14 * 0.5).detach().requires_grad_(True)
            rk14 = (torch.randn(H14, N14, device=device, dtype=torch.float32) * 0.1).detach().requires_grad_(True)

            ref_args = (r14, w14, k14, v14, a14, b14, rk14)
            tri_args = tuple(x.detach().clone().requires_grad_(True) for x in ref_args)
            y_ref, _ = wkv7_forward(*ref_args[:6], r_k=ref_args[6], kernel_backend=KernelBackend.TORCH)
            y_tri, _ = wkv7_forward(*tri_args[:6], r_k=tri_args[6], kernel_backend=KernelBackend.TRITON)
            g_out = torch.randn_like(y_ref)
            (y_ref * g_out).sum().backward()
            (y_tri * g_out).sum().backward()
            self.assertLess((y_ref - y_tri).abs().max().item(), 1e-4)
            for ta, tb in zip(ref_args, tri_args):
                self.assertLess((ta.grad - tb.grad).abs().max().item(), 5e-4)

        class _DummyRMS(nn.Module):
            def __init__(self, dim: int):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x):
                return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.weight

        class _DummyWanAttn(nn.Module):
            def __init__(self, dim: int, heads: int):
                super().__init__()
                self.heads = heads
                self.to_q = nn.Linear(dim, dim, bias=False)
                self.to_k = nn.Linear(dim, dim, bias=False)
                self.to_v = nn.Linear(dim, dim, bias=False)
                self.norm_q = _DummyRMS(dim)
                self.norm_k = _DummyRMS(dim)
                self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=False)])

            def forward(self, hidden_states, rotary_emb=None, **kwargs):
                b, l, d = hidden_states.shape
                h = self.heads
                hd = d // h
                q = self.norm_q(self.to_q(hidden_states)).view(b, l, h, hd).transpose(1, 2)
                k = self.norm_k(self.to_k(hidden_states)).view(b, l, h, hd).transpose(1, 2)
                v = self.to_v(hidden_states).view(b, l, h, hd).transpose(1, 2)
                out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, l, d)
                return self.to_out[0](out)

        class _DummyWanBlock(nn.Module):
            def __init__(self, dim: int, heads: int):
                super().__init__()
                self.attn1 = _DummyWanAttn(dim, heads)
                self.ffn = nn.Linear(dim, dim)

            def forward(self, x, rotary_emb=None):
                x = x + self.attn1(x, rotary_emb=rotary_emb)
                return x + self.ffn(x)

        class _DummyWanTransformer(nn.Module):
            def __init__(self, in_ch: int = 36, dim: int = 64, heads: int = 2, depth: int = 4):
                super().__init__()
                self.config = types.SimpleNamespace(
                    in_channels=in_ch,
                    num_attention_heads=heads,
                    attention_head_dim=dim // heads,
                    patch_size=(1, 1, 1),
                )
                self.patch_embedding = nn.Conv3d(in_ch, dim, kernel_size=1)
                self.head_out = nn.Conv3d(dim, 16, kernel_size=1)
                self.blocks = nn.ModuleList([_DummyWanBlock(dim, heads) for _ in range(depth)])

            def forward(self, hidden_states, timestep=None, encoder_hidden_states=None, rotary_emb=None, **kwargs):
                del timestep, encoder_hidden_states, kwargs
                h = self.patch_embedding(hidden_states)
                b, d, t, hh, ww = h.shape
                seq = h.permute(0, 2, 3, 4, 1).reshape(b, t * hh * ww, d)
                for blk in self.blocks:
                    seq = blk(seq, rotary_emb=rotary_emb)
                vol = seq.view(b, t, hh, ww, d).permute(0, 4, 1, 2, 3)
                return (self.head_out(vol),)

        torch.manual_seed(0)
        model = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device)
        noisy = torch.randn(1, 16, 4, 2, 2, device=device)
        cond_full = torch.randn(1, 16, 4, 2, 2, device=device)
        ff = cond_full[:, :, :1]
        packed = prepare_wan_model_input(model, noisy, first_frame_latent=ff, cond_latent=cond_full)
        self.assertEqual(packed.shape, (1, 36, 4, 2, 2))
        self.assertTrue(torch.allclose(packed[:, 20:], cond_full))

        # Test TI2V-5B 16ch expand_timesteps conditioning
        ti2v_model = _DummyWanTransformer(in_ch=16, dim=64, heads=2, depth=2).to(device)
        t_in_16, t_exp, loss_t0 = prepare_wan_conditioning_step(
            ti2v_model,
            noisy_latents=noisy,
            timestep=torch.tensor([500.0], device=device),
            first_frame_latent=ff,
            expand_timesteps=True,
        )
        self.assertEqual(loss_t0, 1)
        self.assertTrue(torch.allclose(t_in_16[:, :, :1], ff))
        self.assertEqual(t_exp.shape, (1, 4 * 2 * 2))
        self.assertEqual(float(t_exp[0, :4].abs().max().item()), 0.0)
        self.assertEqual(float(t_exp[0, 4:].min().item()), 500.0)

        seq_len = 4 * 2 * 2
        angles = torch.randn(1, seq_len, 1, 16, device=device)
        rotary_complex = torch.polar(torch.ones_like(angles), angles)
        with torch.no_grad():
            wan_baseline_out = model(packed, rotary_emb=rotary_complex)[0]

        cfg = RWKVVideoConfig(
            fusion_mode=FusionMode.HYBRID_3_1,
            spatial_scan=SpatialScanMode.QUAD_ALTERNATING,
            temporal_mode=TemporalMode.CHUNK_CAUSAL,
            kernel_backend=KernelBackend.AUTO,
            use_progressive_bridge=True,
            bridge_alpha=0.0,
            head_dim=32,
            low_rank_decay_dim=16,
            low_rank_iclr_dim=16,
        )
        fused, bank, summary = fuse_rwkv7_into_wan_transformer(model, cfg, freeze_non_rwkv=True)
        ctx = get_rwkv_context(fused)
        assert ctx is not None
        self.assertEqual(summary.replaced_layers, [0, 1, 2])

        # 1) Eval at alpha=0.0 is bit-exact to Wan 2.2 baseline
        fused.eval()
        with torch.no_grad():
            alpha0_out = fused(packed, rotary_emb=rotary_complex)[0]
        self.assertLess((alpha0_out - wan_baseline_out).abs().max().item(), 1e-5)

        # 2) Stage 1 alignment convergence
        fused.train()
        ctx.capture_bridge_pairs = True
        opt = torch.optim.AdamW([p for p in fused.parameters() if p.requires_grad], lr=3e-3)
        init_loss = final_loss = None
        for step in range(12):
            fused(packed, rotary_emb=rotary_complex)
            loss = sum(
                compute_layer_alignment_loss(s_o, t_o, cosine_weight=0.25)
                for s_o, t_o in ctx.bridge_captures.values()
            ) / len(ctx.bridge_captures)
            if step == 0:
                init_loss = float(loss.item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            final_loss = float(loss.item())
        assert init_loss is not None and final_loss is not None
        self.assertLess(final_loss, init_loss * 0.65)
        ctx.capture_bridge_pairs = False

        # 3) Stage 2 gradient-safety at alpha=0.0 + Zero-DeepCopy Teacher Velocity Distillation!
        set_bridge_alpha(fused, 0.0)
        with torch.no_grad():
            ctx.force_teacher_only = True
            teacher_vel = fused(packed, rotary_emb=rotary_complex)[0]
            ctx.force_teacher_only = False
        self.assertLess((teacher_vel - wan_baseline_out).abs().max().item(), 1e-5)

        # Must NOT crash with missing grad_fn even when alpha == 0.0 during training!
        student_vel_a0 = fused(packed, rotary_emb=rotary_complex)[0]
        self.assertTrue(student_vel_a0.requires_grad)
        vel_loss = F.mse_loss(student_vel_a0, teacher_vel)
        opt.zero_grad()
        vel_loss.backward()
        opt.step()

        # 4) Bridge pruning + clean t=0 state & shift_states capture + CFG B=2 state safety
        set_bridge_alpha(fused, 1.0)
        pruned = prune_attention_bridges(fused)
        self.assertEqual(pruned, 3)

        fused.eval()
        bank.reset()
        ctx.read_state = True
        ctx.capture_state = True
        with torch.no_grad():
            fused(packed, rotary_emb=rotary_complex)
        self.assertIn(0, bank.layer_states)
        self.assertIn(0, bank.shift_states)
        saved_s0 = bank.layer_states[0].clone()

        ctx.capture_state = False
        packed_cfg = packed.repeat(2, 1, 1, 1, 1)
        with torch.no_grad():
            out_cfg = fused(packed_cfg, rotary_emb=rotary_complex)[0]
        self.assertEqual(out_cfg.shape, (2, 16, 4, 2, 2))
        self.assertEqual((bank.layer_states[0] - saved_s0).abs().max().item(), 0.0)

        # 5) Sequential Dual-Expert MoE Checkpoint Merging + Partial Single-Expert Detection
        from models.rwkv_video.wan_surgery import inspect_checkpoint_experts

        moe_dir = self.tmp / "moe_merged_ckpt"
        # Save ONLY expert 2 first (simulating GPU-2 75%-steps PoC distillation!)
        model2 = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device)
        cfg2 = RWKVVideoConfig(
            fusion_mode=FusionMode.HYBRID_3_1,
            kernel_backend=KernelBackend.AUTO,
            head_dim=32,
            low_rank_decay_dim=16,
            low_rank_iclr_dim=16,
        )
        fused2, _, _ = fuse_rwkv7_into_wan_transformer(model2, cfg2)
        save_fused_rwkv_weights(fused2, cfg2, moe_dir, expert_prefix="transformer_2", merge_existing=True)
        self.assertEqual(inspect_checkpoint_experts(moe_dir), ["transformer_2"])

        # Now merge expert 1 into the SAME directory -> both experts present!
        save_fused_rwkv_weights(fused, cfg, moe_dir, expert_prefix="transformer", merge_existing=True)
        self.assertEqual(inspect_checkpoint_experts(moe_dir), ["transformer", "transformer_2"])
        rep_full = load_fused_rwkv_weights(fused, moe_dir, strict=True, transformer_2=fused2)
        self.assertEqual(rep_full["missing_keys"], [])
        self.assertEqual(rep_full["unexpected_keys"], [])
        self.assertEqual(rep_full["warnings"], [])

        # 6) Verify flow-shifted sigma sampling strictly respects [sigma_min, sigma_max]
        sig_lo = sample_flow_shifted_sigmas(512, 0.02, 0.90, flow_shift=3.0, device=device)
        sig_hi = sample_flow_shifted_sigmas(512, 0.90, 0.995, flow_shift=3.0, device=device)
        self.assertGreaterEqual(float(sig_lo.min().item()), 0.0199)
        self.assertLessEqual(float(sig_lo.max().item()), 0.9001)
        self.assertGreaterEqual(float(sig_hi.min().item()), 0.8999)
        self.assertLessEqual(float(sig_hi.max().item()), 0.9951)

        # 7) Verify Stage 1 Immediate Layer-wise Backward produces BIT-IDENTICAL gradients to full backward!
        torch.manual_seed(123)
        m_std_base = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device)
        m_imm_base = copy.deepcopy(m_std_base)
        torch.manual_seed(456)
        f_std, _, sum_std = fuse_rwkv7_into_wan_transformer(m_std_base, cfg, freeze_non_rwkv=True)
        torch.manual_seed(456)
        m_imm, _, _ = fuse_rwkv7_into_wan_transformer(m_imm_base, cfg, freeze_non_rwkv=True)
        ctx_std = get_rwkv_context(f_std)
        ctx_imm = get_rwkv_context(m_imm)
        assert ctx_std is not None and ctx_imm is not None

        f_std.train()
        ctx_std.capture_bridge_pairs = True
        _ = f_std(packed, rotary_emb=rotary_complex)
        loss_std = sum(
            compute_layer_alignment_loss(so, to, cosine_weight=0.25)
            for so, to in ctx_std.bridge_captures.values()
        ) / len(sum_std.replaced_layers)
        loss_std.backward()

        m_imm.train()
        n_rep = len(sum_std.replaced_layers)

        def _imm_fn(_lidx, so, to):
            li = compute_layer_alignment_loss(so, to, cosine_weight=0.25)
            (li / n_rep).backward()
            return float(li.detach().item())

        ctx_imm.immediate_layer_backward_fn = _imm_fn
        with torch.no_grad():
            _ = m_imm(packed, rotary_emb=rotary_complex)
        ctx_imm.immediate_layer_backward_fn = None

        self.assertAlmostEqual(float(loss_std.item()), sum(ctx_imm.immediate_layer_losses) / n_rep, places=5)
        for (n1, p1), (n2, p2) in zip(f_std.named_parameters(), m_imm.named_parameters()):
            if p1.requires_grad:
                self.assertIsNotNone(p2.grad, msg=f"Missing grad for {n2}")
                self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-5, msg=f"Grad mismatch on {n1}")

        # 8) Verify Regional Spatial-Pooled Temporal WKV7 (e.g. 12x20 -> 6x10) + Pinned-CPU Offload +
        #    non-reentrant `torch.utils.checkpoint` backward recomputation safety!
        from torch.utils.checkpoint import checkpoint as grad_ckpt

        cfg_pool = RWKVVideoConfig(
            fusion_mode=FusionMode.HYBRID_3_1,
            kernel_backend=KernelBackend.AUTO,
            use_progressive_bridge=True,
            bridge_alpha=0.5,
            head_dim=32,
            low_rank_decay_dim=16,
            low_rank_iclr_dim=16,
            temporal_grid_max_h=4,
            temporal_grid_max_w=5,
            offload_state_to_cpu=True,
        )
        m_pool = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device)
        f_pool, bank_pool, _ = fuse_rwkv7_into_wan_transformer(m_pool, cfg_pool, freeze_non_rwkv=False)
        ctx_pool = get_rwkv_context(f_pool)
        assert ctx_pool is not None

        # High-res spatial grid (T=3, H=8, W=10) > (4, 5) triggers 4x5=20 pooled temporal cells (instead of 80!)
        big_in = torch.randn(1, 36, 3, 8, 10, device=device)
        f_pool.eval()
        ctx_pool.read_state = True
        ctx_pool.capture_state = True
        with torch.no_grad():
            _ = f_pool(big_in)
        # Verify state is bounded to 4*5 = 20 cells AND offloaded to CPU RAM (0.0 MB GPU VRAM!)
        self.assertEqual(bank_pool.layer_states[0].shape[0], 20)
        self.assertEqual(bank_pool.layer_states[0].device.type, "cpu")
        self.assertEqual(bank_pool.estimated_vram_mb(), 0.0)
        self.assertGreater(bank_pool.estimated_memory_mb(), 0.0)

        # Verify fast-path inference vs autograd path parity WITH spatial pooling + CPU-offloaded prev_state!
        ctx_pool.capture_state = False
        with torch.inference_mode():
            out_fast_pool = f_pool(big_in)[0]
        with torch.enable_grad():
            out_auto_pool = f_pool(big_in.detach().requires_grad_(True))[0].detach()
        self.assertLess((out_fast_pool - out_auto_pool).abs().max().item(), 5e-4)

        # Verify strict `use_reentrant=False` gradient checkpointing across all blocks (v_first + bridge)!
        f_pool.train()
        ctx_pool.read_state = False
        ctx_pool.begin_forward()
        h0 = f_pool.patch_embedding(big_in)
        b_sz, d_sz, t_sz, hh_sz, ww_sz = h0.shape
        seq_ck = h0.permute(0, 2, 3, 4, 1).reshape(b_sz, t_sz * hh_sz * ww_sz, d_sz)
        for blk in f_pool.blocks:
            seq_ck = grad_ckpt(blk, seq_ck, None, use_reentrant=False)
        seq_ck.sum().backward()

        # 9) Verify `.eval()` mode preservation during surgery AND pruned bridge config persistence!
        m_eval = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device).eval()
        f_eval, _, _ = fuse_rwkv7_into_wan_transformer(m_eval, cfg_pool, freeze_non_rwkv=False)
        for idx in cfg_pool.replaced_layer_indices(4):
            self.assertFalse(f_eval.blocks[idx].attn1.training)
            self.assertFalse(f_eval.blocks[idx].attn1.rwkv.training)

        with tempfile.TemporaryDirectory() as tmp_p:
            prune_attention_bridges(f_eval)
            # Even when caller passes pre-pruning `cfg_pool` (use_progressive_bridge=True, bridge_alpha=0.5),
            # `save_fused_rwkv_weights` MUST persist the live pruned state (`False`, `1.0`)!
            _, saved_cfg_p = save_fused_rwkv_weights(f_eval, cfg_pool, tmp_p, expert_prefix="transformer_2")
            loaded_cfg = RWKVVideoConfig.load_json(saved_cfg_p)
            self.assertFalse(loaded_cfg.use_progressive_bridge)
            self.assertEqual(loaded_cfg.bridge_alpha, 1.0)

        # 10) Verify zero-`schk` single-chunk (`seq_len <= 16`) backward exactness (with & without s0)
        #     AND noise-gated `(1 - sigma)^2 * state_pass_scale` parity between fast-path & autograd!
        from models.rwkv_video.triton_fused_wkv7 import is_triton_available, triton_fused_wkv7

        if is_triton_available():
            b1, t1, h1, n1 = 3, 9, 2, 128
            r1 = torch.randn(b1, t1, h1, n1, device=device, dtype=torch.float32, requires_grad=True)
            w1 = (-torch.rand(b1, t1, h1, n1, device=device, dtype=torch.float32) - 0.5).detach().requires_grad_(True)
            k1 = (torch.randn(b1, t1, h1, n1, device=device, dtype=torch.float32) * 0.25).detach().requires_grad_(True)
            v1 = torch.randn(b1, t1, h1, n1, device=device, dtype=torch.float32, requires_grad=True)
            kk1 = torch.nn.functional.normalize(torch.randn(b1, t1, h1, n1, device=device, dtype=torch.float32), dim=-1)
            ic1 = torch.sigmoid(torch.randn(b1, t1, h1, n1, device=device, dtype=torch.float32))
            a1 = (-kk1).detach().requires_grad_(True)
            bb1 = (kk1 * ic1).detach().requires_grad_(True)
            rk1 = (torch.randn(h1, n1, device=device, dtype=torch.float32) * 0.1).detach().requires_grad_(True)
            s0_1 = (torch.randn(b1, h1, n1, n1, device=device, dtype=torch.float32) * 0.1).detach().requires_grad_(True)

            yt, sft = triton_fused_wkv7(r1, w1, k1, v1, a1, bb1, r_k=rk1, initial_state=s0_1, output_final_state=True)
            (yt.mean() + 0.1 * sft.mean()).backward()
            g_r_tri, g_s0_tri = r1.grad.detach().clone(), s0_1.grad.detach().clone()

            r2 = r1.detach().clone().requires_grad_(True)
            w2 = w1.detach().clone().requires_grad_(True)
            k2 = k1.detach().clone().requires_grad_(True)
            v2 = v1.detach().clone().requires_grad_(True)
            a2 = a1.detach().clone().requires_grad_(True)
            bb2 = bb1.detach().clone().requires_grad_(True)
            rk2 = rk1.detach().clone().requires_grad_(True)
            s0_2 = s0_1.detach().clone().requires_grad_(True)
            yr, sfr = wkv7_forward(
                r2,
                w2,
                k2,
                v2,
                a2,
                bb2,
                r_k=rk2,
                initial_state=s0_2,
                output_final_state=True,
                kernel_backend=KernelBackend.TORCH,
            )
            (yr.mean() + 0.1 * sfr.mean()).backward()
            self.assertLess((g_r_tri - r2.grad).abs().max().item(), 1e-5)
            self.assertLess((g_s0_tri - s0_2.grad).abs().max().item(), 1e-5)

        # Noise-gated state_pass_scale parity
        f_pool.eval()
        ctx_pool.read_state = True
        ctx_pool.capture_state = False
        t_mid_sigma = torch.tensor([600.0], device=device)
        with torch.inference_mode():
            out_sig_fast = f_pool(big_in, timestep=t_mid_sigma)[0]
        with torch.enable_grad():
            out_sig_auto = f_pool(big_in.detach().requires_grad_(True), timestep=t_mid_sigma)[0].detach()
        self.assertLess((out_sig_fast - out_sig_auto).abs().max().item(), 5e-4)

        # 11) Verify SM120 Chunk-16 TensorCore WKV7 (row & col zero-copy) + fused RoPE/3D-Shift/GroupNorm-Gate
        #     at 14B head_dim=128 AND progressive Hybrid -> Pure RWKV-7 pinned-alpha layer inspection
        from models.rwkv_video.spatiotemporal_rwkv7 import RWKVForwardContext, build_spatiotemporal_rwkv7_block
        from models.rwkv_video.wan_surgery import inspect_checkpoint_layer_indices

        if is_triton_available():
            cfg_128 = RWKVVideoConfig(
                fusion_mode=FusionMode.PURE_RWKV,
                spatial_scan=SpatialScanMode.QUAD_ALTERNATING,
                temporal_mode=TemporalMode.CHUNK_CAUSAL,
                kernel_backend=KernelBackend.AUTO,
                head_dim=128,
            )
            t_g, h_g, w_g = 5, 18, 20
            l_g = t_g * h_g * w_g
            ctx_128 = RWKVForwardContext()
            ctx_128.grid_thw = (t_g, h_g, w_g)
            ctx_128.read_state = True
            ctx_128.capture_state = True
            for axis_layer in (0, 1):
                blk_128 = build_spatiotemporal_rwkv7_block(
                    hidden_size=256,
                    num_heads=2,
                    layer_idx=axis_layer,
                    config=cfg_128,
                    context=ctx_128,
                    is_first_rwkv_layer=(axis_layer == 0),
                ).to(device=device, dtype=torch.bfloat16)
                with torch.no_grad():
                    blk_128.token_shift_3d.weight.normal_(0.0, 0.05)
                blk_128._shift_known_zero = False
                x_128 = torch.randn(1, l_g, 256, device=device, dtype=torch.bfloat16)
                ang_128 = torch.randn(1, l_g, 1, 64, device=device, dtype=torch.float32)
                rot_c = torch.polar(torch.ones_like(ang_128), ang_128)
                rot_tup = (torch.cos(ang_128).repeat_interleave(2, dim=-1), torch.sin(ang_128).repeat_interleave(2, dim=-1))

                for rot_arg in (rot_c, rot_tup):
                    ctx_128.state_bank.reset()
                    ctx_128.v_first = None
                    blk_128.eval()
                    with torch.inference_mode():
                        y_fast_1 = blk_128(x_128, rotary_emb=rot_arg)
                        ctx_128.capture_state = False
                        y_fast_2 = blk_128(x_128, rotary_emb=rot_arg)
                        ctx_128.capture_state = True

                    ctx_128.state_bank.reset()
                    ctx_128.v_first = None
                    blk_128.train()
                    with torch.enable_grad():
                        y_ref_1 = blk_128(x_128.detach().requires_grad_(True), rotary_emb=rot_arg).detach()
                        ctx_128.capture_state = False
                        y_ref_2 = blk_128(x_128.detach().requires_grad_(True), rotary_emb=rot_arg).detach()
                        ctx_128.capture_state = True

                    self.assertLess((y_fast_1.float() - y_ref_1.float()).abs().mean().item(), 5e-3)
                    self.assertLess((y_fast_2.float() - y_ref_2.float()).abs().mean().item(), 5e-3)

            # Verify exact analytical backward of triton_apply_wan_rope_pair against PyTorch autograd
            from models.rwkv_video.spatiotemporal_rwkv7 import _apply_wan_rotary_emb
            from models.rwkv_video.triton_sm120_fusion import triton_apply_wan_rope_pair

            rq1 = torch.randn(1, 32, 2, 128, device=device, dtype=torch.float32, requires_grad=True)
            kq1 = torch.randn(1, 32, 2, 128, device=device, dtype=torch.float32, requires_grad=True)
            ang_q = torch.randn(1, 32, 1, 64, device=device, dtype=torch.float32)
            rot_q = (torch.cos(ang_q).repeat_interleave(2, dim=-1), torch.sin(ang_q).repeat_interleave(2, dim=-1))
            ro_t, ko_t = triton_apply_wan_rope_pair(rq1, kq1, rot_q)
            grad_up_r = torch.randn_like(ro_t)
            grad_up_k = torch.randn_like(ko_t)
            ((ro_t * grad_up_r).sum() + (ko_t * grad_up_k).sum()).backward()

            rq2 = rq1.detach().clone().requires_grad_(True)
            kq2 = kq1.detach().clone().requires_grad_(True)
            ro_p = _apply_wan_rotary_emb(rq2, rot_q)
            ko_p = _apply_wan_rotary_emb(kq2, rot_q)
            ((ro_p * grad_up_r).sum() + (ko_p * grad_up_k).sum()).backward()
            self.assertLess((ro_t - ro_p).abs().max().item(), 1e-5)
            self.assertLess((rq1.grad - rq2.grad).abs().max().item(), 1e-5)
            self.assertLess((kq1.grad - kq2.grad).abs().max().item(), 1e-5)

        with tempfile.TemporaryDirectory() as tmp_p2:
            m_hyb = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device)
            cfg_hyb = RWKVVideoConfig(fusion_mode=FusionMode.HYBRID_3_1, use_progressive_bridge=True, bridge_alpha=1.0, head_dim=32)
            f_hyb, _, _ = fuse_rwkv7_into_wan_transformer(m_hyb, cfg_hyb)
            prune_attention_bridges(f_hyb)
            save_fused_rwkv_weights(f_hyb, cfg_hyb, tmp_p2, expert_prefix="transformer_2")
            self.assertEqual(inspect_checkpoint_layer_indices(tmp_p2, "transformer_2"), [0, 1, 2])

            m_pure = _DummyWanTransformer(in_ch=36, dim=64, heads=2, depth=4).to(device)
            cfg_pure = RWKVVideoConfig(fusion_mode=FusionMode.PURE_RWKV, use_progressive_bridge=True, bridge_alpha=0.2, head_dim=32)
            f_pure, _, _ = fuse_rwkv7_into_wan_transformer(m_pure, cfg_pure)
            set_bridge_alpha(f_pure, 0.25, pinned_min_alpha_layers={0, 1, 2}, pinned_min_alpha=0.85)
            self.assertAlmostEqual(f_pure.blocks[0].attn1._alpha_val, 0.85, places=5)
            self.assertAlmostEqual(f_pure.blocks[3].attn1._alpha_val, 0.25, places=5)


if __name__ == "__main__":
    unittest.main()
