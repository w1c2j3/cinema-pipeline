"""Phase 3 regression tests: #8, #9, #10, #11, #12, #13."""

from __future__ import annotations

import shutil
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.nn as nn

from models.rwkv_video.config import FusionMode, KernelBackend, RWKVVideoConfig, SpatialScanMode, TemporalMode
from models.rwkv_video.wan_surgery import (
    _build_progressive_bridge,
    fuse_rwkv7_into_wan_transformer,
    get_rwkv_context,
    load_fused_rwkv_weights,
    save_fused_rwkv_weights,
)
from training.encode_rwkv_latents import extract_causal_prefix_frames
from training.train_rwkv_video_fusion import broadcast_initial_trainable_params


class _ToyAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4) -> None:
        super().__init__()
        self.heads = num_heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.to_out = nn.ModuleList([nn.Linear(dim, dim), nn.Dropout(0.0)])

    def forward(self, hidden_states, **_kw):
        q = self.to_q(hidden_states)
        k = self.to_k(hidden_states)
        v = self.to_v(hidden_states)
        out = 0.25 * (q + k + v)
        return self.to_out[0](out)


class _ToyBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn1 = _ToyAttn(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, x):
        x = x + self.attn1(x)
        x = x + self.ffn(x)
        return x


class _ToyWanTransformer(nn.Module):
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


class Phase3RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_phase3_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # #8: Sliding-window causal prefix extraction (no future leakage)
    # ------------------------------------------------------------------
    def test_08_causal_prefix_never_reads_future_frames(self) -> None:
        frames = list(range(90))

        # Window 0 at start=0 -> no prefix
        p0, r0 = extract_causal_prefix_frames(frames, start_frame=0, max_prefix_frames=17)
        self.assertIsNone(p0)
        self.assertIsNone(r0)

        # Stride 24 -> window 1 starts at 24 -> prefix must end at 24 (frames 8..24)
        p1, r1 = extract_causal_prefix_frames(frames, start_frame=24, max_prefix_frames=17)
        self.assertEqual(r1, (8, 24))
        self.assertLessEqual(r1[1], 24)
        self.assertEqual(list(p1), list(range(8, 25)))

        # Stride 48 -> auto-appended last window on 90 frames starts at 41 -> prefix 25..41
        p2, r2 = extract_causal_prefix_frames(frames, start_frame=41, max_prefix_frames=17)
        self.assertEqual(r2, (25, 41))
        self.assertLessEqual(r2[1], 41)
        self.assertEqual(list(p2), list(range(25, 42)))

    # ------------------------------------------------------------------
    # #9: Multi-rank initial trainable parameter broadcast before step 0
    # ------------------------------------------------------------------
    def test_09_broadcast_initial_trainable_params_syncs_divergent_ranks(self) -> None:
        torch.manual_seed(101)
        base_sd = _ToyWanTransformer(dim=64, num_layers=2).state_dict()
        cfg = RWKVVideoConfig(
            fusion_mode=FusionMode.PURE_RWKV,
            kernel_backend=KernelBackend.AUTO,
            use_progressive_bridge=False,
        )

        models = []
        for rank_seed in (1, 999):
            torch.manual_seed(rank_seed)
            m = _ToyWanTransformer(dim=64, num_layers=2)
            m.load_state_dict(base_sd)
            m, _, _ = fuse_rwkv7_into_wan_transformer(m, config=cfg, freeze_non_rwkv=True)
            models.append(m)

        params_r0 = [p for p in models[0].parameters() if p.requires_grad]
        params_r1 = [p for p in models[1].parameters() if p.requires_grad]
        # Before broadcast, at least one randomly initialized RWKV gate parameter differs
        any_diff_before = any(not torch.equal(a, b) for a, b in zip(params_r0, params_r1))
        self.assertTrue(any_diff_before)

        # Simulate 2-rank dist.broadcast(src=0)
        barrier = threading.Barrier(2, timeout=3.0)
        shared_buf: list[torch.Tensor | None] = [None]

        def _make_dist(rank: int):
            def broadcast(t: torch.Tensor, src: int = 0):
                if rank == src:
                    shared_buf[0] = t.detach().clone()
                barrier.wait()
                if rank != src:
                    t.copy_(shared_buf[0])
                barrier.wait()

            return types.SimpleNamespace(is_initialized=lambda: True, broadcast=broadcast)

        errors: list[BaseException] = []

        def _worker(rank: int, plist: list[torch.nn.Parameter]):
            try:
                broadcast_initial_trainable_params(plist, world_size=2, dist_mod=_make_dist(rank))
            except BaseException as exc:
                errors.append(exc)

        t0 = threading.Thread(target=_worker, args=(0, params_r0))
        t1 = threading.Thread(target=_worker, args=(1, params_r1))
        t0.start()
        t1.start()
        t0.join(timeout=5.0)
        t1.join(timeout=5.0)
        self.assertEqual(errors, [])

        for a, b in zip(params_r0, params_r1):
            self.assertTrue(torch.equal(a, b), "Trainable parameters diverged after initial broadcast")

    # ------------------------------------------------------------------
    # #10: --unfreeze-all saves & restores ALL trained parameters
    # ------------------------------------------------------------------
    def test_10_unfreeze_all_save_and_reload_reproduces_exact_output(self) -> None:
        torch.manual_seed(7)
        base_sd = _ToyWanTransformer(dim=64, num_layers=2).state_dict()
        cfg = RWKVVideoConfig(
            fusion_mode=FusionMode.PURE_RWKV,
            kernel_backend=KernelBackend.AUTO,
            use_progressive_bridge=False,
        )

        m_train = _ToyWanTransformer(dim=64, num_layers=2)
        m_train.load_state_dict(base_sd)
        m_train, _, _ = fuse_rwkv7_into_wan_transformer(m_train, config=cfg, freeze_non_rwkv=False)

        x = torch.randn(1, 4, 2, 4, 4)
        t = torch.tensor([500.0])
        opt = torch.optim.SGD([p for p in m_train.parameters() if p.requires_grad], lr=0.1)
        opt.zero_grad()
        loss = m_train(x, timestep=t).pow(2).mean()
        loss.backward()
        opt.step()

        m_train.eval()
        with torch.no_grad():
            out_before = m_train(x, timestep=t)

        ckpt_dir = self.tmp / "unfreeze_ckpt"
        save_fused_rwkv_weights(m_train, cfg, ckpt_dir, include_all_trainable=True)

        # Reload into a fresh base model + RWKV surgery
        m_reload = _ToyWanTransformer(dim=64, num_layers=2)
        m_reload.load_state_dict(base_sd)
        m_reload, _, _ = fuse_rwkv7_into_wan_transformer(m_reload, config=cfg, freeze_non_rwkv=False)
        rep = load_fused_rwkv_weights(m_reload, ckpt_dir, strict=True)
        self.assertGreater(rep["loaded_tensors"], 0)

        m_reload.eval()
        with torch.no_grad():
            out_after = m_reload(x, timestep=t)
        self.assertLess((out_before - out_after).abs().max().item(), 1e-6)

    # ------------------------------------------------------------------
    # #11: Wrong expert checkpoint raises instead of silently loading 0 tensors
    # ------------------------------------------------------------------
    def test_11_wrong_expert_checkpoint_raises_value_error(self) -> None:
        torch.manual_seed(11)
        cfg = RWKVVideoConfig(
            fusion_mode=FusionMode.PURE_RWKV,
            kernel_backend=KernelBackend.AUTO,
            use_progressive_bridge=False,
        )
        m = _ToyWanTransformer(dim=64, num_layers=2)
        m, _, _ = fuse_rwkv7_into_wan_transformer(m, config=cfg, freeze_non_rwkv=True)

        # Save ONLY transformer_2 weights
        ckpt_dir = self.tmp / "expert2_only"
        save_fused_rwkv_weights(m, cfg, ckpt_dir, expert_prefix="transformer_2", merge_existing=False)

        # Attempting to resume transformer with strict=False must NOT silently load 0 tensors
        with self.assertRaises(ValueError):
            load_fused_rwkv_weights(m, ckpt_dir, strict=False, target_expert="transformer")

        # Loading the matching expert succeeds
        ok_rep = load_fused_rwkv_weights(m, ckpt_dir, strict=True, target_expert="transformer_2")
        self.assertGreater(ok_rep["loaded_tensors"], 0)
        self.assertEqual(ok_rep["missing_layers"], [])

    # ------------------------------------------------------------------
    # #12: Per-sample timestep gating (no cross-sample bleed, ignore t=0 anchor)
    # ------------------------------------------------------------------
    def test_12_per_sample_timestep_state_gating_has_no_cross_sample_bleed(self) -> None:
        torch.manual_seed(12)
        cfg = RWKVVideoConfig(
            fusion_mode=FusionMode.PURE_RWKV,
            kernel_backend=KernelBackend.AUTO,
            enable_temporal_state_passing=True,
            use_progressive_bridge=False,
        )
        m = _ToyWanTransformer(dim=64, num_layers=2)
        m, state_bank, _ = fuse_rwkv7_into_wan_transformer(m, config=cfg, freeze_non_rwkv=True)
        ctx = get_rwkv_context(m)
        m.eval()

        x0 = torch.randn(1, 4, 2, 4, 4)
        x1 = torch.randn(1, 4, 2, 4, 4)
        x_pair = torch.cat([x0, x1], dim=0)

        # Capture a shared initial state from a prefix pass
        with torch.no_grad():
            ctx.read_state = False
            ctx.capture_state = True
            _ = m(x0, timestep=torch.tensor([0.0]))
            saved_state = state_bank.detach_clone(offload_cpu=False)

            # Standalone sample 0 at t=100
            ctx.state_bank = saved_state.detach_clone(offload_cpu=False)
            ctx.read_state = True
            ctx.capture_state = False
            out_solo = m(x0, timestep=torch.tensor([100.0]))

            # Batched [sample 0 at t=100, sample 1 at t=800]
            ctx.state_bank = saved_state.detach_clone(offload_cpu=False)
            ctx.read_state = True
            ctx.capture_state = False
            out_batched = m(x_pair, timestep=torch.tensor([100.0, 800.0]))

            self.assertEqual(tuple(ctx.current_sigma.shape), (2,))
            self.assertAlmostEqual(float(ctx.current_sigma[0].item()), 0.1, places=5)
            self.assertAlmostEqual(float(ctx.current_sigma[1].item()), 0.8, places=5)

            diff = (out_solo[0] - out_batched[0]).abs().max().item()
            self.assertLess(diff, 1e-5, f"Sample 0 output bled from sample 1 timestep: diff={diff}")

            # Token-expanded TI2V timesteps [B, L] with frame-0 zeros and denoising tokens t=500
            exp_t = torch.tensor([[0.0, 0.0, 500.0, 500.0], [0.0, 0.0, 900.0, 900.0]])
            ctx.state_bank = saved_state.detach_clone(offload_cpu=False)
            _ = m(x_pair, timestep=exp_t)
            self.assertAlmostEqual(float(ctx.current_sigma[0].item()), 0.5, places=5)
            self.assertAlmostEqual(float(ctx.current_sigma[1].item()), 0.9, places=5)

    # ------------------------------------------------------------------
    # #13: Progressive bridge preserves input gradient through frozen teacher
    # ------------------------------------------------------------------
    def test_13_progressive_bridge_preserves_teacher_branch_input_gradient(self) -> None:
        from models.rwkv_video.spatiotemporal_rwkv7 import RWKVForwardContext, RWKVStateBank

        class _ScaleMod(nn.Module):
            def __init__(self, k: float) -> None:
                super().__init__()
                self.k = nn.Parameter(torch.tensor(k, dtype=torch.float32))

            def forward(self, hidden_states, **_kw):
                return hidden_states * self.k

        teacher = _ScaleMod(2.0)
        student = _ScaleMod(4.0)
        ctx = RWKVForwardContext(state_bank=RWKVStateBank())
        bridge = _build_progressive_bridge(
            layer_idx=0,
            teacher_attn=teacher,
            rwkv_mod=student,
            context=ctx,
            initial_alpha=0.25,
        )
        bridge.train()

        x = torch.tensor([3.0], requires_grad=True)
        y = bridge(x)
        # Forward: 0.75 * 2x + 0.25 * 4x = 2.5x = 7.5
        self.assertAlmostEqual(float(y.item()), 7.5, places=5)
        y.sum().backward()

        # Backward: dy/dx MUST be 2.5 (matching finite difference), NOT 1.0!
        self.assertIsNotNone(x.grad)
        self.assertAlmostEqual(float(x.grad.item()), 2.5, places=5)
        # Teacher parameter must remain frozen with no gradient
        self.assertFalse(teacher.k.requires_grad)
        self.assertIsNone(teacher.k.grad)
        # Student parameter receives gradient: d(0.25 * k_s * 3.0)/dk_s = 0.75
        self.assertIsNotNone(student.k.grad)
        self.assertAlmostEqual(float(student.k.grad.item()), 0.75, places=5)


if __name__ == "__main__":
    unittest.main()
