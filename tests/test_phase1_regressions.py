"""Phase 1 regression tests: #18 asset protection, #1 barrier deadlock & crash reaping, #2 DDP collective parity."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import random
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assets.bootstrap import bootstrap_global_assets
from schemas.assets import AssetRegistry, CharacterAsset, StyleAsset
from schemas.world_bible import WorldBible, create_default_demo_world_bible
from training.train_rwkv_video_fusion import (
    decide_paired_cfg_step,
    sync_all_ranks_bool,
    sync_and_offload_gpu_grads,
)
from workers.gpu_runtime import _collect_worker_results


def _worker_crash_no_queue(barrier: mp.Barrier) -> None:
    os._exit(137)


def _worker_wait_on_barrier(barrier: mp.Barrier, out_q: mp.Queue) -> None:
    try:
        barrier.wait()
        out_q.put({"gpu_id": 1, "results": []})
    except Exception as exc:
        out_q.put({"gpu_id": 1, "error": repr(exc)})


class _FakeReduceOp:
    MIN = "MIN"
    MAX = "MAX"
    AVG = "AVG"
    SUM = "SUM"


class _FakeCollectiveWorld:
    """In-memory multi-thread collective simulator that fails fast on count/op mismatches."""

    def __init__(self, world_size: int, timeout: float = 3.0) -> None:
        self.world_size = world_size
        self.barrier = threading.Barrier(world_size, timeout=timeout)
        self.lock = threading.Lock()
        self.slot_tensors: list[object] = [None] * world_size
        self.slot_ops: list[str] = [""] * world_size
        self.call_counts = [0] * world_size

    def make_rank_dist(self, rank: int) -> types.SimpleNamespace:
        world = self

        def is_initialized() -> bool:
            return True

        def all_reduce(tensor, op=_FakeReduceOp.SUM):
            import torch

            with world.lock:
                world.call_counts[rank] += 1
                world.slot_tensors[rank] = tensor.detach().clone()
                world.slot_ops[rank] = op
            world.barrier.wait()
            with world.lock:
                ops = set(world.slot_ops)
                if len(ops) != 1:
                    raise AssertionError(f"Collective op mismatch across ranks: {world.slot_ops}")
                stacked = torch.stack([t.detach().clone() for t in world.slot_tensors], dim=0)
                if op == _FakeReduceOp.MIN:
                    reduced = stacked.min(dim=0).values
                elif op == _FakeReduceOp.MAX:
                    reduced = stacked.max(dim=0).values
                elif op == _FakeReduceOp.SUM:
                    reduced = stacked.sum(dim=0)
                elif op == _FakeReduceOp.AVG:
                    reduced = stacked.float().mean(dim=0).to(dtype=tensor.dtype)
                else:
                    raise ValueError(f"Unsupported op: {op}")
            world.barrier.wait()
            tensor.copy_(reduced)

        return types.SimpleNamespace(
            ReduceOp=_FakeReduceOp,
            is_initialized=is_initialized,
            all_reduce=all_reduce,
        )


class Phase1RegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="cinema_phase1_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # #18: Global Asset Registry Protection
    # ------------------------------------------------------------------
    def test_18_compile_world_bible_preserves_custom_assets_and_files(self) -> None:
        assets_dir = self.tmp / "assets"
        reg = bootstrap_global_assets(assets_dir)

        # Register a custom style & custom character, and customize a starter JSON file
        custom_style = StyleAsset(
            id="custom",
            name="User Custom Style",
            version="2.0.0",
            sha256="deadbeef" * 8,
            lut_path=str(assets_dir / "styles" / "custom.cube"),
            base_model_family="custom-model",
            default_fps=24,
            anime_cadence="on_twos_24fps",
            prompt_prefix="hand-painted watercolor cel",
            negative_prompt="3d cgi",
        )
        custom_char = CharacterAsset(
            id="char_custom_hero",
            name="Custom Hero",
            version="1.0.0",
            voice_id="voice_custom_hero",
            prompt_anchor="1girl, emerald cloak",
        )
        reg.styles["custom"] = custom_style
        reg.characters["char_custom_hero"] = custom_char
        reg.save_to_dir(assets_dir)

        akira_sheet = assets_dir / "characters" / "char_akira_sheet.json"
        akira_sheet.write_text('{"custom_edit": true}\n', encoding="utf-8")

        # Calling bootstrap_global_assets again must preserve custom entries and starter edits
        reg_after_boot = bootstrap_global_assets(assets_dir)
        self.assertIn("custom", reg_after_boot.styles)
        self.assertIn("char_custom_hero", reg_after_boot.characters)
        self.assertIn('"custom_edit": true', akira_sheet.read_text(encoding="utf-8"))

        # Compile Chronolith (or demo) WorldBible against the same global assets directory
        world_json = ROOT_DIR / "projects" / "chronolith" / "world" / "world_bible.json"
        world = (
            WorldBible.model_validate_json(world_json.read_text(encoding="utf-8"))
            if world_json.exists()
            else create_default_demo_world_bible()
        )
        snap_dir = self.tmp / "project_snap"
        compiled_reg, _ = world.compile_to_assets_and_brief(
            assets_dir=assets_dir,
            project_id="chronolith/ep_test",
            title="Test Ep",
            project_snapshot_dir=snap_dir,
        )

        # Reload from disk and verify custom entries survived
        reloaded = AssetRegistry.load_from_dir(assets_dir)
        self.assertIn("custom", reloaded.styles)
        self.assertEqual(reloaded.styles["custom"].name, "User Custom Style")
        self.assertIn("char_custom_hero", reloaded.characters)
        self.assertIn("style_chronolith_ep_test", reloaded.styles)
        self.assertIn('"custom_edit": true', akira_sheet.read_text(encoding="utf-8"))
        self.assertTrue((snap_dir / "registry.json").exists())
        self.assertEqual(compiled_reg.styles["custom"].id, "custom")

    def test_18_conflict_policy_keep_existing_and_error(self) -> None:
        assets_dir = self.tmp / "assets_conflict"
        world = create_default_demo_world_bible()
        reg1, _ = world.compile_to_assets_and_brief(
            assets_dir=assets_dir,
            project_id="demo_p",
            title="Demo",
        )
        # Modify an existing character registered by the world bible
        ch_id = world.characters[0].character_id
        reg1.characters[ch_id].name = "Manually Edited Name"
        reg1.save_to_dir(assets_dir)

        # keep_existing preserves the manual edit
        reg_kept, _ = world.compile_to_assets_and_brief(
            assets_dir=assets_dir,
            project_id="demo_p",
            title="Demo",
            conflict_policy="keep_existing",
        )
        self.assertEqual(reg_kept.characters[ch_id].name, "Manually Edited Name")

        # error raises on conflicting asset ID
        with self.assertRaises(ValueError):
            world.compile_to_assets_and_brief(
                assets_dir=assets_dir,
                project_id="demo_p",
                title="Demo",
                conflict_policy="error",
            )

    # ------------------------------------------------------------------
    # #1: Multi-GPU FLUX Partial Keyframe Reuse Barrier & Crash Reaping
    # ------------------------------------------------------------------
    def test_01_flux_partial_keyframe_reuse_passes_barrier_without_deadlock(self) -> None:
        import torch
        from ingestion.zero_track import compile_zero_to_storyboard
        from schemas.storyboard import RenderStage
        from workers import gpu_runtime

        assets_dir = self.tmp / "flux_assets"
        world = create_default_demo_world_bible()
        reg, brief = world.compile_to_assets_and_brief(
            assets_dir=assets_dir,
            project_id="flux_barrier_test",
            title="Flux Barrier Test",
        )
        sb = compile_zero_to_storyboard(
            brief=brief,
            registry=reg,
            project_dir=self.tmp / "flux_proj",
            style_asset_id="style_flux_barrier_test",
        )
        stage_dir = self.tmp / "flux_proj" / "animatic"
        stage_dir.mkdir(parents=True, exist_ok=True)

        # Pick two shots: shot 0 needs a new keyframe, shot 1 reuses an existing keyframe
        s0 = sb.shots[0].model_dump(mode="json")
        s1 = sb.shots[1].model_dump(mode="json")
        s0["_reuse_existing_keyframe"] = False
        s1["_reuse_existing_keyframe"] = True

        # Pre-create the reused keyframe for shot 1
        existing_kf = stage_dir / f"{s1['shot_id']}_keyframe.png"
        existing_kf.write_bytes(b"\x89PNG\r\n\x1a\nstub")

        barrier = threading.Barrier(2, timeout=3.0)
        out_q: queue.Queue = queue.Queue()
        errors: list[BaseException] = []

        class _FakeImageObj:
            def __init__(self, size=(64, 64)) -> None:
                self.size = size

            def convert(self, _mode: str):
                return self

            def resize(self, size, *_a, **_kw):
                return _FakeImageObj(size)

            def save(self, path) -> None:
                Path(path).write_bytes(b"\x89PNG\r\n\x1a\nstub")

            def tobytes(self) -> bytes:
                return b"\x00" * (self.size[0] * self.size[1] * 3)

        fake_image_mod = types.SimpleNamespace(
            open=lambda _p: _FakeImageObj(),
            new=lambda _m, size, _c=None: _FakeImageObj(size),
            Resampling=types.SimpleNamespace(BILINEAR=0, LANCZOS=1),
        )
        fake_imageops_mod = types.SimpleNamespace(mirror=lambda img: img)
        fake_pil_mod = types.SimpleNamespace(Image=fake_image_mod, ImageOps=fake_imageops_mod)

        class _FakeFluxPipe:
            def set_progress_bar_config(self, disable: bool = True) -> None:
                pass

            def to(self, *_a, **_kw):
                return self

        def _fake_call_flux(**_kw):
            return _FakeImageObj()

        class _FakeVideoBackend:
            def load(self) -> None:
                pass

            def unload(self) -> None:
                pass

            def get_info(self) -> dict:
                return {"backend": "fake"}

        orig_device = torch.device

        def _fake_device(_spec):
            return orig_device("cpu")

        class _FakeGenerator:
            def __init__(self, device=None) -> None:
                self.device = device

            def manual_seed(self, seed: int):
                return self

        fake_np = types.SimpleNamespace(
            asarray=lambda img, dtype=None: img,
            float32=float,
        )

        # Patch GPU/model calls so _render_worker_impl runs purely on CPU in two threads
        orig_matmul_prec = torch.get_float32_matmul_precision()
        try:
            with (
                mock.patch.dict(
                    sys.modules,
                    {
                        "numpy": fake_np,
                        "PIL": fake_pil_mod,
                        "PIL.Image": fake_image_mod,
                        "PIL.ImageOps": fake_imageops_mod,
                    },
                ),
                mock.patch.object(torch.cuda, "set_device", return_value=None),
                mock.patch.object(torch.cuda, "synchronize", return_value=None),
                mock.patch.object(torch.cuda, "empty_cache", return_value=None),
                mock.patch.object(torch.cuda, "max_memory_allocated", return_value=0),
                mock.patch.object(torch, "device", side_effect=_fake_device),
                mock.patch.object(torch, "Generator", _FakeGenerator),
                mock.patch.object(gpu_runtime, "load_flux_kontext_pipeline", return_value=_FakeFluxPipe()),
                mock.patch.object(gpu_runtime, "_call_flux_kontext", side_effect=_fake_call_flux),
                mock.patch.object(gpu_runtime, "create_video_backend", return_value=_FakeVideoBackend()),
                mock.patch.object(gpu_runtime, "evaluate_shot_qc") as mock_qc,
            ):
                from qc_and_post.qc import QCReport

                mock_qc.return_value = QCReport(
                    shot_id="stub",
                    passed=True,
                    score=0.95,
                )

                def _run_worker(gpu_id: int, shot_list: list[dict]) -> None:
                    try:
                        gpu_runtime._render_worker_impl(
                            gpu_id=gpu_id,
                            shot_dicts=shot_list,
                            my_scene_tasks=[],
                            my_char_tasks=[],
                            plate_width=64,
                            plate_height=64,
                            plate_barrier=barrier,
                            storyboard_json=sb.model_dump_json(),
                            stage_str=RenderStage.ANIMATIC.value,
                            socket_path="",
                            stage_dir_str=str(stage_dir),
                            image_model_id="black-forest-labs/FLUX.1-Kontext-dev",
                            video_model_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                            lora_paths=[],
                            wan_steps=4,
                            wan_max_frames=17,
                            wan_batch_size=1,
                            scene_plate_paths={},
                            char_plate_paths={},
                            init_from_config=False,
                            video_backend_str="wan22",
                            rwkv_checkpoint=None,
                            rwkv_kernel_str="auto",
                            compile_video=False,
                            keep_image_model_resident=False,
                            out_queue=out_q,
                        )
                    except BaseException as exc:
                        errors.append(exc)

                t0 = threading.Thread(target=_run_worker, args=(0, [s0]))
                t1 = threading.Thread(target=_run_worker, args=(1, [s1]))
                t0.start()
                t1.start()
                t0.join(timeout=10.0)
                t1.join(timeout=10.0)
        finally:
            torch.set_float32_matmul_precision(orig_matmul_prec)

        self.assertFalse(t0.is_alive(), "Worker 0 deadlocked on plate_barrier")
        self.assertFalse(t1.is_alive(), "Worker 1 deadlocked on plate_barrier")
        self.assertEqual(errors, [], f"Unexpected worker errors: {errors}")
        self.assertEqual(out_q.qsize(), 2)

    def test_01_collect_worker_results_reaps_peer_on_silent_child_crash(self) -> None:
        ctx = mp.get_context("spawn")
        barrier = ctx.Barrier(2)
        out_q: mp.Queue = ctx.Queue()

        p_crash = ctx.Process(target=_worker_crash_no_queue, args=(barrier,))
        p_peer = ctx.Process(target=_worker_wait_on_barrier, args=(barrier, out_q))
        p_crash.start()
        p_peer.start()

        t0 = time.monotonic()
        with self.assertRaises(RuntimeError) as cm:
            _collect_worker_results(
                [p_crash, p_peer],
                out_q,
                plate_barrier=barrier,
                worker_shot_ids=[["shot_001"], ["shot_002"]],
                poll_interval_sec=0.1,
                terminate_timeout_sec=2.0,
            )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 5.0, "Parent waited too long after child crashed")
        self.assertFalse(p_peer.is_alive(), "Peer process was not reaped after crash")
        self.assertIn("shot_001", str(cm.exception))

    # ------------------------------------------------------------------
    # #2: Multi-GPU Training Collective Parity (Paired CFG & Grads)
    # ------------------------------------------------------------------
    def test_02_paired_cfg_decision_and_rng_stay_synced_across_mixed_shards(self) -> None:
        import torch

        world = _FakeCollectiveWorld(world_size=2, timeout=3.0)
        decisions: list[list[bool]] = [[], []]
        rng_after: list[float] = [0.0, 0.0]
        errors: list[BaseException] = []

        # Rank 0 has neg_prompt_embeds; Rank 1 is missing neg_prompt_embeds on step 0, has it on step 1
        rank_samples = [
            [
                [{"prompt_embeds": torch.zeros(1), "neg_prompt_embeds": torch.zeros(1)}],
                [{"prompt_embeds": torch.zeros(1), "neg_prompt_embeds": torch.zeros(1)}],
            ],
            [
                [{"prompt_embeds": torch.zeros(1)}],
                [{"prompt_embeds": torch.zeros(1), "neg_prompt_embeds": torch.zeros(1)}],
            ],
        ]

        def _run_rank(rank: int) -> None:
            try:
                dist_mod = world.make_rank_dist(rank)
                sync_rng = random.Random(2026)
                for step_idx in range(2):
                    d = decide_paired_cfg_step(
                        use_bridge=True,
                        vel_w=0.5,
                        paired_cfg_prob=1.0,
                        samples=rank_samples[rank][step_idx],
                        sync_rng=sync_rng,
                        world_size=2,
                        device=torch.device("cpu"),
                        dist_mod=dist_mod,
                    )
                    decisions[rank].append(d)
                rng_after[rank] = sync_rng.random()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        self.assertEqual(errors, [])
        # Step 0: Rank 1 missing neg_prompt_embeds -> BOTH ranks skip paired CFG
        # Step 1: Both ranks have neg_prompt_embeds & prob=1.0 -> BOTH ranks run paired CFG
        self.assertEqual(decisions[0], [False, True])
        self.assertEqual(decisions[1], [False, True])
        self.assertEqual(rng_after[0], rng_after[1], "sync_rng diverged across ranks")
        self.assertEqual(world.call_counts[0], world.call_counts[1])

    def test_02_sync_and_offload_gpu_grads_matches_collectives_with_partial_none_grads(self) -> None:
        import torch

        world = _FakeCollectiveWorld(world_size=2, timeout=3.0)
        errors: list[BaseException] = []
        master_grads: dict[int, torch.Tensor] = {}

        def _run_rank(rank: int) -> None:
            try:
                dist_mod = world.make_rank_dist(rank)
                p0 = torch.nn.Parameter(torch.zeros(4))
                p1 = torch.nn.Parameter(torch.zeros(4))
                p2 = torch.nn.Parameter(torch.zeros(4))
                trainable_params = [p0, p1, p2]
                param_owners = [0, 1, 0]
                master_map = {
                    i: p.detach().clone().float()
                    for i, p in enumerate(trainable_params)
                    if param_owners[i] == rank
                }

                # Rank 0 has grads for p0 and p1; Rank 1 has grad only for p0; neither has p2
                p0.grad = torch.full((4,), 2.0 if rank == 0 else 4.0)
                p1.grad = torch.full((4,), 6.0) if rank == 0 else None
                p2.grad = None

                sync_and_offload_gpu_grads(
                    trainable_params,
                    param_owners,
                    master_map,
                    rank=rank,
                    world_size=2,
                    use_ddp=False,
                    device=torch.device("cpu"),
                    dist_mod=dist_mod,
                )
                for idx_p, m_p in master_map.items():
                    if m_p.grad is not None:
                        master_grads[idx_p] = m_p.grad.clone()
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_run_rank, args=(r,)) for r in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        self.assertEqual(errors, [])
        # 1 call for grad_mask + 2 calls for active params (p0, p1); p2 skipped on both ranks
        self.assertEqual(world.call_counts, [3, 3])
        self.assertTrue(torch.allclose(master_grads[0], torch.full((4,), 3.0)))
        self.assertTrue(torch.allclose(master_grads[1], torch.full((4,), 3.0)))
        self.assertNotIn(2, master_grads)


if __name__ == "__main__":
    unittest.main()
