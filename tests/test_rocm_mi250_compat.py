"""AMD ROCm / MI250 (64GB GCD) compatibility regression tests."""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from scripts.run_gpu_e2e import _run_torchrun_4gpu
from workers.model_loader import place_wan22_pipeline_on_device


class _FakePipe:
    def __init__(self, has_dual_moe: bool) -> None:
        self.transformer = object()
        self.transformer_2 = object() if has_dual_moe else None
        self.to_calls: list[object] = []
        self.offload_calls: list[int] = []

    def to(self, dev):
        self.to_calls.append(dev)
        return self

    def enable_model_cpu_offload(self, gpu_id: int = 0):
        self.offload_calls.append(gpu_id)


class RocmMi250CompatTests(unittest.TestCase):
    def test_dual_moe_enables_cpu_offload_on_64gb_mi250_gcd(self) -> None:
        pipe = _FakePipe(has_dual_moe=True)
        fake_props = types.SimpleNamespace(total_memory=64 * (1024 ** 3))
        with mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props):
            mode = place_wan22_pipeline_on_device(pipe, torch.device("cuda:2"))
        self.assertTrue(mode.startswith("model_cpu_offload"))
        self.assertEqual(pipe.offload_calls, [2])
        self.assertEqual(pipe.to_calls, [])

    def test_dual_moe_stays_resident_on_96gb_gpu(self) -> None:
        pipe = _FakePipe(has_dual_moe=True)
        fake_props = types.SimpleNamespace(total_memory=96 * (1024 ** 3))
        with mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props):
            mode = place_wan22_pipeline_on_device(pipe, torch.device("cuda:0"))
        self.assertEqual(mode, "resident_gpu")
        self.assertEqual(pipe.offload_calls, [])
        self.assertEqual(len(pipe.to_calls), 1)

    def test_single_expert_5b_stays_resident_on_64gb_mi250_gcd(self) -> None:
        pipe = _FakePipe(has_dual_moe=False)
        fake_props = types.SimpleNamespace(total_memory=64 * (1024 ** 3))
        with mock.patch.object(torch.cuda, "get_device_properties", return_value=fake_props):
            mode = place_wan22_pipeline_on_device(pipe, torch.device("cuda:1"))
        self.assertEqual(mode, "resident_gpu")
        self.assertEqual(pipe.offload_calls, [])
        self.assertEqual(len(pipe.to_calls), 1)

    def test_torchrun_rocm_fallback_sets_hsa_fine_grain_and_rccl_mode(self) -> None:
        seen_envs: list[dict[str, str]] = []

        def _fake_run(cmd, env=None, check=False):
            seen_envs.append(dict(env or {}))
            if len(seen_envs) == 1:
                return types.SimpleNamespace(returncode=1)
            return types.SimpleNamespace(returncode=0)

        with mock.patch("scripts.run_gpu_e2e.subprocess.run", side_effect=_fake_run):
            mode, _ = _run_torchrun_4gpu(["torchrun", "dummy.py"], {}, is_rocm=True)
        self.assertEqual(mode, "rccl_p2p_disabled")
        self.assertEqual(seen_envs[1].get("NCCL_P2P_DISABLE"), "1")
        self.assertEqual(seen_envs[1].get("HSA_FORCE_FINE_GRAIN_PCIE"), "1")


if __name__ == "__main__":
    unittest.main()
