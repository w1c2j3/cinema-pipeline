"""Unified 4-GPU Blackwell end-to-end self-training, rendering, and mastering runner."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingestion.script_track import compile_script_to_storyboard, parse_markdown_script
from ingestion.tts_providers import EdgeTTSProvider
from ingestion.zero_track import compile_zero_to_storyboard
from qc_and_post.lut_and_ffmpeg import master_project_video
from schemas.storyboard import BackendProfile, RenderStage
from schemas.world_bible import WorldBible, create_default_demo_world_bible
from training.dataset_builder import (
    build_character_lora_dataset,
    build_wan22_video_dataset,
    export_rwkv_datalake_manifest,
)
from workers.gpu_runtime import (
    generate_character_dataset_4gpu,
    render_storyboard_4gpu,
    select_available_gpu_ids,
)
from workers.ipc_client import EngineIpcClient, EngineProcessManager
from workers.model_loader import detect_image_pipeline_kind


def _run_torchrun_4gpu(cmd: list[str], base_env: dict[str, str], *, is_rocm: bool = False) -> tuple[str, dict]:
    """Run multi-GPU torchrun DDP (CUDA NCCL or AMD ROCm RCCL); fall back cleanly if P2P stalls/errors."""
    env1 = base_env.copy()
    env1.setdefault("NCCL_IB_DISABLE", "1")
    proc = subprocess.run(cmd, env=env1)
    if proc.returncode == 0:
        return ("rccl_default" if is_rocm else "nccl_default"), {}
    env2 = base_env.copy()
    env2["NCCL_IB_DISABLE"] = "1"
    env2["NCCL_P2P_DISABLE"] = "1"
    if is_rocm:
        env2.setdefault("HSA_FORCE_FINE_GRAIN_PCIE", "1")
    subprocess.run(cmd, env=env2, check=True)
    return ("rccl_p2p_disabled" if is_rocm else "nccl_p2p_disabled"), {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full 4-GPU self-training + Wan2.2 E2E on CUDA")
    parser.add_argument("--project-id", default="chronolith/ep01")
    parser.add_argument("--title", default="Chronolith Chronicles Ep01")
    parser.add_argument("--world-bible-json", default="")
    parser.add_argument("--script-md", default="")
    parser.add_argument("--train-chars", default="")
    parser.add_argument("--dataset-steps", type=int, default=24)
    parser.add_argument("--dataset-batch-size", type=int, default=4)
    parser.add_argument("--image-model", default=str(Path.home() / "cinema-models" / "flux-kontext"))
    parser.add_argument("--video-model", default=str(Path.home() / "cinema-models" / "wan2.2-i2v-a14b"))
    parser.add_argument(
        "--video-backend",
        default="wan22",
        choices=["wan22", "rwkv_hybrid", "rwkv_pure"],
        help="Video generation backend: wan22 baseline, rwkv_hybrid (3:1 fused), or rwkv_pure (100%% RWKV-7).",
    )
    parser.add_argument("--rwkv-checkpoint", default="", help="Optional path to trained rwkv_video_fusion.safetensors or dir.")
    parser.add_argument("--rwkv-kernel", default="auto", choices=["auto", "fla", "triton", "torch"])
    parser.add_argument("--compile-video", action="store_true", help="Enable torch.compile on the video backbone.")
    parser.add_argument(
        "--keep-resident",
        action="store_true",
        help="Keep keyframe model resident on 96GB GPUs instead of unloading before video stage.",
    )
    parser.add_argument(
        "--use-cpp-engine",
        action="store_true",
        help="Opt-in legacy C++ Protobuf/SHM engine server (default: direct Python-native zero-PPM path).",
    )
    parser.add_argument(
        "--gpu-ids",
        default="auto",
        help="Comma-separated GPU IDs (e.g. '2') or 'auto' to pick GPUs with >=40GB free VRAM on shared servers.",
    )
    parser.add_argument("--lora-steps", type=int, default=40)
    parser.add_argument("--lora-lr", type=float, default=6e-5)
    parser.add_argument("--train-batch-size", type=int, default=4)
    parser.add_argument("--wan-lora-steps", type=int, default=0, help="Opt-in Wan2.2 post-render LoRA self-training steps.")
    parser.add_argument("--wan-steps", type=int, default=20)
    parser.add_argument("--wan-max-frames", type=int, default=49)
    parser.add_argument("--wan-batch-size", type=int, default=1)
    parser.add_argument("--wan-train-batch-size", type=int, default=2)
    parser.add_argument("--wan-train-frames", type=int, default=33)
    parser.add_argument("--init-from-config", action="store_true")
    parser.add_argument("--reuse-loras", action="store_true")
    parser.add_argument("--train-missing-loras", action="store_true")
    parser.add_argument("--only-shots", default="")
    parser.add_argument("--skip-animatic", action="store_true")
    parser.add_argument("--skip-final", action="store_true")
    parser.add_argument("--skip-wan-lora", action="store_true")
    args = parser.parse_args()

    import torch

    is_rocm = getattr(torch.version, "hip", None) is not None
    active_profile = BackendProfile.ROCM_MI250_8GCD_BF16 if is_rocm else BackendProfile.CUDA_PRO6000_4X
    selected_gpu_ids = select_available_gpu_ids(args.gpu_ids, min_free_gb=40.0)
    if not selected_gpu_ids:
        raise RuntimeError("No CUDA/ROCm GPUs detected")
    num_gpus = len(selected_gpu_ids)
    child_env = os.environ.copy()
    if is_rocm:
        if "HIP_VISIBLE_DEVICES" not in os.environ and "ROCR_VISIBLE_DEVICES" not in os.environ:
            child_env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in selected_gpu_ids)
    else:
        if "CUDA_VISIBLE_DEVICES" not in os.environ:
            child_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in selected_gpu_ids)

    args.image_model = str(Path(args.image_model).expanduser())
    args.video_model = str(Path(args.video_model).expanduser())

    t_total0 = time.perf_counter()
    assets_dir = ROOT_DIR / "assets"
    proj_dir = ROOT_DIR / "projects" / args.project_id
    proj_dir.mkdir(parents=True, exist_ok=True)

    default_wb = ROOT_DIR / "projects" / "chronolith" / "world" / "world_bible.json"
    if args.world_bible_json:
        world = WorldBible.model_validate_json(Path(args.world_bible_json).read_text(encoding="utf-8"))
    elif default_wb.exists():
        world = WorldBible.model_validate_json(default_wb.read_text(encoding="utf-8"))
    else:
        world = create_default_demo_world_bible()
    (proj_dir / "world_bible.json").write_text(world.model_dump_json(indent=2), encoding="utf-8")

    registry, brief = world.compile_to_assets_and_brief(
        assets_dir=assets_dir,
        project_id=args.project_id,
        title=args.title,
        project_snapshot_dir=proj_dir,
    )
    style_id = f"style_{args.project_id.replace('/', '_')}"
    if args.script_md:
        script_text = Path(args.script_md).read_text(encoding="utf-8")
        beats = parse_markdown_script(
            script_text,
            default_scene_asset_id=world.scenes[0].scene_id,
        )
        storyboard = compile_script_to_storyboard(
            project_id=args.project_id,
            title=args.title,
            beats_spec=beats,
            registry=registry,
            project_dir=proj_dir,
            style_asset_id=style_id,
            fps=24,
            backend_profile=active_profile,
            tts_provider=EdgeTTSProvider(),
            bgm_asset_id=world.worldview.bgm_preset,
        )
    else:
        storyboard = compile_zero_to_storyboard(
            brief=brief,
            registry=registry,
            project_dir=proj_dir,
            style_asset_id=style_id,
            fps=24,
            backend_profile=active_profile,
            tts_provider=EdgeTTSProvider(),
            bgm_asset_id=world.worldview.bgm_preset,
        )
    storyboard.save_json(proj_dir / "storyboard.json")

    char_by_id = {c.character_id: c for c in world.characters}
    if args.train_chars.strip():
        selected_char_ids = [cid.strip() for cid in args.train_chars.split(",") if cid.strip()]
    else:
        selected_char_ids = [world.characters[0].character_id]

    neg_prompt = registry.styles[style_id].negative_prompt
    torchrun_bin = str(Path(sys.executable).parent / "torchrun")
    ds_perfs = {}
    lora_train_metrics = {}
    trained_lora_paths: list[Path] = []
    img_kind = detect_image_pipeline_kind(args.image_model)

    if img_kind == "flux_kontext":
        for cid in selected_char_ids:
            ds_perfs[cid] = {"mode": "flux_kontext_reference_locked"}
            lora_train_metrics[cid] = {"mode": "flux_kontext_reference_locked"}
    else:
        for cid in selected_char_ids:
            if cid not in char_by_id:
                raise KeyError(f"Requested --train-chars character_id not found in WorldBible: {cid}")
            char_prof = char_by_id[cid]
            trig = char_prof.resolved_trigger()
            trained_lora_path = assets_dir / "characters" / f"lora_{trig}.safetensors"

            if args.reuse_loras or (args.train_missing_loras and trained_lora_path.exists()):
                if trained_lora_path.exists():
                    trained_lora_paths.append(trained_lora_path)
                ds_perfs[cid] = {"reused": True}
                lora_train_metrics[cid] = {"reused": True, "output_lora": str(trained_lora_path)}
                continue

            ds_dir = proj_dir / "training" / f"char_{trig}"
            ds_manifest = build_character_lora_dataset(char_prof, world, ds_dir)

            c_ds_perf = generate_character_dataset_4gpu(
                samples=[s.model_dump() for s in ds_manifest.samples],
                negative_prompt=neg_prompt,
                model_id=args.image_model,
                num_gpus=num_gpus,
                width=1024,
                height=1024,
                steps=args.dataset_steps,
                batch_size=args.dataset_batch_size,
                init_from_config=args.init_from_config,
                gpu_ids=selected_gpu_ids,
            )
            ds_perfs[cid] = c_ds_perf

            metrics_path = proj_dir / "training" / f"training_metrics_{trig}.json"
            train_cmd = [
                torchrun_bin,
                f"--nproc_per_node={num_gpus}",
                str(ROOT_DIR / "training" / "train_character_lora.py"),
                "--model-id",
                args.image_model,
                "--dataset-dir",
                str(ds_dir),
                "--output-lora",
                str(trained_lora_path),
                "--metrics-out",
                str(metrics_path),
                "--steps",
                str(args.lora_steps),
                "--lr",
                str(args.lora_lr),
                "--batch-size",
                str(args.train_batch_size),
                "--rank",
                "16",
                "--resolution",
                "1024",
            ]
            if args.init_from_config:
                train_cmd.append("--init-from-config")

            nccl_mode, _ = _run_torchrun_4gpu(train_cmd, child_env, is_rocm=is_rocm)
            c_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            c_metrics["nccl_mode"] = nccl_mode
            lora_train_metrics[cid] = c_metrics
            trained_lora_paths.append(trained_lora_path)

    only_shot_set = (
        {sid.strip() for sid in args.only_shots.split(",") if sid.strip()}
        if args.only_shots.strip()
        else None
    )

    ds_perf = ds_perfs[selected_char_ids[0]] if len(selected_char_ids) == 1 else ds_perfs
    train_metrics = lora_train_metrics[selected_char_ids[0]] if len(selected_char_ids) == 1 else lora_train_metrics

    is_rocm = getattr(torch.version, "hip", None) is not None
    if args.use_cpp_engine:
        server_bin = ROOT_DIR / "engine" / ("build-rocm" if is_rocm else "build-cuda") / "cinema_engine_server"
        if not server_bin.exists():
            raise FileNotFoundError(f"C++ engine binary missing: {server_bin}")
        sock_path: Path | None = Path("/tmp/cinema_engine_cuda_e2e.sock")
        engine_ctx = EngineProcessManager(
            server_bin,
            sock_path,
            topology="rocm_mi250_8gcd_bf16" if is_rocm else "cuda_pro6000_4x",
        )
    else:
        sock_path = None
        engine_ctx = nullcontext(None)

    with engine_ctx:
        if sock_path is not None:
            with EngineIpcClient(sock_path) as probe:
                ci = probe.get_cluster_info()
                cluster_dict = {
                    "backend": ci.backend.name,
                    "engine_version": ci.engine_version,
                    "devices": [
                        {"logical_id": d.logical_id, "name": d.name, "total_vram_mb": d.total_vram_mb}
                        for d in ci.devices
                    ],
                }
        else:
            cluster_dict = {
                "backend": "ROCM_PYTHON_NATIVE" if is_rocm else "CUDA_PYTHON_NATIVE",
                "engine_version": f"pytorch-{torch.__version__}",
                "devices": [
                    {
                        "logical_id": gid,
                        "name": torch.cuda.get_device_name(gid),
                        "total_vram_mb": int(torch.cuda.get_device_properties(gid).total_memory // (1024 * 1024)),
                    }
                    for gid in selected_gpu_ids
                ],
            }

        rwkv_ckpt_opt = str(Path(args.rwkv_checkpoint).expanduser()) if args.rwkv_checkpoint.strip() else None

        if args.skip_animatic:
            anim_summary = None
            anim_perf = {"skipped": True}
            anim_post = None
        else:
            anim_summary, anim_perf = render_storyboard_4gpu(
                storyboard=storyboard,
                socket_path=sock_path,
                project_dir=proj_dir,
                stage=RenderStage.ANIMATIC,
                image_model_id=args.image_model,
                video_model_id=args.video_model,
                lora_paths=trained_lora_paths,
                num_gpus=num_gpus,
                only_shot_ids=only_shot_set,
                init_from_config=args.init_from_config,
                video_backend=args.video_backend,
                rwkv_checkpoint=rwkv_ckpt_opt,
                rwkv_kernel=args.rwkv_kernel,
                compile_video=args.compile_video,
                keep_image_model_resident=args.keep_resident,
                gpu_ids=selected_gpu_ids,
            )
            anim_post = master_project_video(
                storyboard=storyboard,
                run_summary=anim_summary,
                project_dir=proj_dir,
                stage=RenderStage.ANIMATIC,
                execute_ffmpeg=True,
            )

        final_perf = {}
        final_post_dict = {}
        wan_train_metrics = {}
        wan_ds_jsonl = None
        rwkv_datalake_manifest = None
        final_summary = anim_summary

        if not args.skip_final:
            final_summary, final_perf = render_storyboard_4gpu(
                storyboard=storyboard,
                socket_path=sock_path,
                project_dir=proj_dir,
                stage=RenderStage.FINAL,
                image_model_id=args.image_model,
                video_model_id=args.video_model,
                lora_paths=trained_lora_paths,
                num_gpus=num_gpus,
                wan_steps=args.wan_steps,
                wan_max_frames=args.wan_max_frames,
                wan_batch_size=args.wan_batch_size,
                only_shot_ids=only_shot_set,
                init_from_config=args.init_from_config,
                video_backend=args.video_backend,
                rwkv_checkpoint=rwkv_ckpt_opt,
                rwkv_kernel=args.rwkv_kernel,
                compile_video=args.compile_video,
                keep_image_model_resident=args.keep_resident,
                gpu_ids=selected_gpu_ids,
            )
            failed_final_shots = [
                r.shot_id
                for r in final_summary.results
                if (not r.qc_report.passed or r.needs_human_review)
            ]
            final_post = master_project_video(
                storyboard=storyboard,
                run_summary=final_summary,
                project_dir=proj_dir,
                stage=RenderStage.FINAL,
                execute_ffmpeg=True,
                allow_failed_qc=bool(failed_final_shots),
                raise_on_failure=True,
            )
            final_post_dict = final_post.model_dump(mode="json")

            rwkv_datalake_manifest = export_rwkv_datalake_manifest(
                storyboard=storyboard,
                run_summary=final_summary,
                out_dir=proj_dir / "rwkv_datalake",
                source_model=args.video_model,
                verify_media=True,
            )

            wan_ds_jsonl = build_wan22_video_dataset(
                storyboard=storyboard,
                clip_paths=[r.artifact_path for r in final_summary.results],
                out_dir=proj_dir / "training" / "wan22_dataset",
                run_summary=final_summary,
                require_existing=True,
            )

            if args.wan_lora_steps > 0 and not args.skip_wan_lora and args.video_backend == "wan22":
                wan_lora_out = assets_dir / "characters" / "lora_wan22_low_noise.safetensors"
                wan_metrics_out = proj_dir / "training" / "wan22_training_metrics.json"
                wan_cmd = [
                    torchrun_bin,
                    f"--nproc_per_node={num_gpus}",
                    str(ROOT_DIR / "training" / "train_wan22_lora.py"),
                    "--model-id",
                    args.video_model,
                    "--train-jsonl",
                    str(wan_ds_jsonl),
                    "--output-lora",
                    str(wan_lora_out),
                    "--metrics-out",
                    str(wan_metrics_out),
                    "--expert",
                    "low_noise",
                    "--steps",
                    str(args.wan_lora_steps),
                    "--batch-size",
                    str(args.wan_train_batch_size),
                    "--max-frames",
                    str(args.wan_train_frames),
                    "--rank",
                    "16",
                ]
                if args.init_from_config:
                    wan_cmd.append("--init-from-config")
                _run_torchrun_4gpu(wan_cmd, child_env, is_rocm=is_rocm)
                wan_train_metrics = json.loads(wan_metrics_out.read_text(encoding="utf-8"))

    total_wall_sec = round(time.perf_counter() - t_total0, 2)
    report = {
        "project_id": args.project_id,
        "video_backend": args.video_backend,
        "rwkv_checkpoint": rwkv_ckpt_opt,
        "weight_mode": "exact_arch_from_config_benchmark" if args.init_from_config else "pretrained_safetensors",
        "total_wall_sec": total_wall_sec,
        "cluster": cluster_dict,
        "dataset_generation": ds_perf,
        "lora_self_training": train_metrics,
        "animatic_stage": anim_perf,
        "animatic_post": anim_post.model_dump(mode="json") if anim_post is not None else {},
        "final_stage": final_perf,
        "final_post": final_post_dict,
        "wan22_dataset_jsonl": str(wan_ds_jsonl) if wan_ds_jsonl else None,
        "wan22_lora_self_training": wan_train_metrics,
        "rwkv_datalake_manifest": str(rwkv_datalake_manifest) if rwkv_datalake_manifest else None,
        "qc_passed": sum(1 for r in final_summary.results if r.qc_report.passed) if final_summary is not None else 0,
        "qc_total": len(final_summary.results) if final_summary is not None else 0,
    }
    report_path = proj_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
