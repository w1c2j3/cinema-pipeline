"""End-to-end CLI orchestrating all 3 ingestion tracks, C++ engine rendering, QC, and post."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from assets.bootstrap import bootstrap_global_assets
from ingestion.manga_track import MangaPanelSpec, compile_manga_to_storyboard
from ingestion.script_track import compile_script_to_storyboard, parse_markdown_script
from ingestion.zero_track import CreativeBrief, compile_zero_to_storyboard
from qc_and_post.lut_and_ffmpeg import master_project_video
from schemas.storyboard import BackendProfile, RenderStage, ShotType
from workers.ipc_client import EngineProcessManager
from workers.scheduler import render_storyboard_stage


def run_demo_e2e(topology: str = "rocm_mi250_8gcd_bf16") -> None:
    """Bootstrap global assets, compile all 3 tracks, run 2-stage C++ render, QC, and post."""
    assets_dir = ROOT_DIR / "assets"
    registry = bootstrap_global_assets(assets_dir)

    backend_prof = (
        BackendProfile.ROCM_MI250_8GCD_BF16
        if topology == "rocm_mi250_8gcd_bf16"
        else BackendProfile.CUDA_PRO6000_4X
    )

    # Track 1: Manga-to-Anime sample
    manga_dir = ROOT_DIR / "projects" / "demo_manga_track"
    manga_sb = compile_manga_to_storyboard(
        project_id="demo_manga_track",
        title="Neon Rain Manga Ep01",
        panels=[
            MangaPanelSpec(
                page=1,
                panel_index=1,
                scene_asset_id="scene_neon_rooftop",
                visual_summary="Akira stands on rain-soaked rooftop edge",
                shot_type=ShotType.ANIME_KEY,
                actor_ids=["char_akira"],
            ),
            MangaPanelSpec(
                page=1,
                panel_index=2,
                scene_asset_id="scene_neon_rooftop",
                visual_summary="Akira close-up speech bubble",
                shot_type=ShotType.DIALOGUE,
                speaker_character_id="char_akira",
                dialogue_bubble="目标已锁定，准备突入。",
                emotion="focused",
            ),
        ],
        registry=registry,
        project_dir=manga_dir,
        backend_profile=backend_prof,
    )
    manga_sb.save_json(manga_dir / "storyboard.json")

    # Track 2: Script-to-Cinema sample
    script_dir = ROOT_DIR / "projects" / "demo_script_track"
    sample_script = """
[SCENE: scene_shrine_alley]
[KEY] Wide shot of misty stone torii gate glowing under red lanterns.
char_ren(cold): 你迟到了三分钟。
[ACTION] Sparks clash between katana blades in narrow alley rain.
[TRANSITION] Camera whips upward into neon skyline fog.
"""
    script_beats = parse_markdown_script(sample_script, default_scene_asset_id="scene_shrine_alley")
    script_sb = compile_script_to_storyboard(
        project_id="demo_script_track",
        title="Shrine Alley Duel",
        beats_spec=script_beats,
        registry=registry,
        project_dir=script_dir,
        backend_profile=backend_prof,
    )
    script_sb.save_json(script_dir / "storyboard.json")

    # Track 3: Zero-to-Video primary E2E render project
    ep01_dir = ROOT_DIR / "projects" / "demo_anime_ep01"
    brief = CreativeBrief(
        project_id="demo_anime_ep01",
        title="Cyber Shrine Zero Ep01",
        idea="Two cybernetic exorcists clash on a rainy neon rooftop before crossing into a spirit alley",
        genre="cyberpunk_anime",
        target_platform="horizontal_anime_16_9",
        target_duration_sec=16,
    )
    ep01_sb = compile_zero_to_storyboard(
        brief=brief,
        registry=registry,
        project_dir=ep01_dir,
        backend_profile=backend_prof,
    )
    ep01_sb.save_json(ep01_dir / "storyboard.json")

    server_bin = ROOT_DIR / "engine" / "build" / "cinema_engine_server"
    sock_path = Path("/tmp/cinema_engine_demo.sock")

    with EngineProcessManager(server_bin, sock_path, topology=topology):
        animatic_summary = render_storyboard_stage(
            storyboard=ep01_sb,
            socket_path=sock_path,
            project_dir=ep01_dir,
            stage=RenderStage.ANIMATIC,
        )
        final_summary = render_storyboard_stage(
            storyboard=ep01_sb,
            socket_path=sock_path,
            project_dir=ep01_dir,
            stage=RenderStage.FINAL,
        )

    qc_summary = {
        "project_id": ep01_sb.project_meta.project_id,
        "animatic": {
            "logical_gpu_count": animatic_summary.logical_gpu_count,
            "rendered_count": animatic_summary.rendered_count,
            "cache_hits": animatic_summary.cache_hits,
            "needs_human_review": animatic_summary.needs_human_review_count,
        },
        "final": {
            "logical_gpu_count": final_summary.logical_gpu_count,
            "full_precision_bf16_locked": final_summary.full_precision_bf16_locked,
            "rendered_count": final_summary.rendered_count,
            "cache_hits": final_summary.cache_hits,
            "needs_human_review": final_summary.needs_human_review_count,
            "shots": [
                {
                    "shot_id": r.shot_id,
                    "logical_device_id": r.logical_device_id,
                    "model_id": r.model_id,
                    "precision": r.effective_precision,
                    "qc_score": r.qc_report.score,
                    "passed": r.qc_report.passed,
                    "attempts": r.attempts,
                }
                for r in final_summary.results
            ],
        },
    }
    (ep01_dir / "qc_summary.json").write_text(
        json.dumps(qc_summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    post_manifest = master_project_video(
        storyboard=ep01_sb,
        run_summary=final_summary,
        project_dir=ep01_dir,
        stage=RenderStage.FINAL,
        execute_ffmpeg=True,
    )

    print(
        json.dumps(
            {
                "tracks_validated": [
                    str(manga_dir / "storyboard.json"),
                    str(script_dir / "storyboard.json"),
                    str(ep01_dir / "storyboard.json"),
                ],
                "qc_summary": qc_summary,
                "post_manifest": post_manifest.model_dump(mode="json"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="cinema-pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo-e2e", help="Run all 3 tracks + 2-stage C++ engine demo")
    demo.add_argument(
        "--topology",
        default="rocm_mi250_8gcd_bf16",
        choices=["rocm_mi250_8gcd_bf16", "cuda_pro6000_4x"],
    )
    args = parser.parse_args()
    if args.command == "demo-e2e":
        run_demo_e2e(topology=args.topology)


if __name__ == "__main__":
    main()
