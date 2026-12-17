"""Dataset builders for Character Image LoRA and Wan 2.2 Video LoRA self-training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from pydantic import BaseModel, Field

from schemas.storyboard import Storyboard
from schemas.world_bible import CharacterProfile, WorldBible

if TYPE_CHECKING:
    from workers.scheduler import StageRunSummary


class CharacterDatasetSample(BaseModel):
    image_path: str
    caption: str
    view_angle: str
    lighting: str


class CharacterDatasetManifest(BaseModel):
    character_id: str
    trigger_token: str
    dataset_dir: str
    samples: List[CharacterDatasetSample] = Field(default_factory=list)


class Wan22VideoSample(BaseModel):
    video: str
    prompt: str
    fps: int = 24
    seconds: float = 3.0
    resolution: str = "1280x704"
    expert_target: str = "low_noise"


DEFAULT_TRAINING_VIEWS = [
    ("front_portrait", "portrait, upper body, looking at viewer, calm gaze", "neutral studio rim light"),
    ("three_quarter_left", "three-quarter view, upper body, slight breeze in hair", "cyan neon backlight"),
    ("three_quarter_right", "three-quarter profile, medium shot, determined expression", "warm lantern side light"),
    ("cowboy_shot_front", "cowboy shot, standing pose, balanced stance, full outfit visible", "rainy rooftop night light"),
    ("back_turn_shot", "cowboy shot, looking back over shoulder, coat flowing in wind", "dramatic moonlight"),
    ("dynamic_gesture", "upper body, dynamic stance, hand gesture, dramatic rim framing", "high contrast sparks"),
    ("side_profile", "side profile, close-up face, sharp jawline", "soft dusk backlight"),
    ("low_angle_medium", "low angle, medium shot, confident gaze", "cyberpunk skyline glow"),
    ("expression_intense", "close-up face, narrowed eyes, intense focus", "harsh top-down key light"),
    ("expression_calm", "medium shot, relaxed shoulders, subtle calm expression", "cool overcast ambient light"),
    ("snow_closeup", "portrait, outdoors in wind and snow, subtle breath mist", "neon magenta reflection"),
    ("dusk_medium", "cowboy shot, atmospheric winter mist, composed posture", "golden dusk lantern glow"),
    ("seated_table_left", "upper body, seated at wooden table, leaning slightly forward", "warm tungsten lamp"),
    ("seated_profile_right", "medium shot, seated indoors, hand resting on ledger", "amber gaslight"),
    ("dutch_angle_action", "cowboy shot, slight dutch angle, windblown coat", "pale winter sunbeams"),
    ("close_profile_warm", "portrait, three-quarter view, warm rim lighting", "warm hearthlight"),
]


def build_character_lora_dataset(
    character: CharacterProfile,
    world: WorldBible,
    dataset_dir: Path | str,
    image_paths: List[Path | str] | None = None,
) -> CharacterDatasetManifest:
    """Create `metadata.jsonl` + planned prompts for character LoRA self-training."""
    out_dir = Path(dataset_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trig = character.resolved_trigger()
    anchor = character.build_prompt_anchor()

    samples: List[CharacterDatasetSample] = []
    custom_lights = list(world.worldview.training_lighting_palette or [])
    pose_overrides = {
        "cowboy_shot_front": "cowboy shot, standing pose, balanced stance, full outfit visible",
        "low_angle_medium": "low angle, medium shot, confident gaze, atmospheric background",
    }
    for idx, (view_tag, pose_desc, light_desc) in enumerate(DEFAULT_TRAINING_VIEWS):
        if image_paths is not None and idx < len(image_paths):
            img_p = Path(image_paths[idx])
        else:
            img_p = out_dir / f"{trig}_{idx:02d}_{view_tag}.png"
        effective_pose = pose_overrides.get(view_tag, pose_desc) if custom_lights else pose_desc
        effective_light = custom_lights[idx % len(custom_lights)] if custom_lights else light_desc
        caption = (
            f"masterpiece, high score, great score, absurdres, solo, {anchor}, "
            f"{effective_pose}, {effective_light}, {world.worldview.visual_tone}"
        )
        samples.append(
            CharacterDatasetSample(
                image_path=str(img_p),
                caption=caption,
                view_angle=view_tag,
                lighting=effective_light,
            )
        )

    jsonl_path = out_dir / "metadata.jsonl"
    jsonl_path.write_text(
        "\n".join(s.model_dump_json() for s in samples) + "\n",
        encoding="utf-8",
    )
    manifest = CharacterDatasetManifest(
        character_id=character.character_id,
        trigger_token=trig,
        dataset_dir=str(out_dir),
        samples=samples,
    )
    (out_dir / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


from qc_and_post.media_probe import VIDEO_EXTENSIONS, probe_media_file


def _probe_video_media_info(path: Path) -> Optional[Dict[str, Any]]:
    """Probe raw video clip via unified `probe_media_file`; return None unless strictly valid."""
    res = probe_media_file(path, is_video=True)
    if not res.is_valid:
        return None
    return {
        "fps": int(round(res.fps)) if (res.fps and res.fps > 0) else None,
        "width": res.width,
        "height": res.height,
        "frame_count": res.frame_count,
        "duration_sec": res.duration_sec,
        "file_fingerprint": res.file_fingerprint,
    }


def build_wan22_video_dataset(
    storyboard: Storyboard,
    clip_paths: List[Path | str] | Dict[str, Path | str],
    out_dir: Path | str,
    *,
    run_summary: Optional[StageRunSummary] = None,
    require_existing: bool = False,
) -> Path:
    """Export `train.jsonl` compatible with Wan 2.2 High-Noise / Low-Noise LoRA trainers.

    When `run_summary` is provided, matches clips strictly by `shot_id`, excludes QC-failed
    or non-video (e.g. fallback PNG) artifacts, and never misaligns prompts with clips.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "train.jsonl"

    video_exts = VIDEO_EXTENSIONS
    rows: List[str] = []

    if run_summary is not None:
        res_by_id = {r.shot_id: r for r in run_summary.results}
        for shot in storyboard.shots:
            res = res_by_id.get(shot.shot_id)
            if res is None or not res.qc_report.passed or res.needs_human_review:
                continue
            clip_p = Path(res.artifact_path)
            if clip_p.suffix.lower() not in video_exts:
                continue
            probed = _probe_video_media_info(clip_p)
            if require_existing and probed is None:
                continue
            if clip_p.exists() and probed is None:
                # Reject unreadable/corrupt/truncated video files even when require_existing=False
                continue
            src_fps = (
                (probed["fps"] if probed and probed.get("fps") else None)
                or res.source_fps
                or storyboard.project_meta.fps
            )
            src_w = (probed["width"] if probed and probed.get("width") else None) or res.source_width or storyboard.project_meta.width
            src_h = (probed["height"] if probed and probed.get("height") else None) or res.source_height or storyboard.project_meta.height
            expert = "high_noise" if shot.shot_type.value == "action" else "low_noise"
            sample = Wan22VideoSample(
                video=str(clip_p.resolve()),
                prompt=res.video_prompt or f"{shot.prompt}, {shot.camera.movement} camera motion",
                fps=int(src_fps),
                seconds=round(shot.duration_ms / 1000.0, 2),
                resolution=f"{int(src_w)}x{int(src_h)}",
                expert_target=expert,
            )
            rows.append(sample.model_dump_json())
    elif isinstance(clip_paths, dict):
        for shot in storyboard.shots:
            if shot.shot_id not in clip_paths:
                continue
            clip_p = Path(clip_paths[shot.shot_id])
            if clip_p.suffix.lower() not in video_exts:
                continue
            if require_existing and _probe_video_media_info(clip_p) is None:
                continue
            expert = "high_noise" if shot.shot_type.value == "action" else "low_noise"
            sample = Wan22VideoSample(
                video=str(clip_p.resolve()),
                prompt=f"{shot.prompt}, {shot.camera.movement} camera motion",
                fps=storyboard.project_meta.fps,
                seconds=round(shot.duration_ms / 1000.0, 2),
                resolution=f"{storyboard.project_meta.width}x{storyboard.project_meta.height}",
                expert_target=expert,
            )
            rows.append(sample.model_dump_json())
    else:
        for shot, clip in zip(storyboard.shots, clip_paths):
            clip_p = Path(clip)
            if clip_p.suffix.lower() not in video_exts:
                continue
            if require_existing and _probe_video_media_info(clip_p) is None:
                continue
            expert = "high_noise" if shot.shot_type.value == "action" else "low_noise"
            sample = Wan22VideoSample(
                video=str(clip_p.resolve()),
                prompt=f"{shot.prompt}, {shot.camera.movement} camera motion",
                fps=storyboard.project_meta.fps,
                seconds=round(shot.duration_ms / 1000.0, 2),
                resolution=f"{storyboard.project_meta.width}x{storyboard.project_meta.height}",
                expert_target=expert,
            )
            rows.append(sample.model_dump_json())

    jsonl_path.write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    return jsonl_path


def export_rwkv_datalake_manifest(
    storyboard: Storyboard,
    run_summary: StageRunSummary,
    out_dir: Path | str,
    source_model: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    *,
    verify_media: bool = False,
) -> Path:
    """Export QC-passed shots as an RWKV Data Flywheel manifest for future 3D-VAE / distillation training.

    Uses unified `probe_media_file` when `verify_media=True` (rejecting missing, empty, or
    undecodable files) and prefers the exact prompt recorded during rendering when available.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.jsonl"

    by_shot = {s.shot_id: s for s in storyboard.shots}
    cue_by_id = {c.cue_id: c for c in storyboard.audio_timeline.dialogue_cues}
    style_obj = storyboard.asset_registry.styles.get(storyboard.project_meta.style_asset_id)
    style_prefix = getattr(style_obj, "prompt_prefix", "") or getattr(style_obj, "base_prompt_prefix", "") if style_obj else ""
    style_desc = (
        style_prefix.strip()
        if style_prefix.strip()
        else "cinematic stylized 3D anime cutscene render, lineless PBR shaders, coherent lighting"
    )
    default_video_neg = (
        "blinding light, flashing, exposure flicker, lens flare, glowing particles, sparks, "
        "morphing, distorted face, static frozen image, slideshow, watermark, blurry"
    )
    rows: List[str] = []

    for res in run_summary.results:
        if not res.qc_report.passed or res.needs_human_review:
            continue
        shot = by_shot.get(res.shot_id)
        if shot is None:
            continue
        artifact = Path(res.artifact_path)
        is_vid = artifact.suffix.lower() in VIDEO_EXTENSIONS
        probe_res = probe_media_file(artifact, is_video=is_vid)
        if verify_media and not probe_res.is_valid:
            # Strict mode rejects missing, empty, undecodable, or unverified artifacts
            continue
        if not verify_media and artifact.exists() and not probe_res.is_valid:
            # Even in non-strict metadata mode, never admit an existing empty/corrupt file
            continue
        probed = (
            {
                "fps": int(round(probe_res.fps)) if (probe_res.fps and probe_res.fps > 0) else None,
                "width": probe_res.width,
                "height": probe_res.height,
                "frame_count": probe_res.frame_count,
            }
            if probe_res.is_valid
            else None
        )

        dialogue_texts = []
        for actor in shot.actors:
            for cid in actor.dialogue_cue_ids:
                if cid in cue_by_id:
                    dialogue_texts.append(cue_by_id[cid].text)
        keyframe_png = artifact.parent / f"{shot.shot_id}_keyframe.png"
        if res.video_prompt and res.video_prompt.strip():
            vid_prompt = res.video_prompt.strip()
        elif shot.motion_prompt and shot.motion_prompt.strip():
            vid_prompt = f"{shot.motion_prompt.strip()}, consistent lighting, steady exposure, no flicker, no glare"
        else:
            vid_prompt = (
                f"{style_desc}, {shot.camera.movement} camera motion, "
                "natural subtle character movement and blinking, consistent lighting, "
                "steady exposure, no flicker, no glare"
            )
        vid_neg = (res.video_negative_prompt or "").strip() or default_video_neg

        # Resolve true raw source clip parameters vs project delivery parameters
        src_fps = (
            (probed["fps"] if probed and probed.get("fps") else None)
            or res.source_fps
            or (
                int(round(res.qc_report.metrics["native_fps"]))
                if res.qc_report.metrics.get("native_fps", 0.0) > 0
                else None
            )
            or storyboard.project_meta.fps
        )
        src_w = (probed["width"] if probed and probed.get("width") else None) or res.source_width or storyboard.project_meta.width
        src_h = (probed["height"] if probed and probed.get("height") else None) or res.source_height or storyboard.project_meta.height
        src_frames = (
            (probed["frame_count"] if probed and probed.get("frame_count") else None)
            or res.source_frame_count
            or (
                int(round(res.qc_report.metrics["total_frames"]))
                if res.qc_report.metrics.get("total_frames", 0.0) > 0
                else None
            )
            or shot.frame_count
        )
        src_res_str = f"{int(src_w)}x{int(src_h)}"
        delivery_res_str = f"{storyboard.project_meta.width}x{storyboard.project_meta.height}"

        record = {
            "project_id": storyboard.project_meta.project_id,
            "shot_id": shot.shot_id,
            "shot_index": shot.index,
            "shot_type": shot.shot_type.value,
            "scene_asset_id": shot.scene_asset_id,
            "prompt": shot.prompt,
            "motion_prompt": shot.motion_prompt,
            "video_prompt": vid_prompt,
            "negative_prompt": shot.negative_prompt,
            "video_negative_prompt": vid_neg,
            "camera": shot.camera.model_dump(mode="json"),
            "actor_ids": [a.character_id for a in shot.actors],
            "dialogue_text": " ".join(dialogue_texts) if dialogue_texts else None,
            "duration_ms": shot.duration_ms,
            # Raw source clip parameters (used by pre-encoders & bucketed trainers)
            "frame_count": int(src_frames),
            "fps": int(src_fps),
            "resolution": src_res_str,
            "source_frame_count": int(src_frames),
            "source_fps": int(src_fps),
            "source_resolution": src_res_str,
            # Project delivery parameters
            "delivery_frame_count": shot.frame_count,
            "delivery_fps": storyboard.project_meta.fps,
            "delivery_resolution": delivery_res_str,
            "keyframe_path": str(keyframe_png),
            "clip_path": str(artifact),
            "qc_passed": res.qc_report.passed,
            "qc_score": res.qc_report.score,
            "qc_metrics": res.qc_report.metrics,
            "source_model": res.model_id or source_model,
            "video_backend": res.video_backend or "unknown",
            "rwkv_checkpoint": res.rwkv_checkpoint,
            "ready_for_rwkv_vae_encode": True,
        }
        rows.append(json.dumps(record, ensure_ascii=False))

    manifest_path.write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    return manifest_path
