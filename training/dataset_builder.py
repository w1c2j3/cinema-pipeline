"""Dataset builders for Character Image LoRA and Wan 2.2 Video LoRA self-training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, List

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


def build_wan22_video_dataset(
    storyboard: Storyboard,
    clip_paths: List[Path | str],
    out_dir: Path | str,
) -> Path:
    """Export `train.jsonl` compatible with Wan 2.2 High-Noise / Low-Noise LoRA trainers."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    jsonl_path = root / "train.jsonl"

    rows: List[str] = []
    for shot, clip in zip(storyboard.shots, clip_paths):
        expert = "high_noise" if shot.shot_type.value == "action" else "low_noise"
        sample = Wan22VideoSample(
            video=str(Path(clip).resolve()),
            prompt=f"{shot.prompt}, {shot.camera.movement} camera motion",
            fps=storyboard.project_meta.fps,
            seconds=round(shot.duration_ms / 1000.0, 2),
            resolution=f"{storyboard.project_meta.width}x{storyboard.project_meta.height}",
            expert_target=expert,
        )
        rows.append(sample.model_dump_json())

    jsonl_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return jsonl_path


def export_rwkv_datalake_manifest(
    storyboard: Storyboard,
    run_summary: StageRunSummary,
    out_dir: Path | str,
    source_model: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
) -> Path:
    """Export QC-passed shots as an RWKV Data Flywheel manifest for future 3D-VAE / distillation training."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.jsonl"

    by_shot = {s.shot_id: s for s in storyboard.shots}
    cue_by_id = {c.cue_id: c for c in storyboard.audio_timeline.dialogue_cues}
    style_obj = storyboard.asset_registry.styles.get(storyboard.project_meta.style_asset_id)
    style_prefix = getattr(style_obj, "base_prompt_prefix", "") if style_obj else ""
    style_desc = (
        style_prefix.strip()
        if style_prefix.strip()
        else "cinematic stylized 3D anime cutscene render, lineless PBR shaders, coherent lighting"
    )
    video_neg = (
        "blinding light, flashing, exposure flicker, lens flare, glowing particles, sparks, "
        "morphing, distorted face, static frozen image, slideshow, watermark, blurry"
    )
    rows: List[str] = []

    for res in run_summary.results:
        if not res.qc_report.passed:
            continue
        shot = by_shot.get(res.shot_id)
        if shot is None:
            continue
        dialogue_texts = []
        for actor in shot.actors:
            for cid in actor.dialogue_cue_ids:
                if cid in cue_by_id:
                    dialogue_texts.append(cue_by_id[cid].text)
        artifact = Path(res.artifact_path)
        keyframe_png = artifact.parent / f"{shot.shot_id}_keyframe.png"
        if shot.motion_prompt and shot.motion_prompt.strip():
            vid_prompt = f"{shot.motion_prompt.strip()}, consistent lighting, steady exposure, no flicker, no glare"
        else:
            vid_prompt = (
                f"{style_desc}, {shot.camera.movement} camera motion, "
                "natural subtle character movement and blinking, consistent lighting, "
                "steady exposure, no flicker, no glare"
            )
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
            "video_negative_prompt": video_neg,
            "camera": shot.camera.model_dump(mode="json"),
            "actor_ids": [a.character_id for a in shot.actors],
            "dialogue_text": " ".join(dialogue_texts) if dialogue_texts else None,
            "duration_ms": shot.duration_ms,
            "frame_count": shot.frame_count,
            "fps": storyboard.project_meta.fps,
            "resolution": f"{storyboard.project_meta.width}x{storyboard.project_meta.height}",
            "keyframe_path": str(keyframe_png),
            "clip_path": str(artifact),
            "qc_passed": res.qc_report.passed,
            "qc_score": res.qc_report.score,
            "qc_metrics": res.qc_report.metrics,
            "source_model": source_model,
            "ready_for_rwkv_vae_encode": True,
        }
        rows.append(json.dumps(record, ensure_ascii=False))

    manifest_path.write_text(("\n".join(rows) + "\n") if rows else "", encoding="utf-8")
    return manifest_path
