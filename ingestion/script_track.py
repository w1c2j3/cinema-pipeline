"""Track 2: Original / Fan-Made Script-to-Cinema ingestion compiler."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from ingestion.audio_first import PlannedBeat, TTSProvider, build_audio_first_timeline
from schemas.assets import AssetRegistry
from schemas.storyboard import (
    BackendProfile,
    CameraSpec,
    ProjectMeta,
    ShotSourceRef,
    ShotType,
    SourceTrack,
    Storyboard,
)


class ScriptBeatSpec(BaseModel):
    """Structured screenplay beat mapped to a renderable anime/cinema shot."""

    scene_id: str
    beat_index: int = Field(..., ge=1)
    scene_asset_id: str
    shot_type: ShotType
    visual_action: str
    speaker_character_id: Optional[str] = None
    dialogue: Optional[str] = None
    emotion: str = "neutral"
    actor_ids: List[str] = Field(default_factory=list)
    camera_movement: str = "dolly_in"
    min_duration_ms: int = 2000
    motion_prompt: str = ""
    chain_from_prev: bool = False


_SCENE_RE = re.compile(r"^\[SCENE:\s*([^\]]+)\]$", re.IGNORECASE)
_MOTION_RE = re.compile(r"^\[MOTION\]\s*(.+)$", re.IGNORECASE)
_TAG_RE = re.compile(r"^\[(CHAIN(?:\s+(?:ACTION|KEY|TRANSITION))?|ACTION|KEY|TRANSITION)(?::\s*([^\]]+))?\]\s*(.+)$", re.IGNORECASE)
_DIAL_RE = re.compile(r"^([a-zA-Z0-9_]+)(?:\(([^)]+)\))?:\s*(.+)$")


def parse_markdown_script(
    script_text: str,
    default_scene_asset_id: str,
) -> List[ScriptBeatSpec]:
    """Parse lightweight Markdown screenplay lines into `ScriptBeatSpec` list."""
    beats: List[ScriptBeatSpec] = []
    current_scene = default_scene_asset_id
    scene_counter = 0
    beat_idx = 0

    for raw in script_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m_scene = _SCENE_RE.match(line)
        if m_scene:
            current_scene = m_scene.group(1).strip()
            scene_counter += 1
            continue

        m_motion = _MOTION_RE.match(line)
        if m_motion:
            if not beats:
                raise ValueError("[MOTION] line must follow a shot or dialogue line.")
            beats[-1].motion_prompt = m_motion.group(1).strip()
            continue

        m_tag = _TAG_RE.match(line)
        if m_tag:
            beat_idx += 1
            raw_tag = m_tag.group(1).upper()
            chain_from_prev = raw_tag.startswith("CHAIN")
            tag = raw_tag.replace("CHAIN", "").strip() or "ACTION"
            raw_actors = (m_tag.group(2) or "").strip()
            actor_ids = [a.strip() for a in raw_actors.split(",") if a.strip()] if raw_actors else []
            desc = m_tag.group(3).strip()
            shot_type = {
                "ACTION": ShotType.ACTION,
                "KEY": ShotType.ANIME_KEY,
                "TRANSITION": ShotType.TRANSITION,
            }[tag]
            beats.append(
                ScriptBeatSpec(
                    scene_id=f"sc_{max(1, scene_counter):02d}",
                    beat_index=beat_idx,
                    scene_asset_id=current_scene,
                    shot_type=shot_type,
                    visual_action=desc,
                    actor_ids=actor_ids,
                    camera_movement="whip_pan" if shot_type == ShotType.ACTION else "slow_push",
                    min_duration_ms=2500 if shot_type == ShotType.ACTION else 1800,
                    chain_from_prev=chain_from_prev,
                )
            )
            continue

        m_dial = _DIAL_RE.match(line)
        if m_dial:
            beat_idx += 1
            char_id = m_dial.group(1).strip()
            paren = (m_dial.group(2) or "neutral").strip()
            chain_from_prev = False
            if "|" in paren:
                parts = [p.strip() for p in paren.split("|")]
                emotion = parts[0] or "neutral"
                stage_parts = []
                for p in parts[1:]:
                    if p.lower() == "chain":
                        chain_from_prev = True
                    elif p:
                        stage_parts.append(p)
                visual_action = ", ".join(stage_parts) or f"{char_id} speaks with {emotion} expression"
            else:
                emotion = paren or "neutral"
                visual_action = f"{char_id} speaks with {emotion} expression"
            text = m_dial.group(3).strip()
            beats.append(
                ScriptBeatSpec(
                    scene_id=f"sc_{max(1, scene_counter):02d}",
                    beat_index=beat_idx,
                    scene_asset_id=current_scene,
                    shot_type=ShotType.DIALOGUE,
                    visual_action=visual_action,
                    speaker_character_id=char_id,
                    dialogue=text,
                    emotion=emotion,
                    actor_ids=[char_id],
                    camera_movement="subtle_hold",
                    min_duration_ms=2000,
                    chain_from_prev=chain_from_prev,
                )
            )

    if not beats:
        raise ValueError("Parsed script produced zero beats.")
    return beats


def compile_script_to_storyboard(
    project_id: str,
    title: str,
    beats_spec: List[ScriptBeatSpec],
    registry: AssetRegistry,
    project_dir: Path | str,
    style_asset_id: str = "style_anime_cel_v1",
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    backend_profile: BackendProfile = BackendProfile.ROCM_MI250_8GCD_BF16,
    tts_provider: Optional[TTSProvider] = None,
    bgm_asset_id: Optional[str] = None,
) -> Storyboard:
    """Compile screenplay beats into an Audio-First validated Storyboard."""
    proj_root = Path(project_dir)
    planned: List[PlannedBeat] = []

    for i, b in enumerate(beats_spec):
        shot_id = f"script_{b.scene_id}_b{b.beat_index:02d}"
        planned.append(
            PlannedBeat(
                shot_id=shot_id,
                shot_type=b.shot_type,
                scene_asset_id=b.scene_asset_id,
                prompt_core=b.visual_action,
                source_ref=ShotSourceRef(
                    track=SourceTrack.SCRIPT_TO_CINEMA,
                    script_scene_id=b.scene_id,
                    beat_index=b.beat_index,
                ),
                speaker_character_id=b.speaker_character_id,
                dialogue_text=b.dialogue,
                emotion=b.emotion,
                actor_ids=b.actor_ids,
                min_duration_ms=b.min_duration_ms,
                camera=CameraSpec(
                    shot_size="closeup" if b.shot_type == ShotType.DIALOGUE else "wide",
                    movement=b.camera_movement,
                    focal_length_mm=50 if b.shot_type == ShotType.DIALOGUE else 24,
                ),
                seed_offset=i * 3,
                motion_prompt=b.motion_prompt,
                chain_from_prev=b.chain_from_prev,
            )
        )

    timeline, shots = build_audio_first_timeline(
        beats=planned,
        registry=registry,
        style_asset_id=style_asset_id,
        project_audio_dir=proj_root / "audio",
        fps=fps,
        backend_profile=backend_profile,
        tts_provider=tts_provider,
        bgm_asset_id=bgm_asset_id,
    )

    return Storyboard(
        project_meta=ProjectMeta(
            project_id=project_id,
            title=title,
            source_track=SourceTrack.SCRIPT_TO_CINEMA,
            width=width,
            height=height,
            fps=fps,
            style_asset_id=style_asset_id,
            lut_asset_id=style_asset_id,
            backend_profile=backend_profile,
        ),
        asset_registry=registry,
        audio_timeline=timeline,
        shots=shots,
    )
