"""Track 1: Manga-to-Anime ingestion compiler."""

from __future__ import annotations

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


class MangaPanelSpec(BaseModel):
    """Input representation of one segmented manga panel + OCR dialogue bubble."""

    page: int = Field(..., ge=1)
    panel_index: int = Field(..., ge=1)
    scene_asset_id: str
    visual_summary: str
    shot_type: ShotType = ShotType.ANIME_KEY
    camera_movement: str = "pan_slow"
    speaker_character_id: Optional[str] = None
    dialogue_bubble: Optional[str] = None
    emotion: str = "neutral"
    actor_ids: List[str] = Field(default_factory=list)
    min_duration_ms: int = 2000


def compile_manga_to_storyboard(
    project_id: str,
    title: str,
    panels: List[MangaPanelSpec],
    registry: AssetRegistry,
    project_dir: Path | str,
    style_asset_id: str = "style_anime_cel_v1",
    width: int = 1080,
    height: int = 1920,
    fps: int = 24,
    backend_profile: BackendProfile = BackendProfile.ROCM_MI250_8GCD_BF16,
    tts_provider: Optional[TTSProvider] = None,
) -> Storyboard:
    """Compile segmented manga panels into an Audio-First validated Storyboard."""
    proj_root = Path(project_dir)
    beats: List[PlannedBeat] = []

    for i, panel in enumerate(panels):
        shot_id = f"manga_p{panel.page:02d}_n{panel.panel_index:02d}"
        beats.append(
            PlannedBeat(
                shot_id=shot_id,
                shot_type=panel.shot_type,
                scene_asset_id=panel.scene_asset_id,
                prompt_core=f"manga panel adaptation, {panel.visual_summary}",
                source_ref=ShotSourceRef(
                    track=SourceTrack.MANGA_TO_ANIME,
                    manga_page=panel.page,
                    panel_index=panel.panel_index,
                ),
                speaker_character_id=panel.speaker_character_id,
                dialogue_text=panel.dialogue_bubble,
                emotion=panel.emotion,
                actor_ids=panel.actor_ids,
                min_duration_ms=panel.min_duration_ms,
                camera=CameraSpec(
                    shot_size="closeup" if panel.shot_type == ShotType.DIALOGUE else "medium_wide",
                    movement=panel.camera_movement,
                    focal_length_mm=50 if panel.shot_type == ShotType.DIALOGUE else 28,
                ),
                seed_offset=i,
            )
        )

    timeline, shots = build_audio_first_timeline(
        beats=beats,
        registry=registry,
        style_asset_id=style_asset_id,
        project_audio_dir=proj_root / "audio",
        fps=fps,
        backend_profile=backend_profile,
        tts_provider=tts_provider,
    )

    return Storyboard(
        project_meta=ProjectMeta(
            project_id=project_id,
            title=title,
            source_track=SourceTrack.MANGA_TO_ANIME,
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
