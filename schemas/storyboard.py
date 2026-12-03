"""Unified storyboard.json Pydantic v2 contract with Audio-First & Asset invariants."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator

from schemas.assets import AssetRegistry


class SourceTrack(str, Enum):
    MANGA_TO_ANIME = "manga_to_anime"
    SCRIPT_TO_CINEMA = "script_to_cinema"
    ZERO_TO_VIDEO = "zero_to_video"


class ShotType(str, Enum):
    DIALOGUE = "dialogue"
    ACTION = "action"
    ANIME_KEY = "anime_key"
    TRANSITION = "transition"


class RenderStage(str, Enum):
    ANIMATIC = "animatic"
    FINAL = "final"


class BackendProfile(str, Enum):
    CUDA_PRO6000_4X = "cuda_pro6000_4x"
    ROCM_MI250_8GCD_BF16 = "rocm_mi250_8gcd_bf16"
    MOCK_LOCAL = "mock_local"


class PrecisionMode(str, Enum):
    BF16 = "bf16"
    FP8 = "fp8"
    FP16 = "fp16"


class ProjectMeta(BaseModel):
    """Top-level project configuration and output parameters."""

    project_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    source_track: SourceTrack
    width: int = Field(default=1920, ge=256, le=4096)
    height: int = Field(default=1080, ge=256, le=4096)
    fps: int = Field(default=24, ge=12, le=60)
    style_asset_id: str = Field(..., min_length=1)
    lut_asset_id: Optional[str] = None
    backend_profile: BackendProfile = BackendProfile.ROCM_MI250_8GCD_BF16
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class DialogueCue(BaseModel):
    """Single spoken line locked on the master audio timeline."""

    cue_id: str = Field(..., min_length=1)
    speaker_character_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    emotion: str = Field(default="neutral")
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    wav_path: str = Field(..., min_length=1)
    phoneme_path: Optional[str] = None

    @model_validator(mode="after")
    def _check_times(self) -> "DialogueCue":
        if self.end_ms <= self.start_ms:
            raise ValueError(
                f"DialogueCue {self.cue_id}: end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})"
            )
        return self


class BgmCue(BaseModel):
    """Background music span on the audio timeline."""

    cue_id: str = Field(..., min_length=1)
    asset_id: str = Field(..., min_length=1)
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    gain_db: float = Field(default=-16.0, ge=-60.0, le=12.0)

    @model_validator(mode="after")
    def _check_times(self) -> "BgmCue":
        if self.end_ms <= self.start_ms:
            raise ValueError(
                f"BgmCue {self.cue_id}: end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})"
            )
        return self


class SfxCue(BaseModel):
    """Sound effect cue anchored to a beat or action."""

    cue_id: str = Field(..., min_length=1)
    asset_id: str = Field(..., min_length=1)
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    gain_db: float = Field(default=-6.0, ge=-60.0, le=12.0)

    @model_validator(mode="after")
    def _check_times(self) -> "SfxCue":
        if self.end_ms <= self.start_ms:
            raise ValueError(
                f"SfxCue {self.cue_id}: end_ms ({self.end_ms}) must exceed start_ms ({self.start_ms})"
            )
        return self


class AudioTimeline(BaseModel):
    """Master Audio-First timeline governing shot durations and lip-sync."""

    sample_rate: int = Field(default=48000, ge=16000, le=96000)
    total_duration_ms: int = Field(..., gt=0)
    dialogue_cues: List[DialogueCue] = Field(default_factory=list)
    bgm_cues: List[BgmCue] = Field(default_factory=list)
    sfx_cues: List[SfxCue] = Field(default_factory=list)


class CameraSpec(BaseModel):
    """Camera framing and motion constraints for a shot."""

    shot_size: str = Field(default="medium_shot")
    movement: str = Field(default="static")
    focal_length_mm: int = Field(default=35, ge=12, le=200)
    start_keyframe: Optional[str] = None
    end_keyframe: Optional[str] = None


class ActorBinding(BaseModel):
    """Binds a global CharacterAsset and dialogue cues into a shot."""

    character_id: str = Field(..., min_length=1)
    expression: str = Field(default="neutral")
    pose_hint: str = Field(default="standing")
    dialogue_cue_ids: List[str] = Field(default_factory=list)
    lip_sync_enabled: bool = False


class RenderPolicy(BaseModel):
    """Per-shot rendering controls, precision, and QC threshold."""

    stage: RenderStage = RenderStage.ANIMATIC
    video_backend: str = Field(default="wan22")
    model_override: Optional[str] = None
    lora_ids: List[str] = Field(default_factory=list)
    seed: int = Field(default=42, ge=0)
    steps: int = Field(default=28, ge=1, le=150)
    cfg_scale: float = Field(default=5.5, ge=1.0, le=20.0)
    precision: PrecisionMode = PrecisionMode.BF16
    max_retries: int = Field(default=3, ge=0, le=10)
    qc_min_score: float = Field(default=0.72, ge=0.0, le=1.0)


class ShotSourceRef(BaseModel):
    """Provenance linking a shot back to one of the three ingestion tracks."""

    track: SourceTrack
    manga_page: Optional[int] = None
    panel_index: Optional[int] = None
    script_scene_id: Optional[str] = None
    beat_index: Optional[int] = None
    idea_seed: Optional[str] = None


class Shot(BaseModel):
    """Atomic renderable unit in the cinema pipeline."""

    shot_id: str = Field(..., min_length=1)
    index: int = Field(..., ge=0)
    shot_type: ShotType
    scene_asset_id: str = Field(..., min_length=1)
    start_ms: int = Field(..., ge=0)
    end_ms: int = Field(..., gt=0)
    duration_ms: int = Field(..., gt=0)
    frame_count: int = Field(..., ge=1)
    prompt: str = Field(..., min_length=1)
    negative_prompt: str = Field(default="")
    motion_prompt: str = Field(default="")
    chain_from_prev: bool = Field(default=False)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    actors: List[ActorBinding] = Field(default_factory=list)
    source_ref: ShotSourceRef
    render_policy: RenderPolicy = Field(default_factory=RenderPolicy)

    def content_hash(self, stage_override: Optional[RenderStage] = None) -> str:
        """Compute deterministic content-addressed hash for single-shot incremental re-render."""
        payload = {
            "shot_id": self.shot_id,
            "shot_type": self.shot_type.value,
            "scene_asset_id": self.scene_asset_id,
            "duration_ms": self.duration_ms,
            "frame_count": self.frame_count,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "motion_prompt": self.motion_prompt,
            "chain_from_prev": self.chain_from_prev,
            "camera": self.camera.model_dump(mode="json"),
            "actors": [a.model_dump(mode="json") for a in self.actors],
            "render_policy": {
                **self.render_policy.model_dump(mode="json"),
                "stage": (stage_override or self.render_policy.stage).value,
            },
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]


class Storyboard(BaseModel):
    """Unified intermediate representation shared across all 3 tracks, workers, and post."""

    schema_version: str = Field(default="1.0.0")
    project_meta: ProjectMeta
    asset_registry: AssetRegistry
    audio_timeline: AudioTimeline
    shots: List[Shot] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "Storyboard":
        fps = self.project_meta.fps
        reg = self.asset_registry

        # 1. Global Asset Integrity
        if self.project_meta.style_asset_id not in reg.styles:
            raise ValueError(
                f"style_asset_id '{self.project_meta.style_asset_id}' missing from asset_registry.styles"
            )

        cue_map = {c.cue_id: c for c in self.audio_timeline.dialogue_cues}
        for cue in self.audio_timeline.dialogue_cues:
            if cue.speaker_character_id not in reg.characters:
                raise ValueError(
                    f"DialogueCue '{cue.cue_id}' references unknown speaker '{cue.speaker_character_id}'"
                )

        seen_shot_ids = set()
        for shot in self.shots:
            if shot.shot_id in seen_shot_ids:
                raise ValueError(f"Duplicate shot_id '{shot.shot_id}'")
            seen_shot_ids.add(shot.shot_id)

            if shot.scene_asset_id not in reg.scenes:
                raise ValueError(
                    f"Shot '{shot.shot_id}' references unknown scene_asset_id '{shot.scene_asset_id}'"
                )

            # 2. Audio-First timing invariants
            if shot.end_ms <= shot.start_ms:
                raise ValueError(
                    f"Shot '{shot.shot_id}': end_ms ({shot.end_ms}) must be > start_ms ({shot.start_ms})"
                )
            expected_dur = shot.end_ms - shot.start_ms
            if shot.duration_ms != expected_dur:
                raise ValueError(
                    f"Shot '{shot.shot_id}': duration_ms ({shot.duration_ms}) != end_ms - start_ms ({expected_dur})"
                )
            expected_frames = max(1, round(shot.duration_ms * fps / 1000.0))
            if abs(shot.frame_count - expected_frames) > 1:
                raise ValueError(
                    f"Shot '{shot.shot_id}': frame_count ({shot.frame_count}) diverges from "
                    f"expected {expected_frames} at {fps}fps for {shot.duration_ms}ms"
                )

            for actor in shot.actors:
                if actor.character_id not in reg.characters:
                    raise ValueError(
                        f"Shot '{shot.shot_id}' references unknown character_id '{actor.character_id}'"
                    )
                for cue_id in actor.dialogue_cue_ids:
                    if cue_id not in cue_map:
                        raise ValueError(
                            f"Shot '{shot.shot_id}' references unknown dialogue_cue_id '{cue_id}'"
                        )
                    cue = cue_map[cue_id]
                    # Cue must overlap the shot interval
                    if cue.end_ms <= shot.start_ms or cue.start_ms >= shot.end_ms:
                        raise ValueError(
                            f"Shot '{shot.shot_id}' [{shot.start_ms},{shot.end_ms}] does not overlap "
                            f"bound dialogue cue '{cue_id}' [{cue.start_ms},{cue.end_ms}]"
                        )

        return self

    def save_json(self, path: Path | str) -> Path:
        """Write formatted storyboard.json to disk."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> "Storyboard":
        """Load and strictly validate storyboard.json from disk."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
