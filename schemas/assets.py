"""Global Asset Library schemas and persistence helpers."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class AssetKind(str, Enum):
    CHARACTER = "character"
    SCENE = "scene"
    STYLE = "style"
    LUT = "lut"
    VOICE = "voice"
    BGM = "bgm"
    SFX = "sfx"
    LORA = "lora"


def compute_sha256_bytes(data: bytes) -> str:
    """Return hex SHA-256 digest for arbitrary bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_canonical_sha256(payload: dict) -> str:
    """Compute a deterministic SHA-256 over canonical JSON."""
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return compute_sha256_bytes(encoded)


class CharacterAsset(BaseModel):
    """Canonical character definition anchored across all shots and episodes."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    version: str = Field(default="1.0.0")
    sha256: str = Field(default="")
    reference_images: List[str] = Field(default_factory=list)
    lora_path: Optional[str] = None
    voice_id: str = Field(..., min_length=1)
    palette_hex: List[str] = Field(default_factory=list)
    prompt_anchor: str = Field(..., min_length=1)


class SceneAsset(BaseModel):
    """Canonical background/environment anchor."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    version: str = Field(default="1.0.0")
    sha256: str = Field(default="")
    reference_image: Optional[str] = None
    lighting: str = Field(default="cinematic cel lighting")
    time_of_day: str = Field(default="night")
    prompt_anchor: str = Field(..., min_length=1)


class StyleAsset(BaseModel):
    """Visual style, anime cadence, and color-grading anchor."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    version: str = Field(default="1.0.0")
    sha256: str = Field(default="")
    lut_path: str = Field(..., min_length=1)
    base_model_family: str = Field(default="anime-dit-14b")
    default_fps: int = Field(default=24, ge=12, le=60)
    anime_cadence: str = Field(default="on_twos_24fps")
    prompt_prefix: str = Field(default="2d anime cel shading, crisp lineart")
    negative_prompt: str = Field(
        default="photorealistic, 3d render, deformed hands, extra limbs, blurry, watermark"
    )


class AudioAsset(BaseModel):
    """Voice/BGM/SFX asset entry."""

    id: str = Field(..., min_length=1)
    kind: AssetKind
    path: str = Field(..., min_length=1)
    duration_ms: int = Field(..., gt=0)
    bpm: Optional[float] = Field(default=None, gt=0)
    mood: str = Field(default="neutral")
    sha256: str = Field(default="")


class AssetRegistry(BaseModel):
    """Global or project-pinned asset registry with lookup & disk serialization."""

    characters: Dict[str, CharacterAsset] = Field(default_factory=dict)
    scenes: Dict[str, SceneAsset] = Field(default_factory=dict)
    styles: Dict[str, StyleAsset] = Field(default_factory=dict)
    audio: Dict[str, AudioAsset] = Field(default_factory=dict)

    def get_all_ids(self) -> Dict[str, List[str]]:
        """Return sorted IDs grouped by asset category."""
        return {
            "characters": sorted(self.characters.keys()),
            "scenes": sorted(self.scenes.keys()),
            "styles": sorted(self.styles.keys()),
            "audio": sorted(self.audio.keys()),
        }

    def save_to_dir(self, assets_dir: Path | str) -> Path:
        """Persist the registry to `<assets_dir>/registry.json`."""
        root = Path(assets_dir)
        root.mkdir(parents=True, exist_ok=True)
        out_path = root / "registry.json"
        out_path.write_text(
            self.model_dump_json(indent=2),
            encoding="utf-8",
        )
        return out_path

    @classmethod
    def load_from_dir(cls, assets_dir: Path | str) -> "AssetRegistry":
        """Load registry from `<assets_dir>/registry.json`."""
        root = Path(assets_dir)
        reg_path = root / "registry.json"
        if not reg_path.exists():
            raise FileNotFoundError(f"Asset registry not found: {reg_path}")
        return cls.model_validate_json(reg_path.read_text(encoding="utf-8"))
