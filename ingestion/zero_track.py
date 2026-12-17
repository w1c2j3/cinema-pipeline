"""Track 3: Zero-to-Video ingestion compiler (from a raw creative brief to locked Storyboard)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
from typing import List, Optional, Protocol

from pydantic import BaseModel, Field

from ingestion.audio_first import PlannedBeat, TTSProvider, build_audio_first_timeline
from schemas.assets import AssetRegistry, CharacterAsset, SceneAsset, compute_canonical_sha256
from schemas.storyboard import (
    BackendProfile,
    CameraSpec,
    ProjectMeta,
    ShotSourceRef,
    ShotType,
    SourceTrack,
    Storyboard,
)


class CreativeBrief(BaseModel):
    """Minimal user creative prompt for Track 3 (Zero-to-Video)."""

    project_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    idea: str = Field(..., min_length=5)
    genre: str = Field(default="cyberpunk_anime")
    target_platform: str = Field(default="horizontal_anime_16_9")
    target_duration_sec: int = Field(default=16, ge=6, le=600)
    protagonist_id: str = Field(default="char_akira")
    antagonist_id: str = Field(default="char_ren")
    primary_scene_id: str = Field(default="scene_neon_rooftop")
    secondary_scene_id: str = Field(default="scene_shrine_alley")
    bgm_asset_id: Optional[str] = Field(default=None)


class StoryLLMProvider(Protocol):
    """Pluggable LLM beat generator for Track 3 when deploying with a story LLM."""

    def expand_brief(self, brief: CreativeBrief, registry: AssetRegistry) -> List[PlannedBeat]:
        ...


class DeterministicAnimeStoryPlanner:
    """Offline zero-to-video planner guaranteeing coverage of all 4 shot types."""

    def expand_brief(self, brief: CreativeBrief, registry: AssetRegistry) -> List[PlannedBeat]:
        p_id = brief.protagonist_id
        a_id = brief.antagonist_id
        s1 = brief.primary_scene_id
        s2 = brief.secondary_scene_id

        template = [
            PlannedBeat(
                shot_id="zero_01_establish",
                shot_type=ShotType.ANIME_KEY,
                scene_asset_id=s1,
                prompt_core=f"establishing anime key visual for '{brief.idea}', rain streaks, dramatic wind",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=1, idea_seed=brief.idea[:64]),
                actor_ids=[p_id],
                min_duration_ms=2200,
                camera=CameraSpec(shot_size="wide", movement="crane_down", focal_length_mm=24),
            ),
            PlannedBeat(
                shot_id="zero_02_dialogue_lead",
                shot_type=ShotType.DIALOGUE,
                scene_asset_id=s1,
                prompt_core="intense closeup, rain droplets on coat collar, glowing eyes",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=2, idea_seed=brief.idea[:64]),
                speaker_character_id=p_id,
                dialogue_text="信号源就在塔顶，退后，这一次由我来切断它。",
                emotion="determined",
                actor_ids=[p_id],
                min_duration_ms=2400,
                camera=CameraSpec(shot_size="closeup", movement="slow_push", focal_length_mm=50),
            ),
            PlannedBeat(
                shot_id="zero_03_dialogue_reply",
                shot_type=ShotType.DIALOGUE,
                scene_asset_id=s1,
                prompt_core="over-the-shoulder counter-shot, cold smirk in neon backlight",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=3, idea_seed=brief.idea[:64]),
                speaker_character_id=a_id,
                dialogue_text="你还是老样子，明知道前方是陷阱却依然要踏进去。",
                emotion="cold",
                actor_ids=[a_id, p_id],
                min_duration_ms=2400,
                camera=CameraSpec(shot_size="medium_closeup", movement="static", focal_length_mm=50),
            ),
            PlannedBeat(
                shot_id="zero_04_action_clash",
                shot_type=ShotType.ACTION,
                scene_asset_id=s1,
                prompt_core="high-speed sakuga sword dash, cyan and crimson energy arcs, impact frames, debris",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=4, idea_seed=brief.idea[:64]),
                actor_ids=[p_id, a_id],
                min_duration_ms=2600,
                camera=CameraSpec(shot_size="dynamic_low_angle", movement="tracking_fast", focal_length_mm=24),
            ),
            PlannedBeat(
                shot_id="zero_05_transition_alley",
                shot_type=ShotType.TRANSITION,
                scene_asset_id=s2,
                prompt_core="first-last-frame atmospheric transition from neon skyline into misty lantern shrine alley",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=5, idea_seed=brief.idea[:64]),
                actor_ids=[p_id],
                min_duration_ms=2200,
                camera=CameraSpec(shot_size="wide", movement="match_cut_dissolve", focal_length_mm=35),
            ),
            PlannedBeat(
                shot_id="zero_06_climax_key",
                shot_type=ShotType.ANIME_KEY,
                scene_asset_id=s2,
                prompt_core="heroine turns back under glowing red lanterns, blade sheathed, cliffhanger freeze frame",
                source_ref=ShotSourceRef(track=SourceTrack.ZERO_TO_VIDEO, beat_index=6, idea_seed=brief.idea[:64]),
                speaker_character_id=p_id,
                dialogue_text="序幕，才刚刚开始。",
                emotion="calm",
                actor_ids=[p_id],
                min_duration_ms=2000,
                camera=CameraSpec(shot_size="medium_shot", movement="orbit_subtle", focal_length_mm=35),
            ),
        ]
        def _est_beat_ms(b: PlannedBeat) -> int:
            if b.dialogue_text and b.dialogue_text.strip():
                # Matches OfflineSyntheticTTSProvider (~180ms/char) + 450ms pre/post dialogue padding
                speech_ms = max(900, min(6500, len(b.dialogue_text.strip()) * 180))
                return max(b.min_duration_ms, speech_ms + 450)
            return b.min_duration_ms

        target_ms = int(brief.target_duration_sec) * 1000
        # Default 16s showcase (15-20s) preserves the classic 6-beat 4-shot-type arc
        if 15000 <= target_ms <= 20000:
            return template

        if target_ms < 15000:
            # Compact budget: pick beats whose estimated audio-first duration fits `target_ms`
            chosen: List[PlannedBeat] = []
            acc_ms = 0
            for b in template:
                est = _est_beat_ms(b)
                if not b.dialogue_text:
                    est = max(1500, min(est, max(1500, target_ms // 3)))
                    b = dc_replace(b, min_duration_ms=est)
                if len(chosen) >= 2 and acc_ms + est > target_ms:
                    break
                chosen.append(b)
                acc_ms += est
            # Top up silent beats slightly if significantly under budget
            if acc_ms < target_ms - 500:
                silent_idxs = [i for i, cb in enumerate(chosen) if not cb.dialogue_text]
                if silent_idxs:
                    extra_each = (target_ms - acc_ms) // len(silent_idxs)
                    for i in silent_idxs:
                        chosen[i] = dc_replace(chosen[i], min_duration_ms=chosen[i].min_duration_ms + extra_each)
            return chosen

        # Long-form budget (> 20s, e.g. 22s, 23s, 60s, 120s, 600s):
        # Expand middle cycles using audio-first estimated durations so total stays close to `target_ms`.
        first_b = template[0]
        climax_base = template[-1]
        expanded: List[PlannedBeat] = [first_b]
        acc_ms = _est_beat_ms(first_b) + _est_beat_ms(climax_base)
        middle_cycle = template[1:-1]
        cycle_idx = 0
        beat_counter = 2

        while acc_ms < target_ms:
            added_any = False
            for base_b in middle_cycle:
                est = _est_beat_ms(base_b)
                if acc_ms + est > target_ms + 1200:
                    continue
                if cycle_idx == 0:
                    b_copy = dc_replace(base_b)
                else:
                    b_copy = dc_replace(
                        base_b,
                        shot_id=f"{base_b.shot_id}_c{cycle_idx:02d}",
                        source_ref=ShotSourceRef(
                            track=SourceTrack.ZERO_TO_VIDEO,
                            beat_index=beat_counter,
                            idea_seed=brief.idea[:64],
                        ),
                    )
                expanded.append(b_copy)
                acc_ms += est
                beat_counter += 1
                added_any = True
            if not added_any:
                break
            cycle_idx += 1

        # Fine-tune remaining gap (< 1 beat) by adjusting silent beats
        rem_ms = target_ms - acc_ms
        if rem_ms > 400:
            silent_idxs = [i for i, cb in enumerate(expanded) if not cb.dialogue_text]
            if silent_idxs:
                add_each = rem_ms // len(silent_idxs)
                for i in silent_idxs:
                    expanded[i] = dc_replace(expanded[i], min_duration_ms=expanded[i].min_duration_ms + add_each)

        climax = dc_replace(
            climax_base,
            source_ref=ShotSourceRef(
                track=SourceTrack.ZERO_TO_VIDEO,
                beat_index=beat_counter,
                idea_seed=brief.idea[:64],
            ),
        )
        expanded.append(climax)
        return expanded


def _ensure_brief_assets(brief: CreativeBrief, registry: AssetRegistry) -> AssetRegistry:
    """Auto-register missing characters/scenes referenced by a zero-to-video brief."""
    reg = registry.model_copy(deep=True)
    for cid, label in ((brief.protagonist_id, "Protagonist"), (brief.antagonist_id, "Rival")):
        if cid not in reg.characters:
            char = CharacterAsset(
                id=cid,
                name=f"{label} ({cid})",
                voice_id=f"voice_{cid}",
                palette_hex=["#202838", "#E64A4A", "#F0F4F8"],
                prompt_anchor=f"anime {label.lower()}, distinctive silhouette, detailed cel eyes",
            )
            char.sha256 = compute_canonical_sha256(char.model_dump(exclude={"sha256"}))
            reg.characters[cid] = char

    for sid, label in ((brief.primary_scene_id, "Primary Stage"), (brief.secondary_scene_id, "Secondary Stage")):
        if sid not in reg.scenes:
            sc = SceneAsset(
                id=sid,
                name=f"{label} ({sid})",
                prompt_anchor=f"detailed anime background for {brief.genre}, {label.lower()}",
            )
            sc.sha256 = compute_canonical_sha256(sc.model_dump(exclude={"sha256"}))
            reg.scenes[sid] = sc
    return reg


def compile_zero_to_storyboard(
    brief: CreativeBrief,
    registry: AssetRegistry,
    project_dir: Path | str,
    style_asset_id: str = "style_anime_cel_v1",
    fps: int = 24,
    backend_profile: BackendProfile = BackendProfile.ROCM_MI250_8GCD_BF16,
    story_planner: Optional[StoryLLMProvider] = None,
    tts_provider: Optional[TTSProvider] = None,
    bgm_asset_id: Optional[str] = None,
) -> Storyboard:
    """Compile a raw creative brief from scratch into a validated Storyboard."""
    proj_root = Path(project_dir)
    updated_reg = _ensure_brief_assets(brief, registry)
    planner = story_planner or DeterministicAnimeStoryPlanner()
    beats = planner.expand_brief(brief, updated_reg)

    is_vertical = "vertical" in brief.target_platform.lower() or "9_16" in brief.target_platform
    width, height = (1080, 1920) if is_vertical else (1920, 1080)

    resolved_bgm = bgm_asset_id or brief.bgm_asset_id
    timeline, shots = build_audio_first_timeline(
        beats=beats,
        registry=updated_reg,
        style_asset_id=style_asset_id,
        project_audio_dir=proj_root / "audio",
        fps=fps,
        backend_profile=backend_profile,
        tts_provider=tts_provider,
        bgm_asset_id=resolved_bgm,
    )

    return Storyboard(
        project_meta=ProjectMeta(
            project_id=brief.project_id,
            title=brief.title,
            source_track=SourceTrack.ZERO_TO_VIDEO,
            width=width,
            height=height,
            fps=fps,
            style_asset_id=style_asset_id,
            lut_asset_id=style_asset_id,
            backend_profile=backend_profile,
        ),
        asset_registry=updated_reg,
        audio_timeline=timeline,
        shots=shots,
    )
