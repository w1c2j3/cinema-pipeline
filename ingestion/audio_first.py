"""Audio-First synthesis & timeline builder locking exact shot durations and frames."""

from __future__ import annotations

import hashlib
import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Protocol

from schemas.assets import AssetRegistry
from schemas.storyboard import (
    ActorBinding,
    AudioTimeline,
    BackendProfile,
    BgmCue,
    CameraSpec,
    DialogueCue,
    PrecisionMode,
    RenderPolicy,
    RenderStage,
    Shot,
    ShotSourceRef,
    ShotType,
)


@dataclass
class PlannedBeat:
    """Intermediate shot+audio specification shared across all 3 ingestion tracks."""

    shot_id: str
    shot_type: ShotType
    scene_asset_id: str
    prompt_core: str
    source_ref: ShotSourceRef
    speaker_character_id: Optional[str] = None
    dialogue_text: Optional[str] = None
    emotion: str = "neutral"
    actor_ids: Optional[List[str]] = None
    min_duration_ms: int = 2000
    camera: Optional[CameraSpec] = None
    seed_offset: int = 0
    motion_prompt: str = ""
    chain_from_prev: bool = False


class TTSProvider(Protocol):
    """Pluggable voice synthesis provider (local placeholder or GPU TTS server)."""

    def synthesize(
        self,
        cue_id: str,
        speaker_id: str,
        voice_id: str,
        text: str,
        emotion: str,
        out_wav: Path,
        sample_rate: int = 48000,
    ) -> int:
        """Write WAV audio to `out_wav` and return exact duration in milliseconds."""
        ...


class LocalPlaceholderTTSProvider:
    """Zero-dependency deterministic WAV synthesizer for offline Audio-First locking."""

    def synthesize(
        self,
        cue_id: str,
        speaker_id: str,
        voice_id: str,
        text: str,
        emotion: str,
        out_wav: Path,
        sample_rate: int = 48000,
    ) -> int:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        # Estimate realistic anime dialogue pacing (~140ms per CJK char / 65ms per latin char)
        cjk_chars = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other_chars = max(0, len(text.strip()) - cjk_chars)
        duration_ms = max(1400, min(8000, 500 + cjk_chars * 180 + other_chars * 65))

        digest = hashlib.sha256(f"{speaker_id}:{voice_id}:{cue_id}".encode("utf-8")).digest()
        base_freq = 175.0 + (digest[0] % 90)
        n_samples = int(sample_rate * duration_ms / 1000)

        pcm = bytearray()
        for i in range(n_samples):
            t = i / sample_rate
            # Gentle syllable-like envelope
            syllable = 0.5 + 0.5 * math.sin(2.0 * math.pi * 4.2 * t)
            fade = min(1.0, t / 0.04) * min(1.0, max(0.0, (duration_ms / 1000.0 - t) / 0.05))
            val = 0.08 * fade * syllable * math.sin(2.0 * math.pi * base_freq * t)
            sample = max(-32767, min(32767, int(val * 32767)))
            pcm.extend(struct.pack("<h", sample))

        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(bytes(pcm))
        return duration_ms


def build_audio_first_timeline(
    beats: List[PlannedBeat],
    registry: AssetRegistry,
    style_asset_id: str,
    project_audio_dir: Path,
    fps: int = 24,
    backend_profile: BackendProfile = BackendProfile.ROCM_MI250_8GCD_BF16,
    tts_provider: Optional[TTSProvider] = None,
    bgm_asset_id: Optional[str] = None,
) -> tuple[AudioTimeline, List[Shot]]:
    """Synthesize dialogue audio first, lock exact timing, and emit Storyboard Shots."""
    tts = tts_provider or LocalPlaceholderTTSProvider()
    style = registry.styles[style_asset_id]
    project_audio_dir.mkdir(parents=True, exist_ok=True)

    cursor_ms = 0
    dialogue_cues: List[DialogueCue] = []
    shots: List[Shot] = []
    precision = (
        PrecisionMode.BF16
        if backend_profile == BackendProfile.ROCM_MI250_8GCD_BF16
        else PrecisionMode.BF16
    )

    for idx, beat in enumerate(beats):
        scene = registry.scenes[beat.scene_asset_id]
        bound_cue_ids: List[str] = []

        if beat.dialogue_text and beat.speaker_character_id:
            speaker = registry.characters[beat.speaker_character_id]
            cue_id = f"cue_{beat.shot_id}"
            wav_path = project_audio_dir / f"{cue_id}.wav"
            speech_ms = tts.synthesize(
                cue_id=cue_id,
                speaker_id=speaker.id,
                voice_id=speaker.voice_id,
                text=beat.dialogue_text,
                emotion=beat.emotion,
                out_wav=wav_path,
            )
            # Pad breath room before/after speech so video aligns naturally
            lead_pad_ms = 180
            tail_pad_ms = 220
            shot_dur_ms = max(beat.min_duration_ms, speech_ms + lead_pad_ms + tail_pad_ms)
            cue_start = cursor_ms + lead_pad_ms
            cue_end = cue_start + speech_ms
            dialogue_cues.append(
                DialogueCue(
                    cue_id=cue_id,
                    speaker_character_id=speaker.id,
                    text=beat.dialogue_text,
                    emotion=beat.emotion,
                    start_ms=cue_start,
                    end_ms=cue_end,
                    wav_path=str(wav_path),
                )
            )
            bound_cue_ids.append(cue_id)
        else:
            shot_dur_ms = max(1000, beat.min_duration_ms)

        # Snap shot duration to integer frame boundary at project fps
        frame_count = max(1, round(shot_dur_ms * fps / 1000.0))
        snapped_dur_ms = max(1, round(frame_count * 1000.0 / fps))
        start_ms = cursor_ms
        end_ms = start_ms + snapped_dur_ms

        # Ensure cue_end never overflows snapped shot boundary
        if bound_cue_ids and dialogue_cues[-1].end_ms > end_ms:
            end_ms = dialogue_cues[-1].end_ms + 40
            snapped_dur_ms = end_ms - start_ms
            frame_count = max(1, round(snapped_dur_ms * fps / 1000.0))

        actor_ids = list(beat.actor_ids or [])
        if beat.speaker_character_id and beat.speaker_character_id not in actor_ids:
            actor_ids.insert(0, beat.speaker_character_id)

        actors: List[ActorBinding] = []
        lora_ids: List[str] = []
        char_anchors: List[str] = []
        for aid in actor_ids:
            char = registry.characters[aid]
            char_anchors.append(char.prompt_anchor)
            if char.lora_path:
                lora_ids.append(Path(char.lora_path).stem)
            is_speaker = aid == beat.speaker_character_id and bool(bound_cue_ids)
            actors.append(
                ActorBinding(
                    character_id=aid,
                    expression=beat.emotion if is_speaker else "focused",
                    pose_hint="speaking_closeup" if is_speaker else "dynamic_stance",
                    dialogue_cue_ids=bound_cue_ids if is_speaker else [],
                    lip_sync_enabled=is_speaker,
                )
            )

        count_tag = ""
        shot_neg = style.negative_prompt
        if len(actor_ids) == 1:
            if not any("solo" in anc.lower() for anc in char_anchors):
                count_tag = "solo"
        elif len(actor_ids) == 2:
            count_tag = "2people"
            neg_tokens = [
                t.strip()
                for t in shot_neg.split(",")
                if t.strip() and t.strip().lower() not in {"multiple boys", "multiple girls"}
            ]
            shot_neg = ", ".join(neg_tokens)

        full_prompt = ", ".join(
            part
            for part in [
                count_tag,
                *char_anchors,
                beat.prompt_core,
                scene.prompt_anchor,
                scene.lighting,
                style.prompt_prefix,
            ]
            if part
        )

        shots.append(
            Shot(
                shot_id=beat.shot_id,
                index=idx,
                shot_type=beat.shot_type,
                scene_asset_id=beat.scene_asset_id,
                start_ms=start_ms,
                end_ms=end_ms,
                duration_ms=snapped_dur_ms,
                frame_count=frame_count,
                prompt=full_prompt,
                negative_prompt=shot_neg,
                motion_prompt=beat.motion_prompt,
                chain_from_prev=beat.chain_from_prev,
                camera=beat.camera or CameraSpec(),
                actors=actors,
                source_ref=beat.source_ref,
                render_policy=RenderPolicy(
                    stage=RenderStage.ANIMATIC,
                    lora_ids=lora_ids,
                    seed=1000 + idx * 17 + beat.seed_offset,
                    steps=28,
                    cfg_scale=6.0,
                    precision=precision,
                    max_retries=3,
                    qc_min_score=0.72,
                ),
            )
        )
        cursor_ms = end_ms

    bgm_cues: List[BgmCue] = []
    chosen_bgm = bgm_asset_id or next(iter(registry.audio.keys()), None)
    if chosen_bgm and cursor_ms > 0:
        bgm_cues.append(
            BgmCue(
                cue_id="bgm_main_01",
                asset_id=chosen_bgm,
                start_ms=0,
                end_ms=cursor_ms,
                gain_db=-16.0,
            )
        )

    timeline = AudioTimeline(
        sample_rate=48000,
        total_duration_ms=max(1, cursor_ms),
        dialogue_cues=dialogue_cues,
        bgm_cues=bgm_cues,
        sfx_cues=[],
    )
    return timeline, shots
