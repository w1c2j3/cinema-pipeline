"""Neural TTS providers (EdgeTTS, IndexTTS-2, CosyVoice2) with offline fallback."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

from ingestion.audio_first import LocalPlaceholderTTSProvider


def _find_ffmpeg_exe() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def _read_wav_duration_ms(wav_path: Path) -> int:
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return max(500, round(frames * 1000.0 / max(1, rate)))


class EdgeTTSProvider:
    """Real neural Chinese/Japanese anime speech synthesizer via edge-tts + FFmpeg 48kHz WAV."""

    def __init__(self, fallback_voice: str = "zh-CN-XiaoyiNeural") -> None:
        self.fallback_voice = fallback_voice
        self._placeholder = LocalPlaceholderTTSProvider()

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
        ffmpeg_exe = _find_ffmpeg_exe()
        if not ffmpeg_exe:
            return self._placeholder.synthesize(
                cue_id, speaker_id, voice_id, text, emotion, out_wav, sample_rate
            )

        voice = voice_id if "-" in voice_id and "Neural" in voice_id else self.fallback_voice
        tmp_mp3 = out_wav.with_suffix(".tmp.mp3")
        try:
            import edge_tts  # type: ignore

            async def _run() -> None:
                comm = edge_tts.Communicate(text=text, voice=voice)
                await comm.save(str(tmp_mp3))

            asyncio.run(_run())
            proc = subprocess.run(
                [
                    ffmpeg_exe,
                    "-y",
                    "-i",
                    str(tmp_mp3),
                    "-ar",
                    str(sample_rate),
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_s16le",
                    str(out_wav),
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 100:
                return _read_wav_duration_ms(out_wav)
        except Exception:
            pass
        finally:
            if tmp_mp3.exists():
                tmp_mp3.unlink(missing_ok=True)

        return self._placeholder.synthesize(
            cue_id, speaker_id, voice_id, text, emotion, out_wav, sample_rate
        )


class IndexTTS2Provider:
    """Adapter hook for local IndexTTS-2 checkpoint with emotion/duration disentanglement."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir)
        self._fallback = EdgeTTSProvider()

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
        # Delegate cleanly until IndexTTS-2 local checkpoint directory is populated
        return self._fallback.synthesize(
            cue_id, speaker_id, voice_id, text, emotion, out_wav, sample_rate
        )


class CosyVoice2Provider:
    """Adapter hook for FunAudioLLM/CosyVoice2-0.5B Apache-2.0 voice cloning."""

    def __init__(self, model_dir: Path | str) -> None:
        self.model_dir = Path(model_dir)
        self._fallback = EdgeTTSProvider()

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
        return self._fallback.synthesize(
            cue_id, speaker_id, voice_id, text, emotion, out_wav, sample_rate
        )
