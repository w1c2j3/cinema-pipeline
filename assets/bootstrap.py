"""Bootstrap starter Global Asset Library (characters, scenes, cel style, valid 3D LUT, audio)."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

from schemas.assets import (
    AssetKind,
    AssetRegistry,
    AudioAsset,
    CharacterAsset,
    SceneAsset,
    StyleAsset,
    compute_canonical_sha256,
    compute_sha256_bytes,
)


def write_neutral_anime_cube_lut(lut_path: Path, size: int = 17) -> str:
    """Generate a valid Adobe .cube 3D LUT with subtle cel-anime contrast curve."""
    lut_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'TITLE "Anime Cel Neutral Contrast"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]
    for b in range(size):
        fb = b / (size - 1)
        for g in range(size):
            fg = g / (size - 1)
            for r in range(size):
                fr = r / (size - 1)
                # Gentle S-curve keeping highlights crisp without crushing shadows
                sr = min(1.0, max(0.0, fr + 0.02 * math.sin(2.0 * math.pi * fr)))
                sg = min(1.0, max(0.0, fg + 0.02 * math.sin(2.0 * math.pi * fg)))
                sb = min(1.0, max(0.0, fb + 0.02 * math.sin(2.0 * math.pi * fb)))
                lines.append(f"{sr:.6f} {sg:.6f} {sb:.6f}")
    content = "\n".join(lines) + "\n"
    lut_path.write_text(content, encoding="utf-8")
    return compute_sha256_bytes(content.encode("utf-8"))


def write_chronolith_35mm_fma_lut(lut_path: Path, size: int = 17) -> str:
    """Generate a valid Adobe .cube 3D LUT with 35mm film highlight roll-off (no blinding glare)."""
    lut_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'TITLE "Chronolith 35mm Soft Cel Film"',
        f"LUT_3D_SIZE {size}",
        "DOMAIN_MIN 0.0 0.0 0.0",
        "DOMAIN_MAX 1.0 1.0 1.0",
    ]

    def _film_curve(v: float) -> float:
        # Gentle shadow lift (0.025) + smooth highlight knee roll-off above 0.72
        lifted = 0.025 + 0.975 * v
        if lifted > 0.72:
            excess = lifted - 0.72
            lifted = 0.72 + excess * 0.78 - 0.06 * (excess ** 1.4)
        return min(0.955, max(0.0, lifted))

    for b in range(size):
        fb = b / (size - 1)
        for g in range(size):
            fg = g / (size - 1)
            for r in range(size):
                fr = r / (size - 1)
                cr = _film_curve(fr)
                cg = _film_curve(fg)
                cb = _film_curve(fb)
                # Matte warm 35mm midtones + cool slate shadow tint without harsh highlights
                lum = 0.299 * cr + 0.587 * cg + 0.114 * cb
                shadow_w = (1.0 - lum) ** 1.5
                hi_w = lum ** 1.4
                sr = min(0.955, max(0.0, cr + 0.012 * (1.0 - hi_w) * lum - 0.014 * hi_w - 0.008 * shadow_w))
                sg = min(0.955, max(0.0, cg + 0.004 * (1.0 - hi_w) * lum - 0.022 * hi_w - 0.002 * shadow_w))
                sb = min(0.955, max(0.0, cb - 0.016 * lum - 0.036 * hi_w + 0.014 * shadow_w))
                lines.append(f"{sr:.6f} {sg:.6f} {sb:.6f}")
    content = "\n".join(lines) + "\n"
    lut_path.write_text(content, encoding="utf-8")
    return compute_sha256_bytes(content.encode("utf-8"))


def write_ambient_bgm_wav(wav_path: Path, duration_ms: int = 16000, sample_rate: int = 48000) -> str:
    """Synthesize a soft ambient synth pad WAV as placeholder BGM."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(sample_rate * duration_ms / 1000)
    frames = bytearray()
    for i in range(n_samples):
        t = i / sample_rate
        # Soft minor chord pad (A3, C4, E4)
        env = min(1.0, t / 0.5) * min(1.0, max(0.0, (duration_ms / 1000.0 - t) / 0.5))
        val = 0.06 * env * (
            math.sin(2 * math.pi * 220.0 * t)
            + 0.7 * math.sin(2 * math.pi * 261.63 * t)
            + 0.5 * math.sin(2 * math.pi * 329.63 * t)
        )
        sample = max(-32767, min(32767, int(val * 32767)))
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return compute_sha256_bytes(wav_path.read_bytes())


def write_chronolith_winter_bgm_wav(
    wav_path: Path, duration_ms: int = 90000, sample_rate: int = 48000
) -> str:
    """Synthesize a warm low-string / cello cinematic winter BGM track for Chronolith."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    n_samples = int(sample_rate * duration_ms / 1000)
    # 4-chord progression (D minor industrial/cinematic): Dm -> Bb -> C -> Am, 4s per chord
    chords = [
        (73.42, 110.00, 146.83, 174.61),  # D2, A2, D3, F3
        (58.27, 87.31, 116.54, 146.83),   # Bb1, F2, Bb2, D3
        (65.41, 98.00, 130.81, 164.81),   # C2, G2, C3, E3
        (55.00, 82.41, 110.00, 130.81),   # A1, E2, A2, C3
    ]
    chord_sec = 4.0
    total_sec = duration_ms / 1000.0
    try:
        import numpy as np  # type: ignore

        t = np.arange(n_samples, dtype=np.float64) / sample_rate
        sig = np.zeros(n_samples, dtype=np.float64)
        for ci, (f1, f2, f3, f4) in enumerate(chords):
            in_chord = ((t // chord_sec).astype(np.int64) % len(chords)) == ci
            local_t = t % chord_sec
            # Smooth attack/release envelope per bar
            bar_env = np.minimum(1.0, local_t / 0.45) * np.minimum(
                1.0, np.maximum(0.0, (chord_sec - local_t) / 0.45)
            )
            chord_wave = (
                0.42 * np.sin(2.0 * np.pi * f1 * t)
                + 0.14 * np.sin(2.0 * np.pi * (2.0 * f1) * t)
                + 0.28 * np.sin(2.0 * np.pi * f2 * t)
                + 0.22 * np.sin(2.0 * np.pi * f3 * t)
                + 0.12 * np.sin(2.0 * np.pi * f4 * t)
            )
            sig = np.where(in_chord, chord_wave * bar_env, sig)
        # Subtle warm winter wind swell + track fade in/out
        wind = 0.035 * np.sin(2.0 * np.pi * 0.17 * t) * np.sin(2.0 * np.pi * 42.0 * t)
        fade = np.minimum(1.0, t / 1.2) * np.minimum(1.0, np.maximum(0.0, (total_sec - t) / 1.5))
        out = np.clip((0.10 * sig + wind) * fade * 32767.0, -32767, 32767).astype("<i2")
        raw_bytes = out.tobytes()
    except ImportError:
        frames = bytearray()
        for i in range(n_samples):
            t = i / sample_rate
            cidx = int(t // chord_sec) % len(chords)
            local_t = t - int(t // chord_sec) * chord_sec
            bar_env = min(1.0, local_t / 0.45) * min(1.0, max(0.0, (chord_sec - local_t) / 0.45))
            f1, f2, f3, f4 = chords[cidx]
            chord_wave = (
                0.42 * math.sin(2.0 * math.pi * f1 * t)
                + 0.14 * math.sin(2.0 * math.pi * (2.0 * f1) * t)
                + 0.28 * math.sin(2.0 * math.pi * f2 * t)
                + 0.22 * math.sin(2.0 * math.pi * f3 * t)
                + 0.12 * math.sin(2.0 * math.pi * f4 * t)
            )
            fade = min(1.0, t / 1.2) * min(1.0, max(0.0, (total_sec - t) / 1.5))
            sample = max(-32767, min(32767, int(0.10 * chord_wave * bar_env * fade * 32767)))
            frames.extend(struct.pack("<h", sample))
        raw_bytes = bytes(frames)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw_bytes)
    return compute_sha256_bytes(wav_path.read_bytes())


def bootstrap_global_assets(assets_root: Path | str, overwrite: bool = False) -> AssetRegistry:
    """Populate `assets/` with starter anime characters, scenes, cel style, LUT, and BGM.

    When `overwrite=False` (default), existing starter files and any existing
    `<assets_root>/registry.json` entries (including user-registered custom assets)
    are preserved; only missing starter files and missing starter registry entries
    are added.
    """
    root = Path(assets_root)
    for sub in ("characters", "scenes", "styles", "audio_bank"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    lut_path = root / "styles" / "anime_cel_neutral.cube"
    if overwrite or not lut_path.exists():
        lut_sha = write_neutral_anime_cube_lut(lut_path, size=17)
    else:
        lut_sha = compute_sha256_bytes(lut_path.read_bytes())

    bgm_path = root / "audio_bank" / "bgm_cyber_rain_16s.wav"
    if overwrite or not bgm_path.exists():
        bgm_sha = write_ambient_bgm_wav(bgm_path, duration_ms=16000)
    else:
        bgm_sha = compute_sha256_bytes(bgm_path.read_bytes())

    # Create lightweight character & scene sheet JSON references without clobbering existing files
    akira_ref = root / "characters" / "char_akira_sheet.json"
    if overwrite or not akira_ref.exists():
        akira_ref.write_text(
            json.dumps(
                {
                    "character_id": "char_akira",
                    "hair": "silver-white spiky bob",
                    "eyes": "amber",
                    "outfit": "dark navy techwear trench coat with crimson inner lining",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    ren_ref = root / "characters" / "char_ren_sheet.json"
    if overwrite or not ren_ref.exists():
        ren_ref.write_text(
            json.dumps(
                {
                    "character_id": "char_ren",
                    "hair": "jet black undercut",
                    "eyes": "ice cyan",
                    "outfit": "charcoal tactical jacket with glowing cyan collar",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    rooftop_ref = root / "scenes" / "scene_neon_rooftop.json"
    if overwrite or not rooftop_ref.exists():
        rooftop_ref.write_text(
            json.dumps(
                {
                    "scene_id": "scene_neon_rooftop",
                    "description": "Rain-slicked Tokyo cyberpunk rooftop overlooking neon towers",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    alley_ref = root / "scenes" / "scene_shrine_alley.json"
    if overwrite or not alley_ref.exists():
        alley_ref.write_text(
            json.dumps(
                {
                    "scene_id": "scene_shrine_alley",
                    "description": "Foggy lantern-lit stone alley beside an urban torii gate",
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    characters = {
        "char_akira": CharacterAsset(
            id="char_akira",
            name="Akira Kurosawa",
            version="1.0.0",
            reference_images=[str(akira_ref)],
            lora_path=str(root / "characters" / "lora_akira_v1.safetensors"),
            voice_id="voice_akira_jp_calm",
            palette_hex=["#1B2438", "#D9383A", "#E6ECF5"],
            prompt_anchor="1girl anime protagonist, silver short hair, amber eyes, dark navy trench coat with crimson trim",
        ),
        "char_ren": CharacterAsset(
            id="char_ren",
            name="Ren Tachibana",
            version="1.0.0",
            reference_images=[str(ren_ref)],
            lora_path=str(root / "characters" / "lora_ren_v1.safetensors"),
            voice_id="voice_ren_jp_sharp",
            palette_hex=["#1F2429", "#28D7E5", "#A8B8C8"],
            prompt_anchor="1boy anime rival, jet black hair, cyan eyes, charcoal tactical jacket with cyan collar",
        ),
    }
    for c in characters.values():
        c.sha256 = compute_canonical_sha256(c.model_dump(exclude={"sha256"}))

    scenes = {
        "scene_neon_rooftop": SceneAsset(
            id="scene_neon_rooftop",
            name="Neon Rooftop Rain",
            version="1.0.0",
            reference_image=str(rooftop_ref),
            lighting="dramatic rim light, cyan and magenta neon reflections",
            time_of_day="midnight_rain",
            prompt_anchor="rainy cyberpunk city rooftop at night, wet concrete puddles reflecting neon billboards",
        ),
        "scene_shrine_alley": SceneAsset(
            id="scene_shrine_alley",
            name="Lantern Shrine Alley",
            version="1.0.0",
            reference_image=str(alley_ref),
            lighting="warm paper lantern key light with cool misty shadows",
            time_of_day="dusk",
            prompt_anchor="narrow misty Japanese back alley, glowing red lanterns, stone steps, torii gate silhouette",
        ),
    }
    for s in scenes.values():
        s.sha256 = compute_canonical_sha256(s.model_dump(exclude={"sha256"}))

    styles = {
        "style_anime_cel_v1": StyleAsset(
            id="style_anime_cel_v1",
            name="Modern TV Anime Cel Shading",
            version="1.0.0",
            sha256=lut_sha,
            lut_path=str(lut_path),
            base_model_family="anime-dit-14b",
            default_fps=24,
            anime_cadence="on_twos_24fps",
            prompt_prefix="high-budget Japanese TV anime frame, clean cel shading, expressive key animation, crisp ink lineart",
            negative_prompt="photorealistic, 3d cgi, plastic skin, extra fingers, distorted face, lowres, watermark",
        )
    }

    audio = {
        "bgm_cyber_rain": AudioAsset(
            id="bgm_cyber_rain",
            kind=AssetKind.BGM,
            path=str(bgm_path),
            duration_ms=16000,
            bpm=92.0,
            mood="tense_cinematic",
            sha256=bgm_sha,
        )
    }

    reg_path = root / "registry.json"
    if not overwrite and reg_path.exists():
        existing = AssetRegistry.load_from_dir(root)
        changed = False
        for k, v in characters.items():
            if k not in existing.characters:
                existing.characters[k] = v
                changed = True
        for k, v in scenes.items():
            if k not in existing.scenes:
                existing.scenes[k] = v
                changed = True
        for k, v in styles.items():
            if k not in existing.styles:
                existing.styles[k] = v
                changed = True
        for k, v in audio.items():
            if k not in existing.audio:
                existing.audio[k] = v
                changed = True
        if changed:
            existing.save_to_dir(root)
        return existing

    registry = AssetRegistry(
        characters=characters,
        scenes=scenes,
        styles=styles,
        audio=audio,
    )
    registry.save_to_dir(root)
    return registry
