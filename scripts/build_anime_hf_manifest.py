#!/usr/bin/env python3
"""Build a verified `rwkv_datalake` JSONL manifest from downloaded anime HF video datasets.

Supports:
  - Paired `<clip>.mp4` + `<clip>.txt` layouts (e.g. svjack Anime_Landscape / Genshin / AniSora)
  - `dataset.json` metadata layouts (e.g. linoyts/animeshooter-multishot-iclora)
  - Strict media validation via `qc_and_post.media_probe.probe_video_file` so corrupt or
    too-short clips never enter latent encoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qc_and_post.media_probe import probe_media_file

_DEFAULT_ANIME_PROMPT = "high quality 2D anime animation, smooth motion, clean lineart, cinematic lighting"
_DEFAULT_NEG = (
    "blinding light, flashing, exposure flicker, lens flare, glowing particles, sparks, "
    "morphing, distorted face, static frozen image, slideshow, watermark, subtitles, blurry"
)


def _load_json_captions(root: Path) -> Dict[str, str]:
    captions: Dict[str, str] = {}
    for meta_name in ("dataset.json", "metadata.json", "captions.json"):
        meta_path = root / meta_name
        if not meta_path.is_file():
            continue
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rows = data if isinstance(data, list) else (data.get("data") or data.get("items") or [])
        if isinstance(rows, dict):
            for k, v in rows.items():
                if isinstance(v, str) and v.strip():
                    captions[Path(k).name] = v.strip()
        elif isinstance(rows, list):
            for item in rows:
                if not isinstance(item, dict):
                    continue
                vid = item.get("video") or item.get("video_path") or item.get("file_name") or item.get("path") or ""
                cap = item.get("caption") or item.get("prompt") or item.get("text") or item.get("description") or ""
                if isinstance(vid, str) and vid.strip() and isinstance(cap, str) and cap.strip():
                    captions[Path(vid).name] = cap.strip()
    return captions


def build_manifest(
    dataset_root: Path,
    output_manifest: Path,
    *,
    min_frames: int = 17,
    max_clips: int = 0,
) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    skipped_invalid = 0
    seen_paths: set[str] = set()

    subdirs = sorted([p for p in dataset_root.iterdir() if p.is_dir()]) if dataset_root.is_dir() else []
    if not subdirs:
        subdirs = [dataset_root]

    for sub in subdirs:
        source_tag = sub.name
        json_caps = _load_json_captions(sub)
        mp4s = sorted(sub.rglob("*.mp4"))
        for mp4 in mp4s:
            if any(part.startswith(".") for part in mp4.relative_to(sub).parts):
                continue
            resolved = str(mp4.resolve())
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)

            probe = probe_media_file(mp4)
            if not probe.is_valid or (probe.frame_count or 0) < min_frames or probe.file_size < 4096:
                skipped_invalid += 1
                continue

            caption = ""
            txt_sidecar = mp4.with_suffix(".txt")
            if txt_sidecar.is_file():
                try:
                    caption = txt_sidecar.read_text(encoding="utf-8", errors="ignore").strip()
                except Exception:
                    caption = ""
            if not caption:
                caption = json_caps.get(mp4.name, "") or json_caps.get(mp4.stem, "")
            if not caption:
                caption = _DEFAULT_ANIME_PROMPT
            if "anime" not in caption.lower() and "cel" not in caption.lower():
                caption = f"anime style, {caption}"

            digest = hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:10]
            shot_id = f"{source_tag}_{digest}"
            rows.append(
                {
                    "shot_id": shot_id,
                    "source": source_tag,
                    "clip_path": resolved,
                    "video": resolved,
                    "video_prompt": caption,
                    "video_negative_prompt": _DEFAULT_NEG,
                    "fps": int(round(probe.fps)) if (probe.fps and probe.fps > 0) else 24,
                    "width": probe.width or 0,
                    "height": probe.height or 0,
                    "frame_count": probe.frame_count or 0,
                    "qc_passed": True,
                    "qc_score": 1.0,
                }
            )
            if max_clips > 0 and len(rows) >= max_clips:
                break
        if max_clips > 0 and len(rows) >= max_clips:
            break

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    return {
        "dataset_root": str(dataset_root),
        "output_manifest": str(output_manifest),
        "valid_clips": len(rows),
        "skipped_invalid": skipped_invalid,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build verified anime video manifest for RWKV latent encoding")
    parser.add_argument("--dataset-root", required=True, help="Directory containing downloaded anime video datasets")
    parser.add_argument("--output-manifest", required=True, help="Output JSONL manifest path")
    parser.add_argument("--min-frames", type=int, default=17, help="Minimum valid frames per clip")
    parser.add_argument("--max-clips", type=int, default=0, help="Optional cap on total clips (0 = unlimited)")
    args = parser.parse_args()

    summary = build_manifest(
        Path(args.dataset_root).expanduser(),
        Path(args.output_manifest).expanduser(),
        min_frames=args.min_frames,
        max_clips=args.max_clips,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
