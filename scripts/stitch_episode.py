"""Concatenate rendered Act MP4 files seamlessly into a full multi-act episode MP4."""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qc_and_post.lut_and_ffmpeg import resolve_ffmpeg_executable


def stitch_episode_acts(inputs: list[Path], output: Path, reencode: bool = False) -> Path:
    """Stitch ordered Act MP4 videos into a single continuous episode file."""
    if not inputs:
        raise ValueError("At least one input MP4 is required.")
    for inp in inputs:
        if not inp.exists():
            raise FileNotFoundError(f"Missing Act video: {inp}")

    ffmpeg_bin = resolve_ffmpeg_executable()
    if not ffmpeg_bin:
        raise RuntimeError("No FFmpeg executable found in PATH or imageio_ffmpeg.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as fh:
        for inp in inputs:
            safe_p = str(inp.resolve()).replace("'", "'\\''")
            fh.write(f"file '{safe_p}'\n")
        concat_list = Path(fh.name)

    try:
        cmd = [ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_list)]
        if reencode:
            cmd.extend(["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-c:a", "aac", "-b:a", "192k"])
        else:
            cmd.extend(["-c", "copy"])
        cmd.append(str(output.resolve()))
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 and not reencode:
            return stitch_episode_acts(inputs, output, reencode=True)
        if proc.returncode != 0:
            raise RuntimeError(f"FFmpeg stitch failed:\n{proc.stderr[-500:]}")
    finally:
        concat_list.unlink(missing_ok=True)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Stitch Chronolith Act MP4s into full episode MP4")
    parser.add_argument("--inputs", nargs="+", required=True, help="Ordered list of Act MP4 paths")
    parser.add_argument("--output", required=True, help="Target stitched MP4 path")
    parser.add_argument("--reencode", action="store_true", help="Force H.264/AAC normalization pass")
    args = parser.parse_args()

    out = stitch_episode_acts([Path(p) for p in args.inputs], Path(args.output), reencode=args.reencode)
    print(f"[DONE] Stitched episode written to {out}")


if __name__ == "__main__":
    main()
