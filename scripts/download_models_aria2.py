"""Resumable 16-connection aria2c downloader for ModelScope Diffusers weights."""

from __future__ import annotations

import argparse
import json
import subprocess
import urllib.request
from pathlib import Path
from typing import List


def list_modelscope_files(repo_id: str, revision: str = "master") -> List[dict]:
    url = f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files?Revision={revision}&Recursive=True"
    req = urllib.request.Request(url, headers={"User-Agent": "cinema-pipeline-downloader"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("Data", {}).get("Files", [])


def download_repo_aria2(
    repo_id: str,
    target_dir: Path,
    ignore_names: set[str] | None = None,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    files = list_modelscope_files(repo_id)
    ignore = ignore_names or set()
    aria_inputs: List[str] = []

    for f in files:
        if f.get("Type") == "tree":
            continue
        rel = f.get("Path", "")
        name = Path(rel).name
        if not rel or name in ignore or name.endswith(".ckpt"):
            continue
        dest = target_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        expected_size = int(f.get("Size", 0) or 0)
        if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
            continue
        url = f"https://www.modelscope.cn/models/{repo_id}/resolve/master/{rel}"
        aria_inputs.append(f"{url}\n  dir={dest.parent}\n  out={dest.name}\n")

    if not aria_inputs:
        print(f"[SKIP] {repo_id} already complete at {target_dir}", flush=True)
        return

    list_file = target_dir / ".aria2_inputs.txt"
    list_file.write_text("".join(aria_inputs), encoding="utf-8")
    print(f"[ARIA2] Downloading {len(aria_inputs)} files for {repo_id} -> {target_dir}", flush=True)
    subprocess.run(
        [
            "aria2c",
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "-x",
            "16",
            "-s",
            "16",
            "-j",
            "4",
            "-k",
            "4M",
            "--console-log-level=warn",
            "--summary-interval=30",
            "-i",
            str(list_file),
        ],
        check=True,
    )
    list_file.unlink(missing_ok=True)
    print(f"[DONE] {repo_id} ready at {target_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download cinema-pipeline Diffusers models via aria2c")
    parser.add_argument(
        "--models-root",
        "--cache-root",
        dest="models_root",
        default=str(Path.home() / "cinema-models"),
    )
    parser.add_argument(
        "--profile",
        default="flagship",
        choices=["starter", "flagship", "all"],
        help="flagship=(flux-kontext+wan2.2-i2v-a14b), starter=(animagine-xl-4.0+wan2.2-ti2v-5b), all=both",
    )
    args = parser.parse_args()
    root = Path(args.models_root).expanduser()

    if args.profile in {"flagship", "all"}:
        download_repo_aria2(
            "black-forest-labs/FLUX.1-Kontext-dev",
            root / "flux-kontext",
            ignore_names={"flux1-kontext-dev.safetensors", "ae.safetensors"},
        )
        download_repo_aria2(
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            root / "wan2.2-i2v-a14b",
        )

    if args.profile in {"starter", "all"}:
        download_repo_aria2(
            "cagliostrolab/animagine-xl-4.0",
            root / "animagine-xl-4.0",
            ignore_names={"animagine-xl-4.0.safetensors", "animagine-xl-4.0-opt.safetensors"},
        )
        download_repo_aria2(
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            root / "wan2.2-ti2v-5b",
        )


if __name__ == "__main__":
    main()
