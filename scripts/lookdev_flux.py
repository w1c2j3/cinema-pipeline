#!/usr/bin/env python3
"""4-GPU Look-Dev bench for FLUX.1-Kontext-dev across 4 mature theatrical art directions.

Each GPU renders one distinct mature, adult art style (excluding childish/flat-cel tags):
- GPU 0: style_a_analog95      (1995 Analog Theatrical Anime Film)
- GPU 1: style_b_painted_cinema (High-Budget Painted Anime Feature)
- GPU 2: style_c_arcane_oil     (Painterly Oil/Gouache 2.5D Concept Film)
- GPU 3: style_d_gritty_seinen  (Gritty Realistic Seinen Drama Film)

Per style, the worker renders:
1. `<style>_01_linche.png` via text-to-image (24yo adult Linche in dining car)
2. `<style>_02_holden.png` via FLUX.1-Kontext image conditioning on `01_linche.png`
   (preserving exact dining-car architecture, amber lamp, starry window, and porcelain teacup)

Outputs two 2x2 labeled contact sheets (`lookdev_grid_linche.png`, `lookdev_grid_holden.png`)
plus `lookdev_summary.json`.
"""

from __future__ import annotations

import argparse
import inspect
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@dataclass(frozen=True)
class LookDevStyle:
    key: str
    label: str
    linche_clip: str
    linche_t5: str
    holden_clip: str
    holden_t5: str


STYLES: List[LookDevStyle] = [
    LookDevStyle(
        key="style_a_analog95",
        label="A: 1995 Analog Theatrical Anime (Ghost in the Shell / Jin-Roh)",
        linche_clip=(
            "1995 theatrical anime film still, 35mm cel grain, adult woman 24, "
            "mahogany train dining car night, moody chiaroscuro lamp light"
        ),
        linche_t5=(
            "A 1995 theatrical hand-drawn Japanese anime feature film still photographed on 35mm celluloid "
            "with subtle halation, delicate multi-layered watercolor painted backgrounds, realistic adult facial "
            "bone structure, high bridge nose, narrow thoughtful eyes, muted desaturated shadows, and deep moody chiaroscuro. "
            "Medium close-up of Linche, a 24-year-old adult woman with ash-brown hair in a loose low bun, sharp mature jawline, "
            "wearing a weathered dark olive-khaki waxed canvas trench coat with visible stitching, a faded crimson wool scarf, "
            "and a small brass jeweler's monocle clipped near her collar. She sits calmly at a dark mahogany dining booth inside "
            "a vintage nocturnal express train, her finely drawn adult hand resting beside a steaming white porcelain teacup and "
            "an open brown leather-bound ledger. A warm brass shaded wall sconce casts amber rim light across one cheek while "
            "the rain-streaked arched window reveals deep indigo night skies, distant stars, and subtle interior reflection. "
            "Satoshi Kon and Mamoru Oshii theatrical lighting, rich shadow density, zero modern digital gloss."
        ),
        holden_clip=(
            "1995 theatrical anime film still, 35mm cel grain, reverse angle same train booth, "
            "gaunt man 38 silver temples charcoal military coat, moody chiaroscuro"
        ),
        holden_t5=(
            "Keep the exact 1995 theatrical hand-drawn anime film art direction, 35mm film grain, hand-painted mahogany booth, "
            "warm amber brass wall lamp, white porcelain teacup, and rain-streaked arched night window from the reference frame. "
            "Re-frame onto a reverse-angle over-the-shoulder medium close-up of Holden seated across the dark wooden table: "
            "a gaunt 38-year-old adult man with sharp sunken cheekbones, tired heavy-lidded eyes, dark hair with silver-streaked "
            "temples, and faint unshaven jawline stubble. He wears a tailored charcoal wool military greatcoat with tarnished brass "
            "buttons over a dark waistcoat and muted slate tie, leaning subtly forward into the warm amber pool of lamplight while "
            "deep indigo window twilight carves hard cinematic shadow across the opposite side of his face."
        ),
    ),
    LookDevStyle(
        key="style_b_painted_cinema",
        label="B: Painted Anime Feature (Violet Evergarden / Shinkai Interior)",
        linche_clip=(
            "Theatrical anime feature still, volumetric dust motes, richly painted background, "
            "adult woman 24 dark mahogany train dining car night, cinematic lighting"
        ),
        linche_t5=(
            "A prestige theatrical animated feature film still with dense architectural painting, crisp mature adult "
            "character rendering, intricate fabric weave, volumetric dust motes suspended in warm tungsten rays, anamorphic "
            "cinematic depth of field, and atmospheric night-train realism. Medium close-up of Linche, a poised 24-year-old "
            "adult woman with defined cheekbones, natural matte skin shading, and ash-brown hair swept into a low chignon "
            "with loose strands catching amber rim light. She wears a heavy olive-khaki waxed field coat over a dark wool "
            "collar, a deep burgundy-red wool scarf, and an antique brass loupe hanging by a fine chain. She sits inside an "
            "ornate dark mahogany railway dining car at night beside a steaming white porcelain teacup on a saucer and a worn "
            "leather field ledger. Warm tungsten light from the ribbed brass sconce illuminates woodgrain varnish and steam curls "
            "while deep Prussian-blue starlight glows softly outside the arched leaded glass window."
        ),
        holden_clip=(
            "Theatrical anime feature still, reverse angle same train dining booth, "
            "lean man 38 silver temples charcoal greatcoat, volumetric tungsten lighting"
        ),
        holden_t5=(
            "Preserve the exact prestige theatrical animated feature style, richly painted dark mahogany woodgrain, ribbed brass "
            "wall lamp, volumetric dust motes, steaming porcelain teacup, and Prussian-blue starry night window from the reference image. "
            "Shift camera to the reverse medium close-up across the dining table framing Holden, a composed 38-year-old adult man "
            "with mature gaunt facial structure, subtle crow's-feet, brushed-back dark hair salted with silver at the temples, "
            "and faint evening stubble. Dressed in a structured charcoal wool officer's coat with brushed brass buttons, dark "
            "vest, and knotted tie, he sits backlit by the cool starry window as warm tungsten sconce light defines his jaw, "
            "collar wool texture, and watchful gaze."
        ),
    ),
    LookDevStyle(
        key="style_c_arcane_oil",
        label="C: Painterly Oil/Gouache 2.5D Film (Arcane / Dishonored Concept)",
        linche_clip=(
            "Painterly oil gouache 2.5D animated film still, sculpted brushwork, adult woman 24, "
            "dark mahogany steam train dining car night, dramatic rim light"
        ),
        linche_t5=(
            "A high-craft 2.5D painterly animated feature still combining sculpted stylized realism with expressive oil and "
            "gouache impasto brushwork, visible directional paint strokes on skin planes, rich subsurface scattering, and dramatic "
            "theatrical chiaroscuro. Medium close-up of Linche, a weathered 24-year-old adult woman with angular bone structure, "
            "sharp observant eyes, and ash-brown hair tied in a utilitarian low bun. She wears a heavy textured olive-khaki "
            "waxed canvas coat with reinforced shoulder stitching, a richly woven crimson wool scarf, and an articulated brass "
            "watchmaker's monocle beside her lapel. She sits in a dark lacquered mahogany dining booth inside a nocturnal steam "
            "train beside a steaming white porcelain teacup and open scarred leather ledger. Dramatic warm amber sconce light "
            "sculpts one side of her face against painterly deep teal-indigo shadows and a glowing starry night window."
        ),
        holden_clip=(
            "Painterly oil gouache 2.5D film still, reverse angle same train booth, "
            "gaunt man 38 silver temples charcoal coat brass buttons, dramatic chiaroscuro"
        ),
        holden_t5=(
            "Maintain the identical 2.5D painterly oil and gouache brushwork, visible sculpted facial planes, dark lacquered "
            "mahogany train booth, warm amber wall sconce, porcelain teacup, and teal-indigo starry night window from the reference "
            "image. Re-compose to a reverse medium close-up across the table featuring Holden, a 38-year-old adult man with gaunt "
            "sculpted cheekbones, deep-set weary eyes, dark hair streaked with silver at the temples, and rough beard shadow. "
            "He wears a heavy charcoal wool military greatcoat with oxidized brass buttons over a tailored dark vest and silk tie, "
            "his weathered silhouette edged with warm amber rim light against the dark painted woodwork."
        ),
    ),
    LookDevStyle(
        key="style_d_gritty_seinen",
        label="D: Gritty Realistic Seinen Drama (Monster / MAPPA Film)",
        linche_clip=(
            "Gritty seinen animated thriller film still, realistic adult proportions, muted filmic palette, "
            "woman 24 dark mahogany train dining car night, moody shadow"
        ),
        linche_t5=(
            "A mature grounded seinen psychological-thriller animated feature still with naturalistic adult human anatomy, "
            "restrained pen-and-ink lineweight, muted desaturated cinematic color grading, subtle 35mm film grain, and somber "
            "noir atmosphere. Medium close-up of Linche, a 24-year-old adult woman with realistic understated features, subtle "
            "under-eye shadow, and ash-brown hair pinned in a practical low bun. She wears an understated dark olive-khaki "
            "waxed coat with fine seam wear, a dark crimson wool scarf, and a brass pocket loupe on a thin chain. She sits "
            "across a dark mahogany railway dining table at night near a plain steaming white porcelain teacup and open tan "
            "leather ledger. Low-key tungsten light from the wall lamp illuminates cigarette-thin wisps of tea steam and worn "
            "wood veneer while cold dark navy night glass reflects faintly behind her."
        ),
        holden_clip=(
            "Gritty seinen animated thriller film still, reverse angle same train booth, "
            "weary man 38 silver temples charcoal wool coat, noir lamp lighting"
        ),
        holden_t5=(
            "Preserve the exact gritty grounded seinen animated thriller style, realistic adult lineweight, muted desaturated "
            "grading, dark mahogany train booth, dim tungsten wall sconce, white porcelain teacup, and cold dark night window "
            "from the reference frame. Re-frame onto a reverse medium close-up of Holden seated opposite the table: a spare "
            "38-year-old adult man with austere narrow face, tired eyes, faint forehead creases, dark hair with silver temples, "
            "and trimmed stubble. Wearing a structured charcoal wool military coat with aged brass buttons over a dark waistcoat "
            "and tie, he remains half in noir shadow as dim tungsten light catches one cheekbone and the wool texture of his lapel."
        ),
    ),
]


def gentle_highlight_guard(rgb_img):
    """Soft highlight roll-off above 0.92 luminance to prevent harsh clipping."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.float32) / 255.0
    hi = np.maximum(0.0, arr - 0.92)
    arr = np.where(arr > 0.92, 0.92 + hi * 0.45, arr)
    return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


def load_kontext(model_path: str, device: str, dtype):
    """Load FLUX.1-Kontext pipeline using project loader when available."""
    try:
        from workers.model_loader import load_flux_kontext_pipeline

        return load_flux_kontext_pipeline(model_path, device, dtype)
    except Exception:
        from diffusers import FluxKontextPipeline

        is_local = Path(model_path).exists()
        return FluxKontextPipeline.from_pretrained(
            model_path,
            torch_dtype=dtype,
            local_files_only=is_local,
        ).to(device)


def _call_kontext(
    pipe,
    supports_prompt_2: bool,
    clip_prompt: str,
    t5_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    seed: int,
    device: str,
    ref_image=None,
):
    import torch

    generator = torch.Generator(device=device).manual_seed(seed)
    kwargs = {
        "prompt": clip_prompt if supports_prompt_2 else f"{clip_prompt}. {t5_prompt}",
        "width": width,
        "height": height,
        "num_inference_steps": steps,
        "guidance_scale": guidance_scale,
        "generator": generator,
    }
    if supports_prompt_2:
        kwargs["prompt_2"] = t5_prompt
        kwargs["max_sequence_length"] = 512
    if ref_image is not None:
        kwargs["image"] = ref_image

    try:
        out = pipe(**kwargs)
        used_prompt_2 = supports_prompt_2
    except TypeError:
        kwargs.pop("prompt_2", None)
        kwargs.pop("max_sequence_length", None)
        kwargs["prompt"] = f"{clip_prompt}. {t5_prompt}"
        out = pipe(**kwargs)
        used_prompt_2 = False

    return out.images[0], used_prompt_2


def style_worker(
    gpu_id: int,
    style_dict: Dict[str, str],
    model_path: str,
    out_dir_str: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    result_queue: mp.Queue,
) -> None:
    """Dedicated CUDA worker rendering one mature style (Linche T2I + Holden Kontext I2I)."""
    from PIL import Image
    import torch

    style = LookDevStyle(**style_dict)
    out_dir = Path(out_dir_str)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = f"cuda:{gpu_id}"
    is_rocm = getattr(torch.version, "hip", None) is not None
    torch.cuda.set_device(gpu_id)
    if not is_rocm:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(True)
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(True)
    torch.cuda.reset_peak_memory_stats(gpu_id)

    t0 = time.perf_counter()
    pipe = load_kontext(model_path, device, torch.bfloat16)
    try:
        call_params = inspect.signature(pipe.__call__).parameters
        supports_prompt_2 = "prompt_2" in call_params
    except Exception:
        supports_prompt_2 = False

    linche_seed = 9501 + gpu_id * 31
    holden_seed = 9701 + gpu_id * 31

    with torch.inference_mode():
        linche_img, used_p2_linche = _call_kontext(
            pipe=pipe,
            supports_prompt_2=supports_prompt_2,
            clip_prompt=style.linche_clip,
            t5_prompt=style.linche_t5,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=linche_seed,
            device=device,
            ref_image=None,
        )
        linche_img = gentle_highlight_guard(linche_img)
        linche_path = out_dir / f"{style.key}_01_linche.png"
        linche_img.save(linche_path)

        ref_pil = Image.open(linche_path).convert("RGB")
        holden_img, used_p2_holden = _call_kontext(
            pipe=pipe,
            supports_prompt_2=supports_prompt_2,
            clip_prompt=style.holden_clip,
            t5_prompt=style.holden_t5,
            width=width,
            height=height,
            steps=steps,
            guidance_scale=guidance_scale,
            seed=holden_seed,
            device=device,
            ref_image=ref_pil,
        )
        holden_img = gentle_highlight_guard(holden_img)
        holden_path = out_dir / f"{style.key}_02_holden.png"
        holden_img.save(holden_path)

    elapsed = round(time.perf_counter() - t0, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated(gpu_id) / (1024**3), 2)

    result_queue.put(
        {
            "gpu_id": gpu_id,
            "style": style.key,
            "label": style.label,
            "linche_path": str(linche_path),
            "holden_path": str(holden_path),
            "linche_size": list(linche_img.size),
            "holden_size": list(holden_img.size),
            "linche_seed": linche_seed,
            "holden_seed": holden_seed,
            "used_prompt_2": bool(used_p2_linche and used_p2_holden),
            "elapsed_sec": elapsed,
            "peak_vram_gb": peak_vram_gb,
        }
    )


def _load_font(size: int = 20):
    from PIL import ImageFont

    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def build_contact_sheet(
    records: List[dict],
    path_key: str,
    out_path: Path,
    title: str,
) -> None:
    """Assemble a clean 2x2 labeled contact sheet with consistent 640x360 tiles."""
    from PIL import Image, ImageDraw

    tile_w, tile_h = 640, 360
    header_h = 40
    top_banner_h = 48
    pad = 16

    canvas_w = pad * 3 + tile_w * 2
    canvas_h = top_banner_h + pad * 3 + (header_h + tile_h) * 2
    sheet = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(sheet)
    title_font = _load_font(24)
    label_font = _load_font(18)

    draw.text((pad, 12), title, fill=(235, 224, 198), font=title_font)

    ordered = sorted(records, key=lambda r: r["gpu_id"])
    for idx, rec in enumerate(ordered[:4]):
        row, col = divmod(idx, 2)
        x = pad + col * (tile_w + pad)
        y = top_banner_h + pad + row * (header_h + tile_h + pad)

        draw.rectangle([x, y, x + tile_w, y + header_h], fill=(32, 36, 46))
        draw.text((x + 10, y + 10), rec["label"], fill=(240, 240, 240), font=label_font)

        tile = Image.open(rec[path_key]).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x, y + header_h))

    sheet.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 4-GPU FLUX.1-Kontext Look-Dev benchmark.")
    parser.add_argument(
        "--model",
        default=os.path.expanduser("~/cinema-models/flux-kontext"),
        help="Path to local FLUX.1-Kontext-dev model directory.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO_ROOT / "projects" / "chronolith" / "world" / "lookdev"),
        help="Directory for generated look-dev outputs.",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--guidance-scale", type=float, default=3.5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    procs: List[mp.Process] = []

    wall_t0 = time.perf_counter()
    for gpu_id, style in enumerate(STYLES):
        p = ctx.Process(
            target=style_worker,
            args=(
                gpu_id,
                asdict(style),
                args.model,
                str(out_dir),
                args.width,
                args.height,
                args.steps,
                args.guidance_scale,
                result_queue,
            ),
        )
        p.start()
        procs.append(p)

    records: List[dict] = []
    for _ in STYLES:
        records.append(result_queue.get())

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Look-Dev worker exited with status {p.exitcode}")

    grid_linche = out_dir / "lookdev_grid_linche.png"
    grid_holden = out_dir / "lookdev_grid_holden.png"
    build_contact_sheet(
        records,
        path_key="linche_path",
        out_path=grid_linche,
        title="CHRONOLITH LOOK-DEV — LINCHE (24yo Adult, Nocturnal Dining Car)",
    )
    build_contact_sheet(
        records,
        path_key="holden_path",
        out_path=grid_holden,
        title="CHRONOLITH LOOK-DEV — HOLDEN (38yo Adult, Kontext Reverse Angle)",
    )

    total_wall = round(time.perf_counter() - wall_t0, 2)
    summary = {
        "model": args.model,
        "steps": args.steps,
        "guidance_scale": args.guidance_scale,
        "requested_size": [args.width, args.height],
        "total_wall_sec": total_wall,
        "grids": {
            "linche": str(grid_linche),
            "holden": str(grid_holden),
        },
        "styles": sorted(records, key=lambda r: r["gpu_id"]),
    }
    summary_path = out_dir / "lookdev_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
