"""Maximum-efficiency multi-process resident 4-GPU Blackwell workers (Animagine-XL 4.0 + Wan 2.2)."""

from __future__ import annotations

import inspect
import multiprocessing as mp
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional

from models.rwkv_video.config import KernelBackend
from qc_and_post.qc import QCReport, evaluate_shot_qc
from schemas.storyboard import RenderStage, Shot, ShotType, Storyboard
from workers.ipc_client import EngineIpcClient, read_shm_bytes
from workers.model_loader import (
    detect_image_pipeline_kind,
    detect_wan_native_fps,
    load_flux_kontext_pipeline,
    load_sdxl_pipeline,
    load_wan22_i2v_pipeline,
)
from workers.pb_wire import BackendKind, PrecisionKind
from workers.router import route_shot
from workers.scheduler import RenderJobResult, StageRunSummary
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    create_video_backend,
)


def _save_ppm_p6(rgb_img, ppm_path: Path) -> None:
    """Write a PIL RGB image directly as binary PPM (P6) for zero-overhead C++ CUDA ingestion."""
    ppm_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = rgb_img.size
    raw = rgb_img.convert("RGB").tobytes()
    with open(ppm_path, "wb") as fh:
        fh.write(f"P6\n{w} {h}\n255\n".encode("ascii"))
        fh.write(raw)


def _dataset_worker(
    gpu_id: int,
    tasks: List[Dict[str, Any]],
    model_id: str,
    width: int,
    height: int,
    steps: int,
    batch_size: int,
    init_from_config: bool,
    out_queue: mp.Queue,
) -> None:
    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.set_float32_matmul_precision("high")
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")

        t_load0 = time.perf_counter()
        pipe = load_sdxl_pipeline(
            model_id,
            device=device,
            dtype=torch.bfloat16,
            init_from_config=init_from_config,
        )
        pipe.set_progress_bar_config(disable=True)
        load_sec = time.perf_counter() - t_load0

        produced: List[Dict[str, Any]] = []
        t_gen0 = time.perf_counter()
        eff_bs = max(1, batch_size)
        for start in range(0, len(tasks), eff_bs):
            chunk = tasks[start : start + eff_bs]
            prompts = [t["caption"] for t in chunk]
            negs = [t["negative_prompt"] for t in chunk]
            gens = [torch.Generator(device=device).manual_seed(int(t["seed"])) for t in chunk]
            imgs = pipe(
                prompt=prompts,
                negative_prompt=negs,
                width=width,
                height=height,
                num_inference_steps=steps,
                guidance_scale=6.0,
                generator=gens,
            ).images
            for task, img in zip(chunk, imgs):
                out_p = Path(task["image_path"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_p)
                produced.append({"image_path": str(out_p), "gpu_id": gpu_id})
        torch.cuda.synchronize(device)
        gen_sec = time.perf_counter() - t_gen0
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        out_queue.put(
            {
                "gpu_id": gpu_id,
                "load_sec": round(load_sec, 2),
                "gen_sec": round(gen_sec, 2),
                "peak_vram_mb": round(peak_vram_mb, 1),
                "produced": produced,
            }
        )
    except Exception:
        out_queue.put({"gpu_id": gpu_id, "error": traceback.format_exc()})


def generate_character_dataset_4gpu(
    samples: List[Dict[str, Any]],
    negative_prompt: str,
    model_id: str = "cagliostrolab/animagine-xl-4.0",
    num_gpus: int = 4,
    width: int = 1024,
    height: int = 1024,
    steps: int = 20,
    batch_size: int = 4,
    init_from_config: bool = False,
) -> Dict[str, Any]:
    """Generate multi-angle character LoRA training dataset across all N GPUs concurrently."""
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(num_gpus)]
    for i, item in enumerate(samples):
        shards[i % num_gpus].append(
            {
                "image_path": item["image_path"],
                "caption": item["caption"],
                "negative_prompt": negative_prompt,
                "seed": 4200 + i * 31,
            }
        )

    procs = [
        ctx.Process(
            target=_dataset_worker,
            args=(gid, shards[gid], model_id, width, height, steps, batch_size, init_from_config, q),
        )
        for gid in range(num_gpus)
        if shards[gid]
    ]
    t0 = time.perf_counter()
    for p in procs:
        p.start()
    stats = [q.get() for _ in procs]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Dataset worker exited with code {p.exitcode}")
    for st in stats:
        if "error" in st:
            raise RuntimeError(f"Dataset worker GPU {st.get('gpu_id')} failed:\n{st['error']}")
    wall = time.perf_counter() - t0
    return {
        "total_images": len(samples),
        "wall_sec": round(wall, 2),
        "images_per_sec": round(len(samples) / max(1e-6, wall), 3),
        "gpu_stats": sorted(stats, key=lambda x: x["gpu_id"]),
    }


def _snap_wan_frame_count(raw_frames: int, min_frames: int = 25, max_frames: int = 81) -> int:
    """Wan 2.2 requires frame count = 4*k + 1."""
    clamped = max(min_frames, min(max_frames, raw_frames))
    k = max(1, round((clamped - 1) / 4))
    return 4 * k + 1


def _render_worker_process(
    gpu_id: int,
    tasks_dicts: List[Dict[str, Any]],
    storyboard_json: str,
    stage_str: str,
    socket_path: str,
    stage_dir_str: str,
    image_model_id: str,
    video_model_id: str,
    lora_paths: List[str],
    wan_steps: int,
    wan_max_frames: int,
    wan_batch_size: int,
    scene_plate_paths: Dict[str, str],
    char_plate_paths: Dict[str, str],
    init_from_config: bool,
    video_backend_str: str,
    rwkv_checkpoint: Optional[str],
    rwkv_kernel_str: str,
    compile_video: bool,
    keep_image_model_resident: bool,
    out_queue: mp.Queue,
) -> None:
    try:
        _render_worker_impl(
            gpu_id,
            tasks_dicts,
            storyboard_json,
            stage_str,
            socket_path,
            stage_dir_str,
            image_model_id,
            video_model_id,
            lora_paths,
            wan_steps,
            wan_max_frames,
            wan_batch_size,
            scene_plate_paths,
            char_plate_paths,
            init_from_config,
            video_backend_str,
            rwkv_checkpoint,
            rwkv_kernel_str,
            compile_video,
            keep_image_model_resident,
            out_queue,
        )
    except Exception:
        out_queue.put({"gpu_id": gpu_id, "error": traceback.format_exc()})


_WAN_VIDEO_NEG = (
    "blinding light, flashing, exposure flicker, lens flare, glowing particles, sparks, "
    "morphing, distorted face, static frozen image, slideshow, watermark, blurry"
)


def _soft_rolloff_keyframe(rgb_img):
    """Normalize keyframe brightness and compress blinding highlights above 0.82."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.float32) / 255.0
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    mean_lum = float(np.mean(luma))
    gain = min(1.18, max(0.78, 0.38 / max(mean_lum, 0.08)))
    arr = np.clip(arr * gain, 0.0, 1.0)
    hi = np.maximum(0.0, arr - 0.82)
    arr = np.where(arr > 0.82, 0.82 + hi * 0.34, arr)
    out = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(out)


def _gentle_highlight_guard(rgb_img):
    """Ultra-gentle highlight knee above 0.92 for FLUX.1-Kontext keyframes."""
    import numpy as np
    from PIL import Image

    arr = np.asarray(rgb_img.convert("RGB"), dtype=np.float32) / 255.0
    hi = np.maximum(0.0, arr - 0.92)
    arr = np.where(arr > 0.92, 0.92 + hi * 0.45, arr)
    return Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))


def _strip_sdxl_tags(text: str) -> str:
    """Remove SDXL Danbooru trigger tokens for natural-language FLUX.1-Kontext prompts."""
    skip = {"solo", "2people", "1boy", "1girl"}
    parts = [
        tok.strip()
        for tok in text.split(",")
        if tok.strip() and tok.strip().lower() not in skip and not tok.strip().lower().startswith("ch_")
    ]
    return ", ".join(parts)


def _call_flux_kontext(
    pipe: Any,
    clip_prompt: str,
    t5_prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    generator: Any,
    ref_image=None,
):
    """Run FLUX.1-Kontext with dual CLIP+T5 prompts, highlight roll-off, and exact (width, height) output."""
    from PIL import Image

    try:
        supports_prompt_2 = "prompt_2" in inspect.signature(pipe.__call__).parameters
    except Exception:
        supports_prompt_2 = False

    kwargs: Dict[str, Any] = {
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
        out_img = pipe(**kwargs).images[0]
    except TypeError:
        kwargs.pop("prompt_2", None)
        kwargs.pop("max_sequence_length", None)
        kwargs["prompt"] = f"{clip_prompt}. {t5_prompt}"
        out_img = pipe(**kwargs).images[0]

    out_img = _gentle_highlight_guard(out_img)
    if out_img.size != (width, height):
        out_img = out_img.resize((width, height), Image.Resampling.LANCZOS)
    return out_img


def _style_b_scene_plate_prompts(
    scene: Any,
    scene_chars: Optional[List[Any]] = None,
) -> tuple[str, str]:
    """Build lineless UE5/ZZZ 3D stylized PBR cutscene prompts for the Master Scene Plate (Two-Shot when 2 speakers)."""
    chars = scene_chars or []
    if len(chars) >= 2:
        left_char, right_char = chars[0], chars[1]
        left_desc = _strip_sdxl_tags(left_char.prompt_anchor)
        right_desc = _strip_sdxl_tags(right_char.prompt_anchor)
        clip_prompt = (
            "Unreal Engine 5 stylized 3D game cutscene still, Zenless Zone Zero 3D character render, "
            "lineless 3D PBR shaders, two men seated facing each other across dark mahogany train dining table night, "
            "warm tungsten rim light"
        )
        t5_prompt = (
            "Unreal Engine 5 stylized 3D game cutscene still, Zenless Zone Zero 3D character aesthetics: strictly lineless "
            "3D sculpted geometry (zero black 2D ink outlines), smooth stylized 3D skin with soft subsurface scattering, "
            "luminous stylized 3D eyes, sculpted hair with anisotropic sheen, detailed PBR wool, canvas, brass, and dark "
            "mahogany textures, warm tungsten rim light vs deep Prussian-blue night shadows. "
            "Wide TWO-SHOT across a dark mahogany train dining table at night: "
            f"ON THE LEFT booth facing RIGHT sits {left_desc}; "
            f"OPPOSITE ON THE RIGHT booth facing LEFT eye-to-eye sits {right_desc}. "
            "Table holds ONLY ONE white porcelain teacup before the left man, ONLY ONE white porcelain teacup before the "
            "right man (two single-handle cups total), and ONE closed brown leather ledger. "
            "Arched background windows show dark alpine pines under Prussian-blue starry sky beside glowing twin brass sconces."
        )
        return clip_prompt, t5_prompt

    clip_prompt = (
        "Unreal Engine 5 stylized 3D game cutscene still, Zenless Zone Zero environment render, "
        "lineless 3D PBR shaders, dark mahogany train dining car night, starry pine window, zero people"
    )
    t5_prompt = (
        "An Unreal Engine 5 stylized 3D game cutscene still following Zenless Zone Zero environment art direction: "
        "strictly lineless 3D PBR dark mahogany woodgrain, crimson leather booths, brass sconces, volumetric dust motes in "
        f"warm tungsten rays, and night-train realism. Wide establishing shot inside an {scene.prompt_anchor}; {scene.lighting}. "
        "Two single-handle white porcelain teacups on saucers and one closed brown leather ledger on the foreground table, "
        "zero people, zero receding train tracks or roads outside the arched side windows."
    )
    return clip_prompt, t5_prompt


def _style_b_char_anchor_prompts(
    char: Any,
    scene: Any,
    reverse_side: bool,
    counterpart_char: Optional[Any] = None,
) -> tuple[str, str]:
    """Build lineless UE5/ZZZ 3D OTS / Reverse-OTS Character Anchor prompts conditioned on the Master Two-Shot."""
    char_desc = _strip_sdxl_tags(char.prompt_anchor)
    counterpart_hint = (
        _strip_sdxl_tags(counterpart_char.prompt_anchor)
        if counterpart_char is not None
        else "counterpart in dark coat"
    )
    if reverse_side:
        clip_prompt = (
            "Tight reverse over-the-shoulder 3D game cutscene close-up, large blurred charcoal-coat shoulder from behind "
            "filling left foreground third, focusing sharply on 24yo dark-haired man in olive coat crimson scarf right-center "
            "looking left, Unreal Engine 5 stylized lineless 3D PBR render"
        )
        spatial_t5 = (
            "CHANGE CAMERA ANGLE AND ZOOM IN to a tight REVERSE OVER-THE-SHOULDER (OTS) dialogue close-up: place the camera "
            f"directly behind the LEFT older man's ({counterpart_hint}) large out-of-focus BLURRED charcoal military coat "
            "shoulder and back of silver-streaked dark hair filling the bottom-LEFT foreground third seen strictly FROM BEHIND "
            "(NEVER show the foreground left person's face). Across the table in the RIGHT-CENTER sits the sharp in-focus "
            f"24yo youthful clean-shaven 3D stylized man ({char_desc}) angled 3/4 LEFT, looking straight left across the table "
            "into his counterpart's eyes while speaking, both hands completely empty resting calmly on the mahogany table near "
            "the closed brown leather ledger and one white porcelain teacup (zero paper, zero cards)."
        )
    else:
        # Mirror-roundtrip geometry: on horizontally mirrored Two-Shot input, counterpart is temporarily LEFT
        # and speaker is temporarily RIGHT; output is mirrored back after generation to preserve 180-deg layout.
        clip_prompt = (
            "Tight reverse over-the-shoulder 3D game cutscene close-up, large blurred olive-coat crimson-scarf shoulder "
            "from behind filling left foreground third, focusing sharply on 38yo silver-templed man in charcoal coat "
            "right-center looking left, Unreal Engine 5 stylized lineless 3D PBR render"
        )
        spatial_t5 = (
            "CHANGE CAMERA ANGLE AND ZOOM IN to a tight OVER-THE-SHOULDER (OTS) dialogue close-up: place the camera "
            f"directly behind the LEFT young man's ({counterpart_hint}) large out-of-focus BLURRED olive-khaki coat "
            "shoulder, dark crimson scarf, and back of tousled brown hair filling the bottom-LEFT foreground third seen "
            "strictly FROM BEHIND (NEVER show the foreground left person's face). Across the table in the RIGHT-CENTER sits "
            f"the sharp in-focus 38yo mature 3D stylized man ({char_desc}) angled 3/4 LEFT, looking straight left across the "
            "table into his counterpart's eyes while speaking, both hands completely empty resting calmly on the mahogany "
            "table beside one white porcelain teacup (zero paper, zero cards)."
        )

    t5_prompt = (
        f"{spatial_t5} Maintain the exact Unreal Engine 5 stylized 3D game cutscene render quality and Zenless Zone Zero 3D PBR "
        "material fidelity from the reference scene: strictly lineless 3D sculpted geometry with zero black 2D ink outlines, "
        "smooth stylized 3D skin with soft subsurface scattering, luminous stylized 3D eyes, volumetric warm tungsten sconce "
        "lighting, dark mahogany woodgrain, and deep Prussian-blue starry pine window."
    )
    return clip_prompt, t5_prompt


def _extract_beat_action(shot: Shot, sb: Storyboard) -> str:
    scene = sb.asset_registry.scenes[shot.scene_asset_id]
    beat_action = _strip_sdxl_tags(shot.prompt.split(scene.prompt_anchor)[0])
    for actor in shot.actors:
        ch = sb.asset_registry.characters.get(actor.character_id)
        if ch:
            beat_action = beat_action.replace(_strip_sdxl_tags(ch.prompt_anchor), "").strip(" ,")
    return beat_action


def _style_b_macro_insert_prompts(shot: Shot, sb: Storyboard) -> tuple[str, str]:
    """Build lineless UE5/ZZZ 3D PBR pure T2I dual prompts for tight 85mm tabletop macro insert close-ups."""
    scene = sb.asset_registry.scenes[shot.scene_asset_id]
    beat_action = _extract_beat_action(shot, sb)
    clip_prompt = (
        "Unreal Engine 5 stylized 3D game cutscene 85mm macro close-up, Zenless Zone Zero PBR render, "
        "lineless 3D shaders, dark mahogany table, olive coat hand turning ledger page, one white teacup"
    )
    t5_prompt = (
        "An Unreal Engine 5 stylized 3D game cutscene still following Zenless Zone Zero 3D PBR shading: strictly lineless "
        "3D sculpted surfaces with zero black 2D ink outlines, glossy dark mahogany woodgrain, warm tungsten specular "
        f"reflections, and soft bokeh depth of field ({scene.lighting}). Tight high-angle 85mm macro insert close-up filling "
        "the ENTIRE frame with the polished dark mahogany dining table surface (strictly NO walls, NO leather booths, NO brass "
        f"lamp base, NO people faces): {beat_action}. Show a sculpted 3D stylized adult male hand in an olive-khaki coat cuff "
        "with exact five clean fingers gently turning a crisp page of an open brown leather ledger filled with neat handwritten "
        "ink columns (zero pen), and ONLY ONE single-handle white porcelain teacup on a saucer in the upper-left with thin "
        "vertical steam curling solely from the tea surface."
    )
    return clip_prompt, t5_prompt


def _kontext_shot_prompts(shot: Shot, sb: Storyboard, has_char_anchor: bool) -> tuple[str, str]:
    """Build lineless UE5/ZZZ 3D cutscene CLIP+T5 prompts from either an OTS Character Anchor or Master Scene Plate."""
    scene = sb.asset_registry.scenes[shot.scene_asset_id]
    beat_action = _extract_beat_action(shot, sb)
    char_descs = []
    for actor in shot.actors:
        ch = sb.asset_registry.characters.get(actor.character_id)
        if ch:
            char_descs.append(_strip_sdxl_tags(ch.prompt_anchor))
    chars_txt = ("; ".join(char_descs) + ". ") if char_descs else ""

    if has_char_anchor:
        clip_prompt = (
            f"Unreal Engine 5 stylized 3D game cutscene, {shot.camera.shot_size}, "
            "lineless 3D PBR render, keep OTS blurred foreground shoulder and speaker identity, perform beat action"
        )
        t5_prompt = (
            "Preserve the exact Unreal Engine 5 / Zenless Zone Zero lineless 3D stylized PBR character identity, hairstyle, "
            "coat materials, blurred out-of-focus foreground counterpart over-the-shoulder silhouette, mahogany booth, brass "
            "sconce lighting, and Prussian-blue starry pine window from the reference OTS frame (zero black 2D ink outlines). "
            f"Keep the exact OTS framing ({shot.camera.shot_size}, {shot.camera.focal_length_mm}mm) while updating the speaker's "
            f"head angle, speaking mouth expression, and hands/props strictly according to this beat: {chars_txt}{beat_action}. "
            "Follow empty-hand or prop instructions literally, clean five-finger 3D hands, zero harsh glare."
        )
        return clip_prompt, t5_prompt

    clip_prompt = (
        f"Unreal Engine 5 stylized 3D game cutscene, {shot.camera.shot_size}, "
        "lineless 3D PBR render, mahogany train dining car night, warm tungsten light"
    )
    t5_prompt = (
        "Preserve the exact Unreal Engine 5 / Zenless Zone Zero lineless 3D stylized PBR game cutscene art direction, dark "
        "mahogany woodgrain, crimson leather booths, warm tungsten sconce lighting, and white porcelain teacup craftsmanship "
        f"from the reference frame ({scene.lighting}). Frame a clean {shot.camera.shot_size} ({shot.camera.focal_length_mm}mm): "
        f"{chars_txt}{beat_action}. Zero black 2D ink outlines, clean five-finger 3D hands, zero extra cups or hallucinated props."
    )
    return clip_prompt, t5_prompt


def _kontext_shot_prompt(shot: Shot, sb: Storyboard) -> str:
    """Backward-compatible wrapper returning the detailed Style B T5 prompt."""
    return _kontext_shot_prompts(shot, sb, has_char_anchor=False)[1]


def _scene_plate_worker(
    gpu_id: int,
    scene_tasks: List[Dict[str, str]],
    model_id: str,
    width: int,
    height: int,
    steps: int,
    out_queue: mp.Queue,
) -> None:
    try:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        pipe = load_flux_kontext_pipeline(model_id, device=device, dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)

        plates: Dict[str, str] = {}
        with torch.inference_mode():
            for idx, task in enumerate(scene_tasks):
                gen = torch.Generator(device=device).manual_seed(9100 + gpu_id * 17 + idx)
                img = _call_flux_kontext(
                    pipe=pipe,
                    clip_prompt=task["clip_prompt"],
                    t5_prompt=task["t5_prompt"],
                    width=width,
                    height=height,
                    steps=steps,
                    guidance_scale=3.5,
                    generator=gen,
                    ref_image=None,
                )
                out_p = Path(task["out_path"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_p)
                plates[task["scene_id"]] = str(out_p)
        torch.cuda.synchronize(device)
        out_queue.put({"gpu_id": gpu_id, "plates": plates})
    except Exception:
        out_queue.put({"gpu_id": gpu_id, "error": traceback.format_exc()})


def _generate_scene_plates_flux(
    storyboard: Storyboard,
    image_model_id: str,
    stage_dir: Path,
    num_gpus: int,
    width: int,
    height: int,
    steps: int = 36,
) -> Dict[str, str]:
    """Phase 0A: Generate one canonical ZZZ 3D Master Scene Plate (Two-Shot when 2 speakers) per scene_asset_id."""
    scene_char_map: Dict[str, List[Any]] = {}
    scene_char_seen: Dict[str, set[str]] = {}
    for shot in storyboard.shots:
        sid = shot.scene_asset_id
        seen_c = scene_char_seen.setdefault(sid, set())
        char_list = scene_char_map.setdefault(sid, [])
        for actor in shot.actors:
            cid = actor.character_id
            if cid not in seen_c and cid in storyboard.asset_registry.characters:
                seen_c.add(cid)
                char_list.append(storyboard.asset_registry.characters[cid])

    unique_scenes: List[Dict[str, str]] = []
    seen: set[str] = set()
    for shot in storyboard.shots:
        sid = shot.scene_asset_id
        if sid in seen:
            continue
        seen.add(sid)
        sc = storyboard.asset_registry.scenes[sid]
        clip_prompt, t5_prompt = _style_b_scene_plate_prompts(sc, scene_chars=scene_char_map.get(sid, []))
        unique_scenes.append(
            {
                "scene_id": sid,
                "clip_prompt": clip_prompt,
                "t5_prompt": t5_prompt,
                "out_path": str(stage_dir / f"scene_plate_{sid}.png"),
            }
        )
    if not unique_scenes:
        return {}

    eff_gpus = min(num_gpus, len(unique_scenes))
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    shards: List[List[Dict[str, str]]] = [[] for _ in range(eff_gpus)]
    for i, item in enumerate(unique_scenes):
        shards[i % eff_gpus].append(item)

    procs = [
        ctx.Process(
            target=_scene_plate_worker,
            args=(gid, shards[gid], image_model_id, width, height, steps, q),
        )
        for gid in range(eff_gpus)
        if shards[gid]
    ]
    for p in procs:
        p.start()
    res_list = [q.get() for _ in procs]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Scene plate worker exited with code {p.exitcode}")
    merged: Dict[str, str] = {}
    for item in res_list:
        if "error" in item:
            raise RuntimeError(f"Scene plate worker failed:\n{item['error']}")
        merged.update(item["plates"])
    return merged


def _char_plate_worker(
    gpu_id: int,
    char_tasks: List[Dict[str, Any]],
    model_id: str,
    width: int,
    height: int,
    steps: int,
    out_queue: mp.Queue,
) -> None:
    try:
        import numpy as np
        from PIL import Image, ImageOps
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        pipe = load_flux_kontext_pipeline(model_id, device=device, dtype=torch.bfloat16)
        pipe.set_progress_bar_config(disable=True)

        char_plates: Dict[str, str] = {}
        with torch.inference_mode():
            for idx, task in enumerate(char_tasks):
                ref_scene = Image.open(task["scene_plate_path"]).convert("RGB")
                do_roundtrip = bool(task.get("mirror_roundtrip", False))
                if do_roundtrip or task.get("mirror_ref", False):
                    ref_scene = ImageOps.mirror(ref_scene)
                ref_arr = np.asarray(ref_scene.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32)

                base_seed = 9300 + gpu_id * 23 + idx * 11
                best_img = None
                best_diff = -1.0
                for retry_idx in range(3):
                    gen = torch.Generator(device=device).manual_seed(base_seed + 77 * retry_idx)
                    t5_use = task["t5_prompt"]
                    if retry_idx > 0:
                        t5_use = (
                            "DRASTICALLY MOVE THE CAMERA BEHIND THE FOREGROUND LISTENER'S SHOULDER AND ZOOM IN CLOSE! "
                            "Do not repeat the wide two-shot framing. "
                            + t5_use
                        )
                    cand_img = _call_flux_kontext(
                        pipe=pipe,
                        clip_prompt=task["clip_prompt"],
                        t5_prompt=t5_use,
                        width=width,
                        height=height,
                        steps=steps,
                        guidance_scale=3.5,
                        generator=gen,
                        ref_image=ref_scene,
                    )
                    out_arr = np.asarray(cand_img, dtype=np.float32)
                    diff = float(np.mean(np.abs(out_arr - ref_arr)))
                    if diff > best_diff:
                        best_diff = diff
                        best_img = cand_img
                    if diff >= 22.0:
                        break

                if do_roundtrip and best_img is not None:
                    best_img = ImageOps.mirror(best_img)

                out_p = Path(task["out_path"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                best_img.save(out_p)
                char_plates[task["key"]] = str(out_p)
        torch.cuda.synchronize(device)
        out_queue.put({"gpu_id": gpu_id, "char_plates": char_plates})
    except Exception:
        out_queue.put({"gpu_id": gpu_id, "error": traceback.format_exc()})


def _generate_char_anchor_plates_flux(
    storyboard: Storyboard,
    scene_plate_paths: Dict[str, str],
    image_model_id: str,
    stage_dir: Path,
    num_gpus: int,
    width: int,
    height: int,
    steps: int = 36,
) -> Dict[str, str]:
    """Phase 0B: Generate per-scene OTS Character Anchor Plates conditioned directly on the Two-Shot Scene Plate."""
    scene_speakers: Dict[str, List[str]] = {}
    for shot in storyboard.shots:
        if len(shot.actors) != 1:
            continue
        sid = shot.scene_asset_id
        cid = shot.actors[0].character_id
        lst = scene_speakers.setdefault(sid, [])
        if cid not in lst and cid in storyboard.asset_registry.characters:
            lst.append(cid)

    char_tasks: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    scene_char_counter: Dict[str, int] = {}

    for shot in storyboard.shots:
        if len(shot.actors) != 1:
            continue
        sid = shot.scene_asset_id
        cid = shot.actors[0].character_id
        key = f"{sid}::{cid}"
        if key in seen_keys:
            continue
        scene_plate = scene_plate_paths.get(sid)
        char_asset = storyboard.asset_registry.characters.get(cid)
        scene_asset = storyboard.asset_registry.scenes.get(sid)
        if not scene_plate or not char_asset or not scene_asset:
            continue

        seen_keys.add(key)
        order_in_scene = scene_char_counter.get(sid, 0)
        scene_char_counter[sid] = order_in_scene + 1
        reverse_side = (order_in_scene % 2) == 1
        other_cids = [c for c in scene_speakers.get(sid, []) if c != cid]
        counterpart_char = storyboard.asset_registry.characters.get(other_cids[0]) if other_cids else None
        clip_prompt, t5_prompt = _style_b_char_anchor_prompts(
            char_asset,
            scene_asset,
            reverse_side=reverse_side,
            counterpart_char=counterpart_char,
        )
        char_tasks.append(
            {
                "key": key,
                "scene_plate_path": scene_plate,
                "mirror_ref": False,
                "mirror_roundtrip": not reverse_side,
                "clip_prompt": clip_prompt,
                "t5_prompt": t5_prompt,
                "out_path": str(stage_dir / f"char_plate_{sid}_{cid}.png"),
            }
        )

    if not char_tasks:
        return {}

    eff_gpus = min(num_gpus, len(char_tasks))
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(eff_gpus)]
    for i, item in enumerate(char_tasks):
        shards[i % eff_gpus].append(item)

    procs = [
        ctx.Process(
            target=_char_plate_worker,
            args=(gid, shards[gid], image_model_id, width, height, steps, q),
        )
        for gid in range(eff_gpus)
        if shards[gid]
    ]
    for p in procs:
        p.start()
    res_list = [q.get() for _ in procs]
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Character anchor worker exited with code {p.exitcode}")
    merged: Dict[str, str] = {}
    for item in res_list:
        if "error" in item:
            raise RuntimeError(f"Character anchor worker failed:\n{item['error']}")
        merged.update(item["char_plates"])
    return merged


def _wan_motion_prompt(shot: Shot) -> str:
    """Build dedicated Wan 2.2 motion/acting instruction decoupled from SDXL aesthetic tags."""
    if shot.motion_prompt and shot.motion_prompt.strip():
        return (
            f"{shot.motion_prompt.strip()}, consistent soft muted lighting, "
            "steady exposure, no flicker, no glare"
        )
    return (
        f"Zenless Zone Zero style 3D anime game cutscene cinematography, {shot.camera.movement} camera motion, "
        "natural subtle character movement and blinking, consistent warm tungsten lighting, "
        "steady exposure, no flicker, no glare"
    )


def _to_uint8_frames(arr_like: Any):
    import numpy as np

    arr = np.asarray(arr_like)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def _write_wan_clip(arr_like: Any, out_path: Path, fps: int, n_frames: int) -> int:
    import imageio.v3 as iio

    arr = _to_uint8_frames(arr_like)[:n_frames]
    iio.imwrite(
        str(out_path),
        arr,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
    )
    return int(arr.shape[0])


def _render_wan_chained_clip(
    vid_pipe: Any,
    start_img: Any,
    prompt: str,
    neg_prompt: str,
    width: int,
    height: int,
    target_frames: int,
    max_seg_frames: int,
    steps: int,
    guidance_scale: float,
    fps: int,
    device: Any,
    seed: int,
    out_path: Path,
):
    """Generate a full-length video clip via multi-segment last-frame chaining (zero rewind loops)."""
    import imageio.v3 as iio
    import numpy as np
    import torch
    from PIL import Image

    chunks = []
    collected = 0
    curr_img = start_img
    seg_idx = 0

    while collected < target_frames:
        remaining = target_frames - collected
        raw_need = remaining if seg_idx == 0 else remaining + 1
        seg_frames = _snap_wan_frame_count(raw_need, min_frames=25, max_frames=max_seg_frames)
        vgen = torch.Generator(device=device).manual_seed(seed + 7 + seg_idx * 13)
        vid_out = vid_pipe(
            image=curr_img,
            prompt=prompt,
            negative_prompt=neg_prompt,
            height=height,
            width=width,
            num_frames=seg_frames,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            generator=vgen,
        ).frames[0]
        seg_arr = _to_uint8_frames(vid_out)
        if seg_idx > 0 and seg_arr.shape[0] > 1:
            seg_arr = seg_arr[1:]
        chunks.append(seg_arr)
        collected += int(seg_arr.shape[0])
        curr_img = Image.fromarray(seg_arr[-1])
        seg_idx += 1

    full_arr = np.concatenate(chunks, axis=0)[:target_frames]
    iio.imwrite(
        str(out_path),
        full_arr,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
    )
    return int(full_arr.shape[0]), Image.fromarray(full_arr[-1])


def _render_worker_impl(
    gpu_id: int,
    shot_dicts: List[Dict[str, Any]],
    storyboard_json: str,
    stage_str: str,
    socket_path: str,
    stage_dir_str: str,
    image_model_id: str,
    video_model_id: str,
    lora_paths: List[str],
    wan_steps: int,
    wan_max_frames: int,
    wan_batch_size: int,
    scene_plate_paths: Dict[str, str],
    char_plate_paths: Dict[str, str],
    init_from_config: bool,
    video_backend_str: str,
    rwkv_checkpoint: Optional[str],
    rwkv_kernel_str: str,
    compile_video: bool,
    keep_image_model_resident: bool,
    out_queue: mp.Queue,
) -> None:
    import torch
    from PIL import Image

    is_rocm = getattr(torch.version, "hip", None) is not None
    if not is_rocm:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_cudnn_sdp(True)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    dtype = torch.bfloat16

    sb = Storyboard.model_validate_json(storyboard_json)
    stage = RenderStage(stage_str)
    stage_dir = Path(stage_dir_str)
    stage_dir.mkdir(parents=True, exist_ok=True)
    img_kind = detect_image_pipeline_kind(image_model_id)
    video_backend_kind = VideoBackendKind(video_backend_str)
    wan_fps = detect_wan_native_fps(video_model_id)
    wan_cfg = 3.5 if wan_fps == 16 else 5.0
    use_ipc = bool(socket_path and Path(socket_path).exists())

    t_load0 = time.perf_counter()
    loaded_loras: set[str] = set()
    if img_kind == "flux_kontext":
        img_pipe = load_flux_kontext_pipeline(image_model_id, device=device, dtype=dtype)
        img_pipe.set_progress_bar_config(disable=True)
    else:
        img_pipe = load_sdxl_pipeline(
            image_model_id,
            device=device,
            dtype=dtype,
            init_from_config=init_from_config,
        )
        img_pipe.set_progress_bar_config(disable=True)
        for lp in lora_paths:
            p = Path(lp)
            if p.exists():
                adapter_name = p.stem
                img_pipe.load_lora_weights(str(p.parent), weight_name=p.name, adapter_name=adapter_name)
                loaded_loras.add(adapter_name)
    load_sec = time.perf_counter() - t_load0

    shot_results: List[Dict[str, Any]] = []
    pending_video: List[Dict[str, Any]] = []
    total_video_frames = 0
    video_backend_info: Dict[str, Any] = {}
    t_work0 = time.perf_counter()

    ipc_ctx = EngineIpcClient(socket_path) if use_ipc else nullcontext(None)
    with ipc_ctx as ipc:
        cluster_backend = (
            ipc.get_cluster_info().backend
            if ipc is not None
            else (BackendKind.ROCM if is_rocm else BackendKind.CUDA)
        )
        for sdict in shot_dicts:
            shot = Shot.model_validate(sdict)
            route = route_shot(
                shot=shot,
                project_meta=sb.project_meta,
                stage=stage,
                backend_kind=cluster_backend,
                bf16_locked=is_rocm,
            )
            if ipc is not None:
                ipc.load_model(
                    logical_device_id=gpu_id,
                    model_id=route.model_id,
                    lora_ids=route.lora_ids,
                    precision=PrecisionKind.BF16,
                )

            if loaded_loras:
                active_loras = [lid for lid in shot.render_policy.lora_ids if lid in loaded_loras]
                if active_loras:
                    img_pipe.enable_lora()
                    img_pipe.set_adapters(active_loras, adapter_weights=[0.72] * len(active_loras))
                else:
                    img_pipe.disable_lora()

            # Dimensions divisible by 32/16 for Wan 2.2 (1280x720 for A14B/Kontext, 1280x704 for TI2V-5B)
            if img_kind == "flux_kontext":
                kf_w, kf_h = (1280, 720) if sb.project_meta.width >= sb.project_meta.height else (720, 1280)
            elif wan_fps == 16:
                kf_w, kf_h = (1280, 720) if sb.project_meta.width >= sb.project_meta.height else (720, 1280)
                if stage == RenderStage.ANIMATIC:
                    kf_w, kf_h = (896, 512) if sb.project_meta.width >= sb.project_meta.height else (512, 896)
            else:
                kf_w, kf_h = (1280, 704) if sb.project_meta.width >= sb.project_meta.height else (704, 1280)
                if stage == RenderStage.ANIMATIC:
                    kf_w, kf_h = (832, 480) if sb.project_meta.width >= sb.project_meta.height else (480, 832)

            seed = shot.render_policy.seed
            best_job: Optional[Dict[str, Any]] = None
            best_qc_passed = False
            best_kf_png: Optional[Path] = None
            best_art_path = ""
            max_attempts = 1 + shot.render_policy.max_retries

            for attempt in range(1, max_attempts + 1):
                t_shot0 = time.perf_counter()
                gen = torch.Generator(device=device).manual_seed(seed)
                if img_kind == "flux_kontext":
                    plate_path = scene_plate_paths.get(shot.scene_asset_id)
                    char_anchor_path = (
                        char_plate_paths.get(f"{shot.scene_asset_id}::{shot.actors[0].character_id}")
                        if len(shot.actors) == 1
                        else None
                    )
                    if (
                        plate_path
                        and Path(plate_path).exists()
                        and not shot.actors
                        and shot.shot_type == ShotType.ANIME_KEY
                        and attempt == 1
                    ):
                        kf_img = Image.open(plate_path).convert("RGB").resize((kf_w, kf_h), Image.Resampling.LANCZOS)
                    elif (
                        not shot.actors
                        and shot.shot_type == ShotType.ACTION
                        and any(kw in shot.prompt.lower() for kw in ("close-up", "insert", "macro"))
                    ):
                        clip_p, t5_p = _style_b_macro_insert_prompts(shot, sb)
                        kf_img = _call_flux_kontext(
                            pipe=img_pipe,
                            clip_prompt=clip_p,
                            t5_prompt=t5_p,
                            width=kf_w,
                            height=kf_h,
                            steps=36,
                            guidance_scale=3.5,
                            generator=gen,
                            ref_image=None,
                        )
                    elif char_anchor_path and Path(char_anchor_path).exists():
                        ref_char = Image.open(char_anchor_path).convert("RGB")
                        clip_p, t5_p = _kontext_shot_prompts(shot, sb, has_char_anchor=True)
                        kf_img = _call_flux_kontext(
                            pipe=img_pipe,
                            clip_prompt=clip_p,
                            t5_prompt=t5_p,
                            width=kf_w,
                            height=kf_h,
                            steps=36,
                            guidance_scale=3.5,
                            generator=gen,
                            ref_image=ref_char,
                        )
                    elif plate_path and Path(plate_path).exists():
                        ref_plate = Image.open(plate_path).convert("RGB")
                        clip_p, t5_p = _kontext_shot_prompts(shot, sb, has_char_anchor=False)
                        kf_img = _call_flux_kontext(
                            pipe=img_pipe,
                            clip_prompt=clip_p,
                            t5_prompt=t5_p,
                            width=kf_w,
                            height=kf_h,
                            steps=36,
                            guidance_scale=3.5,
                            generator=gen,
                            ref_image=ref_plate,
                        )
                    else:
                        clip_p, t5_p = _kontext_shot_prompts(shot, sb, has_char_anchor=False)
                        kf_img = _call_flux_kontext(
                            pipe=img_pipe,
                            clip_prompt=clip_p,
                            t5_prompt=t5_p,
                            width=kf_w,
                            height=kf_h,
                            steps=36,
                            guidance_scale=3.5,
                            generator=gen,
                            ref_image=None,
                        )
                else:
                    kf_img = img_pipe(
                        prompt=shot.prompt,
                        negative_prompt=shot.negative_prompt,
                        width=kf_w,
                        height=kf_h,
                        num_inference_steps=18 if stage == RenderStage.ANIMATIC else 28,
                        guidance_scale=shot.render_policy.cfg_scale,
                        generator=gen,
                    ).images[0]
                    kf_img = _soft_rolloff_keyframe(kf_img)

                keyframe_png = stage_dir / f"{shot.shot_id}_keyframe.png"
                if ipc is not None:
                    pre_ppm = stage_dir / f"{shot.shot_id}_gpu_keyframe.ppm"
                    _save_ppm_p6(kf_img, pre_ppm)

                    ipc_resp = ipc.render_shot(
                        logical_device_id=gpu_id,
                        shot_id=shot.shot_id,
                        shot_type=shot.shot_type.value,
                        stage=stage.value,
                        model_id=route.model_id,
                        lora_ids=route.lora_ids,
                        prompt=shot.prompt,
                        negative_prompt=shot.negative_prompt,
                        width=kf_w,
                        height=kf_h,
                        frame_count=shot.frame_count,
                        fps=sb.project_meta.fps,
                        seed=seed,
                        steps=route.steps,
                        cfg_scale=route.cfg_scale,
                        precision=PrecisionKind.BF16,
                        output_dir=str(stage_dir),
                    )

                    rgb_bytes = b""
                    shm_w, shm_h = kf_w, kf_h
                    if ipc_resp.keyframe_shm and ipc_resp.keyframe_shm.byte_length > 0:
                        rgb_bytes = read_shm_bytes(ipc_resp.keyframe_shm)
                        shm_w = ipc_resp.keyframe_shm.width
                        shm_h = ipc_resp.keyframe_shm.height
                    artifact_out_path = ipc_resp.output_artifact_path
                else:
                    # Direct Python-native resident path: zero PPM disk roundtrip & zero C++ IPC overhead
                    kf_rgb = kf_img.convert("RGB")
                    kf_rgb.save(keyframe_png)
                    rgb_bytes = kf_rgb.tobytes()
                    shm_w, shm_h = kf_rgb.size
                    artifact_out_path = str(keyframe_png)

                qc_rep = evaluate_shot_qc(
                    shot=shot,
                    rgb_bytes=rgb_bytes,
                    width=shm_w,
                    height=shm_h,
                    registry=sb.asset_registry,
                    attempt=attempt,
                )

                if ipc is not None and qc_rep.passed and Path(artifact_out_path).exists():
                    Image.open(artifact_out_path).convert("RGB").save(keyframe_png)

                elapsed_ms = int((time.perf_counter() - t_shot0) * 1000)
                cand = {
                    "shot_id": shot.shot_id,
                    "stage": stage.value,
                    "logical_device_id": gpu_id,
                    "model_id": (
                        f"{video_backend_kind.value}:{video_model_id}"
                        if stage == RenderStage.FINAL
                        else image_model_id
                    ),
                    "effective_precision": "bf16",
                    "cache_hit": False,
                    "attempts": attempt,
                    "qc_report": qc_rep.model_dump(mode="json"),
                    "needs_human_review": not qc_rep.passed,
                    "artifact_path": artifact_out_path,
                    "render_hash": shot.content_hash(stage_override=stage),
                    "elapsed_ms": elapsed_ms,
                }
                if best_job is None or qc_rep.score >= best_job["qc_report"]["score"]:
                    best_job = cand
                    best_qc_passed = qc_rep.passed
                    best_kf_png = keyframe_png
                    best_art_path = artifact_out_path
                if qc_rep.passed:
                    break
                seed += 101 * attempt

            assert best_job is not None
            idx_in_res = len(shot_results)
            shot_results.append(best_job)
            if stage == RenderStage.FINAL and best_qc_passed:
                target_frames = max(25, round(shot.duration_ms * wan_fps / 1000.0))
                src_kf = best_kf_png if (best_kf_png is not None and best_kf_png.exists()) else Path(best_art_path)
                pending_video.append(
                    {
                        "result_idx": idx_in_res,
                        "shot": shot,
                        "kf_graded": Image.open(src_kf).convert("RGB"),
                        "keyframe_png": best_kf_png,
                        "wan_frames": target_frames,
                        "kf_w": kf_w,
                        "kf_h": kf_h,
                        "seed": seed,
                    }
                )

    if stage == RenderStage.FINAL and pending_video:
        if not keep_image_model_resident:
            del img_pipe
            torch.cuda.empty_cache()

        t_wload0 = time.perf_counter()
        v_cfg = VideoBackendConfig(
            backend=video_backend_kind,
            model_id=video_model_id,
            rwkv_checkpoint=rwkv_checkpoint,
            kernel_backend=KernelBackend(rwkv_kernel_str),
            compile_model=compile_video,
            init_from_config=init_from_config,
            enable_vae_tiling=True,
            bf16_locked=is_rocm,
        )
        video_engine = create_video_backend(v_cfg)
        video_backend_info = video_engine.load(device=device, dtype=dtype)
        load_sec += time.perf_counter() - t_wload0

        eff_wbs = max(1, wan_batch_size)
        prev_final_img = None
        prev_video_state = None
        has_any_chain = any(item["shot"].chain_from_prev for item in pending_video)

        idx_ptr = 0
        while idx_ptr < len(pending_video):
            item0 = pending_video[idx_ptr]
            batch = pending_video[idx_ptr : idx_ptr + eff_wbs]
            bw, bh = item0["kf_w"], item0["kf_h"]
            can_batch = (
                video_engine.supports_batching
                and not has_any_chain
                and len(batch) > 1
                and all(
                    it["kf_w"] == bw
                    and it["kf_h"] == bh
                    and it["wan_frames"] <= wan_max_frames
                    for it in batch
                )
            )
            t_b0 = time.perf_counter()
            ran_batched = False
            if can_batch:
                try:
                    batch_reqs = [
                        VideoGenRequest(
                            shot_id=it["shot"].shot_id,
                            start_image=it["kf_graded"],
                            prompt=_wan_motion_prompt(it["shot"]),
                            negative_prompt=_WAN_VIDEO_NEG,
                            width=bw,
                            height=bh,
                            target_frames=it["wan_frames"],
                            max_seg_frames=wan_max_frames,
                            steps=wan_steps,
                            guidance_scale=wan_cfg,
                            seed=it["seed"],
                            out_path=stage_dir / f"{it['shot'].shot_id}.mp4",
                        )
                        for it in batch
                    ]
                    batch_res = video_engine.generate_batch(batch_reqs)
                    batch_ms = int((time.perf_counter() - t_b0) * 1000)
                    per_item_ms = max(1, batch_ms // len(batch))
                    for bi, (it, vres) in enumerate(zip(batch, batch_res)):
                        del bi
                        shot_results[it["result_idx"]]["artifact_path"] = str(vres.out_path)
                        shot_results[it["result_idx"]]["elapsed_ms"] += per_item_ms
                        total_video_frames += vres.num_frames
                    ran_batched = True
                    idx_ptr += len(batch)
                except (torch.cuda.OutOfMemoryError, RuntimeError, ValueError) as exc:
                    print(f"[WARN] GPU {gpu_id} video batch={len(batch)} fallback to sequential: {exc}")
                    torch.cuda.empty_cache()

            if not ran_batched:
                item = item0
                t_i0 = time.perf_counter()
                is_chained = bool(item["shot"].chain_from_prev and prev_final_img is not None)
                start_img = prev_final_img if is_chained else item["kf_graded"]
                if is_chained and item["keyframe_png"] is not None:
                    start_img.save(item["keyframe_png"])

                incoming_state = (
                    prev_video_state
                    if (is_chained and video_engine.supports_state_passing)
                    else None
                )
                req = VideoGenRequest(
                    shot_id=item["shot"].shot_id,
                    start_image=start_img,
                    prompt=_wan_motion_prompt(item["shot"]),
                    negative_prompt=_WAN_VIDEO_NEG,
                    width=item["kf_w"],
                    height=item["kf_h"],
                    target_frames=item["wan_frames"],
                    max_seg_frames=wan_max_frames,
                    steps=wan_steps,
                    guidance_scale=wan_cfg,
                    seed=item["seed"],
                    out_path=stage_dir / f"{item['shot'].shot_id}.mp4",
                    prev_state=incoming_state,
                )
                vres = video_engine.generate_clip(req)
                prev_final_img = vres.last_frame
                prev_video_state = vres.next_state
                shot_results[item["result_idx"]]["artifact_path"] = str(vres.out_path)
                shot_results[item["result_idx"]]["elapsed_ms"] += int(
                    (time.perf_counter() - t_i0) * 1000
                )
                total_video_frames += vres.num_frames
                idx_ptr += 1

        video_engine.unload()

    torch.cuda.synchronize(device)
    work_sec = time.perf_counter() - t_work0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    out_queue.put(
        {
            "gpu_id": gpu_id,
            "load_sec": round(load_sec, 2),
            "work_sec": round(work_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "video_frames": total_video_frames,
            "video_backend": video_backend_kind.value,
            "video_backend_info": video_backend_info,
            "results": shot_results,
        }
    )


def render_storyboard_4gpu(
    storyboard: Storyboard,
    socket_path: Optional[str | Path],
    project_dir: Path | str,
    stage: RenderStage,
    image_model_id: str = "cagliostrolab/animagine-xl-4.0",
    video_model_id: str = "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    lora_paths: Optional[List[Path | str]] = None,
    num_gpus: int = 4,
    wan_steps: int = 24,
    wan_max_frames: int = 49,
    wan_batch_size: int = 2,
    only_shot_ids: Optional[set[str]] = None,
    init_from_config: bool = False,
    video_backend: str = "wan22",
    rwkv_checkpoint: Optional[str] = None,
    rwkv_kernel: str = "auto",
    compile_video: bool = False,
    keep_image_model_resident: bool = False,
) -> tuple[StageRunSummary, Dict[str, Any]]:
    """Execute multi-GPU resident Diffusers + pluggable VideoGeneratorBackend (Wan 2.2 / RWKV-7)."""
    proj_root = Path(project_dir)
    stage_dir = proj_root / stage.value
    stage_dir.mkdir(parents=True, exist_ok=True)

    flat_results: Dict[str, RenderJobResult] = {}
    shots_to_render: List[Shot] = []
    cache_hits = 0

    for shot in storyboard.shots:
        if only_shot_ids is not None and shot.shot_id not in only_shot_ids:
            existing_art = (
                stage_dir / f"{shot.shot_id}.mp4"
                if stage == RenderStage.FINAL
                else stage_dir / f"{shot.shot_id}_keyframe.ppm"
            )
            if existing_art.exists():
                cache_hits += 1
                flat_results[shot.shot_id] = RenderJobResult(
                    shot_id=shot.shot_id,
                    stage=stage.value,
                    logical_device_id=0,
                    model_id=video_model_id if stage == RenderStage.FINAL else image_model_id,
                    effective_precision="bf16",
                    cache_hit=True,
                    attempts=0,
                    qc_report=QCReport(shot_id=shot.shot_id, attempt=0, passed=True, score=0.95),
                    needs_human_review=False,
                    artifact_path=str(existing_art),
                    render_hash=shot.content_hash(stage_override=stage),
                    elapsed_ms=0,
                )
                continue
        shots_to_render.append(shot)

    sb_json = storyboard.model_dump_json()
    lora_strs = [str(p) for p in (lora_paths or [])]

    worker_stats: List[Dict[str, Any]] = []
    wall_sec = 0.0
    total_video_frames = 0
    if shots_to_render:
        img_kind = detect_image_pipeline_kind(image_model_id)
        scene_plate_paths: Dict[str, str] = {}
        char_plate_paths: Dict[str, str] = {}
        if img_kind == "flux_kontext":
            pw, ph = (1280, 720) if storyboard.project_meta.width >= storyboard.project_meta.height else (720, 1280)
            scene_plate_paths = _generate_scene_plates_flux(
                storyboard=storyboard,
                image_model_id=image_model_id,
                stage_dir=stage_dir,
                num_gpus=num_gpus,
                width=pw,
                height=ph,
                steps=36,
            )
            char_plate_paths = _generate_char_anchor_plates_flux(
                storyboard=storyboard,
                scene_plate_paths=scene_plate_paths,
                image_model_id=image_model_id,
                stage_dir=stage_dir,
                num_gpus=num_gpus,
                width=pw,
                height=ph,
                steps=36,
            )

        # Group chain_from_prev shots with their predecessor onto the same GPU shard
        chain_groups: List[List[Shot]] = []
        for s in shots_to_render:
            if s.chain_from_prev and chain_groups:
                chain_groups[-1].append(s)
            else:
                chain_groups.append([s])

        eff_gpus = min(num_gpus, len(chain_groups))
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        shards: List[List[Dict[str, Any]]] = [[] for _ in range(eff_gpus)]
        for gi, grp in enumerate(chain_groups):
            for s in grp:
                shards[gi % eff_gpus].append(s.model_dump(mode="json"))

        procs = [
            ctx.Process(
                target=_render_worker_process,
                args=(
                    gid,
                    shards[gid],
                    sb_json,
                    stage.value,
                    str(socket_path) if socket_path else "",
                    str(stage_dir),
                    image_model_id,
                    video_model_id,
                    lora_strs,
                    wan_steps,
                    wan_max_frames,
                    wan_batch_size,
                    scene_plate_paths,
                    char_plate_paths,
                    init_from_config,
                    video_backend,
                    rwkv_checkpoint,
                    rwkv_kernel,
                    compile_video,
                    keep_image_model_resident,
                    q,
                ),
            )
            for gid in range(eff_gpus)
            if shards[gid]
        ]

        t0 = time.perf_counter()
        for p in procs:
            p.start()
        worker_stats = [q.get() for _ in procs]
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError(f"GPU render worker exited with code {p.exitcode}")
        for ws in worker_stats:
            if "error" in ws:
                raise RuntimeError(f"GPU render worker {ws.get('gpu_id')} failed:\n{ws['error']}")
        wall_sec = time.perf_counter() - t0

        for ws in worker_stats:
            total_video_frames += ws["video_frames"]
            for r in ws["results"]:
                r_copy = dict(r)
                r_copy["qc_report"] = QCReport.model_validate(r["qc_report"])
                flat_results[r["shot_id"]] = RenderJobResult(**r_copy)

    ordered = [flat_results[s.shot_id] for s in storyboard.shots]
    summary = StageRunSummary(
        project_id=storyboard.project_meta.project_id,
        stage=stage.value,
        backend="cuda",
        logical_gpu_count=num_gpus,
        full_precision_bf16_locked=False,
        total_shots=len(storyboard.shots),
        cache_hits=cache_hits,
        rendered_count=len(shots_to_render),
        needs_human_review_count=sum(1 for r in ordered if r.needs_human_review),
        results=ordered,
    )
    perf = {
        "stage": stage.value,
        "video_backend": video_backend,
        "weight_mode": "exact_arch_from_config_benchmark" if init_from_config else "pretrained_safetensors",
        "num_gpus": num_gpus,
        "wall_sec": round(wall_sec, 2),
        "total_shots": len(ordered),
        "total_video_frames": total_video_frames,
        "video_fps_throughput": round(total_video_frames / max(1e-6, wall_sec), 3)
        if total_video_frames
        else 0.0,
        "worker_stats": sorted(
            [{k: v for k, v in ws.items() if k != "results"} for ws in worker_stats],
            key=lambda x: x["gpu_id"],
        ),
    }
    return summary, perf
