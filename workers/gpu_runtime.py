"""Multi-process resident GPU workers for CUDA (4x RTX PRO 6000) & ROCm (4x MI250 8x64GB GCD BF16).

Clean architecture (v2.1):
  1. Data-driven FLUX.1-Kontext two-stage master plates (Scene Plate -> OTS Character Anchor -> Shot Keyframe)
     derived strictly from `AssetRegistry` / `WorldBible` (zero hardcoded episode/dining-car prompts).
  2. Single resident worker pool per stage: loads `img_pipe` ONCE per GPU and coordinates Phase 0A (Scene Plates)
     and Phase 0B (Character Anchors) via `mp.Barrier` instead of spawning & destroying 3 separate process pools.
  3. Content-addressed `render_cache.json` validation (`.png` & `.mp4`) + per-shot `video_backend` routing.
  4. Automated post-video temporal & consistency QC (`evaluate_video_clip_qc`) on every rendered `.mp4` clip
     before allowing shots to pass QC or enter `rwkv_datalake`.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import multiprocessing as mp
import time
import traceback
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from models.rwkv_video.config import KernelBackend
from qc_and_post.qc import QCReport, evaluate_shot_qc, evaluate_video_clip_qc
from schemas.storyboard import RenderStage, Shot, ShotType, Storyboard
from workers.ipc_client import EngineIpcClient, read_shm_bytes
from workers.model_loader import (
    detect_image_pipeline_kind,
    detect_wan_native_fps,
    load_flux_kontext_pipeline,
    load_sdxl_pipeline,
)
from workers.pb_wire import BackendKind, PrecisionKind
from workers.router import route_shot
from workers.scheduler import RenderJobResult, StageRunSummary
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    VideoGeneratorBackend,
    create_video_backend,
)


def _save_ppm_p6(rgb_img, ppm_path: Path) -> None:
    """Write a PIL RGB image directly as binary PPM (P6) for optional legacy C++ engine ingestion."""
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


def select_available_gpu_ids(
    requested: str = "auto",
    min_free_gb: float = 40.0,
) -> List[int]:
    """Select GPU device IDs with sufficient free VRAM (avoids colliding with co-tenants on shared servers)."""
    import torch

    total_count = torch.cuda.device_count()
    if total_count < 1:
        return []
    if requested.strip() and requested.strip().lower() != "auto":
        parsed = [int(x.strip()) for x in requested.split(",") if x.strip()]
        valid = [gid for gid in parsed if 0 <= gid < total_count]
        if not valid:
            raise ValueError(f"Requested --gpu-ids '{requested}' matched no valid CUDA devices (count={total_count}).")
        return valid

    free_by_id: List[Tuple[int, float]] = []
    for gid in range(total_count):
        try:
            free_b, _ = torch.cuda.mem_get_info(gid)
            free_by_id.append((gid, free_b / (1024.0 ** 3)))
        except Exception:
            free_by_id.append((gid, 999.0))

    eligible = [gid for gid, f_gb in free_by_id if f_gb >= min_free_gb]
    if eligible:
        return eligible
    # Fallback on smaller dev GPUs (e.g. 16GB RTX 5070 Ti): pick the GPU with the most free VRAM
    best_gid = max(free_by_id, key=lambda item: item[1])[0]
    return [best_gid]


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
    gpu_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Generate multi-angle character LoRA training dataset across selected GPUs concurrently."""
    target_gpus = list(gpu_ids) if gpu_ids else list(range(max(1, num_gpus)))
    n_slots = len(target_gpus)
    ctx = mp.get_context("spawn")
    q: mp.Queue = ctx.Queue()
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_slots)]
    for i, item in enumerate(samples):
        shards[i % n_slots].append(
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
            args=(target_gpus[slot], shards[slot], model_id, width, height, steps, batch_size, init_from_config, q),
        )
        for slot in range(n_slots)
        if shards[slot]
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
    skip = {"solo", "2people", "1boy", "1girl", "masterpiece", "high score", "great score", "absurdres"}
    parts = [
        tok.strip()
        for tok in text.split(",")
        if tok.strip() and tok.strip().lower() not in skip and not tok.strip().lower().startswith("ch_")
    ]
    return ", ".join(parts)


def _resolve_style_aesthetic(sb: Storyboard) -> str:
    """Read visual style aesthetic direction dynamically from Storyboard AssetRegistry (zero hardcoded lore)."""
    style = sb.asset_registry.styles.get(sb.project_meta.style_asset_id)
    if style and getattr(style, "base_prompt_prefix", "").strip():
        cleaned = _strip_sdxl_tags(style.base_prompt_prefix)
        if cleaned:
            return cleaned
    return "cinematic stylized 3D anime cutscene render, lineless PBR shaders, coherent lighting"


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


def _build_scene_plate_prompts(
    scene: Any,
    style_desc: str,
    scene_chars: Optional[List[Any]] = None,
) -> Tuple[str, str]:
    """Data-driven Master Scene Plate prompts constructed from SceneAsset & CharacterAssets."""
    chars = scene_chars or []
    scene_desc = _strip_sdxl_tags(scene.prompt_anchor)
    lighting_desc = getattr(scene, "lighting", "cinematic balanced key and rim light")

    if len(chars) >= 2:
        left_desc = _strip_sdxl_tags(chars[0].prompt_anchor)
        right_desc = _strip_sdxl_tags(chars[1].prompt_anchor)
        clip_prompt = f"{style_desc}, wide two-shot in {scene_desc}, {lighting_desc}"[:300]
        t5_prompt = (
            f"Visual style: {style_desc}. Wide establishing TWO-SHOT inside {scene_desc} ({lighting_desc}). "
            f"On the LEFT side facing right is {left_desc}; opposite on the RIGHT side facing left eye-to-eye is {right_desc}. "
            "Maintain coherent spatial geometry, consistent prop placement, clean anatomy, and steady exposure."
        )
        return clip_prompt, t5_prompt

    clip_prompt = f"{style_desc}, wide establishing shot, {scene_desc}, {lighting_desc}, no people"[:300]
    t5_prompt = (
        f"Visual style: {style_desc}. Wide establishing environment shot of {scene_desc}; lighting: {lighting_desc}. "
        "Clean architectural perspective, coherent props and materials, zero people."
    )
    return clip_prompt, t5_prompt


def _build_char_anchor_prompts(
    char: Any,
    scene: Any,
    style_desc: str,
    reverse_side: bool,
    counterpart_char: Optional[Any] = None,
) -> Tuple[str, str]:
    """Data-driven OTS / Reverse-OTS Character Anchor prompts conditioned on the Master Scene Plate."""
    char_desc = _strip_sdxl_tags(char.prompt_anchor)
    scene_desc = _strip_sdxl_tags(scene.prompt_anchor)
    lighting_desc = getattr(scene, "lighting", "cinematic lighting")
    counterpart_hint = (
        _strip_sdxl_tags(counterpart_char.prompt_anchor)
        if counterpart_char is not None
        else "foreground listener seen from behind"
    )
    framing_tag = "reverse over-the-shoulder" if reverse_side else "over-the-shoulder"
    clip_prompt = f"{style_desc}, tight {framing_tag} medium close-up on {char.name}, {lighting_desc}"[:300]
    t5_prompt = (
        f"CHANGE CAMERA ANGLE AND ZOOM IN to a tight {framing_tag.upper()} (OTS) dialogue medium close-up: "
        f"place the camera behind the out-of-focus blurred foreground shoulder and back of head of ({counterpart_hint}) "
        "filling the lower-left foreground third seen strictly FROM BEHIND (never show foreground listener's face). "
        f"In sharp focus in the right-center sits/stands ({char_desc}) angled 3/4 left looking across toward the listener. "
        f"Preserve exact visual style ({style_desc}), environment continuity ({scene_desc}), and lighting ({lighting_desc})."
    )
    return clip_prompt, t5_prompt


def _extract_beat_action(shot: Shot, sb: Storyboard) -> str:
    scene = sb.asset_registry.scenes[shot.scene_asset_id]
    beat_action = _strip_sdxl_tags(shot.prompt.split(scene.prompt_anchor)[0])
    for actor in shot.actors:
        ch = sb.asset_registry.characters.get(actor.character_id)
        if ch:
            beat_action = beat_action.replace(_strip_sdxl_tags(ch.prompt_anchor), "").strip(" ,")
    return beat_action or _strip_sdxl_tags(shot.prompt)


def _build_macro_insert_prompts(shot: Shot, sb: Storyboard, style_desc: str) -> Tuple[str, str]:
    """Data-driven 85mm macro insert close-up prompt derived from shot & scene assets."""
    scene = sb.asset_registry.scenes[shot.scene_asset_id]
    scene_desc = _strip_sdxl_tags(scene.prompt_anchor)
    beat_action = _extract_beat_action(shot, sb)
    clip_prompt = f"{style_desc}, 85mm macro insert close-up, {beat_action}"[:300]
    t5_prompt = (
        f"Visual style: {style_desc}. Tight 85mm macro insert close-up ({shot.camera.focal_length_mm}mm, shallow depth of field) "
        f"in {scene_desc} ({scene.lighting}): {beat_action}. Clean five-finger hand anatomy if hands appear, coherent props, no faces."
    )
    return clip_prompt, t5_prompt


def _kontext_shot_prompts(shot: Shot, sb: Storyboard, style_desc: str, has_char_anchor: bool) -> Tuple[str, str]:
    """Data-driven shot keyframe CLIP+T5 prompts conditioned on Character Anchor or Scene Plate."""
    scene = sb.asset_registry.scenes[shot.scene_asset_id]
    scene_desc = _strip_sdxl_tags(scene.prompt_anchor)
    beat_action = _extract_beat_action(shot, sb)
    char_descs = []
    for actor in shot.actors:
        ch = sb.asset_registry.characters.get(actor.character_id)
        if ch:
            char_descs.append(f"{_strip_sdxl_tags(ch.prompt_anchor)} ({actor.expression}, {actor.pose_hint})")
    chars_txt = ("; ".join(char_descs) + ". ") if char_descs else ""

    if has_char_anchor:
        clip_prompt = (
            f"{style_desc}, {shot.camera.shot_size}, preserve OTS speaker identity and lighting, {beat_action}"
        )[:300]
        t5_prompt = (
            f"Preserve the exact character identity, outfit materials, blurred foreground over-the-shoulder silhouette, "
            f"environment ({scene_desc}), and lighting ({scene.lighting}) from the reference frame ({style_desc}). "
            f"Keep {shot.camera.shot_size} ({shot.camera.focal_length_mm}mm) framing while performing this beat: "
            f"{chars_txt}{beat_action}. Clean anatomy, steady exposure."
        )
        return clip_prompt, t5_prompt

    clip_prompt = f"{style_desc}, {shot.camera.shot_size}, {scene_desc}, {beat_action}"[:300]
    t5_prompt = (
        f"Preserve the exact environment architecture, materials, and lighting ({scene_desc}; {scene.lighting}) "
        f"from the reference plate ({style_desc}). Frame a {shot.camera.shot_size} ({shot.camera.focal_length_mm}mm): "
        f"{chars_txt}{beat_action}. Clean anatomy, coherent props, steady exposure."
    )
    return clip_prompt, t5_prompt


def _plan_flux_plates(
    storyboard: Storyboard,
    shots_to_render: List[Shot],
    stage_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, str], Dict[str, str]]:
    """Plan Scene Plate (Phase 0A) and Character OTS Anchor (Phase 0B) tasks without spawning extra processes."""
    style_desc = _resolve_style_aesthetic(storyboard)

    scene_char_map: Dict[str, List[Any]] = {}
    scene_char_seen: Dict[str, set[str]] = {}
    scene_speakers: Dict[str, List[str]] = {}
    for shot in storyboard.shots:
        sid = shot.scene_asset_id
        seen_c = scene_char_seen.setdefault(sid, set())
        char_list = scene_char_map.setdefault(sid, [])
        for actor in shot.actors:
            cid = actor.character_id
            if cid not in seen_c and cid in storyboard.asset_registry.characters:
                seen_c.add(cid)
                char_list.append(storyboard.asset_registry.characters[cid])
        if len(shot.actors) == 1:
            cid0 = shot.actors[0].character_id
            sp_list = scene_speakers.setdefault(sid, [])
            if cid0 not in sp_list and cid0 in storyboard.asset_registry.characters:
                sp_list.append(cid0)

    active_scene_ids = {s.scene_asset_id for s in shots_to_render}
    scene_tasks: List[Dict[str, Any]] = []
    scene_plate_paths: Dict[str, str] = {}
    seen_scenes: set[str] = set()

    for shot in storyboard.shots:
        sid = shot.scene_asset_id
        if sid in seen_scenes or sid not in active_scene_ids:
            continue
        seen_scenes.add(sid)
        out_p = stage_dir / f"scene_plate_{sid}.png"
        scene_plate_paths[sid] = str(out_p)
        if out_p.exists():
            continue
        sc = storyboard.asset_registry.scenes[sid]
        clip_p, t5_p = _build_scene_plate_prompts(sc, style_desc=style_desc, scene_chars=scene_char_map.get(sid, []))
        scene_tasks.append(
            {
                "scene_id": sid,
                "clip_prompt": clip_p,
                "t5_prompt": t5_p,
                "out_path": str(out_p),
            }
        )

    char_tasks: List[Dict[str, Any]] = []
    char_plate_paths: Dict[str, str] = {}
    seen_char_keys: set[str] = set()
    scene_char_counter: Dict[str, int] = {}

    for shot in storyboard.shots:
        if len(shot.actors) != 1:
            continue
        sid = shot.scene_asset_id
        if sid not in active_scene_ids:
            continue
        cid = shot.actors[0].character_id
        key = f"{sid}::{cid}"
        if key in seen_char_keys:
            continue
        scene_plate = scene_plate_paths.get(sid)
        char_asset = storyboard.asset_registry.characters.get(cid)
        scene_asset = storyboard.asset_registry.scenes.get(sid)
        if not scene_plate or not char_asset or not scene_asset:
            continue

        seen_char_keys.add(key)
        order_in_scene = scene_char_counter.get(sid, 0)
        scene_char_counter[sid] = order_in_scene + 1
        reverse_side = (order_in_scene % 2) == 1

        out_p = stage_dir / f"char_plate_{sid}_{cid}.png"
        char_plate_paths[key] = str(out_p)
        if out_p.exists():
            continue

        other_cids = [c for c in scene_speakers.get(sid, []) if c != cid]
        counterpart_char = storyboard.asset_registry.characters.get(other_cids[0]) if other_cids else None
        clip_p, t5_p = _build_char_anchor_prompts(
            char_asset,
            scene_asset,
            style_desc=style_desc,
            reverse_side=reverse_side,
            counterpart_char=counterpart_char,
        )
        char_tasks.append(
            {
                "key": key,
                "scene_plate_path": scene_plate,
                "mirror_roundtrip": not reverse_side,
                "clip_prompt": clip_p,
                "t5_prompt": t5_p,
                "out_path": str(out_p),
            }
        )

    return scene_tasks, char_tasks, scene_plate_paths, char_plate_paths


def _wan_motion_prompt(shot: Shot, style_desc: str) -> str:
    """Build dedicated video motion/acting instruction decoupled from static Danbooru tags."""
    if shot.motion_prompt and shot.motion_prompt.strip():
        return (
            f"{shot.motion_prompt.strip()}, consistent lighting, "
            "steady exposure, no flicker, no glare"
        )
    return (
        f"{style_desc}, {shot.camera.movement} camera motion, "
        "natural subtle character movement and blinking, consistent lighting, "
        "steady exposure, no flicker, no glare"
    )


def _compute_keyframe_hash(
    shot: Shot,
    stage: RenderStage,
    image_model_id: str,
) -> str:
    payload = {
        "shot_hash": shot.content_hash(stage_override=stage),
        "image_model_id": image_model_id,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _checkpoint_fingerprint(rwkv_checkpoint: Optional[str]) -> str:
    """Include weight file size + mtime_ns so retraining into the same directory invalidates stale video cache."""
    raw = str(rwkv_checkpoint or "").strip()
    if not raw:
        return ""
    p = Path(raw).expanduser()
    cand = (p / "rwkv_video_fusion.safetensors") if p.is_dir() else p
    if not cand.exists() and p.is_dir():
        cand = p / "rwkv_video_fusion.pt"
    if cand.exists():
        st = cand.stat()
        return f"{raw}@{st.st_size}:{st.st_mtime_ns}"
    return raw


def _compute_gpu_render_hash(
    shot: Shot,
    stage: RenderStage,
    image_model_id: str,
    video_model_id: str,
    effective_video_backend: str,
    rwkv_checkpoint: Optional[str],
) -> str:
    payload = {
        "shot_hash": shot.content_hash(stage_override=stage),
        "image_model_id": image_model_id,
        "video_model_id": video_model_id if stage == RenderStage.FINAL else "",
        "video_backend": effective_video_backend if stage == RenderStage.FINAL else "keyframe_only",
        "rwkv_checkpoint": _checkpoint_fingerprint(rwkv_checkpoint) if stage == RenderStage.FINAL else "",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _resolve_shot_video_backend(shot: Shot, cli_video_backend: str) -> VideoBackendKind:
    """Allow per-shot `shot.render_policy.video_backend` routing when CLI uses default `wan22`."""
    shot_vb = getattr(shot.render_policy, "video_backend", "wan22") or "wan22"
    chosen = cli_video_backend if cli_video_backend != "wan22" else shot_vb
    return VideoBackendKind(chosen)


def _render_worker_process(
    gpu_id: int,
    shot_dicts: List[Dict[str, Any]],
    my_scene_tasks: List[Dict[str, Any]],
    my_char_tasks: List[Dict[str, Any]],
    plate_width: int,
    plate_height: int,
    plate_barrier: Any,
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
            gpu_id=gpu_id,
            shot_dicts=shot_dicts,
            my_scene_tasks=my_scene_tasks,
            my_char_tasks=my_char_tasks,
            plate_width=plate_width,
            plate_height=plate_height,
            plate_barrier=plate_barrier,
            storyboard_json=storyboard_json,
            stage_str=stage_str,
            socket_path=socket_path,
            stage_dir_str=stage_dir_str,
            image_model_id=image_model_id,
            video_model_id=video_model_id,
            lora_paths=lora_paths,
            wan_steps=wan_steps,
            wan_max_frames=wan_max_frames,
            wan_batch_size=wan_batch_size,
            scene_plate_paths=scene_plate_paths,
            char_plate_paths=char_plate_paths,
            init_from_config=init_from_config,
            video_backend_str=video_backend_str,
            rwkv_checkpoint=rwkv_checkpoint,
            rwkv_kernel_str=rwkv_kernel_str,
            compile_video=compile_video,
            keep_image_model_resident=keep_image_model_resident,
            out_queue=out_queue,
        )
    except Exception:
        # Abort barrier if another worker is waiting on Phase 0A/0B synchronization
        if plate_barrier is not None and hasattr(plate_barrier, "abort"):
            try:
                plate_barrier.abort()
            except Exception:
                pass
        out_queue.put({"gpu_id": gpu_id, "error": traceback.format_exc()})


def _render_worker_impl(
    gpu_id: int,
    shot_dicts: List[Dict[str, Any]],
    my_scene_tasks: List[Dict[str, Any]],
    my_char_tasks: List[Dict[str, Any]],
    plate_width: int,
    plate_height: int,
    plate_barrier: Any,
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
    import numpy as np
    import torch
    from PIL import Image, ImageOps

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
    style_desc = _resolve_style_aesthetic(sb)
    stage = RenderStage(stage_str)
    stage_dir = Path(stage_dir_str)
    stage_dir.mkdir(parents=True, exist_ok=True)
    img_kind = detect_image_pipeline_kind(image_model_id)
    wan_fps = detect_wan_native_fps(video_model_id)
    wan_cfg = 3.5 if wan_fps == 16 else 5.0
    use_ipc = bool(socket_path and Path(socket_path).exists())

    # Load keyframe pipeline lazily ONLY if at least one plate or shot keyframe needs synthesis!
    need_img_pipe = bool(
        my_scene_tasks
        or my_char_tasks
        or any(not bool(sd.get("_reuse_existing_keyframe", False)) for sd in shot_dicts)
    )
    t_load0 = time.perf_counter()
    loaded_loras: set[str] = set()
    img_pipe: Any = None
    if need_img_pipe:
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

    t_work0 = time.perf_counter()

    # Phase 0A & 0B inside the resident worker pool (zero extra process spawns / model reloads!)
    if img_kind == "flux_kontext" and img_pipe is not None:
        with torch.inference_mode():
            for idx, task in enumerate(my_scene_tasks):
                gen = torch.Generator(device=device).manual_seed(9100 + gpu_id * 17 + idx)
                img = _call_flux_kontext(
                    pipe=img_pipe,
                    clip_prompt=task["clip_prompt"],
                    t5_prompt=task["t5_prompt"],
                    width=plate_width,
                    height=plate_height,
                    steps=36,
                    guidance_scale=3.5,
                    generator=gen,
                    ref_image=None,
                )
                out_p = Path(task["out_path"])
                out_p.parent.mkdir(parents=True, exist_ok=True)
                img.save(out_p)
        if plate_barrier is not None:
            plate_barrier.wait()

        with torch.inference_mode():
            for idx, task in enumerate(my_char_tasks):
                ref_scene = Image.open(task["scene_plate_path"]).convert("RGB")
                do_roundtrip = bool(task.get("mirror_roundtrip", False))
                if do_roundtrip:
                    ref_scene = ImageOps.mirror(ref_scene)
                ref_arr = np.asarray(
                    ref_scene.resize((plate_width, plate_height), Image.Resampling.BILINEAR),
                    dtype=np.float32,
                )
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
                        pipe=img_pipe,
                        clip_prompt=task["clip_prompt"],
                        t5_prompt=t5_use,
                        width=plate_width,
                        height=plate_height,
                        steps=36,
                        guidance_scale=3.5,
                        generator=gen,
                        ref_image=ref_scene,
                    )
                    diff = float(np.mean(np.abs(np.asarray(cand_img, dtype=np.float32) - ref_arr)))
                    if diff > best_diff:
                        best_diff = diff
                        best_img = cand_img
                    if diff >= 22.0:
                        break
                if do_roundtrip and best_img is not None:
                    best_img = ImageOps.mirror(best_img)
                if best_img is not None:
                    out_p = Path(task["out_path"])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    best_img.save(out_p)
        if plate_barrier is not None:
            plate_barrier.wait()

    shot_results: List[Dict[str, Any]] = []
    pending_video: List[Dict[str, Any]] = []
    total_video_frames = 0
    video_backend_info: Dict[str, Any] = {}

    ipc_ctx = EngineIpcClient(socket_path) if use_ipc else nullcontext(None)
    with ipc_ctx as ipc:
        cluster_backend = (
            ipc.get_cluster_info().backend
            if ipc is not None
            else (BackendKind.ROCM if is_rocm else BackendKind.CUDA)
        )
        for sdict in shot_dicts:
            shot = Shot.model_validate(sdict)
            eff_vb_kind = _resolve_shot_video_backend(shot, video_backend_str)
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

            if loaded_loras and img_pipe is not None:
                active_loras = [lid for lid in shot.render_policy.lora_ids if lid in loaded_loras]
                if active_loras:
                    img_pipe.enable_lora()
                    img_pipe.set_adapters(active_loras, adapter_weights=[0.72] * len(active_loras))
                else:
                    img_pipe.disable_lora()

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
            best_kf_bytes = b""
            best_art_path = ""
            max_attempts = 1 + shot.render_policy.max_retries
            r_hash = _compute_gpu_render_hash(
                shot=shot,
                stage=stage,
                image_model_id=image_model_id,
                video_model_id=video_model_id,
                effective_video_backend=eff_vb_kind.value,
                rwkv_checkpoint=rwkv_checkpoint,
            )
            kf_hash = _compute_keyframe_hash(shot=shot, stage=stage, image_model_id=image_model_id)
            existing_kf_png = stage_dir / f"{shot.shot_id}_keyframe.png"
            can_reuse_kf = (
                bool(sdict.get("_reuse_existing_keyframe", False))
                and not use_ipc
                and existing_kf_png.exists()
            )

            if can_reuse_kf:
                kf_cached = Image.open(existing_kf_png).convert("RGB")
                if kf_cached.size != (kf_w, kf_h):
                    kf_cached = kf_cached.resize((kf_w, kf_h), Image.Resampling.LANCZOS)
                    kf_cached.save(existing_kf_png)
                rgb_bytes = kf_cached.tobytes()
                qc_rep = evaluate_shot_qc(
                    shot=shot,
                    rgb_bytes=rgb_bytes,
                    width=kf_w,
                    height=kf_h,
                    registry=sb.asset_registry,
                    attempt=1,
                )
                if qc_rep.passed:
                    best_job = {
                        "shot_id": shot.shot_id,
                        "stage": stage.value,
                        "logical_device_id": gpu_id,
                        "model_id": (
                            f"{eff_vb_kind.value}:{video_model_id}"
                            if stage == RenderStage.FINAL
                            else image_model_id
                        ),
                        "effective_precision": "bf16",
                        "cache_hit": False,
                        "attempts": 0,
                        "qc_report": qc_rep.model_dump(mode="json"),
                        "needs_human_review": False,
                        "artifact_path": str(existing_kf_png),
                        "render_hash": r_hash,
                        "keyframe_hash": kf_hash,
                        "elapsed_ms": 0,
                    }
                    best_qc_passed = True
                    best_kf_png = existing_kf_png
                    best_kf_bytes = rgb_bytes
                    best_art_path = str(existing_kf_png)
                else:
                    can_reuse_kf = False

            if not can_reuse_kf and img_pipe is None:
                if img_kind == "flux_kontext":
                    img_pipe = load_flux_kontext_pipeline(image_model_id, device=device, dtype=dtype)
                else:
                    img_pipe = load_sdxl_pipeline(
                        image_model_id,
                        device=device,
                        dtype=dtype,
                        init_from_config=init_from_config,
                    )
                img_pipe.set_progress_bar_config(disable=True)

            for attempt in range(1, (0 if can_reuse_kf else max_attempts) + 1):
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
                        clip_p, t5_p = _build_macro_insert_prompts(shot, sb, style_desc=style_desc)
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
                        clip_p, t5_p = _kontext_shot_prompts(shot, sb, style_desc=style_desc, has_char_anchor=True)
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
                        clip_p, t5_p = _kontext_shot_prompts(shot, sb, style_desc=style_desc, has_char_anchor=False)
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
                        clip_p, t5_p = _kontext_shot_prompts(shot, sb, style_desc=style_desc, has_char_anchor=False)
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
                        f"{eff_vb_kind.value}:{video_model_id}"
                        if stage == RenderStage.FINAL
                        else image_model_id
                    ),
                    "effective_precision": "bf16",
                    "cache_hit": False,
                    "attempts": attempt,
                    "qc_report": qc_rep.model_dump(mode="json"),
                    "needs_human_review": not qc_rep.passed,
                    "artifact_path": artifact_out_path,
                    "render_hash": r_hash,
                    "keyframe_hash": kf_hash,
                    "elapsed_ms": elapsed_ms,
                }
                if best_job is None or qc_rep.score >= best_job["qc_report"]["score"]:
                    best_job = cand
                    best_qc_passed = qc_rep.passed
                    best_kf_png = keyframe_png
                    best_kf_bytes = rgb_bytes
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
                        "video_backend_kind": eff_vb_kind,
                        "kf_graded": Image.open(src_kf).convert("RGB"),
                        "kf_bytes": best_kf_bytes,
                        "keyframe_png": best_kf_png,
                        "wan_frames": target_frames,
                        "kf_w": kf_w,
                        "kf_h": kf_h,
                        "seed": seed,
                    }
                )

    video_gen_sec = 0.0
    if stage == RenderStage.FINAL and pending_video:
        # 96GB VRAM Guard: Dual-Expert Wan2.2-I2V-A14B (~69GB) + FLUX.1-Kontext (~34GB) = ~103GB > 96GB!
        # Automatically evict `img_pipe` if remaining free VRAM cannot safely fit the video pipeline.
        if img_pipe is not None:
            need_vram_gb = 74.0 if wan_fps == 16 else 26.0
            free_vram_gb = 0.0
            try:
                free_vram_gb = torch.cuda.mem_get_info(device)[0] / (1024.0 ** 3)
            except Exception:
                pass
            if (not keep_image_model_resident) or (free_vram_gb < need_vram_gb):
                if keep_image_model_resident and free_vram_gb < need_vram_gb:
                    print(
                        f"[INFO] GPU {gpu_id} auto-evicting keyframe model before 14B video stage "
                        f"(free_vram={free_vram_gb:.1f}GB < required={need_vram_gb:.1f}GB)."
                    )
                del img_pipe
                img_pipe = None
                torch.cuda.empty_cache()

        # Lazy cache of loaded VideoGeneratorBackend(s) on this worker (supports per-shot routing if mixed)
        loaded_engines: Dict[VideoBackendKind, VideoGeneratorBackend] = {}

        def _get_video_engine(vb_kind: VideoBackendKind) -> VideoGeneratorBackend:
            nonlocal load_sec
            if vb_kind in loaded_engines:
                return loaded_engines[vb_kind]
            # Unload previous video engine if switching backend on the same GPU
            for old_eng in list(loaded_engines.values()):
                old_eng.unload()
            loaded_engines.clear()

            t_w0 = time.perf_counter()
            v_cfg = VideoBackendConfig(
                backend=vb_kind,
                model_id=video_model_id,
                rwkv_checkpoint=rwkv_checkpoint,
                kernel_backend=KernelBackend(rwkv_kernel_str),
                compile_model=compile_video,
                init_from_config=init_from_config,
                enable_vae_tiling=True,
                bf16_locked=is_rocm,
            )
            eng = create_video_backend(v_cfg)
            info = eng.load(device=device, dtype=dtype)
            video_backend_info[vb_kind.value] = info
            load_sec += time.perf_counter() - t_w0
            loaded_engines[vb_kind] = eng
            return eng

        eff_wbs = 1 if (wan_fps == 16) else max(1, wan_batch_size)
        prev_final_img = None
        prev_video_state = None
        prev_vb_kind: Optional[VideoBackendKind] = None
        has_any_chain = any(item["shot"].chain_from_prev for item in pending_video)

        idx_ptr = 0
        t_vid_loop0 = time.perf_counter()
        while idx_ptr < len(pending_video):
            item0 = pending_video[idx_ptr]
            vb0: VideoBackendKind = item0["video_backend_kind"]
            video_engine = _get_video_engine(vb0)

            batch = pending_video[idx_ptr : idx_ptr + eff_wbs]
            bw, bh = item0["kf_w"], item0["kf_h"]
            can_batch = (
                video_engine.supports_batching
                and not has_any_chain
                and len(batch) > 1
                and all(
                    it["video_backend_kind"] == vb0
                    and it["kf_w"] == bw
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
                            prompt=_wan_motion_prompt(it["shot"], style_desc=style_desc),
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
                    for it, vres in zip(batch, batch_res):
                        vid_qc = evaluate_video_clip_qc(
                            shot=it["shot"],
                            video_source=vres.out_path,
                            keyframe_rgb=it["kf_bytes"],
                            attempt=shot_results[it["result_idx"]]["attempts"],
                        )
                        sr = shot_results[it["result_idx"]]
                        sr["artifact_path"] = str(vres.out_path)
                        sr["elapsed_ms"] += per_item_ms
                        sr["qc_report"] = vid_qc.model_dump(mode="json")
                        sr["needs_human_review"] = not vid_qc.passed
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
                    if (is_chained and prev_vb_kind == vb0 and video_engine.supports_state_passing)
                    else None
                )
                req = VideoGenRequest(
                    shot_id=item["shot"].shot_id,
                    start_image=start_img,
                    prompt=_wan_motion_prompt(item["shot"], style_desc=style_desc),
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
                prev_vb_kind = vb0

                vid_qc = evaluate_video_clip_qc(
                    shot=item["shot"],
                    video_source=vres.out_path,
                    keyframe_rgb=start_img.convert("RGB").tobytes(),
                    attempt=shot_results[item["result_idx"]]["attempts"],
                )
                sr = shot_results[item["result_idx"]]
                sr["artifact_path"] = str(vres.out_path)
                sr["elapsed_ms"] += int((time.perf_counter() - t_i0) * 1000)
                sr["qc_report"] = vid_qc.model_dump(mode="json")
                sr["needs_human_review"] = not vid_qc.passed
                total_video_frames += vres.num_frames
                idx_ptr += 1

        torch.cuda.synchronize(device)
        video_gen_sec = max(0.0, (time.perf_counter() - t_vid_loop0))
        for eng in loaded_engines.values():
            eng.unload()

    torch.cuda.synchronize(device)
    work_sec = time.perf_counter() - t_work0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    out_queue.put(
        {
            "gpu_id": gpu_id,
            "load_sec": round(load_sec, 2),
            "work_sec": round(work_sec, 2),
            "video_gen_sec": round(video_gen_sec, 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
            "video_frames": total_video_frames,
            "video_backend": video_backend_str,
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
    gpu_ids: Optional[List[int]] = None,
) -> tuple[StageRunSummary, Dict[str, Any]]:
    """Execute multi-GPU resident Diffusers + pluggable VideoGeneratorBackend (Wan 2.2 / RWKV-7)."""
    import torch

    is_rocm = getattr(torch.version, "hip", None) is not None
    active_gpu_ids = list(gpu_ids) if gpu_ids else list(range(max(1, num_gpus)))
    proj_root = Path(project_dir)
    stage_dir = proj_root / stage.value
    stage_dir.mkdir(parents=True, exist_ok=True)
    cache_index_path = stage_dir / "render_cache.json"
    cache_index: Dict[str, Any] = {}
    if cache_index_path.exists():
        try:
            cache_index = json.loads(cache_index_path.read_text(encoding="utf-8"))
        except Exception:
            cache_index = {}

    flat_results: Dict[str, RenderJobResult] = {}
    shots_to_render: List[Shot] = []
    reuse_kf_ids: set[str] = set()
    cache_hits = 0

    for shot in storyboard.shots:
        eff_vb = _resolve_shot_video_backend(shot, video_backend).value
        expected_hash = _compute_gpu_render_hash(
            shot=shot,
            stage=stage,
            image_model_id=image_model_id,
            video_model_id=video_model_id,
            effective_video_backend=eff_vb,
            rwkv_checkpoint=rwkv_checkpoint,
        )
        expected_kf_hash = _compute_keyframe_hash(shot=shot, stage=stage, image_model_id=image_model_id)
        cached_entry = cache_index.get(shot.shot_id)
        if (
            stage == RenderStage.FINAL
            and (stage_dir / f"{shot.shot_id}_keyframe.png").exists()
            and cached_entry is not None
            and not cached_entry.get("needs_human_review", False)
            and (
                cached_entry.get("keyframe_hash") == expected_kf_hash
                or "keyframe_hash" not in cached_entry
            )
        ):
            reuse_kf_ids.add(shot.shot_id)
        can_try_cache = (only_shot_ids is not None and shot.shot_id not in only_shot_ids) or (
            only_shot_ids is None and cached_entry is not None
        )

        if can_try_cache:
            candidates = (
                [stage_dir / f"{shot.shot_id}.mp4"]
                if stage == RenderStage.FINAL
                else [stage_dir / f"{shot.shot_id}_keyframe.png", stage_dir / f"{shot.shot_id}_keyframe.ppm"]
            )
            existing_art = next((p for p in candidates if p.exists()), None)
            hash_matches = (
                (only_shot_ids is not None and shot.shot_id not in only_shot_ids)
                or (cached_entry is not None and cached_entry.get("render_hash") == expected_hash)
            )

            if existing_art is not None and hash_matches:
                cache_hits += 1
                qc_obj = (
                    QCReport.model_validate(cached_entry["qc_report"])
                    if (cached_entry and "qc_report" in cached_entry)
                    else QCReport(shot_id=shot.shot_id, attempt=0, passed=True, score=0.95)
                )
                flat_results[shot.shot_id] = RenderJobResult(
                    shot_id=shot.shot_id,
                    stage=stage.value,
                    logical_device_id=int(cached_entry.get("logical_device_id", 0)) if cached_entry else 0,
                    model_id=(f"{eff_vb}:{video_model_id}" if stage == RenderStage.FINAL else image_model_id),
                    effective_precision="bf16",
                    cache_hit=True,
                    attempts=0,
                    qc_report=qc_obj,
                    needs_human_review=not qc_obj.passed,
                    artifact_path=str(existing_art),
                    render_hash=expected_hash,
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
        pw, ph = (1280, 720) if storyboard.project_meta.width >= storyboard.project_meta.height else (720, 1280)

        # Group chain_from_prev shots with their predecessor onto the same GPU shard
        chain_groups: List[List[Shot]] = []
        for s in shots_to_render:
            if s.chain_from_prev and chain_groups:
                chain_groups[-1].append(s)
            else:
                chain_groups.append([s])

        scene_tasks: List[Dict[str, Any]] = []
        char_tasks: List[Dict[str, Any]] = []
        scene_plate_paths: Dict[str, str] = {}
        char_plate_paths: Dict[str, str] = {}
        shots_needing_kf = [s for s in shots_to_render if s.shot_id not in reuse_kf_ids]
        if img_kind == "flux_kontext" and shots_needing_kf:
            scene_tasks, char_tasks, scene_plate_paths, char_plate_paths = _plan_flux_plates(
                storyboard=storyboard,
                shots_to_render=shots_needing_kf,
                stage_dir=stage_dir,
            )

        eff_gpus = min(len(active_gpu_ids), max(len(chain_groups), len(scene_tasks), len(char_tasks), 1))
        chosen_gpus = active_gpu_ids[:eff_gpus]
        ctx = mp.get_context("spawn")
        q: mp.Queue = ctx.Queue()
        plate_barrier = (
            ctx.Barrier(eff_gpus)
            if (img_kind == "flux_kontext" and shots_needing_kf and eff_gpus > 1)
            else None
        )

        shot_shards: List[List[Dict[str, Any]]] = [[] for _ in range(eff_gpus)]
        shard_loads_ms = [0 for _ in range(eff_gpus)]
        indexed_groups = sorted(
            enumerate(chain_groups),
            key=lambda item: (-sum(s.duration_ms for s in item[1]), item[0]),
        )
        group_to_slot: Dict[int, int] = {}
        for gi, grp in indexed_groups:
            best_slot = min(range(eff_gpus), key=lambda sl: (shard_loads_ms[sl], sl))
            group_to_slot[gi] = best_slot
            shard_loads_ms[best_slot] += sum(s.duration_ms for s in grp)
        for gi, grp in enumerate(chain_groups):
            slot = group_to_slot[gi]
            for s in grp:
                sd = s.model_dump(mode="json")
                sd["_reuse_existing_keyframe"] = s.shot_id in reuse_kf_ids
                shot_shards[slot].append(sd)

        scene_shards: List[List[Dict[str, Any]]] = [[] for _ in range(eff_gpus)]
        for si, st in enumerate(scene_tasks):
            scene_shards[si % eff_gpus].append(st)

        char_shards: List[List[Dict[str, Any]]] = [[] for _ in range(eff_gpus)]
        for ci, ct in enumerate(char_tasks):
            char_shards[ci % eff_gpus].append(ct)

        procs = [
            ctx.Process(
                target=_render_worker_process,
                args=(
                    chosen_gpus[slot],
                    shot_shards[slot],
                    scene_shards[slot],
                    char_shards[slot],
                    pw,
                    ph,
                    plate_barrier,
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
            for slot in range(eff_gpus)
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
                kf_h_saved = r_copy.pop("keyframe_hash", None)
                r_copy["qc_report"] = QCReport.model_validate(r["qc_report"])
                flat_results[r["shot_id"]] = RenderJobResult(**r_copy)
                cache_index[r["shot_id"]] = {
                    "render_hash": r["render_hash"],
                    "keyframe_hash": kf_h_saved or "",
                    "logical_device_id": r["logical_device_id"],
                    "effective_precision": r["effective_precision"],
                    "artifact_path": r["artifact_path"],
                    "needs_human_review": r["needs_human_review"],
                    "qc_report": r["qc_report"],
                }

        cache_index_path.write_text(json.dumps(cache_index, indent=2), encoding="utf-8")

    ordered = [flat_results[s.shot_id] for s in storyboard.shots]
    summary = StageRunSummary(
        project_id=storyboard.project_meta.project_id,
        stage=stage.value,
        backend="rocm" if is_rocm else "cuda",
        logical_gpu_count=len(active_gpu_ids),
        full_precision_bf16_locked=is_rocm,
        total_shots=len(storyboard.shots),
        cache_hits=cache_hits,
        rendered_count=len(shots_to_render),
        needs_human_review_count=sum(1 for r in ordered if r.needs_human_review),
        results=ordered,
    )
    max_vid_sec = max((float(ws.get("video_gen_sec", 0.0)) for ws in worker_stats), default=0.0)
    perf = {
        "stage": stage.value,
        "backend": "rocm_bf16" if is_rocm else "cuda_bf16",
        "video_backend": video_backend,
        "weight_mode": "exact_arch_from_config_benchmark" if init_from_config else "pretrained_safetensors",
        "num_gpus": len(active_gpu_ids),
        "gpu_ids": active_gpu_ids,
        "wall_sec": round(wall_sec, 2),
        "video_gen_sec": round(max_vid_sec, 2),
        "total_shots": len(ordered),
        "total_video_frames": total_video_frames,
        "video_fps_throughput": round(total_video_frames / max(1e-6, wall_sec), 3)
        if total_video_frames
        else 0.0,
        "pure_video_fps": round(total_video_frames / max(1e-6, max_vid_sec), 3)
        if (total_video_frames and max_vid_sec > 0.0)
        else 0.0,
        "worker_stats": sorted(
            [{k: v for k, v in ws.items() if k != "results"} for ws in worker_stats],
            key=lambda x: x["gpu_id"],
        ),
    }
    return summary, perf
