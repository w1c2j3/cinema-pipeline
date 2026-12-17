"""Shared Diffusers loaders supporting SDXL, FLUX.1-Kontext, and Wan 2.2 (5B & A14B MoE).

Includes selective component loaders (`load_wan22_encoders_only`, `load_wan22_single_expert`)
so latent pre-encoding loads ~12 GB instead of 69 GB, and single-expert RWKV distillation
loads ~28.5 GB instead of 69 GB!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple


def detect_image_pipeline_kind(model_id: str) -> str:
    """Return 'flux_kontext' or 'sdxl' from local model_index.json or repo id."""
    idx_path = Path(model_id) / "model_index.json"
    if idx_path.exists():
        try:
            cls_name = json.loads(idx_path.read_text(encoding="utf-8")).get("_class_name", "")
            if cls_name == "FluxKontextPipeline":
                return "flux_kontext"
        except Exception:
            pass
    if "kontext" in model_id.lower():
        return "flux_kontext"
    return "sdxl"


def detect_wan_native_fps(model_id: str) -> int:
    """Return native playback/generation fps (16 for Wan2.2-I2V-A14B, 24 for TI2V-5B)."""
    low = model_id.lower()
    if "a14b" in low or "14b" in low:
        return 16
    return 24


def inspect_wan22_pipeline_metadata(model_id: str) -> Dict[str, Any]:
    """Read `model_index.json` and `scheduler_config.json` without loading 69GB weights into RAM/VRAM."""
    model_dir = Path(model_id)
    has_dual_moe = (model_dir / "transformer_2").exists()
    boundary_ratio = 0.90 if has_dual_moe else 0.50
    expand_timesteps = False
    has_image_encoder = False
    flow_shift = 3.0

    idx_path = model_dir / "model_index.json"
    if idx_path.exists():
        try:
            idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
            has_dual_moe = bool(idx_data.get("transformer_2") and idx_data["transformer_2"][0] is not None) or has_dual_moe
            if idx_data.get("boundary_ratio") is not None:
                boundary_ratio = float(idx_data["boundary_ratio"])
            if idx_data.get("expand_timesteps") is not None:
                expand_timesteps = bool(idx_data["expand_timesteps"])
            ie = idx_data.get("image_encoder")
            has_image_encoder = bool(isinstance(ie, list) and len(ie) > 0 and ie[0] is not None)
        except Exception:
            pass
    elif "a14b" in model_id.lower() or "14b" in model_id.lower():
        has_dual_moe = True
        boundary_ratio = 0.90
    elif "ti2v-5b" in model_id.lower():
        expand_timesteps = True

    sched_path = model_dir / "scheduler" / "scheduler_config.json"
    if sched_path.exists():
        try:
            s_data = json.loads(sched_path.read_text(encoding="utf-8"))
            if s_data.get("flow_shift") is not None:
                flow_shift = float(s_data["flow_shift"])
        except Exception:
            pass

    return {
        "has_dual_moe": has_dual_moe,
        "boundary_ratio": boundary_ratio,
        "expand_timesteps": expand_timesteps,
        "has_image_encoder": has_image_encoder,
        "flow_shift": flow_shift,
    }


def load_flux_kontext_pipeline(model_id: str, device, dtype):
    """Load FLUX.1-Kontext pipeline in BF16 with strict local offline support."""
    from diffusers import FluxKontextPipeline

    is_local = Path(model_id).exists()
    return FluxKontextPipeline.from_pretrained(
        model_id,
        torch_dtype=dtype,
        local_files_only=is_local,
    ).to(device)


def load_sdxl_pipeline(model_id: str, device, dtype, init_from_config: bool = False):
    """Load StableDiffusionXLPipeline either from pretrained weights or official config.json."""
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

    if not init_from_config:
        is_local = Path(model_id).exists()
        return StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            local_files_only=is_local,
        ).to(device=device, dtype=dtype)

    model_dir = Path(model_id)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        tok1 = CLIPTokenizer.from_pretrained(str(model_dir / "tokenizer"))
        tok2 = CLIPTokenizer.from_pretrained(str(model_dir / "tokenizer_2"))
        sched = EulerDiscreteScheduler.from_config(EulerDiscreteScheduler.load_config(str(model_dir / "scheduler")))
        with torch.device(device):
            te1 = CLIPTextModel(CLIPTextConfig.from_pretrained(str(model_dir / "text_encoder"))).to(
                device=device, dtype=dtype
            )
            te2 = CLIPTextModelWithProjection(
                CLIPTextConfig.from_pretrained(str(model_dir / "text_encoder_2"))
            ).to(device=device, dtype=dtype)
            vae = AutoencoderKL.from_config(AutoencoderKL.load_config(str(model_dir / "vae"))).to(
                device=device, dtype=dtype
            )
            unet = UNet2DConditionModel.from_config(
                UNet2DConditionModel.load_config(str(model_dir / "unet"))
            ).to(device=device, dtype=dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    return StableDiffusionXLPipeline(
        vae=vae,
        text_encoder=te1,
        text_encoder_2=te2,
        tokenizer=tok1,
        tokenizer_2=tok2,
        unet=unet,
        scheduler=sched,
    )


def load_wan22_encoders_only(
    model_id: str,
    device: Any,
    dtype: Any,
    init_from_config: bool = False,
) -> Dict[str, Any]:
    """Load ONLY 3D-VAE (FP32) + UMT5 text_encoder + tokenizer (~12 GB instead of 69 GB!)."""
    import torch
    from diffusers import AutoencoderKLWan
    from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

    meta = inspect_wan22_pipeline_metadata(model_id)
    is_local = Path(model_id).exists()

    if not init_from_config:
        vae = AutoencoderKLWan.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=is_local,
        ).to(device=device, dtype=torch.float32).eval()
        tok = T5TokenizerFast.from_pretrained(
            model_id,
            subfolder="tokenizer",
            local_files_only=is_local,
        )
        t_enc = UMT5EncoderModel.from_pretrained(
            model_id,
            subfolder="text_encoder",
            torch_dtype=dtype,
            local_files_only=is_local,
        ).to(device=device, dtype=dtype).eval()

        img_enc = None
        img_proc = None
        if meta["has_image_encoder"]:
            try:
                from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

                img_proc = CLIPImageProcessor.from_pretrained(
                    model_id, subfolder="image_processor", local_files_only=is_local
                )
                img_enc = CLIPVisionModelWithProjection.from_pretrained(
                    model_id, subfolder="image_encoder", torch_dtype=dtype, local_files_only=is_local
                ).to(device=device, dtype=dtype).eval()
            except Exception:
                img_enc = None
                img_proc = None

        return {
            "vae": vae,
            "text_encoder": t_enc,
            "tokenizer": tok,
            "image_encoder": img_enc,
            "image_processor": img_proc,
            "meta": meta,
        }

    model_dir = Path(model_id)
    tok = T5TokenizerFast.from_pretrained(str(model_dir / "tokenizer"))
    with torch.device(device):
        t_enc = UMT5EncoderModel(UMT5Config.from_pretrained(str(model_dir / "text_encoder"))).to(
            device=device, dtype=dtype
        ).eval()
        vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(str(model_dir / "vae"))).to(
            device=device, dtype=torch.float32
        ).eval()
    return {
        "vae": vae,
        "text_encoder": t_enc,
        "tokenizer": tok,
        "image_encoder": None,
        "image_processor": None,
        "meta": meta,
    }


def load_wan22_single_expert(
    model_id: str,
    target_expert: str,
    device: Any,
    dtype: Any,
    init_from_config: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Load ONLY the requested WanTransformer3DModel (`transformer` or `transformer_2`, ~28.5 GB vs 69 GB!)."""
    import torch
    from diffusers import WanTransformer3DModel

    if target_expert not in ("transformer", "transformer_2"):
        raise ValueError(f"target_expert must be 'transformer' or 'transformer_2', got '{target_expert}'")

    meta = inspect_wan22_pipeline_metadata(model_id)
    is_local = Path(model_id).exists()

    if not init_from_config:
        if is_local and not (Path(model_id) / target_expert).exists():
            raise ValueError(
                f"Model directory '{model_id}' has no '{target_expert}' subfolder (has_dual_moe={meta['has_dual_moe']})."
            )
        trans = WanTransformer3DModel.from_pretrained(
            model_id,
            subfolder=target_expert,
            torch_dtype=dtype,
            local_files_only=is_local,
        ).to(device)
        return trans, meta

    sub_dir = Path(model_id) / target_expert
    if not sub_dir.exists():
        sub_dir = Path(model_id) / "transformer"
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device):
            trans = WanTransformer3DModel.from_config(WanTransformer3DModel.load_config(str(sub_dir))).to(
                device=device, dtype=dtype
            )
    finally:
        torch.set_default_dtype(prev_dtype)
    return trans, meta


def place_wan22_pipeline_on_device(
    pipe: Any,
    device: Any,
    *,
    dual_moe_min_vram_gb: float = 76.0,
) -> str:
    """Place a Wan 2.2 pipeline onto `device`, automatically using CPU offload on <=64GB GPUs (e.g. MI250 GCD).

    Wan2.2-I2V-A14B Dual-Expert MoE requires ~69 GB in BF16 (transformer + transformer_2 + T5 + VAE),
    which fits resident on 96GB GPUs (RTX PRO 6000) but OOMs on 64GB MI250 GCDs unless model CPU offload
    is enabled.
    """
    import torch

    has_dual_moe = getattr(pipe, "transformer_2", None) is not None
    dev = torch.device(device)
    if dev.type == "cuda" and has_dual_moe:
        total_vram_gb = 0.0
        try:
            dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
            total_vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0 ** 3)
        except Exception:
            total_vram_gb = 0.0
        if 0.0 < total_vram_gb < dual_moe_min_vram_gb and hasattr(pipe, "enable_model_cpu_offload"):
            dev_idx = dev.index if dev.index is not None else 0
            pipe.enable_model_cpu_offload(gpu_id=dev_idx)
            return f"model_cpu_offload(total_vram={total_vram_gb:.1f}GB<76GB)"
    pipe.to(dev)
    return "resident_gpu"


def load_wan22_i2v_pipeline(
    model_id: str,
    device,
    dtype,
    init_from_config: bool = False,
    move_to_device: bool = True,
):
    """Load full WanImageToVideoPipeline for inference (supports TI2V-5B & Dual-Expert MoE I2V-A14B)."""
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanImageToVideoPipeline, WanTransformer3DModel
    from transformers import T5TokenizerFast, UMT5Config, UMT5EncoderModel

    if not init_from_config:
        is_local = Path(model_id).exists()
        vae = AutoencoderKLWan.from_pretrained(
            model_id,
            subfolder="vae",
            torch_dtype=torch.float32,
            local_files_only=is_local,
        )
        pipe = WanImageToVideoPipeline.from_pretrained(
            model_id,
            vae=vae,
            torch_dtype=dtype,
            local_files_only=is_local,
        )
        if move_to_device:
            place_wan22_pipeline_on_device(pipe, device)
        return pipe

    target_dev = device if move_to_device else torch.device("cpu")
    model_dir = Path(model_id)
    meta = inspect_wan22_pipeline_metadata(model_id)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        tok = T5TokenizerFast.from_pretrained(str(model_dir / "tokenizer"))
        sched = UniPCMultistepScheduler.from_config(
            UniPCMultistepScheduler.load_config(str(model_dir / "scheduler"))
        )
        with torch.device(target_dev):
            t_enc = UMT5EncoderModel(UMT5Config.from_pretrained(str(model_dir / "text_encoder"))).to(
                device=target_dev, dtype=dtype
            )
            vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(str(model_dir / "vae"))).to(
                device=target_dev, dtype=torch.float32
            )
            trans = WanTransformer3DModel.from_config(
                WanTransformer3DModel.load_config(str(model_dir / "transformer"))
            ).to(device=target_dev, dtype=dtype)
            trans_2 = None
            if (model_dir / "transformer_2").exists():
                trans_2 = WanTransformer3DModel.from_config(
                    WanTransformer3DModel.load_config(str(model_dir / "transformer_2"))
                ).to(device=target_dev, dtype=dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    pipe_kwargs: Dict[str, Any] = {
        "tokenizer": tok,
        "text_encoder": t_enc,
        "vae": vae,
        "transformer": trans,
        "scheduler": sched,
        "expand_timesteps": meta["expand_timesteps"],
    }
    if trans_2 is not None:
        pipe_kwargs["transformer_2"] = trans_2
        pipe_kwargs["boundary_ratio"] = meta["boundary_ratio"]
    return WanImageToVideoPipeline(**pipe_kwargs)
