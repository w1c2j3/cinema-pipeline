"""Shared Diffusers loaders supporting SDXL, FLUX.1-Kontext, Wan 2.2 (5B & A14B)."""

from __future__ import annotations

import json
from pathlib import Path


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


def load_wan22_i2v_pipeline(model_id: str, device, dtype, init_from_config: bool = False):
    """Load WanImageToVideoPipeline compatible with Wan2.2-TI2V-5B-Diffusers (expand_timesteps=True)."""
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
        return pipe.to(device)

    model_dir = Path(model_id)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        tok = T5TokenizerFast.from_pretrained(str(model_dir / "tokenizer"))
        sched = UniPCMultistepScheduler.from_config(
            UniPCMultistepScheduler.load_config(str(model_dir / "scheduler"))
        )
        with torch.device(device):
            t_enc = UMT5EncoderModel(UMT5Config.from_pretrained(str(model_dir / "text_encoder"))).to(
                device=device, dtype=dtype
            )
            vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(str(model_dir / "vae"))).to(
                device=device, dtype=dtype
            )
            trans = WanTransformer3DModel.from_config(
                WanTransformer3DModel.load_config(str(model_dir / "transformer"))
            ).to(device=device, dtype=dtype)
    finally:
        torch.set_default_dtype(prev_dtype)

    return WanImageToVideoPipeline(
        tokenizer=tok,
        text_encoder=t_enc,
        vae=vae,
        transformer=trans,
        scheduler=sched,
        expand_timesteps=True,
    )
