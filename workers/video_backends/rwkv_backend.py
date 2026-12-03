"""Fused RWKV-7 Video Generation Backend v2 (Wan 2.2 3D-VAE + UMT5 + Fused RWKV-7 Backbone).

Upgrades in v2:
  - Full dual-transformer MoE support (`pipe.transformer` + `pipe.transformer_2`)
  - Preserves Wan 2.2 3D Axial RoPE, Q/K RMSNorm, 3D Token Shift, and cross-layer `v_first`
  - CFG-safe read-only incoming state during denoising (zero cond/uncond state corruption!)
  - Explicit clean-latent t=0 state extraction pass after each chunk (1 NFE) for drift-free
    multi-segment streaming and `chain_from_prev=True` shot transitions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from models.rwkv_video.config import RWKVVideoConfig
from models.rwkv_video.spatiotemporal_rwkv7 import RWKVForwardContext, RWKVStateBank
from models.rwkv_video.wan_surgery import (
    FusionSummary,
    fuse_rwkv7_into_wan_transformer,
    get_rwkv_context,
    load_fused_rwkv_weights,
)
from models.rwkv_video.wkv7_ops import detect_available_wkv7_kernel
from workers.model_loader import detect_wan_native_fps, load_wan22_i2v_pipeline
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoGenRequest,
    VideoGenResult,
    build_default_rwkv_config,
    snap_4k_plus_1_frames,
)
from workers.video_backends.wan22_backend import _to_uint8_frames, _write_mp4_clip


def prepare_wan_model_input(
    transformer: Any,
    noisy_latents: Any,
    first_frame_latent: Optional[Any] = None,
) -> Any:
    """Build exact channel-aligned input for Wan 2.2 T2V (16ch) / I2V-A14B (36ch) / TI2V-5B (48ch)."""
    import torch

    in_ch = int(getattr(getattr(transformer, "config", None), "in_channels", noisy_latents.shape[1]))
    lat_ch = int(noisy_latents.shape[1])
    if in_ch == lat_ch:
        return noisy_latents

    bsz, _, t_lat, h_lat, w_lat = noisy_latents.shape
    device, dtype = noisy_latents.device, noisy_latents.dtype

    # Build conditioning latent: first latent frame anchored, rest zeros
    cond = torch.zeros((bsz, lat_ch, t_lat, h_lat, w_lat), device=device, dtype=dtype)
    if first_frame_latent is not None:
        cond[:, :, :1, :, :] = first_frame_latent.to(device=device, dtype=dtype)[:, :, :1, :, :]

    extra_ch = in_ch - lat_ch
    if extra_ch == lat_ch + 4:
        # Wan2.2-I2V-A14B: [noisy(16), mask(4), cond(16)] = 36ch
        mask = torch.zeros((bsz, 4, t_lat, h_lat, w_lat), device=device, dtype=dtype)
        mask[:, :, :1, :, :] = 1.0
        return torch.cat([noisy_latents, mask, cond], dim=1)
    if extra_ch > 0:
        pad = torch.zeros((bsz, extra_ch, t_lat, h_lat, w_lat), device=device, dtype=dtype)
        if extra_ch >= lat_ch:
            pad[:, -lat_ch:] = cond
        return torch.cat([noisy_latents, pad], dim=1)
    return noisy_latents


class RWKVVideoBackend:
    """Fused Wan 2.2 + RWKV-7 spatiotemporal video generation backend with clean t=0 State Passing."""

    supports_state_passing = True
    supports_batching = False

    def __init__(self, config: VideoBackendConfig):
        self.config = config
        self.backend_kind = config.backend
        self.rwkv_config: RWKVVideoConfig = self._resolve_rwkv_config()
        self.native_fps = self.rwkv_config.native_fps or detect_wan_native_fps(config.model_id)
        self.pipe: Any = None
        self.device: Any = None
        self.dtype: Any = None
        self.context_1: Optional[RWKVForwardContext] = None
        self.context_2: Optional[RWKVForwardContext] = None
        self.state_bank: Optional[RWKVStateBank] = None
        self.fusion_summary: Optional[FusionSummary] = None
        self.fusion_summary_2: Optional[FusionSummary] = None
        self.ckpt_report: Optional[Dict[str, Any]] = None

    def _resolve_rwkv_config(self) -> RWKVVideoConfig:
        if self.config.rwkv_config is not None:
            return self.config.rwkv_config
        if self.config.rwkv_checkpoint:
            ckpt_p = Path(self.config.rwkv_checkpoint)
            cfg_candidate = (
                ckpt_p / "rwkv_fusion_config.json"
                if ckpt_p.is_dir()
                else ckpt_p.with_name("rwkv_fusion_config.json")
            )
            if cfg_candidate.exists():
                cfg = RWKVVideoConfig.load_json(cfg_candidate)
                cfg.kernel_backend = self.config.kernel_backend
                return cfg
        return build_default_rwkv_config(
            backend=self.config.backend,
            model_id=self.config.model_id,
            kernel_backend=self.config.kernel_backend,
        )

    def load(self, device: Any, dtype: Any) -> Dict[str, Any]:
        import torch

        self.device = device
        self.dtype = torch.bfloat16 if self.config.bf16_locked else dtype

        self.pipe = load_wan22_i2v_pipeline(
            self.config.model_id,
            device=device,
            dtype=self.dtype,
            init_from_config=self.config.init_from_config,
        )
        self.pipe.set_progress_bar_config(disable=True)
        if self.config.enable_vae_tiling and hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()

        # Fuse primary transformer
        _, self.state_bank, self.fusion_summary = fuse_rwkv7_into_wan_transformer(
            self.pipe.transformer,
            config=self.rwkv_config,
            freeze_non_rwkv=False,
        )
        self.context_1 = get_rwkv_context(self.pipe.transformer)

        # Fuse secondary MoE expert transformer_2 if present (Wan2.2-I2V-A14B)
        transformer_2 = getattr(self.pipe, "transformer_2", None)
        if transformer_2 is not None:
            _, _, self.fusion_summary_2 = fuse_rwkv7_into_wan_transformer(
                transformer_2,
                config=self.rwkv_config,
                freeze_non_rwkv=False,
            )
            self.context_2 = get_rwkv_context(transformer_2)

        if self.config.rwkv_checkpoint:
            self.ckpt_report = load_fused_rwkv_weights(
                self.pipe.transformer,
                self.config.rwkv_checkpoint,
                strict=False,
                transformer_2=transformer_2,
            )

        if self.config.compile_model and hasattr(torch, "compile"):
            self.pipe.transformer = torch.compile(self.pipe.transformer, mode="reduce-overhead")
            if transformer_2 is not None:
                self.pipe.transformer_2 = torch.compile(transformer_2, mode="reduce-overhead")

        return {
            "backend": self.backend_kind.value,
            "model_id": self.config.model_id,
            "native_fps": self.native_fps,
            "wkv7_kernel": detect_available_wkv7_kernel(),
            "supports_state_passing": self.rwkv_config.enable_temporal_state_passing,
            "dual_transformer_moe": transformer_2 is not None,
            "fusion_summary": self.fusion_summary.to_dict() if self.fusion_summary else {},
            "fusion_summary_2": self.fusion_summary_2.to_dict() if self.fusion_summary_2 else None,
            "checkpoint_loaded": self.ckpt_report,
        }

    def _apply_prev_state(self, prev_state: Optional[Any]) -> None:
        banks = [ctx.state_bank for ctx in (self.context_1, self.context_2) if ctx is not None]
        if prev_state is None:
            for b in banks:
                b.reset()
            return
        if isinstance(prev_state, dict) and "primary" in prev_state:
            if self.context_1 is not None and isinstance(prev_state.get("primary"), RWKVStateBank):
                c1 = prev_state["primary"].detach_clone()
                self.context_1.state_bank.layer_states = c1.layer_states
                self.context_1.state_bank.chunks_processed = c1.chunks_processed
                self.context_1.state_bank.total_latent_frames = c1.total_latent_frames
            if self.context_2 is not None and isinstance(prev_state.get("secondary"), RWKVStateBank):
                c2 = prev_state["secondary"].detach_clone()
                self.context_2.state_bank.layer_states = c2.layer_states
                self.context_2.state_bank.chunks_processed = c2.chunks_processed
                self.context_2.state_bank.total_latent_frames = c2.total_latent_frames
        elif isinstance(prev_state, RWKVStateBank) and self.context_1 is not None:
            c1 = prev_state.detach_clone()
            self.context_1.state_bank.layer_states = c1.layer_states
            self.context_1.state_bank.chunks_processed = c1.chunks_processed
            self.context_1.state_bank.total_latent_frames = c1.total_latent_frames

    def _set_context_flags(self, read_state: bool, capture_state: bool) -> None:
        for ctx in (self.context_1, self.context_2):
            if ctx is not None:
                ctx.read_state = read_state
                ctx.capture_state = capture_state

    def _extract_clean_state(self, clean_frames_uint8: Any, prompt: str) -> None:
        """Run ONE clean-latent forward pass at t=0 (1 NFE, zero CFG noise) to advance FP32 RWKV state."""
        import torch

        if self.pipe is None or self.context_1 is None:
            return
        try:
            with torch.inference_mode():
                # Encode clean RGB frames [T, H, W, 3] -> normalized 3D-VAE latent [1, C, T_lat, H_lat, W_lat]
                arr = torch.from_numpy(clean_frames_uint8).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1.0
                vid = arr.to(device=self.device, dtype=self.pipe.vae.dtype)
                lat = self.pipe.vae.encode(vid).latent_dist.mode()
                latents_mean = getattr(self.pipe.vae.config, "latents_mean", None)
                latents_std = getattr(self.pipe.vae.config, "latents_std", None)
                if latents_mean is not None and latents_std is not None:
                    mean_t = torch.tensor(latents_mean, device=self.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
                    std_t = torch.tensor(latents_std, device=self.device, dtype=lat.dtype).view(1, -1, 1, 1, 1)
                    lat = (lat - mean_t) / std_t
                lat = lat.to(dtype=self.dtype)

                tok = self.pipe.tokenizer(
                    prompt,
                    padding="max_length",
                    max_length=512,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)
                emb = self.pipe.text_encoder(tok.input_ids, tok.attention_mask)[0].to(dtype=self.dtype)
                t_zero = torch.zeros((1,), device=self.device, dtype=self.dtype)

                self._set_context_flags(read_state=True, capture_state=True)
                try:
                    x_in_1 = prepare_wan_model_input(self.pipe.transformer, lat, first_frame_latent=lat[:, :, :1])
                    self.pipe.transformer(
                        hidden_states=x_in_1,
                        timestep=t_zero,
                        encoder_hidden_states=emb,
                        return_dict=False,
                    )
                    self.context_1.state_bank.chunks_processed += 1
                    self.context_1.state_bank.total_latent_frames += int(lat.shape[2])

                    t2 = getattr(self.pipe, "transformer_2", None)
                    if t2 is not None and self.context_2 is not None:
                        x_in_2 = prepare_wan_model_input(t2, lat, first_frame_latent=lat[:, :, :1])
                        t2(
                            hidden_states=x_in_2,
                            timestep=t_zero,
                            encoder_hidden_states=emb,
                            return_dict=False,
                        )
                        self.context_2.state_bank.chunks_processed += 1
                        self.context_2.state_bank.total_latent_frames += int(lat.shape[2])
                finally:
                    self._set_context_flags(read_state=True, capture_state=False)
        except Exception as exc:
            # Never crash rendering if a custom Diffusers pipeline lacks standard vae/tokenizer attrs
            print(f"[WARN] RWKV clean t=0 state extraction skipped: {exc}")

    def generate_clip(self, req: VideoGenRequest) -> VideoGenResult:
        import numpy as np
        import torch
        from PIL import Image

        assert self.pipe is not None, "RWKVVideoBackend.load() must be called first."

        use_state = self.rwkv_config.enable_temporal_state_passing and self.context_1 is not None
        self._apply_prev_state(req.prev_state)
        # During noisy CFG denoising, incoming state is strictly READ-ONLY (zero CFG contamination!)
        self._set_context_flags(read_state=use_state, capture_state=False)

        chunks = []
        collected = 0
        curr_img = req.start_image
        seg_idx = 0

        while collected < req.target_frames:
            remaining = req.target_frames - collected
            raw_need = remaining if seg_idx == 0 else remaining + 1
            seg_frames = snap_4k_plus_1_frames(raw_need, min_frames=25, max_frames=req.max_seg_frames)
            vgen = torch.Generator(device=self.device).manual_seed(req.seed + 7 + seg_idx * 13)

            vid_out = self.pipe(
                image=curr_img,
                prompt=req.prompt,
                negative_prompt=req.negative_prompt,
                height=req.height,
                width=req.width,
                num_frames=seg_frames,
                num_inference_steps=req.steps,
                guidance_scale=req.guidance_scale,
                generator=vgen,
            ).frames[0]

            seg_arr = _to_uint8_frames(vid_out)

            # Advance FP32 RWKV state cleanly from denoised t=0 video segment (1 NFE)
            if use_state:
                self._extract_clean_state(seg_arr, req.prompt)

            if seg_idx > 0 and seg_arr.shape[0] > 1:
                seg_arr = seg_arr[1:]
            chunks.append(seg_arr)
            collected += int(seg_arr.shape[0])
            curr_img = Image.fromarray(seg_arr[-1])
            seg_idx += 1

        full_arr = np.concatenate(chunks, axis=0)[: req.target_frames]
        nf, last_frame_pil = _write_mp4_clip(full_arr, req.out_path, self.native_fps, req.target_frames)

        next_state: Optional[Any] = None
        if use_state and self.context_1 is not None:
            if self.context_2 is not None:
                next_state = {
                    "primary": self.context_1.state_bank.detach_clone(),
                    "secondary": self.context_2.state_bank.detach_clone(),
                }
            else:
                next_state = self.context_1.state_bank.detach_clone()

        state_mb = self.context_1.state_bank.estimated_vram_mb() if self.context_1 else 0.0
        if self.context_2 is not None:
            state_mb += self.context_2.state_bank.estimated_vram_mb()

        return VideoGenResult(
            shot_id=req.shot_id,
            out_path=req.out_path,
            num_frames=nf,
            fps=self.native_fps,
            last_frame=last_frame_pil,
            next_state=next_state,
            segments=seg_idx,
            used_state_passing=use_state,
            metadata={
                "fusion_mode": self.rwkv_config.fusion_mode.value,
                "clean_t0_state_extraction": use_state,
                "state_vram_mb": round(state_mb, 2),
            },
        )

    def generate_batch(self, reqs: List[VideoGenRequest]) -> List[VideoGenResult]:
        return [self.generate_clip(r) for r in reqs]

    def reset_state(self) -> None:
        if self.context_1 is not None:
            self.context_1.state_bank.reset()
        if self.context_2 is not None:
            self.context_2.state_bank.reset()

    def unload(self) -> None:
        self.reset_state()
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
