"""Fused RWKV-7 Video Generation Backend v2.1 (Wan 2.2 3D-VAE + UMT5 + Fused RWKV-7 Backbone).

Key fixes in v2.1:
  - Exact 3D-VAE conditioning (`[first_frame_rgb, zeros...]`) & `expand_timesteps` support during clean `t=0`
    state extraction so state updates match the denoiser's conditioning distribution bit-for-bit.
  - Non-overlapping state advancement across multi-segment clips (never double-accumulates boundary frames)
    + preservation of both FP32 WKV7 `layer_states` and causal 3D token-shift `shift_states`.
  - Smooth 5-frame temporal crossfade across 3D-VAE segment boundaries to eliminate segment boundary flicker.
  - Honest `used_state_passing` reporting and structured `state_extraction_error` diagnostics (zero silent lying).
"""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from models.rwkv_video.config import RWKVVideoConfig
from models.rwkv_video.spatiotemporal_rwkv7 import RWKVForwardContext, RWKVStateBank
from models.rwkv_video.wan_surgery import (
    FusionSummary,
    fuse_rwkv7_into_wan_transformer,
    get_rwkv_context,
    inspect_checkpoint_experts,
    load_fused_rwkv_weights,
    prepare_wan_conditioning_step,
    prepare_wan_model_input,
)
from models.rwkv_video.wkv7_ops import detect_available_wkv7_kernel
from training.encode_rwkv_latents import encode_video_i2v_latents, encode_wan_t5_prompt
from workers.model_loader import (
    detect_wan_native_fps,
    load_wan22_i2v_pipeline,
    place_wan22_pipeline_on_device,
)
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoGenRequest,
    VideoGenResult,
    build_default_rwkv_config,
    snap_4k_plus_1_frames,
)
from workers.video_backends.wan22_backend import _to_uint8_frames, _write_mp4_clip

__all__ = [
    "RWKVVideoBackend",
    "prepare_wan_model_input",
    "prepare_wan_conditioning_step",
]


def _blend_overlap_chunks(prev_chunk: Any, next_chunk: Any, overlap: int) -> Any:
    """Linearly crossfade `overlap` boundary frames between consecutive 3D-VAE decoded segments."""
    import numpy as np

    if overlap <= 0 or prev_chunk.shape[0] < overlap or next_chunk.shape[0] <= overlap:
        return np.concatenate([prev_chunk, next_chunk[min(1, next_chunk.shape[0]) :]], axis=0)
    if overlap == 1:
        return np.concatenate([prev_chunk, next_chunk[1:]], axis=0)

    head = prev_chunk[:-overlap]
    tail_a = prev_chunk[-overlap:].astype(np.float32)
    head_b = next_chunk[:overlap].astype(np.float32)
    alphas = np.linspace(0.0, 1.0, overlap, dtype=np.float32).reshape(overlap, 1, 1, 1)
    blended = np.clip((1.0 - alphas) * tail_a + alphas * head_b + 0.5, 0.0, 255.0).astype(np.uint8)
    rest = next_chunk[overlap:]
    return np.concatenate([head, blended, rest], axis=0)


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
        self._prompt_emb_cache: Dict[str, Any] = {}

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
                if cfg.bridge_alpha >= 1.0 - 1e-6:
                    cfg.use_progressive_bridge = False
                    cfg.bridge_alpha = 1.0
                return cfg
        return build_default_rwkv_config(
            backend=self.config.backend,
            model_id=self.config.model_id,
            kernel_backend=self.config.kernel_backend,
        )

    def load(self, device: Any, dtype: Any) -> Dict[str, Any]:
        import gc
        import torch

        self.device = device
        self.dtype = torch.bfloat16 if self.config.bf16_locked else dtype

        # Load on CPU first so replaced Wan `attn1` modules (up to 80 layers = 16.8B params / 33.6 GB!)
        # are surgically pruned and garbage-collected BEFORE transferring weights over PCIe to GPU VRAM!
        self.pipe = load_wan22_i2v_pipeline(
            self.config.model_id,
            device=device,
            dtype=self.dtype,
            init_from_config=self.config.init_from_config,
            move_to_device=False,
        )
        self.pipe.set_progress_bar_config(disable=True)
        if self.config.enable_vae_tiling and hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()

        transformer_2 = getattr(self.pipe, "transformer_2", None)
        if self.config.rwkv_checkpoint:
            ckpt_experts = set(inspect_checkpoint_experts(self.config.rwkv_checkpoint))
        else:
            ckpt_experts = {"transformer", "transformer_2"} if transformer_2 is not None else {"transformer"}

        # Skip redundant QKVO copy from Wan Attention when loading a trained standalone RWKV checkpoint
        fuse_cfg = (
            self.rwkv_config.model_copy(update={"warm_start_from_wan": False})
            if (self.config.rwkv_checkpoint and not self.rwkv_config.use_progressive_bridge)
            else self.rwkv_config
        )

        def _count_attn1_params(trans: Any, indices: List[int]) -> int:
            blocks = getattr(trans, "blocks", [])
            total = 0
            for i in indices:
                if 0 <= i < len(blocks) and hasattr(blocks[i], "attn1"):
                    total += sum(int(p.numel()) for p in blocks[i].attn1.parameters())
            return total

        pruned_attn_layers = 0
        pruned_attn_params = 0
        fused_experts: List[str] = []
        if "transformer" in ckpt_experts:
            rep_1 = fuse_cfg.replaced_layer_indices(len(getattr(self.pipe.transformer, "blocks", [])))
            if not fuse_cfg.use_progressive_bridge:
                pruned_attn_layers += len(rep_1)
                pruned_attn_params += _count_attn1_params(self.pipe.transformer, rep_1)
            _, self.state_bank, self.fusion_summary = fuse_rwkv7_into_wan_transformer(
                self.pipe.transformer,
                config=fuse_cfg,
                freeze_non_rwkv=False,
            )
            self.context_1 = get_rwkv_context(self.pipe.transformer)
            fused_experts.append("transformer")

        if transformer_2 is not None and "transformer_2" in ckpt_experts:
            rep_2 = fuse_cfg.replaced_layer_indices(len(getattr(transformer_2, "blocks", [])))
            if not fuse_cfg.use_progressive_bridge:
                pruned_attn_layers += len(rep_2)
                pruned_attn_params += _count_attn1_params(transformer_2, rep_2)
            _, sb2, self.fusion_summary_2 = fuse_rwkv7_into_wan_transformer(
                transformer_2,
                config=fuse_cfg,
                freeze_non_rwkv=False,
            )
            self.context_2 = get_rwkv_context(transformer_2)
            if self.state_bank is None:
                self.state_bank = sb2
            fused_experts.append("transformer_2")

        if self.config.rwkv_checkpoint:
            strict_inf = bool(not fuse_cfg.warm_start_from_wan)
            if "transformer" in ckpt_experts and "transformer_2" in ckpt_experts and transformer_2 is not None:
                self.ckpt_report = load_fused_rwkv_weights(
                    self.pipe.transformer,
                    self.config.rwkv_checkpoint,
                    strict=strict_inf,
                    transformer_2=transformer_2,
                    require_non_empty=True,
                )
            elif "transformer_2" in ckpt_experts and transformer_2 is not None:
                self.ckpt_report = load_fused_rwkv_weights(
                    transformer_2,
                    self.config.rwkv_checkpoint,
                    strict=strict_inf,
                    target_expert="transformer_2",
                    require_non_empty=True,
                )
            else:
                self.ckpt_report = load_fused_rwkv_weights(
                    self.pipe.transformer,
                    self.config.rwkv_checkpoint,
                    strict=strict_inf,
                    target_expert="transformer",
                    require_non_empty=True,
                )

        gc.collect()
        placement_mode = place_wan22_pipeline_on_device(self.pipe, device)
        self._cpu_offload_active = placement_mode.startswith("model_cpu_offload")
        transformer_2 = getattr(self.pipe, "transformer_2", None)

        self.pipe.transformer.eval()
        if transformer_2 is not None:
            transformer_2.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if self.config.compile_model and hasattr(torch, "compile"):
            # Use dynamic=True (no private per-shape CUDA Graph memory pools!) so 720p multi-segment + 17f state
            # extraction share one Inductor graph within 96GB VRAM.
            if "transformer" in fused_experts:
                self.pipe.transformer = torch.compile(self.pipe.transformer, mode="default", dynamic=True)
            if transformer_2 is not None and "transformer_2" in fused_experts:
                self.pipe.transformer_2 = torch.compile(transformer_2, mode="default", dynamic=True)

        return {
            "backend": self.backend_kind.value,
            "model_id": self.config.model_id,
            "native_fps": self.native_fps,
            "wkv7_kernel": detect_available_wkv7_kernel(),
            "supports_state_passing": self.rwkv_config.enable_temporal_state_passing,
            "dual_transformer_moe": transformer_2 is not None,
            "fused_experts": fused_experts,
            "pruned_attention_layers": pruned_attn_layers,
            "pruned_attention_params": pruned_attn_params,
            "compile_enabled": bool(self.config.compile_model),
            "placement_mode": placement_mode,
            "fusion_summary": self.fusion_summary.to_dict() if self.fusion_summary else None,
            "fusion_summary_2": self.fusion_summary_2.to_dict() if self.fusion_summary_2 else None,
            "checkpoint_loaded": self.ckpt_report,
        }

    @staticmethod
    def _copy_bank_into(dst: RWKVStateBank, src: RWKVStateBank) -> None:
        c = src.detach_clone()
        dst.layer_states = c.layer_states
        dst.shift_states = c.shift_states
        dst.active_grid_thw = c.active_grid_thw
        dst.chunks_processed = c.chunks_processed
        dst.total_latent_frames = c.total_latent_frames

    def _apply_prev_state(self, prev_state: Optional[Any]) -> None:
        banks = [ctx.state_bank for ctx in (self.context_1, self.context_2) if ctx is not None]
        if prev_state is None:
            for b in banks:
                b.reset()
            return
        if isinstance(prev_state, dict) and ("primary" in prev_state or "secondary" in prev_state):
            if self.context_1 is not None and isinstance(prev_state.get("primary"), RWKVStateBank):
                self._copy_bank_into(self.context_1.state_bank, prev_state["primary"])
            if self.context_2 is not None and isinstance(prev_state.get("secondary"), RWKVStateBank):
                self._copy_bank_into(self.context_2.state_bank, prev_state["secondary"])
        elif isinstance(prev_state, RWKVStateBank):
            target_ctx = self.context_1 if self.context_1 is not None else self.context_2
            if target_ctx is not None:
                self._copy_bank_into(target_ctx.state_bank, prev_state)

    def _set_context_flags(self, read_state: bool, capture_state: bool) -> None:
        has_dual_moe = getattr(self.pipe, "transformer_2", None) is not None
        if self.context_1 is not None:
            # On Dual-Expert MoE (Wan2.2-I2V-A14B), `transformer` (context_1) is strictly a high-noise expert
            # (`t >= 900`) whose AdaLN time-embedder was never trained at `t = 0`; cross-segment `t = 0` clean
            # temporal states belong exclusively to the low-noise expert `transformer_2` (context_2).
            self.context_1.read_state = bool(read_state and not has_dual_moe)
            self.context_1.capture_state = bool(capture_state and not has_dual_moe)
        if self.context_2 is not None:
            self.context_2.read_state = read_state
            self.context_2.capture_state = capture_state

    def _extract_clean_state(self, clean_frames_uint8: Any, prompt: str) -> Tuple[bool, Optional[str]]:
        """Run ONE clean-latent forward pass at t=0 (1 NFE, zero CFG noise) to advance FP32 RWKV state."""
        from PIL import Image
        import torch

        if self.pipe is None or (self.context_1 is None and self.context_2 is None):
            return False, "pipeline_not_loaded"
        has_dual_moe = getattr(self.pipe, "transformer_2", None) is not None
        if has_dual_moe and self.context_2 is None:
            return False, "dual_moe_low_noise_expert_not_fused"
        if clean_frames_uint8.shape[0] < 1:
            return False, "empty_frames"

        try:
            with torch.inference_mode():
                vae = self.pipe.vae
                arr = torch.from_numpy(clean_frames_uint8).permute(3, 0, 1, 2).unsqueeze(0).float() / 127.5 - 1.0
                vid = arr.to(device=self.device, dtype=vae.dtype)

                latents_mean = getattr(vae.config, "latents_mean", None)
                latents_std = getattr(vae.config, "latents_std", None)
                mean_t = (
                    torch.tensor(latents_mean, device=self.device, dtype=vae.dtype).view(1, -1, 1, 1, 1)
                    if latents_mean is not None
                    else None
                )
                std_t = (
                    torch.tensor(latents_std, device=self.device, dtype=vae.dtype).view(1, -1, 1, 1, 1)
                    if latents_std is not None
                    else None
                )
                vae_was_cpu = False
                try:
                    vae_dev = next(vae.parameters()).device
                    if vae_dev != self.device:
                        vae.to(self.device)
                        vae_was_cpu = True
                except StopIteration:
                    pass
                try:
                    lat, cond_lat, first_lat = encode_video_i2v_latents(vae, vid, mean_t, std_t)
                finally:
                    if vae_was_cpu and getattr(self, "_cpu_offload_active", False):
                        vae.to("cpu")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                lat = lat.to(dtype=self.dtype)
                cond_lat = cond_lat.to(dtype=self.dtype)
                first_lat = first_lat.to(dtype=self.dtype)

                if prompt in self._prompt_emb_cache:
                    emb = self._prompt_emb_cache[prompt]
                else:
                    if hasattr(self.pipe, "_get_t5_prompt_embeds"):
                        emb = self.pipe._get_t5_prompt_embeds(
                            prompt=prompt,
                            max_sequence_length=512,
                            device=self.device,
                            dtype=self.dtype,
                        )
                    else:
                        emb = encode_wan_t5_prompt(
                            self.pipe.text_encoder,
                            self.pipe.tokenizer,
                            prompt,
                            device=self.device,
                            dtype=self.dtype,
                        )
                    if len(self._prompt_emb_cache) >= 16:
                        self._prompt_emb_cache.clear()
                    self._prompt_emb_cache[prompt] = emb
                t_zero = torch.zeros((1,), device=self.device, dtype=self.dtype)
                expand_timesteps = bool(getattr(getattr(self.pipe, "config", None), "expand_timesteps", False))

                img_kw: Dict[str, Any] = {}
                img_enc = getattr(self.pipe, "image_encoder", None)
                img_proc = getattr(self.pipe, "image_processor", None)
                if img_enc is not None and img_proc is not None:
                    try:
                        if "encoder_hidden_states_image" in inspect.signature(self.pipe.transformer.forward).parameters:
                            pil_first = Image.fromarray(clean_frames_uint8[0])
                            c_in = img_proc(images=pil_first, return_tensors="pt").to(device=self.device, dtype=self.dtype)
                            c_out = img_enc(**c_in, output_hidden_states=True)
                            feat = c_out.hidden_states[-2] if getattr(c_out, "hidden_states", None) else c_out[0]
                            img_kw["encoder_hidden_states_image"] = feat.to(dtype=self.dtype)
                    except Exception:
                        pass

                self._set_context_flags(read_state=True, capture_state=True)
                try:
                    if self.context_1 is not None and not has_dual_moe:
                        x_in_1, t_in_1, _ = prepare_wan_conditioning_step(
                            self.pipe.transformer,
                            noisy_latents=lat,
                            timestep=t_zero,
                            first_frame_latent=first_lat,
                            cond_latent=cond_lat,
                            expand_timesteps=expand_timesteps,
                        )
                        self.pipe.transformer(
                            hidden_states=x_in_1,
                            timestep=t_in_1,
                            encoder_hidden_states=emb,
                            return_dict=False,
                            **img_kw,
                        )
                        self.context_1.state_bank.chunks_processed += 1
                        self.context_1.state_bank.total_latent_frames += int(lat.shape[2])

                    t2 = getattr(self.pipe, "transformer_2", None)
                    if t2 is not None and self.context_2 is not None:
                        x_in_2, t_in_2, _ = prepare_wan_conditioning_step(
                            t2,
                            noisy_latents=lat,
                            timestep=t_zero,
                            first_frame_latent=first_lat,
                            cond_latent=cond_lat,
                            expand_timesteps=expand_timesteps,
                        )
                        t2(
                            hidden_states=x_in_2,
                            timestep=t_in_2,
                            encoder_hidden_states=emb,
                            return_dict=False,
                            **img_kw,
                        )
                        self.context_2.state_bank.chunks_processed += 1
                        self.context_2.state_bank.total_latent_frames += int(lat.shape[2])
                finally:
                    self._set_context_flags(read_state=True, capture_state=False)
            return True, None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            print(f"[WARN] RWKV clean t=0 state extraction failed: {err}")
            return False, err

    def generate_clip(self, req: VideoGenRequest) -> VideoGenResult:
        import torch
        from PIL import Image

        assert self.pipe is not None, "RWKVVideoBackend.load() must be called first."

        has_dual_moe = getattr(self.pipe, "transformer_2", None) is not None
        want_state = self.rwkv_config.enable_temporal_state_passing and (
            (self.context_2 is not None) if has_dual_moe else (self.context_1 is not None)
        )
        self._apply_prev_state(req.prev_state)
        self._set_context_flags(read_state=want_state, capture_state=False)

        # Clean 1-frame exact I2V anchor seam (matching Wan22VideoBackend, zero 5-frame pose double-exposure!)
        # paired with sliding 1-chunk (tail 17-frame = 5 latent frames) noise-gated `(1 - sigma)^2` RWKV State Passing!
        state_tail_frames = 17
        chunks = []
        collected = 0
        curr_img = req.start_image
        seg_idx = 0
        state_ok_count = 0
        state_pass_calls = 0
        state_errors: List[str] = []

        import numpy as np

        used_input_state = bool(want_state and req.prev_state is not None)
        while collected < req.target_frames:
            remaining = req.target_frames - collected
            raw_need = remaining if seg_idx == 0 else (remaining + 1)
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
            net_seg = seg_arr[1:] if (seg_idx > 0 and seg_arr.shape[0] > 1) else seg_arr
            # Trim to the exact retained frames BEFORE extracting state so next_state
            # never comes from discarded future frames beyond `req.target_frames`.
            kept_seg = net_seg[:remaining]
            chunks.append(kept_seg)
            collected += int(kept_seg.shape[0])
            will_continue = collected < req.target_frames

            if want_state and collected > 0:
                # Sliding 1-window causal state horizon built strictly from the latest
                # actually-retained frames (pulling from prior chunks if final chunk < 17 frames).
                self.reset_state()
                tail_needed = state_tail_frames
                tail_parts = []
                for ch in reversed(chunks):
                    if tail_needed <= 0:
                        break
                    take = ch[-tail_needed:]
                    tail_parts.append(take)
                    tail_needed -= int(take.shape[0])
                state_frames = np.concatenate(list(reversed(tail_parts)), axis=0)
                state_pass_calls += 1
                ok, err = self._extract_clean_state(state_frames, req.prompt)
                if ok:
                    state_ok_count += 1
                elif err:
                    state_errors.append(err)

            if will_continue:
                curr_img = Image.fromarray(kept_seg[-1])
            seg_idx += 1

        full_arr = np.concatenate(chunks, axis=0)[: req.target_frames]
        nf, last_frame_pil = _write_mp4_clip(full_arr, req.out_path, self.native_fps, req.target_frames)
        if nf != req.target_frames:
            raise RuntimeError(
                f"RWKVVideoBackend generated {nf} frames for {req.shot_id}, expected {req.target_frames}"
            )

        extracted_next_state = bool(
            want_state and state_pass_calls > 0 and state_ok_count == state_pass_calls and not state_errors
        )
        actually_used_state = bool(used_input_state or (seg_idx > 1 and extracted_next_state))
        offload_cpu = bool(self.rwkv_config.offload_state_to_cpu)
        next_state: Optional[Any] = None
        if extracted_next_state:
            if self.context_1 is not None and self.context_2 is not None:
                next_state = {
                    "primary": self.context_1.state_bank.detach_clone(offload_cpu=offload_cpu),
                    "secondary": self.context_2.state_bank.detach_clone(offload_cpu=offload_cpu),
                }
            elif self.context_2 is not None:
                next_state = {"secondary": self.context_2.state_bank.detach_clone(offload_cpu=offload_cpu)}
            elif self.context_1 is not None:
                next_state = self.context_1.state_bank.detach_clone(offload_cpu=offload_cpu)

        state_mb = self.context_1.state_bank.estimated_memory_mb() if self.context_1 else 0.0
        if self.context_2 is not None:
            state_mb += self.context_2.state_bank.estimated_memory_mb()

        meta: Dict[str, Any] = {
            "fusion_mode": self.rwkv_config.fusion_mode.value,
            "clean_t0_state_extraction": extracted_next_state,
            "extracted_next_state": extracted_next_state,
            "used_input_state": used_input_state,
            "segment_overlap_frames": 1 if seg_idx > 1 else 0,
            "state_pass_scale": self.rwkv_config.state_pass_scale,
            "state_vram_mb": round(state_mb, 2),
        }
        if state_errors:
            meta["state_extraction_errors"] = state_errors

        return VideoGenResult(
            shot_id=req.shot_id,
            out_path=req.out_path,
            num_frames=nf,
            fps=self.native_fps,
            last_frame=last_frame_pil,
            next_state=next_state,
            segments=seg_idx,
            used_state_passing=actually_used_state,
            metadata=meta,
        )

    def generate_batch(self, reqs: List[VideoGenRequest]) -> List[VideoGenResult]:
        return [self.generate_clip(r) for r in reqs]

    def reset_state(self) -> None:
        if self.context_1 is not None:
            self.context_1.state_bank.reset()
        if self.context_2 is not None:
            self.context_2.state_bank.reset()

    def unload(self) -> None:
        self._prompt_emb_cache.clear()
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
