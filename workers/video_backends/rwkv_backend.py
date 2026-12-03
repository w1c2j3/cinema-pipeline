"""Fused RWKV-7 Video Generation Backend (Wan 2.2 3D-VAE + UMT5 + RWKV-7 Spatiotemporal Backbone).

Supports:
  - `rwkv_hybrid` (75% RWKV-7 + 25% Attention anchors — recommended Phase 1)
  - `rwkv_pure`   (100% RWKV-7 DiT-Free linear complexity)
  - Constant-size FP32 WKV7 temporal State Passing across multi-segment long shots
    and across `chain_from_prev=True` consecutive shots.
  - Both 4x NVIDIA RTX PRO 6000 Blackwell (CUDA SM120) and 4x AMD MI250 8x64GB GCD (ROCm BF16).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from models.rwkv_video.config import RWKVVideoConfig
from models.rwkv_video.spatiotemporal_rwkv7 import RWKVStateBank
from models.rwkv_video.wan_surgery import (
    FusionSummary,
    fuse_rwkv7_into_wan_transformer,
    load_fused_rwkv_weights,
)
from models.rwkv_video.wkv7_ops import detect_available_wkv7_kernel
from workers.model_loader import detect_wan_native_fps, load_wan22_i2v_pipeline
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    VideoGenResult,
    build_default_rwkv_config,
    snap_4k_plus_1_frames,
)
from workers.video_backends.wan22_backend import _to_uint8_frames, _write_mp4_clip


class RWKVVideoBackend:
    """Fused Wan 2.2 + RWKV-7 spatiotemporal video generation backend with FP32 State Passing."""

    supports_state_passing = True
    supports_batching = False  # Streaming state passing runs per-shot with linear O(N) memory

    def __init__(self, config: VideoBackendConfig):
        self.config = config
        self.backend_kind = config.backend
        self.rwkv_config: RWKVVideoConfig = self._resolve_rwkv_config()
        self.native_fps = self.rwkv_config.native_fps or detect_wan_native_fps(config.model_id)
        self.pipe: Any = None
        self.device: Any = None
        self.dtype: Any = None
        self.state_bank: Optional[RWKVStateBank] = None
        self.fusion_summary: Optional[FusionSummary] = None
        self.ckpt_report: Optional[Dict[str, Any]] = None

    def _resolve_rwkv_config(self) -> RWKVVideoConfig:
        if self.config.rwkv_config is not None:
            return self.config.rwkv_config
        if self.config.rwkv_checkpoint:
            ckpt_p = Path(self.config.rwkv_checkpoint)
            cfg_candidate = ckpt_p / "rwkv_fusion_config.json" if ckpt_p.is_dir() else ckpt_p.with_name("rwkv_fusion_config.json")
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
        # Always enforce BF16 activations (WKV7 internal state stays FP32 inside wkv7_ops)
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

        # Perform surgical Attention -> SpatioTemporalRWKV7TimeMix fusion on WanTransformer3DModel
        _, self.state_bank, self.fusion_summary = fuse_rwkv7_into_wan_transformer(
            self.pipe.transformer,
            config=self.rwkv_config,
            freeze_non_rwkv=False,
        )

        # Handle dual-transformer Wan2.2-I2V-A14B MoE if `transformer_2` is present
        transformer_2 = getattr(self.pipe, "transformer_2", None)
        if transformer_2 is not None:
            fuse_rwkv7_into_wan_transformer(
                transformer_2,
                config=self.rwkv_config,
                freeze_non_rwkv=False,
            )

        if self.config.rwkv_checkpoint:
            self.ckpt_report = load_fused_rwkv_weights(
                self.pipe.transformer,
                self.config.rwkv_checkpoint,
                strict=False,
            )

        if self.config.compile_model and hasattr(torch, "compile"):
            self.pipe.transformer = torch.compile(self.pipe.transformer, mode="reduce-overhead")

        return {
            "backend": self.backend_kind.value,
            "model_id": self.config.model_id,
            "native_fps": self.native_fps,
            "wkv7_kernel": detect_available_wkv7_kernel(),
            "supports_state_passing": self.rwkv_config.enable_temporal_state_passing,
            "fusion_summary": self.fusion_summary.to_dict() if self.fusion_summary else {},
            "checkpoint_loaded": self.ckpt_report,
        }

    def _apply_prev_state(self, prev_state: Optional[RWKVStateBank]) -> None:
        if self.state_bank is None:
            return
        if prev_state is None:
            self.state_bank.reset()
        else:
            cloned = prev_state.detach_clone()
            self.state_bank.layer_states = cloned.layer_states
            self.state_bank.chunks_processed = cloned.chunks_processed
            self.state_bank.total_latent_frames = cloned.total_latent_frames

    def generate_clip(self, req: VideoGenRequest) -> VideoGenResult:
        import numpy as np
        import torch
        from PIL import Image

        assert self.pipe is not None, "RWKVVideoBackend.load() must be called first."

        use_state = self.rwkv_config.enable_temporal_state_passing and self.state_bank is not None
        self._apply_prev_state(req.prev_state if isinstance(req.prev_state, RWKVStateBank) else None)

        chunks = []
        collected = 0
        curr_img = req.start_image
        seg_idx = 0

        while collected < req.target_frames:
            remaining = req.target_frames - collected
            raw_need = remaining if seg_idx == 0 else remaining + 1
            seg_frames = snap_4k_plus_1_frames(raw_need, min_frames=25, max_frames=req.max_seg_frames)
            vgen = torch.Generator(device=self.device).manual_seed(req.seed + 7 + seg_idx * 13)

            # Snapshot pre-denoise state so diffusion denoising steps reuse the same incoming chunk state
            # and only commit the converged final step's state to carry into the next segment!
            incoming_state = self.state_bank.detach_clone() if use_state and self.state_bank is not None else None

            def _restore_step_state(_pipe: Any, step_idx: int, _t: Any, callback_kwargs: Dict[str, Any]):
                if use_state and self.state_bank is not None and incoming_state is not None:
                    # Keep incoming state fixed across intermediate denoising steps; final step commits next_state
                    if step_idx < req.steps - 1:
                        self.state_bank.layer_states = incoming_state.detach_clone().layer_states
                return callback_kwargs

            pipe_kwargs: Dict[str, Any] = {
                "image": curr_img,
                "prompt": req.prompt,
                "negative_prompt": req.negative_prompt,
                "height": req.height,
                "width": req.width,
                "num_frames": seg_frames,
                "num_inference_steps": req.steps,
                "guidance_scale": req.guidance_scale,
                "generator": vgen,
            }
            if use_state:
                pipe_kwargs["callback_on_step_end"] = _restore_step_state

            try:
                vid_out = self.pipe(**pipe_kwargs).frames[0]
            except TypeError:
                pipe_kwargs.pop("callback_on_step_end", None)
                vid_out = self.pipe(**pipe_kwargs).frames[0]

            seg_arr = _to_uint8_frames(vid_out)
            if seg_idx > 0 and seg_arr.shape[0] > 1:
                seg_arr = seg_arr[1:]
            chunks.append(seg_arr)
            collected += int(seg_arr.shape[0])
            curr_img = Image.fromarray(seg_arr[-1])
            seg_idx += 1

            if use_state and self.state_bank is not None:
                self.state_bank.chunks_processed += 1
                self.state_bank.total_latent_frames += max(1, (seg_frames - 1) // 4 + 1)

        full_arr = np.concatenate(chunks, axis=0)[: req.target_frames]
        nf, last_frame_pil = _write_mp4_clip(full_arr, req.out_path, self.native_fps, req.target_frames)
        next_state = self.state_bank.detach_clone() if use_state and self.state_bank is not None else None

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
                "state_vram_mb": next_state.estimated_vram_mb() if next_state is not None else 0.0,
            },
        )

    def generate_batch(self, reqs: List[VideoGenRequest]) -> List[VideoGenResult]:
        return [self.generate_clip(r) for r in reqs]

    def reset_state(self) -> None:
        if self.state_bank is not None:
            self.state_bank.reset()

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
