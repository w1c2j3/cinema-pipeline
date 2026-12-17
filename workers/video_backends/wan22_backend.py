"""Wan 2.2 Diffusers baseline backend (encapsulates TI2V-5B & I2V-A14B multi-segment chaining)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from workers.model_loader import detect_wan_native_fps, load_wan22_i2v_pipeline
from workers.video_backends.base import (
    VideoBackendConfig,
    VideoBackendKind,
    VideoGenRequest,
    VideoGenResult,
    snap_4k_plus_1_frames,
)


def _to_uint8_frames(arr_like: Any):
    import numpy as np

    arr = np.asarray(arr_like)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return arr


def _write_mp4_clip(arr_like: Any, out_path: Path, fps: int, n_frames: int) -> tuple[int, Any]:
    import imageio.v3 as iio
    from PIL import Image

    arr = _to_uint8_frames(arr_like)[:n_frames]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(
        str(out_path),
        arr,
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
    )
    return int(arr.shape[0]), Image.fromarray(arr[-1])


class Wan22VideoBackend:
    """Baseline Diffusers Wan 2.2 video generation backend."""

    backend_kind = VideoBackendKind.WAN22
    supports_state_passing = False
    supports_batching = True

    def __init__(self, config: VideoBackendConfig):
        self.config = config
        self.native_fps = detect_wan_native_fps(config.model_id)
        self.pipe: Any = None
        self.device: Any = None
        self.dtype: Any = None

    def load(self, device: Any, dtype: Any) -> Dict[str, Any]:
        import torch

        self.device = device
        eff_dtype = torch.bfloat16 if self.config.bf16_locked else dtype
        self.dtype = eff_dtype
        self.pipe = load_wan22_i2v_pipeline(
            self.config.model_id,
            device=device,
            dtype=eff_dtype,
            init_from_config=self.config.init_from_config,
        )
        self.pipe.set_progress_bar_config(disable=True)
        if self.config.enable_vae_tiling and hasattr(self.pipe.vae, "enable_tiling"):
            self.pipe.vae.enable_tiling()
        return {
            "backend": self.backend_kind.value,
            "model_id": self.config.model_id,
            "native_fps": self.native_fps,
            "supports_state_passing": False,
        }

    def generate_clip(self, req: VideoGenRequest) -> VideoGenResult:
        import numpy as np
        import torch
        from PIL import Image

        assert self.pipe is not None, "Wan22VideoBackend.load() must be called first."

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
            if seg_idx > 0 and seg_arr.shape[0] > 1:
                seg_arr = seg_arr[1:]
            chunks.append(seg_arr)
            collected += int(seg_arr.shape[0])
            curr_img = Image.fromarray(seg_arr[-1])
            seg_idx += 1

        full_arr = np.concatenate(chunks, axis=0)[: req.target_frames]
        nf, last_frame_pil = _write_mp4_clip(full_arr, req.out_path, self.native_fps, req.target_frames)
        if nf != req.target_frames:
            raise RuntimeError(
                f"Wan22VideoBackend generated {nf} frames for {req.shot_id}, expected {req.target_frames}"
            )
        return VideoGenResult(
            shot_id=req.shot_id,
            out_path=req.out_path,
            num_frames=nf,
            fps=self.native_fps,
            last_frame=last_frame_pil,
            next_state=None,
            segments=seg_idx,
            used_state_passing=False,
        )

    def generate_batch(self, reqs: List[VideoGenRequest]) -> List[VideoGenResult]:
        import torch

        assert self.pipe is not None, "Wan22VideoBackend.load() must be called first."
        if not reqs:
            return []
        if len(reqs) == 1:
            return [self.generate_clip(reqs[0])]

        bw, bh = reqs[0].width, reqs[0].height
        max_seg = min(r.max_seg_frames for r in reqs)
        max_target = max(r.target_frames for r in reqs)
        batch_frames = snap_4k_plus_1_frames(
            max_target,
            min_frames=25,
            max_frames=max_seg,
        )
        # If any request needs more frames than a single snapped segment can provide,
        # fall back to multi-segment sequential generation so we never short-deliver frames.
        if batch_frames < max_target:
            return [self.generate_clip(r) for r in reqs]
        out_frames = self.pipe(
            image=[r.start_image for r in reqs],
            prompt=[r.prompt for r in reqs],
            negative_prompt=[r.negative_prompt for r in reqs],
            height=bh,
            width=bw,
            num_frames=batch_frames,
            num_inference_steps=reqs[0].steps,
            guidance_scale=reqs[0].guidance_scale,
            generator=[torch.Generator(device=self.device).manual_seed(r.seed + 7) for r in reqs],
        ).frames

        results: List[VideoGenResult] = []
        for idx, req in enumerate(reqs):
            nf, last_pil = _write_mp4_clip(out_frames[idx], req.out_path, self.native_fps, req.target_frames)
            if nf != req.target_frames:
                raise RuntimeError(
                    f"Wan22VideoBackend batch generated {nf} frames for {req.shot_id}, expected {req.target_frames}"
                )
            results.append(
                VideoGenResult(
                    shot_id=req.shot_id,
                    out_path=req.out_path,
                    num_frames=nf,
                    fps=self.native_fps,
                    last_frame=last_pil,
                    next_state=None,
                    segments=1,
                    used_state_passing=False,
                )
            )
        return results

    def reset_state(self) -> None:
        return None

    def unload(self) -> None:
        if self.pipe is not None:
            del self.pipe
            self.pipe = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
