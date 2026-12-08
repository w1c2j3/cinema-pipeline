# cinema-pipeline

> **RWKV 视频生成替换 & 推理端重构交接文档**：请直接阅读 [docs/RWKV_VIDEO_MIGRATION_HANDOVER.md](docs/RWKV_VIDEO_MIGRATION_HANDOVER.md)（含现状代码审计、纯 C++ 引擎评估、Python+Triton/WKV7 混合推理方案、4× RTX PRO 6000 & 8× MI250 双集群配置、分阶段验证路线与首周行动清单）。

Unified, industrial-grade **three-track anime & cinema video generation pipeline** designed for multi-GPU compute servers (**4× NVIDIA RTX PRO 6000** CUDA and **4× AMD Instinct MI250** exposed as **8× 64GB GCD** full-precision **BF16** ROCm/HIP), completely decoupled from Python/ComfyUI graphs.

## Architecture Overview

```text
cinema-pipeline/
├── assets/          # Global Asset Library (characters, scenes, cel styles, 3D LUTs, audio_bank)
├── docs/            # Handover & RWKV-7 migration architecture documentation
├── ingestion/       # Three input compilers -> Audio-First locked storyboard.json
│   ├── manga_track.py   # Track 1: Manga-to-Anime (panels + dialogue bubbles)
│   ├── script_track.py  # Track 2: Original / Fan-Made Script-to-Cinema
│   └── zero_track.py    # Track 3: Zero-to-Video (raw creative brief -> full storyboard)
├── models/          # RWKV-7 spatiotemporal video fusion modules (Wan 2.2 Attention -> Bi/Causal-WKV7)
│   └── rwkv_video/      # config.py, wkv7_ops.py (FLA/Triton + PyTorch FP32 state), wan_surgery.py
├── schemas/         # Pydantic v2 contracts (storyboard.py, assets.py, world_bible.py)
├── engine/          # Optional legacy C++20 IPC server (default runtime now uses Python-native resident mode)
├── workers/         # Multi-GPU resident runtime + pluggable video_backends (wan22, rwkv_hybrid, rwkv_pure, mock)
├── training/        # 3D-VAE latent pre-encoder + Wan2.2->RWKV-7 Stage 1/2 distillation + LoRA trainers
├── qc_and_post/     # Automated consistency QC retry loop + unified 3D LUT & FFmpeg mastering
├── projects/        # Per-episode workspaces (storyboard.json, audio/, animatic/, final/, post/)
├── scripts/         # CLI runners (scripts/run_gpu_e2e.py, scripts/run_pipeline.py)
└── tests/           # Unit, RWKV fusion & C++ IPC integration tests
```

## Core Design Principles

1. **Global Asset Library + Audio-First Locking**:
   - Every character, scene, style, and 3D LUT is pinned in `AssetRegistry` with SHA-256 digests.
   - Dialogue audio is synthesized/measured **before** video rendering; `Storyboard` Pydantic validators enforce exact `start_ms`, `end_ms`, `duration_ms`, and `frame_count` alignment.
2. **Decoupled C++20 Binary Engine + Zero-Copy POSIX SHM**:
   - Control plane runs over Unix Domain Sockets with Protobuf (`cinema_engine.proto`); keyframe/frame tensors pass via `/dev/shm` POSIX shared memory (`ShmTensorDesc`).
   - Compile-time backend selection via `-DCINEMA_BACKEND=MOCK|CUDA|ROCM`.
3. **Model-Affinity Multi-GPU Scheduling + Two-Stage Rendering**:
   - Automatically discovers logical GPU count (`4` for 4× RTX PRO 6000, `8` for 4× MI250 8×64GB GCD).
   - Routes `dialogue`, `action`, `anime_key`, and `transition` shots to specialized models while locking **BF16 full precision** on ROCm MI250 GCDs.
   - Supports **Animatic → Final** two-stage rendering with content-addressed single-shot caching and automated QC retry (`max_retries` + seed rotation → `needs_human_review` escalation).

## Local Quickstart (Offline Mock Topology)

```bash
cd cinema-pipeline

# 1. Build the C++20 inference engine (MOCK backend)
cmake -S engine -B engine/build -DCINEMA_BACKEND=MOCK
cmake --build engine/build -j

# 2. Run unit & live C++ IPC/SHM integration tests
.venv/bin/python -m unittest discover -s tests -v

# 3. Run full 3-track + 2-stage E2E demo (simulating 8x 64GB MI250 GCD BF16 cluster)
.venv/bin/python scripts/run_pipeline.py demo-e2e --topology rocm_mi250_8gcd_bf16
```

## RWKV-7 Video Fusion Quickstart (GPU Servers: 4× RTX PRO 6000 / 8× MI250 GCD)

```bash
# 1. Pre-encode QC-passed datalake clips into 3D-VAE + UMT5 latent shards
torchrun --nproc_per_node=4 training/encode_rwkv_latents.py \
  --model-id ~/cinema-models/wan2.2-i2v-a14b \
  --manifest projects/chronolith/ep01/rwkv_datalake/manifest.jsonl \
  --output-dir projects/chronolith/ep01/rwkv_latents

# 2. Stage 1: Immediate Layer-wise Attention -> RWKV-7 alignment (~36GB VRAM on 14B; transformer_2 = 75% steps first)
for EXPERT in transformer_2 transformer; do
  torchrun --nproc_per_node=4 training/train_rwkv_video_fusion.py \
    --stage align --target-expert "$EXPERT" --fusion-mode hybrid_3_1 --kernel-backend auto \
    --model-id ~/cinema-models/wan2.2-i2v-a14b \
    --latents-manifest projects/chronolith/ep01/rwkv_latents/latents_manifest.jsonl \
    --output-dir checkpoints/rwkv7_hybrid_stage1 --steps 500
done

# 3. Stage 2: End-to-end Rectified Flow + Zero-DeepCopy Teacher Velocity distillation (merges both MoE experts)
for EXPERT in transformer_2 transformer; do
  torchrun --nproc_per_node=4 training/train_rwkv_video_fusion.py \
    --stage flow --target-expert "$EXPERT" --fusion-mode hybrid_3_1 --kernel-backend auto \
    --grad-checkpoint --velocity-distill-weight 0.70 --state-pass-prob 0.50 \
    --resume-rwkv-checkpoint checkpoints/rwkv7_hybrid_stage1 \
    --model-id ~/cinema-models/wan2.2-i2v-a14b \
    --latents-manifest projects/chronolith/ep01/rwkv_latents/latents_manifest.jsonl \
    --output-dir checkpoints/rwkv7_hybrid_stage2 --steps 1000
done

# 4. Run full E2E generation with fused RWKV-7 backend (Python-native resident mode, zero C++ PPM roundtrip)
python scripts/run_gpu_e2e.py \
  --video-backend rwkv_hybrid \
  --rwkv-checkpoint checkpoints/rwkv7_hybrid_stage2 \
  --rwkv-kernel auto --keep-resident
```

## Compiling Legacy Optional C++ Engine (if `--use-cpp-engine` is needed)

### 4× NVIDIA RTX PRO 6000 (CUDA)
```bash
cmake -S engine -B engine/build-cuda -DCINEMA_BACKEND=CUDA
cmake --build engine/build-cuda -j
```

### 4× AMD Instinct MI250 (8× 64GB GCD, Full-Precision BF16)
```bash
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
cmake -S engine -B engine/build-rocm -DCINEMA_BACKEND=ROCM -DCMAKE_CXX_COMPILER=hipcc
cmake --build engine/build-rocm -j
```
