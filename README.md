# cinema-pipeline

> **RWKV 视频生成替换 & 推理端重构交接文档**：请直接阅读 [docs/RWKV_VIDEO_MIGRATION_HANDOVER.md](docs/RWKV_VIDEO_MIGRATION_HANDOVER.md)（含现状代码审计、纯 C++ 引擎评估、Python+Triton/WKV7 混合推理方案、4× RTX PRO 6000 & 8× MI250 双集群配置、分阶段验证路线与首周行动清单）。

Unified, industrial-grade **three-track anime & cinema video generation pipeline** designed for multi-GPU compute servers (**4× NVIDIA RTX PRO 6000** CUDA and **4× AMD Instinct MI250** exposed as **8× 64GB GCD** full-precision **BF16** ROCm/HIP), completely decoupled from Python/ComfyUI graphs.

## Architecture Overview

```text
cinema-pipeline/
├── assets/          # Global Asset Library (characters, scenes, cel styles, 3D LUTs, audio_bank)
├── ingestion/       # Three input compilers -> Audio-First locked storyboard.json
│   ├── manga_track.py   # Track 1: Manga-to-Anime (panels + dialogue bubbles)
│   ├── script_track.py  # Track 2: Original / Fan-Made Script-to-Cinema
│   └── zero_track.py    # Track 3: Zero-to-Video (raw creative brief -> full storyboard)
├── schemas/         # Pydantic v2 contracts (storyboard.py, assets.py)
├── engine/          # Decoupled C++20 binary inference server (Protobuf UDS + POSIX SHM)
│   ├── proto/cinema_engine.proto
│   └── src/backends/{mock_backend.cpp, cuda_backend.cpp, rocm_backend.cpp}
├── workers/         # Concurrent N-logical-GPU affinity scheduler, router & zero-copy IPC client
├── qc_and_post/     # Automated consistency QC retry loop + unified 3D LUT & FFmpeg mastering
├── projects/        # Per-episode workspaces (storyboard.json, audio/, animatic/, final/, post/)
├── scripts/         # CLI runner (scripts/run_pipeline.py)
└── tests/           # Unit + live C++ Protobuf/SHM integration tests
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

## Compiling on GPU Compute Servers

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
