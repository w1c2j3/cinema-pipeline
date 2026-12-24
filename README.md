# cinema-pipeline · RWKV-7 SpatioTemporal Video Fusion (v3)

> **将线性复杂度 RWKV-7 引入工业级 27B 双专家视频生成大模型（Wan 2.2-I2V-A14B），探索低显存、可扩展的长镜头连贯视频生成。**
>
> 📌 **当前版本状态**：本仓库公开 **v3（RWKV-7 Hybrid 3:1）** 阶段性版本，完整展示当前实测效果、核心优势与已暴露的局限性；针对长时序稳定性和完全固定复杂度的下一代架构仍在内部持续研究与实验中。
>
> 技术交接与基础架构说明见：[docs/RWKV_VIDEO_MIGRATION_HANDOVER.md](docs/RWKV_VIDEO_MIGRATION_HANDOVER.md)

---

## 1. 研究动机（Why RWKV-7 for Video Generation?）

当前主流视频扩散 Transformer（如 `Wan 2.2-I2V-A14B`）采用全时空 3D Self-Attention，在长镜头生成中面临根本瓶颈：

1. **二次复杂度墙 `O((T·H·W)²)`**：在 `1280×720` 分辨率下，每增加时间长度 `T`，3D Self-Attention 的计算量与激活显存呈平方级增长，难以原生生成 30 秒～60 秒以上的单镜头连贯视频；
2. **传统分段拼接缺少连续记忆**：常规多段 I2V 续写仅靠“末帧图片 + 反复 VAE 编解码”硬拼，缺乏跨段状态记忆，在较长时序下容易出现主体漂移、画质退化与曝光失真；
3. **从零预训练线性视频模型成本过高**：直接从头训练百亿级线性注意力视频大模型算力门槛极高。

**核心思路**：对预训练好的 `Wan 2.2-I2V-A14B`（Dual-MoE 27B）进行**外科手术式注意力替换（Surgical Attention → RWKV-7 Fusion）**——将 75%（30/40 层）的 3D Self-Attention 替换为 **FP32 隐状态时空 RWKV-7**，完整继承原版预训练权重与视觉先验，再通过逐层对齐与端到端蒸馏，探索以较低训练成本兼顾“预训练高质量画质 + 线性递推记忆”。

---

## 2. 当前项目核心优点（Key Strengths）

- **75% 线性化外科手术融合（零冷启动灾难）**：
  - 将 `Wan 2.2-I2V-A14B` 双专家（高噪 `transformer` + 低噪 `transformer_2`）中 30/40 层 `attn1` 替换为 `SpatioTemporalRWKV7TimeMix`（四向交替空间扫描 + 因果时间扫描 + 3D Token Shift + `v_first`），热启动继承原版 Q/K/V/O 权重，无需从零预训练即可快速收敛。
- **自研 FP32 隐状态 Triton 融合核（CUDA & ROCm 双平台）**：
  - 内置 `BV`-tiled 融合 Triton WKV7 前向/反向核（[triton_fused_wkv7.py](models/rwkv_video/triton_fused_wkv7.py)），在 **BF16 激活计算下保持 FP32 递推隐状态**，兼顾数值稳定与高吞吐；原生适配 **NVIDIA CUDA（含 Blackwell）** 与 **AMD Instinct MI250（ROCm BF16）**。
- **低门槛训练与显存工程**：
  - **Stage 1 即时逐层反向（Immediate Layer-wise Backward）**：边前向边反向释放每层 WKV7 检查点，14B 模型对齐显存从 ~280 GB 压至 **~36 GB**（数学梯度完全等价）；
  - **Stage 2 零深拷贝教师速度蒸馏 + Memory-Neutral Paired CFG**：复用桥接层内的冻结原版 Attention 做引导向量蒸馏，不额外复制教师权重；支持 ZeRO-1 显存分片与流式梯度归约，适配多卡训练集群。
- **三轨解耦电影制片管线 + 自动化 QC 闭环**：
  - 打通漫画轨（Manga）、剧本轨（Script）、零样本轨（Zero-to-Video）→ **Audio-First 音频锁轨分镜** → 多卡常驻推理 → 自动化时序/画质/一致性 QC 验收与 3D LUT 母版封装，完全脱离 ComfyUI 图依赖。

---

## 3. v3 版本（RWKV-7 Hybrid 3:1）实测效果展示

v3 版本在 `Wan 2.2-I2V-A14B` 双专家上替换了 75%（30/40）自注意力层，仅使用少量 33 帧二次元高清片段进行双阶段蒸馏微调，就在 **1280×720 I2V 短镜头** 上取得了接近原版 Wan 2.2 的视觉保真度，且**单段推理速度反超原版约 8%–11.8%**、在域外未见的 3D 电影场景中也保持良好泛化。

### 3.1 定量对比（`1280×720`, `33f @ 16fps`, 同种子同配置 1v1 对比）

| 测试场景 | 域外未见（Held-out） | 模型 | 单段耗时 | 相对提速 | PSNR ↑ | Mean SSIM ↑ | Tail SSIM ↑ | 细节保留率 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Genshin 红树湖景 (`anime_genshin`)** | 否 | Wan 2.2 Teacher (100% Attn) | 466.9 s | 1.00× | — | — | — | 1.166 |
| | 否 | RWKV-7 Hybrid **v1** | 462.1 s | 1.01× | 10.48 dB | 0.5964 | 0.5036 | 0.926 |
| | 否 | **RWKV-7 Hybrid v3** | **431.5 s** | **1.08×** | **25.71 dB** (+15.2 dB) | **0.8556** | **0.8227** | **0.970** |
| **列车餐车双人镜头 (`b01_dining`)** | **是** | Wan 2.2 Teacher (100% Attn) | 464.5 s | 1.00× | — | — | — | 1.064 |
| | **是** | **RWKV-7 Hybrid v3** | **415.4 s** | **1.12×** | **23.53 dB** | **0.8222** | **0.7853** | **1.079** (`accepted=True`) |
| **角色近景对话表演 (`b02_character`)** | **是** | Wan 2.2 Teacher (100% Attn) | 470.1 s | 1.00× | — | — | — | 1.022 |
| | **是** | **RWKV-7 Hybrid v3** | **434.0 s** | **1.08×** | **22.72 dB** | **0.8271** | **0.7929** | **1.006** |

> 完整评测 JSON 指标见 [projects/chronolith/ep01/eval_v3_720p/eval_v3_720p_report.json](projects/chronolith/ep01/eval_v3_720p/eval_v3_720p_report.json)。

### 3.2 视觉效果实拍（1280×720）

#### ① 域外未见二次元行走镜头 — Tokyo Neon Rain Walk（`RWKV-7 v3`, `1280×720`, `33f @ 16fps`）
人物皮衣、红裙、墨镜、雨夜霓虹倒影与自然步态在 75% 层替换为 RWKV-7 后仍保持清晰稳定：

![RWKV-7 v3 Tokyo Neon Rain Walk 33f 720p](docs/showcase/v3_tokyo_neon_walk_33f.jpg)

#### ② v1 → v3 画质飞跃对比 — Genshin 红树湖景（上：`Wan 2.2`｜中：`RWKV-7 v1`｜下：**`RWKV-7 v3`**）
`v1` 出现严重暗化塌陷（PSNR `10.48 dB`）；`v3` 彻底恢复水波、云层、红树纹理与亮度一致性（PSNR 跃升至 **`25.71 dB`**，SSIM **`0.8556`**）：

![Wan 2.2 vs RWKV-7 v1 vs v3 Genshin](docs/showcase/v3_genshin_wan_v1_v3.jpg)

#### ③ 域外未见 3D 电影场景泛化 — 列车餐车双人推进镜头（上：`Wan 2.2`｜中：`v1`｜下：**`v3`**）
未在训练集中出现过的 3D 写实风格场景：`v3` 在速度加快 **11.8%** 的同时，人物光影、茶杯热气、窗外松林均保持高保真（`PSNR 23.53 dB`，细节保留率 `101.4%` of Teacher，`QC accepted=True`）：

![Wan 2.2 vs RWKV-7 v1 vs v3 Held-out Dining](docs/showcase/v3_dining_heldout_wan_v1_v3.jpg)

#### ④ 域外未见角色近景表演 — 对话微表情与眨眼镜头（上：`Wan 2.2`｜中：`v1`｜下：**`v3`**）
近景面部轮廓、皮肤光影与背景窗景保持稳定（`PSNR 22.72 dB`，`SSIM 0.8271`）：

![Wan 2.2 vs RWKV-7 v1 vs v3 Held-out Character](docs/showcase/v3_character_heldout_wan_v1_v3.jpg)

---

## 4. 当前 v3 版本的已知缺陷（Known Limitations）

在更严格的工程压测与长镜头测试中，v3 仍暴露出以下明确局限，尚未达到长视频实用标准：

1. **尚未实现严格意义上的固定复杂度 / 恒定显存**：
   - v3 保留的 25%（10/40 层）锚点层仍是原版全局 3D Self-Attention（`O((T·H·W)²)`），单段拉长时仍受二次复杂度约束。
2. **跨段状态显存开销过大**：
   - v3 的跨段 RWKV 隐状态未做紧凑压缩，720p 下状态体量偏大（~28 GiB），跨段搬运耗时显著，难以在常规单卡显存内常驻。
3. **长时序（30 秒 / 481 帧）自回归退化与画质崩塌**：
   - 在多段连续生成（如 30 秒 10 段续写）压测中，受短程衰减特性与多段误差累积影响，约 `3.3s` 后即出现明显模糊、主体漂移与曝光过曝（实测 `detail_retention=0.278`）：

   ![RWKV-7 v3 30s Autoregressive Drift Limitation](docs/showcase/v3_limitation_30s_drift.jpg)

4. **高频局部细节与大幅运动下的稳定性仍待提升**：
   - 受限于 v3 阶段较小规模的短片段微调数据，在快速镜头运动下的人脸五官、配饰反光、服饰纹理等细粒度区域仍较原版 Wan 2.2 有可见退化。

---

## 5. 下一步探索（Ongoing Research）

> ⚠️ **本项目目前仍处于持续研发与实验探索阶段。**

针对 v3 暴露出的核心瓶颈，我们正在继续研究下一步演进方案，重点目标包括：
- 彻底消除剩余全局注意力的二次复杂度瓶颈，实现真正意义上的固定复杂度与恒定显存推理；
- 解决 30 秒～1 分钟以上超长连续生成中的画质退化、曝光漂移与主体遗忘问题；
- 在更大规模的高清长镜头语料上提升高频细节（人脸、服饰、光影）的长期一致性。

具体技术路线仍在多轮实验验证中，待方案收敛并取得可靠实测结果后再进一步公开。

---

## 6. 仓库目录结构（Architecture Overview）

```text
cinema-pipeline/
├── assets/          # Global Asset Library (characters, scenes, cel styles, 3D LUTs, audio_bank)
├── docs/            # Handover docs and v3 visual showcase strips
├── ingestion/       # Three input compilers -> Audio-First locked storyboard.json
│   ├── manga_track.py   # Track 1: Manga-to-Anime (panels + dialogue bubbles)
│   ├── script_track.py  # Track 2: Original / Fan-Made Script-to-Cinema
│   └── zero_track.py    # Track 3: Zero-to-Video (raw creative brief -> full storyboard)
├── models/          # RWKV-7 spatiotemporal video fusion modules (Wan 2.2 Attention -> RWKV-7)
│   └── rwkv_video/      # config.py, wkv7_ops.py, triton_fused_wkv7.py, wan_surgery.py
├── schemas/         # Pydantic v2 contracts (storyboard.py, assets.py, world_bible.py)
├── engine/          # Optional legacy C++20 IPC server (default runtime uses Python-native resident mode)
├── workers/         # Multi-GPU resident runtime + pluggable video_backends (wan22, rwkv_hybrid, mock)
├── training/        # 3D-VAE+UMT5 latent pre-encoder & Wan2.2->RWKV-7 Stage 1/2 distillation trainer
├── qc_and_post/     # Automated consistency QC retry loop + unified 3D LUT & FFmpeg mastering
├── projects/        # Per-episode workspaces & v3 evaluation reports
├── scripts/         # CLI runners (scripts/run_gpu_e2e.py, scripts/run_pipeline.py)
└── tests/           # Unit, RWKV-7 fusion & C++ IPC integration tests
```

---

## 7. 快速上手（v3 Quickstart）

### 本地测试（无需 GPU，Offline Mock 拓扑）

```bash
cd cinema-pipeline

# 1. 运行核心单元测试与 RWKV-7 融合校验
pytest -q tests/test_rwkv_fusion.py

# 2. (可选) 编译 C++20 MOCK 推理引擎并跑通三轨全链路演示
cmake -S engine -B engine/build -DCINEMA_BACKEND=MOCK
cmake --build engine/build -j
python scripts/run_pipeline.py demo-e2e --topology rocm_mi250_8gcd_bf16
```

### 多卡 GPU 训练与推理（RWKV-7 Hybrid 3:1 v3）

```bash
# 1. 预编码 3D-VAE + UMT5 潜变量分片
torchrun --nproc_per_node=4 training/encode_rwkv_latents.py \
  --model-id ~/cinema-models/wan2.2-i2v-a14b \
  --manifest projects/chronolith/ep01/rwkv_datalake/manifest.jsonl \
  --output-dir projects/chronolith/ep01/rwkv_latents

# 2. Stage 1: 即时逐层 Attention -> RWKV-7 对齐（~36GB 显存起步，先训低噪专家 transformer_2）
for EXPERT in transformer_2 transformer; do
  torchrun --nproc_per_node=4 training/train_rwkv_video_fusion.py \
    --stage align --target-expert "$EXPERT" --fusion-mode hybrid_3_1 --kernel-backend auto \
    --model-id ~/cinema-models/wan2.2-i2v-a14b \
    --latents-manifest projects/chronolith/ep01/rwkv_latents/latents_manifest.jsonl \
    --output-dir checkpoints/rwkv7_hybrid_v3_stage1 --steps 500
done

# 3. Stage 2: 端到端 Rectified Flow + 教师速度蒸馏（自动合并双专家权重）
for EXPERT in transformer_2 transformer; do
  torchrun --nproc_per_node=4 training/train_rwkv_video_fusion.py \
    --stage flow --target-expert "$EXPERT" --fusion-mode hybrid_3_1 --kernel-backend auto \
    --grad-checkpoint --velocity-distill-weight 0.70 --state-pass-prob 0.50 \
    --resume-rwkv-checkpoint checkpoints/rwkv7_hybrid_v3_stage1 \
    --model-id ~/cinema-models/wan2.2-i2v-a14b \
    --latents-manifest projects/chronolith/ep01/rwkv_latents/latents_manifest.jsonl \
    --output-dir checkpoints/rwkv7_hybrid_v3_final --steps 1000
done

# 4. 端到端推理（Python 原生常驻模式）
python scripts/run_gpu_e2e.py \
  --video-backend rwkv_hybrid \
  --rwkv-checkpoint checkpoints/rwkv7_hybrid_v3_final \
  --rwkv-kernel auto --keep-resident
```
