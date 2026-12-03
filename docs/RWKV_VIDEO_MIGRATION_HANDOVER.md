# Cinema-Pipeline 视频生成模块 RWKV 替换与推理端重构交接文档

> **项目仓库**：`cinema-pipeline`  
> **目标受众**：负责将现有视频生成后端（Wan 2.2）替换为 **RWKV 视频生成架构** 并重构**多卡推理服务层**的研发工程师  
> **目标硬件**：
> - **集群 A（CUDA）**：`4× NVIDIA RTX PRO 6000 Blackwell`（单卡 96GB GDDR7 ECC，SM120，CUDA 13）
> - **集群 B（ROCm）**：`4× AMD Instinct MI250`（暴露为 `8× 64GB GCD`，CDNA2，全精度 BF16 锁定）

---

## 1. 现状代码深度审计（接手必看）

在对现有代码逐文件审查后，当前管线的真实运行状态如下（注意区分「已落地能力」与「占位代码」）：

### 1.1 当前端到端链路（真实执行路径）

```mermaid
flowchart LR
    A["三轨输入<br/>ingestion/{manga,script,zero}_track.py"] --> B["Audio-First 锁帧<br/>storyboard.json"]
    B --> C["关键帧生成 (Python PyTorch)<br/>FLUX.1-Kontext 两阶段母板 / SDXL"]
    C --> D["C++ Engine 壳子 (仅做 PPM 透传)<br/>engine/cuda_backend.cpp"]
    D --> E["基础亮度/方差 QC<br/>qc_and_post/qc.py"]
    E --> F["视频生成 (待替换层)<br/>Wan 2.2 I2V-A14B / TI2V-5B 尾帧串联"]
    F --> G["3D LUT + 字幕 + FFmpeg 混流<br/>qc_and_post/lut_and_ffmpeg.py"]
    F --> H["RWKV 数据飞轮<br/>rwkv_datalake/manifest.jsonl"]
```

### 1.2 现有模块盘点与真实状态

| 模块路径 | 当前实现 | 真实状态 / 发现的问题 | 交接处理建议 |
| :--- | :--- | :--- | :--- |
| [schemas/storyboard.py](../schemas/storyboard.py)<br>[schemas/world_bible.py](../schemas/world_bible.py) | Pydantic v2 分镜与世界观契约 | **非常扎实**：Audio-First 时间轴、内容哈希缓存、`chain_from_prev` 镜头衔接字段均已完备 | **保留作为稳定契约**，仅扩展视频后端参数字段 |
| [ingestion/](../ingestion) | 漫画/剧本/零到一三轨编译器 + EdgeTTS | **已跑通**：输出标准 `storyboard.json` | **保留不动** |
| [workers/gpu_runtime.py](../workers/gpu_runtime.py) | 4卡多进程渲染（FLUX.1-Kontext + Wan 2.2） | **核心问题集中区**：① 关键帧与视频推理紧耦合在一个 1446 行脚本里；② L300–L466 硬编码了《铭晶纪年》特定餐车 Prompt；③ L1148 切 Final 阶段会 `del img_pipe` 释放后再重加载 Wan 2.2，浪费显存和十几秒加载时间；④ Wan 2.2 用尾帧像素串联（`_render_wan_chained_clip`），长镜头存在色彩漂移与动作断层 | **核心重构目标**：拆分 `KeyframeGenerator` 与 `VideoGeneratorBackend` 接口，接入 RWKV 视频后端 |
| [workers/model_loader.py](../workers/model_loader.py) | 加载 SDXL / FLUX.1-Kontext / Wan 2.2 | 仅支持 Diffusers 原生管线 | 新增 RWKV 视频管线加载器与统一 Backend 注册表 |
| [engine/](../engine) | C++20 Protobuf UDS + POSIX SHM 服务 | **强烈建议放弃“纯 C++ 推理”路线**（详见第 2 节）：① `cuda_backend.cpp` 根本没有跑任何 AI 模型，只读取 Python 刚写盘的 PPM → CUDA 跑了一个 `contrast_boost=0.0f` 的空转核 → 写回 SHM 和磁盘；② `rocm_backend.cpp` 是纯 `TODO` 空壳，连 SHM 都没实现 | **退役现有 C++ 推理壳子**，改为「Python 常驻多卡推理服务 + Triton/CUDA/HIP 自定义 WKV7 算子」 |
| [training/dataset_builder.py](../training/dataset_builder.py)<br>[training/train_wan22_lora.py](../training/train_wan22_lora.py) | 角色 LoRA / Wan 2.2 LoRA 训练与 `export_rwkv_datalake_manifest` | **已有良好起手式**：Flow Matching 训练循环 `(1-u)*lat + u*noise` 和 `rwkv_datalake/manifest.jsonl` 导出器已就绪；但缺少 3D-VAE 离线 Latent 预编码和 RWKV 蒸馏脚本 | 基于现有框架扩展 **3D-VAE Latent 缓存 + Wan2.2→RWKV-7 蒸馏训练器** |
| [qc_and_post/qc.py](../qc_and_post/qc.py)<br>[qc_and_post/lut_and_ffmpeg.py](../qc_and_post/lut_and_ffmpeg.py) | 帧质检 + 3D LUT + FFmpeg NVENC/x264 混流 | FFmpeg 混流很成熟；但 `qc.py` 目前只做均值亮度与方差检查，`VLMConsistencyHook` 还是空 Protocol | **保留 FFmpeg 后期**；补齐视频时序一致性与画质评测指标（用于验收 RWKV 替换效果） |

> **实测基线参考**（[flux_preview_report.json](../projects/chronolith/ep01/reports/flux_preview_report.json)）：在 `4× RTX PRO 6000 Blackwell (96GB)` 上，FLUX.1-Kontext 生成 5 个关键帧总耗时 `51.29s`，单卡峰值显存 `41.6 GB`（尚余 ~55 GB 显存可用）。

---

## 2. 为什么「单纯的 C++ 推理端」不是好选择？——推理端架构验证与推荐配置

### 2.1 现有 C++ 引擎的现实困境

审查 [cuda_backend.cpp](../engine/src/backends/cuda_backend.cpp) 与 [rocm_backend.cpp](../engine/src/backends/rocm_backend.cpp) 可见：
1. **研发与迭代成本极高**：RWKV 视频生成处于高速迭代期（扫描拓扑 Bi-WKV / 3D-Scan、State Passing 机制、3D Causal VAE Tiling、UMT5/Qwen 文本编码、Flow Matching 采样器、LoRA/Control 条件注入都在快速演进）。如果用纯 C++ 重写整个模型图与调度，每改一层网络结构就要重改大量 C++ 胶水与内存管理代码。
2. **双硬件后端维护灾难**：项目需要同时跑在 **NVIDIA Blackwell SM120（CUDA 13）** 和 **AMD MI250 CDNA2（ROCm/HIP）** 上。纯 C++ 意味着要手工维护两套 GEMM/Conv3D/GroupNorm/Attention/WKV 算子与两套显存池（实际上当前 `rocm_backend.cpp` 已经因为维护成本停留在 `TODO` 状态）。
3. **无意义的跨进程拷贝损耗**：当前链路是 `Python 生成图像 → 写 PPM 磁盘 → Protobuf UDS → C++ 读盘拷 GPU → 拷回 CPU → 写 /dev/shm → Python 读 SHM`，纯属负优化。

### 2.2 四种推理端架构方案对比

| 方案 | 开发/迭代速度 | 推理性能（吞吐/延迟） | CUDA + ROCm 双端兼容 | RWKV-7 算子支持度 | 综合推荐度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. 纯 C++20 推理引擎（现状方向）** | 极慢 | 理论高，但难调优到接近 cuBLAS/CK | 极差（维护两套底层） | 需手写全套 CUDA+HIP | ❌ **不推荐** |
| **B. Python 常驻服务 + PyTorch 2.x (`torch.compile`) + 自定义 Triton/CUDA/HIP WKV7 内核** | **极快** | **90%–98% 理论极限**（核心算子全在 GPU 内核，Python 仅做轻量控制流） | **极佳**（一套 PyTorch + Triton/FLA 覆盖 SM120 与 MI250） | **原生最佳**（直接复用 `fla` / `WindBackstepping` 内核） | ✅ **强烈推荐（主干方案）** |
| **C. Triton Inference Server / TorchServe + TensorRT-Engine** | 中（需先冻结图） | 最高（静态图 FP8/BF16 融合） | 中（TRT 仅 CUDA，ROCm 需另做 MIGraphX） | 自定义 Plugin 维护成本较高 | 🟡 **仅适合模型彻底定型后的二期极致优化** |
| **D. 借壳 llama.cpp / rwkv.cpp** | 中 | 适合 1D 文本，不适合 3D-VAE + 4D/5D 视频张量 | 好 | 仅限文本/简单多模态 | ❌ **不适合视频扩散/流匹配** |

### 2.3 推荐推理端架构：分层解耦的「Python 常驻池 + 高性能内核下沉」

> **核心原则**：**控制面、模型编排、采样循环、VAE/TextEncoder 用 Python + PyTorch；只把最耗时的 RWKV-7 核心算子（WKV7）下沉到 Triton / CUDA-HIP 内核。**

```mermaid
flowchart TB
    subgraph Control["编排与调度层 (Python)"]
        API["FastAPI / ZeroMQ / UDS 作业网关"]
        Sched["DAG & Model-Affinity 调度器<br/>(保留现有 storyboard.json & content_hash 缓存)"]
    end

    subgraph Runtime["常驻多卡推理 Worker 池 (1 GPU/GCD = 1 常驻进程, 零重载)"]
        W0["Worker Group A: Keyframe Pool<br/>FLUX.1-Kontext (常驻 BF16)"]
        W1["Worker Group B: Video Pool<br/>VideoGeneratorBackend (Wan2.2 / RWKV-7 可热切)"]
        W2["共享内存/GPU IPC 传递 Latent/Frame<br/>(可选 PyTorch CUDA IPC / 内存队列，取消 PPM 写盘)"]
    end

    subgraph Kernel["算子加速层 (热点下沉)"]
        K1["RWKV-7 WKV7 Custom Kernel<br/>Triton (FLA) 优先，NVIDIA 可选 CUDA WindBackstepping"]
        K2["torch.compile(mode='reduce-overhead') + CUDA Graphs"]
        K3["3D Causal VAE Tiled Decode (FP32/BF16)"]
    end

    Control --> Runtime --> Kernel
```

### 2.4 双硬件集群推理配置清单（开箱可用）

#### 集群 A：4× NVIDIA RTX PRO 6000 Blackwell（96GB GDDR7 ECC / 卡，总显存 384GB）
- **软件栈**：PyTorch ≥ 2.7 (CUDA 12.8/13.0, sm_120 支持) + `flash-linear-attention (fla)` / `triton` ≥ 3.2 + `diffusers` + `imageio-ffmpeg`（启用 `h264_nvenc`）。
- **精度策略**：
  - RWKV-7 Backbone：**BF16**（WKV7 状态递推内部累加器强制 **FP32**，防止长序列 State 数值漂移/溢出）；线性层（Linear/FFN）验证稳定后可开启 **FP8 (TensorCore)** 提速 1.4×–1.7×。
  - 3D Causal VAE：强制 **FP32**（或高精度 BF16 + FP32 GroupNorm），避免色彩带状伪影（banding）。
- **显存与拓扑策略（消灭模型反复卸载！）**：
  - 单卡 96GB 完全足够常驻：方案① **4 卡全部同时常驻 FLUX.1-Kontext (~34GB) + RWKV-Video (~16–28GB)**，零重载，4 卡做 Shot 级数据并行；或方案② **1 卡常驻 Kontext + 3 卡常驻 RWKV-Video** 形成异步生产-消费流水线。
- **通信配置**：复用 `scripts/run_gpu_e2e.py` 已验证的 `NCCL_IB_DISABLE=1`（无 IB 时），PCIe P2P 异常时自动回退 `NCCL_P2P_DISABLE=1`。

#### 集群 B：4× AMD Instinct MI250（8× 64GB GCD，总显存 512GB）
- **软件栈**：ROCm ≥ 6.2/6.3 + PyTorch ROCm + **Triton ROCm**（`fla` 的 Triton WKV7 内核可直接编译到 CDNA2 GFX90A，无需重写 HIP C++！）。
- **精度策略**：
  - **严格全精度 BF16 锁定**（WKV7 内部状态 **FP32**）。MI250 无原生 FP8 TensorCore，且 FP16 极易 NaN，**继续保持当前架构中的 BF16 锁定策略**。
- **显存与拓扑策略**：
  - 单 GCD 64GB 显存充裕但略小于 96GB，最适合 **异构常驻流水线**：`GCD 0–1`（2 逻辑卡）常驻 FLUX.1-Kontext + 文本编码器，`GCD 2–7`（6 逻辑卡）常驻 RWKV-Video + 3D-VAE，按镜头流式接力，彻底避免 64GB 单卡来回卸载模型。
- **环境变量**：`HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7`，`PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`，必要时设置 `RCCL_P2P_DISABLE` 按拓扑验证。

---

## 3. RWKV 模块替换现有视频生成的验证方案与技术路线

### 3.1 为什么 RWKV 特别适合替换 Wan 2.2？

当前 `gpu_runtime.py` 使用 Wan 2.2 的两大核心痛点，恰好是 RWKV-7 的原生优势：
1. **3D Full Attention 复杂度爆炸**：Wan 2.2 在 1280×720 × 81 帧时时空 Token 数高达数万，Attention 计算量与显存呈 $O((T\cdot H\cdot W)^2)$ 增长，被迫将长镜头截断成 49 帧再拼接。RWKV-7 为 **$O(T\cdot H\cdot W)$ 线性复杂度**，帧数翻倍显存几乎不变。
2. **多段串联漂移问题**：目前 `_render_wan_chained_clip` 只能取前段最后一帧 RGB 像素重新送入 I2V，导致动作惯性断裂、背景逐渐漂移。**RWKV-7 可以直接把上一段的时间维 Hidden State（固定常数大小）传给下一段（State Passing）**，天然支持单镜头 10 秒–30 秒以上流式连贯生成！

### 3.2 边界原则：什么必须保留，什么需要替换

- **绝对保留（不要重复造轮子）**：
  1. **关键帧层（FLUX.1-Kontext 两阶段母板）**：先由 Kontext 锁死角色五官、服装和场景构图，再把首帧交给 RWKV 视频模型做 **I2V（Image-to-Video）**。这样 RWKV 不需要独自扛起全部高分辨率静态美术细节，收敛速度快 5×–10×。
  2. **3D Causal VAE（直接复用 Wan 2.2 VAE）**：千万不要第一期从零训练 3D-VAE！直接复用 `AutoencoderKLWan`（4× 时间压缩 + 8×8 空间压缩，16 通道潜空间，且已在 `train_wan22_lora.py` 中写好归一化参数 `latents_mean` / `latents_std`）。
  3. **文本编码器（复用 UMT5 或切换 Qwen/CLIP）**：前期复用 UMT5 可直接做 Wan 2.2 → RWKV 逐层蒸馏对齐。
- **唯一替换的核心**：**3D Video Diffusion/Flow-Matching Backbone（将 `WanTransformer3DModel` 替换为 `RWKV7VideoBackbone`）**。

### 3.3 推荐分阶段落地路线（先验证、再替换、最后极致化）

#### Phase 0：解耦架构与基线冻结（第 1 周）
1. 在 `workers/` 下新增抽象基类 `workers/video_backends/base.py`：
   ```python
   class VideoGeneratorBackend(Protocol):
       name: str
       native_fps: int
       def load(self, device: torch.device, dtype: torch.dtype, **cfg) -> None: ...
       def generate_clip(
           self,
           start_image: Image.Image,
           prompt: str,
           negative_prompt: str,
           width: int,
           height: int,
           num_frames: int,
           steps: int,
           guidance_scale: float,
           seed: int,
           prev_state: Optional[Any] = None,   # 关键：为 RWKV State Passing 预留！
       ) -> tuple[np.ndarray, Optional[Any]]: ...  # 返回 (frames_uint8, next_state)
   ```
2. 将 `gpu_runtime.py` 中现有的 Wan 2.2 逻辑迁入 `workers/video_backends/wan22_backend.py`，验证端到端输出与原版 100% 一致。
3. 跑通一批标准测试集（例如《铭晶纪年》5 个固定分镜 + 2 个长镜头 10s 测试），保存 **Wan 2.2 基线成片、显存、耗时、客观指标**，作为后续 RWKV 替换的唯一验收标尺。
4. 清理 `gpu_runtime.py` 中写死的餐车 Prompt（迁回 `WorldBible` 配置）并停用无意义的 C++ PPM 透传步骤。

#### Phase 1：最小可行验证（PoC）—— Wan 2.2 → RWKV-7 渐进式混合替换（第 2–4 周）
**强烈建议不要一上来就从零随机初始化训练纯 RWKV 视频大模型（数据量与算力门槛太高）！**  
最佳实践是采用 **Attention-to-RWKV 外科手术替换 + 蒸馏（参考 RADL / Diffusion-RWKV / Hybrid-RWKV 路线）**：
1. **结构设计（Space-Time Factored / Bi-WKV7 Block）**：
   - 保留 Wan 2.2 预训练的 **Patchify / AdaLN / Cross-Attention（文本注入）/ FFN** 权重；
   - 将每个 DiT Block 中的 **3D Self-Attention** 替换为 **RWKV-7 TimeMix 模块**：
     - **空间维度（H×W）**：采用 **双向或多向扫描 Bi-WKV7**（正向 + 反向扫，保证 2D 空间感受野各向同性，避免单向扫描带来的左上→右下方向性撕裂）；
     - **时间维度（T）**：采用 **因果/双向 WKV7**（若要支持流式长视频 State Passing，推荐时间维采用 **Chunk-wise Causal WKV7** 或「关键帧前缀 + 因果时间 WKV7」）；
     - **混合保底选项（Hybrid 3:1）**：若全层替换初期细节下降，可先做 **3 层 RWKV-7 + 1 层局部窗口/Full Attention** 的混合架构（显存与速度已经大降，画质几乎无损），验证达标后再推进 100% 去 Attention。
2. **三步训练验证法**（充分利用 4× PRO 6000 与 8× MI250）：
   - **Step 1（离线 Latent 预编码）**：基于 `training/dataset_builder.py` 的 `export_rwkv_datalake_manifest`，编写 `training/encode_latents.py`，用冻结的 `AutoencoderKLWan` + `UMT5` 预先将视频编码为 `(latent_z, first_frame_z, text_emb)` 存盘（WebDataset / safetensors），彻底消除训练期 VAE/T5 显存与 I/O 瓶颈。
   - **Step 2（Layer-wise Attention 蒸馏对齐）**：冻结教师 Wan 2.2，对替换后的 RWKV-7 层施加隐藏状态对齐损失：
     $$\mathcal{L}_{\text{align}} = \sum_{l} \left( \|\mathbf{h}_l^{\text{RWKV}} - \mathbf{h}_l^{\text{Attn}}\|_2^2 + \lambda (1 - \cos(\mathbf{h}_l^{\text{RWKV}}, \mathbf{h}_l^{\text{Attn}})) \right)$$
     这一步在 4× PRO 6000 或 8× MI250 上仅需少量步数就能把 RWKV 层快速拉到教师模型的特征流形上。
   - **Step 3（端到端 Flow Matching + Velocity 蒸馏微调）**：沿用 `train_wan22_lora.py` 的 Rectified Flow 框架（`noisy = (1-u)*x + u*eps`, `target = eps - x`），叠加教师速度场蒸馏，先在 `480p / 33–49 帧` 收敛，再微调到 `720p / 81–161 帧`。

#### Phase 2：释放 RWKV 长镜头核心优势 —— State Passing 流式生成（第 5–6 周）
1. 在 `RWKV7VideoBackbone` 中显式返回时间维的 `wkv_state`（shape 仅与 `(layers, heads, head_dim, head_dim)` 相关，与视频时长完全无关，约几十 MB）。
2. 在 `workers/video_backends/rwkv_backend.py` 实现真正的 **Latent + State 跨段流式衔接**：
   - 首段输入首帧条件 + 初始零状态 → 输出 Clip 1 + `state_1`；
   - 后续段输入 `state_{k-1}`（取代原来的像素尾帧重编码）→ 无缝续写 Clip 2, 3, ...；
   - 对比测试单镜头 12 秒（192–288 帧）下，**RWKV State Passing vs Wan 2.2 像素串联** 的色彩漂移（Delta-E）、人脸/主体一致性（DINOv2/CLIP）与显存占用曲线。

#### Phase 3：推理极致优化与生产化（第 7–8 周）
- 在 `rwkv_backend.py` 中接入 `torch.compile` + CUDA Graph（固定分辨率档位：`832×480`、`1280×704`、`1280×720`）+ 步数蒸馏（如 20–24 步压到 8–12 步）。
- 将多卡常驻 Worker 封装为轻量常驻服务（FastAPI / UDS / ZeroMQ），供上层 `cinema-pipeline` 与 Web/CLI 统一调用。
- **可选**：仅当模型结构彻底冻结且需要极限并发时，再对 CUDA 端导出 TensorRT（WKV7 写 TRT Plugin），ROCm 端保持 PyTorch + Triton + Inductor。

---

## 4. 关键风险点与避坑指南（接手人重点关注）

1. **WKV7 状态精度陷阱（必踩大坑）**：
   - 在 BF16 模式下，如果 WKV7 递推状态 $S_t$ 也用 BF16 存储，长视频（>100 帧）极易出现梯度消失或画面发灰/崩坏。**必须保证状态累加器 $S_t$ 在 Kernel 内部严格使用 FP32**，仅输入输出张量为 BF16。
2. **2D 空间扫描方向性伪影**：
   - 纯单向光栅扫描（Raster Scan）会导致图像右下角比左上角更清晰或出现条纹感。空间维务必使用 **双向（Forward + Backward）或四向/交错扫描（Zigzag / 4-way Scan）**，每层交替扫描方向。
3. **3D-VAE 边界闪烁**：
   - 即使 Backbone 做了 State Passing，如果 3D Causal VAE 解码是逐段独立 Decode 的，段与段交界处仍会闪一下。**VAE 解码也必须使用 Causal Cache（跨段保留最后 1–2 个 latent frame 的特征缓存）**。
4. **评测不能只看肉眼或现有 `qc.py`**：
   - 现有 `qc_and_post/qc.py` 只看亮度和方差，无法评估视频质量。接手第一周就必须接入自动化评测脚本，固定跟踪以下 5 项指标：

| 评测维度 | 指标 / 工具 | 替换验收目标（对比 Wan 2.2 基线） |
| :--- | :--- | :--- |
| **时序平滑与防闪烁** | VBench Temporal Flickering / Warping Error | ≥ Wan 2.2 基线（长镜头 10s+ 显著优于尾帧串联） |
| **主体与风格一致性** | DINOv2 / CLIP-I 首帧-尾帧余弦相似度 | 长镜头漂移幅度降低 ≥ 30% |
| **文本/动作跟随度** | CLIP-T / VBench Motion Smoothness & Dynamic Degree | 达到 Wan 2.2 基线的 95%+，无“静态PPT化” |
| **推理效率（核心收益）** | 49 帧 / 81 帧 / 161 帧 耗时（sec）与峰值显存（GB） | 81+ 帧吞吐明显反超 Wan 2.2，峰值显存呈近线性/常数增长 |
| **双集群可用性** | 4× PRO 6000 (CUDA) & 8× MI250 GCD (ROCm BF16) | 同一份推理代码双集群 0 报错跑通全链路成片 |

---

## 5. 接手人首周行动清单（Day 1–Day 5 Checklist）

- [ ] **Day 1 — 环境与基线复现**：在本地运行 `.venv/bin/python -m unittest discover -s tests -v` 熟悉契约；在 4× PRO 6000 上跑通一次 `scripts/run_gpu_e2e.py` 并固化 Wan 2.2 基线成片与耗时显存报告。
- [ ] **Day 2 — 推理层解耦与清理**：新增 `workers/video_backends/{base.py, wan22_backend.py, rwkv_backend.py}`，解耦 `gpu_runtime.py` 中写死的 Wan 2.2 与硬编码 Prompt；去掉每轮 `del img_pipe` 和无意义的 C++ PPM 透传调用。
- [ ] **Day 3 — Kernel 双端连通性验证**：在 PRO 6000（CUDA）和 MI250（ROCm）上安装并压测 Triton / `fla` 的 **WKV7 Kernel**（验证 BF16 输入 + FP32 State 前向/反向数值误差 < `1e-3` 及吞吐）。
- [ ] **Day 4 — 3D-VAE Latent 数据管道**：基于 `export_rwkv_datalake_manifest` 编写离线 Latent 预编码脚本 `training/encode_latents.py`，产出首批训练/验证集。
- [ ] **Day 5 — 跑通最小 RWKV-7 替换 Demo**：搭建 1 层 / 4 层 Attention→Bi-WKV7 替换原型，跑通 Layer-wise 蒸馏前向与反向，确认显存、吞吐、Loss 收敛曲线正常后进入全量替换迭代。
