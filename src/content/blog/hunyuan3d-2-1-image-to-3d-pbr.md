---
title: "Hunyuan3D 2.1 全流程深度解析：全开源的图生 3D + PBR 纹理生成系统"
description: "从单张 2D 图片到带 albedo / metallic / roughness 物理材质的 3D 网格：本文沿源码逐步拆解 Hunyuan3D 2.1 的 Shape（Flow Matching MM-DiT + ShapeVAE）与 Paint（UNet2p5D 多视图 PBR 扩散）两阶段推理数据流，以及 ShapeVAE、DiT、Paint 三段训练流程、损失设计与训练数据渲染策略。"
pubDate: 2026-07-01
tags: ["Hunyuan3D", "3D 生成", "PBR", "Flow Matching", "DiT", "多视图扩散", "AIGC"]
---

> **一句话**：输入一张图，输出带物理材质（albedo / metallic / roughness）的 3D 网格；全部权重、训练代码开源。
>
> 本文先给出整体定位与架构，再沿源码把 **Shape 生成**与 **Paint 纹理**两个阶段的完整数据流逐步走一遍（每一步都标注了对应文件与张量形状），最后拆解 ShapeVAE → DiT → Paint 三段训练流程、损失设计与训练数据的渲染策略。
>
> 项目：*Hunyuan3D 2.1*（腾讯混元，2025-06）。代码：[Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)，技术报告：[arXiv:2506.15442](https://arxiv.org/pdf/2506.15442)。

## 一、定位与两大创新

> **基础知识**
>
> 3D 网格（Mesh）由顶点、边、面构成表面几何；要让模型「看起来像真的」，还需要纹理贴图。传统方法用 RGB 贴图（颜色里已经把光照「烤」进去），换个光照就失真；**PBR（Physically Based Rendering，基于物理的渲染）** 则把材质拆解为 albedo（反照率 / 基色）、metallic（金属度）、roughness（粗糙度）等物理通道，由渲染引擎按光照实时计算反射，效果更真实、也更易复用。

Hunyuan3D 2.1 是「生成几何 + 生成纹理」两阶段解耦的 3D 资产生成系统，相较 2.0 版本的核心突破有两点：

| 创新点       | 说明                                                                                            |
| ------------ | ----------------------------------------------------------------------------------------------- |
| **全开源**   | 权重 + 训练代码（Shape VAE、DiT、Paint UNet）全部释放，可直接微调                               |
| **PBR 纹理** | 用 albedo + metallic/roughness 双材质扩散替代纯 RGB 纹理，支持金属反射、次表面散射等真实光照效果 |

性能上，Shape 模型（ULIP / Uni3D 指标）与 Paint 模型（CLIP-FiD / CMMD / LPIPS 指标）均超过 TripoSG、Trellis、Step1X-3D、Hunyuan3D-2.0 等基线。

## 二、总体架构：两阶段流水线

> **基础知识**
>
> 图生 3D 主流有两条路线：① **端到端**——一个模型直接输出带纹理的 3D 表示（如 TripoSR），耦合紧、难微调；② **两阶段解耦**——先生成几何、再生成纹理，每段可独立优化与替换。Hunyuan3D 属于后者，中间的「无纹理 mesh」是天然接口。

```text
图像 → [Shape: Hunyuan3DDiT + VAE] → 无纹理 Mesh → [Paint: UNet2p5D 多视图扩散] → 带 PBR 纹理 Mesh
```

展开到模块级别：

```mermaid
flowchart LR
    subgraph Shape["Shape 阶段: 3D 几何生成"]
        A[输入图像] --> A1[ImageProcessor<br/>去背景/居中/归一化]
        A1 --> A2[DualImageEncoder<br/>DINOv2 + CLIP 双路编码]
        A2 --> A3[Hunyuan3DDiT<br/>MM-DiT Flow Matching 去噪]
        A3 --> A4[ShapeVAE Decoder<br/>latent → occupancy → Marching Cubes]
        A4 --> A5[Post-processors<br/>减面/去碎片/修退化面]
        A5 --> M[无纹理 Mesh]
    end

    subgraph Paint["Paint 阶段: PBR 纹理生成"]
        M --> B1[Mesh 预处理<br/>remesh + UV 展开]
        I2[参考图像] --> B4
        B1 --> B2[View Selection<br/>贪心选择最佳视角]
        B2 --> B3[Rasterizer<br/>渲染法线图 + 位置图]
        B3 --> B4[UNet2p5DConditionModel<br/>多视图 PBR 扩散]
        B4 --> B5[RealESRGAN<br/>4x 超分增强]
        B5 --> B6[Back-Projection<br/>纹理反投影 + 多视图融合]
        B6 --> B7[Inpaint<br/>填补空洞]
        B7 --> O[带纹理 Mesh<br/>albedo + metallic + roughness]
    end

    style Shape fill:#e3f2fd
    style Paint fill:#fff3e0
```

两阶段**完全解耦**，唯一联系是 Paint 阶段接收 Shape 阶段产出的 `mesh_untextured` 作为输入，因此两段可以独立替换、独立训练。

| 维度     | Shape 阶段                           | Paint 阶段                             |
| -------- | ------------------------------------ | -------------------------------------- |
| 核心模型 | Hunyuan3DDiT（Flow Matching，3.3B）  | UNet2p5DConditionModel（Diffusion，2B）|
| 基座架构 | MM-DiT 双流（16 层）+ 单流（32 层）  | SD 2.1 UNet 改造                       |
| 输入     | 单张 2D 图片                         | 无纹理 mesh + 参考图 + 几何条件        |
| 输出     | 3D mesh（顶点 + 面）                 | PBR 贴图（4096×4096）                  |
| 生成空间 | VAE latent `[3072, 64]`              | 多视图图像空间 `[N, 512, 512]`         |
| 条件信号 | DINOv2 + CLIP 双路特征               | 法线图 + 位置图 + 参考图 + DINOv2      |
| 采样步数 | Flow Matching Euler，50 步           | UniPC，15 步                           |
| CFG      | 标准双路                             | 三路（uncond / ref / full）+ 视角权重  |
| 显存占用 | 10GB                                 | 21GB（两者合计约 29GB）                |

## 三、Shape 阶段：图生几何

> **基础知识**
>
> - **Flow Matching（流匹配）**：学习一个「时间相关速度场」，把噪声分布沿直线路径连续搬运到数据分布，无需 DDPM 的多步方差调度。
> - **DiT（Diffusion Transformer）**：用 Transformer 替代 UNet 做去噪主干；MM-DiT 让「噪声 token」与「条件 token」双流并行、再交叉融合。
> - **VAE**：将高维 3D 表示压缩为低维 latent，解码时用 occupancy（占用概率）隐式场 + Marching Cubes 提取表面。
> - **DINOv2 / CLIP**：两类视觉编码器，前者擅长细粒度形变与结构，后者擅长语义对齐，双路拼接可以互补。

**入口**：`Hunyuan3DDiTFlowMatchingPipeline.__call__()`（`hy3dshape/hy3dshape/pipelines.py:692`）

### 3.1 Step 0：模型加载

`from_pretrained('tencent/Hunyuan3D-2.1')` 从 HuggingFace 加载以下组件：

```python
# hy3dshape/hy3dshape/pipelines.py:136-188
model = instantiate_from_config(config['model'])                      # Hunyuan3DDiT - 扩散 Transformer
vae = instantiate_from_config(config['vae'])                          # ShapeVAE - latent↔mesh 编解码
conditioner = instantiate_from_config(config['conditioner'])          # DualImageEncoder - 图像编码
image_processor = instantiate_from_config(config['image_processor'])  # ImageProcessorV2 - 预处理
scheduler = instantiate_from_config(config['scheduler'])              # FlowMatchEulerDiscreteScheduler
```

### 3.2 Step 1：图像预处理

**文件**：`hy3dshape/hy3dshape/preprocessors.py:30-116`

```python
class ImageProcessorV2:
    def __init__(self, size=512, border_ratio=None):
        self.size = size                  # 输出分辨率: 512x512
        self.border_ratio = border_ratio  # 边界留白比例: 0.15

    def __call__(self, image, border_ratio=0.15, to_tensor=True):
        image, mask = self.load_image(image, border_ratio, to_tensor)
        # ...
```

处理流程：

1. **去背景 + 居中**（`recenter`）：找物体包围盒 → scale 并居中到方形 canvas → 白色背景填充
2. **Resize**：到 512×512
3. **归一化**：`[0, 255]` → `[-1, 1]`

```mermaid
flowchart TD
    subgraph Preprocess["ImageProcessorV2"]
        direction LR
        I["原始图片<br/>任意 H×W"] -->|"recenter()"| B["方形画布<br/>抠出前景,居中<br/>白色背景填充"]
        B -->|"resize(512,512)"| R["512×512 RGBA"]
        R -->|"归一化"| T["Tensor<br/>[1, 3, 512, 512]<br/>range[-1, 1]"]
    end
```

### 3.3 Step 2：条件编码

**文件**：`hy3dshape/hy3dshape/models/conditioner.py:216-238`

```python
class DualImageEncoder(nn.Module):
    def __init__(self, main_image_encoder, additional_image_encoder):
        self.main_image_encoder = build_image_encoder(main_image_encoder)              # DINOv2
        self.additional_image_encoder = build_image_encoder(additional_image_encoder)  # CLIP

    def forward(self, image, mask=None):
        return {
            'main': self.main_image_encoder(image),             # DINOv2 特征
            'additional': self.additional_image_encoder(image)  # CLIP 特征
        }
```

- **DINOv2 编码器**（`conditioner.py:129-133`）：`Dinov2Model`，ViT-g/14，image_size=224，patch=14 → 256 patches + 1 CLS，输出 `[B, 257, 1536]`，作为**主条件**；归一化 mean/std 为 `[0.485, 0.456, 0.406] / [0.229, 0.224, 0.225]`。
- **CLIP 编码器**（`conditioner.py:122-126`）：`CLIPVisionModelWithProjection`，ViT-L/14，输出 `[B, 257, 1024]`，作为**辅助条件**；归一化 mean/std 为 `[0.481, 0.458, 0.408] / [0.269, 0.261, 0.276]`。
- **CFG 准备**（`pipelines.py:423-453`）：当 `guidance_scale > 0` 时，额外生成全零的 unconditional embedding，与 conditional embedding 拼接，用于双路 CFG。

```mermaid
flowchart LR
    subgraph Encode["DualImageEncoder"]
        I["[1, 3, 512, 512]"] --> DM["DINOv2<br/>ViT-g/14<br/>patch=14, cls=1"]
        I --> CM["CLIP<br/>ViT-L/14<br/>with projection"]
        DM --> DM_["DINO 特征<br/>[1, 257, 1536]<br/>(256 patches + CLS)"]
        CM --> CM_["CLIP 特征<br/>[1, 257, 1024]<br/>(256 patches + CLS)"]
    end

    subgraph CFG["CFG 拼接"]
        direction TB
        COND["conditional<br/>{main, additional}"]
        UNCOND["unconditional<br/>{全零向量}"]
        COND --> CAT["torch.cat"]
        UNCOND --> CAT
        CAT --> C2["[2, 257, 1536] + [2, 257, 1024]"]
    end

    DM_ --> CFG
    CM_ --> CFG
```

### 3.4 Step 3：Flow Matching 去噪采样

**文件**：`hy3dshape/hy3dshape/pipelines.py:746-772`

```python
# 初始化噪声 latent
latents = self.prepare_latents(batch_size, dtype, device, generator)
# shape: [1, 3072, 64]  (B, num_latents, embed_dim)

# Flow Matching 采样循环
sigmas = np.linspace(0, 1, num_inference_steps)  # [0, 1/50, 2/50, ..., 49/50]

for t in timesteps:
    # CFG 扩展
    latent_model_input = torch.cat([latents] * 2)  # [2, 3072, 64]

    # 预测速度场 v = d(x_t)/dt
    timestep = t.expand(latent_model_input.shape[0]).to(latents.dtype)
    timestep = timestep / self.scheduler.config.num_train_timesteps  # 归一化到 [0,1]
    noise_pred = self.model(latent_model_input, timestep, cond, guidance=guidance)

    # CFG 去偏
    noise_pred_cond, noise_pred_uncond = noise_pred.chunk(2)
    noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_cond - noise_pred_uncond)

    # Euler 步: x_{t-1} = x_t - v * dt
    outputs = self.scheduler.step(noise_pred, t, latents)
    latents = outputs.prev_sample
```

去噪目标是**速度场 $v$**（Flow Matching），而非传统 DDPM 的噪声 $\epsilon$。沿线性路径插值：

$$
x_t = t\,x_1 + (1-t)\,x_0,\qquad v = x_1 - x_0
$$

推理时从 $x_0 \sim \mathcal{N}(0, I)$ 出发，用 Euler 积分 50 步推进到 $x_1$。每一步的 CFG 为标准双路形式：

$$
\hat v = v_{\text{uncond}} + g\,\big(v_{\text{cond}} - v_{\text{uncond}}\big)
$$

#### 3.4.1 Hunyuan3DDiT 核心架构

**文件**：`hy3dshape/hy3dshape/models/denoisers/hunyuan3ddit.py:284-404`

```python
class Hunyuan3DDiT(nn.Module):
    def __init__(self, in_channels=64, context_in_dim=1536,
                 hidden_size=1024, num_heads=16,
                 depth=16, depth_single_blocks=32):
        # 输入投影
        self.latent_in = nn.Linear(64, 1024)     # latent → hidden
        self.time_in = MLPEmbedder(256, 1024)    # timestep → hidden
        self.cond_in = nn.Linear(1536, 1024)     # condition → hidden

        # 双流 Transformer 块 (MM-DiT)
        self.double_blocks = nn.ModuleList([
            DoubleStreamBlock(1024, 16, mlp_ratio=4.0) for _ in range(16)
        ])
        # 单流 Transformer 块
        self.single_blocks = nn.ModuleList([
            SingleStreamBlock(1024, 16, mlp_ratio=4.0) for _ in range(32)
        ])

        self.final_layer = LastLayer(1024, 1, 64)

    def forward(self, x, t, contexts, **kwargs):
        cond = contexts['main']         # [B, 257, 1536]
        latent = self.latent_in(x)      # [B, 3072, 1024]
        vec = self.time_in(timestep_embedding(t, 256))
        cond = self.cond_in(cond)       # [B, 257, 1024]

        # 16 层双流 block: latent 和 cond 各自独立处理 + 交叉 attention
        for block in self.double_blocks:
            latent, cond = block(img=latent, txt=cond, vec=vec, pe=None)

        # 拼接后进入 32 层单流 block
        latent = torch.cat((cond, latent), 1)  # [B, 257+3072, 1024]
        for block in self.single_blocks:
            latent = block(latent, vec=vec, pe=None)

        # 只取 latent 部分
        latent = latent[:, cond.shape[1]:, ...]  # [B, 3072, 1024]
        latent = self.final_layer(latent, vec)   # [B, 3072, 64]
        return latent
```

要点：

- `latent_in: Linear(64 → 1024)` 做 latent 投影；timestep 经正弦编码 + `MLPEmbedder` 得到全局调制向量 `vec`；
- **16 层 DoubleStreamBlock**：img / cond 双流各自做 Self-Attn + MLP（由 `vec` 调制），再通过 Joint QKV Attention 交叉融合；
- **32 层 SingleStreamBlock**：拼接后统一做自注意力（QKV 与 MLP 并行，含 MoE FFN）；
- `final_layer: AdaNorm + Linear(1024 → 64)`，只取 latent 部分输出速度预测。

```mermaid
flowchart TD
    subgraph DiT["Hunyuan3DDiT 内部结构"]
        direction TB

        X["noisy latent<br/>[B, 3072, 64]"] --> LI["latent_in<br/>Linear(64→1024)"]
        LI --> L_H["[B, 3072, 1024]"]

        T["timestep<br/>[B]"] --> TE["timestep_embedding<br/>sinusoidal → [B,256]"]
        TE --> TI["MLPEmbedder<br/>Linear+SiLU+Linear"]
        TI --> VEC["vec<br/>[B, 1024]"]

        C["cond (DINO 特征)<br/>[B, 257, 1536]"] --> CI["cond_in<br/>Linear(1536→1024)"]
        CI --> C_H["[B, 257, 1024]"]

        subgraph DB["DoubleStreamBlock × 16 (MM-DiT)"]
            direction LR
            D1["img 流: Self-Attn + MLP<br/>(Modulation 注入)"] --> D2["txt 流: Self-Attn + MLP<br/>(Modulation 注入)"] --> D3["Joint QKV Attention<br/>(latent ↔ cond 交叉)"]
        end

        L_H --> DB
        C_H --> DB
        VEC --> DB

        DB --> CAT["torch.cat(cond, latent)<br/>[B, 3329, 1024]"]

        subgraph SB["SingleStreamBlock × 32"]
            S1["Parallel Linear:<br/>QKV + MLP 并行"] --> S2["Scaled Dot-Product Attn<br/>+ GELU FFN"] --> S3["gate residual"]
        end

        CAT --> SB
        SB --> SPLIT["slice latent part<br/>[B, 3072, 1024]"]
        SPLIT --> FL["LastLayer<br/>AdaNorm + Linear(1024→64)"]
        FL --> OUT["velocity prediction<br/>[B, 3072, 64]"]
    end
```

#### 3.4.2 完整采样流程

```mermaid
flowchart TD
    subgraph FM["Flow Matching 采样循环 (50 steps)"]
        direction TB
        N["初始噪声<br/>[1, 3072, 64]<br/>std=1.0"] --> L1
        subgraph LOOP["每个 timestep t"]
            direction TB
            L1["latent_model_input = cat([x_t]*2)<br/>[2, 3072, 64]"] --> D["Hunyuan3DDiT.forward()"]
            D --> V["velocity pred<br/>[2, 3072, 64]"]
            V --> CFGN["CFG: v = uncond + g*(cond - uncond)<br/>[1, 3072, 64]"]
            CFGN --> EULER["Euler: x_{t-1} = x_t - v*dt<br/>[1, 3072, 64]"]
        end
        EULER -->|"t=0 → t=49, 循环 50 次"| L1
        EULER --> FINAL["去噪 latent<br/>[1, 3072, 64]"]
    end
```

### 3.5 Step 4：VAE 解码 → Mesh

**文件**：`hy3dshape/hy3dshape/pipelines.py:658-687`

```python
def _export(self, latents, output_type='trimesh', box_v=1.01, mc_level=0.0,
            num_chunks=8000, octree_resolution=384, mc_algo='mc'):
    # 1. Scale 还原
    latents = 1. / self.vae.scale_factor * latents

    # 2. VAE forward: latent → decoder features
    latents = self.vae(latents)

    # 3. latents → mesh
    outputs = self.vae.latents2mesh(
        latents, bounds=box_v, mc_level=mc_level,
        num_chunks=num_chunks, octree_resolution=octree_resolution
    )
```

#### 3.5.1 ShapeVAE 结构

**文件**：`hy3dshape/hy3dshape/models/autoencoders/model.py:238-322`

```python
class ShapeVAE(VectsetVAE):
    def __init__(self, num_latents=3072, embed_dim=64, width=1024, heads=16,
                 num_decoder_layers=24, pc_size=5120):
        # KL 投影
        self.pre_kl = nn.Linear(width, embed_dim * 2)   # 1024 → 128 (mean+logvar)
        self.post_kl = nn.Linear(embed_dim, width)      # 64 → 1024

        # Decoder Transformer
        self.transformer = Transformer(n_ctx=num_latents, width=width,
                                       layers=num_decoder_layers, heads=heads)

        # Occupancy 解码器 (CrossAttentionDecoder)
        self.geo_decoder = CrossAttentionDecoder(
            fourier_embedder=self.fourier_embedder,  # 位置编码
            out_channels=1,                          # occupancy 是标量
            num_latents=num_latents,
            width=width
        )

        self.scale_factor = scale_factor
        self.latent_shape = (num_latents, embed_dim)  # (3072, 64)

    def forward(self, latents):
        latents = self.post_kl(latents)      # [B, 3072, 64] → [B, 3072, 1024]
        latents = self.transformer(latents)  # 24 层 self-attention transformer
        return latents                       # [B, 3072, 1024] - decoder features
```

**latent 规格**：`num_latents=3072, embed_dim=64`，即单个 3D 形状被压缩为仅 3072×64 的紧凑表示。

#### 3.5.2 latents2mesh 流程

```python
# hy3dshape/hy3dshape/models/autoencoders/model.py:211-216
def latents2mesh(self, latents, **kwargs):
    with synchronize_timer('Volume decoding'):
        grid_logits = self.volume_decoder(latents, self.geo_decoder, **kwargs)
        # geo_decoder 做 cross-attention: query = 3D grid point 的傅里叶编码
        # key/value = transformer 输出的 latent features
        # → 输出每个 grid point 的 occupancy logits

    with synchronize_timer('Surface extraction'):
        outputs = self.surface_extractor(grid_logits, **kwargs)
        # Marching Cubes 从 occupancy grid 提取等值面

    return outputs
```

- `post_kl` 将 64 维 latent 还原到 1024 维，经 24 层 Transformer 自注意力得到 decoder features；
- `CrossAttentionDecoder`：以 3D 网格采样点（如 384³）的傅里叶位置编码为 Query，decoder features 为 Key / Value，逐点预测 occupancy；
- **Marching Cubes** 从 occupancy 场提取等值面，得到原始 mesh。

```mermaid
flowchart TD
    subgraph VAE["ShapeVAE Decoder"]
        direction TB
        L["去噪 latent<br/>[1, 3072, 64]"] --> SCALE["÷ scale_factor"]
        SCALE --> PK["post_kl<br/>Linear(64→1024)<br/>[1, 3072, 1024]"]
        PK --> TF["Decoder Transformer × 24 layers<br/>Self-Attention"]
        TF --> TF_OUT["decoder features<br/>[1, 3072, 1024]"]
        TF_OUT --> CD["CrossAttentionDecoder<br/>(geo_decoder)"]

        subgraph CD_DETAIL["Occupancy Decoding"]
            direction LR
            GP["3D Grid Points<br/>e.g. 384³ 采样点"] --> FE["Fourier Embedder<br/>位置编码 dim=49"]
            FE --> Q["Query"]
            TF_OUT --> KV["Key / Value"]
            Q --> CA["Cross-Attention"]
            KV --> CA
            CA --> MLP["MLP → 1 channel logit"]
        end

        CD --> MC["Marching Cubes<br/>等值面提取<br/>(mc_level=-1/512)"]
        MC --> MESH["Raw Mesh<br/>vertices + faces"]
    end

    subgraph PP["Post-processors"]
        MESH --> FR["FaceReducer<br/>减面到目标面数"]
        FR --> FLR["FloaterRemover<br/>清除漂浮碎片<br/>(面积 #lt; 0.5% 的小连通分量)"]
        FLR --> DFR["DegenerateFaceRemover<br/>移除退化面"]
        DFR --> OUT["trimesh.Trimesh<br/>无纹理 mesh"]
    end
```

### 3.6 Step 5：后处理

**文件**：`hy3dshape/hy3dshape/postprocessors.py:118-157`

```python
class FaceReducer:
    def __call__(self, mesh, max_facenum=40000):
        ms = import_mesh(mesh)
        ms = reduce_face(ms, max_facenum)  # pymeshlab quadric edge collapse
        return export_mesh(mesh, ms)

class FloaterRemover:
    def __call__(self, mesh):
        ms = import_mesh(mesh)
        ms.apply_filter("compute_selection_by_small_disconnected_components_per_face",
                        nbfaceratio=0.005)  # 面数占比 < 0.5% 视为碎片
        ms.apply_filter("meshing_remove_selected_vertices_and_faces")
        return export_mesh(mesh, ms)

class DegenerateFaceRemover:
    def __call__(self, mesh):
        # 通过 ply 格式 round-trip 自动清理退化面
        ms = import_mesh(mesh)
        temp = NamedTemporaryFile(suffix='.ply')
        ms.save_current_mesh(temp.name)
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(temp.name)
        return export_mesh(mesh, ms)
```

后处理链：`FaceReducer`（quadric edge collapse 减面到 4 万面）→ `FloaterRemover`（清除面数占比 < 0.5% 的碎片）→ `DegenerateFaceRemover`（ply round-trip 清理退化面）。

## 四、Paint 阶段：多视图 PBR 纹理生成

> **基础知识**
>
> - **多视图扩散**：2D 扩散模型每次只画一个视角，要补全 3D 物体纹理，需要同时生成多个视角并保证视图间一致。
> - **法线图 / 位置图**：把 mesh 表面朝向与 3D 坐标渲染成图，作为「几何条件」喂给模型，让纹理贴合几何。
> - **CFG（Classifier-Free Guidance）**：去噪时把「有 / 无条件的预测之差」放大，用同一模型实现可控生成。
> - **UV 展开与烘焙**：把 3D 表面摊平到 2D 参数域（UV），再把多视角生成的颜色反投影回 UV 纹理。
> - **PBR 材质通道**：albedo（基色）与 mr（metallic + roughness 打包）需分别生成，合并为最终贴图。

**入口**：`Hunyuan3DPaintPipeline.__call__()`（`hy3dpaint/textureGenPipeline.py:93-192`）

### 4.1 Step 0：模型加载

```python
# hy3dpaint/textureGenPipeline.py:71-90
class Hunyuan3DPaintPipeline:
    def __init__(self, config):
        # 可微渲染器
        self.render = MeshRender(
            default_resolution=2048,      # 渲染分辨率
            texture_size=4096,            # 纹理贴图分辨率
            bake_mode='back_sample',      # 反投影模式
            raster_mode='cr',             # CUDA 光栅化器
        )
        self.view_processor = ViewProcessor(config, self.render)

    def load_models(self):
        self.models["super_model"] = imageSuperNet(self.config)              # RealESRGAN x4
        self.models["multiview_model"] = multiviewDiffusionNet(self.config)  # 多视图扩散模型
```

**multiviewDiffusionNet**（`hy3dpaint/utils/multiview_utils.py:27-128`）：

- 从 HuggingFace 加载 `hunyuan3d-paintpbr-v2-1`
- 基础模型：Stable Diffusion 2.1（`stabilityai/stable-diffusion-2-1`）
- Scheduler：`UniPCMultistepScheduler`（15 steps）
- 额外加载：`Dino_v2`（`facebook/dinov2-giant`），用于参考图特征提取

### 4.2 Step 1：Mesh 预处理

```python
# textureGenPipeline.py:105-120
if use_remesh:
    processed_mesh_path = os.path.join(path, "white_mesh_remesh.obj")
    remesh_mesh(mesh_path, processed_mesh_path)    # pymeshlab → ~40k 面

mesh = trimesh.load(processed_mesh_path)
mesh = mesh_uv_wrap(mesh)                          # xatlas UV 展开
self.render.load_mesh(mesh=mesh)                   # 上传顶点/面/UV 到 GPU
```

```mermaid
flowchart LR
    subgraph MeshPrep["Mesh 预处理"]
        M["无纹理 Mesh"] --> RM["remesh_mesh()<br/>pymeshlab quadric<br/>decimation → ~40k 面"]
        RM --> UV["mesh_uv_wrap()<br/>xatlas UV 参数化<br/>重新映射顶点 + 生成 UV 坐标"]
        UV --> GPU["MeshRender.load_mesh()<br/>上传 vertices/faces/UV<br/>到 GPU (CUDA)"]
    end
```

### 4.3 Step 2：视角选择（Greedy View Selection）

**文件**：`hy3dpaint/utils/pipeline_utils.py:40-109`

候选视角：6 个固定方向（前 0°、右 90°、后 180°、左 270°、上、下）+ 24 个 elevation ±20°、间隔 30° 的视角，共 30 个候选。6 个正交方向始终入选，其余按「新增可见面积最大」贪心选取，直到增益 < 1%。

```python
class ViewProcessor:
    def bake_view_selection(self, candidate_elevs, candidate_azims,
                            view_weights, max_selected_view_num):
        # 预计算每个视角的可见三角面集合
        face_areas = self.render.get_face_areas() / total_area  # 归一化面积

        # 始终选择 6 个固定视角
        for idx in range(6):
            selected_elevs.append(candidate_elevs[idx])
            selected_azims.append(candidate_azims[idx])
            total_viewed_tris.update(viewed_tri_idxs[idx])

        # 贪心选择剩余视角：每次选新增可见面积最大的
        for iter in range(max_selected_view_num - 6):
            for idx in range(30):
                if not is_selected[idx]:
                    new_tris = viewed_tri_idxs[idx] - total_viewed_tris
                    new_area = face_area_ratios[new_tris].sum()
                    if new_area > max_inc:
                        max_inc = new_area; max_idx = idx
            if max_inc > 0.01:  # 新增面积 > 1% 才选
                select(max_idx)
            else:
                break
```

### 4.4 Step 3：几何条件渲染

```python
# textureGenPipeline.py:130-133
normal_maps = self.view_processor.render_normal_multiview(
    selected_elevs, selected_azims, use_abs_coor=True)
position_maps = self.view_processor.render_position_multiview(
    selected_elevs, selected_azims)
```

对每个选中视角，用 CUDA 光栅化器（`custom_rasterizer`）渲染：

- **法线图**：世界空间法线（RGB）
- **位置图**：世界空间顶点位置（RGB）

```mermaid
flowchart LR
    subgraph Render["几何条件渲染"]
        direction TB
        CAM["N 个视角<br/>(elev, azim)"] -->|"每个视角"| RAST["Custom CUDA Rasterizer<br/>光栅化 mesh 到 2D"]
        RAST --> NORM["render_normal()<br/>法线图 RGB<br/>[N] × PIL Image"]
        RAST --> POS["render_position()<br/>位置图 RGB<br/>[N] × PIL Image"]
    end
```

### 4.5 Step 4：多视图 PBR 扩散生成（核心）

**入口**：`multiviewDiffusionNet.forward_one()` → `HunyuanPaintPipeline`

#### 4.5.1 输入准备

```python
# multiview_utils.py:73-128
def forward_one(self, input_images, control_images, prompt=None, ...):
    num_view = len(control_images) // 2
    normal_image = [[control_images[i] for i in range(num_view)]]               # 前半是法线图
    position_image = [[control_images[i + num_view] for i in range(num_view)]]  # 后半是位置图

    kwargs["num_in_batch"] = num_view          # 视角数
    kwargs["images_normal"] = normal_image
    kwargs["images_position"] = position_image

    # DINOv2 提取参考图特征
    dino_hidden_states = self.dino_v2(input_images[0])
    kwargs["dino_hidden_states"] = dino_hidden_states  # [1, 257, 1536]
```

参考图、法线图、位置图都经 SD VAE 编码到 latent 空间；噪声 latent 按「2 种材质 × N 个视角」组织，再与法线 / 位置 embedding 在通道维拼接成 12 通道输入。

```mermaid
flowchart TD
    subgraph PaintInput["扩散模型输入准备"]
        direction TB
        REF["参考图<br/>resize 512×512"] --> VAE_R["SD VAE Encode"]
        VAE_R --> REF_L["ref_latents<br/>[1, 1, 4, 64, 64]"]
        REF --> DINO["DINOv2-giant<br/>ViT"]
        DINO --> DINO_F["dino_hidden_states<br/>[1, 257, 1536]"]
        NORM["法线图 [N×PIL]"] --> VAE_N["SD VAE Encode"]
        VAE_N --> EMB_N["embeds_normal<br/>[1, N, 4, H_lat, W_lat]"]
        POS["位置图 [N×PIL]"] --> VAE_P["SD VAE Encode"]
        VAE_P --> EMB_P["embeds_position<br/>[1, N, 4, H_lat, W_lat]"]
    end

    subgraph LatentConcat["噪声输入拼接"]
        direction LR
        NOISE["Gaussian noise<br/>[1, 2材质, N视角, 4, H, W]"] --> ALL
        EMB_N2["embeds_normal repeat<br/>[1, 2, N, 4, H, W]"] --> ALL
        EMB_P2["embeds_position repeat<br/>[1, 2, N, 4, H, W]"] --> ALL
        ALL["torch.cat(dim=-3)<br/>[1, 2, N, 12, H, W]<br/>12ch = latent(4) + normal(4) + position(4)"]
    end

    EMB_N --> EMB_N2
    EMB_P --> EMB_P2
```

#### 4.5.2 UNet2p5DConditionModel 架构

**文件**：`hy3dpaint/hunyuanpaintpbr/unet/modules.py:758-1102`

基于 SD 2.1 UNet，核心改动有四点：

1. **conv_in 通道扩展**：4ch → 12ch（noise latent 4ch + normal embed 4ch + position embed 4ch）
2. **Dual-stream Reference UNet**：复制一份冻结的 UNet，提取参考图的中层特征
3. **所有 Transformer Block 替换为 `Basic2p5DTransformerBlock`**
4. **Learned Text Embeddings**：用可学习 embedding 替代文本 prompt

```python
class UNet2p5DConditionModel(nn.Module):
    def __init__(self, unet, ...):
        self.unet = unet  # 原始 SD 2.1 UNet

        # 特性开关
        self.use_ma = True    # Multi-view Attention
        self.use_ra = True    # Reference Attention
        self.use_mda = True   # Material-Dimension Attention
        self.use_dino = True  # DINO feature cross-attention
        self.use_position_rope = True  # 3D RoPE
        self.pbr_setting = ["albedo", "mr"]  # 两种 PBR 材质

        # Dual-stream reference UNet (冻结, 用于提取参考图特征)
        self.unet_dual = copy.deepcopy(unet)

        # 替换所有 Transformer Block 为增强版
        self.init_attention(self.unet, use_ma=True, use_ra=True, ...)
```

#### 4.5.3 Basic2p5DTransformerBlock 的 5 重注意力

**文件**：`hy3dpaint/hunyuanpaintpbr/unet/modules.py:277-707`

| 注意力                        | 作用                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------- |
| **MDA**（Material-Dim Attn）  | albedo / mr 两种材质各用独立 QKV，解耦材质属性                               |
| **RA**（Reference Attn）      | cross-attn 到冻结的 dual-UNet 提取的参考图特征，不同材质用不同 V projection  |
| **MA**（Multi-view Attn）     | 跨视角自注意力 + **3D PoseRoPE** 旋转位置编码，保证多视图一致性              |
| **CA**（Text）                | cross-attn 到可学习的材质 token（替代 prompt）                               |
| **DINO Attn**                 | cross-attn 到 DINOv2-giant 提取的参考图全局特征                              |

```python
class Basic2p5DTransformerBlock(nn.Module):
    def forward(self, hidden_states, ...):
        # 0. Layer Norm + Modulation
        norm_hidden_states = self.norm1(hidden_states, timestep)

        # 1. MDA: Material-Dimension Attention
        #    不同材质 (albedo/mr) 用各自独立的 QKV projection
        mda_hs = rearrange(norm_hidden_states, "(b p n) l c -> b p n l c", p=2, n=N)
        attn_output = self.attn1(mda_hs)  # SelfAttnProcessor2_0

        # 2. RA: Reference Attention
        #    对参考图 UNet 提取的中层特征做 cross-attention
        #    不同材质用不同的 V projection
        condition_embed = condition_embed_dict[self.layer_name]  # 参考图特征
        attn_output = self.attn_refview(
            norm_hidden_states,
            encoder_hidden_states=condition_embed  # reference features
        )  # RefAttnProcessor2_0

        # 3. MA: Multi-view Attention
        #    跨视角自注意力 + PoseRoPE 3D 位置编码
        multivew_hs = rearrange(norm_hidden_states, "(b p n) l c -> (b p) (n l) c")
        attn_output = self.attn_multiview(
            multivew_hs,
            position_indices=position_voxel_indices,  # 3D RoPE
        )  # PoseRoPEAttnProcessor2_0

        # 4. Cross-Attention (text/image conditioning)
        attn_output = self.attn2(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states  # learned text embeddings
        )

        # 5. DINO Cross-Attention
        attn_output = self.attn_dino(
            norm_hidden_states,
            encoder_hidden_states=dino_hidden_states  # DINOv2 特征
        )

        # 6. Feed-Forward Network
        ff_output = self.ff(norm_hidden_states)
        return hidden_states
```

```mermaid
flowchart TD
    subgraph Transformer["Basic2p5DTransformerBlock 内部流程"]
        direction TB
        INPUT["hidden_states<br/>[B×2材质×N视角, L, C]<br/>albedo:mr 交错排列"]
        INPUT --> NORM["LayerNorm + Modulation<br/>(timestep 条件 AdaNorm)"]

        NORM --> MDA["① MDA: Material-Dimension Attn<br/>(SelfAttnProcessor2_0)<br/>albedo 和 mr 用各自的 QKV"]
        MDA --> RES1["+ residual"]

        NORM --> WRITE["写入 condition_embed_dict<br/>= ref UNet 当前层特征"]
        WRITE --> RA["② RA: Reference Attn<br/>(RefAttnProcessor2_0)<br/>Cross-Attn 参考图特征<br/>不同材质用不同 V proj"]
        RA --> RES2["+ residual (×ref_scale)"]

        NORM --> RESHAPE_MA["rearrange<br/>(b p n) l c → (b p) (n l) c"]
        RESHAPE_MA --> MA["③ MA: Multi-view Attn<br/>(PoseRoPEAttnProcessor2_0)<br/>跨视角 Self-Attn<br/>+ 3D RoPE 位置编码"]
        MA --> RES3["+ residual (×mva_scale)"]

        RES3 --> NORM2["LayerNorm"]
        NORM2 --> CA["④ Cross-Attn<br/>learned_text_clip embedding<br/>(albedo/mr token)"]
        CA --> RES4["+ residual"]

        NORM2 --> DINO_AT["⑤ DINO Cross-Attn<br/>DINOv2 特征投影后注入"]
        DINO_AT --> RES5["+ residual"]

        RES5 --> FFN["⑥ Feed-Forward<br/>GEGLU MLP<br/>+ residual"]
        FFN --> OUT["[B×2×N, L, C]"]
    end
```

#### 4.5.4 PoseRoPE：3D 旋转位置编码

**文件**：`hy3dpaint/hunyuanpaintpbr/unet/attn_processor.py:367-463`

多视角注意力如果只用序列位置编码，模型只知道「第几个 token」，却不知道不同视角里的两个像素是否对应 3D 空间中的同一点。PoseRoPE 把体素坐标 $(x, y, z)$ 量化成离散索引，分别对 X / Y / Z 轴计算 RoPE 频率并拼接 cos / sin，使跨视角注意力感知的是**空间位置关系**，而不仅是序列顺序。维度分配上，X、Y 各占 3/8，Z 占 2/8。

```python
class RotaryEmbedding:
    @staticmethod
    def get_3d_rotary_pos_embed(position, embed_dim, voxel_resolution=128):
        """将 3D 体素坐标量化为离散索引, 分别对 X/Y/Z 轴计算 RoPE"""
        dim_xy = embed_dim // 8 * 3   # X 和 Y 各占 3/8 维度
        dim_z = embed_dim // 8 * 2    # Z 占 2/8 维度

        freqs_xy = get_1d_rotary_pos_embed(dim_xy, grid, theta=10000)
        freqs_z  = get_1d_rotary_pos_embed(dim_z,  grid, theta=10000)

        # 从 3D 坐标索引查表
        x_cos, x_sin = freqs_xy[embed_flattn[:, 0], :]
        y_cos, y_sin = freqs_xy[embed_flattn[:, 1], :]
        z_cos, z_sin = freqs_z[embed_flattn[:, 2], :]

        cos = torch.cat((x_cos, y_cos, z_cos), dim=-1)
        sin = torch.cat((x_sin, y_sin, z_sin), dim=-1)
        return cos, sin
```

#### 4.5.5 三路 CFG 去噪

```python
# pipeline.py:659-688
# noise_pred 被 split 为三份
noise_pred_uncond, noise_pred_ref, noise_pred_full = noise_pred.chunk(3)

# 视角相关的引导强度
def cam_mapping(azim):
    if azim < 90:    return azim/90 + 1      # 正面: [1,2]
    elif azim < 330: return 2.0              # 侧面/背面: 2
    else:            return -azim/90 + 5     # 接近正面: [2,1]

view_scale = torch.tensor([cam_mapping(azim) for azim in camera_azims])

# 三路 CFG
noise_pred = noise_pred_uncond + guidance_scale * view_scale * (noise_pred_ref - noise_pred_uncond)
noise_pred += guidance_scale * view_scale * (noise_pred_full - noise_pred_ref)
```

写成公式：

$$
\hat\epsilon = \epsilon_{\text{uncond}} + g\,w(\text{azim})\big(\epsilon_{\text{ref}} - \epsilon_{\text{uncond}}\big) + g\,w(\text{azim})\big(\epsilon_{\text{full}} - \epsilon_{\text{ref}}\big)
$$

三路分别是：**uncond**（无参考图、无 normal / position）、**ref**（有参考图、无 normal / position）、**full**（参考图 + normal + position 全有）。第一项差值控制「像不像参考图」，第二项差值控制「贴不贴几何」。$g = 3.0$；$w(\text{azim})$ 是视角相关的引导权重：越接近正面权重越低（取值 1~2，更依赖参考图一致性），侧面 / 背面权重为 2。调度器为 UniPC，15 步，最后经 SD VAE 解码得到每个视角的 albedo 与 metallic-roughness 图。

```mermaid
flowchart TD
    subgraph Denoise["扩散去噪循环 (UniPC, 15 steps)"]
        direction TB
        NOISE_L["latent noise<br/>[3×2×N, 4, 64, 64]<br/>(uncond+ref+full)"] --> UNET["UNet2p5DConditionModel"]

        subgraph TRIPLE["三路 CFG"]
            direction LR
            U["noise_pred_uncond<br/>无参考图 + 无 normal/pos"] --> COMP
            R["noise_pred_ref<br/>有参考图, 无 normal/pos"] --> COMP
            F["noise_pred_full<br/>有参考图 + normal + position"] --> COMP
            COMP["pred = uncond<br/>+ g·w·(ref - uncond)<br/>+ g·w·(full - ref)<br/>g=3.0, w=视角权重"]
        end

        UNET --> TRIPLE
        TRIPLE --> STEP["Scheduler Step"]
        STEP -->|"15 次循环"| UNET
        STEP --> VAE_D["SD VAE Decode"]
        VAE_D --> AL["albedo [N×512×512]"]
        VAE_D --> MR["metallic-roughness [N×512×512]"]
    end
```

### 4.6 Step 5：超分增强

```python
# textureGenPipeline.py:155-162
for i in range(len(albedo_images)):
    enhance_images["albedo"][i] = self.models["super_model"](enhance_images["albedo"][i])
    enhance_images["mr"][i] = self.models["super_model"](enhance_images["mr"][i])
# RealESRGAN x4: 512×512 → 2048×2048
```

```mermaid
flowchart LR
    ALB["albedo [N×512×512]"] --> ESR["RealESRGAN x4"] --> ALB4["albedo [N×2048×2048]"]
    MR["mr [N×512×512]"] --> ESR2["RealESRGAN x4"] --> MR4["mr [N×2048×2048]"]
```

### 4.7 Step 6-8：纹理烘焙 → Inpaint → 输出

#### 4.7.1 Back-Projection（纹理反投影）

```python
# pipeline_utils.py:111-124
def bake_from_multiview(self, views, camera_elevs, camera_azims, view_weights):
    for view, elev, azim, weight in zip(views, elevs, azims, weights):
        # 将 2D 图像反投影到 UV 纹理空间
        project_texture, project_cos_map, project_boundary_map = \
            self.render.back_project(view, elev, azim)

        # 余弦权重 (cos^4, 越正对的视角权重越高)
        project_cos_map = weight * (project_cos_map ** 4)

    # 加权平均融合
    texture, ori_trust_map = self.render.fast_bake_texture(
        project_textures, project_weighted_cos_maps
    )
```

**back_sample 模式**：从 UV 纹理空间反向查询屏幕空间。

- 每个纹理像素的 3D 位置 → 经 MV + 投影矩阵投影到屏幕 → 双线性采样颜色；
- 深度一致性检查（$|v_z - z_{\text{sampled}}| < 3\times10^{-3}$）避免错误采样被遮挡面的颜色；
- 余弦权重 $\cos^4\theta$：越正对相机的面权重越高，多视角结果加权平均融合到 4096×4096 纹理。

```mermaid
flowchart TD
    subgraph Bake["纹理烘焙流程"]
        direction TB
        V1["视角1: albedo 2048×2048"] --> BP1["back_project()"]
        V2["视角2: albedo 2048×2048"] --> BP2["back_project()"]
        VN["视角N: albedo 2048×2048"] --> BPN["back_project()"]

        subgraph BP["back_sample 模式"]
            direction LR
            TEX["UV 纹理像素 → 3D 位置<br/>(tex_position)"] --> PROJ["MV + 投影矩阵<br/>→ 屏幕坐标"]
            PROJ --> DEPTH["深度一致性检验<br/>abs(v_z - sampled_z) #lt; 3e-3"]
            DEPTH --> SAMPLE["双线性采样颜色<br/>× cos⁴ 权重"]
        end

        BP1 --> MERGE["fast_bake_texture()<br/>加权平均融合"]
        BP2 --> MERGE
        BPN --> MERGE
        MERGE --> TEXTURE["纹理贴图<br/>[4096, 4096, 3]"]
    end
```

#### 4.7.2 Inpaint

反投影后仍会有所有视角都看不到的区域（如凹陷、被遮挡处），需要补洞：

```python
# pipeline_utils.py:126-135
def texture_inpaint(self, texture, mask):
    # 1. C++ 实现的 mesh 顶点邻接 inpaint
    texture_np = self.render.uv_inpaint(texture, mask)
    # 2. OpenCV Navier-Stokes inpaint 填补剩余空洞
    texture = torch.tensor(texture_np / 255).float()
    return texture
```

#### 4.7.3 最终输出

```python
# textureGenPipeline.py:181-192
self.render.set_texture(texture)           # 写入 albedo
self.render.set_texture_mr(texture_mr)     # 写入 metallic-roughness
self.render.save_mesh(output_mesh_path, downsample=True)  # 保存 OBJ + MTL

if save_glb:
    convert_obj_to_glb(output_mesh_path, ...)  # 转 GLB (需要 bpy/Blender)
```

## 五、两阶段总结对比

| 维度         | Shape 阶段                        | Paint 阶段                                 |
| :----------- | :-------------------------------- | :----------------------------------------- |
| **核心模型** | Hunyuan3DDiT（Flow Matching）     | UNet2p5DConditionModel（Diffusion）        |
| **基础架构** | MM-DiT 双流 + MoE（48 层）        | SD 2.1 UNet 改造                           |
| **输入**     | 单张 2D 图片                      | 无纹理 mesh + 参考图 + 几何条件            |
| **输出**     | 3D mesh（顶点 + 面）              | PBR 纹理贴图（4096×4096）                  |
| **生成空间** | VAE latent 空间 `[3072, 64]`      | 多视图图像空间 `[N, 512, 512]`             |
| **条件信号** | DINOv2 + CLIP 双路特征            | 法线图 + 位置图 + 参考图                   |
| **采样步数** | Flow Matching 50 步               | UniPC 15 步                                |
| **CFG**      | 标准双路（cond / uncond）         | 三路（uncond / ref / full）+ 视角权重      |
| **后处理**   | Marching Cubes + mesh 清理        | 反投影融合 + C++ / CV inpaint              |
| **创新点**   | MoE FFN，latent 空间去噪          | MDA / RA / MA 多重注意力，PoseRoPE 3D 编码 |

## 六、完整训练流程

> **基础知识**
>
> - **BCE + KL**：VAE 的标准损失。重构项用二元交叉熵监督占用概率，KL 项约束 latent 向标准正态分布靠拢，便于采样。
> - **MSE 回归**：Flow Matching 直接回归速度场 $v$。
> - **v-prediction**：扩散模型预测「速度」而非噪声，数值更稳定。
> - **一致性损失（consistency loss）**：对同一物体不同光照的参考图分别预测，约束输出材质一致，迫使模型剥离光照、只保留反照率。
> - **条件 dropout**：训练时随机丢弃条件（`drop_cond_prob`），让模型学会无条件生成路径，为推理时的 CFG 做准备。

Hunyuan3D 2.1 的训练分为 **3 个独立阶段**：ShapeVAE 预训练 → DiT 扩散训练 → Paint 纹理生成训练。前两者合称 Shape 阶段，Paint 是独立阶段。

| 阶段            | 训练对象          | 冻结部分                              | 损失                                                          | 关键配置                                 |
| --------------- | ----------------- | ------------------------------------- | ------------------------------------------------------------- | ---------------------------------------- |
| ShapeVAE 预训练 | Encoder + Decoder | 无                                    | BCE(occupancy) + β·KL                                         | 3072 latents，8 层编码 / 24 层解码       |
| DiT 训练        | Hunyuan3DDiT      | ShapeVAE                              | Flow Matching MSE(v_pred, x₁ − x₀)                            | lr 1e-5，bf16，DeepSpeed ZeRO-1          |
| Paint 训练      | UNet2p5D          | VAE / TextEncoder / DINOv2 / DualUNet | 0.85·(L_albedo + L_mr) + 0.15·L_consistency（v-prediction）   | lr 5e-5，6 视角/样本，drop_cond_prob 0.1 |

### 6.1 数据来源总览

核心训练数据来自 **Objaverse**（或类似的大规模 3D 资产数据集），对其中每个 3D 模型做不同的预处理，分别供 Shape 和 Paint 阶段使用。

```mermaid
flowchart TD
    subgraph RAW["原始 3D 资产 (Objaverse)"]
        M3D["带纹理 3D Mesh<br/>(.obj/.glb)"]
    end

    M3D --> SHAPE_PREP["Shape 阶段数据准备"]
    M3D --> PAINT_PREP["Paint 阶段数据准备"]

    subgraph SHAPE_DATA["Shape 训练数据"]
        direction TB
        WP["水密化 (watertight)"] --> PC["点云采样"]
        PC --> RS["uniform 随机采样<br/>→ random_surface [N,6]"]
        PC --> SS["边缘高曲率采样<br/>→ sharp_surface [M,6]"]
        RS --> SAVE["存入 {uid}/geo_data/{uid}_surface.npz"]
        SS --> SAVE
        R24["24 视角 RGBA 渲染<br/>→ render_cond/{000..023}.png"]
    end

    subgraph PAINT_DATA["Paint 训练数据"]
        direction TB
        UV["归一化到 AABB=[-0.5,0.5]³"]
        UV --> R6["render_tex: 6 个固定正交视角<br/>(前/后/左/右/上/下)"]
        R6 --> ALB["albedo (反照率) 图"]
        R6 --> MR["mr (金属度+粗糙度) 图"]
        R6 --> NORM["normal (世界法线) 图"]
        R6 --> POS["position (世界位置) 图"]
        UV --> LIT["render_cond: 24 个螺旋透视视角<br/>(随机 FOV/距离) × 3 光照"]
        LIT --> PL["light_PL (点光源)"]
        LIT --> AL["light_AL (环境/区域光)"]
        LIT --> ENV["light_ENVMAP (环境贴图)"]
    end

    SHAPE_PREP --> SHAPE_DATA
    PAINT_PREP --> PAINT_DATA

    style SHAPE_DATA fill:#e3f2fd
    style PAINT_DATA fill:#fff3e0
```

两个阶段的数据目录结构：

```text
Shape 数据 (供 VAE 预训练 + DiT 训练):
{uid}/
├── render_cond/                  # 24 个固定视角渲染
│   ├── 000.png                   # RGBA (含 alpha 通道)
│   ├── 001.png
│   └── ...
└── geo_data/
    └── {uid}_surface.npz         # 点云数据
        ├── random_surface        # [N, 6]  xyz + normal
        └── sharp_surface         # [M, 6]  xyz + normal (边缘密集)

Paint 数据 (供 Paint 扩散模型训练):
{uid}/
├── render_tex/                   # PBR 目标图 (6 个固定正交视角)
│   ├── 000_albedo.png            # 反照率 RGB
│   ├── 000_mr.png                # 金属度(R) + 粗糙度(G)
│   ├── 000_normal.png            # 世界空间法线 RGB
│   ├── 000_pos.png               # 世界空间位置 RGB
│   ├── 001_albedo.png
│   ├── ...
│   └── transforms.json           # ★ 6 视角正交相机参数
└── render_cond/                  # 参考图 (24 视角 × 3 光照)
    ├── 000_light_AL.png          # 环境/区域光
    ├── 000_light_ENVMAP.png      # 环境贴图光照
    ├── 000_light_PL.png          # 点光源
    ├── ...
    └── transforms.json           # ★ 24 视角透视相机参数
```

> **关键**：`transforms.json` 记录了每个视角的 `azimuth / elevation / proj_type / cam_dis / camera_angle_x / transform_matrix`，以及物体归一化信息 `aabb=[-0.5,0.5]³ / scale / offset`。**Paint 阶段目标图与参考图采用截然不同的渲染策略**，详见 6.4 节。

### 6.2 Shape 阶段训练

Shape 阶段分为两个子阶段：**ShapeVAE 预训练**和 **DiT Flow Matching 训练**。

#### 6.2.1 阶段一：ShapeVAE 预训练

**目标**：训练一个能将 3D 形状压缩到紧凑 latent 空间、并能高质量重建的自编码器。

```mermaid
flowchart TD
    subgraph VAE_TRAIN["ShapeVAE 预训练"]
        direction TB
        INPUT["输入: 点云 [B, 81920, 6]<br/>(xyz + normal, 随机采样自 mesh 表面)"]
        INPUT --> FE["Fourier Embedder<br/>3D 坐标 → 49 维傅里叶特征"]

        subgraph ENC["Encoder (PointCrossAttentionEncoder × 8 layers)"]
            direction LR
            Q_LAT["Query: learned latents<br/>[B, 3072, 1024]"] --> CA
            KV_PT["Key/Value: point features"] --> CA
            CA["Cross-Attention<br/>+ Downsampling<br/>(20:1 聚合)"]
        end

        FE --> ENC
        ENC --> LAT_RAW["raw latents [B, 3072, 1024]"]
        LAT_RAW --> PRE_KL["pre_kl: Linear(1024→128)<br/>→ split → mean[64] + logvar[64]"]
        PRE_KL --> SAMPLE["Reparameterization:<br/>z = μ + σ·ε"]
        SAMPLE --> POST_KL["post_kl: Linear(64→1024)<br/>[B, 3072, 1024]"]

        subgraph DEC["Decoder"]
            direction TB
            TF["Transformer × 24 layers<br/>Self-Attention"] --> CA_DEC["CrossAttentionDecoder<br/>(geo_decoder)"]
            CA_DEC --> OCC["对 384³ 采样点<br/>预测 occupancy 标量"]
        end

        POST_KL --> DEC
        DEC --> MC["Marching Cubes<br/>等值面提取"]
        MC --> MESH_OUT["重建 Mesh<br/>vertices + faces"]
    end

    subgraph LOSS["损失函数"]
        L_RECON["L_recon = BCE(occupancy_pred, occupancy_gt)<br/>或 MSE(point_pred, point_gt)"]
        L_KL["L_kl = 0.5·(μ² + σ² - 1 - log σ²)<br/>KL(N(μ,σ²) ‖ N(0,1))"]
        L_TOTAL["L = L_recon + β · L_kl"]
        L_RECON --> L_TOTAL
        L_KL --> L_TOTAL
    end

    INPUT --> L_RECON
    MESH_OUT --> L_RECON
    PRE_KL --> L_KL

    style ENC fill:#e8eaf6
    style DEC fill:#fce4ec
    style LOSS fill:#fff9c4
```

损失函数：

$$
\mathcal{L}_{\text{VAE}} = \mathcal{L}_{\text{recon}} + \beta\,\mathcal{L}_{\text{KL}},\qquad
\mathcal{L}_{\text{KL}} = \tfrac{1}{2}\big(\mu^2 + \sigma^2 - 1 - \log\sigma^2\big)
$$

其中 $\mathcal{L}_{\text{recon}}$ 为 occupancy 的 BCE（或点重建的 MSE）。

**关键参数**：

| 参数             | 值    | 说明                     |
| :--------------- | :---- | :----------------------- |
| num_latents      | 3072  | latent token 数量        |
| embed_dim        | 64    | 每个 token 的维度        |
| encoder layers   | 8     | 编码器深度               |
| decoder layers   | 24    | 解码器深度（Transformer）|
| pc_size          | 81920 | 输入点云点数             |
| downsample_ratio | 20    | 编码器下采样率           |

VAE 训练完成后冻结，作为 DiT 的「特征提取器」：输入点云 → 输出 latent，DiT 学习从图像条件生成这些 latent。

#### 6.2.2 阶段二：DiT Flow Matching 训练

**目标**：给定一张 2D 图像，生成能解码为高质量 3D mesh 的 latent。

```mermaid
flowchart TD
    IMG["① 条件图像<br/>[B, 3, 518, 518]<br/>随机选 1 张渲染图"] --> DINO

    subgraph ENCODE["条件编码 (DINOv2, 冻结)"]
        DINO["DINOv2-large → [B, 257, 1536]"] --> DROP["CFG Dropout(10%): 随机置零"]
    end

    subgraph VAEENC["ShapeVAE 编码 (冻结, 无梯度)"]
        PC["点云 [B, 81920, 6]"] --> VAE_ENC["Encoder"] --> Z1["x₁(latent) [B, 3072, 64]"]
    end

    subgraph FM["Flow Matching 损失计算"]
        direction TB
        NOISE["采样噪声 x₀ ~ N(0,I)"] --> XT["x_t = t·x₁ + (1-t)·x₀<br/>(t ~ Uniform(0,1))"]
        NOISE --> UT["v_target = x₁ - x₀<br/>(真实速度场)"]
        XT --> DIT_IN["DiT 输入"]
        TS["t 时间戳"] --> DIT_IN

        subgraph DIT["Hunyuan3DDiT (48 层 MM-DiT)"]
            DBL["DoubleStreamBlock ×16: latent↔cond 交叉注意力"] --> SBL["SingleStreamBlock ×32: self-attention + MoE FFN"]
        end

        DIT_IN --> DBL
        SBL --> VPRED["v_pred [B, 3072, 64]"]
        VPRED --> LOSSN["L = MSE(v_pred, v_target)"]
        UT --> LOSSN
    end

    DROP --> DIT_IN
    Z1 --> XT
    Z1 --> UT

    style ENCODE fill:#e8eaf6
    style DIT fill:#fce4ec
    style FM fill:#fff9c4
```

**Flow Matching 数学原理**（Linear Path / ICPlan）：取 data 系数 $\alpha(t) = t$、noise 系数 $\sigma(t) = 1 - t$，则

$$
x_t = \alpha(t)\,x_1 + \sigma(t)\,x_0 = t\,x_1 + (1-t)\,x_0
$$

$$
v_t = \frac{d\alpha}{dt}\,x_1 + \frac{d\sigma}{dt}\,x_0 = x_1 - x_0
$$

训练目标：

$$
\min_\theta\ \mathbb{E}_{t,\,x_0,\,x_1}\big\|\,v_\theta(x_t, t, c) - (x_1 - x_0)\,\big\|^2
$$

推理时从 $t = 0$、$x \sim \mathcal{N}(0, I)$ 出发，用 Euler 法积分 $v_\theta$，逐步推进到 $t = 1$。

**训练配置**（`configs/hunyuandit-finetuning-flowmatching-dinol518-bf16-lr1e5-4096.yaml`）：

| 配置项            | 值               | 说明                           |
| :---------------- | :--------------- | :----------------------------- |
| base_lr           | 1e-5             | 基础学习率                     |
| batch_size        | 4                | 每 GPU                         |
| precision         | bf16             | 混合精度                       |
| gradient_clip_val | 1.0              | 梯度裁剪                       |
| optimizer         | AdamW            | β=(0.9, 0.99)，wd=0.01         |
| scheduler         | WarmUpCosine     | warmup 50 步，cosine 衰减      |
| image_encoder     | DINOv2-large     | image_size=518，cls_token=true |
| denoiser          | HunYuanDiTPlain  | 4096 token DiT                 |
| path_type         | Linear           | 线性 Flow Matching             |
| prediction        | velocity         | 预测速度场                     |
| 分布式            | DeepSpeed ZeRO-1 | 8×H20（96GB），支持多节点      |

> 注：这份微调配置使用 DINOv2-large、输入 518×518，与推理侧默认 pipeline 的图像编码器规格（ViT-g/14、224px 输入）并不相同，复现时以实际加载的 config 为准。

**训练入口**：

```bash
# hy3dshape/main.py
bash train_demo.sh

# 等价于:
python3 main.py \
    --num_nodes $node_num \
    --num_gpus 8 \
    --config configs/hunyuandit-finetuning-flowmatching-dinol518-bf16-lr1e5-4096.yaml \
    --output_dir $output_dir \
    --deepspeed
```

**核心训练循环**（`hy3dshape/models/diffusion/flow_matching_sit.py`）：

```python
class Diffuser(pl.LightningModule):
    def training_step(self, batch):
        # Step 1: 图像条件编码 (DINOv2 + CFG dropout)
        contexts = self.cond_stage_model(
            image=batch['image'],
            mask=batch['mask']
        )  # → {'main': [B, 257, 1536]}

        # Step 2: VAE 编码获得 target latent (VAE 冻结)
        with torch.no_grad():
            latents = self.first_stage_model.encode(
                batch['surface'], sample_posterior=True
            )  # → [B, 3072, 64]
            latents = self.z_scale_factor * latents

        # Step 3: Flow Matching loss
        # 内部实现:
        #   t = rand(B)                   # 随机时间
        #   x0 = randn_like(latents)      # 纯噪声
        #   xt = t*latents + (1-t)*x0     # 线性插值
        #   ut = latents - x0             # 真实速度场
        #   v_pred = model(xt, t, contexts)
        #   loss = MSE(v_pred, ut)
        loss = self.transport.training_losses(
            self.model, latents, dict(contexts=contexts)
        )["loss"].mean()

        return loss
```

### 6.3 Paint 阶段训练

**目标**：给定无纹理 3D mesh 和参考图像，生成每个视角的 PBR 材质图（albedo + metallic-roughness），然后通过反投影烘焙为 UV 纹理贴图。

#### 6.3.1 模型架构改造

Paint 阶段基于 **Stable Diffusion 2.1** 的 UNet 改造为 `UNet2p5DConditionModel`。其中 `conv_in` 扩展到 12 通道时，**前 4ch 用 SD 预训练权重初始化、后 8ch 零初始化**，保证训练初期行为与原始 SD 一致。

```mermaid
flowchart TD
    subgraph PAINT_MODEL["UNet2p5DConditionModel (基于 SD 2.1 改造)"]
        direction TB

        subgraph INPUT_CH["输入 (12 通道)"]
            NL["noise latent [B×2材质×6视角, 4, 64, 64]<br/>albedo/mr 交错排列"] --> INPUT_CAT
            NE["normal embed [4ch]<br/>几何条件: 法线图 VAE 编码"] --> INPUT_CAT
            PE["position embed [4ch]<br/>几何条件: 位置图 VAE 编码"] --> INPUT_CAT
            INPUT_CAT["concat → [B×2×6, 12, 64, 64]"]
        end

        INPUT_CAT --> CONV_IN["conv_in (12→320)<br/>前 4ch 用 SD 预训练权重初始化<br/>后 8ch 零初始化"]

        subgraph TRANSFORMER["Basic2p5DTransformerBlock<br/>(替换 SD 原始 Transformer)"]
            direction TB
            MDA["① MDA: Material-Dimension Self-Attn<br/>albedo 和 mr 用各自独立的 QKV"]
            DUAL["Reference UNet (冻结)<br/>对参考图做前向, 提取各层特征"]
            RA["② RA: Reference Cross-Attn<br/>Query=latent, Key/Value=参考图特征<br/>不同材质用不同 V projection"]
            MA["③ MA: Multi-view Attention<br/>跨视角 Self-Attn + 3D PoseRoPE<br/>(B, N*L, C) 级别"]
            CA_TXT["④ Cross-Attn (Text)<br/>learned_text_clip_{albedo/mr}<br/>可学习材质 token"]
            DINO_CA["⑤ DINO Cross-Attn<br/>cross-attn to DINOv2 特征<br/>(冻结, bf16)"]
            FFN["⑥ Feed-Forward<br/>GEGLU MLP"]
            MDA --> RA
            DUAL --> RA
            RA --> MA --> CA_TXT --> DINO_CA --> FFN
        end

        CONV_IN --> MDA
        FFN --> OUTPUT["输出: v_pred<br/>[B×2×6, 4, 64, 64]"]
    end

    style TRANSFORMER fill:#fce4ec
    style INPUT_CH fill:#e3f2fd
```

关键代码实现（简化示意）：

```python
# hy3dpaint/hunyuanpaintpbr/unet/modules.py

class Basic2p5DTransformerBlock(nn.Module):
    def forward(self, hidden_states):
        # ① MDA: 材质分离 self-attention
        # hidden_states: (B, P=2, N=6) → rearrange to per-material
        mda_out = self.attn1(hidden_states)  # SelfAttnProcessor2_0

        # ② RA: 参考图 cross-attention
        # 从冻结的 dual UNet 取对应层特征
        ref_features = condition_embed_dict[self.layer_name]
        ra_out = self.attn_refview(hidden_states, ref_features)

        # ③ MA: 跨视角 attention + 3D RoPE
        # (B*P, N*L, C) → 所有视角一起做 self-attention
        ma_out = self.attn_multiview(
            hidden_states,
            position_indices=position_voxel_indices  # 3D PoseRoPE
        )

        # ④ 文本条件 cross-attention
        ca_out = self.attn2(hidden_states, encoder_hidden_states)

        # ⑤ DINO 特征 cross-attention
        dino_out = self.attn_dino(hidden_states, dino_hidden_states)

        # ⑥ FFN
        ff_out = self.ff(hidden_states)
        return hidden_states + mda_out + ra_out + ma_out + ca_out + dino_out + ff_out
```

#### 6.3.2 训练流程

每一步取同一物体的**两张不同光照参考图**，对同一个加噪目标做两次前向，既分别监督 albedo / mr，又约束两次预测一致。

```mermaid
flowchart TD
    subgraph DATA["① 每步输入数据"]
        REF["参考图 ×2 (不同光照) [B, 2, 3, 512, 512]"]
        TGT["目标 PBR (albedo+mr) [B, 2, 6, 3, 512, 512]"]
        GEO["几何条件 (normal+pos) [B, 6, 3, 512, 512]"]
    end

    subgraph ENCODE["② VAE 编码 (冻结, bf16)"]
        LAT_TGT["target latents [B, 2, 6, 4, 64, 64]"]
        LAT_REF["ref latents [B, 2, 4, 64, 64]"]
        LAT_GEO["normal + position embeds"]
    end
    TGT --> LAT_TGT
    REF --> LAT_REF
    GEO --> LAT_GEO

    subgraph DIFFUSE["③ DDPM 加噪 + v_target 计算"]
        direction LR
        XT["x_t = √ᾱ·x₀ + √(1-ᾱ)·ε<br/>[B, 2, 6, 4, 64, 64]"]
        VT["v_target = √ᾱ·ε - √(1-ᾱ)·x₀"]
    end
    LAT_TGT --> XT
    LAT_TGT --> VT

    subgraph DROP["④ CFG Dropout (p=0.1)"]
        direction LR
        D1["normal/position 置零"]
        D2["DINO 特征置零"]
        D3["MVA/Ref scale=0"]
    end

    subgraph FORWARD["⑤ 两次前向 (不同参考图)"]
        direction LR
        F1["UNet2p5D(ref1)<br/>输入: x_t ⊕ normal ⊕ position"] --> V1["v_pred_1"]
        F2["UNet2p5D(ref2)<br/>输入: x_t ⊕ normal ⊕ position"] --> V2["v_pred_2"]
    end
    XT --> FORWARD
    LAT_REF --> FORWARD
    LAT_GEO --> FORWARD
    DROP -.->|"条件随机丢弃"| FORWARD

    subgraph LOSS["⑥ 损失计算"]
        direction TB
        ALB["L_albedo = ½[MSE(v₁,vt) + MSE(v₂,vt)]"] --> TOTAL
        MR["L_mr = ½[MSE(v₁,vt) + MSE(v₂,vt)]"] --> TOTAL
        CONS["L_consistency = MSE(v₁, v₂)"] --> TOTAL
        TOTAL["L = 0.85×(L_albedo + L_mr) + 0.15×L_consistency"]
    end
    FORWARD --> LOSS
    VT --> LOSS

    style DATA fill:#e3f2fd
    style DIFFUSE fill:#fff9c4
    style FORWARD fill:#fce4ec
    style LOSS fill:#c8e6c9
```

写成公式，加噪与 v-prediction 目标为：

$$
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad
v_{\text{target}} = \sqrt{\bar\alpha_t}\,\epsilon - \sqrt{1-\bar\alpha_t}\,x_0
$$

总损失为：

$$
\mathcal{L} = 0.85\,\big(\mathcal{L}_{\text{albedo}} + \mathcal{L}_{\text{mr}}\big) + 0.15\,\mathcal{L}_{\text{consistency}},\qquad
\mathcal{L}_{\text{consistency}} = \big\|v^{(1)}_{\text{pred}} - v^{(2)}_{\text{pred}}\big\|^2
$$

其中 $\mathcal{L}_{\text{albedo}}$、$\mathcal{L}_{\text{mr}}$ 各自是两次前向对 $v_{\text{target}}$ 的 MSE 平均。

**数据集加载代码**（`hy3dpaint/src/data/dataloader/objaverse_loader_forTexturePBR.py`）：

```python
class TextureDataset(BaseDataset):
    def __getitem__(self, index):
        dirx = self.data[index]

        # 1. 加载 6 个视角的 PBR 渲染图
        available_views = glob.glob(f"{dirx}/render_tex/*_albedo.*")
        selected = random.sample(available_views, num_view=6)

        for view_path in selected:
            # 每视角 4 张图: albedo, mr, normal, position
            albedo = load_and_augment(view_path)
            mr     = load_and_augment(view_path.replace('_albedo', '_mr'))
            normal = load_and_augment(view_path.replace('_albedo', '_normal'))
            pos    = load_and_augment(view_path.replace('_albedo', '_pos'))

        # 2. 加载 2 张不同光照的参考图 (consistency loss 用)
        ref_img1 = random.choice(render_cond)  # e.g. light_PL
        # 选不同光照的第 2 张
        ref_img2 = random.choice([img for img in render_cond
                                  if different_light(img, ref_img1)])

        # 3. 数据增强 (50% 概率执行)
        #    - 旋转 ±30°
        #    - 缩放 0.8~1.2×
        #    - 平移 ±10%
        #    - 透视变换 20% 幅度

        # 4. 随机背景色 (60% 灰, 20% 白, 20% 黑)

        return {
            "images_cond":    [B, 2, 3, 512, 512],  # 2 张参考图
            "images_albedo":  [B, 6, 3, 512, 512],  # 6 视角 albedo
            "images_mr":      [B, 6, 3, 512, 512],  # 6 视角 mr
            "images_normal":  [B, 6, 3, 512, 512],  # 6 视角 normal
            "images_position":[B, 6, 3, 512, 512],  # 6 视角 position
        }
```

**训练配置**（`cfgs/hunyuan-paint-pbr.yaml`）：

| 配置项             | 值               | 说明                                    |
| :----------------- | :--------------- | :-------------------------------------- |
| base_learning_rate | 5e-5             | 学习率                                  |
| batch_size         | 1                | 每 GPU（显存限制）                      |
| num_view           | 6                | 每样本对应视角数                        |
| view_size          | 512              | 输入图像分辨率                          |
| noise_in_channels  | 12               | 4(latent) + 4(normal) + 4(pos)          |
| drop_cond_prob     | 0.1              | CFG dropout 概率                        |
| gradient_clip_val  | 1.0              | 梯度裁剪                                |
| precision          | bf16             | 混合精度                                |
| base_model         | SD 2.1           | stabilityai/stable-diffusion-2-1        |
| optimizer          | AdamW            | 仅训练 UNet + learned tokens            |
| scheduler          | Cosine w/ warmup | warmup 1000 步，周期 9000 步，gamma=0.9 |
| accumulation       | 1                | 不累积梯度                              |

**学习率调度器**（Cosine Annealing with Warmup + Decay）：

```text
Warmup 阶段 (0 ~ 1000 steps):
  lr = min_lr + (step - 0) / 1000 * (max_lr - min_lr)

Cosine 阶段 (1000 ~ 10000 steps):
  lr = min_lr + 0.5 * (max_lr - min_lr) * (1 + cos(π * step_wc / 9000))

多周期衰减:
  max_lr = initial * 0.9^(cycle_index)
  min_lr = max_lr * 0.1 (不低于此值)
```

**训练入口**：

```bash
# hy3dpaint/train.py
python3 train.py \
    --base cfgs/hunyuan-paint-pbr.yaml \
    --name experiment_name \
    --logdir logs/

# 关键初始化:
# 1. 加载 SD 2.1 预训练权重
# 2. VAE/Text Encoder 冻结, bf16
# 3. conv_in 4ch→12ch (前 4ch 用 SD 权重, 后 8ch 零初始化)
# 4. 加载 DINOv2-giant 作为参考图编码器 (冻结)
```

**核心训练循环**（`hy3dpaint/hunyuanpaintpbr/unet/model.py`）：

```python
class HunyuanPaint(pl.LightningModule):
    def training_step(self, batch):
        # 1. 数据准备
        cond_imgs, cond_imgs_another, target_imgs, normal, pos = \
            self.prepare_batch_data(batch)

        # 2. VAE 编码所有图像 (冻结)
        gen_latents = self.encode_images(
            torch.stack([target_imgs['albedo'], target_imgs['mr']], dim=1)
        )  # → [B, 2, 6, 4, 64, 64]

        # 3. 加噪 (DDPM v-prediction)
        t = randint(0, 1000)
        noise = randn_like(gen_latents)
        x_t = add_noise(gen_latents, noise, t)

        # 4. 条件 dropout (CFG 训练)
        if rand() < 0.1: normal_embeds *= 0    # drop normal
        if rand() < 0.1: position_embeds *= 0  # drop position
        if rand() < 0.1: dino_features *= 0    # drop DINO
        if rand() < 0.1:
            mva_scale = 0  or  ref_scale = 0   # drop attention

        # 5. 两次前向 (不同参考图)
        v_pred_1 = self.unet(x_t, t,
            ref_latents=ref_latents_1,
            dino=dino_features_1,
            normal=normal_embeds,
            position=position_embeds)  # [B, 2, 6, 4, 64, 64]

        v_pred_2 = self.unet(x_t, t,
            ref_latents=ref_latents_2,
            dino=dino_features_2,
            ...)

        # 6. 损失
        v_target = self.get_v(gen_latents, noise, t)
        # v_target = sqrt(ᾱ_t)·ε - sqrt(1-ᾱ_t)·x₀

        albedo_loss = avg(MSE(v_pred_1[0], v_target[0]),
                          MSE(v_pred_2[0], v_target[0]))
        mr_loss = avg(MSE(v_pred_1[1], v_target[1]),
                      MSE(v_pred_2[1], v_target[1]))
        consistency_loss = MSE(v_pred_1, v_pred_2)

        return 0.85 * (albedo_loss + mr_loss) + 0.15 * consistency_loss
```

### 6.4 Paint 渲染策略（实测自 transforms.json）

> 以下策略**直接来自 `train_examples/001/` 中真实的 `transforms.json` 相机参数**，而非推测。目标图与参考图采用截然不同的渲染方式，这是 Paint 训练数据设计的核心。

#### (A) render_tex：PBR 目标图（监督信号）

`render_tex/transforms.json` 中 6 个 frame 的相机参数：

| 视角 | azimuth | elevation | proj_type | cam_dis | 含义       |
| :--- | :------ | :-------- | :-------- | :------ | :--------- |
| 000  | -90°    | 0°        | 1（正交） | 1.5     | 左视       |
| 001  | 0°      | 0°        | 1（正交） | 1.5     | 正面       |
| 002  | +90°    | 0°        | 1（正交） | 1.5     | 右视       |
| 003  | 180°    | 0°        | 1（正交） | 1.5     | 背面       |
| 004  | -90°    | +90°      | 1（正交） | 1.5     | 俯视（顶） |
| 005  | -90°    | -90°      | 1（正交） | 1.5     | 仰视（底） |

- **6 个固定标准正交视角**：前 / 后 / 左 / 右 / 上 / 下，覆盖物体所有主朝向；
- **正交投影**（`proj_type=1`）：无透视畸变，保证生成纹理能精确反投影回 mesh 表面——这是后续 Back-Projection 正确性的前提；
- 固定 `cam_dis=1.5`、固定 `camera_angle_x≈0.923 rad（52.9°）`；
- 每视角输出 4 类 G-Buffer 图：`_albedo` / `_mr` / `_normal` / `_pos`。

#### (B) render_cond：参考图候选池（输入条件）

`render_cond/transforms.json` 中 24 个 frame 的特征：

| 特征           | 值                        | 说明                |
| :------------- | :------------------------ | :------------------ |
| 视角数         | **24**                    | 远多于目标视角      |
| proj_type      | **0（透视）**             | 模拟真实相机 / 照片 |
| azimuth        | 螺旋遍布 0~2π             | 环绕一圈            |
| elevation      | -1.3 → +1.27 rad 单调递增 | **螺旋上升轨迹**    |
| camera_angle_x | 0.47~1.22 rad 变化        | **随机 FOV**        |
| cam_dis        | 1.53~3.72 变化            | **随机距离**        |

- **24 个螺旋环绕透视视角**：azimuth 转圈 + elevation 从底部螺旋到顶部；
- **透视投影 + 随机 FOV + 随机距离**：刻意模拟真实照片的多样性，增强对真实输入图的泛化；
- 每视角渲染 **3 种光照**，共 24×3 = **72 张参考图候选**：
  - `light_PL` = **Point Light**（点光源，强高光 / 阴影）
  - `light_AL` = **Area / Ambient Light**（区域 / 环境光，柔和均匀）
  - `light_ENVMAP` = **Environment Map**（HDR 环境贴图光照）

#### (C) 训练时的配对逻辑

```mermaid
flowchart LR
    subgraph TEX["render_tex (目标)"]
        T6["6 固定正交视角<br/>前/后/左/右/上/下<br/>albedo/mr/normal/pos"]
    end

    subgraph COND["render_cond (参考池)"]
        C72["24 螺旋透视视角 × 3 光照<br/>= 72 张候选"]
    end

    T6 -->|"全部 6 个作监督目标"| TARGET["target_imgs<br/>[2材质, 6视角]"]
    C72 -->|"随机选 1 张"| REF1["参考图1 (e.g. 007_PL)"]
    C72 -->|"选同物体不同光照"| REF2["参考图2 (e.g. 007_ENVMAP)"]
    REF1 --> CONS["→ 喂入双前向<br/>驱动 consistency_loss"]
    REF2 --> CONS

    style TEX fill:#e3f2fd
    style COND fill:#fff3e0
    style CONS fill:#c8e6c9
```

**设计逻辑总结**：

| 维度       | 目标图（render_tex）     | 参考图（render_cond）     |
| :--------- | :----------------------- | :------------------------ |
| 投影       | 正交（无畸变）           | 透视（拟真照片）          |
| 视角       | 6 个固定标准朝向         | 24 个螺旋环绕             |
| FOV / 距离 | 固定                     | 随机                      |
| 光照       | 无（G-Buffer 直出）      | PL / AL / ENVMAP 三选     |
| 作用       | 监督信号（纹理可反投影） | 输入条件（泛化 + 一致性） |

- **目标侧正交固定** → 纹理能准确烘焙回 3D；
- **参考侧透视随机 + 多光照** → 让模型学会「任意角度、任意光照输入 → 一致的去光照 albedo」；
- **两张不同光照参考图** → 正是 `consistency_loss` 的数据来源。

#### (D) 用自有 3D 数据集制作 Paint 训练数据

```mermaid
flowchart TD
    A["带 PBR 材质的 3D 模型<br/>(.glb/.obj + albedo/metallic/roughness)"] --> B["① 归一化到 AABB=[-0.5,0.5]³<br/>记录 scale/offset"]
    B --> C["② 渲染 6 固定正交视角 (目标)"]
    C --> C1["G-Buffer 直出 (关光照/关 tonemap/线性色彩):<br/>albedo, mr, normal, pos"]
    B --> D["③ 渲染 24 螺旋透视视角 × 3 光照 (参考)"]
    D --> D1["完整 PBR 着色:<br/>light_PL / light_AL / light_ENVMAP"]
    C1 --> E["④ 组织目录 + 写 transforms.json"]
    D1 --> E
    E --> F["⑤ 写 examples.json 索引<br/>['path/to/uid', ...]"]

    style C fill:#e3f2fd
    style D fill:#fff3e0
```

**关键注意事项**：

1. **正交 vs 透视不可混**：目标图必须正交（否则纹理反投影错位），参考图用透视（贴近真实照片分布）。
2. **albedo 必须去光照**：训练目标就是从「有光照参考图」反推「无光照纯反照率」，需用 G-Buffer / AOV 直出，线性色彩空间，关闭 tonemapping。
3. **6 个目标视角须与 mesh 朝向严格对齐**：保证 Back-Projection 烘焙正确。
4. **必须 3 种光照**：缺少多光照，consistency loss 就失效。

**推荐工具链**：

| 环节              | 工具                                                |
| :---------------- | :-------------------------------------------------- |
| 批量渲染 PBR / AOV| Blender（Cycles + bpy）或 BlenderProc               |
| 环境贴图光照      | HDRI 库（Poly Haven）+ Cycles world node            |
| 可微 / GPU 光栅化 | nvdiffrast（本仓库 `custom_rasterizer` 用于推理端） |
| 数据来源          | Objaverse / Objaverse-XL（筛选高质量 PBR 子集）     |

### 6.5 训练对比总结

```mermaid
flowchart LR
    subgraph STAGE1["ShapeVAE 预训练"]
        S1_DATA["点云 (Objaverse)"] --> S1_ENC["Encoder<br/>(Cross-Attn)"] --> S1_DEC["Decoder<br/>(Transformer 24 层)"] --> S1_LOSS["BCE(Mesh 重建)<br/>+ β·KL"]
    end

    subgraph STAGE2["DiT 训练 (VAE 冻结)"]
        S2_IMG["图像 518×518"] --> S2_COND["DINOv2-large<br/>(CFG dropout 0.1)"] --> S2_DIT["Hunyuan3DDiT<br/>(48 层 MM-DiT)"] --> S2_LOSS["Flow Matching<br/>MSE(v_pred, x₁-x₀)"]
    end

    subgraph STAGE3["Paint 训练"]
        S3_MESH["无纹理 mesh"] --> S3_UNET
        S3_REF["参考图(2 光照)"] --> S3_UNET
        S3_GEO["normal + position"] --> S3_UNET
        S3_UNET["UNet2p5D<br/>(SD 2.1 改造)"] --> S3_LOSS["v-prediction DDPM<br/>0.85·(L_albedo+L_mr)<br/>+0.15·L_consistency"]
    end

    STAGE1 --> STAGE2
    STAGE2 -->|"生成 mesh"| STAGE3

    style STAGE1 fill:#e8eaf6
    style STAGE2 fill:#bbdefb
    style STAGE3 fill:#fff3e0
```

| 维度         | ShapeVAE 预训练       | DiT 训练                  | Paint 训练                           |
| :----------- | :-------------------- | :------------------------ | :----------------------------------- |
| **训练对象** | ShapeVAE              | Hunyuan3DDiT              | UNet2p5D（SD 2.1 改造）              |
| **冻结部分** | 无                    | ShapeVAE 编码器           | VAE、Text Encoder、DINOv2、Dual UNet |
| **输入**     | 点云 `[81920, 6]`     | 图像 `[3, 518, 518]`      | 参考图 + normal + position + noise   |
| **目标**     | 点云 / occupancy 重建 | VAE latent `[3072, 64]`   | PBR 图像 `[6 views, 512²]`           |
| **损失**     | BCE / KL              | Flow Matching MSE         | v-prediction MSE + consistency       |
| **训练范式** | VAE                   | Flow Matching（velocity） | DDPM（v-prediction）                 |
| **学习率**   | —                     | 1e-5                      | 5e-5                                 |
| **精度**     | —                     | bf16                      | bf16                                 |
| **基础模型** | 自研                  | 自研 MM-DiT               | SD 2.1 预训练权重                    |
| **分布式**   | —                     | DeepSpeed ZeRO-1          | DDP                                  |
| **训练数据** | Objaverse 点云        | Objaverse 渲染 + 点云     | Objaverse PBR 渲染                   |
| **关键创新** | Cross-Attn 点云编码   | MoE FFN，Flow Matching    | MDA / RA / MA 注意力，PoseRoPE       |
| **产物**     | 3D 自编码器           | 图像 → latent 生成器      | latent → PBR 贴图扩散模型            |

## 七、快速上手

> **基础知识**
>
> 两个 Pipeline 都遵循 diffusers 风格：`from_pretrained()` 加载 + 可调用对象。Shape 输出 mesh 对象列表（取 `[0]`），Paint 接收 mesh 文件与参考图、返回带纹理 mesh。显存：Shape 约 10GB，Paint 约 21GB，全流程约 29GB（`--low_vram_mode` 可降低显存占用）。

```python
import sys
sys.path.insert(0, './hy3dshape')
sys.path.insert(0, './hy3dpaint')
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
from textureGenPipeline import Hunyuan3DPaintPipeline, Hunyuan3DPaintConfig

shape_pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained('tencent/Hunyuan3D-2.1')
mesh_untextured = shape_pipeline(image='assets/demo.png')[0]

paint_pipeline = Hunyuan3DPaintPipeline(Hunyuan3DPaintConfig(max_num_view=6, resolution=512))
mesh_textured = paint_pipeline(mesh_path, image_path='assets/demo.png')
```

也可以直接启动 Web Demo：

```bash
python3 gradio_app.py --model_path tencent/Hunyuan3D-2.1 --subfolder hunyuan3d-dit-v2-1 --texgen_model_path tencent/Hunyuan3D-2.1 --low_vram_mode
```

## 八、小结

> **基础知识**
>
> 评估图生 3D 有两类常用指标：**ULIP / Uni3D**（多模态 / 3D 表征相似度，衡量生成形状与文本 / 图像语义及几何是否匹配，越高越好）；**CLIP-FiD / CMMD / LPIPS**（分布距离与感知距离，衡量纹理真实度与参考一致性，越低越好）。阅读对比表时注意标注的 ↑ / ↓ 方向即可。

Hunyuan3D 2.1 的技术路线可以概括为：**Shape 用 Flow Matching DiT 在紧凑 VAE latent 空间做「图生形」，Paint 用改造后的 SD 2.1 UNet 在多视图图像空间做「形生材质」**，二者通过无纹理 mesh 解耦衔接。

它最大的工程亮点不在单点算法突破，而在于把 MDA / RA / MA / DINO 四类注意力、3D PoseRoPE、三路视角加权 CFG、$\cos^4$ 加权反投影等一整套工程细节打磨到位；并且首次将训练代码与数据构造策略（尤其是目标图 / 参考图的「正交 vs 透视」「无光照 vs 多光照」设计）全部开源，使其成为目前最具可复现性的生产级图生 3D 方案之一。

---

*参考：[GitHub - Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) ｜ [技术报告 arXiv:2506.15442](https://arxiv.org/pdf/2506.15442)*
