---
title: "Hunyuan3D 2.1 解析：全开源的图生 3D + PBR 纹理生成系统"
description: "Hunyuan3D 2.1 用「Shape 生成几何 + Paint 生成材质」两阶段解耦流水线，把单张图片变成带 albedo / metallic / roughness 物理材质的 3D 网格，并首次把权重与训练代码全部开源。本文拆解 Flow Matching DiT、ShapeVAE、UNet2p5D 五重注意力、3D PoseRoPE、三路视角加权 CFG 与训练数据构造策略。"
pubDate: 2026-07-01
tags: ["Hunyuan3D", "3D 生成", "PBR", "Flow Matching", "DiT", "多视图扩散", "AIGC"]
---

> **一句话**：输入一张图，输出带物理材质（albedo / metallic / roughness）的 3D 网格；全部权重、训练代码开源。
>
> 项目：*Hunyuan3D 2.1*（腾讯混元，2025-06）。代码：[Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)，技术报告：[arXiv:2506.15442](https://arxiv.org/pdf/2506.15442)。

## 一、定位与两大创新

Hunyuan3D 2.1 是「生成几何 + 生成纹理」两阶段解耦的 3D 资产生成系统，相较 2.0 版本的核心突破有两点：

| 创新点       | 说明                                                                                            |
| ------------ | ----------------------------------------------------------------------------------------------- |
| **全开源**   | 权重 + 训练代码（Shape VAE、DiT、Paint UNet）全部释放，可直接微调                               |
| **PBR 纹理** | 用 albedo + metallic/roughness 双材质扩散替代纯 RGB 纹理，支持金属反射、次表面散射等真实光照效果 |

> **概念速览**
> - **PBR（Physically Based Rendering）**：基于物理的渲染。纹理不再是「烘焙好光照的颜色」，而是拆成反照率（albedo，物体本色）、金属度（metallic）、粗糙度（roughness）等材质参数，由渲染器在任意光照下实时计算外观。
> - **Flow Matching**：一类生成建模方法，学习从噪声分布到数据分布的速度场，推理时沿速度场做 ODE 积分。
> - **多视图扩散**：一次同时生成同一物体多个视角的图像，并通过跨视角注意力保证一致性，再反投影回 3D 表面。

性能上，Shape 模型（ULIP / Uni3D 指标）与 Paint 模型（CLIP-FiD / CMMD / LPIPS 指标）均超过 TripoSG、Trellis、Step1X-3D、Hunyuan3D-2.0 等基线。

## 二、总体架构：两阶段流水线

```text
图像 → [Shape: Hunyuan3DDiT + VAE] → 无纹理 Mesh → [Paint: UNet2p5D 多视图扩散] → 带 PBR 纹理 Mesh
```

两阶段**完全解耦**，仅通过中间的无纹理 mesh 衔接，可独立替换、独立训练。

| 维度     | Shape 阶段                           | Paint 阶段                            |
| -------- | ------------------------------------ | ------------------------------------- |
| 核心模型 | Hunyuan3DDiT（Flow Matching，3.3B）  | UNet2p5DConditionModel（Diffusion，2B）|
| 基座架构 | MM-DiT 双流（16 层）+ 单流（32 层）  | SD 2.1 UNet 改造                      |
| 输入     | 单张 2D 图片                         | 无纹理 mesh + 参考图 + 几何条件       |
| 输出     | 3D mesh（顶点 + 面）                 | PBR 贴图（4096×4096）                 |
| 生成空间 | VAE latent `[3072, 64]`              | 多视图图像空间 `[N, 512, 512]`        |
| 条件信号 | DINOv2 + CLIP 双路特征               | 法线图 + 位置图 + 参考图 + DINOv2     |
| 采样步数 | Flow Matching Euler，50 步           | UniPC，15 步                          |
| CFG      | 标准双路                             | 三路（uncond / ref / full）+ 视角权重 |
| 显存占用 | 10GB                                 | 21GB（两者合计约 29GB）               |

## 三、Shape 阶段：图生几何

**入口**：`Hunyuan3DDiTFlowMatchingPipeline.__call__()`

### 3.1 预处理 + 条件编码

- `ImageProcessorV2`：去背景 → 居中裁剪 → resize 到 512×512 → 归一化到 `[-1, 1]`
- `DualImageEncoder` 双路提取图像特征：
  - **DINOv2**（ViT-g/14，224px）→ `[B, 257, 1536]`，主条件
  - **CLIP**（ViT-L/14）→ `[B, 257, 1024]`，辅助条件
- CFG 时额外构造全零 unconditional embedding，做双路拼接

### 3.2 Hunyuan3DDiT：MM-DiT 去噪器

```python
latent_in: Linear(64 → 1024)            # latent 投影
double_blocks: DoubleStreamBlock × 16   # img/cond 双流独立处理 + 交叉注意力
single_blocks: SingleStreamBlock × 32   # 拼接后统一自注意力（含 MoE FFN）
final_layer: AdaNorm + Linear(1024 → 64)
```

去噪目标是**速度场 $v$**（Flow Matching），而非传统 DDPM 的噪声 $\epsilon$。沿线性路径插值：

$$
x_t = t\,x_1 + (1-t)\,x_0,\qquad v = x_1 - x_0
$$

训练目标是回归速度场：

$$
\min_\theta\ \mathbb{E}_{t,\,x_0,\,x_1}\big\|\,v_\theta(x_t, t, c) - (x_1 - x_0)\,\big\|^2
$$

推理时从 $x_0 \sim \mathcal{N}(0, I)$ 出发，用 Euler 积分 50 步推进到 $x_1$。

### 3.3 ShapeVAE 解码：latent → Mesh

- `post_kl` 将 64 维 latent 还原到 1024 维，经 24 层 Transformer 自注意力得到 decoder features
- `CrossAttentionDecoder`：以 3D 网格采样点的傅里叶位置编码为 Query，decoder features 为 Key/Value，逐点预测 occupancy
- **Marching Cubes** 从 occupancy 场提取等值面 → 原始 mesh
- 后处理：`FaceReducer`（减面到 4 万面）→ `FloaterRemover`（清除面积 < 0.5% 的碎片）→ `DegenerateFaceRemover`（清理退化面）

**latent 规格**：`num_latents=3072, embed_dim=64`，即单个 3D 形状被压缩为仅 3072×64 的紧凑表示。

## 四、Paint 阶段：多视图 PBR 纹理生成

**入口**：`Hunyuan3DPaintPipeline.__call__()`

### 4.1 Mesh 预处理 + 视角选择

1. `remesh_mesh`（pymeshlab）重新网格化到约 4 万面
2. `mesh_uv_wrap`（xatlas）展开 UV
3. **贪心视角选择**：30 个候选视角（6 个固定方向 + 24 个俯仰变化视角）中，固定选 6 个正交方向，其余按「新增可见面积最大」贪心选取，直到增益 < 1%
4. 渲染每个视角的法线图与位置图（CUDA 光栅化器 `custom_rasterizer`）

### 4.2 UNet2p5DConditionModel：核心创新

基于 SD 2.1 UNet 改造，`conv_in` 从 4ch 扩展到 **12ch**（noise latent 4ch + normal embed 4ch + position embed 4ch），并将所有 Transformer Block 替换为 **Basic2p5DTransformerBlock**，内含 5 重注意力：

| 注意力                        | 作用                                                                         |
| ----------------------------- | ---------------------------------------------------------------------------- |
| **MDA**（Material-Dim Attn）  | albedo / mr 两种材质各用独立 QKV，解耦材质属性                               |
| **RA**（Reference Attn）      | cross-attn 到冻结的 dual-UNet 提取的参考图特征，不同材质用不同 V projection  |
| **MA**（Multi-view Attn）     | 跨视角自注意力 + **3D PoseRoPE** 旋转位置编码，保证多视图一致性              |
| **CA**（Text）                | cross-attn 到可学习的材质 token（替代 prompt）                               |
| **DINO Attn**                 | cross-attn 到 DINOv2-giant 提取的参考图全局特征                              |

**3D PoseRoPE**：将体素坐标 $(x, y, z)$ 量化后分别计算频率并拼接 cos/sin，使多视角注意力感知的是**空间位置关系**，而不仅是序列顺序。

### 4.3 三路 CFG 去噪

$$
\hat\epsilon = \epsilon_{\text{uncond}} + g\,w(\text{azim})\big(\epsilon_{\text{ref}} - \epsilon_{\text{uncond}}\big) + g\,w(\text{azim})\big(\epsilon_{\text{full}} - \epsilon_{\text{ref}}\big)
$$

其中 $w(\text{azim})$ 是视角相关的引导权重：正面 / 背面视角权重更低（更依赖参考图一致性），侧面权重更高。调度器为 UniPC，15 步。

### 4.4 超分 + 烘焙 + 修补

1. **RealESRGAN ×4**：512×512 → 2048×2048（albedo、mr 分别超分）
2. **Back-Projection**：`back_sample` 模式——对纹理像素反查屏幕坐标采样颜色，经深度一致性校验，并以 $\cos^4$ 视角权重加权融合多视角结果到 4096×4096 纹理
3. **Inpaint**：C++ mesh 邻接填补 + OpenCV Navier-Stokes 填补剩余空洞
4. 导出 OBJ + MTL，可选转 GLB（依赖 Blender / bpy）

## 五、训练流程速览

| 阶段             | 训练对象          | 冻结部分                          | 损失                                                                   | 关键配置                               |
| ---------------- | ----------------- | --------------------------------- | ---------------------------------------------------------------------- | -------------------------------------- |
| ShapeVAE 预训练  | Encoder + Decoder | 无                                | BCE(occupancy) + β·KL                                                  | 3072 latents，8 层编码 / 24 层解码     |
| DiT 训练         | Hunyuan3DDiT      | ShapeVAE                          | Flow Matching MSE(v_pred, x₁ − x₀)                                     | lr 1e-5，bf16，DeepSpeed ZeRO-1        |
| Paint 训练       | UNet2p5D          | VAE / TextEncoder / DINOv2 / DualUNet | 0.85·(L_albedo + L_mr) + 0.15·L_consistency（v-prediction）       | lr 5e-5，6 视角/样本，drop_cond_prob 0.1 |

数据均来自 Objaverse。Paint 训练数据设计上有一个关键细节：

- **监督目标（render_tex）**：用 6 个固定正交视角直出 G-Buffer，保证纹理可以反投影回 mesh；
- **参考图（render_cond）**：用 24 个螺旋透视视角 × 3 种光照（点光源 / 环境光 / HDR 环境贴图）渲染，刻意制造「真实照片」的多样性分布。

这样做驱动模型学会**从任意光照输入中解耦出纯反照率**，并通过两张不同光照参考图之间的一致性损失进一步强化这一点。

## 六、快速上手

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

## 七、小结

Hunyuan3D 2.1 的技术路线可以概括为：**Shape 用 Flow Matching DiT 在紧凑 VAE latent 空间做「图生形」，Paint 用改造后的 SD 2.1 UNet 在多视图图像空间做「形生材质」**，二者通过无纹理 mesh 解耦衔接。

它最大的工程亮点不在单点算法突破，而在于把 MDA / RA / MA / DINO 四类注意力、3D PoseRoPE、三路视角加权 CFG、$\cos^4$ 加权反投影等一整套工程细节打磨到位；并且首次将训练代码与数据构造策略（尤其是目标图 / 参考图的「正交 vs 透视」「无光照 vs 多光照」设计）全部开源，使其成为目前最具可复现性的生产级图生 3D 方案之一。

---

*参考：[GitHub - Tencent-Hunyuan/Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1) ｜ [技术报告 arXiv:2506.15442](https://arxiv.org/pdf/2506.15442)*
