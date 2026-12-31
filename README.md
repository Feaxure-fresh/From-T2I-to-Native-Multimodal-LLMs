# 从文生图到原生多模态 LLMs

Title: From T2I to Native Multimodal LLMs

[引言](#part-1) · [Stable Diffusion 1.5 (2022)](#part-2) · [FLUX.1 (2024)](#part-3) · [LLaVA (2023)](#part-4) · [Qwen2.5-VL (2025)](#part-5) · [Qwen2.5-Omni (2025)](#part-6) · [总结：本篇提到的信息交互方法](#part-7)

<a id="part-1"></a>

## 引言

**本篇讲了什么？**

本篇从文本生成图像出发，逐步介绍当前多模态 LLMs 的基本原理。在文生图部分，选取了两个最具有代表性和影响力、生成效果相当不错的模型：Stable Diffusion 和 FLUX。它们都有公开的代码和工具接口，可以实际体验，并且仍在持续迭代。在多模态 LLMs 部分，主要介绍开源的 Qwen2.5-VL 和 Qwen2.5-Omni，并由此发散理解 GPT-4o、豆包、Gemini 等主流多模态大模型产品。与普通 LLMs 相比，这类模型不仅可以处理文本，还可以直接理解图片、声音和视频等输入，在生成文本的同时，部分模型还能够生成语音和图片。

**本篇介绍的模型有什么特点？**

本篇重点介绍的模型都有公开代码，甚至有可以直接使用的工具接口。相比那些只能从论文实验数据中了解的模型，这些模型的实际效果是我们可以“摸得到”的。因此，在整理这篇笔记过程中，我更多得是学习它们的设计思路，思考其中值得借鉴的地方，而少了一些质疑。

**本篇能学到什么？**

首先，我们可以了解多模态模型的基本原理（废话）。但更重要的是，我们可以把文本看成序列A，把图像看成序列 B（或是一系列静态特征），这样其实我们就可以学习借鉴在多模态上不同域特征交互是怎样做的，可以把我们的视野从搜推上拓宽一些。搜索推荐与多模态场景并不是泾渭分明的。图像从计算机的角度看，也就是一个三维的特征矩阵。在当下的多模态模型，文本、图像、声音和视频都可以转换为模型能够理解的特征表示，并交给相似的模型架构处理。从这个角度看，今天的 NLP、CV、TTS，以及搜推中的许多问题，正在逐渐走向相近的技术体系。

<a id="part-2"></a>

## Stable Diffusion 1.5 (2022)

> High-Resolution Image Synthesis with Latent Diffusion Models<br>
> CompVis and Runway (2022)<br>
> 文生图开源工具<br>
> <https://github.com/compvis/stable-diffusion>

### 生成式算法的基本原理

> Generative Adversarial Nets<br>
> NIPS (2014)

以 GAN 网络为例：

- 生成器（Generator）：以从某个先验分布中采样的随机噪声为输入，生成图像。

- 判别器（Discriminator）：同时接收真实图像和生成器产生的图像，并判断输入图像来自真实数据还是生成器。

在对抗训练过程中，生成器不断提高生成图像的真实性，尽可能让判别器无法区分生成图像与真实图像；判别器则不断提高自己的辨别能力。二者相互博弈，最终使生成器能够生成接近真实数据分布的图像。

在推理阶段，只需要使用生成器。我们从训练时设定的先验分布（通常是标准高斯分布）中采样一个噪声向量，再由生成器将其转换为图像。

![生成式算法的基本原理 · 图 1](assets/fig-001.png)

![生成式算法的基本原理 · 图 2](assets/fig-002.png)

生成式算法的基本原理：所有的生成式算法的都是利用一个高斯分布还原数据集原始分布的过程。

生成算法强调的是分布逼近，而不是学习输入与唯一答案之间的确定性映射。它的训练目标不是让某个输入对应某个预先规定的正确答案，而是让大量生成样本形成的分布尽可能接近真实数据分布。生成模型更关注生成结果是否真实、是否多样，以及生成样本的整体分布是否接近真实数据分布。换句话说，模型最终要学习的是数据的分布规律，而不是一组固定的输入—答案对应关系。

![生成式算法的基本原理 · 图 3](assets/fig-003.png)

问题一：本质在学什么？

![生成式算法的基本原理 · 图 4](assets/fig-004.png)

问题二：训练后的对应关系是什么？

![生成式算法的基本原理 · 图 5](assets/fig-005.png)

训练后，高斯噪声分布会变成一个隐空间拓扑（Latent Space Topology）：

![生成式算法的基本原理 · 图 6](assets/fig-006.png)

问题三：什么是条件图像生成？

条件图像生成，本质上是从“生成任意自然图像”变成“在约束条件下，从所有可能图像中采样”：

![生成式算法的基本原理 · 图 7](assets/fig-007.png)

模型可以抽象成：

![生成式算法的基本原理 · 图 8](assets/fig-008.png)

![生成式算法的基本原理 · 图 9](assets/fig-009.png)

例如条件是“海边奔跑的金毛犬”，条件约束了主体、动作与场景；不同噪声则可能改变狗的外观、位置、视角、光照、海浪形态和画面构图。

最核心的结论是：

![生成式算法的基本原理 · 图 10](assets/fig-010.png)

![生成式算法的基本原理 · 图 11](assets/fig-011.png)

### CLIP

> Learning Transferable Visual Models From Natural Language Supervision<br>
> OpenAI (2021)

![CLIP · 图 12](assets/fig-012.png)

CLIP 的核心突破在于对比学习（Contrastive Learning）。CLIP 并没有选择去预测字幕的每一个精确文本（由于描述单张图像的方式千变万化，这种做法计算成本极高且难度极大），而是被赋予了一个更简单的代理任务：预测在一个 Batch（批次）中，哪句字幕与哪张图像相匹配。

CLIP 动用了两个独立的神经网络：

- 图像编码器（Image Encoder）： 可以是视觉 Transformer（ViT），也可以是改进后的ResNet（例如 ResNet-50、RN50x64）。它用于处理输入的图像，并输出一个视觉嵌入向量（Visual Embedding Vector）。

- 文本编码器（Text Encoder）： 一个标准的 Transformer 模型。它接收经过分词处理的文本（使用字节对编码 BPE），并基于结束符 [EOS] 标记的激活状态，输出一个文本嵌入向量（Textual Embedding Vector）。

相似度矩阵计算：

![CLIP · 图 13](assets/fig-013.png)

阵，其中的每个元素都代表一个点积结果：

![CLIP · 图 14](assets/fig-014.png)

对比损失优化：

![CLIP · 图 15](assets/fig-015.png)

- 损失函数： 一个对称的 InfoNCE 损失（交叉熵损失）被同时应用于行（图像到文本的分类）和列（文本到图像的分类）:

![CLIP · 图 16](assets/fig-016.png)

### DDPM

> Denoising Diffusion Probabilistic Models<br>
> UC Berkeley (2020)<br>
> 图生成的 Attention is All You Need

#### 基本思想

去噪扩散概率模型（Denoising Diffusion Probabilistic Models, DDPM）的核心思想可以类比为：先把一幅清晰的图像逐渐破坏成纯噪声（前向过程），然后再学习如何从纯噪声中一步步恢复出清晰的图像（反向过程）。

模型训练

![基本思想 · 图 17](assets/fig-017.png)

![基本思想 · 图 18](assets/fig-018.png)

![基本思想 · 图 19](assets/fig-019.png)

似传统去噪自编码器（Denoising Autoencoder）的形式，训练极其稳定，生成的图像质量也大幅提升。

模型推理

![基本思想 · 图 20](assets/fig-020.png)

![基本思想 · 图 21](assets/fig-021.png)

因此：

![基本思想 · 图 22](assets/fig-022.png)

一个通俗例子：

![基本思想 · 图 23](assets/fig-023.png)

一只红色眼睛的猫，加上某种干扰；

一只蓝色眼睛的猫，加上较少干扰；

一只绿色眼睛的猫，加上另一种干扰。

![基本思想 · 图 24](assets/fig-024.png)

DDPM 不会直接把模型预测的全部噪声一次性减掉，而是利用这个预测计算当前的一小步：

![基本思想 · 图 25](assets/fig-025.png)

![基本思想 · 图 26](assets/fig-026.png)

因此：模型预测完整的去噪方向，采样公式决定当前只沿该方向前进一步。

![基本思想 · 图 27](assets/fig-027.png)

越往后，模型看到的图像信息越清楚，对最终图像方向的判断也越准确。

#### 前向和反向（Forward and Reverse）

DDPM 包含两个主要的过程：前向加噪过程（Forward Process）和反向去噪过程

（Reverse Process）

前向过程（Forward Process）：不断加噪。

![前向和反向（Forward and Reverse） · 图 28](assets/fig-028.png)

反向过程（Reverse Process）：去噪生成。

![前向和反向（Forward and Reverse） · 图 29](assets/fig-029.png)

#### 损失函数（Loss Function）

首先从真实数据分布中采样一张图像：

![损失函数（Loss Function） · 图 30](assets/fig-030.png)

并最小化：

![损失函数（Loss Function） · 图 31](assets/fig-031.png)

![损失函数（Loss Function） · 图 32](assets/fig-032.png)

但模型并不是在记忆每个样本使用的具体噪声。MSE 训练的理论最优解是：

![损失函数（Loss Function） · 图 33](assets/fig-033.png)

通过噪声预测可以构造：

![损失函数（Loss Function） · 图 34](assets/fig-034.png)

在理想的 MSE 模型下，它对应于：

![损失函数（Loss Function） · 图 35](assets/fig-035.png)

#### 推理/采样过程 (Sampling)

![推理/采样过程 (Sampling) · 图 36](assets/fig-036.png)

5. End For

![推理/采样过程 (Sampling) · 图 37](assets/fig-037.png)

<details>
<summary><strong>预测均值和噪声的关系</strong></summary>

![预测均值和噪声的关系 · 图 38](assets/fig-038.png)

</details>

### SD Pipeline

![SD Pipeline · 图 39](assets/fig-039.png)

SD 1.5 的生成管线主要由以下四个核心部分组成：

#### 文本条件生成部分 (User Prompt & CLIP Text Encoder)

- 输入： 用户输入的文本提示词（User Prompt），例如图中的 "An astronaut riding a horse"（一个骑马的宇航员）。

- 核心组件：Frozen CLIP Text Encoder（冻结的 CLIP 文本编码器）。

- 它做什么： 将人类的自然语言转化为计算机能够理解的数学向量。

- 它由什么构成： 在 SD 1.5 中，它由一个包含 12层 Transformer 编码器 组成的神经网络构成（使用 OpenAI 的 CLIP ViT-L/14 模型，但在训练和推理时其权重被“冻结”，不再改变）。

![文本条件生成部分 (User Prompt & CLIP Text Encoder) · 图 40](assets/fig-040.png)

#### 潜空间初始状态 (Latent Seed)

- 核心组件/输入：Latent Seed（潜空间种子）。

![潜空间初始状态 (Latent Seed) · 图 41](assets/fig-041.png)

的雏形，但此时它还只是纯粹的杂色。

#### 潜空间去噪循环核心 (U-Net & Scheduler)

这是整个管线最核心的迭代循环部分，在图中表现为中间的闭环结构。

- 核心组件 A：Text conditioned latent UNet（文本条件潜空间 U-Net）。

![潜空间去噪循环核心 (U-Net & Scheduler) · 图 42](assets/fig-042.png)

- 它由什么构成： 这是一个大约 8.6 亿参数的 跨注意力 U-Net（Cross-Attention U-Net）。它由交替拼接的 CNN 残差块（ResNet Blocks，负责处理图像空间结构） 和 交叉注意力/自注意力模块（Spatial Transformers，负责让图像和文本进行语义对齐） 构成。

- 核心组件 B：Scheduler algorithm "reconstruct"（调度器算法“重构”）。

- 它做什么： 负责管理去噪的步长。U-Net 预测出噪声后，调度器会计算并“减去”一部分噪声，从而逐步重构出清晰的特征。

- 它由什么构成： 它不是一个神经网络，而是一个 数学求解器算法（常见的有 DDIM,DDPM 等）。

![潜空间去噪循环核心 (U-Net & Scheduler) · 图 43](assets/fig-043.png)

#### 图像解码输出部分 (VAE Decoder)

> Auto-Encoding Variational Bayes<br>
> 阿姆斯特丹大学 (2022)

- 核心组件：Variational Autoencoder Decoder（变分自编码器解码器，简称 VAE Decoder）。

![图像解码输出部分 (VAE Decoder) · 图 44](assets/fig-044.png)

- 它由什么构成： 由一系列 转置卷积层（Upsampling Convolutions） 和 残差卷积块（Residual Blocks） 组成的生成式网络。

![图像解码输出部分 (VAE Decoder) · 图 45](assets/fig-045.png)

<a id="part-3"></a>

## FLUX.1 (2024)

> Demystifying Flux Architecture (Unofficial)<br>
> 希伯来大学（2025）<br>
> 文生图开源工具<br>
> <https://github.com/black-forest-labs/flux>

### Rectified Flow

#### Flow matching

> Flow Matching for Generative Modeling<br>
> ICLR (2022)

![Flow matching · 图 46](assets/fig-046.png)

![Flow matching · 图 47](assets/fig-047.png)

扩散模型 (Diffusion Models — SDE 框架)

- 数学基础： 受随机微分方程（SDE）控制：

![Flow matching · 图 48](assets/fig-048.png)

- 生成执行：

![Flow matching · 图 49](assets/fig-049.png)

Diffusion）：

![Flow matching · 图 50](assets/fig-050.png)

- 特点： 本质上是随机的（在采样步骤中会重新加入随机噪声成分以平滑轨迹）。

流匹配 (Flow-Matching — ODE 框架)

- 数学基础： 受确定性常微分方程（ODE）控制：

![Flow matching · 图 51](assets/fig-051.png)

- 生成执行：

![Flow matching · 图 52](assets/fig-052.png)

![Flow matching · 图 53](assets/fig-053.png)

#### Reflow

> Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow<br>
> 德克萨斯大学奥斯汀分校 (2022)

![Reflow · 图 54](assets/fig-054.png)

#### Flow Matching 的问题

![Flow Matching 的问题 · 图 55](assets/fig-055.png)

面对这种随机且相互冲突的配对，神经网络为了最小化训练损失，不得不对这些交叉的条件向量场进行取平均（Averaging）。

这种“均值混乱”导致了以下问题：

- 轨迹弯曲： 模型学到的边际速度场无法保持直线，而是呈现出弯曲、纠缠的轨迹

（Trajectories）。

- 数学上的低效： 弯曲的路径意味着在推理生成时，常微分方程（ODE）求解器必须采用非常小的步长、走很多弯路才能生成一张清晰的图片，导致计算效率极低。

![Flow Matching 的问题 · 图 56](assets/fig-056.png)

![Flow Matching 的问题 · 图 57](assets/fig-057.png)

#### Rectified Flow 的解决方式

Rectified Flow 正是为了解决这种由随机配对带来的轨迹弯曲而诞生的。它通过一个非常优雅的重耦合（Re-coupling）步骤，彻底消除了路径交叉。

阶段一：用“弯曲模型”生成确定性样本

![Rectified Flow 的解决方式 · 图 58](assets/fig-058.png)

阶段二：锁定配对，拒绝随机（2-Rectified Flow）

![Rectified Flow 的解决方式 · 图 59](assets/fig-059.png)

![Rectified Flow 的解决方式 · 图 60](assets/fig-060.png)

更详细的流程可以参考教程：<https://diffusion.fyi/tutorials/flow-matching>

### ViT Patchify

> Learning Transferable Visual Models From Natural Language Supervision<br>
> OpenAI (2021)<br>
> 图像和文本大统一的根基

![ViT Patchify · 图 61](assets/fig-061.png)

对于标准 ViT 来说，通过使用 16 x 16 像素的 patch，图像首先会被转换成一串 patch token，类似于文本 Transformer 中的单词 token。

假设输入图像大小为 224 x 224 x 3 。当 patch size 为 16 x 16 时，ViT 会把图像切分成互不重叠的 patch：

![ViT Patchify · 图 62](assets/fig-062.png)

所以 patch 序列最终变成 (196, 768) 。

问题 1：patch 是如何切分的？

在 原始/常见的 ViT 中，patch 切分是直接在原始图像上完成的。每个 patch 会被展平，然后通过一个可学习的线性投影层，转换成 embedding。

目前，patch embedding 这一步也经常会用 Conv2D 来实现，例如：

![ViT Patchify · 图 63](assets/fig-063.png)

这两种方式在操作上是等价的。

问题2：为什么要“无重复”地分割？会不会造成分割点之间的不连贯？

无重复分割：主要原因在于避免序列长度爆炸（计算复杂度限制），消除信息冗余与计算浪费。

连贯问题：1）位置编码（RoPE）告诉模型：“Patch A 和 Patch B 在物理空间上是紧挨着的”；2）在图生产模型中，分割的图像是 VAE 编码器的输出，结果图像也会经过 VAE 解码器输出。所以图像的分割是在隐藏层，而不是直接切分原始图像，所以并不会有直觉上的“不连贯”，VAE 承担着“平滑滤镜” 的作用。

### DiT (Diffusion Transformer)

> Scalable Diffusion Models with Transformers<br>
> UC Berkeley (2023)<br>
> 外部信息注入可以在 LayerNorm 中实现

#### LayerNorm

假设 Transformer 的输入张量形状为：

![LayerNorm · 图 64](assets/fig-064.png)

其中：

![LayerNorm · 图 65](assets/fig-065.png)

LayerNorm 首先计算其均值和方差：

![LayerNorm · 图 66](assets/fig-066.png)

然后对每一个特征进行标准化（Standardization）：

![LayerNorm · 图 67](assets/fig-067.png)

![LayerNorm · 图 68](assets/fig-068.png)

最终的输出为：

![LayerNorm · 图 69](assets/fig-069.png)

#### Adaptive LayerNorm

普通的层归一化（LayerNorm）对每个 Token 的隐藏特征进行归一化：

![Adaptive LayerNorm · 图 70](assets/fig-070.png)

它通常应用学习到的、固定的缩放（Scale）和位移（Shift）参数：

![Adaptive LayerNorm · 图 71](assets/fig-071.png)

#### DiT block

![DiT block · 图 72](assets/fig-072.png)

DiT 中的条件由时间步（Timestep）嵌入和类别（Class）嵌入组合而成：

![DiT block · 图 73](assets/fig-073.png)

![DiT block · 图 74](assets/fig-074.png)

论文对标准 Transformer 模块的变体进行了实验，这些变体通过自适应层归一化、交叉注意力（Cross-Attention）以及额外的输入 Token 来引入条件控制。实验表明，自适应层归一化-零初始化的效果最好：

![DiT block · 图 75](assets/fig-075.png)

在 adaLN-Zero 机制中，调制的输出在初始化时会被设为特定值，使得每个残差块在训练初期近似地表现为一个恒等映射（Identity Function）。这种设计极大地提升了训练大规模扩散Transformer（Diffusion Transformers）时的稳定性。

<details>
<summary><strong>Cross-attention vs. AdaLN</strong></summary>

为什么通过 adaLN 引入条件控制行之有效？

1. 经过调制后，adaLN 生成的参数形状为

![Cross-attention vs. AdaLN · 图 76](assets/fig-076.png)

边缘、形状或语义属性。条件向量可以通过放大、抑制或偏移这些特征通道来发挥作用：

![Cross-attention vs. AdaLN · 图 77](assets/fig-077.png)

例如，面对“狗”这一类别条件时，adaLN 可以强调对动物结构和毛发有用的特征通道。

2. 条件能够直接作用于每一个 Transformer 模块条件信息，不需要与特定的图像块匹配，可以对每个image token 都做同样的调制。此外，时间步信息可以直接告诉整个网络当前的隐变量（Latent）有多大的噪声。

Cross-Attention 更适合结构化的序列信息

一个 Prompt 通常包含多个 Token，例如：

"a red bird sitting on a wooden branch"

不同的图像 Patch 可能需要不同的文本信息：

![Cross-attention vs. AdaLN · 图 78](assets/fig-078.png)

![Cross-attention vs. AdaLN · 图 79](assets/fig-079.png)

</details>

### T5

> Exploring the Limits of Transfer Learning with a Unified  Text-to-Text Transformer<br>
> Google (2023)

T5 代表 Text-to-Text Transfer Transformer，其核心理念是将每一个自然语言处理（NLP）问题都视为一个“文本到文本（text-to-text）”的问题。与针对不同任务（如标记分类或回归）使用特定输出头的架构不同，T5 将文本字符串作为输入，并经过训练产生一个新的文本字符串作为输出。它所涵盖的所有任务——包括翻译、问答和分类——都被转化为向模型馈送输入文本，并训练其生成某种目标文本的形式。这使得模型能够在极其多样的任务集上，使用完全相同的模型结构、损失函数和超参数等。

![T5 · 图 80](assets/fig-080.png)

模型结构（Model Structure）：

T5 的架构由两个截然不同的层堆栈组成：编码器（Encoder）和解码器（Decoder）。T5 采用了最初为序列到序列（sequence-to-sequence）问题设计的标准编码器-解码器Transformer 架构。T5 的基线模型（T5-Base）在编码器和解码器中各包含 12 个块（Blocks），而 T5-XXL 模型在编码器和解码器中则各包含 24 个块。

预训练（Pre-training）：

在预训练阶段，T5 采用了一种无监督的“片段破坏”（Span Corruption，或称去噪）目标。它从 C4 语料库中提取一段未标记的文本，并随机丢弃其中 15% 的标记（Tokens）。任何被丢弃的连续标记片段都会被一个唯一且单独的哨兵标记（Sentinel Token，例如 <X> 、<Y> ）所替代。

示例：

![T5 · 图 81](assets/fig-081.png)

- 目标输出（Decoder 目标输出）： 目标序列由这些被丢弃的片段（并由哨兵标记隔开）以及一个用于标记结束的最终哨兵标记组成：<X> for inviting <Y> last <Z> 。

微调（Fine-tuning）：

为了针对特定的监督任务微调模型，你只需要在输入序列前添加一个特定任务的文本前缀（Task-Specific Text Prefix），以指示所需的具体操作。

![T5 · 图 82](assets/fig-082.png)

模型通过编码器处理该前缀和输入内容，而解码器则通过强制教学（Teacher Forcing）进行训练，以输出原始的目标文本（例如："Das ist gut." ）。

在 FLUX.1 中，仅使用了 T5-XXL 模型预训练的编码器（Encoder）模块，而解码器（Decoder）模块则被完全舍弃。

### Flux Pipeline

![Flux Pipeline · 图 83](assets/fig-083.png)

![Flux Pipeline · 图 84](assets/fig-084.png)

#### 16 通道自编码器 (VAE)

前几代扩散模型（如 Stable Diffusion 1.5 和 SDXL）使用的是 4 通道的变分自编码器（VAE）。而 FLUX.1 则采用了定制的、从头开始训练的 16 通道 VAE。

#### Patchify

![Patchify · 图 85](assets/fig-085.png)

（Reshape）：

![Patchify · 图 86](assets/fig-086.png)

![Patchify · 图 87](assets/fig-087.png)

问题：为什么 Patch 大小是 2？

通常的ViT patch size 是 16 x 16 pixels，但 FLUX 的 Patchify 作用于 VAE 输出表征，不是原始图像 pixel，所以会小很多。

#### 双文本编码器 (Dual Text Encoders)

为了在宏观构图与微观细节之间取得完美的平衡，FLUX.1 并行运行了两个不同的文本编码器：

- T5： 提供密集的（针对每个 Token 的）嵌入表示，称为编码器隐藏状态（Encoder Hidden States）。

- CLIP： 提供池化后的嵌入表示（即整个 Prompt 对应一个统一的向量，类似于 CLS 嵌入），称为池化投影（Pooled Projection）。

#### Double-Stream Blocks (MM-DiT)

> Scaling Rectified Flow Transformers for High-Resolution Image Synthesis<br>
> Stability AI (2024)

![Double-Stream Blocks (MM-DiT) · 图 88](assets/fig-088.png)

#### Joint multimodal attention

MM-DiT 对文本和图像采用了独立的注意力投影（Attention Projections）：

![Joint multimodal attention · 图 89](assets/fig-089.png)

![Joint multimodal attention · 图 90](assets/fig-090.png)

在注意力计算完成后，输出会沿着序列维度 Split，以获得更新后的图像 Token 和文本Token：

![Joint multimodal attention · 图 91](assets/fig-091.png)

#### Joint attention vs. coss-attention

传统的文本到图像交叉注意力通常采用以下逻辑：

> 图像 Query 关注文本的 Key/Value

此时，图像 Token 会询问：“哪些词语与我相关？”文本 Token 通常作为固定的条件 Token，不会根据不断演变的图像表征进行更新。

而 MM-DiT 的联合注意力机制允许模态在去噪网络内部进行同步更新。其优势在于实现了更深层次的多模态交互。文本不再是一个静态的记忆库（Memory Bank），文本表征可以随着当前的图像隐空间状态，逐层进行自适应调整。

这不再仅仅是：

> 图像单向读取文本

而是变成了：

> 图像与文本共同细化（Co-refine）一个共享的表征

这就是最核心的概念优势。因此，当条件是包含丰富语义的文本（而非单一的类别标签）时，MM-DiT 显得格外实用。

<details>
<summary><strong>先投影再拼接 vs. 先拼接再投影</strong></summary>

![先投影再拼接 vs. 先拼接再投影 · 图 92](assets/fig-092.png)

文本特征和图像特征虽然维度相同，但其含义和分布并不相同。例如：

- 文本 Token 表示词语和语义关系；

- 图像 Token 表示空间区域、纹理和视觉结构。

使用独立的投影，相当于允许模型分别学习：

> 文本中的什么信息适合作为 Query、Key、Value？<br>
> 图像中的什么信息适合作为 Query、Key、Value？

经过各自的转换之后，再把它们放进同一个注意力空间进行交互。

</details>

#### RMSNorm for Q & K

![RMSNorm for Q & K · 图 93](assets/fig-093.png)

#### Adaptive modulation

在 MM-DiT 中，自适应调制通常分别应用于文本流和图像流：

1. 对于图像流：scale_img, shift_img, gate_img = MLP_img(c)

2. 对于文本流：scale_txt, shift_txt, gate_txt = MLP_txt(c)

通过这种方式，随着扩散过程（Diffusion Process）的推进，文本流和图像流可以受到截然不同的精细化控制。

#### Single-Stream Blocks

![Single-Stream Blocks · 图 94](assets/fig-094.png)

Single-Stream 的输入：

![Single-Stream Blocks · 图 95](assets/fig-095.png)

FLUX 的单流模块（SingleStreamBlock）并没有像标准 Transformer 那样使用独立的注意力（Attention）和多层感知机（MLP）子层，而是采用了一种融合映射（Fused

Projection）的方式：

![Single-Stream Blocks · 图 96](assets/fig-096.png)

这一步同时创建了：

- Q：注意力 Query

- K：注意力 Key

- V：注意力 Value

- MLP 分支：前馈网络（Feed-forward）特征

因此，该模块能够并行（In Parallel）地计算注意力以及类似于 MLP 的特征变换。

随后，注意力输出与 MLP 输出会被拼接（Concatenate）在一起：

![Single-Stream Blocks · 图 97](assets/fig-097.png)

最后，通过一个最终的线性层（Linear Layer）将其映射回 Transformer 的特征宽度：

![Single-Stream Blocks · 图 98](assets/fig-098.png)

为什么需要 MLP 分支？

仅仅依靠注意力（Attention）机制，本质上主要是一种 Token 混合（Token-mixing） 操作。它允许一个 Token 从其他 Token 中收集信息，但其自身并不擅长对每个 Token 的固有表征进行丰富的非线性变换。

MLP 分支赋予了模型更强的表达能力。

一个有助于理解的思考方式是：

- 注意力分支： 负责处理上下文信息（Contextual Information）。

- “我应该从其他 Token 那里借鉴什么信息？”

- MLP 分支： 负责处理局部特征变换（Local Feature Transformation）。

- “我应该如何对自身的表征进行重写与升级？”

在标准的 Transformer 中，这种 MLP 通常是位于注意力层之后的独立前馈网络（FFN）。而在 FLUX 的 SingleStreamBlock 中，它被直接融合到了同一个模块内，与注意力输出并行处理。

<a id="part-4"></a>

## LLaVA (2023)

> Visual Instruction Tuning<br>
> NeurIPS (2023)<br>
> <https://github.com/haotian-liu/LLaVA><br>
> 视觉+文本多模态

### 模型架构

![模型架构 · 图 99](assets/fig-099.png)

![模型架构 · 图 100](assets/fig-100.png)

![模型架构 · 图 101](assets/fig-101.png)

### 训练流程

Stage 1：Feature Alignment 预训练

目标是让 CLIP 图像特征和 LLM 词嵌入空间对齐。论文使用过滤后的 CC3M 595K image-text pairs，把每个图文对转成单轮 instruction-following 样本：用户要求模型简要描述图片，答案是原始 caption。

这一阶段：

![训练流程 · 图 102](assets/fig-102.png)

论文把这一阶段解释为：给冻结的 LLM 训练一个“兼容的视觉 tokenizer”。

Stage 2：Visual Instruction Tuning / End-to-End Fine-tuning

第二阶段使用论文构造的 LLaVA-Instruct-158K 数据，包括三类数据：

![训练流程 · 图 103](assets/fig-103.png)

论文说这些数据来自 COCO 图像，利用 caption 和 bounding box 作为文字化视觉上下文，再让 GPT-4 生成 instruction-following 数据。

这一阶段：

![训练流程 · 图 104](assets/fig-104.png)

也就是训练参数变成 θ = {W, φ} 。

<details>
<summary><strong>GPT-4 生成数据时看到了什么？</strong></summary>

GPT-4 没有接收图像像素，而是接收图像的文字化代理表示：

![GPT-4 生成数据时看到了什么？ · 图 105](assets/fig-105.png)

例如，一张实际 COCO 图像可能包含一个人在滑滑板。提供给 GPT-4 的内容大致是：

![GPT-4 生成数据时看到了什么？ · 图 106](assets/fig-106.png)

GPT-4 根据这些文本信息，推断：

- 图像中有哪些物体。

- 物体大致位于什么位置。

- 物体之间可能有什么关系。

- 可以针对这张图提出什么问题。

- 可以生成什么样的详细回答或推理回答。

所以数据生成过程是：

![GPT-4 生成数据时看到了什么？ · 图 107](assets/fig-107.png)

</details>

<a id="part-5"></a>

## Qwen2.5-VL (2025)

> Qwen2.5-VL Technical Report<br>
> Alibaba (2025)<br>
> Code in transformers library<br>
> 视觉+文本多模态

![Qwen2.5-VL (2025) · 图 108](assets/fig-108.png)

![Qwen2.5-VL (2025) · 图 109](assets/fig-109.png)

Qwen2.5-VL 旨在处理包括图像和视频在内的多模态输入。Vison Encoder 专为处理原始分辨率输入而设计，并支持动态帧率（FPS）采样；不同尺寸的图像及不同帧率的视频帧会被动态映射为长度各异的 Token 序列。经处理的视觉数据随后被输入到 Qwen2.5 LM Decoder 中，它不是像 Flamingo 那样在 LLM 中间层做 cross-attention，而是把视觉特征变成“视觉 token embedding”，和文本 embedding 放进同一个 decoder-only LLM 里一起做自注意力，这一点和 LLaVA 思路接近。

### 模型架构

语言模型：Qwen2.5 LLM

Qwen2.5-VL 的语言部分初始化自预训练的 Qwen2.5 LLM，并保留较强的文本能力。它是decoder-only Transformer，用来统一处理文本 token 和已经投影到语言空间的视觉token。

视觉编码器：重新设计的 ViT

Qwen2.5-VL 的视觉编码器是从头训练的动态分辨率 ViT：

- 图像按原始比例动态处理，输入高宽会调整到 28 的倍数。

- patch size 是 14x14 。

- 视频使用 3D patch，把连续两帧作为一个 temporal patch。

- 大多数层使用 window attention，少数层使用 full attention，降低高分辨率图像的计算量。

- ViT 内部更贴近 LLM 风格，使用 RMSNorm 和 SwiGLU。

细节会在下面 视觉编码器 这一部分详细说明。

Vision-Language Merger：视觉 token 压缩与投影

它是由 MLP 组成，作用是：ViT 产生的 patch token 很多，直接喂给 LLM 成本太高，所以模型把空间上相邻的 4 个 patch feature 分组、拼接，再通过两层 MLP 投影到 LLM hidden size。

![模型架构 · 图 110](assets/fig-110.png)

这个组件相当于 LLaVA 里 projector 的高级版本，但它不只是“维度对齐”，还承担了 token压缩任务。

Processor：把图像/视频占位符变成正确数量的视觉 token

负责把 chat message 里的图片/视频变成模型输入。关键点是，图片不是固定替换成一个token，而是根据动态分辨率后的 image_grid_thw 计算需要多少个 <|image_pad|>占位 token：

![模型架构 · 图 111](assets/fig-111.png)

视频同理，用 <|video_pad|> 。随后在模型 forward 里，代码会用 masked_scatter把这些占位 token 的 embedding 替换成真正的视觉特征。

多模态融合

代码中的融合流程大致是：

![模型架构 · 图 112](assets/fig-112.png)

### 训练流程

#### 预训练

预训练有三阶段：

1. Visual Pre-Training

![预训练 · 图 113](assets/fig-113.png)

2. Multimodal Pre-Training

解冻 ViT 和 LLM，全模型训练。数据加入纯文本、图文交错数据、VQA、视频、

grounding、agent 数据等。报告中约 2T tokens，序列长度 8192 。

3. Long-Context Pre-Training

继续训练 ViT 和 LLM，加入 long video、long agent、long document，序列长度扩到32768 ，报告中约 0.6T tokens。

#### 后训练

后训练有两阶段：

1. SFT

使用 ChatML 格式的多模态指令数据，包括通用 VQA、文档/OCR、grounding、视频、agent、纯文本等。报告提到 SFT 数据约 200 万条，文本和多模态样本大致各占一半。

2. DPO

用偏好数据做 Direct Preference Optimization，进一步对齐用户偏好。报告明确说post-training 阶段 ViT 参数是冻结的。

### 视觉编码器 (Vision Encoder)

#### 视觉输入处理

静态图像

![视觉输入处理 · 图 114](assets/fig-114.png)

视频输入

![视觉输入处理 · 图 115](assets/fig-115.png)

视频最终输出形状为：

![视觉输入处理 · 图 116](assets/fig-116.png)

#### 时域分组 (Temporal Grouping)

Qwen2.5-VL 对图像和视频使用统一的 Conv3D Patch Embedding。不过，真正具有时序意义的处理只适用于视频：对于视频帧，模型需要记录并建模它们之间的时间顺序。

当 temporal_patch_size=2 时，Conv3D 卷积核每次处理两个相邻帧：

![时域分组 (Temporal Grouping) · 图 117](assets/fig-117.png)

对于静态图像，处理器会在时间维度上复制一次图像，从而构造出如下形状的 Patch：

![时域分组 (Temporal Grouping) · 图 118](assets/fig-118.png)

对于视频，一系列采样得到的视频帧：

![时域分组 (Temporal Grouping) · 图 119](assets/fig-119.png)

时间 Patch Embedding 会按照下面的方式进行分组：

![时域分组 (Temporal Grouping) · 图 120](assets/fig-120.png)

对于每一个空间位置，Conv3D 会分别为第一个帧和第二个帧学习不同的权重：

![时域分组 (Temporal Grouping) · 图 121](assets/fig-121.png)

这样设计有两个主要原因：

1. 将两个视频帧压缩为一个时间位置，可以减少 ViT 和 LLM 的计算量。

2. 在进入 ViT 之前就提取局部时间信息，包括两个帧共享的外观特征、帧间变化以及局部运动信息。

#### Patch 划分与重排序

将每一个时间分组进一步划分为大小为 14×14 的空间 Patch。

随后，每四个相邻的 2×2 ViT Patch 会组成一个空间合并组：

![Patch 划分与重排序 · 图 122](assets/fig-122.png)

因此，经过空间合并后，一个最终输入 LLM 的视觉 Token 在缩放后图像上对应一个 28×28的区域。

视觉输入处理阶段的输出形状为：

![Patch 划分与重排序 · 图 123](assets/fig-123.png)

以一个 4×4 的空间 Patch 网格为例：

![Patch 划分与重排序 · 图 124](assets/fig-124.png)

普通的行优先展平会得到：

![Patch 划分与重排序 · 图 125](assets/fig-125.png)

为了让每个空间相邻的 2×2 Patch 组在序列中连续，处理器会将 Patch 重排为：

![Patch 划分与重排序 · 图 126](assets/fig-126.png)

#### Window Attention

Window Attention 会把图像划分为多个互不重叠的窗口，每个 Token 只能关注同一窗口中的其他 Token。

![Window Attention · 图 127](assets/fig-127.png)

Window Attention 中，Window 1 的 Token 无法直接关注 Window 2、3、4；Full Attention 中，所有 Token 都可以互相关注。

patch 重排序会同时使同一窗口中的 Token 在内存中连续，RoPE 位置编码也会按照相同顺序重排，因此 Token 虽然改变了存储顺序，但仍然保留自己的真实空间坐标。对于排序后的patch 序列，可以直接用类似于 Inner Transformer 机制进行 Window Attention。

Vision Encoder 中的 Full Attention 和 Window Attention 是交替使用的：

Qwen2.5-VL 的 Vision Encoder 有 32 个 Transformer Block，大致每经过 7 个 Window Attention Block，就插入一个 Full Attention Block：

![Window Attention · 图 128](assets/fig-128.png)

混合交替使用两种 Attention 的目的：

> 用多数 Window Attention 控制计算成本、提取局部细节；用少量 Full Attention 打通窗<br>
> 口、建模全局关系。

#### VL Merger：带空间分组的 ViT

![VL Merger：带空间分组的 ViT · 图 129](assets/fig-129.png)

### RoPE

> ROFORMER: ENHANCED TRANSFORMER WITH ROTARY POSITION EMBEDDING<br>
> 深圳追一科技（2023）

![RoPE · 图 130](assets/fig-130.png)

注意：RoPE 一开始就是为了文本输入提出的，但 RoPE 又天生非常适合图像输入。

![RoPE · 图 131](assets/fig-131.png)

![RoPE · 图 132](assets/fig-132.png)

通过利用旋转矩阵的三角恒等式，绝对位置编码被完美地转换为了显式的相对位置依赖。

![RoPE · 图 133](assets/fig-133.png)

![RoPE · 图 134](assets/fig-134.png)

![RoPE · 图 135](assets/fig-135.png)

![RoPE · 图 136](assets/fig-136.png)

<details>
<summary><strong>为什么 RoPE 在文本输入中占据统治地位？</strong></summary>

动态上下文扩展（128K+ 窗口的秘密）

因为 RoPE 将位置编码为连续的数学旋转（角度），所以你不需要固定的查找表（Lookup Table）。如果你想将一个文本模型的上下文窗口从 8,000 tokens 扩展到 128,000 tokens，你可以直接使用训练后的插值方法，例如 NTK-aware scaling（NTK 感知缩放）或 YaRN。

语言中天然的相对距离

语言高度依赖于相对顺序。在句子“The chef cooked the steak because he was hungry”中，单词“he”指代的是“chef”。模型需要知道这两个词之间的距离有多远，而无论这个句子是在一本 10,000 字的书的开头，还是在书的末尾。

近期偏置先验（Recency Bias Prior）

在长文本流中，距离相近的 tokens 在语法和语义上的关联度，通常要比被数个章节隔开的tokens 更高。在 RoPE 中，随着相对距离的增加，注意力分数的上界会自然地衰减。这建立了一种内置的“近期偏置”，完美地契合了人类语言的结构。

</details>

### MRoPE：多模态旋转位置编码

对于如下视觉特征网格：

![MRoPE：多模态旋转位置编码 · 图 137](assets/fig-137.png)

Qwen2.5-VL 会构造 MRoPE，这是 Qwen2.5-VL 的核心机制之一。

![MRoPE：多模态旋转位置编码 · 图 138](assets/fig-138.png)

然后把 Attention Head 的特征维度划分成若干部分：

![MRoPE：多模态旋转位置编码 · 图 139](assets/fig-139.png)

不同部分分别使用不同的位置坐标进行旋转：

![MRoPE：多模态旋转位置编码 · 图 140](assets/fig-140.png)

Key 也进行相同的处理：

![MRoPE：多模态旋转位置编码 · 图 141](assets/fig-141.png)

因此，计算两个 Token 的 Attention 时，模型能够分别感知：

![MRoPE：多模态旋转位置编码 · 图 142](assets/fig-142.png)

也就是说，模型不仅知道两个 Token 在序列中相隔多远，还知道它们：

- 在时间上相隔多远；

- 在垂直方向相隔多远；

- 在水平方向相隔多远。

MRoPE 本质上仍然是一次普通 Self-Attention，并不是分别计算三次 Attention。它只是在Q/K 的不同特征维度上使用了不同的位置坐标。

#### 不同模态如何使用三个位置？

#### 文本

对于文本 Token，三个位置坐标设置为相同值：

![文本 · 图 143](assets/fig-143.png)

因为三个位置完全相同，所以 MRoPE 对文本的效果基本退化为普通的一维 RoPE：

![文本 · 图 144](assets/fig-144.png)

这使模型可以继续使用原有的文本序列建模方式。

#### 图像

对于静态图像：

![图像 · 图 145](assets/fig-145.png)

即使这些 Token 最终被展平成一维序列，它们仍然保留二维空间坐标。

因此：

![图像 · 图 146](assets/fig-146.png)

这对文档、表格、图表、目标定位等任务尤其重要。

值得注意的是，传统的图像 2D RoPE 的实现方法也是一样的，只不过 Qwen2.5-VL 定义了将三种模态统一的 MRoPE。

#### 视频

对于视频 Token：

![视频 · 图 147](assets/fig-147.png)

例如，同一位置在不同时间的 Token：

![视频 · 图 148](assets/fig-148.png)

空间坐标相同，但时间坐标发生变化，因此模型可以识别同一区域随时间产生的变化。

<a id="part-6"></a>

## Qwen2.5-Omni (2025)

> Qwen2.5-Omni Technical Report<br>
> Alibaba (2025)<br>
> Code in transformers library<br>
> 视觉+文本+声音多模态

![Qwen2.5-Omni (2025) · 图 149](assets/fig-149.png)

Qwen2.5-Omni 将 Qwen2.5-VL 的能力从：

![Qwen2.5-Omni (2025) · 图 150](assets/fig-150.png)

扩展为：

![Qwen2.5-Omni (2025) · 图 151](assets/fig-151.png)

Thinker 负责理解输入并决定“说什么”，Talker 负责决定“怎么说”。这种职责分离可以减少语言推理与语音生成之间的相互干扰。

Thinker 会使用不同模态的编码特征替换相应的特殊占位符：

![Qwen2.5-Omni (2025) · 图 152](assets/fig-152.png)

替换完成后，所有模态都会参与同一个因果自注意力计算，不需要额外的 Cross-Attention 模块。

### 模型架构

![模型架构 · 图 153](assets/fig-153.png)

#### Vision Encoder

视觉处理路径基本继承自 Qwen2.5-VL：

![Vision Encoder · 图 154](assets/fig-154.png)

#### Audio Encoder

以一段采样率为 16kHz、时长为 10 秒的音频为例：

![Audio Encoder · 图 155](assets/fig-155.png)

音频各阶段的速率关系可以简洁地表示为：

![Audio Encoder · 图 156](assets/fig-156.png)

#### 音频与视频的交错排列

对于包含音轨的视频，Qwen2.5-Omni 不会简单地把所有视频 Token 放在所有音频 Token 之前，而是将音视频按照每 2 秒一个时间段进行划分：

![音频与视频的交错排列 · 图 157](assets/fig-157.png)

更准确地说，在每个 2 秒的分块内，视觉特征排列在前，音频特征排列在后。

这种排列方式可以让时间上相关的视觉信息与音频信息在共享序列中保持较近的距离。

#### TMRoPE

TMRoPE（Time-aligned MRoPE）相对于 MRoPE 的主要改进是：

> 将 MRoPE 中的时间坐标从“第几个视频帧或时间 Token”，升级为音频和视频共同使用的“绝<br>
> 对时间坐标”。

也就是说，变化主要发生在 Position ID 如何分配，而不是 Q/K 的旋转公式本身。

![TMRoPE · 图 158](assets/fig-158.png)

不论音频和视频各自产生了多少 Token，都投影到同一条物理时间轴上。

假设视频中：

- 1.2 秒时，一个人开始敲门；

- 音频中，1.2 秒时出现敲门声。

那么对应的视觉 Token 可以是：

![TMRoPE · 图 159](assets/fig-159.png)

对应的音频 Token则是：

![TMRoPE · 图 160](assets/fig-160.png)

虽然二者的空间坐标不同，但时间部分都使用：

![TMRoPE · 图 161](assets/fig-161.png)

因此，在 Attention 的时间旋转维度上，两者的相对时间距离为：

![TMRoPE · 图 162](assets/fig-162.png)

这向模型提供了一个明确的信息：

> 这段声音和这个视觉动作发生在同一时刻。

#### The Thinker

![The Thinker · 图 163](assets/fig-163.png)

现在有三类表示：

![The Thinker · 图 164](assets/fig-164.png)

模型根据 input_ids 找到相应 placeholder 位置，并进行替换：

![The Thinker · 图 165](assets/fig-165.png)

替换后得到统一的多模态 prompt：

![The Thinker · 图 166](assets/fig-166.png)

统一多模态序列进入 28 层 causal Transformer Decoder 获得 Hprompt 表征：

![The Thinker · 图 167](assets/fig-167.png)

Thinker Decoder 的输出经过文本 LM Head：

![The Thinker · 图 168](assets/fig-168.png)

生成 y1 后，将它重新输入 Embedding：

![The Thinker · 图 169](assets/fig-169.png)

随后 E(y1) 进入 Thinker Decoder，并利用缓存的 prompt KV 预测 y2 ，最终生成：

![The Thinker · 图 170](assets/fig-170.png)

这些 ID 经过 tokenizer 解码后，就是用户看到的文本回答。

E(yi) ：Embedding 表中 yi 对应的基础向量，主要表示 token 身份。

H(yi) ：yi 经过 28 层 Thinker Decoder 后的上下文表示，包含语义和信息。

Thinker-to-Talker 桥接模块将二者相加：

![The Thinker · 图 171](assets/fig-171.png)

对于 prompt 部分，代码构造：

![The Thinker · 图 172](assets/fig-172.png)

因此，Thinker 为 Talker 准备两部分条件：

![The Thinker · 图 173](assets/fig-173.png)

#### The Talker

![The Talker · 图 174](assets/fig-174.png)

#### Thinker-state 队列

Talker 首先建立一个 Thinker 条件队列。初始化部分为：

![Thinker-state 队列 · 图 175](assets/fig-175.png)

剩余队列为：

![Thinker-state 队列 · 图 176](assets/fig-176.png)

Talker 每生成一个 codec token，就从队列中取出下一个 Thinker 条件向量。

#### Codec token 轨道

Talker 除了接收 Thinker 状态，还接收上一时刻生成的 codec token c(k-1) 。Talker 的codec embedding 表将 codec ID 映射为 3584 维向量：

![Codec token 轨道 · 图 177](assets/fig-177.png)

第一个语音 codec token 还没有历史 token，因此使用：

![Codec token 轨道 · 图 178](assets/fig-178.png)

#### 双轨融合

Talker 的“dual-track”指两个同步输入轨道：

![双轨融合 · 图 179](assets/fig-179.png)

两者具有相同维度，因此可以直接相加：

![双轨融合 · 图 180](assets/fig-180.png)

Thinker 状态轨道提供：

- 应该说什么

- 当前文本语义

- 上下文和推理结果

- 语气、态度和表达意图

- 多模态 prompt 信息

Codec 历史轨道提供：

- 之前已经发出了什么声音

- 语音连续性

- 发音进度

- 局部韵律

- 何时应该结束

#### Talker 输出

Talker 自身的 hidden size 只有 896 ，所以首先经过线性投影：

![Talker 输出 · 图 181](assets/fig-181.png)

投影后的向量进入 24 层 causal Transformer：

![Talker 输出 · 图 182](assets/fig-182.png)

输出经过 Codec Head：

![Talker 输出 · 图 183](assets/fig-183.png)

然后通过 sampling 或 argmax 选择下一个 codec token：

![Talker 输出 · 图 184](assets/fig-184.png)

Talker不断生成：

![Talker 输出 · 图 185](assets/fig-185.png)

但它们仍然不是波形，也不是 Mel 频谱。

<details>
<summary><strong>为什么需要 text_EOS 和 text_PAD ？</strong></summary>

文本 token 数量和语音 codec token 数量通常不同：

![为什么需要 text_EOS 和 text_PAD ？ · 图 186](assets/fig-186.png)

例如一句话可能只有 12 个文本 token，但需要数十个语音 codec token。

当文本表示全部消费完后，Talker继续使用：

![为什么需要 text_EOS 和 text_PAD ？ · 图 187](assets/fig-187.png)

直到 Talker 自己生成：

![为什么需要 text_EOS 和 text_PAD ？ · 图 188](assets/fig-188.png)

因此，文本结束不代表语音必须立即结束。Talker可以继续完成最后一个音节、停顿或语调收尾。

</details>

#### Token2Wav

![Token2Wav · 图 189](assets/fig-189.png)

![Token2Wav · 图 190](assets/fig-190.png)

#### Token2Wav 的输入

1）由 Talker 输出的 Speech codec IDs：

![Token2Wav 的输入 · 图 191](assets/fig-191.png)

这些 token 已经包含语音生成所需的重要离散信息，例如：

- 发音内容。

- 音节和节奏。

- 停顿。

- 语调趋势。

- 部分声学信息。

但 codec token 本身不能直接播放。

2）Token2Wav 还接收说话人条件：

![Token2Wav 的输入 · 图 192](assets/fig-192.png)

它们来自所选择的 voice，例如系统支持的不同预设声音。

可以将这些条件理解为提供：

- 说话人的音色

- 声音风格

- 音高范围

- 发声习惯

- 语音连续性

因此，相同的 codec 序列在不同 speaker conditioning 下，可以被合成为不同声音。

#### 滑动窗口 DiT

> DiTAR: Diffusion Transformer Autoregressive Modeling for Speech Generation<br>
> ByteDance (2025)<br>
> 可以看这篇文章了解 DiT 如何适用于音频生成场景

Talker生成的是高度压缩的离散 codec 序列，不能完整保留每一个声学细节。

例如，它不需要精确存储：

- 每个频率位置的能量。

- 每个瞬间的细微音色变化。

- 呼吸声和高频细节。

- 完整的 Mel 频谱值。

Sliding-window DiT 根据 codec 和说话人条件，逐步生成这些连续声学信息：

![滑动窗口 DiT · 图 193](assets/fig-193.png)

如果对完整语音一次性运行全局扩散模型，必须等待所有 codec token 生成完成，才能开始合成语音。

Qwen2.5-Omni 使用 sliding-window DiT：

![滑动窗口 DiT · 图 194](assets/fig-194.png)

每个窗口只处理当前 codec 区间以及有限历史上下文：

![滑动窗口 DiT · 图 195](assets/fig-195.png)

这样可以：

- 降低首个语音包的等待时间。

- 在 Talker尚未生成完整 codec 序列时开始声学解码。

- 避免对完整长语音执行全局扩散计算。

- 保持相邻语音块之间的连续性。

从整体形状看：

![滑动窗口 DiT · 图 196](assets/fig-196.png)

虽然内部按窗口处理，但所有窗口最终在时间维度上组成完整的 Mel spectrogram。

#### BigVGAN Vocoder

> BigVGAN: A Universal Neural Vocoder with Large-Scale Training<br>
> NVIDIA (2023)

Mel spectrogram 被传给 BigVGAN：

![BigVGAN Vocoder · 图 197](assets/fig-197.png)

BigVGAN负责把频谱表示转换为时域采样点：

![BigVGAN Vocoder · 图 198](assets/fig-198.png)

最终的每一个数值都是音频振幅：

![BigVGAN Vocoder · 图 199](assets/fig-199.png)

### 模型训练

#### 多模态预训练

技术报告将多模态预训练分为三个阶段：

编码器对齐：使用 Qwen2.5 初始化 LLM，使用 Qwen2.5-VL 初始化视觉编码器，使用Whisper-large-v3 初始化音频编码器。首先冻结 LLM，依次训练各模态的适配器和编码器。

联合多模态训练：解冻完整模型，并使用图像-文本、视频-文本、音频-文本、视频-音频以及纯文本数据进行训练。技术报告列出的新增训练数据包括 800B 图像/视频 Token、300B 音频Token，以及 100B 音频-视频 Token。

长上下文训练：使用长文本、长音频和长视频样本，将模型的最大序列长度从 8192 扩展至32,768。

#### Thinker 后训练

Thinker 使用 ChatML 格式的指令数据进行微调，数据包括：

- 文本对话；

- 视觉对话；

- 音频对话；

- 混合模态对话。

#### Talker 后训练

Talker 的后训练分为三个阶段：

上下文续写训练：对后续语音 Token 进行下一 Token 预测，使模型学习从语义到语音的映射，以及韵律、口音和情感等语音特征。

DPO 与稳定性优化：根据字错误率、标点与停顿错误等指标，对较好和较差的语音生成结果进行排序，并使用这些偏好数据进一步优化模型。

多说话人指令微调：提升模型对不同音色和说话方式的控制能力，并改善生成语音的自然度。

模型不需要在生成文本与语音之间建立词级或时间戳级的精确对齐，而是学习语义或文本进程与语音编码进程之间的单调对应关系。这种设计显著简化了训练数据的准备过程。

<a id="part-7"></a>

## 总结：本篇提到的信息交互方法

![总结：本篇提到的信息交互方法 · 图 200](assets/fig-200.png)
