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

对于一个随机噪声 $z$ ，通常不存在一张“应该生成”的标准图像。我们也很难像分类任务那样，使用准确率判断单个生成结果是否正确。

生成式算法的基本原理：所有的生成式算法的都是利用一个高斯分布还原数据集原始分布的过程。

生成算法强调的是分布逼近，而不是学习输入与唯一答案之间的确定性映射。它的训练目标不是让某个输入对应某个预先规定的正确答案，而是让大量生成样本形成的分布尽可能接近真实数据分布。生成模型更关注生成结果是否真实、是否多样，以及生成样本的整体分布是否接近真实数据分布。换句话说，模型最终要学习的是数据的分布规律，而不是一组固定的输入—答案对应关系。

![生成式算法的基本原理 · 图 2](assets/fig-003.png)

问题一：本质在学什么？

生成算法本质上在学习一个坐标变换（Coordinate Transformation）或概率密度推移（Push-forward Measure）。设真实图像空间为 $\mathcal X$ ，我们引入一个容易采样的基础空间 $\mathcal Z$ ，通常服从标准高斯分布 $p_z(z)=\mathcal N(0,I)$ ，生成算法本质学习一个映射函数 $f_\theta:\mathcal Z\to\mathcal X$ 。

问题二：训练后的对应关系是什么？

经过完美的模型训练后，高斯分布和图像分布之间建立了一种确定性的、连续的流形映射关系（在数学上趋近于一个单射或满射）。每一个从高斯分布中采样出来的具体噪声向量 $z_0$ ，都唯一、确定地指向真实数据空间中的一张特定图片 $x$ （因为对于任何模型，输入确定时输出都是不变的，生成模型也不例外）。

训练后，高斯噪声分布会变成一个隐空间拓扑（Latent Space Topology）：

- 局部相似性（Local Continuity）： 高斯分布的空间是连续的。如果两个噪声向量 $z_1$ 和 $z_2$ 在高斯空间中靠得非常近，由于神经网络是一个连续函数（Lipschitz Continuous），它们被映射到图像空间后的 $x_1$ 和 $x_2$ 也必然非常相似。这就导致了隐空间中相邻的区域会生成相似的特征（例如，某一片区域全都是“长头发、戴眼镜的猫”）。

- 虽然高斯分布本身是各向同性的、没有语义的，但真实数据集是有强烈语义结构的（猫有猫的特征，狗有狗的特征）。为了以最节省“能量”（最平滑的函数曲线）的方式把高斯分布拉伸成图像分布，神经网络会自动选择最经济的映射方式：它会将高斯空间划分成不同的语义维度的组合。比如：沿着 $X$ 轴移动可能控制“猫的毛色从白到黑”；沿着 $Y$ 轴移动可能控制“猫的耳朵从尖到圆”。

问题三：什么是条件图像生成？

条件图像生成，本质上是从“生成任意自然图像”变成“在约束条件下，从所有可能图像中采样”：

$$
x\sim p_\theta(x\mid c)
$$

其中 $c$ 可以是文本、类别标签、边缘图、深度图、姿态、分割图或参考图像。

模型可以抽象成：

$$
x=G_\theta(z,c)
$$

条件 $c$ ：规定“允许生成什么”。

起始噪声 $z$ ：决定“在允许的范围内，具体生成哪一个”。

例如条件是“海边奔跑的金毛犬”，条件约束了主体、动作与场景；不同噪声则可能改变狗的外观、位置、视角、光照、海浪形态和画面构图。

最核心的结论是：

> $c$ 决定生成结果需要满足哪些约束， $z$ 决定约束没有确定的剩余自由度。

|输入|主要作用|典型控制内容|
|---|---|---|
|条件 $c$ |约束生成分布|类别、语义、主体、姿态、空间结构|
|初始噪声 $z$ |选择具体样本|构图、细节、纹理、光照、对象外观|

### CLIP

> Learning Transferable Visual Models From Natural Language Supervision<br>
> OpenAI (2021)

![CLIP · 图 3](assets/fig-012.png)

CLIP 的核心突破在于对比学习（Contrastive Learning）。CLIP 并没有选择去预测字幕的每一个精确文本（由于描述单张图像的方式千变万化，这种做法计算成本极高且难度极大），而是被赋予了一个更简单的代理任务：预测在一个 Batch（批次）中，哪句字幕与哪张图像相匹配。

CLIP 动用了两个独立的神经网络：

- 图像编码器（Image Encoder）： 可以是视觉 Transformer（ViT），也可以是改进后的ResNet（例如 ResNet-50、RN50x64）。它用于处理输入的图像，并输出一个视觉嵌入向量（Visual Embedding Vector）。

- 文本编码器（Text Encoder）： 一个标准的 Transformer 模型。它接收经过分词处理的文本（使用字节对编码 BPE），并基于结束符 [EOS] 标记的激活状态，输出一个文本嵌入向量（Textual Embedding Vector）。

相似度矩阵计算：

模型会计算 Batch 内任意两个图像-文本对之间的余弦相似度。这会生成一个 $N\times N$ 的矩阵，其中的每个元素都代表一个点积结果：

$$
S_{i,j}=I_i\cdot T_j
$$

对比损失优化：

- 目标： 在主对角线（ $S_{i,i}$ ）上，分布着 $N$ 个正确的（正）样本对。所有非对角线元素（即 $i\ne j$ 的 $S_{i,j}$ ）则代表 $N^2-N$ 个错误的（负）样本对。

- 损失函数： 一个对称的 InfoNCE 损失（交叉熵损失）被同时应用于行（图像到文本的分类）和列（文本到图像的分类）:

$$
\mathcal L=\tfrac12(\mathcal L_{\text{image-to-text}}+\mathcal L_{\text{text-to-image}})
$$

### DDPM

> Denoising Diffusion Probabilistic Models<br>
> UC Berkeley (2020)<br>
> 图生成的 Attention is All You Need

#### 基本思想

去噪扩散概率模型（Denoising Diffusion Probabilistic Models, DDPM）的核心思想可以类比为：先把一幅清晰的图像逐渐破坏成纯噪声（前向过程），然后再学习如何从纯噪声中一步步恢复出清晰的图像（反向过程）。

模型训练

![基本思想 · 图 4](assets/fig-017.png)

给定真实数据分布中的一个样本 $x_0$ ，模型根据随机选择的时间步 $t$ ，向 $x_0$ 中加入不同程度的随机噪声，通常 $t$ 越大，加入的噪声越多，得到的 $x_t$ 就越接近纯噪声：

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,\qquad\epsilon\sim\mathcal N(0,I)
$$

这里的 $\epsilon$ 不是“第 $t$ 步刚加入的一小部分噪声”，而是从 $x_0$ 变成 $x_t$ 的累计等效噪声。模型的训练目标是：给定 $x_t$ 和 $t$ ，预测其中的累计噪声 $\epsilon$ 。对于一个训练样本，因为真实的 $x_0$ 和加入的真实噪声 $\epsilon$ 都是已知的，所以可以通过：

$$
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon}{\sqrt{\bar\alpha_t}}
$$

准确恢复原来的 $x_0$ 。但模型最终学习到的并不是“记住每张图片具体加入了什么噪声”，而是：看到一个处于噪声等级 $t$ 的 $x_t$ 时，判断真实图像分布大概位于哪个方向。

为什么让网络预测 $\epsilon$ 而不是直接图像？

DDPM 论文发现，如果让神经网络直接去预测复杂的图像均值 $\mu_\theta$ ，网络很难训练，生成效果较差；而如果让网络去预测高斯噪声 $\epsilon_\theta$ （即 $\mathcal L_{\text{simple}}$ 损失函数），网络的优化目标变成了类似传统去噪自编码器（Denoising Autoencoder）的形式，训练极其稳定，生成的图像质量也大幅提升。

模型推理

![基本思想 · 图 5](assets/fig-020.png)

推理阶段从纯噪声开始： $x_T\sim\mathcal N(0,I)$ 。模型会根据 $x_T$ 预测其中的噪声。但是，这时候不能简单地通过一次减法得到最终的 $x_0$ 。原因不是公式失效，而是推理时并不存在一张预先确定的 $x_0$ ，也不存在一份真实、可被准确找回的噪声，我们只有随机生成的 $x_T$ 。同一个 $x_t$ 可能由许多不同的“干净图像 + 噪声”组合得到，所以模型无法确定唯一的 $x_0$ 。它只能根据训练数据判断：在所有可能产生当前 $x_t$ 的干净图像中，它们平均位于什么方向？

因此：

$$
\hat x_0\approx\mathbb E[x_0\mid x_t]
$$

也就是说， $\hat x_0$ 是根据当前 $x_t$ 对干净图像作出的平均估计，不一定是一张真实、清晰的最终图像。

一个通俗例子：

假设我们看到一个模糊的“蓝色眼睛的猫” $x_t$ ，它可能来自：

一只红色眼睛的猫，加上某种干扰；

一只蓝色眼睛的猫，加上较少干扰；

一只绿色眼睛的猫，加上另一种干扰。

仅根据当前的 $x_t$ ，我们无法确定原始猫的眼睛究竟是什么颜色。但是，模型见过大量猫的图片，因此可以判断：当前这个 $x_t$ 大概率应该朝“某种合理的猫”的方向变化，而不是朝汽车或建筑的方向变化。

DDPM 不会直接把模型预测的全部噪声一次性减掉，而是利用这个预测计算当前的一小步：

$$
x_{t-1}=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)+\sigma_t z
$$

- 模型预测的 $\epsilon_\theta$ ：告诉我们干净图像大概在哪个方向；
- 公式中的系数 $\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}$ ：控制这一步应该前进多远；
- $\mu_\theta=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)$ ：表示按照当前判断，最平均、最可能到达的位置；
- $\sigma_t z$ ：让我们在这个位置附近真正采样一个具体结果。

因此：模型预测完整的去噪方向，采样公式决定当前只沿该方向前进一步。

到达 $x_{t-1}$ 后，模型再根据这个噪声更少的新状态重新预测方向。不断重复：

$$
x_T\to x_{T-1}\to\cdots\to x_1\to x_0
$$

越往后，模型看到的图像信息越清楚，对最终图像方向的判断也越准确。

#### 前向和反向（Forward and Reverse）

DDPM 包含两个主要的过程：前向加噪过程（Forward Process）和反向去噪过程（Reverse Process）

前向过程（Forward Process）：不断加噪。

给定真实数据分布中的一个样本 $x_0$ ，我们在 $T$ 个时间步内不断向其中添加微小的高斯噪声，直到图像完全变成一个纯高斯噪声 $x_T$ 。

反向过程（Reverse Process）：去噪生成。

反向过程的目标是从纯高斯噪声 $x_T\sim\mathcal N(0,I)$ 开始，一步步预测并剔除噪声，最终恢复出真实图像 $x_0$ 。

因为真实的条件概率分布 $q(x_{t-1}\mid x_t)$ 无法直接求解，我们使用一个神经网络（通常是 U-Net）来参数化近似它：

$$
p_\theta(x_{t-1}\mid x_t)=\mathcal N(x_{t-1};\mu_\theta(x_t,t),\Sigma_\theta(x_t,t))
$$

在 DDPM 中，协方差矩阵 $\Sigma_\theta(x_t,t)$ 通常被设为固定值（如 $\sigma_t^2 I=\beta_t I$ ），因此网络的核心任务是预测均值 $\mu_\theta(x_t,t)$ ，或者等价地去预测在 $x_t$ 中包含的噪声 $\epsilon$ 。

#### 损失函数（Loss Function）

首先从真实数据分布中采样一张图像：

$$
x_0\sim q_{\text{data}}(x_0)
$$

然后随机选择时间步 $t$ ，采样高斯噪声： $\epsilon\sim\mathcal N(0,I)$ 。利用前向扩散过程的闭式公式，直接得到噪声图像：

$$
x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon
$$

其中， $t$ 越大， $\bar\alpha_t$ 通常越小， $x_t$ 中保留的原始图像信息越少。这里的 $\epsilon$ 可以看作从 $x_0$ 到 $x_t$ 的累计等效噪声，它等价地概括了前面所有逐步加噪操作，而不是仅表示第 $t$ 步加入的噪声。模型接受 $x_t$ 和 $t$ ，预测：

$$
\epsilon_\theta(x_t,t)
$$

并最小化：

$$
\mathcal L=\mathbb E\left[\left\Vert\epsilon-\epsilon_\theta(x_t,t)\right\Vert^2\right]
$$

对于单个训练样本，如果知道真实噪声 $\epsilon$ ，可以代数地恢复原始图像：

$$
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon}{\sqrt{\bar\alpha_t}}
$$

但模型并不是在记忆每个样本使用的具体噪声。MSE 训练的理论最优解是：

$$
\epsilon_\theta(x_t,t)=\mathbb E[\epsilon\mid x_t,t]
$$

因此，模型实际上学习的是：给定当前噪声状态 $x_t$ ，数据分布大致位于哪个方向。这也等价于学习噪声分布的 score，并间接学习反向扩散过程。

通过噪声预测可以构造：

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t,t)}{\sqrt{\bar\alpha_t}}
$$

在理想的 MSE 模型下，它对应于：

$$
\hat x_0\approx\mathbb E[x_0\mid x_t]
$$

所以 $\hat x_0$ 更准确地说是当前噪声水平下对干净图像的条件均值估计，而不一定是一个真实、清晰的数据样本。

#### 推理/采样过程 (Sampling)

在生成阶段，我们无法并行，必须从 $t=T$ 开始一步一步倒推到 $t=0$ ：

1. 从标准高斯分布中采样一个纯噪声 $x_T\sim\mathcal N(0,I)$ ；
2. For $t=T,T-1,\ldots,1$ do：
   - 采样一个随机高斯噪声 $z\sim\mathcal N(0,I)$ （若 $t=1$ ，则 $z=0$ ）；
   - 根据模型预测的噪声，计算上一步的图像 $x_{t-1}$ ：

$$
x_{t-1}=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)+\sigma_t z
$$

5. End For

返回 $x_0$ （输出最终生成的清晰图像）

<details>
<summary><strong>预测均值和噪声的关系</strong></summary>

$\mu_\theta(x_t,t)=\frac1{\sqrt{\alpha_t}}\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)$

这个公式揭示了 $\mu_\theta(x_t,t)$ 与 $\epsilon$ 之间的绝对相关性：

1. 数学上的等价性：预测均值 $\mu_\theta$ 和预测噪声 $\epsilon_\theta$ 在数学上是一一对应的。预测出了图像中包含的噪声，就等于预测出了去噪后的图像均值。
2. 推理时的直观解释：在采样阶段，我们已知 $x_t$ （当前的模糊图片），网络帮我们指出了这里面藏了多少噪声 $\epsilon$ 。我们将 $x_t$ 减去这个噪声的加权变换，其实就是物理上把噪声从当前图片中剔除掉一部分，从而得到了下一步更加清晰的图像均值。

</details>

### SD Pipeline

![SD Pipeline · 图 6](assets/fig-039.png)

SD 1.5 的生成管线主要由以下四个核心部分组成：

#### 文本条件生成部分 (User Prompt & CLIP Text Encoder)

- 输入： 用户输入的文本提示词（User Prompt），例如图中的 "An astronaut riding a horse"（一个骑马的宇航员）。

- 核心组件：Frozen CLIP Text Encoder（冻结的 CLIP 文本编码器）。

- 它做什么： 将人类的自然语言转化为计算机能够理解的数学向量。

- 它由什么构成： 在 SD 1.5 中，它由一个包含 12层 Transformer 编码器 组成的神经网络构成（使用 OpenAI 的 CLIP ViT-L/14 模型，但在训练和推理时其权重被“冻结”，不再改变）。

- 输出： 转换后得到一个形状为 $77\times768$ 的文本嵌入向量（text embeddings）。

#### 潜空间初始状态 (Latent Seed)

- 核心组件/输入：Latent Seed（潜空间种子）。

- 它做什么： 提供图像生成的“创意随机性”。管线开始时，会生成一个符合标准正态分布（高斯噪声 $\sim\mathcal N(0,1)$ ）的纯随机噪声矩阵。

- 输出： 一个大小为 $64\times64$ 的潜空间噪声特征图（ $64\times64$ latents）。这就是未来图像的雏形，但此时它还只是纯粹的杂色。

#### 潜空间去噪循环核心 (U-Net & Scheduler)

这是整个管线最核心的迭代循环部分，在图中表现为中间的闭环结构。

- 核心组件 A：Text conditioned latent UNet（文本条件潜空间 U-Net）。

- 它做什么： 它是整个模型的核心“大脑”。在每个时间步，它结合右侧输入的文本嵌入向量（ $77\times768$ ），去预测左侧输入的 $64\times64$ 潜空间特征图里包含了多少“噪声”。

- 它由什么构成： 这是一个大约 8.6 亿参数的 跨注意力 U-Net（Cross-Attention U-Net）。它由交替拼接的 CNN 残差块（ResNet Blocks，负责处理图像空间结构） 和 交叉注意力/自注意力模块（Spatial Transformers，负责让图像和文本进行语义对齐） 构成。

- 核心组件 B：Scheduler algorithm "reconstruct"（调度器算法“重构”）。

- 它做什么： 负责管理去噪的步长。U-Net 预测出噪声后，调度器会计算并“减去”一部分噪声，从而逐步重构出清晰的特征。

- 它由什么构成： 它不是一个神经网络，而是一个 数学求解器算法（常见的有 DDIM,DDPM 等）。

- 循环机制（repeat $N$ scheduler steps）：

  - $64\times64$ 的噪声输入 U-Net $\to$ 结合文本向量 $\to$ U-Net 预测噪声 $\to$ 调度器减去噪声得到稍微清晰一点的特征 $\to$ 重新送回 U-Net。

  - 这个过程会重复 $N$ 次（通常为 20~50 步）。

- 最终输出： 经过 $N$ 次循环后，最终输出一个完全去噪、充满文本语义信息的 $64\times64$ 条件潜空间特征图（ $64\times64$ conditioned latents）。

#### 图像解码输出部分 (VAE Decoder)

> Auto-Encoding Variational Bayes<br>
> 阿姆斯特丹大学 (2022)

- 核心组件：Variational Autoencoder Decoder（变分自编码器解码器，简称 VAE Decoder）。

- 它做什么： 负责“放大与降维还原”。因为之前所有的计算都是在 $64\times64$ 的低维潜空间进行的（为了节省显存和计算量），VAE 解码器的任务就是把这个高精度的 $64\times64$ 潜空间特征图放大 8 倍，还原成肉眼可见的像素图像。

- 它由什么构成： 由一系列 转置卷积层（Upsampling Convolutions） 和 残差卷积块（Residual Blocks） 组成的生成式网络。

- 最终输出： 一张符合用户提示词、分辨率为 $512\times512$ 的像素级最终图像。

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

![Flow matching · 图 7](assets/fig-046.png)

|训练步骤|扩散模型 (Diffusion Models)|流匹配 (Flow-Matching)|
|---|---|---|
|1. 目标数据|获取一张真实图像： $X_1\sim\mathrm{data}$ |获取一张真实图像： $X_1\sim\mathrm{data}$ |
|2. 时间与噪声|采样时间步： $t\sim U(0,1)$ |采样时间步和噪声： $t\sim U(0,1),\quad X_0\sim\mathcal N(0,1)$ |
|3. 加噪 / 插值|前向扩散（Forward Diffusion）：利用方差规则（ $\alpha_t$ ）创建含噪版本： $X_t=\sqrt{\alpha_t}X_1+\sqrt{1-\alpha_t}\epsilon$ |线性插值（Interpolate）：通过直线路径直接连接噪声和数据： $X_t=(1-t)X_0+tX_1$ |
|4. 真实标签目标|预测的目标是注入的随机噪声： $\epsilon$ |计算真实速度（GT Velocity）：目标是从噪声指向数据的方向向量： $v(X_t,t)=X_1-X_0$ |
|5. 模型预测|预测噪声：神经网络尝试猜测在时间步 $t$ 时添加的噪声： $\hat\epsilon=\mathrm{model}(X_t,t)$ |预测速度：神经网络尝试猜测向量的方向： $\hat v=\mathrm{model}(X_t,t)$ |
|6. 损失函数|噪声的 L2 损失： $\mathcal L=\Vert\hat\epsilon-\epsilon\Vert_2$ |速度的均方误差（MSE）损失： $\mathcal L=\mathrm{MSE}(\hat v,v)$ |

扩散模型 (Diffusion Models — SDE 框架)

- 数学基础： 受随机微分方程（SDE）控制：

$$
dx_t=v(x_t,t)dt+g(t)dw_t
$$

- 生成执行：

- 采样随机噪声： $X_0\sim\mathcal N(0,1)$ 。
- 在固定的 $T$ 个时间步内，使用离散公式对 $t\in(0,1]$ 执行逆向扩散（Backward Diffusion）：

$$
X_{t+1}=\frac1{\sqrt{\alpha_t}}\left(X_t-\sqrt{1-\alpha_t}\epsilon\right)
$$

- 特点： 本质上是随机的（在采样步骤中会重新加入随机噪声成分以平滑轨迹）。

流匹配 (Flow-Matching — ODE 框架)

- 数学基础： 受确定性常微分方程（ODE）控制：

$$
dx_t=v(x_t,t)dt
$$

- 生成执行：

- 采样随机噪声： $X_0\sim\mathcal N(0,1)$ 。
- 使用现成的常微分方程求解器（ODE Solver）对预测的速度场进行从 0 到 1 的积分。求解器会评估 $v$ 并采用自适应步长来计算出最终的清晰图像：

$$
X_1=X_0+\int_0^1 v(X_t,t)dt
$$

- 特点： 完全确定性。由于路径被优化为了直线（如插值步骤 $X_t=(1-t)X_0+tX_1$ 所示），先进的数值求解器只需极少的步数就能完成该积分，从而比传统扩散模型的逆向调度大幅缩减生成时间。

#### Reflow

> Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow<br>
> 德克萨斯大学奥斯汀分校 (2022)

![Reflow · 图 8](assets/fig-054.png)

#### Flow Matching 的问题

在训练阶段，模型采用的是随机配对机制。这意味着同一个高斯噪声样本 $x_0$ ，在第 50 个 Batch 中可能会被配对给一张“狗”的图片，而在第 500 个 Batch 中又会被配对给一张“汽车”的图片。

面对这种随机且相互冲突的配对，神经网络为了最小化训练损失，不得不对这些交叉的条件向量场进行取平均（Averaging）。

这种“均值混乱”导致了以下问题：

- 轨迹弯曲： 模型学到的边际速度场无法保持直线，而是呈现出弯曲、纠缠的轨迹（Trajectories）。

- 数学上的低效： 弯曲的路径意味着在推理生成时，常微分方程（ODE）求解器必须采用非常小的步长、走很多弯路才能生成一张清晰的图片，导致计算效率极低。

![Flow Matching 的问题 · 图 9](assets/fig-056.png)

![Flow Matching 的问题 · 图 10](assets/fig-057.png)

#### Rectified Flow 的解决方式

Rectified Flow 正是为了解决这种由随机配对带来的轨迹弯曲而诞生的。它通过一个非常优雅的重耦合（Re-coupling）步骤，彻底消除了路径交叉。

阶段一：用“弯曲模型”生成确定性样本

首先，我们照常训练一个标准的、路径有些许弯曲和混乱的模型（称为 1-Rectified Flow）。接着，我们给这个模型输入一个特定的高斯噪声 $x_0$ 。它会沿着之前学到的那些顺滑分叉但略带弯曲的“隐空间公路”一路前行，最终在 $t=1$ 时输出一个具体且特定的图像（例如，一张白猫的图片 $\hat x_1$ ）。

阶段二：锁定配对，拒绝随机（2-Rectified Flow）

在接下来的新一轮训练（称为 2-Rectified Flow）中，Rectified Flow 做出了最关键的改变——将它们强行锁定（Lock them together）。模型向神经网络下达了绝对的指令：“从现在开始，这个特定的高斯噪声 $x_0$ ，有且仅能与这张特定的白猫图片 $\hat x_1$ 进行配对。”

![Rectified Flow 的解决方式 · 图 11](assets/fig-060.png)

更详细的流程可以参考教程：<https://diffusion.fyi/tutorials/flow-matching>

### ViT Patchify

> Learning Transferable Visual Models From Natural Language Supervision<br>
> OpenAI (2021)<br>
> 图像和文本大统一的根基

![ViT Patchify · 图 12](assets/fig-061.png)

对于标准 ViT 来说，通过使用 16 x 16 像素的 patch，图像首先会被转换成一串 patch token，类似于文本 Transformer 中的单词 token。

假设输入图像大小为 224 x 224 x 3 。当 patch size 为 16 x 16 时，ViT 会把图像切分成互不重叠的 patch：

```text
224 / 16 = 14  # 每一边有 14 个 patch
14 x 14 = 196  # 共有 196 个 patch
16 x 16 x 3 = 768  # 每个 patch 包含 768 原始像素值数量
```

所以 patch 序列最终变成 (196, 768) 。

问题 1：patch 是如何切分的？

在 原始/常见的 ViT 中，patch 切分是直接在原始图像上完成的。每个 patch 会被展平，然后通过一个可学习的线性投影层，转换成 embedding。

目前，patch embedding 这一步也经常会用 Conv2D 来实现，例如：

```text
Conv2D(
  in_channels=3,
  out_channels=embed_dim,
  kernel_size=16,
  stride=16
)
```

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

$$
x\in\mathbb R^{B\times N\times D}
$$

其中：

- $B$ ：批量大小 (Batch Size)
- $N$ ：Token 数量 (Number of Tokens)
- $D$ ：隐藏维度或特征维度 (Hidden/Feature Dimension)

LayerNorm 通常对最后一个维度 $D$ 进行归一化。对于单个 Token $x\in\mathbb R^D$ ，LayerNorm 首先计算其均值和方差：

$$
\mu=\frac1D\sum_{d=1}^D x_d,\qquad \sigma^2=\frac1D\sum_{d=1}^D(x_d-\mu)^2
$$

然后对每一个特征进行标准化（Standardization）：

$$
\hat x_d=\frac{x_d-\mu}{\sqrt{\sigma^2+\epsilon}}
$$

可学习参数的形状为： $\gamma,\beta\in\mathbb R^D$ 。它们会广播（Broadcast）到批量维度和 Token 维度上：

```text
x:     [B, N, D]
γ:           [D]  → broadcast to [B, N, D]
β:           [D]  → broadcast to [B, N, D]
output: [B, N, D]
```

最终的输出为：

$$
y_d=\gamma\hat x_d+\beta
$$

如果没有 $\gamma$ 和 $\beta$ ，LayerNorm 将始终产生标准化后的激活值。虽然这提高了数值稳定性，但限制了模型的表达能力。通过引入这两个仿射变换参数（Affine Parameters），模型可以学习到最合适的输出分布。因此，LayerNorm 负责稳定输入，而 $\gamma$ 和 $\beta$ 则负责恢复表现的灵活性。

#### Adaptive LayerNorm

普通的层归一化（LayerNorm）对每个 Token 的隐藏特征进行归一化：

$$
\mathrm{LN}(x)=\frac{x-\mu(x)}{\sqrt{\sigma^2(x)+\epsilon}}
$$

它通常应用学习到的、固定的缩放（Scale）和位移（Shift）参数：

$$
y=\gamma\odot\mathrm{LN}(x)+\beta
$$

在这里， $\gamma$ 和 $\beta$ 对每个样本都是相同的。自适应层归一化（Adaptive LayerNorm，简称 adaLN）则让缩放和位移参数依赖于一个条件向量（Conditioning Vector） $c$ ：

$$
\mathrm{adaLN}(x,c)=(1+\gamma(c))\odot\mathrm{LN}(x)+\beta(c)
$$

#### DiT block

![DiT block · 图 13](assets/fig-072.png)

DiT 中的条件由时间步（Timestep）嵌入和类别（Class）嵌入组合而成：

$$
c=\mathrm{TimeEmbed}(t)+\mathrm{ClassEmbedding}(y)
$$

随后，一个多层感知机（MLP）将 $c$ 转换为调制参数（Modulation Parameters）：

$$
(\gamma,\beta,\alpha)=\mathrm{split}(\mathrm{MLP}(c),3)
$$

其中，门控参数（Gate） $\alpha$ 用于控制注意力（Attention）分支或 MLP 分支对残差流（Residual Stream）的影响强度。模块结构如下：

$$
h'=h+\alpha_{\mathrm{attn}}\cdot\mathrm{Attention}(\mathrm{adaLN}(h,c))
$$

$$
h_{\mathrm{out}}=h'+\alpha_{\mathrm{mlp}}\cdot\mathrm{MLP}(\mathrm{adaLN}(h',c))
$$

论文对标准 Transformer 模块的变体进行了实验，这些变体通过自适应层归一化、交叉注意力（Cross-Attention）以及额外的输入 Token 来引入条件控制。实验表明，自适应层归一化-零初始化的效果最好：

![DiT block · 图 14](assets/fig-075.png)

在 adaLN-Zero 机制中，调制的输出在初始化时会被设为特定值，使得每个残差块在训练初期近似地表现为一个恒等映射（Identity Function）。这种设计极大地提升了训练大规模扩散Transformer（Diffusion Transformers）时的稳定性。

<details>
<summary><strong>Cross-attention vs. AdaLN</strong></summary>

为什么通过 adaLN 引入条件控制行之有效？

1. 经过调制后，adaLN 生成的参数形状为

$\gamma(c),\beta(c)\in\mathbb{R}^{B\times D}$

所以，不同的样本 $b$ 、不同的特征 $c$ 有不同的调制方式，一个样本内的所有 image token $n$ 都接收相同的缩放和偏移向量。Transformer 的特征维度通常代表特定的概念，例如纹理、边缘、形状或语义属性。条件向量可以通过放大、抑制或偏移这些特征通道来发挥作用：

- $\gamma_d(c)>0$ ⇒ strengthen feature channel $d$
- $\gamma_d(c)<0$ ⇒ suppress feature channel $d$

例如，面对“狗”这一类别条件时，adaLN 可以强调对动物结构和毛发有用的特征通道。

2. 条件能够直接作用于每一个 Transformer 模块条件信息，不需要与特定的图像块匹配，可以对每个image token 都做同样的调制。此外，时间步信息可以直接告诉整个网络当前的隐变量（Latent）有多大的噪声。

Cross-Attention 更适合结构化的序列信息

一个 Prompt 通常包含多个 Token，例如：

"a red bird sitting on a wooden branch"

不同的图像 Patch 可能需要不同的文本信息：

```text
属于“鸟”区域的 Token 会注意力集中在词语 “bird” 上；
与颜色相关的 Token 会注意力集中在词语 “red” 上；
背景区域的 Token 则会注意力集中在词语 “wooden branch” 上。
```

交叉注意力允许图像 Token $i$ 检索不同的文本 Token 混合，相比之下，adaLN 通常会将条件压缩为全局的调制向量，这可能会丢弃 Token 级别的关系以及细粒度的对齐信息。且如果条件本质上是一个全局向量，那么就只有一个 key/value token，attention 就只有 1。

</details>

### T5

> Exploring the Limits of Transfer Learning with a Unified  Text-to-Text Transformer<br>
> Google (2023)

T5 代表 Text-to-Text Transfer Transformer，其核心理念是将每一个自然语言处理（NLP）问题都视为一个“文本到文本（text-to-text）”的问题。与针对不同任务（如标记分类或回归）使用特定输出头的架构不同，T5 将文本字符串作为输入，并经过训练产生一个新的文本字符串作为输出。它所涵盖的所有任务——包括翻译、问答和分类——都被转化为向模型馈送输入文本，并训练其生成某种目标文本的形式。这使得模型能够在极其多样的任务集上，使用完全相同的模型结构、损失函数和超参数等。

![T5 · 图 15](assets/fig-080.png)

模型结构（Model Structure）：

T5 的架构由两个截然不同的层堆栈组成：编码器（Encoder）和解码器（Decoder）。T5 采用了最初为序列到序列（sequence-to-sequence）问题设计的标准编码器-解码器Transformer 架构。T5 的基线模型（T5-Base）在编码器和解码器中各包含 12 个块（Blocks），而 T5-XXL 模型在编码器和解码器中则各包含 24 个块。

预训练（Pre-training）：

在预训练阶段，T5 采用了一种无监督的“片段破坏”（Span Corruption，或称去噪）目标。它从 C4 语料库中提取一段未标记的文本，并随机丢弃其中 15% 的标记（Tokens）。任何被丢弃的连续标记片段都会被一个唯一且单独的哨兵标记（Sentinel Token，例如 `<X>` 、`<Y>` ）所替代。

示例：

- 原始文本（Original Text）："Thank you for inviting me to your party last week ."

- 处理后的输入（Processed Input）："Thank you `<X>` me to your party `<Y>` week ." （在此示例中，哨兵标记 `<X>` 替代了连续片段 "for inviting" ，而 `<Y>` 替代了 "last" ）。

- 目标输出（Decoder 目标输出）： 目标序列由这些被丢弃的片段（并由哨兵标记隔开）以及一个用于标记结束的最终哨兵标记组成：`<X>` for inviting `<Y>` last <Z> 。

微调（Fine-tuning）：

为了针对特定的监督任务微调模型，你只需要在输入序列前添加一个特定任务的文本前缀（Task-Specific Text Prefix），以指示所需的具体操作。

例如，为了对翻译任务进行模型微调，输入序列将被格式化为："translate English to German: That is good." 。

模型通过编码器处理该前缀和输入内容，而解码器则通过强制教学（Teacher Forcing）进行训练，以输出原始的目标文本（例如："Das ist gut." ）。

在 FLUX.1 中，仅使用了 T5-XXL 模型预训练的编码器（Encoder）模块，而解码器（Decoder）模块则被完全舍弃。

### Flux Pipeline

![Flux Pipeline · 图 16](assets/fig-083.png)

与普通的扩散模型（Diffusion Models）一样，Flux 在对带有噪声的隐变量 $z_t$ 进行预处理后，模型会在隐空间（Latent Space）中对其进行迭代优化。最终优化完成的 $z_0$ （=隐藏状态 $0$ ）将使用预训练好的 VAE 解码器（Decoder）解码为一张 RGB 图像。

![Flux Pipeline · 图 17](assets/fig-084.png)

#### 16 通道自编码器 (VAE)

前几代扩散模型（如 Stable Diffusion 1.5 和 SDXL）使用的是 4 通道的变分自编码器（VAE）。而 FLUX.1 则采用了定制的、从头开始训练的 16 通道 VAE。

#### Patchify

模型接收到的原始噪声张量形状为 $(B,16,H_{\mathrm{latent}},W_{\mathrm{latent}})$ ，其中 $B$ 是批量大小（Batch Size）， $16$ 代表 VAE 的通道数。FLUX.1 采用 $2\times2$ 的 Patch 大小（Patch Size） 将空间维度展平为 Token。通过一种入门级的序列化格式，它对张量进行了如下重排（Reshape）：

$$
\mathrm{Rearrange}:(B,16,H,W)\to\left(B,\frac H2\times\frac W2,16\times2\times2\right)
$$

该操作将二维的空间网格压缩成了一个一维的 Token 序列。每个 Patch 的特征维度变成了 $16\times2\times2=64$ 。

问题：为什么 Patch 大小是 2？

通常的ViT patch size 是 16 x 16 pixels，但 FLUX 的 Patchify 作用于 VAE 输出表征，不是原始图像 pixel，所以会小很多。

#### 双文本编码器 (Dual Text Encoders)

为了在宏观构图与微观细节之间取得完美的平衡，FLUX.1 并行运行了两个不同的文本编码器：

- T5： 提供密集的（针对每个 Token 的）嵌入表示，称为编码器隐藏状态（Encoder Hidden States）。

- CLIP： 提供池化后的嵌入表示（即整个 Prompt 对应一个统一的向量，类似于 CLS 嵌入），称为池化投影（Pooled Projection）。

#### Double-Stream Blocks (MM-DiT)

> Scaling Rectified Flow Transformers for High-Resolution Image Synthesis<br>
> Stability AI (2024)

![Double-Stream Blocks (MM-DiT) · 图 18](assets/fig-088.png)

#### Joint multimodal attention

MM-DiT 对文本和图像采用了独立的注意力投影（Attention Projections）：

```text
image tokens → Q_img, K_img, V_img
text tokens  → Q_txt, K_txt, V_txt

Q_img, K_img, V_img ∈ [B, N_img, D] or [B, H, N_img, d]
Q_txt, K_txt, V_txt ∈ [B, N_txt, D] or [B, H, N_txt, d]
```

生成的 $Q/K/V$ 张量会在 Token/序列维度上进行拼接（Concatenate），从而组合在一起进行注意力计算。因此，拼接后的输出 $Q/K/V_{\mathrm{joint}}$ 的维度将变为 $[B,N_{\mathrm{txt}}+N_{\mathrm{img}},D]$ 。接着，在组合后的序列上统一计算注意力。

在注意力计算完成后，输出会沿着序列维度 Split，以获得更新后的图像 Token 和文本Token：

```text
out_txt = out[:, :N_txt, :]       → [B, N_txt, D]
out_img = out[:, N_txt:, :]       → [B, N_img, D]
```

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

|Double-Stream|先拼接的 Single-Stream|
|---|---|
|文本和图像使用不同的 Q/K/V 参数|文本和图像共享 Q/K/V 参数|
|可以分别适配两种模态的特征分布|要求一套投影同时处理两种模态|
|通常还分别使用归一化、调制和输出投影|通常共享大部分 Transformer 参数|
|参数量和计算稍多|更简单、更节省参数|

文本特征和图像特征虽然维度相同，但其含义和分布并不相同。例如：

- 文本 Token 表示词语和语义关系；

- 图像 Token 表示空间区域、纹理和视觉结构。

使用独立的投影，相当于允许模型分别学习：

> 文本中的什么信息适合作为 Query、Key、Value？<br>
> 图像中的什么信息适合作为 Query、Key、Value？

经过各自的转换之后，再把它们放进同一个注意力空间进行交互。

</details>

#### RMSNorm for Q & K

在为图像和文本分别生成独立的 $Q/K/V$ 之后，模型会执行类似如下的操作：

```text
Q_img = RMSNorm(Q_img)
K_img = RMSNorm(K_img)
Q_txt = RMSNorm(Q_txt)
K_txt = RMSNorm(K_txt)
```

$$
\mathrm{RMS}(x)=\sqrt{\frac1n\sum_{i=1}^n x_i^2+\epsilon}
$$

$$
y_i=\frac{x_i}{\mathrm{RMS}(x)}\cdot\gamma_i
$$

其中 $\gamma_i$ 是一个可学习的缩放参数。这样做的核心原因是为了稳定注意力分数（Attention Scores）。由于文本 Token 和图像 Token 来自截然不同的分布，它们的数值通常不在同一个数量级（Scale）上。因此，这一设计旨在防止某一模态因为其 $Q/K$ 的模长（Norm）更大而主导整个注意力机制。

#### Adaptive modulation

在 MM-DiT 中，自适应调制通常分别应用于文本流和图像流：

1. 对于图像流：scale_img, shift_img, gate_img = MLP_img(c)

2. 对于文本流：scale_txt, shift_txt, gate_txt = MLP_txt(c)

通过这种方式，随着扩散过程（Diffusion Process）的推进，文本流和图像流可以受到截然不同的精细化控制。

#### Single-Stream Blocks

![Single-Stream Blocks · 图 19](assets/fig-094.png)

Single-Stream 的输入：

```text
input x: [text tokens ; image tokens]      shape: (B, Ltxt + Limg, H)
```

FLUX 的单流模块（SingleStreamBlock）并没有像标准 Transformer 那样使用独立的注意力（Attention）和多层感知机（MLP）子层，而是采用了一种融合映射（Fused Projection）的方式：

```text
qkv, mlp = linear1(x_mod)
```

这一步同时创建了：

- Q：注意力 Query

- K：注意力 Key

- V：注意力 Value

- MLP 分支：前馈网络（Feed-forward）特征

因此，该模块能够并行（In Parallel）地计算注意力以及类似于 MLP 的特征变换。

随后，注意力输出与 MLP 输出会被拼接（Concatenate）在一起：

```text
combined = concat(attn, mlp_out)
```

最后，通过一个最终的线性层（Linear Layer）将其映射回 Transformer 的特征宽度：

```text
update = linear2(combined)
```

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

![模型架构 · 图 20](assets/fig-099.png)

语言侧选用任意 LLM（LLaVA 选择 Vicuna），视觉侧使用预训练的 CLIP ViT-L/14 作为 vision encoder。CLIP 输出图像特征 $Z_v=g(X_v)$ ，然后通过一个可训练的线性矩阵 W 投影到 LLM 的词嵌入空间，得到视觉 token： $H_v=W\cdot Z_v$ 。这样图像特征就可以像文本 token embedding 一样被送入语言模型，这个连接器就类似一个简单的视觉到语言空间适配器。

```text
LLaVA 图像处理流程
Image: (B, 3, 224, 224)
        ↓ CLIP ViT-L/14
Raw CLIP output: (B, 257, 1024)
        ↓ remove CLS
Patch features: (B, 256, 1024)
        ↓ visual projector
Visual tokens: (B, 256, Dllm)
        ↓
Inserted into the language-model sequence
```

### 训练流程

Stage 1：Feature Alignment 预训练

目标是让 CLIP 图像特征和 LLM 词嵌入空间对齐。论文使用过滤后的 CC3M 595K image-text pairs，把每个图文对转成单轮 instruction-following 样本：用户要求模型简要描述图片，答案是原始 caption。

这一阶段：

```text
冻结 CLIP vision encoder
冻结 Vicuna / LLM
只训练 projection matrix W
```

论文把这一阶段解释为：给冻结的 LLM 训练一个“兼容的视觉 tokenizer”。

Stage 2：Visual Instruction Tuning / End-to-End Fine-tuning

第二阶段使用论文构造的 LLaVA-Instruct-158K 数据，包括三类数据：

|数据类型|数量|作用|
|---|---|---|
|Conversation|58K|多轮视觉对话|
|Detailed description|23K|详细图像描述|
|Complex reasoning|77K|需要逻辑推理的视觉问答|

论文说这些数据来自 COCO 图像，利用 caption 和 bounding box 作为文字化视觉上下文，再让 GPT-4 生成 instruction-following 数据。

这一阶段：

```text
CLIP vision encoder 仍然冻结
继续训练 projection layer W
同时 fine-tune LLM 参数 φ
```

也就是训练参数变成 θ = {W, φ} 。

<details>
<summary><strong>GPT-4 生成数据时看到了什么？</strong></summary>

GPT-4 没有接收图像像素，而是接收图像的文字化代理表示：

```text
COCO captions
+
物体类别和 bounding boxes
```

例如，一张实际 COCO 图像可能包含一个人在滑滑板。提供给 GPT-4 的内容大致是：

```text
Captions:
1. A man is riding a skateboard down a street.
2. A person performs a trick on a skateboard.
3. A skateboarder is jumping near a sidewalk.
Objects and bounding boxes:
person: [0.18, 0.12, 0.55, 0.90]
skateboard: [0.31, 0.71, 0.68, 0.87]
car: [0.70, 0.30, 0.94, 0.65]
```

GPT-4 根据这些文本信息，推断：

- 图像中有哪些物体。

- 物体大致位于什么位置。

- 物体之间可能有什么关系。

- 可以针对这张图提出什么问题。

- 可以生成什么样的详细回答或推理回答。

所以数据生成过程是：

```text
真实图像
   ↓ 已有 COCO/检测标注
captions + bounding boxes
   ↓ 转换成文本 prompt
text-only GPT-4
   ↓
instruction-response 数据
```

</details>

<a id="part-5"></a>

## Qwen2.5-VL (2025)

> Qwen2.5-VL Technical Report<br>
> Alibaba (2025)<br>
> Code in transformers library<br>
> 视觉+文本多模态

![Qwen2.5-VL (2025) · 图 21](assets/fig-108.png)

```text
Vision Encoder
图片：（3, H=224, W=224)；视频：（F=16，3, 224, 224)
    ↓ 时域分组
输入：(T, 2, 3, 224, 224)
对于图像 T=1，对于视频 T=8
    ↓ patchify
将每个时间分组划分为 14×14 的空间 Patch
shape: (T, 224/14=16, 224/14=16, 3, 2, 14, 14)
时空 Patch 的总数为：Npatch = T × 16 × 16
    ↓ reorder
由于后续 Vision-Language Merger 会合并空间相邻的 2 × 2 patch，
预处理器提前改变 patch 的序列排列，
这个步骤只改变 Patch 的排列顺序，不执行特征融合，也不会减少 Patch 数量
shape: (Npatch, 3, 2, 14, 14)
    ↓ 进行 Conv3D Patch 投影
Conv3D(
in_channels  = 3
out_channels = 1280
kernel_size = (2, 14, 14)
stride      = (2, 14, 14)
bias        = False
)
shape: (Npatch, 1280, 1, 1, 1)
    ↓ flatten + RoPE
带有对应的 2D RoPE 位置信息的输入
shape: (Npatch, 1280)
    ↓ 32-layer ViT
Window Attention + Full Attention
shape: (Npatch, 1280)
    ↓ reshape
直接通过 reshape 将空间相邻的 2×2 Patch 特征组织成组
这里不需要再次执行空间重排序，因为相应的 Patch 排列已经在 Conv3D 之前完成
shape: (Npatch/4, 2, 2, 1280)
    ↓ merge
执行 RMSNorm，并拼接每组中的四个空间特征向量
shape: (Npatch/4, 4 × 1280 = 5120)
    ↓ MLP
视觉—语言合并器（Vision-language merger）MLP
    Linear(5120 → 5120)
    GELU
    Linear(5120 → LLM hidden size)
shape: (Npatch/4, LLM hidden size)
    ↓ insert
将这些视觉特征嵌入插入语言模型的输入序列中 + MRoPE
```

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

```text
相邻 2x2 patch features
  -> concat
  -> RMSNorm
  -> Linear + GELU + Linear
  -> 变成 LLM 可接收的 hidden size
```

这个组件相当于 LLaVA 里 projector 的高级版本，但它不只是“维度对齐”，还承担了 token压缩任务。

Processor：把图像/视频占位符变成正确数量的视觉 token

负责把 chat message 里的图片/视频变成模型输入。关键点是，图片不是固定替换成一个token，而是根据动态分辨率后的 image_grid_thw 计算需要多少个 `<|image_pad|>`占位 token：

```text
num_image_tokens = image_grid_thw.prod() // merge_size^2
```

视频同理，用 `<|video_pad|>` 。随后在模型 forward 里，代码会用 masked_scatter把这些占位 token 的 embedding 替换成真正的视觉特征。

多模态融合

代码中的融合流程大致是：

```text
input_ids -> text embeddings
pixel_values -> visual encoder -> image_embeds
pixel_values_videos -> visual encoder -> video_embeds
找到 `<|image_pad|>` / `<|video_pad|>` 对应位置
用 image_embeds / video_embeds 替换这些位置的 text embedding
计算 3D/MRoPE position_ids
送入 language_model
```

### 训练流程

#### 预训练

预训练有三阶段：

1. Visual Pre-Training

只训练 ViT，数据包括 image caption、visual knowledge、OCR 等，目标是让视觉编码器学到能和语言模型对齐的视觉表示。报告中表格给出约 1.5T tokens，序列长度 8192 。

2. Multimodal Pre-Training

解冻 ViT 和 LLM，全模型训练。数据加入纯文本、图文交错数据、VQA、视频、grounding、agent 数据等。报告中约 2T tokens，序列长度 8192 。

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

```text
│  原始图像
│  形状：(C=3, H, W)
│      ↓
│  转换为 RGB
│  形状：(3, H, W)
│      ↓
│  智能缩放
│  H' 和 W' 均为 28 的整数倍
│  形状：(3, H', W')
│      ↓
│  像素值缩放与 CLIP 归一化
│  形状：(3, H', W')
│      ↓
│  在时间维度上复制图像
│      第 0 帧 = 原图像
│      第 1 帧 = 原图像
│  形状：(F=2, 3, H', W')
│
│  T = F / temporal_patch_size
│    = 2 / 2
│    = 1
```

视频输入

```text
│  解码视频
│  形状：(F, C=3, H, W)
│      ↓
│  将帧数调整为 K=2 的整数倍
│  形状：(Fpad, 3, H, W)
│      ↓
│  将每一帧转换为 RGB
│  形状：(Fpad, 3, H, W)
│      ↓
│  将每一帧智能缩放至 H' × W'
│  H' 和 W' 均为 28 的整数倍
│  形状：(Fpad, 3, H', W')
│      ↓
│  对每一帧进行像素值缩放和 CLIP 归一化
│  形状：(Fpad, 3, H', W')
│
│  T = Fpad / temporal_patch_size
│    = Fpad / 2
```

视频最终输出形状为：

```text
(T, temporal_patch_size=2, Channel=3, H', W')
```

#### 时域分组 (Temporal Grouping)

Qwen2.5-VL 对图像和视频使用统一的 Conv3D Patch Embedding。不过，真正具有时序意义的处理只适用于视频：对于视频帧，模型需要记录并建模它们之间的时间顺序。

当 temporal_patch_size=2 时，Conv3D 卷积核每次处理两个相邻帧：

```text
kernel_size = (temporal_patch_size, patch_size, patch_size)
            = (2, 14, 14)
```

对于静态图像，处理器会在时间维度上复制一次图像，从而构造出如下形状的 Patch：

```text
[channels=3, temporal=2, height=14, width=14]
```

对于视频，一系列采样得到的视频帧：

```text
F₀, F₁, F₂, F₃, F₄, F₅, ...
```

时间 Patch Embedding 会按照下面的方式进行分组：

```text
(F₀, F₁), (F₂, F₃), (F₄, F₅), ...
```

对于每一个空间位置，Conv3D 会分别为第一个帧和第二个帧学习不同的权重：

```text
feature = W₀ · frame_first + W₁ · frame_second
```

这样设计有两个主要原因：

1. 将两个视频帧压缩为一个时间位置，可以减少 ViT 和 LLM 的计算量。

2. 在进入 ViT 之前就提取局部时间信息，包括两个帧共享的外观特征、帧间变化以及局部运动信息。

#### Patch 划分与重排序

将每一个时间分组进一步划分为大小为 14×14 的空间 Patch。

随后，每四个相邻的 2×2 ViT Patch 会组成一个空间合并组：

```text
patch 0  patch 1
patch 2  patch 3
```

因此，经过空间合并后，一个最终输入 LLM 的视觉 Token 在缩放后图像上对应一个 28×28的区域。

视觉输入处理阶段的输出形状为：

```text
输入：(T, 2, 3, H', W')
    ↓ patchify
将每个时间分组划分为 14×14 的空间 Patch
shape: (T, Gh=H'/14, Gw=W'/14, 3, 2, 14, 14)
时空 Patch 的总数为：Npatch = T × Gh × Gw
    ↓ reorder
由于后续 Vision-Language Merger 会合并空间相邻的 2 × 2 patch，
预处理器提前改变 patch 的序列排列，
这个步骤只改变 Patch 的排列顺序，不执行特征融合，也不会减少 Patch 数量
shape: (T, Gh/2, Gw/2, 2, 2, 3, 2, 14, 14)
    ↓ flatten
将每一个时空 Patch 的原始像素展平
    3 × 2 × 14 × 14 = 1176
pixel_values shape: (Npatch, 1176)
image_grid_thw shape: (T, Gh, Gw)
    ↓ reshape
(Npatch, 3, 2, 14, 14)
    ↓
进行 Conv3D Patch 投影
in_channels  = 3
out_channels = 1280
kernel_size = (2, 14, 14)
stride      = (2, 14, 14)
bias        = False
shape: (Npatch, 1280, 1, 1, 1)
    ↓ flatten
shape: (Npatch, 1280)
```

以一个 4×4 的空间 Patch 网格为例：

```text
A  B  C  D
E  F  G  H
I  J  K  L
M  N  O  P
```

普通的行优先展平会得到：

```text
A B C D E F G H I J K L M N O P
```

为了让每个空间相邻的 2×2 Patch 组在序列中连续，处理器会将 Patch 重排为：

```text
A B E F | C D G H | I J M N | K L O P
```

#### Window Attention

Window Attention 会把图像划分为多个互不重叠的窗口，每个 Token 只能关注同一窗口中的其他 Token。

例如，一张图像有 $16\times16$ 个 Patch，窗口大小为 $8\times8$ 个 Patch：

```text
 个 Patch：
┌────────┬────────┐
│ Window │ Window │
│   1    │   2    │
├────────┼────────┤
│ Window │ Window │
│   3    │   4    │
└────────┴────────┘
```

Window Attention 中，Window 1 的 Token 无法直接关注 Window 2、3、4；Full Attention 中，所有 Token 都可以互相关注。

patch 重排序会同时使同一窗口中的 Token 在内存中连续，RoPE 位置编码也会按照相同顺序重排，因此 Token 虽然改变了存储顺序，但仍然保留自己的真实空间坐标。对于排序后的patch 序列，可以直接用类似于 Inner Transformer 机制进行 Window Attention。

Vision Encoder 中的 Full Attention 和 Window Attention 是交替使用的：

Qwen2.5-VL 的 Vision Encoder 有 32 个 Transformer Block，大致每经过 7 个 Window Attention Block，就插入一个 Full Attention Block：

```text
1～7：   Window Attention
第 8 层：Full Attention
9～15：  Window Attention
第 16 层：Full Attention
17～23： Window Attention
第 24 层：Full Attention
25～31： Window Attention
第 32 层：Full Attention
```

混合交替使用两种 Attention 的目的：

> 用多数 Window Attention 控制计算成本、提取局部细节；用少量 Full Attention 打通窗<br>
> 口、建模全局关系。

#### VL Merger：带空间分组的 ViT

```text
带有对应的 2D RoPE 位置信息的输入
shape: (T × Gh × Gw, 1280)
    ↓ ViT
32-layer Vision Transformer
注意力机制在整个视觉序列上进行计算，因此不同时间分组之间可以交换信息
模型并不局限于只在各自独立的双帧分组内部进行推理
shape: (T × Gh × Gw, 1280)
    ↓ reshape
直接通过 reshape 将空间相邻的 2×2 Patch 特征组织成组
这里不需要再次执行空间重排序，因为相应的 Patch 排列已经在 Conv3D 之前完成
shape: (T, Gh/2, Gw/2, 2, 2, 1280)
    ↓ merge
执行 RMSNorm，并拼接每组中的四个空间特征向量
shape: (T, Gh/2, Gw/2, 4 × 1280 = 5120)
    ↓ MLP
视觉—语言合并器（Vision-language merger）MLP
    Linear(5120 → 5120)
    GELU
    Linear(5120 → LLM hidden size)
shape: (T × Gh/2 × Gw/2, LLM hidden size)
    ↓ insert
将这些视觉特征嵌入插入语言模型的输入序列中 + MRoPE
```

### RoPE

> ROFORMER: ENHANCED TRANSFORMER WITH ROTARY POSITION EMBEDDING<br>
> 深圳追一科技（2023）

旋转位置编码（Rotary Position Embedding，简称 RoPE）是一种用于 Transformer 架构中向模型注入位置信息的技术。与传统的绝对位置编码（如在输入层直接将固定的或可学习的位置向量加到 token 嵌入中）不同，RoPE 是在自注意力机制内部，将 Query ( $Q$ ) 和 Key ( $K$ ) 向量乘以一个旋转矩阵。所以，RoPE 在每一次注意力计算之前都要重新加入，且每一次加入的值都相同。

注意：RoPE 一开始就是为了文本输入提出的，但 RoPE 又天生非常适合图像输入。

![RoPE · 图 22](assets/fig-131.png)

RoPE 的核心思想源于几何学：将 token 的位置表示为多维空间中的旋转角度。每个特征向量（大小为 $d$ ）都会被切分为 $d/2$ 个二维子空间。对于处于绝对位置 $m$ 的 token，每个二维子空间都会使用一个 $2\times2$ 的旋转矩阵，旋转一个与 $m$ 成正比的角度：

$$
R_{m,\theta_i}=\begin{pmatrix}\cos(m\theta_i)&-\sin(m\theta_i)\\\sin(m\theta_i)&\cos(m\theta_i)\end{pmatrix}
$$

当模型计算位置 $m$ 的 query 与位置 $n$ 的 key 之间的注意力分数时，点积运算会自然地提取出它们旋转角度之间的差值（即相对距离 $m-n$ ）：

$$
\langle R_m Q,R_n K\rangle=Q^\top R_m^\top R_n K=Q^\top R_{n-m}K
$$

通过利用旋转矩阵的三角恒等式，绝对位置编码被完美地转换为了显式的相对位置依赖。

```text
我 → 喜欢 → 这 → 张 → 图片
0    1     2    3    4
     m               n
```

假设我们的注意力头维度（Head Dim） $d=64$ ，RoPE 会将这个庞大的 64 维向量切分为 32 个独立的二维配对（2D pairs）：

$$
\mathbf x=[\underbrace{x_1,x_2}_{1},\underbrace{x_3,x_4}_{2},\ldots,\underbrace{x_{d-1},x_d}_{d/2}]
$$

每一对向量都会按照其专属的独特频率（ $\theta_1,\theta_2,\ldots$ ）进行旋转。对于一个维度为 $d$ 的注意力头，总共有 $d/2$ 对向量。第 $i$ 对向量（ $i$ 范围从 $0$ 到 $d/2-1$ ）的基础频率公式定义如下：

$$
\theta_i=\theta^{-2i/d}=\frac1{\theta^{2i/d}}
$$

其中 $\theta$ 是一个被称为“基数”（Base）的常数（传统上设为 10000.0 ）。第一对向量旋转得很快，下一对稍慢一些，以此类推。

为了得到应用于绝对位置 $m$ 处的 token 的实际旋转角度，需要将该 token 的位置索引乘以每个基础频率：

$$
[m\cdot\theta_0,m\cdot\theta_1,\ldots,m\cdot\theta_{d/2-1}]
$$

- 高频部分（ $\theta_0=1$ ）： 前面几个维度旋转得非常快。即使位置只从 $m=1$ 移动到 $m=2$ ，角度也会发生巨大的变化。这有助于模型捕获局部的、精准的语法结构（例如判断一个逗号或某个 token 是否紧邻着另一个单词）。

- 低频部分（ $\theta_{31}\approx0.0001$ ）： 靠后的维度旋转得极其缓慢。位置从 1 移动到 2 时角度几乎没有变化，但在位置 1 到位置 1000 之间会有明显的改变。这有助于模型捕获跨越整个段落或章节的长距离语义关系。

|相对距离 $n-m$ |高频维度 $\theta_0=1.0$ |低频维度 $\theta_{31}\approx0.0001$ |
|---|---|---|
| $0$ （自注意力）| $\Delta\alpha=0$ 。无旋转（ $R$ 为单位矩阵）。点积达到绝对最大值。| $\Delta\alpha=0$ 。无旋转。点积达到绝对最大值。|
| $+1$ （紧邻的邻居）| $\Delta\alpha=1.0$ 弧度（ $\approx57^\circ$ ）。向量在圆周上跨出了一大步，注意力大幅下降。| $\Delta\alpha=0.0001$ 弧度（ $\approx0.005^\circ$ ）。向量几乎没有移动，注意力保持完好。|
| $+100$ （相隔一个段落）| $\Delta\alpha=100$ 弧度。向量在圆周上足足转了约 16 整圈。这实际上已经随机化/正交化了。| $\Delta\alpha=0.01$ 弧度（ $\approx0.57^\circ$ ）。向量才刚刚开始它在圆周上的慢慢旋转。|
| $+10{,}000$ （深层长上下文）|完全平均化为随机的正交分布。| $\Delta\alpha=1.0$ 弧度（ $\approx57^\circ$ ）。缓慢旋转的维度终于迎来了它的第一次重大旋转跨越。|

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

```text
(T, Gh, Gw, 1280)
```

Qwen2.5-VL 会构造 MRoPE，这是 Qwen2.5-VL 的核心机制之一。

MRoPE 不再给视觉 Token 一个位置信息 $p$ ，而是给它三个坐标：

$$
(t,h,w)
$$

- $t$ ：时间坐标；
- $h$ ：高度坐标；
- $w$ ：宽度坐标。

然后把 Attention Head 的特征维度划分成若干部分：

$$
D=D_t+D_h+D_w
$$

不同部分分别使用不同的位置坐标进行旋转：

$$
Q'=[R_t(t)Q_t;\ R_h(h)Q_h;\ R_w(w)Q_w]
$$

Key 也进行相同的处理：

$$
K'=[R_t(t)K_t;\ R_h(h)K_h;\ R_w(w)K_w]
$$

因此，计算两个 Token 的 Attention 时，模型能够分别感知：

$$
\Delta t=t_j-t_i;\ \Delta h=h_j-h_i;\ \Delta w=w_j-w_i
$$

也就是说，模型不仅知道两个 Token 在序列中相隔多远，还知道它们：

- 在时间上相隔多远；

- 在垂直方向相隔多远；

- 在水平方向相隔多远。

MRoPE 本质上仍然是一次普通 Self-Attention，并不是分别计算三次 Attention。它只是在Q/K 的不同特征维度上使用了不同的位置坐标。

#### 不同模态如何使用三个位置？

#### 文本

对于文本 Token，三个位置坐标设置为相同值：

$$
t=h=w=p
$$

因为三个位置完全相同，所以 MRoPE 对文本的效果基本退化为普通的一维 RoPE：

$$
\mathrm{MRoPE}(p,p,p)\approx\mathrm{RoPE}(p)
$$

这使模型可以继续使用原有的文本序列建模方式。

#### 图像

对于静态图像：

- 时间坐标 $t$ 保持不变；
- $h$ 表示 Token 所在的行；
- $w$ 表示 Token 所在的列。

即使这些 Token 最终被展平成一维序列，它们仍然保留二维空间坐标。

因此：

- 左右相邻的 Token， $\Delta w=1$ ；
- 上下相邻的 Token， $\Delta h=1$ ；
- 同一行的 Token， $\Delta h=0$ ；
- 同一列的 Token， $\Delta w=0$ 。

这对文档、表格、图表、目标定位等任务尤其重要。

值得注意的是，传统的图像 2D RoPE 的实现方法也是一样的，只不过 Qwen2.5-VL 定义了将三种模态统一的 MRoPE。

#### 视频

对于视频 Token：

- $(t,h,w)$ 三个坐标都会变化；
- $t$ 表示视频中的时间位置；
- $h,w$ 表示当前帧中的空间位置。

例如，同一位置在不同时间的 Token：

$$
(0,2,3),\quad(1,2,3),\quad(2,2,3)
$$

空间坐标相同，但时间坐标发生变化，因此模型可以识别同一区域随时间产生的变化。

<a id="part-6"></a>

## Qwen2.5-Omni (2025)

> Qwen2.5-Omni Technical Report<br>
> Alibaba (2025)<br>
> Code in transformers library<br>
> 视觉+文本+声音多模态

![Qwen2.5-Omni (2025) · 图 23](assets/fig-149.png)

Qwen2.5-Omni 将 Qwen2.5-VL 的能力从：

```text
文本/图像/视频 → 文本
```

扩展为：

```text
文本/图像/视频/音频 → 文本 + 流式语音
```

Thinker 负责理解输入并决定“说什么”，Talker 负责决定“怎么说”。这种职责分离可以减少语言推理与语音生成之间的相互干扰。

Thinker 会使用不同模态的编码特征替换相应的特殊占位符：

```text
`<|image_pad|>` → 视觉编码器输出的图像特征
`<|video_pad|>` → 视觉编码器输出的视频特征
`<|audio_pad|>` → 音频编码器输出的音频特征
```

替换完成后，所有模态都会参与同一个因果自注意力计算，不需要额外的 Cross-Attention 模块。

### 模型架构

[![模型架构 · 图 24](assets/qwen-omni.png)](assets/qwen-omni.png)

[查看高清原图](assets/qwen-omni.png?raw=true)

#### Vision Encoder

视觉处理路径基本继承自 Qwen2.5-VL：

```text
图像/视频帧
    ↓
动态缩放与归一化
    ↓
2 × 14 × 14 Conv3D Patch Embedding
    ↓
32 层 ViT
    ↓
合并空间上相邻的每组 2 × 2 Patch
    ↓
通过 MLP 投影到 3584 维
    ↓
将视觉 Token 插入 Thinker
```

#### Audio Encoder

以一段采样率为 16kHz、时长为 10 秒的音频为例：

```text
10 秒、16kHz 的音频波形
形状：(160,000)
    ↓
STFT + 128 个梅尔滤波器
形状：(128, 1,000)
    ↓
划分为多个 2 秒的分块
共 5 个分块，每个分块的形状为 (128, 200)
    ↓
Conv1D：128 → 1280，stride=1
形状：(5, 1280, 200)
    ↓
Conv1D：1280 → 1280，stride=2
形状：(5, 100, 1280)
    ↓
32 层分块式 Transformer
形状：(500 个打包后的帧, 1280)
    ↓
相邻两帧平均池化
形状：(250 个音频 Token, 1280)
    ↓
LayerNorm + Linear
形状：(250 个音频 Token, 3584)
    ↓
替换序列中的 250 个 `<|audio_pad|>` 占位符
    ↓
得到 Thinker 的多模态输入序列
```

音频各阶段的速率关系可以简洁地表示为：

```text
每秒 16,000 个波形采样点
→ 每秒 100 个梅尔频谱帧
→ 每秒 50 个卷积后特征帧
→ 每秒 25 个最终音频 Token
```

#### 音频与视频的交错排列

对于包含音轨的视频，Qwen2.5-Omni 不会简单地把所有视频 Token 放在所有音频 Token 之前，而是将音视频按照每 2 秒一个时间段进行划分：

```text
0～2 秒的视频 Token
0～2 秒的音频 Token
2～4 秒的视频 Token
2～4 秒的音频 Token
……
```

更准确地说，在每个 2 秒的分块内，视觉特征排列在前，音频特征排列在后。

这种排列方式可以让时间上相关的视觉信息与音频信息在共享序列中保持较近的距离。

#### TMRoPE

TMRoPE（Time-aligned MRoPE）相对于 MRoPE 的主要改进是：

> 将 MRoPE 中的时间坐标从“第几个视频帧或时间 Token”，升级为音频和视频共同使用的“绝<br>
> 对时间坐标”。

也就是说，变化主要发生在 Position ID 如何分配，而不是 Q/K 的旋转公式本身。

对于三维坐标 $(t,h,w)$ ，在 Qwen2.5-Omni 中：

$$
1\ \mathrm{temporal\ ID}\approx40\ \mathrm{ms},\qquad t=\frac{\mathrm{timestamp}}{40\ \mathrm{ms}}
$$

不论音频和视频各自产生了多少 Token，都投影到同一条物理时间轴上。

假设视频中：

- 1.2 秒时，一个人开始敲门；

- 音频中，1.2 秒时出现敲门声。

那么对应的视觉 Token 可以是：

$$
(t,h,w)=(30,h,w)
$$

对应的音频 Token则是：

$$
(t,h,w)=(30,30,30)
$$

虽然二者的空间坐标不同，但时间部分都使用：

$$
t=30
$$

因此，在 Attention 的时间旋转维度上，两者的相对时间距离为：

$$
\Delta t=30-30=0
$$

这向模型提供了一个明确的信息：

> 这段声音和这个视觉动作发生在同一时刻。

#### The Thinker

![The Thinker · 图 25](assets/fig-163.png)

现在有三类表示：

```text
文本 embedding： (B, Lp, 3584)
视觉 token：      (Nv, 3584)
音频 token：      (Na, 3584)
```

模型根据 input_ids 找到相应 placeholder 位置，并进行替换：

```text
image placeholder embedding
        → visual token
video placeholder embedding
        → visual token
audio placeholder embedding
        → audio token
```

替换后得到统一的多模态 prompt：

```text
Xprompt
shape = (B, Lp, 3584)
```

统一多模态序列进入 28 层 causal Transformer Decoder 获得 Hprompt 表征：

```text
Xprompt
(B, Lp, 3584)
        ↓
28-layer Thinker Decoder
        ↓
Hprompt
(B, Lp, 3584)
```

Thinker Decoder 的输出经过文本 LM Head：

```text
Hprompt
(B, Lp, 3584)
        ↓ Linear(3584 → 152064)
text logits
(B, Lp, 152064)  # 152064 为词表大小
```

生成第一个回答 token 时，只使用最后一个有效 prompt 位置，即 Hprompt[last] 负责预测 y1：

```text
Hprompt[last]
(B, 3584)
        ↓ LM Head
logits for y1
(B, 152064)
        ↓ sampling / argmax
y1
(B, 1)
```

生成 y1 后，将它重新输入 Embedding：

```text
y1
(B, 1)
    ↓ Embedding
E(y1)
(B, 1, 3584)
```

随后 E(y1) 进入 Thinker Decoder，并利用缓存的 prompt KV 预测 y2 ，最终生成：

```text
generated_text_ids =
[y1, y2, ..., yN, EOS]
shape ≈ (B, Nt)
```

这些 ID 经过 tokenizer 解码后，就是用户看到的文本回答。

E(yi) ：Embedding 表中 yi 对应的基础向量，主要表示 token 身份。

H(yi) ：yi 经过 28 层 Thinker Decoder 后的上下文表示，包含语义和信息。

Thinker-to-Talker 桥接模块将二者相加：

```text
R(yi) = H(yi) + E(yi)
```

对于 prompt 部分，代码构造：

```text
Rprompt = Hprompt + masked(Eprompt)
shape   = (B, Lp, 3584)
```

这里的 masked(Eprompt) 表示：在给 Talker 构造 prompt 条件时，图像、视频和音频 placeholder 对应的低层 embedding 部分会被清零，而 Hprompt 仍然保留完整的多模态信息。

因此，Thinker 为 Talker 准备两部分条件：

```text
Prompt 条件：
Rprompt
(B, Lp, 3584)
生成文本条件：
R(y1), R(y2), ..., R(yN)
每个 shape = (B, 1, 3584)
```

#### The Talker

![The Talker · 图 26](assets/fig-174.png)

#### Thinker-state 队列

Talker 首先建立一个 Thinker 条件队列。初始化部分为：

```text
[Rprompt, E(text_BOS), R(y1)]
shape: (B, Lp + 2, 3584)
E(text_BOS)：Talker 文本轨道的起始表示。
```

剩余队列为：

```text
R(y2),
R(y3),
...,
R(yN),
E(text_EOS),
E(text_PAD)
```

Talker 每生成一个 codec token，就从队列中取出下一个 Thinker 条件向量。

#### Codec token 轨道

Talker 除了接收 Thinker 状态，还接收上一时刻生成的 codec token c(k-1) 。Talker 的codec embedding 表将 codec ID 映射为 3584 维向量：

```text
c(k-1)
shape = (B, 1)
        ↓ Codec Embedding
Ecodec(c(k-1))
shape = (B, 1, 3584)
```

第一个语音 codec token 还没有历史 token，因此使用：

```text
c0 = CODEC_BOS
```

#### 双轨融合

Talker 的“dual-track”指两个同步输入轨道：

```text
轨道 1：Thinker 文本/语义表示 R(yk)
轨道 2：前一个语音 codec 表示 Ecodec(c(k-1))
```

两者具有相同维度，因此可以直接相加：

```text
Xk = R(yk) + Ecodec(c(k-1))
shape = (B, 1, 3584)
R(yk) + Ecodec(c(k-1)) → 预测 ck
```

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

```text
Xk
(B, 1, 3584)
        ↓ thinker_to_talker_proj
Zk
(B, 1, 896)
```

投影后的向量进入 24 层 causal Transformer：

```text
Zk
(B, 1, 896)
        ↓
24-layer Talker Decoder
        ↓
Tk
(B, 1, 896)
```

输出经过 Codec Head：

```text
Tk
(B, 1, 896)
        ↓ Linear(896 → 8448)
codec_logits
(B, 1, 8448)
```

然后通过 sampling 或 argmax 选择下一个 codec token：

```text
codec_logits
(B, 1, 8448)
        ↓ sampling
ck
(B, 1)
```

Talker不断生成：

```text
c1, c2, c3, ..., cNc, CODEC_EOS
shape = (B, Nc)  # 去掉 CODEC_EOS
```

但它们仍然不是波形，也不是 Mel 频谱。

<details>
<summary><strong>为什么需要 text_EOS 和 text_PAD ？</strong></summary>

文本 token 数量和语音 codec token 数量通常不同：

```text
文本长度 N ≠ codec 长度 Nc
```

例如一句话可能只有 12 个文本 token，但需要数十个语音 codec token。

当文本表示全部消费完后，Talker继续使用：

```text
E(text_EOS)
E(text_PAD)
E(text_PAD)
...
```

直到 Talker 自己生成：

```text
CODEC_EOS
```

因此，文本结束不代表语音必须立即结束。Talker可以继续完成最后一个音节、停顿或语调收尾。

</details>

#### Token2Wav

[![Token2Wav · 图 27](assets/qwen-omni.png)](assets/qwen-omni.png)

[查看高清原图](assets/qwen-omni.png?raw=true)

```text
滑动窗口 DiT
==============输入==============
带噪的 Mel 状态
x_t: (B, 2Nc, 80)
Codec Token ID
(B, Nc)
    ↓ 嵌入（Embedding）并沿时间维重复
(B, 2Nc, 512)
参考 Mel 频谱
(B, Tref, 80)
    ↓ ECAPA 编码器并沿时间维重复
(B, 2Nc, 128)
说话人嵌入
(B, 192)
    ↓ 沿时间维重复
(B, 2Nc, 192)
==============输入==============
    ↓ 沿特征维度拼接
(B, 2Nc, 80 + 512 + 128 + 192)
= (B, 2Nc, 912)
    ↓ 线性层 Linear(912, 1024)
Transformer 隐藏状态
(B, 2Nc, 1024)
    ↓ 22 个滑动窗口 DiT 模块
       通过 AdaLN-Zero 注入时间步信息
(B, 2Nc, 1024)
    ↓ 线性层 Linear(1024, 80) + 最终 AdaLN
预测的流速度
v_theta(x_t, t, 条件): (B, 2Nc, 80)
    ↓ 在扩散/流生成过程中重复执行 ODE 更新
生成的 Mel 频谱
(B, 2Nc, 80)
```

#### Token2Wav 的输入

1）由 Talker 输出的 Speech codec IDs：

```text
codec_ids =
[c1, c2, ..., cNc]
shape = (B, Nc)
```

这些 token 已经包含语音生成所需的重要离散信息，例如：

- 发音内容。

- 音节和节奏。

- 停顿。

- 语调趋势。

- 部分声学信息。

但 codec token 本身不能直接播放。

2）Token2Wav 还接收说话人条件：

```text
conditioning
reference_mel
```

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

```text
随机噪声
    ↓ 多步去噪
粗略声学结构
    ↓ 多步去噪
更加清晰的语音结构
    ↓
最终 Mel spectrogram
```

如果对完整语音一次性运行全局扩散模型，必须等待所有 codec token 生成完成，才能开始合成语音。

Qwen2.5-Omni 使用 sliding-window DiT：

```text
codec chunk 1 → Mel chunk 1
codec chunk 2 → Mel chunk 2
codec chunk 3 → Mel chunk 3
...
```

每个窗口只处理当前 codec 区间以及有限历史上下文：

```text
previous acoustic context
        +
current codec window
        ↓
current Mel window
```

这样可以：

- 降低首个语音包的等待时间。

- 在 Talker尚未生成完整 codec 序列时开始声学解码。

- 避免对完整长语音执行全局扩散计算。

- 保持相邻语音块之间的连续性。

从整体形状看：

```text
输入 codec IDs：
(B, Nc)
输出 Mel：
(B, Tmel, 80)
```

虽然内部按窗口处理，但所有窗口最终在时间维度上组成完整的 Mel spectrogram。

#### BigVGAN Vocoder

> BigVGAN: A Universal Neural Vocoder with Large-Scale Training<br>
> NVIDIA (2023)

Mel spectrogram 被传给 BigVGAN：

```text
Mel spectrogram
(B, Tmel, 80)
        ↓ transpose internally
(B, 80, Tmel)
        ↓ BigVGAN
waveform
(B, 1, Nsamples)
        ↓ 移除单通道维度
waveform
shape = (B, Nsamples)
```

BigVGAN负责把频谱表示转换为时域采样点：

```text
Mel frequency representation
        ↓
upsampling + neural waveform generation
        ↓
audio sample values
```

最终的每一个数值都是音频振幅：

```text
waveform[b, n] ∈ continuous amplitude
```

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

|融合方式|核心操作|适用场景|优点|代表例子|
|---|---|---|---|---|
|特征相加|对齐位置的表示直接相加|序列长度和特征维度相同，并且位置已经对齐|计算简单，不增加序列长度和隐藏维度|Qwen2.5-Omni Talker|
|序列维拼接|将不同模态的 Token 拼成一个长序列|不同模态可以统一表示成 Token，希望使用同一个 Transformer 联合建模|架构统一，可通过自注意力进行跨模态交互|Qwen2.5-Omni Thinker、LLaVA、FLUX.1|
|特征维拼接|将同一时间步的多种特征沿隐藏维拼接|不同条件已经在时间上对齐，或能重复到相同长度|每个时间步都能直接获得完整条件，适合密集条件注入|Qwen2.5-Omni Token2Wav|
|交叉注意力|主序列作为 Query，条件序列作为 Key/Value|两个序列长度不同，且对应关系未知，需要动态寻找相关信息|能学习灵活的多对多关系，无需提前对齐|Stable Diffusion 1.5|
|AdaLN|用条件调节归一化层的缩放和偏移参数|扩散时间步、类别、风格等全局且低维的条件|不增加序列长度，计算开销小，适合全局控制|FLUX.1、Qwen2.5-Omni Token2Wav|
