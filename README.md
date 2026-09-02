# Unpaired AIISP DH

这是一个基于 **PyTorch** 的轻量级神经 ISP（Image Signal Processing，图像信号处理）实验项目，主要用于研究 **非配对 RAW 与 RGB 数据条件下的 RAW-to-RGB 映射**。

项目目标是在不依赖严格像素对齐 RAW/RGB 图像对的情况下，让一个轻量级神经网络学习从相机 RAW 数据到高质量 RGB 图像的映射。训练过程中结合了颜色、内容、纹理、感知损失和对抗学习，同时支持基于伪标签的两阶段训练流程（但不建议做二阶段训练）。

\---

## 项目简介

传统的 Learned ISP 通常需要严格对齐的 RAW / RGB 图像对：

```text
RAW 图像 ───────────────► 对齐的 RGB Ground Truth
   │                              │
   └──────── 监督损失 ────────────┘
```

然而，在真实数据采集中，RAW 图像与高质量 RGB 参考图像可能来自不同相机、不同传感器、不同视角或不同成像流程，因此想要获得大量精确对齐的数据并不容易。

本项目支持 **非配对学习（Unpaired Learning）**：

```text
RAW 数据集                           目标 RGB 数据集
    │                                      │
    ▼                                      ▼
Neural ISP ─────► 生成 RGB          真实 RGB 图像
    │                                      │
    ├──────── 内容损失                      │
    ├──────── 颜色损失                      │
    ├──────── 纹理 / 感知损失               │
    └──────── 对抗学习 ◄────────────────────┘
```

网络需要在保持 RAW 输入场景结构的同时，使输出图像逐渐接近目标 RGB 数据集的颜色、纹理和整体视觉风格。

\---

## 主要功能

* RAW Bayer 图像读取与预处理
* 轻量级 RAW-to-RGB Neural ISP
* 非配对 RAW / RGB 训练
* 多损失联合优化
* VGG 感知特征
* LPIPS 特征判别
* ViT 特征判别器
* 相对式对抗训练
* Total Variation 正则化
* 颜色一致性优化
* Color-Shift Discriminator
* 伪 RGB 标签生成
* Stage 2 伪配对监督微调
* 模型 Checkpoint 保存与加载
* 推理与 PSNR 评估
* 批量模型评估工具

\---

## 项目结构

```text
unpaired\_AIISP\_DH/
│
├── checkpoint/
│   └── 模型 checkpoint
│
├── losses/
│   ├── color\_mse.py
│   ├── dists.py
│   ├── gan\_loss.py
│   ├── lpips\_plus.py
│   ├── ms\_ssim.py
│   ├── tv\_loss.py
│   └── vgg\_loss.py
│
├── pretrained/
│   └── 预训练模型 / 权重
│
├── sprit/
│
├── 2505.10420v1.pdf
│
├── average.py
├── config.py
├── fit.py
├── get\_inference.py
├── helper.py
├── inference.py
├── load\_dataset.py
├── mean.py
├── models.py
├── process\_set.py
├── process\_subset.py
├── test\_model.py
├── utils.py
└── requirements.txt
```

\---

## 模型结构

主生成网络定义在：

```text
models.py
```

核心模型为：

```python
BaselineModel
```

网络输入为经过 Bayer Packing 后的四通道 RAW Tensor：

```text
输入 RAW
\[B, 4, H, W]
     │
     ▼
  Conv 3×3
   4 → 12
     │
   tanh
     │
     ▼
  Conv 3×3
  12 → 12
     │
   ReLU
     │
     ▼
  Conv 3×3
  12 → 12
     │
   ReLU
     │
     ▼
Pixel Shuffle ×2
     │
     ▼
输出 RGB
\[B, 3, 2H, 2W]
```

整体网络规模较小，适合用于研究：

* 轻量级 ISP
* 手机 ISP
* Edge Device ISP
* 实时 RAW-to-RGB
* 低计算量神经成像算法

\---

## RAW 预处理

RAW Bayer 图像在输入神经网络之前会被重新排列为四通道数据。

典型 Bayer Pattern：

```text
R G
G B
```

经过 Packing 后转化为：

```text
RAW Tensor

Channel 1
Channel 2
Channel 3
Channel 4
```

项目中的处理方式类似：

```python
RAW\_combined = np.dstack((
    raw\_array\[1::2, 1::2],
    raw\_array\[0::2, 1::2],
    raw\_array\[0::2, 0::2],
    raw\_array\[1::2, 0::2]
))
```

之后再进行归一化并转换成 PyTorch Tensor。

这种方式可以避免直接在完整 Bayer 图像上进行卷积，同时保留四个不同 Bayer 位置上的传感器信息。

\---

## 训练流程

`fit.py` 支持三种训练模式，由以下参数控制：

```python
config.training\_mode
```

可选模式：

```text
stage1
generate\_pseudo
stage2
```

完整训练流程为：

```text
                ┌─────────────────────────────┐
                │          Stage 1            │
                │        非配对训练            │
                └──────────────┬──────────────┘
                               │
                               ▼
                        选择 Teacher 模型
                               │
                               ▼
                ┌─────────────────────────────┐
                │       生成 Pseudo RGB       │
                │       Teacher 推理          │
                └──────────────┬──────────────┘
                               │
                               ▼
                    RAW / Pseudo-RGB 图像对
                               │
                               ▼
                ┌─────────────────────────────┐
                │          Stage 2            │
                │        伪配对监督微调        │
                └─────────────────────────────┘
```

\---

# Stage 1：非配对训练

设置：

```python
config.training\_mode = "stage1"
```

Stage 1 使用互不配对的 RAW 数据集与目标 RGB 数据集进行训练。

目标 RGB 图像可以通过：

```python
config.shuffled = True
```

进行随机打乱，因此 RAW 与 RGB 不需要来自同一个场景。

例如：

```text
RAW 001  ────┐
RAW 002      │
RAW 003      ├──► Neural ISP
RAW 004      │
...          │
             │
RGB A  ──────┤
RGB B        │
RGB C        │
RGB D        │
...          │
```

网络并不是直接学习：

```text
RAW A → RGB A
```

而是学习：

```text
RAW 数据分布
      ↓
Neural ISP
      ↓
目标 RGB 图像分布
```

\---

## Stage 1 损失函数

Stage 1 通过多个不同目标共同约束生成器。

### 内容保持

Content Loss 用于保证生成结果保留 RAW 图像中的原始结构和场景内容。

```text
RAW
 │
 ├──────────────► Reference / Custom RGB
 │
 ▼
Neural ISP
 │
 ▼
生成 RGB
 │
 └──────── Content Loss
```

如果只使用对抗损失，模型可能会生成视觉风格接近目标域但场景内容发生变化的图像，因此内容约束非常重要。

\---

## 颜色损失

Color Loss 用于约束图像的整体颜色表现。

默认配置中：

```python
config.color\_loss\_type = "mse"
```

其主要作用包括：

* 保持合理的曝光
* 降低颜色偏移
* 约束 RGB 分布
* 改善白平衡
* 提高图像色彩稳定性

\---

## Texture / Adversarial Loss

项目中使用多个判别器从不同特征空间判断生成图像与真实 RGB 图像之间的差异。

主要包括：

```text
LPIPS Feature Discriminator
ViT Feature Discriminator
```

训练逻辑可以表示为：

```text
真实 RGB ──────────────┐
                      ▼
                 Discriminator
                      ▲
                      │
生成 RGB ─────────────┘
```

生成器需要逐渐生成能够欺骗判别器的 RGB 图像，使其纹理和视觉特征更接近真实目标 RGB 数据。

\---

# Color-Shift Discriminator

项目额外实现了：

```python
ColorShiftDiscriminator
```

该判别器主要用于减少非配对训练过程中出现的异常颜色偏移。

基本思想：

```text
真实目标 RGB
      │
      ▼
   正常颜色
      │
      ▼
Color-Shift Discriminator
      ▲
      │
颜色扰动 RGB
      │
      ▼
   异常颜色
```

生成 RGB 同样需要经过这个判别器：

```text
Generated RGB
      │
      ▼
Color-Shift Discriminator
      │
      ▼
Generator 学习正常颜色分布
```

该判别器只参与训练，不改变最终 ISP 推理网络结构。

启用方式：

```python
config.use\_color\_shift\_disc = True
```

\---

# Stage 2：伪配对微调

项目支持第二阶段训练。

Stage 1 完成之后，可以选择一个效果较好的模型作为 **Teacher Model**，利用 Teacher 生成伪 RGB Ground Truth。

完整流程：

```text
Stage-1 Model
      │
      ▼
Teacher Model
      │
      ▼
Training RAW
      │
      ▼
Pseudo RGB
      │
      ▼
RAW / RGB Pair
      │
      ▼
Stage-2 Supervised Training
```

\---

## Step 1：生成 Pseudo RGB

设置：

```python
config.training\_mode = "generate\_pseudo"
```

配置：

```python
config.pretrained\_path = "output/baseline\_model\_xxx.pth"

config.path\_input = "/path/to/train\_raw"

config.pseudo\_gt\_output = "/path/to/pseudo\_rgb\_stage2"
```

运行：

```bash
python fit.py
```

Teacher 网络会依次处理 RAW 数据：

```text
Training RAW
     │
     ▼
Stage-1 Teacher
     │
     ▼
Pseudo RGB
```

并将结果保存到：

```text
pseudo\_rgb\_stage2/
```

\---

## Step 2：Stage 2 监督微调

生成伪标签之后，将：

```python
config.training\_mode = "stage2"
```

并设置：

```python
config.pretrained\_path = "output/baseline\_model\_xxx.pth"

config.path\_input = "/path/to/train\_raw"

config.path\_output = "/path/to/pseudo\_rgb\_stage2"
```

运行：

```bash
python fit.py
```

此时训练逻辑变成：

```text
RAW
 │
 ▼
Student ISP
 │
 ▼
Predicted RGB
 │
 ├────────────── Loss
 │
Pseudo RGB
```

即：

```text
RAW ───────────────► Student ISP ───────────────► Predicted RGB
 │                                                │
 └──────────────── Pseudo RGB Label ──────────────┘
```

与 Stage 1 不同，Stage 2 中：

```text
RAW
```

与：

```text
Pseudo RGB
```

必须保持文件名或数据顺序一一对应。

\---

# Loss Functions

主要损失函数位于：

```text
losses/
```

目录中。

|文件|功能|
|-|-|
|`color\_mse.py`|颜色重建 / 颜色一致性|
|`dists.py`|深度感知图像相似度|
|`gan\_loss.py`|GAN 对抗损失|
|`lpips\_plus.py`|LPIPS 相关感知特征|
|`ms\_ssim.py`|多尺度结构相似度|
|`tv\_loss.py`|Total Variation 正则化|
|`vgg\_loss.py`|VGG 感知损失|

整体 Generator Loss 可以概念性表示为：

```text
Ltotal =
      wc · Lcolor
    + wp · Lcontent
    + wt · Ltexture
    + wd · LDISTS
    + wl · LLPIPS
    + wtv · LTV
    + wa · Ladversarial
```

其中不同 Loss 的权重可以在：

```text
config.py
```

中调整。

\---

# 环境依赖

推荐使用：

```text
Python 3.9+
PyTorch
CUDA
```

安装项目依赖：

```bash
pip install -r requirements.txt
```

主要依赖包括：

```text
torch
torchvision
numpy
pandas
scipy
Pillow
tqdm
easydict
pyiqa
pytorch-msssim
kornia
colour-demosaicing
transformers
torchmetrics
```

由于训练过程中使用多个深度特征网络和判别器，因此推荐使用支持 CUDA 的 NVIDIA GPU。

\---

# 配置文件

主要训练配置位于：

```text
config.py
```

常用参数包括：

```python
config.path\_input
config.path\_output
config.vgg\_path
config.pretrained\_path

config.training\_mode

config.batch\_size
config.gen\_lr
config.gen\_betas

config.color\_loss\_type
config.content\_loss\_type
config.texture\_loss\_type

config.w\_tv
config.w\_texture
config.w\_color
config.w\_content
config.w\_dists
config.w\_lpips\_plus
```

训练之前需要根据本地环境修改数据集路径和预训练权重路径。

\---

# 数据集结构

## Stage 1

Stage 1 使用非配对数据。

推荐目录结构：

```text
dataset/
├── raw/
│   ├── 0001.png
│   ├── 0002.png
│   ├── 0003.png
│   └── ...
│
└── target\_rgb/
    ├── image\_a.png
    ├── image\_b.png
    ├── image\_c.png
    └── ...
```

这里：

```text
0001.png
```

不需要和：

```text
image\_a.png
```

来自同一个场景。

配置：

```python
config.path\_input = "/path/to/raw"

config.path\_output = "/path/to/target\_rgb"

config.shuffled = True
```

\---

## Stage 2

Stage 2 使用伪配对数据：

```text
dataset/
├── raw/
│   ├── 0001.png
│   ├── 0002.png
│   └── ...
│
└── pseudo\_rgb/
    ├── 0001.png
    ├── 0002.png
    └── ...
```

这里要求：

```text
raw/0001.png
```

与：

```text
pseudo\_rgb/0001.png
```

对应同一个 RAW 输入。

\---

# 使用方法

## 1\. 克隆仓库

```bash
git clone https://github.com/zyeyo/unpaired\_AIISP\_DH.git

cd unpaired\_AIISP\_DH
```

\---

## 2\. 安装依赖

```bash
pip install -r requirements.txt
```

\---

## 3\. 修改配置

编辑：

```text
config.py
```

例如：

```python
config.path\_input = "/path/to/raw"

config.path\_output = "/path/to/target\_rgb"

config.vgg\_path = "/path/to/imagenet-vgg-verydeep-19.mat"
```

\---

# Stage 1 训练

设置：

```python
config.training\_mode = "stage1"
```

然后运行：

```bash
python fit.py
```

训练过程中会按照配置保存模型 checkpoint。

\---

# 生成伪标签

设置：

```python
config.training\_mode = "generate\_pseudo"
```

指定 Stage 1 模型：

```python
config.pretrained\_path = "output/baseline\_model\_xxx.pth"
```

运行：

```bash
python fit.py
```

模型会生成用于 Stage 2 的 Pseudo RGB 数据。

\---

# Stage 2 训练

设置：

```python
config.training\_mode = "stage2"
```

然后：

```bash
python fit.py
```

Stage 2 将使用 RAW 与 Pseudo RGB 进行监督微调。

\---

# 推理

推理脚本：

```text
inference.py
```

可以通过模型 ID 加载保存的模型。

运行：

```bash
python inference.py MODEL\_ID
```

例如：

```bash
python inference.py 20000
```

推理流程：

```text
RAW Image
    │
    ▼
RAW Packing
    │
    ▼
Neural ISP
    │
    ▼
Generated RGB
    │
    ▼
Save / Evaluate
```

\---

# 批量模型评估

`process\_subset.py` 可以用于自动评估多个模型 checkpoint。

运行：

```bash
python process\_subset.py A B
```

它会处理满足：

```text
model\_number % A == B
```

条件的模型。

例如：

```bash
python process\_subset.py 5 0
```

可以用于大量 checkpoint 的并行或分组评估。

\---

# 模型评估

`inference.py` 中包含 PSNR 评估。

## PSNR

Peak Signal-to-Noise Ratio：

```text
PSNR = 10 log10(MAX² / MSE)
```

PSNR 越高通常表示：

```text
Generated RGB
```

与：

```text
Ground Truth RGB
```

之间的像素误差越低。

项目还包含与以下图像质量指标相关的实现或依赖：

```text
SSIM
MS-SSIM
LPIPS
DISTS
```

这些指标可以分别从：

* 像素误差
* 图像结构
* 感知特征
* 深度视觉特征

等角度评价 Neural ISP 的输出质量。

\---

# 为什么使用 Unpaired ISP？

传统监督 ISP 需要：

```text
Camera RAW A
     +
完全对齐的高质量 RGB A
```

但是实际采集这类数据非常困难。

通常需要：

```text
同一场景
同一视角
同一曝光
同一时间
几乎没有运动
精确几何对齐
```

对于真实手机或相机数据，这些条件往往难以满足。

Unpaired ISP 只需要：

```text
RAW Dataset A

+

Independent RGB Dataset B
```

例如：

```text
手机 RAW 数据
       +
高质量 DSLR / ISP RGB 数据
```

两组数据甚至不需要拍摄相同的场景。

因此可以大幅降低数据采集难度。

\---

# Unpaired ISP 的核心问题

非配对训练最大的挑战是：

```text
如何学习目标 RGB 风格
```

同时：

```text
不能改变 RAW 原本的场景内容
```

因此需要同时约束：

```text
Content Preservation
       +
Color Guidance
       +
Texture Guidance
       +
Perceptual Features
       +
Multiple Discriminators
       +
Color-Shift Regularization
```

模型最终需要学习：

```text
RAW
 │
 ▼
Scene Structure
 │
 ├──────── 保持
 │
 ▼
Color / Tone / Texture
 │
 ├──────── 学习
 │
 ▼
High-quality RGB
```

\---

# 完整实验流程

```text
                         Stage 1
                       非配对训练
                          │
                          ▼
RAW ─────────────► Lightweight ISP
 │                        │
 │                        ▼
 │                    生成 RGB
 │                        │
 │        ┌───────────────┼────────────────┐
 │        │               │                │
 ▼        ▼               ▼                ▼
Content  Color          LPIPS / ViT     Color-Shift
 Loss     Loss          Discriminator   Discriminator
                          │
                          ▼
                    Stage-1 Model
                          │
                          ▼
                     Teacher 选择
                          │
                          ▼
                   Pseudo RGB 生成
                          │
                          ▼
                        Stage 2
                     伪配对监督训练
                          │
                          ▼
                     Final ISP Model
```

\---

# 可能的应用方向

本项目可以用于：

* Learned Image Signal Processing
* 手机相机 ISP
* RAW-to-RGB 转换
* Computational Photography
* Camera Color Rendering
* 移动端图像增强
* Camera Domain Adaptation
* Unpaired Image-to-Image Learning
* Neural ISP Research
* Edge AI Imaging
* 轻量级视觉模型
* 智能手机计算摄影

\---

# 后续可优化方向

后续可以继续研究：

* 低照度 / 夜景 RAW ISP
* 室内颜色稳定性
* Stage 2 Teacher / Student 训练稳定性
* RAW Sensor Noise Modeling
* Exposure-aware ISP
* Camera White Balance Modeling
* Highlight Reconstruction
* Local Tone Mapping
* HDR RAW Processing
* Lightweight Attention
* Knowledge Distillation
* Quantization-aware Training
* Mobile Deployment
* TensorRT / ONNX 加速
* 实时 RAW-to-RGB 推理
* 不同 Camera Sensor 之间的 Domain Adaptation

\---

核心研究思路：

```text
Unpaired RAW
    │
    ▼
Learned Lightweight ISP
    │
    ▼
High-Quality RGB
```

\---

# Author

**zyeyo**

Repository:

```text
unpaired\_AIISP\_DH
```

