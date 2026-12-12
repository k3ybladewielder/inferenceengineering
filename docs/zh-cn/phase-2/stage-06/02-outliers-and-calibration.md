# 02 — *Outliers* 与校准

[← 01 — 数值表示](./01-numerical-representation.md) · [关卡 6 索引](./README.md) · **下一篇：** [03 — 硬件执行（*W4A16* vs. *W8A8*）→](./03-hardware-execution-w4a16-vs-w8a8.md)

---

仅仅把大语言模型的数值四舍五入到 8 比特或 4 比特往往会毁掉其准确率，因为极少数内部信号会远远飙升到其余信号之上。校准算法在部署前利用一小份文本样本离线重缩放或调整权重，在不拖慢 GPU 执行的前提下保全精度。

## 核心概念与基础术语

本文中使用的所有技术术语、数值格式、硬件概念与校准算法均按依赖顺序定义如下：

1. **Transformer 与线性层基础：**
   * **权重（$W$）、激活值（$X$）与隐藏状态：** 权重是线性层 $Y = XW$（$W \in \mathbb{R}^{K \times N}$）中的已学习参数；激活值（或隐藏状态）是针对 $M$ 个 *token*、跨越 $K$ 个输入通道与 $N$ 个输出神经元在各层间流动的中间张量（$X \in \mathbb{R}^{M \times K}$）。
   * **残差流（Residual Stream）、`LayerNorm` 与 `RMSNorm`：** 残差流是在 *Transformer* 模块间传递的累加向量和；`LayerNorm` 与 `RMSNorm` 是重缩放激活值以稳定幅值的归一化层。
   * **`QKV`、`Out_proj`（`O_proj`）、`V_proj`、`Gate/Up`、`Down_proj`、`SwiGLU` 与 `SiLU`：** 每个 *Transformer* 模块内部的标准投影。`QKV` 生成 Query、Key 与 Value 向量；`V_proj` 与 `O_proj` 投影 Value 与注意力输出；`Gate/Up` 与 `Down_proj` 借助 `SwiGLU` 门控激活（`SiLU` 非线性）构成前馈 MLP。
   * **Perplexity（PPL）与分布外（OOD）领域：** *Perplexity* 衡量语言模型预测的不确定性（越低越好）。OOD 领域指校准样本中未充分覆盖的文本类型（如代码、数学或非英语文本）。

2. **量化与 *Outlier* 概念：**
   * **`RTN`（Round-to-Nearest，最近邻舍入）：** 不做任何校准调整、直接将每个数舍入到最近网格值的朴素量化。
   * **`FP16`、`BF16`、`INT8`、`INT4`、`UINT4`、`FP8` 与 `MXFP8`：** 16 位（`FP16`、`BF16`）、8 位（`INT8`、`FP8`、带 32 元素块缩放的 `MXFP8`）与 4 位（有符号 `INT4`、无符号 `UINT4`）格式。
   * **`W8A8`、`W4A16`、`W3A16` 与 `W2A16`：** 位宽简写，其中 `W` 为权重位数、`A` 为激活位数（例如 *W4A16* = 4 比特权重、16 比特激活）。
   * **缩放因子（$s$，$\Delta$）、*Per-Token*、*Per-Channel* 与 *Group-Wise*（$g=128$）缩放：** 按每个 *token* 行、每个输出列或沿 $K$ 维每 $g$ 个连续元素切片共享的步长。
   * **Activation Outliers 与 `LLM.int8()`：** ***Activation outliers*** 是幅值在每个 *token* 上都达到正常值 $20\times$–$100\times$ 的固定特征通道（$\le K$ 的 $0.1\%$）。`LLM.int8()` 将这些 *outlier* 列隔离保存在 `FP16` 中，同时将其余正常列保持在 `INT8`。
   * **Attention Sink：** 累积了不成比例的巨大注意力或激活幅值的早期/锚点 *token*。
   * **校准数据集（Pile、C4、WikiText-2）：** 通过模型 *forward pass* 运行的一小批 128–512 条代表性文本序列，用于在不进行反向传播的情况下收集激活统计量。

3. **GPU 硬件与 *Kernel* 执行：**
   * **GEMM、归约维度（$K$）与 BLAS `GEMM`：** 沿共享内维 $K$ 求和的通用矩阵乘法（$Y = XW$）；BLAS `GEMM` 是标准的高性能稠密矩阵乘法例程。
   * **Tensor Core（`IMMA`）、GPU Warps 与 FLOPs：** `IMMA` 是整数 *Tensor Core* 矩阵乘法单元；一个 *warp* 是 32 个锁步执行的 GPU 线程；FLOPs 统计浮点算术运算次数。
   * **HBM 带宽、合并读取（Coalesced Reads）与 *Kernel* 融合 / Epilogue：** HBM 是片外 GPU 显存。当相邻线程读取连续内存地址时发生合并读取（分散聚集会阻塞 HBM）。*Kernel* 融合将逐元素数学合并到前一个 GPU *kernel* 的末尾（*epilogue*），避免额外的显存读写遍数。
   * **Marlin *Kernel* 与 `g_idx`：** 一种高速融合 *W4A16* GPU *kernel*；`g_idx` 是在权重列重排时使用的分组索引查找表。

4. **校准算法与数学工具：**
   * **`SmoothQuant`（$\alpha$、$\text{diag}(s)$）：** 一种 *W8A8* 算法，通过 $Y = (X\text{diag}(s)^{-1})(\text{diag}(s)W)$ 将量化难度从激活值迁移到权重上，并将 $s^{-1}$ 折叠进前驱归一化层。
   * **`AWQ`（Activation-Aware Weight Quantization）与 Frobenius 范数（$\|\cdot\|_F$）：** 一种 *W4A16* 算法，在量化前将前 0.1%–1% 的显著权重通道（按平均激活幅值 $\mathbf{s}_X$ 挑选）放大以加以保护，并使用 $\alpha$ 上的 20 点网格搜索最小化 Frobenius 范数（矩阵 $\ell_2$ 重建误差）。
   * **`GPTQ` 与 `OBQ`（Optimal Brain Quantization）：** 二阶量化方法，通过主动调整剩余未量化权重来补偿已量化权重产生的舍入误差。
   * **Hessian（$H = 2XX^\top$）、逆 Hessian（$H^{-1}$）与拉格朗日乘子：** $H$ 是逐层输出平方误差的二阶曲率矩阵；$H^{-1}$ 编码跨通道相关性，用于（借助拉格朗日乘子）求解带约束二次误差最小化问题以获得最优权重更新。
   * **Cholesky 分解与阻尼（Dampening，$\lambda I$，$\text{Tr}(H)$）：** Cholesky 分解将正定矩阵分解为三角因子（$L L^\top$）以保证数值稳定性；阻尼项加上 $\lambda I$（与矩阵迹 $\text{Tr}(H)$ 即对角元素之和成正比），确保特征值保持严格为正。
   * **`actorder`（`desc_act`）：** 一项 GPTQ 选项，按 $\text{diag}(H)$ 降序量化各列（激活能量最高者优先），使剩余列能够对其进行误差补偿。

---

## 1. 大型 *Transformer* 中的 *Activation Outliers* 现象

如果 *Transformer* 的权重与激活值都是干净、各向同性的高斯张量，朴素的最近邻舍入（`RTN`）量化到 `INT8` 或 `FP8` 将毫不费力地保持精度。然而在现实中，一旦自回归 *Transformer* 规模突破 **~67 亿（6.7B）参数**，其内部隐藏状态就会发生一次剧烈的相变——这一现象最早由 Dettmers 等人（`LLM.int8()`，2022）系统刻画。

### 1.1 突现特征 *Outliers* 解剖

1. **极端的幅值悬殊（$20\times\text{--}100\times$）：** 当 $X \in \mathbb{R}^{M \times K}$ 中绝大多数（>99.9%）的激活值落在 $[-3.0, +3.0]$ 内时，极少数**固定的隐藏维通道**（通常 $\le K$ 的 $0.1\%$，例如 $K = 4096$ 或 $8192$ 中的 4 到 20 个特定索引）却稳定呈现 **$20$ 到 $100+$** 的幅值。
2. **通道系统性，而非 *Token* 随机性：** 这些 *outliers* **并非**孤立出现在单个 *token* 上的随机尖峰。一旦模型跨越 ~6.7B 突现阈值，**完全相同的通道索引 $j \in \mathcal{O}$** 会在**序列中的每一个 *token*** 以及**绝大多数 *Transformer* 层**中持续爆发出高幅值（由残差流穿过 `LayerNorm`/`RMSNorm` 的累积效应以及 *attention sink* / 方差编码机制所驱动）。
3. **权重与激活值之间的非对称性：**
   * **权重 $W$** 跨通道分布规律、平滑且行为良好（极少超过 $\pm 0.5$ 至 $\pm 2.0$），使得 `INT8` 或 `FP8` 权重量化相对直接。
   * **激活值 $X$** 表现出剧烈的**通道间方差**（跨列 $k$ 相差高达 $100\times$），而在任意给定通道 $k$ 内部跨 *token* $m$ 却相对均匀。

### 1.2 为何 *Outliers* 会击穿标准激活量化

考虑对单行 *token* $x_m \in \mathbb{R}^{K}$ 执行***per-token* 动态 `INT8` 量化**，其中通道 $j^* = 1024$ 的值为 $x_{m, 1024} = 64.0$，而其余 4095 个通道均位于 $[-1.0, +1.0]$：

$$s_x[m] = \frac{\max_k |x_{m, k}|}{127} = \frac{64.0}{127} \approx 0.504$$

每一个 $|x_{m, k}| < 0.252$ 的正常通道都会一模一样地舍入为 **`0`**，而 $[-1.0, +1.0]$ 内其余正常值则被压缩进区区 **5 个整数层级**（`{-2, -1, 0, +1, +2}`）——有效精度仅剩 **~2.3 比特**！

```text
Channel Index k:      0       1       2   ...   1024 (Outlier)  ...  4095
True Activation x: [ 0.21,  -0.48,   0.11, ... ,   64.00,       ..., -0.35 ]
Per-Token Scale s:  64.0 / 127 = 0.5039
Quantized INT8 q:  [   0,     -1,      0,  ... ,    127,        ...,   -1  ]
Dequantized x_hat: [ 0.00,  -0.50,   0.00, ... ,   64.00,       ..., -0.50 ] -> 正常特征被彻底抹除！
```

* **为何 *per-channel* 激活缩放（$s_x[k]$）无法直接用于 GEMM：** 在 PyTorch 记法中，*per-token* 缩放计算 `X.abs().max(dim=-1, keepdim=True)`（形状 `[M, 1]`），它可以干净地提到 `X @ W` 外部。相比之下，沿特征维度 $k$ 缩放（`X.abs().max(dim=0)`，形状 `[1, K]`）恰好落在 $Y_{mn} = \sum_{k=1}^K X_{mk} W_{kn}$ 的**归约维度**上。依赖于 $k$ 的缩放因子 $s_x[k]$ 无法被提到 *Tensor Core* `IMMA`/`FP8` 点积之外，除非在内层循环中反量化（或采用类似 `MXFP8` 在 $k=32$ 处的细粒度硬件块缩放）。
* **为何 `LLM.int8()` 混合精度分解过慢：** 将 $X$ 与 $W$ 拆分成 `FP16` *outlier* 列（$\mathcal{O}$）与 `INT8` 正常列（$[K] \setminus \mathcal{O}$），需要从显存中分散聚集非连续列、运行两次独立的 GEMM 并相加结果——这些额外开销使 `LLM.int8()` 在现代 GPU 上甚至**比纯 `FP16` 更慢**。

为了保留**纯粹、稠密、高速的整数/FP8/INT4 GEMM**，校准算法利用小型校准数据集（通常为来自 Pile/C4/WikiText-2 的 128–512 条序列）离线变换权重与缩放因子，从而使标准的连续矩阵乘法得以保全精度。

---

## 2. *SmoothQuant*：将量化难度从激活值迁移到权重

由 Xiao 等人（2023）提出的 ***SmoothQuant*** 以**零运行时混合精度开销**解决了 *W8A8* 的激活 *outlier* 瓶颈——其洞见在于激活值难以跨通道量化，而权重在相同的通道维度上却极易量化。

### 2.1 通过对角尺度迁移实现数学等价

对于任意线性投影 $Y = X W$（$X \in \mathbb{R}^{M \times K}, W \in \mathbb{R}^{K \times N}$），对于任意正的逐通道平滑向量 $s \in \mathbb{R}_{>0}^{K}$，我们都可以插入单位矩阵 $I = \text{diag}(s)^{-1} \text{diag}(s)$ 而不改变精确的数学输出：

$$Y = X W = \left( X \, \text{diag}(s)^{-1} \right) \cdot \left( \text{diag}(s) \, W \right) = \widehat{X} \, \widehat{W}$$

用 PyTorch 的话说，这相当于把 `X` 的第 `j` 列除以 `s[j]`（`X / s[None, :]`），同时把 `W` 的第 `j` 行乘以 `s[j]`（`W * s[:, None]`）。将 $X$ 的第 $j$ 列除以 $s_j$ 会把 *outlier* 激活通道 $j$ 压回正常区间，而将 $W$ 的第 $j$ 行乘以 $s_j$ 则放大了对应输入通道权重行的幅值——在两个张量被舍入之前**把量化难度从 $X$ 迁移到了 $W$**。

### 2.2 平衡因子 $\alpha$

$s_j$ 应该取多大？
* 若 $s_j$ 过小，$\widehat{X}_{:, j}$ 中依然残留 *outliers*。
* 若 $s_j$ 过大，$\widehat{W}_{j, :}$ 会产生权重 *outliers*，损害 *per-tensor*/*per-channel* 权重量化。

*SmoothQuant* 通过基于校准集逐通道激活最大值校准的超参数 $\alpha \in [0, 1]$ 来定义最优迁移强度：

$$s_j = \frac{\left( \max(|X_{:, j}|) \right)^{\alpha}}{\left( \max(|W_{j, :}|) \right)^{1 - \alpha}}$$

* **$\alpha = 0.5$**（OPT、BLOOM、LLaMA-1/2 的默认值）：均分动态范围难度，使 $\max(|\widehat{X}_{:, j}|)$ 与 $\max(|\widehat{W}_{j, :}|)$ 拥有平衡的尺度。
* **$\alpha \in [0.75, 0.85]$**（例如 GLM-130B 或具有极端激活尖峰的模型）：将更多动态范围转移给权重，因为权重在 *per-channel* 量化下能更好地承受较高方差。

### 2.3 离线权重折叠与运行时融合

推理时 $\text{diag}(s)^{-1}$ 在何处执行？
1. **注意力 `QKV` 与 MLP `Gate/Up` 投影：** 这些层紧接在 `LayerNorm` 或 `RMSNorm` 之后：
   $$\text{Norm}(x) = \frac{x - \mu}{\sigma} \odot \gamma + \beta$$
   我们离线将 $\text{diag}(s)^{-1}$ 直接折叠进归一化层的仿射参数中：
   $$\gamma' = \gamma \oslash s, \qquad \beta' = \beta \oslash s$$
   结果：**运行时真正零额外 FLOPs、零额外显存读取！**
2. **注意力 `Out_proj` 与 MLP `Down_proj`：** 在 `V` $\to$ `O_proj` 或 `SwiGLU` $\to$ `Down_proj` 之间不存在归一化层。此时要么：
   * 将 $s^{-1}$ 折叠进前驱 `V_proj` / `Up_proj` 的输出权重中（针对跨头的 `V` $\to$ `O_proj` 等线性路径），要么
   * 对于非线性激活（`SwiGLU`），将与 $s^{-1}$ 的轻量逐元素乘法融合进 `Down_proj` 之前的 SiLU/量化 *epilogue kernel* 中。

### 2.4 *SmoothQuant* 的失效模式

* **亚 4 比特坍塌：** 将 $80\times$ 的激活 *outlier* 迁移进权重，会迫使某些权重行被放大 $\sim 9\times\text{--}30\times$。在 `INT8`（255 个层级）下权重能轻松消化这一放大；但在 `INT4`（15 个层级）下，放大某一行会毁掉张量其余部分的精度，除非配合 *group-wise* 缩放使用。
* **校准集峰值敏感性：** 由于 $s_j$ 依赖 $\max(|X_{:, j}|)$，若校准集不具代表性（例如缺少代码或多语言 *token* 的短示例提示词），就会低估某些通道的 $s_j$，导致运行时截断。

---

## 3. *AWQ*：激活感知权重量化（Activation-Aware Weight Quantization）

不同于 *SmoothQuant* 面向 *W8A8*（同时量化权重与激活），***AWQ***（Lin 等人，2023）面向 ***W4A16***（4 比特权重、16 比特激活）。

### 3.1 核心洞察：权重的显著性寄居在激活值中

在 *W4A16* 中，激活值保持在 `FP16`/`BF16`，因此激活 *outliers* **不会**遭遇量化截断。然而，对权重做均匀的 `RTN` `INT4` 量化依然会导致 *perplexity* 严重恶化。为什么？

考察点积 $y = \sum_{j=1}^K x_j w_j$ 中的某一项。权重舍入误差 $\Delta w_j = \hat{w}_j - w_j$ 会被**输入激活幅值** $|x_j|$ 线性放大：

$$|\hat{y} - y| = \left| \sum_{j=1}^K x_j (\hat{w}_j - w_j) \right|$$

如果通道 $j^*$ 的 $|x_{j^*}| = 40.0$ 而正常通道 $|x_j| = 0.4$，那么 $w_{j^*}$ 上一个微小的舍入误差引发的输出扰动，将是 $w_j$ 上相同误差的 **$100\times$**！实证表明，只要保护好**前 0.1%–1% 的显著权重通道**（依据平均激活幅值 $\frac{1}{M}\sum_m |X_{m, j}|$ 挑选，而*非*依据权重幅值 $|W_{j,:}|$），即可恢复几乎全部的 `FP16` 精度。

### 3.2 无需混合精度的显著权重保护

把 1% 的权重列保留为 `FP16` 而把 99% 设为 `INT4`，会造出不规则的稀疏-稠密硬件布局并阻塞 GPU *warp*。*AWQ* 通过在权重上施加**等价逐通道缩放** $s_j \ge 1$ 彻底消除了混合精度，其误差分析推导如下：

设某个权重组 $w$ 的组缩放因子为 $\Delta = \frac{\max(|w|)}{2^{b-1}-1}$（对称）或区间/15（非对称），量化误差为 $\text{Err}(Q(w)) = \Delta \cdot \text{RoundErr}(w/\Delta)$，其中 $|\text{RoundErr}(\cdot)| \le 0.5$。现在在量化前将显著通道 $j$ 放大 $s_j > 1$ 倍，同时将激活 $x_j$ 除以 $s_j$：

$$Q(w_j \cdot s_j) \cdot \frac{x_j}{s_j} = \Delta' \cdot \left( \frac{w_j s_j}{\Delta'} + \text{RoundErr}\!\left(\frac{w_j s_j}{\Delta'}\right) \right) \cdot \frac{x_j}{s_j}$$

假设 $w_j s_j$ 没有成为整个组里的主导最大值（或者仅温和推高 $\Delta' \approx \Delta$，同时降低了通道 $j$ 上的相对步长）：

$$\text{通道 } j \text{ 上的输出误差} = \left( \frac{\Delta'}{\Delta} \cdot \frac{1}{s_j} \right) \cdot \Delta \cdot \text{RoundErr}(\cdot) \cdot x_j$$

只要 $\Delta' / \Delta < s_j$，放大显著通道 $j$ 就能将其输出重建误差最多缩小 **$1/s_j$**！然而，把 $s_j$ 设得任意大又会撑大组缩放因子 $\Delta'$，伤害同一组内所有*非显著*通道的精度。

### 3.3 网格搜索校准目标

*AWQ* 无需反向传播或 Hessian 求逆即可干净地求解这一权衡。对于每一层/模块：
1. 计算逐通道平均激活幅值向量 $\mathbf{s}_X \in \mathbb{R}^K$，其中 $s_{X, j} = \frac{1}{M}\sum_{m=1}^{M} |X_{m, j}|$。
2. 将候选缩放向量参数化为 $\mathbf{s} = \mathbf{s}_X^{\alpha}$，并在一个快速的 20 点网格上搜索 $\alpha \in [0, 1]$（$\alpha \in \{0.00, 0.05, \dots, 1.00\}$）：
   $$\alpha^* = \arg\min_{\alpha \in [0, 1]} \left\| Q\!\left(W \cdot \text{diag}(\mathbf{s}_X^\alpha)\right) \left(\text{diag}(\mathbf{s}_X^\alpha)^{-1} X\right) - W X \right\|_F$$
3. 将 $\text{diag}(\mathbf{s}^*)^{-1}$ 折叠进前驱 `LayerNorm`/`RMSNorm` 或前驱线性层（若相邻层是非线性激活，则存为 `FP16` 预缩放向量）。

**为何 *AWQ* 具备极佳的泛化能力：** 由于 *AWQ* 仅依赖**一阶平均幅值** $\mathbf{s}_X$ 并在每层只搜索单个标量 $\alpha$，它无法对校准文本过拟合——这使得 *AWQ* 即使仅用 128 条校准序列，在分布外领域（代码、多语言、推理）上依然表现出非凡的鲁棒性。

---

## 4. *GPTQ*：二阶最优脑量化（Optimal Brain Quantization）

不同于 *AWQ* 在舍入前优化对角通道缩放，***GPTQ***（Frantar 等人，2023）直接修改**量化后的整数值本身**，利用二阶曲率通过调整同一行中*尚未量化的后续权重*来补偿已量化权重的误差。

### 4.1 逐层重建与 Hessian 推导

考虑单个线性层 $W \in \mathbb{R}^{K \times N}$（按每个输出神经元一行 $w \in \mathbb{R}^K$ 的行主序记法，我们独立量化每个输出行；此处 $X \in \mathbb{R}^{K \times M}$ 表示堆叠的校准输入）。*GPTQ* 不孤立地最小化权重误差 $\|W - \widehat{W}\|_F^2$，而是最小化校准输入上的**实际层输出误差**：

$$\min_{\widehat{W}} \| W X - \widehat{W} X \|_2^2 = \sum_{n=1}^{N} \| w_n^\top X - \hat{w}_n^\top X \|_2^2$$

将损失函数 $L(w) = \| w^\top X - \hat{w}^\top X \|_2^2$ 在未量化最优点 $w$ 处做二阶泰勒展开（由于 $\delta w = 0$ 已是极小值点，梯度 $\nabla L(w) = 0$）：

$$\delta L \approx \frac{1}{2} \delta w^\top H \, \delta w, \qquad \text{其中 } H = 2 X X^\top \in \mathbb{R}^{K \times K}$$

这里 $H$ 是平方重建损失的 Hessian（曲率）矩阵——本质上是未归一化的输入特征协方差矩阵。尤为关键的是，**$H = 2 X X^\top$ 仅取决于层输入 $X$，并在该线性层的所有 $N$ 个输出通道间完全共享**，因此每层只需对其求逆一次，而非 $N$ 次！

### 4.2 最优脑量化（OBQ）更新公式

假设我们将权重索引 $q$ 从 $w_q$ 量化为 $\text{quant}(w_q)$，引入约束 $\delta w_q = \text{quant}(w_q) - w_q$。通过拉格朗日乘子求解带约束二次最小化问题 $\min_{\delta w} \frac{1}{2}\delta w^\top H \delta w \text{ s.t. } e_q^\top \delta w = \text{quant}(w_q) - w_q$，即可得到最小损失增量以及所有剩余未量化权重的最优补偿更新 $\delta_F$：

$$\Delta L_q = \frac{\left(\text{quant}(w_q) - w_q\right)^2}{2 [H^{-1}]_{qq}}, \qquad \delta_F = - \frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}} \cdot H^{-1}_{:, q}$$

通俗地说：如果量化 $w_q$ 将其向上舍入了 $+0.02$，*GPTQ* 就会沿着 $H^{-1}$ 的第 $q$ 列调整其余未量化权重 $w_{j > q}$，使相关的输入特征在最终输出 $Y$ 中恰好抵消掉这 $+0.02 \cdot x_q$ 的扰动！

### 4.3 将 OBQ 扩展至 175B 模型的三大突破

经典 OBQ 跑一个小 ResNet 就要数小时，因为它贪心地为每一行 $n$ 挑选*不同*的最优权重顺序 $q$，迫使系统执行 $O(N \cdot K^3)$ 次独立的 Hessian 求逆（$O(d_{\text{row}} \cdot d_{\text{col}}^3)$）。*GPTQ* 凭借三项洞察将复杂度降至 $O(K^3 + N K^2)$（70B–175B 模型仅需数分钟至数小时）：

1. **任意固定列顺序：** 对于大维度 $K$（4096+），按**单一共享顺序**同时跨全部 $N$ 行量化各列，与逐行贪心排序相比精度差距微乎其微。由于所有行共享完全相同的 $H^{-1}$ 序列，更新可以一次性跨全部 $N$ 行向量化！
2. **惰性批更新（$B = 128$）：** 每量化一列 $q$ 就更新整个剩余矩阵 $W_{:, q+1:}$ 会严重受限于 HBM 带宽。*GPTQ* 将列划分为大小为 $B = 128$ 的块：
   * 在块 $[i, i+B)$ 内部，利用 $H^{-1}$ 的 Cholesky 因子对块内各列立即应用误差补偿。
   * 累积归一化误差 $E = (W_{\text{block}} - Q_{\text{block}}) / \text{diag}(H^{-1}_{\text{block}})$，并在 128 列块结束时通过**单次稠密矩阵乘法（BLAS `GEMM`）**一并更新**所有剩余列** $W_{:, i+B:}$：
     $$W_{:, i+B:} \leftarrow W_{:, i+B:} - E \cdot H^{-1}_{i:i+B, \, i+B:}$$
3. **带阻尼的 Cholesky 分解：** 对 $H^{-1}$ 反复执行秩-1 高斯消元会累积浮点舍入漂移，甚至可能让特征值翻负并引发权重更新爆炸。*GPTQ* 通过添加与平均对角能量成比例的**阻尼（*dampening*）**（通常 $p = 0.01$）来稳定 $H$：
   $$H_{\text{damp}} = H + \lambda I, \qquad \lambda = p \cdot \frac{\text{Tr}(H)}{K}$$
   并一次性预计算上三角 Cholesky 因子 $L = \text{cholesky}(H_{\text{damp}}^{-1})^\top$，彻底免除迭代式矩阵求逆。

### 4.4 `actorder`（`desc_act`）权衡

开启 `desc_act=True` 会按 **$\text{diag}(H)$ 降序**排列各列（先量化输入激活能量最大的列，此时所有剩余列都还可用于补偿！）。这会稳定改善 `INT4` 的 *perplexity*，尤其在 `g=128` 或 *per-channel* 模型上，**但会带来显著的运行时惩罚**：由于分组缩放索引现在遵循置换后的列序而非连续的 $K$ 序，朴素的 *W4A16* *kernel* 必须执行非合并的激活聚集读取（`X[:, perm]`），使 *decode* 变慢 15%–40%，除非经过精心重排打包（如 `Marlin` 对 `g_idx` 洗牌的支持）。

---

## 5. 正面交锋对比：*SmoothQuant* vs. *AWQ* vs. *GPTQ*

| 维度 | **SmoothQuant** | **AWQ** | **GPTQ** |
| :--- | :--- | :--- | :--- |
| **目标区间** | ***W8A8***（`INT8`/`FP8` *prefill* 与大 *batch*） | ***W4A16***（`INT4`/`UINT4` 显存受限 *decode*） | ***W4A16*** / `W3A16` / `W2A16` |
| **核心机制** | 对角尺度迁移 $s = \frac{\max(\|X\|)^\alpha}{\max(\|W\|)^{1-\alpha}}$ | 激活显著性保护 $\mathbf{s} = \mathbf{s}_X^\alpha$ + 网格搜索 | 二阶 Hessian 误差补偿 $\delta_F \propto H^{-1}_{:,q}$ |
| **是否修改量化网格值？** | 否（等价缩放 $X$ 与 $W$ 后执行 RTN） | 否（等价缩放 $X$ 与 $W$ 后执行 RTN） | **是**（主动偏移未量化权重） |
| **校准统计量** | 通道最大值 $\max(\|X_j\|)$ | 通道平均绝对值 $\text{mean}(\|X_j\|)$ | 二阶输入协方差 $H = 2XX^\top$ |
| **校准计算成本** | 数秒—数分钟（仅前向传播） | 数分钟（前向传播 + 20 点 $\alpha$ 网格） | 数十分钟—数小时（Cholesky + 块更新） |
| **对校准集的过拟合风险** | 低（主要对峰值 *outliers* 敏感） | **极低**（每层仅 1 个标量 $\alpha$） | **中等**（在较小/有偏校准集上可能对 $H$ 过拟合） |
| **运行时 *Kernel* 影响** | 折叠进 Norm 后零开销；需要 *W8A8* GEMM | 折叠后零开销；使用标准 Marlin/AWQ *W4A16* | 标准 Marlin *W4A16*（`desc_act=False`）；开启 `desc_act=True` 有聚集惩罚 |

---

## 6. 校准流水线与执行轨迹

### 6.1 校准流水线对比

```mermaid
flowchart TD
    CAL["校准数据集 (128-512 条序列, 如 Pile / WikiText-2 / Code)"] --> FWD["逐层前向传播"]

    FWD --> SQ["SmoothQuant 路径 (目标: W8A8)"]
    FWD --> AWQ["AWQ 路径 (目标: W4A16)"]
    FWD --> GPTQ["GPTQ 路径 (目标: W4A16 / W3A16)"]

    SQ --> SQ1["记录通道峰值 max(|X_j|)"]
    SQ1 --> SQ2["计算 s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)"]
    SQ2 --> SQ3["将 diag(s)^-1 折入前驱 Norm 并将 diag(s) 乘入 W"]
    SQ3 --> SQ4["RTN 量化 W 并校准 X 缩放因子 (INT8 / FP8)"]

    AWQ --> AWQ1["记录通道平均显著性 s_X = mean(|X_j|)"]
    AWQ1 --> AWQ2["网格搜索 [0,1] 内的 alpha 最小化 ||Q(W*s)*X/s - WX||"]
    AWQ2 --> AWQ3["将 diag(s)^-1 折入前驱层并放大 W_salient"]
    AWQ3 --> AWQ4["Group-Wise RTN 量化为 UINT4 (g=128)"]

    GPTQ --> GPTQ1["累积 Hessian H = 2 * X * X^T"]
    GPTQ1 --> GPTQ2["阻尼 H + lambda*I 并计算 H^-1 的 Cholesky 分解"]
    GPTQ2 --> GPTQ3["块循环 (B=128): 量化列 q 并通过 H^-1 补偿"]
    GPTQ3 --> GPTQ4["惰性 GEMM 更新剩余未量化列"]
```

### 6.2 校准数据集遍历：Hessian / 激活统计量与权重更新

```mermaid
sequenceDiagram
    autonumber
    participant DS as "校准数据集"
    participant Mod as "Transformer 模块 (第 L 层)"
    participant Stat as "校准统计收集器"
    participant Solver as "AWQ / GPTQ 求解器"
    participant Quant as "量化 Checkpoint"

    loop 遍历 N 个校准 batch (例如 128 x 2048 tokens)
        DS->>Mod: 送入 token batch X_in
        Mod->>Stat: 钩取进入 Linear(W) 的输入 X
        Stat->>Stat: 累加 s_X += sum(|X|) 与 H += 2 * X * X^T
        Mod->>Mod: 执行原始 FP16 前向传播生成下一层 X_out
    end

    Stat->>Solver: 传入累积的 s_X、H 与 FP16 权重 W

    alt AWQ 校准
        Solver->>Solver: 扫描 [0.0..1.0] 内的 alpha，评估 ||Q(W*s)*X/s - WX||_F
        Solver->>Mod: 将最优 diag(s^*)^-1 折入前驱 RMSNorm gamma
        Solver->>Quant: 打包 UINT4 权重 + FP16 分组缩放因子 (g=128)
    else GPTQ 校准
        Solver->>Solver: 向 H 添加阻尼 lambda*I 并计算 Cholesky(H^-1)
        loop 遍历大小为 B=128 的列块
            Solver->>Solver: 量化列 q 并在块内施加误差 delta_F
            Solver->>Solver: 对剩余列 W[:, i+B:] 执行惰性 BLAS GEMM 更新
        end
        Solver->>Quant: 打包 INT4 权重 + FP16 分组缩放因子 (g=128)
    end

    Quant->>Mod: 将量化后的层输出前向传播为第 L+1 层的输入
```

*（注意至关重要的最后一步：顺序逐层校准会将第 $L$ 层的**量化后**输出作为第 $L+1$ 层的输入 $X$，使第 $L+1$ 层得以自适应上游的量化噪声！）*

---

[← 01 — 数值表示](./01-numerical-representation.md) · [关卡 6 索引](./README.md) · **下一篇：** [03 — 硬件执行（*W4A16* vs. *W8A8*）→](./03-hardware-execution-w4a16-vs-w8a8.md)
