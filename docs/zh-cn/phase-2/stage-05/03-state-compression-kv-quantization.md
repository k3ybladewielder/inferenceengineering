# 03 — 状态压缩：*KV Cache* 量化与 *Outlier* 物理机制

[← 上一篇：*Chunked Prefill*](./02-hybrid-scheduling-chunked-prefill.md) · [关卡 5 概览](./README.md) · [下一篇：*Offloading* 层级 →](./04-offloading-hierarchy.md)

---

随着对话增长到数万个 *token*，Key-Value（*KV*）缓存所占用的 GPU 显存甚至会超过模型权重本身，并拖慢每一个生成 *token* 的速度。本节将阐明如何将 *KV* 张量压缩为每个数值更少的比特数——以及为何 Key 与 Value 必须沿着不同的坐标轴进行压缩才能保住精度。

## 核心概念与基础术语

* **KV Cache、$L$、$H_{\text{kv}}$、$d_{\text{head}}$、$S$ 与 $B$：** 在推理期间，模型保存全部 $L$ 个 *Transformer* 层中每个 *token* 的 **Key ($K$)** 与 **Value ($V$)** 向量以避免重复计算。单层的 *KV Cache* 跨越序列长度 $S$ 与批大小 $B$，存储 $H_{\text{kv}}$ 个注意力头、每个头包含 $d_{\text{head}}$ 个特征维度。
* **GQA（Grouped-Query Attention，分组查询注意力）：** 一种节省显存的 *Transformer* 设计，让多个 Query 头共享数量更少的 Key/Value 头（$H_{\text{kv}}$），例如 *KV* 头数比 Query 头数少 $8\times$。
* **HBM、Decode 与 ITL：** **HBM（High Bandwidth Memory）**是 GPU 的主 VRAM。在 ***decode***（每次生成一个 *token*）期间，GPU 的瓶颈在于从 HBM 读取权重与 *KV Cache* 的速度，这直接决定了 **ITL（Inter-Token Latency）**——即流式输出 *token* 之间的延迟。
* **量化与精度格式（FP16、BF16、FP8 E4M3/E5M2、INT8、INT4、INT2）：** **量化（*Quantization*）**减少存储每个数值所需的比特数（$b_{\text{elem}}$）。标准 **FP16/BF16** 使用 16 比特（$2\text{ B}$）。**FP8** 使用 8 比特（$1\text{ B}$）：**E4M3** 拥有 1 个符号位、4 个指数位与 3 个尾数（精度）位（范围 $\pm 448$，将 `0x7F`/`0xFF` 保留为 `NaN` 非数值，无无穷大 `Inf`），而 **E5M2** 则以 1 个尾数位换取更宽的指数范围（$\pm 57344$）。**INT8**、**INT4** 与 **INT2** 分别存储 8、4 或 2 比特整数。
* **对称量化 vs. 非对称量化、缩放因子（$s$）与零点（$z$）：** **对称量化（*Symmetric quantization*）**使用单个**缩放因子** $s$ 围绕零点映射浮点值（`round(x / s)`，截断至 $[-Q_{\max}, Q_{\max}]$）。**非对称（仿射）量化（*Asymmetric quantization*）**额外引入**零点（*zero-point*）**偏移 $z$（`round((x - z) / s)`），使偏斜分布（全正或全负）能够充分利用 $[0, 2^b - 1]$ 的完整整数区间。
* **静态量化 vs. 动态量化与校准（Calibration）：** **静态量化**使用小型**校准数据集**离线预计算固定缩放因子（记录最大绝对值 `absmax`，或使均方误差最小化的 **MSE 最优**分位数）。**动态量化**则在运行时利用高速 GPU ***warp* 归约**（跨 32 线程的并行 `max`/`min`）即时计算 $s$ 与 $z$。
* **缩放粒度（Per-Tensor、Per-Head、Per-Token、Per-Channel、组大小 $G_s$）：** 定义哪些元素共享同一个缩放因子 $s$：***per-tensor***（整层共用 1 个 $s$）、***per-head***（每个 *KV* 头一个）、***per-token***（沿单个 *token* 的 $d_{\text{head}}$ 或子组 $g$ 按行计算），或 ***per-channel***（针对单个特征通道，沿一组 $G_s$ 个 *token* 按列计算）。
* **Outliers、Attention Sinks、L2 范数、KIVI 与 KVQuant：** ***Outliers***（离群值）指比邻近元素大 $10\times$–$100\times$ 的少数数值。**注意力汇 *token*（*Attention sink tokens*）**（例如 *token* 0）会吸引极高的注意力权重，且通常拥有很大的 **L2 范数**（整体向量幅值）。**KIVI** 与 **KVQuant** 是围绕“Key 具有持久的*通道维*离群值，而 Value 具有**token* 维*尖峰”这一发现而设计的 *KV* 压缩方法。
* **RoPE（Pre-RoPE vs. Post-RoPE）：** **RoPE（Rotary Position Embeddings）**将成对的 Key 通道 $(2i, 2i+1)$ 旋转一个位置相关角 $\theta_i(t)$——在**高频通道对**中快速震荡，在**低频通道对**中缓慢变化。***Pre-RoPE*** 在旋转前量化 $K$；***Post-RoPE*** 在旋转后量化 $K$。
* **流式残差缓冲区（Streaming Residual Buffer）：** 一个未量化的小型 FP16/BF16 缓冲区，暂存最新的 $r < G$ 个 *decode token*，直到凑齐 $G$ 个 Key *token* 后再一起按通道量化。
* **位打包（Bit-Packing）与合并内存事务（Coalesced Memory Transactions）：** 将多个小整数打包进单个 `uint8`（2 个 INT4）或 `uint32`（8 个 INT4）字中，并排布得使相邻 GPU 线程能够读取连续的 128 位内存块（**合并事务**）。
* **即时反量化（On-the-Fly Dequantization）、SM、Shared Memory (SRAM)、寄存器、PTX、ALU、`lop3`、`fma` 与 Online Softmax：** 在 GPU **SM（流式多处理器）**内部，注意力 *kernel* 将打包字节从 HBM 加载至片上 **Shared Memory（SRAM）**与线程**寄存器**，利用 **ALU**（算术逻辑单元）指令——如 Hopper（**SM90**）/ Ada（**SM89**）的 **PTX** 汇编 `cvt.rn.f16x2.e4m3x2`、Hopper 的 `wgmma.mma_async`，或通过 **`lop3`**（三输入按位逻辑）+ **`fma`**（融合乘加）直接操纵 **IEEE FP16 尾数位**——在寄存器中解包，并将其直接送入 ***online softmax***（分块计算注意力概率而无需物化完整分数矩阵）。
* **寄存器压力（Register Pressure）、Warp Occupancy、Needle-in-a-Haystack 与 Perplexity Delta：** 每个线程使用过多寄存器（**寄存器压力**）会降低 ***warp occupancy***（SM 为隐藏 HBM 延迟所能保持活跃的 *warp* 数量）。***Perplexity delta*** 衡量下一 *token* 预测质量的退化程度，而 **Needle-in-a-Haystack**（大海捞针）测试在长上下文中对隐藏事实的精确检索能力。

---

## 1. 为何要压缩 *KV Cache*？

即便采用了分组查询注意力（GQA），*KV Cache* 仍随批大小 $B$ 与序列长度 $S$ 线性膨胀：

$$\text{KV Bytes} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b_{\text{elem}}$$

其中 $2$ 代表 Key + Value，$L$ 为层数，$H_{\text{kv}}$ 为 *KV* 头数，$d_{\text{head}}$ 为单头维度，$b_{\text{elem}}$ 为每个存储元素占用的字节数（FP16/BF16 为 $2$，FP8/INT8 为 $1$，INT4 为 $0.5$）。

### 精确显存占用与带宽影响（计算示例：Llama-3.1-70B）

参数：$L = 80$，$H_{\text{kv}} = 8$（GQA $8\times$），$d_{\text{head}} = 128$，上下文 $S = 32{,}768$ *tokens*，批大小 $B = 32$：

| *KV* 精度 | 比特/元素 ($b_{\text{elem}}$) | 字节 / *Token* | 总 *KV* ($B=32, S=32\text{K}$) | 每步 *Decode KV* 读取量 ($B=32, S=32\text{K}$) | 相比 BF16 节省 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **BF16 / FP16** | 16 bits ($2.0\text{ B}$) | $327{,}680\text{ B}$ ($320\text{ KiB}$) | **$320.0\text{ GiB}$** | $320.0\text{ GiB}$ | $1.0\times$（基线） |
| **FP8 E4M3 / INT8** | 8 bits ($1.0\text{ B}$) | $163{,}840\text{ B}$ ($160\text{ KiB}$) | **$160.0\text{ GiB}$**（+约 1–3% 缩放元数据） | $160.0\text{ GiB}$ | **$\sim 2.0\times$** |
| **INT4（Group 128，FP16 scale+zp）** | 4 bits ($0.5\text{ B}$ + 元数据) | $81{,}920\text{ B} + 5{,}120\text{ B}$ ($85\text{ KiB}$) | **$85.0\text{ GiB}$**（有效 $4.25\text{ bits}$） | $85.0\text{ GiB}$ | **$\sim 3.76\times$** |
| **INT2（Group 64，FP16 scale+zp）** | 2 bits ($0.25\text{ B}$ + 元数据) | $40{,}960\text{ B} + 10{,}240\text{ B}$ ($50\text{ KiB}$) | **$50.0\text{ GiB}$**（有效 $2.5\text{ bits}$） | $50.0\text{ GiB}$ | **$\sim 6.40\times$** |

由于 *decode* 严格受限于 HBM 带宽，将 *KV* 从 BF16 压缩至 FP8 或 INT4 不仅能使批大小（$B$）或上下文长度（$S$）扩大 $2\times$–$3.8\times$；在长上下文下 *KV Cache* 读取主导权重读取时，它还能通过将 HBM 流量减半（或缩减 $3.8\times$）来**直接加速 *decode* *Inter-Token Latency*（*ITL*）**。

---

## 2. 数值格式与缩放粒度

### 2.1 候选数据类型

1. **FP8 E4M3（`1 符号位, 4 指数位, 3 尾数位`）：**
   动态范围 $\pm 448$（无 `Inf`；`0x7F`/`0xFF` 保留为 `NaN`），精度随幅值平滑变化（对数间隔）。非常适合幅值跨 *token* 或跨通道波动 $10\times$–$50\times$ 的 Key/Value 张量，因为小数值保留了 3 位尾数精度，而大 *outliers* 也能容纳而不会剧烈截断。（FP8 **E5M2** 虽有更宽的 $\pm 57344$ 范围，但仅有 2 个尾数位——对敏感的 *KV* 注意力分数过于粗糙；*KV Cache* 的标准选择是 E4M3。）
2. **对称 / 非对称均匀整数（INT8 / INT4）：**
   * **对称量化（用于 INT8 / FP8）：**
     $$q = \text{clamp}\left(\text{round}\left(\frac{x}{s}\right), -Q_{\max}, Q_{\max}\right), \quad s = \frac{\max(|X|)}{Q_{\max}}, \quad \hat{x} = q \cdot s$$
     对于 INT8，$Q_{\max} = 127$。反量化极快（`x_fp = q * s`），每组仅需 1 个 FP16/FP32 缩放因子 $s$。
   * **非对称（仿射）量化（INT4 必备）：**
     $$q = \text{clamp}\left(\text{round}\left(\frac{x - z}{s}\right), 0, 2^b - 1\right), \quad s = \frac{\max(X) - \min(X)}{2^b - 1}, \quad z = \min(X), \quad \hat{x} = q \cdot s + z$$
     （等价地，整数零点 $z_{\text{int}} = \text{round}(-\min(X)/s)$。）当某个通道的分布严重偏向正侧或负侧时（这在 Key 通道中非常普遍！），非对称量化能避免浪费 16 个离散 INT4 桶中的一半。

### 2.2 静态 vs. 动态缩放

* **静态量化（离线校准 `k_scale`、`v_scale`）：**
  使用校准数据集（例如来自 Pile/WikiText 的 512 条样本），记录每层或每头的运行时 `absmax`（或 MSE 最优分位数，如 $99.9\%$），预计算固定的 FP32 缩放因子 `k_scale[L, H_kv]`、`v_scale[L, H_kv]`。
  * *优点：* 写入期间零在线归约（`max/min`）开销；与 vLLM 中按层/头缩放的 `FP8 E4M3`（`--kv-cache-dtype fp8`）无缝配合。
  * *缺点：* 无法适应分布外提示词或剧烈的逐 *token*/逐通道尖峰，容易产生严重截断。在 INT4 下表现很差！
* **动态量化（在线缩放计算）：**
  在写入 *KV Cache* 时，随着 *token* 生成即时在每个向量/*tile* 上计算 `s`（与 `z`）。
  * *优点：* 运行时精准追踪每个 *token*/通道的动态范围；INT4 与高精度 INT8 的必备方案。
  * *缺点：* 需要在线归约（`warp reduce max/min`）以及额外的 VRAM 元数据存储缩放因子/零点。

### 2.3 缩放粒度层级

设单层 *KV Cache* 张量形状为 `[H_kv, S, d_head]`。在 PyTorch 视角下，缩放粒度决定了你在计算 `amax` 或 `min`/`max` 时沿哪个轴（`dim`）做归约：

1. **Per-Tensor：** 整层所有头、*token* 与通道共用 1 个标量缩放因子 `s`（`X.abs().max()`）。（元数据最省，但只要任意头/通道存在 *outliers* 精度就会最差。）
2. **Per-Head：** `[H_kv]` 个缩放因子（每个 *KV* 头 1 个，沿 `(S, d_head)` 归约）。vLLM 的 FP8 静态 *KV* 量化（每层/头一组 `k_scale`、`v_scale`）即采用此粒度。
3. **Per-Token（沿 `d_head` 按行，或沿 `d_head` 分组）：**
   跨*单个* *token* $t$ 的 $d_{\text{head}}$ 个通道（或子组 $g=64/128$）计算缩放因子（`X.abs().amax(dim=-1)`），得到形状 `[H_kv, S, d_head / g]`。能在每个新 *token* 到达时立即捕获 *token* 间幅值变化！
4. **Per-Channel（沿序列 `S` 按列，或沿 `S` 分组）：**
   针对*单个*特征通道 $d \in [0, d_{\text{head}}-1]$，跨一个包含 $G_s$ 个 *token* 的窗口（例如 $G_s = 32$ 或 $64$）计算缩放因子（`X.view(..., S // G_s, G_s, d_head).abs().amax(dim=-2)`），得到形状 `[H_kv, S / G_s, d_head]`。

---

## 3. 为何 Key 与 Value 具有正交的 *Outlier* 几何结构

对 Llama、Mistral、Qwen 与 Gemma 等模型家族的实证剖析揭示了 $K$ 与 $V$ 矩阵之间惊人的结构非对称性——这一规律由 **KIVI**（Liu 等人，2024）与 **KVQuant**（Hooper 等人，2024）发现并加以利用：

### 3.1 Key 矩阵（$K$）：尖锐且持久的通道维 *Outliers*（以及 *RoPE* 旋转的影响！）

在 *Transformer* 注意力中，Key 投影的某些固定特征维度 $d \in [0, d_{\text{head}}-1]$ 在**几乎所有 *token*** 上系统性地携带比相邻通道大 $10\times$–$100\times$ 的幅值（充当点积路由 $QK^\top$ 的强结构偏置或汇 *token* 锚点）。

* **若对 Key 采用 *Per-Token* 量化：**
  如果按 *token* 量化 Key 向量（对 *token* $t$ 的全部 $d_{\text{head}} = 128$ 个通道计算同一个缩放因子 $s_t$），单个幅值为 $40.0$ 的 *outlier* 通道就会把 INT4 缩放因子强行拉高至 $s_t = 40.0 / 7.5 \approx 5.3$。于是所有处于 $[-0.5, 0.5]$ 区间内的正常通道全部坍缩为**零**（`round(0.3 / 5.3) = 0`），彻底摧毁注意力精度！
* **若对 Key 采用 *Per-Channel* 量化：**
  如果按通道量化 Key（为通道 $d$ 沿序列轴 $S$ 计算 $s_d$），*outlier* 通道会分到自己专属的大缩放因子 $s_{d_{\text{out}}}$，而正常通道则保留紧凑的缩放因子 $s_{d_{\text{norm}}} \approx 0.05$，从而在每个通道上都保全完整的 4 比特分辨率！

#### *Pre-RoPE* vs. *Post-RoPE* Key 量化

这里与 **旋转位置编码（RoPE）**存在微妙交互：
RoPE 将通道两两配对 $(2i, 2i+1)$，并按与 *token* 位置相关的角度 $\theta_i(t) = t \cdot \text{base}^{-2i/d}$ 进行旋转：

$$\begin{pmatrix} k'_{2i}(t) \\ k'_{2i+1}(t) \end{pmatrix} = \begin{pmatrix} \cos\theta_i(t) & -\sin\theta_i(t) \\ \sin\theta_i(t) & \cos\theta_i(t) \end{pmatrix} \begin{pmatrix} k_{2i}(t) \\ k_{2i+1}(t) \end{pmatrix}$$

1. **RoPE 之前（*Pre-RoPE*）：** 通道 $2i$ 可能带有巨大的恒定 *outlier*（$+40$），而通道 $2i+1$ 非常微弱（$\pm 0.2$）。*Pre-RoPE* 的通道方差沿 $S$ 严格平稳。然而，缓存 ***Pre-RoPE*** 的 Key 意味着注意力 *kernel* 必须在每次 *decode* 步对每个缓存的 $K$ 块*实时重新施加 RoPE*——这会增加三角函数计算，并妨碍直接复用标准的融合 *PagedAttention*！
2. **RoPE 之后（*Post-RoPE*）：** 旋转 $(k_{2i}, k_{2i+1})$ 会随着 $\cos(t \cdot \omega_i)$ 与 $\sin(t \cdot \omega_i)$ 跨 $t$ 震荡，将 *outlier* 混合到这一对通道之间！
   * **高频通道对（$i \approx 0$）：** $\theta_0(t) = t\text{ rad}$ 每个 *token* 都剧烈旋转，因此 *outlier* 在短窗口内会在 $-40$ 与 $+40$ 之间剧烈摆动——不过**在较小的 *token* 分组（$G_s = 32$ 或 $64$）上执行 *per-channel* 对称/非对称分组**依然可控，因为该对中的两个通道仅仅采用包络幅值 $\sqrt{k_{2i}^2 + k_{2i+1}^2}$，尽管非 *outlier* 伴侣通道的动态范围会翻倍。
   * **低频通道对（$i \approx d/2 - 1$）：** $\theta_i(t)$ 在数千个 *token* 尺度上才缓慢变化，因此在 $64$-*token* 分组内通道 *outliers* 几乎保持恒定。
   * **细节差异（KVQuant vs. KIVI）：** **KVQuant** 显式在 ***pre-RoPE*** 阶段按通道量化 Key，以彻底隔离未混合的 *outlier*（并将 RoPE 融合进反量化步骤）；而 **KIVI** 则在 ***post-RoPE*** 阶段跨越大小为 $G$（如 $G=32$）的残差组按通道量化 Key，既省去了运行时 RoPE 计算开销，又能将这对通道与其余 126 个通道隔离开来。

### 3.2 Value 矩阵（$V$）：*Token* 维方差主导，几乎无通道维 *Outliers*

与通过点积匹配 Query 并形成固定通道锚点的 Key 不同，Value 代表加权求和的内容载荷（$\sum \alpha_{ij} V_j$）。实证表明：
* Value **不存在显著的持久通道维 *outliers***，**但**表现出尖锐的 ***token* 维幅值尖峰**（例如注意力汇 *token* $0$、标点符号或关键实体 *token* 的整体 L2 范数比填充词 *token* 大 $5\times$–$15\times$）。
* **最优策略：** **按 *token*（*per-token*）**量化 Value（沿 `d_head` 或 `d_head` 的子组）。此外，由于每个 *decode* 步都会立即产出完整的 $V_t \in \mathbb{R}^{d_{\text{head}}}$ 向量，*per-token* 量化**无需等待任何未来 *token***！

---

## 4. 非对称 K/V 量化架构（KIVI 与流式残差缓冲区）

结合上述物理规律，便得到了**非对称 K/V 方案**（代表为 **KIVI**）：

* **Keys (`K`)：** 沿包含 $G$ 个 *token* 的分组（如 $G = 32$ 或 $64$）**按通道（*per-channel*）**量化。
  * *流式难题：* 在自回归 *decode* 期间，*token* **每次只到达 1 个**（形状 `[H_kv, 1, d_head]`）。当只有 $1$ 个新 *token* 存在时，你无法沿序列轴 `S` 跨越 $32$ 个 *token* 计算 *per-channel* 的 `min`/`max` 缩放因子！
  * *解决方案——未量化残差缓冲区：* 维护一个容量为 $R = G$ 个 *token* 的小型 FP16/BF16 **流式残差缓冲区**（每条活跃序列最多存放 $31$ 个未量化 *token*——内存占用微不足道，不到 $32\text{K}$ 上下文的 $0.1\%$！）。一旦残差缓冲区攒够 $G$ 个 *token*，单步 *kernel* 就会将这 $G$ 个 Key *token* 一起按通道打包压缩为 INT4/INT2 并刷新写入压缩 *KV* 池，同时将残差缓冲区长度 $r$ 重置为 $0$。
* **Values (`V`)：** **按 *token*（*per-token*）**量化（沿 `d_head` 或其分组）。由于 $V_t$ 的全部 $d_{\text{head}}$ 个元素在 *token* $t$ 产生时即已就绪，$V_t$ 可以立刻量化（或随 $K$ 的残差刷新一同批处理以简化 *kernel* 调度）。

### 架构流程图：*Outlier* 轴与非对称粒度

```mermaid
flowchart TD
    KV["第 l 层 KV 投影 (形状: H_kv x S x d_head)"] --> SplitK["Key 张量 K (点积路由)"]
    KV --> SplitV["Value 张量 V (加权内容求和)"]

    SplitK --> KPhysics["Outlier 轴: 固定通道索引 d (10x-100x 尖峰, Pre-RoPE 平稳 / Post-RoPE 成对)"]
    KPhysics --> KStrat{"K 的量化轴"}
    KStrat -->|"错误: Per-Token"| KFail["单个 outlier 通道拉高缩放因子 s_t -> 正常通道全部归零"]
    KStrat -->|"最优: Per-Channel (沿 S 按组 G)"| KGood["隔离 outlier 通道; decode 期间需 FP16 残差缓冲区 (大小 < G)"]

    SplitV --> VPhysics["Outlier 轴: 特定 Token t (Attention Sinks / 锚点 Token)"]
    VPhysics --> VStrat{"V 的量化轴"}
    VStrat -->|"错误: Per-Channel"| VFail["汇 token t=0 拉高整个序列窗口的缩放因子"]
    VStrat -->|"最优: Per-Token (沿 d_head)"| VGood["写入时即时量化 (无需残差缓冲)"]
```

---

## 5. *Kernel* 机制：写入时量化与注意力时反量化

存储打包的 INT4 或 FP8 *KV* 值节省了 HBM 容量与带宽，**但标准注意力中的 GPU *Tensor Cores* 无法直接将 BF16 的 Query 与 INT4 的 Key 相乘**（尤其是在带有 *per-channel*/非对称零点的情况下）。如果天真的 PyTorch 实现先把整个压缩的 `[H_kv, S, d_head]` 张量在 HBM 中反量化回 BF16，再去调用 `F.scaled_dot_product_attention`，那它仍然写入并重读了完整的 BF16 张量——彻底葬送带宽收益。相反，融合注意力 *kernel* 必须在点积之前**在寄存器/SRAM 中执行即时反量化（*on-the-fly dequantization*）**。

### 5.1 内存布局与位打包（INT4）

在 CUDA/Triton 中，两个 INT4 元素被打包进单个 `uint8` 字节（或八个 INT4 元素打包进一个 `uint32` 字）：

```c
// 在寄存器中将 8 个 4-bit 无符号整数打包进一个 uint32 字
uint32_t packed = (q0) | (q1 << 4) | (q2 << 8) | (q3 << 12)
                | (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
```

对于包含 $B = 32$ 个 *token*（`G = 32`）的 *PagedAttention* 块内部的 ***per-channel* Key 布局**，采用 `[H_kv, d_head, B/8]`（`uint32`）而非 `[H_kv, B, d_head/8]`，能够确保当线程同时加载一个通道组的全部 $32$ 个 *token* 时触发合并的 128 位内存事务。

### 5.2 高速寄存器反量化开销

在 *FlashAttention* / *PagedAttention* 的 *tile* 循环内部：
1. **加载压缩 *Tile*：** *Warp* 将打包的 `uint8`/`uint32` 数据以及 FP16 的 `scale` 和 `zero_point` 从 HBM/共享内存加载到寄存器（**HBM 传输字节数减少 2x–4x**）。
2. **寄存器内解包与反量化：**
   * **FP8 E4M3 -> BF16/FP16：** 在 Hopper（SM90）/ Ada（SM89）上，PTX 指令 `cvt.rn.f16x2.e4m3x2` 仅需一条高速 ALU 指令即可将 2 个 FP8 值转为 `half2`，或者如果将 $Q$ 动态转换为 FP8，FP8 *Tensor Cores*（支持 `e4m3` 的 `wgmma.mma_async`）可直接消费 FP8！
   * **INT4 -> FP16：** 利用位操作技巧（例如来自 FasterTransformer / Marlin / FlashInfer 的 `lop3` + `fma` 魔数偏置技巧，将 4 比特整数直接拼入 IEEE FP16 尾数位，避开整数转浮点停顿），每 4 个元素仅需约 2–4 条 ALU 指令：
     ```c
     // 在寄存器中反量化: x_fp16 = fma(q_fp16, scale_fp16, -zp_times_scale_fp16)
     ```
3. **计算 $QK^\top$ 与 $PV$：** 在 SRAM/寄存器中执行标准的 FP16/BF16 MMA/FMA 指令。绝不将反量化后的 FP16 $K/V$ 张量写回 HBM！

### 5.3 端到端推理时序图

```mermaid
sequenceDiagram
    participant Model as "Transformer 第 l 层"
    participant Resid as "FP16 残差缓冲区 (容量 G=32)"
    participant Quant as "KV 量化 Kernel"
    participant HBM as "Paged KV 池 (INT4/FP8 + Scales)"
    participant Attn as "融合注意力 Kernel (SRAM)"

    Note over Model,Attn: 步骤 A: 写入新计算的 K_t, V_t
    Model->>Quant: 输出当前 decode/分块 token 的 K_t, V_t (BF16)
    Quant->>HBM: Per-Token 量化 V_t -> 写入打包 V_t + (s_v, z_v)
    Quant->>Resid: 将 K_t 追加至 FP16 残差缓冲区 (长度 r)
    alt 残差缓冲区满 (r == 32)
        Resid->>Quant: 刷新 32 个 K token
        Quant->>HBM: Per-Channel 量化 K[0..31] -> 写入打包 K + (s_k, z_k)
        Resid->>Resid: 重置 r = 0
    end

    Note over Model,Attn: 步骤 B: 融合注意力读取与即时反量化
    Model->>Attn: 传入 Q_t (BF16) + 块表
    loop 遍历 HBM 中的压缩 KV 页
        Attn->>HBM: 合并加载打包的 K_page, V_page + (scales, zero_points)
        HBM-->>Attn: 缩减 2x-4x 的 HBM 字节进入共享内存 / 寄存器
        Attn->>Attn: 在寄存器中位解包并 FMA 反量化 K, V (绝不写回 FP16 到 HBM)
        Attn->>Attn: 计算 Q_t * K_hat^T -> online softmax -> 累加 * V_hat
    end
    Attn->>HBM: 直接加载极小的 FP16 残差缓冲区 K[0..r-1] (无需反量化)
    Attn->>Attn: 将残差 token 折入 online softmax 累加器
    Attn-->>Model: 返回输出 O_t (BF16)
```

### 5.4 失效模式与开销边界

* **寄存器压力与 *Occupancy* 下降：** 每个 `uint32` 解包 8 个 INT4 值，同时还要保存 `scale`、`zero_point` 与 FP32 注意力累加器，会增加每线程寄存器数。若在 SM 上每线程寄存器数超过 $64$–$128$ 个，*warp occupancy* 就会下降——这意味着必须将反量化 *tile* 保持较窄（如 `BLOCK_N = 32` 或 `64`），使计算延迟得以隐藏在 HBM 访存延迟之后。
* **短上下文开销：** 当 $S$ 较小（$S < 512$）且 $B = 1$ 时，HBM *KV* 读取时间与模型权重读取相比微不足道；INT4 位解包的 ALU 延迟反而可能让 *decode* 比 BF16 略*慢*，而 Hopper/Ada 上的 **FP8 E4M3** 转换开销近乎为零，在所有长度下都持平或更快。
* **大海捞针（Needle-in-a-Haystack）/ 数学推理上的精度坍塌：** 激进的 *per-tensor* INT4 或未分组 INT2 量化会损害长距离精确检索与多位数算术能力。最佳实践是将 **FP8 E4M3** 作为安全默认选项（$2\times$ 显存节省，$<0.1\%$ *perplexity* 变化），而在紧缩 VRAM 预算下追求 $3.5\times+$ 压缩比时采用 **KIVI 风格分组 INT4 + FP16 残差缓冲区**。

---

## 导航

* [← 上一篇：*Chunked Prefill*](./02-hybrid-scheduling-chunked-prefill.md)
* [关卡 5 概览](./README.md)
* [下一篇：*Offloading* 层级 →](./04-offloading-hierarchy.md)
