# 01. 推理阶段解剖：*Prefill* vs. *Decode*

[← 关卡 3 概览](./README.md) | [完整教学大纲](../../syllabus.md) | [下一篇：02. KV Cache 数学计算 →](./02-kv-cache-mathematics.md)

向现代语言模型发起的每一次请求，都会分裂成两个物理特性截然相反的阶段：初始阶段一次性读完你的全部提示词（*prompt*），随后的较慢循环则每次吐出一个词元来生成回答。想要理解为什么同一块 GPU 在第一阶段能以接近 100% 的算力运转，而在第二阶段却跌至不足 1%，必须从硬件与矩阵数学的最基本构件出发。

---

## 核心概念与术语

以下术语按依赖顺序排列，确保后面的定义仅建立在前面的基础之上：

* ***Token*（词元）：** 语言模型读写文本的基本单位（单词、子词或标点符号）。在模型内部，每个 *token* 都会映射为一串数字构成的向量。
* **大语言模型（*LLM*）与 *Transformer*：** 现代 LLM 所采用的神经网络架构（*Transformer*），通过多层堆叠的**自注意力（*Self-Attention*）**（在 *tokens* 之间相互比对）与**前馈网络（*Feed-Forward Networks*）**（独立变换每个 *token* 的向量）处理 *token* 序列。
* **前向传播（*Forward Pass*）：** 输入 *token* 向量完整穿过神经网络全部层，从而计算出下一个 *token* 输出概率的一次过程。
* **自回归生成（*Autoregressive Generation*）：** 每次生成文本中的一个 *token*，每选出一个新 *token* 就拼接到序列末尾并送回下一次前向传播，用以预测再下一个 *token*。
* **因果掩码（*Causal Masking*）：** Decoder-only *Transformer* 内部的一条规则，保证位置 $i$ 的 *token* 只能读取位置 $1 \dots i$ 的信息，绝不能窥视 $> i$ 的未来位置。
* **线性投影（*Linear Projection*）、权重（*Weights*）与激活值（*Activations*）：** 线性投影将**激活值**矩阵（流经模型的每 *token* 临时向量）乘以学得的**权重**矩阵（固定的模型参数）。在 *Transformer* 中，$W_Q, W_K, W_V, W_O$ 是注意力投影权重，而 $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ 是 ***SwiGLU MLP / FFN***（门控前馈网络模块）的权重。
* ***KV*（*Key-Value*）*Cache*：** 为每个已处理 *token* 计算出的中间 *Key* 和 *Value* 向量，保存在 GPU 显存中，从而在后续生成步骤中无需重复计算。
* ***Prefill*（提示词处理阶段）：** 推理的第一阶段，将用户 *prompt* 的全部 $S_p$ 个 *tokens* 在单次前向传播中并行计算，填充初始 *KV Cache* 并产出第一个输出 *token*。
* ***Decode*（词元生成阶段）：** 推理的第二阶段，模型每步运行一次前向传播，为每个活跃请求生成 **1 个新 *token***，从 *KV Cache* 中读取所有先前的 Keys 和 Values 并追加新 *token* 的 Key 与 Value。
* ***TTFT*、*ITL*、*TPOT* 与端到端延迟（*E2E Latency*）：** 面向用户的速度指标：
  * ***TTFT*（首字延迟，*Time to First Token*）：** 从请求开始执行（排队之后）到产出第一个输出 *token* 所经过的时间。
  * ***ITL*（词元间延迟，*Inter-Token Latency*）：** *Decode* 期间相邻两个输出 *token* 之间的间隔时间。
  * ***TPOT*（每输出词元耗时，*Time Per Output Token*）：** 生成后续每个输出 *token* 的平均耗时。
  * ***E2E*（端到端）延迟：** 从请求抵达直到 ***EOS*（*End-of-Sequence*）**停止符或长度上限结束流式输出的总时间。
* ***GEMM* vs. *GEMV*：** ***GEMM*（通用矩阵-矩阵乘法）**将两个二维矩阵（$M \times K$ 乘以 $K \times N$）相乘（$M > 1$），使每个权重可在 $M$ 个 *tokens* 间复用。***GEMV*（通用矩阵-向量乘法）**是 $M = 1$ 的退化情形（单个向量乘以矩阵），权重仅为单个 *token* 读取一次，毫无复用。
* **数值精度（*BF16*、*FP16*、*FP8*、*INT4*）：** 在内存中存储数值的格式。***BF16***（*Brain Float 16*）和 ***FP16***（IEEE 半精度）每个数占 $b = 2$ 字节。***FP8***（8 位浮点，$b = 1$ 字节）与 ***INT4***（4 位整数，$b = 0.5$ 字节）属于压缩（*量化*）格式。**仅权重量化（*Weight-only quantization*）**以紧凑的 *FP8/INT4* 存储权重，同时保持激活值为 *BF16/FP16*。
* ***HBM*（高带宽内存，如 *HBM3* / *HBM3e*）与 *VRAM*：** 紧邻 GPU 堆叠的大容量片外主显存（常称 *VRAM*；例如 NVIDIA H100 SXM5 拥有 80 GB 容量与 $3.35\text{ TB/s}$ 峰值传输速率）。权重、*KV Caches* 和激活值均存储于此。
* ***SRAM*（片上共享内存）与分块（*Tiling*）：** 直接构建在 GPU 计算核心内部的小型超高速存储器。***Tiling*** 从 *HBM* 加载小块矩形矩阵到 *SRAM* 中，使 GPU 可以反复复用它们而无需重读 *HBM*。（当部分结果必须写回 *HBM* 时，会发生缓存未命中或 *split-$K$* 写回。）
* ***Tensor Cores* 与 *MMA*：** NVIDIA GPU 内部专门构建的硬件单元，用于以极高速度执行 ***MMA*（矩阵乘加，*Matrix Multiply-Accumulate*）**运算。
* ***FLOP*、*FLOPs*、*FLOP/s* 与 *FMA*：** ***FLOP*** 是单次浮点算术运算（加法或乘法）；***FLOPs*** 是运算总次数；***FLOP/s***（如 $\text{TFLOP/s} = 10^{12}\text{ FLOP/s}$）是执行速率。***FMA*（融合乘加）**在一条硬件指令中计算 $a \times b + c$，等于 $2\text{ FLOPs}$。
* **算术强度（*Arithmetic Intensity*, $I$）：** 执行的数学运算次数与搬运的 *HBM* 字节数之比：$I = \text{FLOPs} / \text{Bytes}_{\text{HBM}}$（单位：$\text{FLOPs/Byte}$）。
* ***Roofline* 模型、脊点（*Ridge Point*, $I^*$）、*Compute-Bound* vs. *Memory-Bandwidth-Bound*：** ***Roofline* 模型**指出实际达到的计算速度既不能超过 GPU 的峰值算力（$F_{\text{peak}}$），也不能超过其显存带宽天花板（$I \times \text{BW}_{\text{peak}}$）。**脊点**（$I^* = F_{\text{peak}} / \text{BW}_{\text{peak}}$）是两条上限相交的算术强度临界点：
  * ***Memory-Bandwidth-Bound*（$I < I^*$）：** 计算单元因等待 *HBM* 数据而部分空闲。
  * ***Compute-Bound*（$I \ge I^*$）：** *HBM* 供数足够快，足以打满 *Tensor Cores*。
* ***GQA*、*Continuous Batching*、*Speculative Decoding* 与 *SLA*：**
  * ***GQA*（分组查询注意力）：** 多个查询头共享更少数量的 Key/Value 头的注意力设计，缩小了 KV 投影与缓存体积。
  * ***Continuous Batching*：** 引擎调度策略，在每一个 *decode* 步加入新请求并移出已完成请求，而非傻等整个静态 *batch* 全部结束。
  * ***Speculative Decoding*：** 低成本地猜测多个未来 *tokens*，并在单次前向传播中并行验证，从而在 *Decode* 期间增大 $M$。
  * ***SLA*（服务等级协议）：** 向用户承诺的延迟或吞吐量目标（例如允许的最大 *TTFT* 或 *TPOT*）。

---

## 1. 自回归推理的两个物理阶段

自回归 *decoder-only Transformer* 通过链式法则对序列 $x = (x_1, x_2, \dots, x_T)$ 的联合概率建模：

$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})$$

在 PyTorch 中，这意味着生成回复本质上是一个顺序 `for` 循环：在完成对 *token* $x_t$ 的模型运行并从输出 *logits* 中采样出它之前，你无法预测 *token* $x_{t+1}$。然而，在请求抵达的那一刻，用户的输入提示词 $(x_1, \dots, x_{S_p})$ 已经完全已知。由于**因果掩码**保证了第 $i$ 个 *token* 只读取位置 $1 \dots i$ 的 Keys 和 Values 而绝不偷看 $j > i$ 的未来位置，模型可以在单次批处理矩阵运算中同时算出全部 $S_p$ 个 *prompt tokens* 的隐藏状态，就像训练时那样。

这种结构上的不对称性将每个 LLM 请求拆分为两个截然不同的执行阶段。尽管两个阶段执行的是完全相同的 `nn.Linear` 层和 *Transformer* 权重，它们的张量形状——以及由此决定的硬件瓶颈——却完全相反：

1. ***Prefill*（提示词处理阶段）：**
   * **发生过程：** 将全部 $S_p$ 个 *prompt tokens* 堆叠成一个形状为 `[B, S_p, d_model]` 的张量（展平为 `[M, d_model]`，其中 $M = B \cdot S_p$），在单次前向传播中推过全部 *Transformer* 层。
   * **为何能并行：** 因果掩码确保 *token* $i$ 只关注 *tokens* $1 \dots i$，从而允许所有 $S_p$ 个位置沿序列维度同时执行。这单次传递填满了整个 *prompt* 的初始 ***KV Cache***，并输出首个生成 *token* $x_{S_p+1}$ 的 *logits*。
   * **面向用户的延迟指标：** ***TTFT*（首字延迟）**——从请求开始执行（排队等待之后）到产出第一个输出 *token* $x_{S_p+1}$ 所经历的时间。
   * **硬件状态：** 由于 $M = B \cdot S_p$ 很大（数百乃至数千个 *tokens*），每一个线性投影都是大型矩阵-矩阵乘法（***GEMM***）。从 GPU 显存加载的每一个权重都在所有 $M$ 个 *tokens* 上得到复用，带来极高的 *arithmetic intensity* 并打满 GPU 的 *Tensor Cores*（***compute-bound***）。

2. ***Decode*（自回归词元生成阶段）：**
   * **发生过程：** 模型进入顺序循环，每轮前向传播为每个活跃请求**生成 1 个新 *token***（$x_{S_p+1}, x_{S_p+2}, \dots$）。输入张量从 `[B, S_p, d_model]` 萎缩至 `[B, 1, d_model]`（$M = B$）。模型不再重算之前所有 *tokens* 的 Keys 与 Values，而是每层仅投影这 1 个新 *token*，将其 Key 和 Value 追加到 ***KV Cache***，并对所有先前缓存的 Keys 和 Values 计算注意力。
   * **面向用户的延迟指标：** ***ITL*（词元间延迟）**或 ***TPOT*（每输出词元耗时）**——连续吐出两个 *token* 之间的间隔。总请求延迟为：
     $$\text{E2E Latency} = \text{TTFT} + (S_g - 1) \times \text{TPOT}$$
     其中 $S_g$ 为生成的 *token* 数量。
   * **硬件状态：** 对于单个请求（$B=1$），$M = 1$，因此每一个 `nn.Linear` 投影都退化为矩阵-向量乘法（***GEMV***）。GPU 必须从片外显存（***HBM3/HBM3e***）流式读取整张权重矩阵，却仅仅为了将它乘以单个向量，导致 *Tensor Cores* 挨饿空转（***memory-bandwidth-bound***）。

```mermaid
flowchart TD
    Req["传入请求: Sp 个 tokens 的 Prompt"] --> PhaseSplit{"执行阶段"}

    PhaseSplit -->|"第 0 步: 并行"| Prefill["PREFILL 阶段: 输入 B x Sp x d_model (M = B * Sp)"]
    Prefill --> P_Op["线性投影: 稠密 GEMM (M x K 乘以 K x N)"]
    P_Op --> P_Attn["因果自注意力: 写入初始 KV Cache (Sp 条目)"]
    P_Attn --> P_Regime["高 Arithmetic Intensity: 打满 Tensor Cores (COMPUTE-BOUND)"]
    P_Regime --> FirstTok["采样第一个 Token (测量 TTFT)"]

    FirstTok --> DecodeLoop{"停止符或达到最大长度?"}
    DecodeLoop -->|"否"| Decode["DECODE 第 t 步: 输入 B x 1 x d_model (M = B)"]
    Decode --> D_Op["线性投影: GEMV 或瘦长 GEMM (M x K 乘以 K x N)"]
    D_Op --> D_Attn["因果注意力: 读取 Sp + t - 1 条 KV，追加 1 条"]
    D_Attn --> D_Regime["低 Arithmetic Intensity: 停顿于 HBM 读取 (MEMORY-BOUND)"]
    D_Regime --> NextTok["采样 Token t (测量 ITL / TPOT)"]
    NextTok --> DecodeLoop
    DecodeLoop -->|"是"| Done["流式结束 (E2E Latency)"]
```

---

## 2. 精确的线性层物理：*FLOPs*、搬运字节数与 *Arithmetic Intensity*

标准 *Transformer* 中超过 90% 的参数与运算量都驻留在稠密线性投影（无偏置 `torch.nn.Linear`）中：注意力内部的 $W_Q, W_K, W_V, W_O$，以及前馈网络（*SwiGLU MLP*）内部的 $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$。在 PyTorch 中，你写下 `Y = X @ W`，其中 *batch* 维与序列维被展平为单个行维度 $M$：

$$Y = X W, \quad X \in \mathbb{R}^{M \times K}, \quad W \in \mathbb{R}^{K \times N}, \quad Y \in \mathbb{R}^{M \times N}$$

其中：
* **$M$**：当前 *batch* 中并发处理的总 *token* 数（*Prefill* 时 $M = B \cdot S_p$；*Decode* 时 $M = B \cdot 1 = B$）。
* **$K$**：输入特征维度（例如 $d_{\text{model}} = 4096$ 或 $d_{\text{ffn}} = 14336$）。
* **$N$**：输出特征维度（例如 $d_{\text{ffn}} = 14336$ 或 $d_{\text{model}} = 4096$）。

### 2.1 精确 *FLOP* 计数

计算输出中的每一个标量元素 $Y_{i,j} = \sum_{k=1}^{K} X_{i,k} W_{k,j}$ 需要 $K$ 次乘法和 $K-1 \approx K$ 次加法（由 GPU *Tensor Cores* 执行为 $K$ 条融合乘加或 *FMA* 指令，其中 $1\text{ FMA} = 2\text{ FLOPs}$）。跨越全部 $M \cdot N$ 个输出元素：

$$\text{FLOPs}(M, N, K) = 2 \cdot M \cdot N \cdot K$$

*（注：严格而言，求和需要 $K-1$ 次加法，给出 $M N (2K - 1)$ *FLOPs*；对于 $K \ge 1024$ 的 *Transformer* 维度，差异 $< 0.05\%$，$2MNK$ 是行业通用的分析标准。）*

### 2.2 精确搬运的 *HBM* 字节数

当你调用 `.to("cuda")` 分配一个 `torch.Tensor` 时，它存放在 ***HBM*（高带宽内存）**——大容量片外 *VRAM*（如 H100 上的 80 GB）中。然而，GPU 的 *Tensor Cores* 无法直接在 *HBM* 上做数学运算；数据必须先穿过显存总线被抓取到微小的超高速片上 ***SRAM***（每个计算模块内部的共享内存）中，完成乘法后再写回 *HBM*。

由于 *SRAM* 极小（每个计算单元仅有数百 KB），GPU 矩阵乘 *kernels* 采用**分块（*tiling*）**：它们将 $X$ 的一小块矩形和 $W$ 的一小块矩形加载进 *SRAM*，趁它们停留在高速 *SRAM* 期间算完这两块之间的全部乘积，然后仅将算完的 $Y$ 分块写回 *HBM*。

假设激活值与权重以 ***BF16* 或 *FP16***（$b = 2\text{ bytes/parameter}$）存储，并忽略片上缓存未命中或 *split-$K$* 写回（即假设完美 *SRAM tiling* 下的理论最小片外 *HBM* 流量）：
* 读取输入激活矩阵 $X$（`[M, K]`）：$b \cdot M \cdot K$ 字节
* 读取权重矩阵 $W$（`[K, N]`）：$b \cdot K \cdot N$ 字节
* 写入输出矩阵 $Y$（`[M, N]`）：$b \cdot M \cdot N$ 字节

通用 $b$ 字节精度下（以及专门针对 $b = 2$ 的 *BF16/FP16*）的最小总 *HBM* 流量：

$$\text{Bytes}_{\text{HBM}}(M, N, K) = b \cdot (M K + K N + M N)$$

$$\text{Bytes}_{\text{HBM, BF16}}(M, N, K) = 2 \cdot (M K + K N + M N)$$

*（针对 FP8/INT4 仅权重量化的说明：若权重 $W$ 使用 $b_W = 0.5\text{ B}$ 或 $1\text{ B}$，而激活值 $X, Y$ 保持 $b_A = 2\text{ B}$，则总流量变为 $b_A (MK + MN) + b_W KN$。请注意，量化权重缩小了 $K \cdot N$ 项，却完全不改变 $2MNK$ 次数学运算——这正是为何仅权重量化能够直接加速 memory-bound 的 Decode 而不改变计算 FLOPs。）*

### 2.3 精确算术强度推导

**算术强度（*Arithmetic Intensity*, $I$，单位为 $\text{FLOPs/Byte}$）**衡量 GPU 每从 *HBM* 拖运 1 个字节的数据，能完成多少次数学运算。你可以把它看作“计算数据比”：

$$I(M, N, K) = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} = \frac{2 M N K}{b \cdot (M K + K N + M N)}$$

对于 ***BF16 / FP16***（$b = 2$），系数 $2$ 恰好约掉：

$$I_{\text{BF16}}(M, N, K) = \frac{M \cdot N \cdot K}{M K + K N + M N}$$

分子分母同除以 $M N K$，立即揭示出精确的调和均值结构：

$$I_{\text{BF16}}(M, N, K) = \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}}$$

这单独一条公式就解释了 LLM 推理阶段行为的全部物理规律：
* $I_{\text{BF16}}$ 的上界受限于三个矩阵维度中**最小**的那个：$I_{\text{BF16}} < \min(M, N, K)$。
* 由于 $N$ 和 $K$ 是模型的固定架构常数（通常为 $4096$ 至 $32768$），**$M$ 是唯一决定 GPU 是跑在峰值算力上还是在 *HBM* 带宽上挨饿的运行时变量**。当 $M = 1$ 时，$\frac{1}{M} = 1$ 主导了分母，将 $I_{\text{BF16}}$ 钉死在 $\approx 1$。当 $M = 2048$ 时，$\frac{1}{M}$ 变得微不足道，使得 $I_{\text{BF16}}$ 得以攀升至 $1{,}000$ 以上。

---

## 3. 为何 $M = 1$ 会撞上内存墙（以及批处理如何恢复强度）

GPU 拥有两道独立的物理速度上限：其 ***Tensor Cores*** 执行数学运算的最高速率（$F_{\text{peak}}$，单位 FLOP/s），以及其 ***HBM* 显存总线**向这些 *Tensor Cores* 输送数据的最高速率（$\text{BW}_{\text{peak}}$，单位 Bytes/s）。***Roofline* 模型**用一个简单的上限公式捕捉了这一规律：

$$\text{Attainable Throughput} = \min\!\left(F_{\text{peak}},\;\; I \times \text{BW}_{\text{peak}}\right)$$

如果从 *HBM* 交付的每个字节仅能喂给 $I$ 次数学运算，那么显存总线最多只能支撑 $I \times \text{BW}_{\text{peak}}$ 的 FLOP/s。**脊点（*Ridge Point*, $I^*$）**正是满足 $I \times \text{BW}_{\text{peak}} = F_{\text{peak}}$ 的精确交叉算术强度——意味着显存总线终于以足够快的速度输送数据，让 100% 的 *Tensor Cores* 保持忙碌。

考虑一块 **NVIDIA H100 SXM5（80 GB HBM3）**在 BF16（$b = 2$）下运行 **Llama-3 8B** *SwiGLU FFN* 层（$K = 4096, N = 14336$）：
* **H100 BF16 *Tensor Core* 峰值：** $F_{\text{peak}} = 989.4\text{ TFLOP/s} = 9.894 \times 10^{14}\text{ FLOP/s}$ *（稠密、非稀疏）*。
* **H100 HBM3 峰值带宽：** $\text{BW}_{\text{peak}} = 3.35\text{ TB/s} = 3.35 \times 10^{12}\text{ B/s}$。
* **H100 BF16 脊点（$I^*$）：**
  $$I^*_{\text{H100, BF16}} = \frac{F_{\text{peak}}}{\text{BW}_{\text{peak}}} = \frac{989.4 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ B/s}} \approx 295.3\text{ FLOPs/Byte}$$

一个操作必须每从 *HBM* 读取 1 字节就执行至少 $295.3\text{ FLOPs}$（$I \ge 295.3$），才能让所有 *Tensor Cores* 忙起来；任何低于 $295.3$ 的操作都严格属于 ***memory-bandwidth-bound***，因为算术单元算完手头数据后只能空等下一批字节从 *HBM* 抵达。

### 情形 A：单请求 *Decode*（$M = 1$，*GEMV*）

将 $M = 1, K = 4096, N = 14336$ 代入我们的 BF16 方程：
* ***FLOPs*：** $2 \times 1 \times 14336 \times 4096 = 117,440,512\text{ FLOPs} \approx 117.4\text{ MFLOPs}$。
* **读写字节数：** $2 \times (4096 + 4096 \times 14336 + 14336) = 117,477,376\text{ B} \approx 117.5\text{ MB}$。
* **算术强度：**
  $$I_{\text{BF16}}(1) = \frac{1}{\frac{1}{14336} + \frac{1}{1} + \frac{1}{4096}} = \frac{1}{1.000314} \approx 0.9997\text{ FLOPs/Byte}$$

看看 *Roofline* 落差：
* 可达到的计算吞吐量 = $I \times \text{BW}_{\text{peak}} = 0.9997 \times 3.35\text{ TB/s} = 3.35\text{ TFLOP/s}$。
* ***Tensor Core* 利用率：** $\frac{3.35}{989.4} = \mathbf{0.34\%}$！**GPU 99.66% 的 *Tensor Core* 算力都在闲置**，仅仅为了等待那 $117.4\text{ MB}$ 的权重矩阵 $W$ 为单个 *token* 从 HBM3 流式读出。
* 一般地，对于精度 $b$ 下的 $M = 1$：
  $$I(1) \approx \frac{2 N K}{b \cdot N K} = \frac{2}{b} \quad \Longrightarrow \quad 1.0\text{ FLOP/B (BF16)}, \; 2.0\text{ FLOP/B (FP8)}, \; 4.0\text{ FLOP/B (INT4)}$$

### 情形 B：*Prefill*（$S_p = 2048, B = 1 \implies M = 2048$，*GEMM*）

现在代入 $M = 2048, K = 4096, N = 14336$：
* ***FLOPs*：** $2 \times 2048 \times 14336 \times 4096 \approx 240.5\text{ GFLOPs}$。
* **读写字节数：** $2 \times (2048 \times 4096 + 4096 \times 14336 + 2048 \times 14336) \approx 192.9\text{ MB}$。
* **算术强度：**
  $$I_{\text{BF16}}(2048) = \frac{1}{\frac{1}{14336} + \frac{1}{2048} + \frac{1}{4096}} \approx \mathbf{1246.5\text{ FLOPs/Byte}}$$

因为 $1246.5 \gg 295.3\text{ FLOPs/Byte}$，*Prefill* 落在**脊点右侧 4.2 倍处**，稳稳处于 ***compute-bound*** 区域。

### 情形 C：抵达脊点的临界 *Batch Size* $M^*$

在 *Decode* 期间，$M = B$（每个序列 1 个 *token*）。*batch size* $B$ 必须达到多大，才能让线性层抵达 GPU 的脊点 $I^*$？解方程 $I_{\text{BF16}}(M^*) = I^*$：

$$\frac{1}{\frac{1}{M^*} + \frac{1}{N} + \frac{1}{K}} = I^* \implies M^* = \frac{1}{\frac{1}{I^*} - \frac{1}{N} - \frac{1}{K}}$$

对于 H100（$I^* = 295.3$）与 Llama-3 8B FFN（$K = 4096, N = 14336$）：

$$M^* = \frac{1}{\frac{1}{295.3} - \frac{1}{14336} - \frac{1}{4096}} = \frac{1}{0.003386 - 0.000070 - 0.000244} = \frac{1}{0.003072} \approx \mathbf{325.5\text{ tokens}}$$

注意这一重要的硬件推论：
* 在 **H100**（$I^* = 295.3$）上，稠密的 Llama-3 8B FFN 光是在 BF16 *Roofline* 上达到盈亏平衡，就需要在 *batch* 中凑齐 **$M \ge 326$ 个 *tokens***！
* 对于更窄的投影（如 $W_Q$，$K=4096, N=4096$），$M^* = \frac{1}{1/295.3 - 2/4096} \approx \mathbf{345}$；对于 *GQA* $W_K/W_V$（$K=4096, N=1024$），$M^* = \frac{1}{1/295.3 - 1/1024 - 1/4096} \approx \mathbf{462}$。
* 更关键的是，在 H100 上切换到 ***FP8*** 会使 *Tensor Core* 峰值 *FLOP/s* 翻倍（$1979\text{ TFLOP/s}$）而保持 HBM3 带宽不变（$3.35\text{ TB/s}$），将 $I^*_{\text{FP8}}$ 推高至 $\approx \mathbf{591\text{ FLOPs/Byte}}$——这意味着即便权重与激活值均为 FP8（$b=1$），$I_{\text{FP8}}(M) = \frac{2MNK}{MK+KN+MN}$，盈亏平衡点 $M^*$ 依然高达 $\sim 320\text{--}450$ *tokens*！在 **Blackwell B200**（具有更高算力带宽比的 FP4 / FP8）上，除非使用仅权重量化或 *speculative decoding*，否则所需的临界 *batch size* 还会进一步攀升。

| *Batch* / *Token* 数量 $M$ | $4096 \times 14336$ 上的 $I_{\text{BF16}}$（FLOP/B） | H100 运行区间 | 达到的 *Roofline* 上限 | 瓶颈 |
| :---: | :---: | :--- | :--- | :--- |
| **1**（单请求 *Decode*） | $1.00$ | *Memory-Bound* | $3.35\text{ TFLOP/s}$（$0.34\%$） | 从 *HBM* 读取权重 |
| **16**（小 *Batch Decode*） | $15.9$ | *Memory-Bound* | $53.3\text{ TFLOP/s}$（$5.4\%$） | 从 *HBM* 读取权重 |
| **64**（中 *Batch Decode*） | $62.7$ | *Memory-Bound* | $210.0\text{ TFLOP/s}$（$21.2\%$） | 从 *HBM* 读取权重 |
| **256**（大 *Batch Decode*） | $237.0$ | *Memory-Bound*（接近脊点） | $794.0\text{ TFLOP/s}$（$80.2\%$） | 权重 + 激活值流量 |
| **326**（临界 $M^*$） | $295.3$ | **脊点（*Ridge Point*）** | $989.4\text{ TFLOP/s}$（$100\%$） | 算力与带宽平衡 |
| **2048**（*Prefill*, $S_p=2048$） | $1246.5$ | *Compute-Bound* | $989.4\text{ TFLOP/s}$（$100\%$） | *Tensor Core MMA* 吞吐 |

```mermaid
xychart-beta
    title "BF16 Arithmetic Intensity vs Batch Tokens M (K=4096, N=14336)"
    x-axis "Active Tokens M" [1, 16, 64, 128, 256, 326, 512, 1024, 2048]
    y-axis "Arithmetic Intensity (FLOPs/Byte)" 0 --> 1300
    line [1.0, 15.9, 62.7, 123.1, 237.0, 295.3, 441.2, 774.9, 1246.5]
    line [295.3, 295.3, 295.3, 295.3, 295.3, 295.3, 295.3, 295.3, 295.3]
```

*（上图中，上升曲线追踪 $I_{\text{BF16}}(M)$，水平直线标出了 H100 BF16 位于 $295.3\text{ FLOPs/Byte}$ 的脊点。）*

### 为何 *Decode* 不能毫无限制地把 *Batch* 堆到 $M = 512$

既然批处理到 $M \ge 326$ 就能恢复计算效率，为什么不是所有推理服务器都直接把 512 个 *decode* 请求打包在一起呢？三道物理约束阻止了无界 *decode* 批处理：
1. ***KV Cache* 容量墙：** *batch* 中的每个活跃序列都携带着跨越所有层与上下文 *tokens* 的独立 *KV Cache*（主题 02）。在长上下文（32k–128k）下，远在凑够 $M^* = 326$ 之前，*VRAM* 就会在 $B = 4\text{ 到 }32$ 时被塞满。
2. **注意力核心无论 $B$ 多大都始终处于 *Memory-Bound*：** 与线性投影权重 $W$（在 *batch* 的所有 $B$ 个请求间**共享**，允许权重复用）不同，*batch* 中的每个请求拥有**自己专属的 *KV Cache***。因此，把 $B$ 个请求批处理在一起会让注意力 *KV* 读取量随 $B$ 倍增的同时注意力 *FLOPs* 也仅随 $B$ 倍增——使得 *Decode* 注意力无论 *batch size* 多大，其算术强度都被死死锁在 $\approx 1\text{ FLOP/Byte}$（在 BF16 下，每个 KV 条目对应 1 个查询 *token*）！
3. ***ITL* 延迟恶化：** 即使处于 *memory-bound* 区间，一旦激活流量和 *KV Cache* 读取量随 $B$ 增长，每步 *decode* 读取的总字节数就会增加（$\text{Bytes}_{\text{weights}} + B \cdot \text{Bytes}_{\text{KV\_per\_seq}}$），推高 *TPOT* 并带来违背 *SLA* 的风险。

---

## 4. 端到端请求生命周期：*TTFT* 紧接自回归 *Decode*

为了将阶段物理特性与 *serving* 遥测挂钩，考虑客户端发送一个 1,024-*token* 的 *prompt* 并接收 4-*token* 回复的过程。注意 GPU 如何从单次高强度的 *Prefill*（决定 ***TTFT***）急剧切换为连续低强度的 *Decode* 步骤（每步决定 ***ITL/TPOT***）。

```mermaid
sequenceDiagram
    participant Client as "客户端应用"
    participant Sched as "引擎调度器"
    participant HBM as "GPU HBM3 显存"
    participant TC as "GPU Tensor Cores"

    Client->>Sched: 发送 Prompt (Sp = 1024 tokens)
    Sched->>HBM: 暂存输入 IDs (M = 1024)
    Note over HBM,TC: PREFILL 阶段 (GEMM, Compute-Bound)
    HBM->>TC: 流式读取层权重 (读取 1 次并在 1024 个 tokens 间复用)
    TC->>TC: 执行 QKV, 因果注意力, O, SwiGLU (I > 295 FLOP/B)
    TC->>HBM: 写入初始 KV Cache (每层 1024 条目)
    TC->>Sched: 采样首个 Token x_1025
    Sched-->>Client: 流式返回 Token 1 (耗时 = TTFT)

    Note over HBM,TC: DECODE 第 1 步 (GEMV, Memory-Bound)
    Sched->>HBM: 暂存 Token x_1025 (M = 1)
    HBM->>TC: 流式读取完整权重 + 读取 1024 条 KV
    TC->>TC: 计算投影 (I ~ 1 FLOP/B, 99% TC 空闲)
    TC->>HBM: 追加 KV 条目 1025
    TC->>Sched: 采样 Token x_1026
    Sched-->>Client: 流式返回 Token 2 (耗时 = ITL 1)

    Note over HBM,TC: DECODE 第 2 步 (GEMV, Memory-Bound)
    Sched->>HBM: 暂存 Token x_1026 (M = 1)
    HBM->>TC: 流式读取完整权重 + 读取 1025 条 KV
    TC->>TC: 计算投影 (I ~ 1 FLOP/B, HBM 停顿)
    TC->>HBM: 追加 KV 条目 1026
    TC->>Sched: 采样 Token x_1027
    Sched-->>Client: 流式返回 Token 3 (耗时 = ITL 2)

    Note over HBM,TC: DECODE 第 3 步 (采样到 EOS)
    Sched->>HBM: 暂存 Token x_1027 (M = 1)
    HBM->>TC: 流式读取完整权重 + 读取 1026 条 KV
    TC->>HBM: 追加 KV 条目 1027
    TC->>Sched: 采样到 EOS Token
    Sched-->>Client: 流式返回最终 Token 并结束 (E2E = TTFT + ITLs 之和)
```

---

## 5. Python 解析验证

下面这段自包含脚本针对不同 $M$ 值计算了 H100 SXM5 上单个线性层的精确 *FLOPs*、*HBM* 字节数、算术强度以及 *Roofline* 利用率：

```python
def analyze_linear_layer(
    M: int,
    K: int = 4096,
    N: int = 14336,
    bytes_per_elem: int = 2,      # BF16/FP16 为 2，FP8 为 1
    peak_tflops: float = 989.4,   # H100 SXM5 BF16 稠密峰值
    peak_bw_tbs: float = 3.35,    # H100 SXM5 HBM3 带宽
) -> dict:
    flops = 2 * M * N * K
    bytes_moved = bytes_per_elem * (M * K + K * N + M * N)
    arith_intensity = flops / bytes_moved
    ridge_point = (peak_tflops * 1e12) / (peak_bw_tbs * 1e12)

    # Roofline 可达性能 (FLOP/s) 与理论最短延迟
    attainable_tflops = min(peak_tflops, arith_intensity * peak_bw_tbs)
    min_time_us = (flops / (attainable_tflops * 1e12)) * 1e6
    regime = "Compute-Bound" if arith_intensity >= ridge_point else "Memory-Bound"

    return {
        "M": M,
        "GFLOPs": round(flops / 1e9, 3),
        "MB_moved": round(bytes_moved / 1e6, 2),
        "AI_FLOPs_per_B": round(arith_intensity, 2),
        "ridge_point": round(ridge_point, 1),
        "attainable_TFLOPs": round(attainable_tflops, 2),
        "tc_utilization_pct": round(100.0 * attainable_tflops / peak_tflops, 2),
        "min_time_us": round(min_time_us, 2),
        "regime": regime,
    }

for m in [1, 16, 64, 256, 326, 2048]:
    print(analyze_linear_layer(M=m))
```

请留意在 *memory-bound* 区间（$M = 1$ vs. $M = 64$）中 `min_time_us` 的变化：
* 在 $M = 1$ 时：$\text{Bytes} \approx 117.5\text{ MB} \implies t_{\min} = \frac{117.5\text{ MB}}{3.35\text{ TB/s}} \approx 35.1\ \mu\text{s}$。
* 在 $M = 64$ 时：$\text{Bytes} \approx 119.8\text{ MB} \implies t_{\min} = \frac{119.8\text{ MB}}{3.35\text{ TB/s}} \approx 35.8\ \mu\text{s}$。

将 *batch size* 从 $1$ 提高到 $64$，在几乎**完全相同的物理执行时间（$35.1\ \mu\text{s} \to 35.8\ \mu\text{s}$）内计算了 64 倍数量的 *tokens***，因为权重矩阵读取（$117.4\text{ MB}$）被摊销到了全部 64 个 *tokens* 上。这种物理不变性正是 ***Continuous Batching*** 与推理吞吐量扩展的数学基石。

---

**页面导航：** [← 关卡 3 概览](./README.md) | [完整教学大纲](../../syllabus.md) | [下一篇：02. KV Cache 数学计算 →](./02-kv-cache-mathematics.md)
