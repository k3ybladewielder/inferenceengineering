# 01 — 动态调度与 *Continuous Batching*

[关卡 4 概览](./README.md) | [下一篇：02 — 分页内存管理与 *PagedAttention*](./02-paged-memory-management-pagedattention.md)

---

现代大语言模型服务器需要同时处理数千个到达时间不可预测、且回复长度差异巨大的用户请求。本模块将阐明 *serving* 系统如何在不浪费显存、不让高速处理器空转的前提下，将这些请求高效地组合到图形计算硬件上执行。

## 核心概念与基础术语

本模块中使用的所有技术术语、硬件单元与调度机制均按依赖顺序定义如下：

* **Token 与 Vocabulary（词表）：** **Token** 是文本的基本处理单元（词、子词或标点符号），在模型字典（**词表**，*vocabulary*）中映射为一个整数 ID。
* **Forward Pass 与 Autoregressive Generation（自回归生成）：** 一次 ***forward pass***（前向传播）指神经网络各层从输入 *token* 到输出概率的完整计算过程。**自回归**（*Autoregressive*）*Transformer* 推理每次只生成一个 *token*，并将新生成的 *token* 反馈回输入端以预测下一个 *token*。
* **Tensor（张量）：** 由 GPU 处理的多维数值数组（例如一维向量、二维矩阵或三维 `[batch, sequence, hidden_dim]` 数组）。
* **FP16 / BF16：** 16 位浮点数格式（*Half Precision* 与 *Brain Float 16*）。每个数值占用 **2 字节**内存，是存储模型权重与激活值的标准格式。
* **FLOP、FLOPs 与 TFLOP/s：** 一个 **FLOP** 指单次浮点算术运算（如两个小数相乘或相加）。**FLOPs** 表示总运算次数，**TFLOP/s** 表示每秒万亿次浮点运算。
* **HBM（High Bandwidth Memory）/ VRAM：** 直接封装在 GPU 芯片模组上的高速显存（如 NVIDIA H100 SXM 上的 HBM3），用于存放模型权重、中间激活值与缓存的注意力状态。
* **Tensor Cores：** 现代 GPU 内部专用的矩阵数学硬件单元，执行矩阵乘法的速度远超通用计算核心。
* **GEMM vs. GEMV：** **GEMM**（*General Matrix-Matrix Multiplication*，通用矩阵-矩阵乘法）计算两个二维矩阵的乘积；**GEMV**（*General Matrix-Vector Multiplication*，通用矩阵-向量乘法）计算二维矩阵与单个一维向量的乘积。
* **Arithmetic Intensity（$I$，算术强度）、Ridge Point（拐点）与 Memory-Bound vs. Compute-Bound：** **算术强度**指执行的数学运算量与从 HBM 搬运的字节数之比（$\text{FLOPs/byte}$）。若性能受限于 HBM 传输速度，则称负载为 ***memory-bandwidth-bound***（显存带宽受限）；若受限于 *Tensor Core* 计算速度，则称为 ***compute-bound***（算力受限）。***Ridge point*** 是算力速度与 HBM 带宽恰好达到平衡的临界算术强度。
* **MFU（Model FLOPs Utilization，模型算力利用率）：** GPU 理论峰值 FLOP/s 中真正用于有效模型计算（而非等待显存或承受开销）的比例。
* **KV Cache（Key-Value Cache）：** 在注意力层中为先前 *token* 缓存的中间 **Key** 与 **Value** 向量，避免模型在每个新 *token* 步中重复计算它们。
* **Prefill vs. Decode：** ***Prefill*** 是请求的第一阶段，通过 *compute-bound* 的 GEMM 并行处理全部 $L_{\text{in}}$ 个提示词 *token*。***Decode*** 是第二阶段，通过 *memory-bandwidth-bound* 的 GEMV 每步生成 1 个输出 *token*。
* **Transformer 线性层与归一化层：** 每层内部的标准操作——**`Embedding`**（*token* ID $\to$ 向量）、**`RMSNorm`**（向量幅值归一化）、**`QKV` / `O`**（Query、Key、Value 与 Output 注意力投影）、**`RoPE`**（*Rotary Position Embedding*，编码 *token* 顺序的旋转位置编码）、**`SwiGLU` MLP**（门控前馈网络）以及 **`LM Head`**（为词表中每个 *token* 打分的最终投影层）。
* **Batch Size（$B$）与 Effective Batch Size（$B_{\text{eff}}$，有效批大小）：** 在单次 GPU *forward pass* 中同时处理的独立请求数量。
* **Throughput 与 SLO（TTFT、ITL / TPOT、尾延迟）：** ***Throughput***（吞吐量）是所有用户合计每秒生成的总 *token* 数。**SLO**（*Service Level Objective*，服务等级目标）是性能指标要求：**TTFT**（*Time To First Token*，首字延迟）是从请求到达至输出第一个 *token* 的等待时间；**ITL**（*Inter-Token Latency*，*token* 间延迟）或 **TPOT**（*Time Per Output Token*，每输出 *token* 耗时）是相邻两个输出 *token* 之间的间隔；**$P95$/$P99$ 尾延迟**衡量最慢的 5% 或 1% 请求的延迟。
* **`<EOS>`、`<PAD>`、`max_tokens` 与 `max_model_len`：** **`<EOS>`**（*End-of-Sequence*）是表示生成结束的特殊 *token*；**`<PAD>`** 是用于对齐张量长度的虚拟填充 *token*；**`max_tokens`** 限制单次请求的最大输出长度；**`max_model_len`** 是模型支持的最大总上下文窗口长度。
* **Static Batching vs. Continuous Batching（Orca 风格）：** ***Static batching*** 将请求打包进固定矩形张量，必须等待*所有*请求全部结束后才能接纳新请求。***Continuous (iteration-level) batching*** 在每次 *forward pass* 之前重新评估 *batch*，立即释放已完成的请求并接纳等待中的请求。
* **Selective Batching 与 Ragged Tensors：** 将处于不同长度或不同阶段的活跃 *token* 拼接成一个零填充的二维 ***ragged tensor***（不规则张量，`[total_scheduled_tokens, d_model]`）以执行逐 *token* 无关层，仅向序列感知的注意力 *kernel*（**FlashAttention `varlen`**、**PagedAttention**、**FlashInfer**）传递序列边界元数据（`cu_seqlens_q`、`seq_lens`、`block_tables`）。
* **Physical KV Blocks、Chunked Prefill 与 Watermark：** 按需分配以存放 *KV Cache* 数据的固定大小 HBM 分块（例如每块 16 个 *token*）。***Chunked prefill*** 将长提示词切分为较小的 *token* 预算（每步 $C$ 个 *token*），防止阻塞正在进行的 *decode*。***Watermark***（水位线）保留一小部分空闲块，使运行中的请求可以继续增长而不会立即触发驱逐。
* **Host CPU RAM、Pinned Memory、PCIe 与 DMA（`cudaMemcpyAsync`）：** 连接在 CPU 上的主系统内存；***pinned memory***（锁页内存）被锁定在物理 RAM 中，使操作系统无法将其换出到磁盘，从而允许 **DMA**（*Direct Memory Access*，直接内存访问）通过 **PCIe** 总线在 CPU Host 与 GPU Device 之间异步拷贝数据（**H2D** / **D2H**），调用接口为 `cudaMemcpyAsync`。
* **Preemption（抢占：LIFO、Recomputation vs. CPU Swap、Thrashing）：** 当空闲 GPU *KV* 块归零时驱逐活跃请求——通常挑选最新到达的请求（**LIFO**，*Last-In, First-Out*，后进先出）——方式包括丢弃其 *KV Cache* 并在之后重新执行 *prefill*（***recomputation***，重计算），或将其块拷贝至 CPU RAM（***CPU swap***）。***Thrashing***（抖动）指请求反复互相驱逐并重新接纳，导致系统无法向前推进。
* **GQA、MLA、TP 与 OOM：** **GQA**（*Grouped-Query Attention*，分组查询注意力）与 **MLA**（*Multi-Head Latent Attention*，多头潜在注意力）通过压缩 Key/Value 表示来缩减单 *token* 的 *KV* 占用。**TP**（*Tensor Parallelism*，张量并行）将模型各层切分到多张 GPU 上。**OOM**（*Out-of-Memory*）指耗尽 GPU HBM 导致的崩溃。

---

## 1. 第一性原理动机：为何 *Batching* 决定 *Decode* 经济学

回顾第一阶段（关卡 3），自回归 *Transformer* 推理包含两个物理特性截然不同的阶段：

* **Prefill：** 并行处理所有 $L_{\text{in}}$ 个提示词 *token*。单条 $L_{\text{in}} = 1024$ *token* 的序列执行矩阵-矩阵乘法（GEMM），算术强度约为 $I \approx 1024$ FLOPs/element（对于 BF16 约为 $\approx 512$ FLOPs/byte），足以打满 *Tensor Cores*（*compute-bound*）。
* **Decode：** 每条序列每次 *forward pass* 仅生成 1 个 *token*。在批大小 $B = 1$ 时，每一个线性层（`QKV`、`O`、`Gate/Up/Down` MLP、`LM Head`）都退化为矩阵-向量乘法（GEMV），从 HBM 读取 $W$ 字节的模型权重仅为了执行约 $2P$ 次 FLOP：
  $$I_{\text{decode}}(B=1) \approx \frac{2P}{2P} = 1 \text{ FLOP/byte（BF16/FP16 下）}$$
  在 NVIDIA H100 SXM（$989\text{ TFLOP/s}$ BF16，$3.35\text{ TB/s}$ HBM3）上，*ridge point* 为 $\frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/byte}$。当 $B=1$ 时，GPU 的 *Model FLOPs Utilization*（*MFU*）不足 $0.4\%$，因为 *Tensor Cores* 在每一步中有超过 99% 的时间都在空等权重从 HBM 流式读出。

将 $B$ 个独立的 *decode* 请求批处理在一起，每步只需从 HBM 读取**一次**模型权重，即可同时与 $B$ 个激活向量相乘：

$$I_{\text{decode}}(B) \approx \frac{2PB}{2P + 2 \cdot B \cdot d_{\text{act}} + S_{\text{KV\_read}}} \approx B \text{ FLOPs/byte（当 } B \text{ 较小时）}$$

用 PyTorch 的视角来看，单请求的 *decode* 线性层计算 `y = x @ W.T`，其中 `x` 的形状为 `[1, d_model]`，`W` 的形状为 `[d_out, d_model]`。因为 `x` 只有一行，必须将 `W` 中的所有权重从 HBM 完整流式读取一遍，却只执行一次乘加运算，导致 *Tensor Cores* 在该步中超过 99% 的时间处于空闲。当我们把 $B$ 个请求打包成形状为 `[B, d_model]` 的 `X` 后，`X @ W.T` 仍然只从 HBM 读取**一次** `W`，但将加载的每个权重复用到 $B$ 行数据上——在几乎不增加权重传输时间的同时，将算术强度放大了 $B$ 倍。

在触及显存容量上限（*KV Cache* 耗尽）或算力 *ridge point* 之前，提高有效批大小 $B_{\text{eff}}$ 可以使系统总 *throughput*（$\text{tokens/sec}$）几乎呈线性增长，而单步延迟（$\text{ITL}$）几乎保持不变。

因此，LLM *serving* 的核心系统挑战在于：**当请求随机到达，且具有极度异构的提示词长度（$L_{\text{in}}$）与不可预测的输出长度（$L_{\text{out}}$）时，如何持续维持较高的有效批大小 $B_{\text{eff}}$**。

---

## 2. *Static Batching* vs. *Continuous (Iteration-Level) Batching*

### 2.1 *Static Batching*（请求级调度）

在传统的深度学习推理框架中（例如 ResNet 图像分类或早期的 FasterTransformer / Triton 静态批处理），调度器将 $B$ 个请求组合进一个固定尺寸的矩形张量 `[B, L_max]`（正如 `torch.stack` 要求 *batch* 内张量形状一致），并且**在批次内所有请求都输出 `<EOS>` 或达到 `max_tokens` 之前，既不能接纳新请求，也不能释放已完成的请求**。

这造成了两种严重的硬件资源浪费：

#### A. 提示词 *Padding* 浪费
由于稠密批处理 *prefill* 张量要求统一的序列维度，较短的提示词必须在右侧或左侧填充 `<PAD>` *token*，直至达到 $L_{\max}^{\text{in}} = \max_{i=1..B} L_i^{\text{in}}$：

$$\text{Padding Tokens} = B \cdot \max_{i=1..B} L_i^{\text{in}} - \sum_{i=1}^{B} L_i^{\text{in}}$$

每一个 `<PAD>` *token* 都会参与 QKV 投影、注意力矩阵乘法（其中 `attention_mask` 仅在 `Q @ K.T` 计算完成*之后*才将填充分数归零）、MLP 投影，且若不显式剔除还会白白占用 *KV Cache* 槽位。

#### B. *EOS* 气泡浪费（拖尾长尾问题 / *Straggler Problem*）
在 *decode* 阶段，各个请求结束的步数截然不同。假设 $B = 4$ 个请求同时进入，其真实输出长度为 $L_{\text{out}} = [12, 25, 40, 512]$：
* 请求 1 在第 12 步就已结束，但它的 *batch* 槽位在接下来的 **500 步**里依然被占用并被掩码屏蔽！
* 请求 2 空转 **487 步**；请求 3 空转 **472 步**。
* 与此同时，入口队列中等待的新请求被阻塞，必须等到第 512 步全部结束才能进入 GPU。

#### 具体效率计算
对于包含 $B$ 个请求的静态 *batch*，将有效 *token* 利用率 $\eta_{\text{static}}$ 定义为有用计算 *token* 数与 *prefill* 和 *decode* 期间消耗的总槽位-迭代次数（*slot-iterations*）之比：

$$\eta_{\text{static}} = \frac{\sum_{i=1}^{B} (L_i^{\text{in}} + L_i^{\text{out}})}{B \cdot \left(\max_{i} L_i^{\text{in}} + \max_{i} L_i^{\text{out}}\right)}$$

考虑 $B = 4$ 个请求，其 $(L_i^{\text{in}}, L_i^{\text{out}}) = \{(50, 10), (100, 30), (80, 50), (500, 400)\}$：
* 有效 *token* 数：$(50+10) + (100+30) + (80+50) + (500+400) = 60 + 130 + 130 + 900 = 1{,}220$ 个 *token*。
* 静态槽位-迭代总数：$4 \times (500 + 400) = 3{,}600$ 次槽位-迭代。
* $\eta_{\text{static}} = \frac{1{,}220}{3{,}600} = 33.9\%$。GPU 三分之二的批处理能力都被浪费在 *padding* 与 *EOS* 后的空转气泡上！

---

### 2.2 *Continuous Batching*（迭代级 / *Orca* 风格调度）

由 **Orca**（Yu 等人，OSDI 2022）提出并经 **vLLM** 与 **SGLang** 完善的 ***Continuous Batching***，将调度粒度从**请求级（*request-level*）**细化为**迭代级（*iteration-level*）**（即单次 *forward pass* 为每条活跃序列生成 1 个 *token*）：

1. **即时退出：** 一旦请求 $i$ 输出 `<EOS>`（或命中停止序列 / `max_tokens`），其 *KV Cache* 块在该次迭代结束时立刻释放，槽位随即被回收。
2. **即时接纳：** 在紧接着的下一次迭代开始前，调度器从 `waiting` 队列中取出新到达的请求，与正在进行的 *decode* 请求打包进同一个活跃 *batch*。
3. **借助 *Selective Batching* 与 *Ragged Tensors* 实现零 *Padding*：**
   为什么处于完全不同序列位置的请求（例如请求 A 处于 *decode* 第 42 步，请求 B 处于 *decode* 第 310 步，请求 C 正在 *prefill* 128 个 *token*）能够在**同一次 *forward pass*** 中运行？
   这源于 *Transformer* 架构的一个结构特性：
   * **与 *Token* 位置/归属无关的算子（占 95% 以上的 FLOPs 与权重）：** `Embedding`、`RMSNorm`、`QKV Projection`、`RoPE`（使用显式的逐 *token* `position_ids` 向量）、`Output Projection`、`SwiGLU MLP` 以及 `LM Head` 均独立处理每个 *token*。引擎无需构造带填充的三维张量 `[3, 128, d_model]`，而是将所有活跃 *token* 沿序列轴拼接为一个**扁平、零填充的二维 *ragged tensor***，形状为 `[total_scheduled_tokens, d_model]`（本例中为 `1 + 1 + 128 = 130` 行），并附带 `position_ids = [42, 310, 0, 1, ..., 127]`，使 `RoPE` 对每个 *token* 施加精确的位置旋转。
   * **序列相关算子（仅 Attention）：** 只有注意力层需要知道哪些 *token* 属于哪条请求，以及每条请求的 *KV Cache* 存放在何处。现代注意力 *kernel*（FlashAttention `varlen`、PagedAttention、FlashInfer）接收 *ragged* 元数据——例如 `cu_seqlens_q = [0, 1, 2, 130]`（在扁平二维张量内部标记序列边界的累积查询长度）、`seq_lens` 以及 `block_tables`——从而在不依赖矩形 *padding* 的情况下按序列独立执行注意力计算。

在前面那个例子中，一旦请求 1 在第 10 步结束，新请求即可在第 11 步进入。只要队列中有待处理请求，有效槽位利用率 $\eta_{\text{continuous}}$ 便趋近于 **95%–100%**，在符合真实场景的 ShareGPT/对话长度分布（服从重尾对数正态分布或 *Pareto* 分布）下，通常可带来 **2 倍至 10 倍的 *throughput* 提升**。

---

### 2.3 *Static Batching* vs. *Continuous Batching* 执行时间线

```mermaid
sequenceDiagram
    autonumber
    participant Q as 请求队列
    participant Sched as 调度器 (Scheduler)
    participant GPU as GPU Worker

    Note over Q,GPU: Static Batching（请求级同步）
    Q->>Sched: Req1 (L_out=2), Req2 (L_out=4) 到达
    Sched->>GPU: Batch [Req1, Req2] Prefill (Req1 填充至最大 L_in)
    GPU-->>Sched: Step 1 tokens (Req1, Req2)
    GPU-->>Sched: Step 2 tokens (Req1=EOS, Req2)
    Note right of Q: Req3 在此到达（必须等待！）
    Sched->>GPU: Step 3 [Req1=PAD气泡, Req2]
    GPU-->>Sched: Step 3 token (Req2)
    Sched->>GPU: Step 4 [Req1=PAD气泡, Req2=EOS]
    GPU-->>Sched: Step 4 Batch 完成 -> 终于接纳 Req3

    Note over Q,GPU: Continuous Batching（迭代级调度）
    Q->>Sched: Req1 (L_out=2), Req2 (L_out=4) 到达
    Sched->>GPU: Iter 1 打包 Ragged [Req1, Req2]
    GPU-->>Sched: Iter 1 输出
    Sched->>GPU: Iter 2 打包 Ragged [Req1, Req2]
    GPU-->>Sched: Iter 2 输出 (Req1=EOS -> 释放 Req1 KV!)
    Note right of Q: Req3 在 Iter 3 立即被接纳
    Q->>Sched: 弹出 Req3
    Sched->>GPU: Iter 3 打包 Ragged [Req2(decode), Req3(prefill)]
    GPU-->>Sched: Iter 3 输出（零空闲气泡）
```

---

## 3. 调度器队列与请求状态机

生产级 *continuous batching* 调度器（代表实现包括 vLLM 的 `Scheduler`、SGLang 的 `Scheduler` 以及 TensorRT-LLM 的 `BatchManager`）根据**请求当前 *KV Cache* 状态所在的位置**，将所有未终结的请求划分为三个逻辑队列：

| 队列 | *KV Cache* 所在位置 | 执行状态 | 状态转移触发条件 |
| :--- | :--- | :--- | :--- |
| **`waiting`** | 未分配（或在重计算抢占时被丢弃） | 排队等待 *Prefill* | HTTP 请求到达时进入；当 *KV* 块与 *token* 预算允许时移入 `running`；若通过***recomputation***被抢占则返回此处。 |
| **`running`** | 分配在 **GPU HBM**（VRAM）中 | 在当前/下一迭代 *batch* 中活跃 | 每步推进 1 个 *token*（*decode*）或 $C$ 个 *token*（*chunked prefill*）；遇到 EOS/`max_tokens` 时移至 `finished`，若 GPU *KV* 块耗尽则被驱逐至 `waiting`/`swapped`。 |
| **`swapped`** | 卸载至 **Host CPU RAM**（*pinned memory*） | 挂起（暂停） | 通过 ***CPU swap*** 从 `running` 被驱逐时进入；一旦释放出足够的空闲 GPU 块，优先换回 `running`。 |

### 3.1 调度器状态转移与抢占流程

```mermaid
flowchart TD
    Arrival["新请求到达"] --> Waiting["WAITING 队列\n(无 GPU KV Blocks)"]
    Waiting -->|"接纳: free_blocks >= needed_blocks\n且 seqs < max_num_seqs"| Running["RUNNING 队列\n(KV Blocks 位于 GPU HBM)"]
    Running -->|"步进完成:\nEOS 或 max_tokens"| Finished["FINISHED\n(释放 GPU KV Blocks)"]
    Running -->|"步进需要新块\n且 free_blocks == 0"| Preempt{"抢占策略"}
    Preempt -->|"Recompute\n(小/快 GPU 默认)"| Reset["丢弃 KV Blocks\n将已生成输出拼接回提示词\n重置 computed_tokens = 0"]
    Reset --> Waiting
    Preempt -->|"CPU Swap\n(高重计算代价 / 大 KV)"| SwapOut["异步 D2H 拷贝 KV Blocks\n至 Pinned Host RAM"]
    SwapOut --> Swapped["SWAPPED 队列\n(KV Blocks 位于 CPU RAM)"]
    Swapped -->|"空闲 GPU 块\n>= watermark + req_blocks"| SwapIn["异步 H2D 拷贝 KV Blocks\n回到 GPU HBM"]
    SwapIn --> Running
```

---

## 4. 逐迭代调度循环详析

与 *static batching* 不同，调度器在**每一次 GPU *forward pass* 之前**都会在 CPU 上执行一个确定性决策循环（通常耗时 $50\text{–}500\,\mu\text{s}$，或者与 GPU 第 $t-1$ 步异步重叠）。CPU 扮演编排者的角色：决定将哪些 *token* ID 打包进 `[total_scheduled_tokens, d_model]` *ragged tensor*，以及将哪些 *KV* 块指针传递给 GPU *kernel*。

设引擎强制执行以下三个硬性容量限制：
1. $B_{\max}$（`max_num_seqs`）：`running` 中允许的最大并发序列数（限制 *KV* 块表元数据规模与 *CUDA kernel* 网格上限）。
2. $T_{\max}$（`max_num_batched_tokens`）：单次 *forward pass* 中打包的总 *token* 数上限（*prefill* + *decode*），用于界定 `[total_scheduled_tokens, d_model]` 张量的峰值激活显存并限制单步延迟。
3. $N_{\text{free}}$（`num_free_gpu_blocks`）：GPU 块池中的可用物理 *KV* 块数量。由于 *KV* 块固定容纳一定数量的 *token*（例如 16 个），正在运行的 *decode* 请求只有当其长度跨越块边界（`pos % 16 == 0`）时才会消耗一个新块；若在跨越该边界时 `N_free == 0`，调度器必须抢占最新的请求（`running.pop()`，LIFO），因为它累计的沉没计算工作量最少。

### 4.1 精确的逐迭代 `schedule()` 算法

```python
def schedule_iteration(waiting, running, swapped, kv_pool, max_num_seqs, max_num_batched_tokens):
    scheduled_prefills = []
    scheduled_decodes = []
    preempted = []
    token_budget = max_num_batched_tokens

    # 第一阶段：调度当前 RUNNING 序列（decode 优先）
    # 按到达顺序（最老的优先）处理，使最新到达的请求成为抢占牺牲品
    new_running = []
    for req in running:
        if len(new_running) >= max_num_seqs or token_budget < 1:
            break

        # 检查追加 1 个新 token 是否跨越块边界 (pos % block_size == 0)
        while not kv_pool.can_append_slot(req):
            # GPU KV 显存耗尽！必须抢占一个牺牲品。
            if len(running) > 1 and running[-1] != req:
                victim = running.pop()  # LIFO 牺牲品：最新的请求
                preempt_request(victim, kv_pool, waiting, swapped)
                preempted.append(victim)
            else:
                # 若 req 独自运行也无法容纳，则自我抢占
                preempt_request(req, kv_pool, waiting, swapped)
                preempted.append(req)
                req = None
                break

        if req is not None:
            kv_pool.append_slot(req)
            new_running.append(req)
            scheduled_decodes.append(req)
            token_budget -= 1

    # 第二阶段：恢复 SWAPPED 请求（仅当本步未发生抢占时）
    if not preempted:
        while swapped and len(new_running) < max_num_seqs:
            req = swapped[0]
            if kv_pool.can_swap_in(req) and token_budget >= 1:
                swapped.popleft()
                kv_pool.swap_in(req)  # 入队 cudaMemcpyAsync H2D
                kv_pool.append_slot(req)
                new_running.append(req)
                scheduled_decodes.append(req)
                token_budget -= 1
            else:
                break

    # 第三阶段：若块与 token 预算仍有富余，接纳 WAITING 请求（Prefill）
    if not preempted and not swapped:
        while waiting and len(new_running) < max_num_seqs and token_budget > 0:
            req = waiting[0]
            num_prompt_tokens = len(req.prompt_token_ids)
            if num_prompt_tokens > token_budget:
                # 未开启 chunked prefill 时，等待直到有足够预算
                break
            if kv_pool.can_allocate_prefill(req):
                waiting.popleft()
                kv_pool.allocate(req)
                new_running.append(req)
                scheduled_prefills.append(req)
                token_budget -= num_prompt_tokens
            else:
                break

    running[:] = new_running
    return scheduled_prefills, scheduled_decodes
```

请注意**第二阶段与第三阶段**强制维持的严格不变量：
* 如果 `preempted` 非空（意味着 GPU *KV* 块在第一阶段达到 100% 饱和），**`swapped` 与 `waiting` 中的任何请求都不得被接纳**，从而避免出现请求 A 被驱逐后请求 B 立即占走其块、接着在下一步又被驱逐的 *thrashing*（乒乓抖动）。
* 此外，引擎通常会强制设置一个 ***watermark***（水位线，例如在允许接纳 `waiting` 请求前保留 $10\%$ 的空闲 GPU 块），使 `running` 中的 *decode* 序列有足够余量继续增长若干步，而不会立即触发抢占。

---

## 5. 请求抢占机制：重计算 vs. CPU 交换

由于输出长度 $L_{\text{out}}$ 在接纳时未知，调度器无法在不重现静态显存浪费的前提下预先保留 `max_model_len` 个 *KV* 块。因此，当多个长输出请求同时增长时，`num_free_gpu_blocks` 可能在生成中途降至 **0**。

当运行中的请求需要新的 *KV* 块却无空闲块可用时，调度器必须**抢占**一个牺牲序列（通常采用 LIFO——即最近接纳的序列，它积累的沉没成本最小，同时也保证了老请求的公平性）。目前有两种恢复机制：

### 5.1 *Recomputation*（丢弃并重新 *Prefill*）
1. 释放该牺牲请求持有的所有物理 GPU *KV* 块。
2. 将目前已生成的 *token*（$y_1, \dots, y_t$）拼接到该请求的提示词末尾：
   $$\text{new\_prompt} = [x_1, \dots, x_{L_{\text{in}}}, y_1, \dots, y_t]$$
3. 重置 `num_computed_tokens = 0`，并将该请求推回 `waiting` 队列**前端**（使其在空间空出后优先于较晚排队的请求恢复）。
4. 重新接纳时，引擎对全部 $L_{\text{in}} + t$ 个 *token* 执行一次并行的 ***prefill*** 以重新生成 *KV Cache*，随后继续 *decode* 第 $y_{t+1}$ 个 *token*。

### 5.2 *CPU Swapping*（卸载与重载）
1. 在 Host CPU 内存中分配对应的***pinned-RAM*** 块。在 PyTorch 语境下，这类似于先调用 `tensor.pin_memory()`，再执行 `.to("cuda", non_blocking=True)`：常规操作系统内存是*可分页的*（*pageable*，操作系统可将其移动或换出到磁盘），这会阻止 GPU 的直接内存访问（DMA）引擎直接进行拷贝；将内存页锁定在物理 RAM 中，即可通过 PCIe 总线实现异步 DMA 传输而不会阻塞 CPU。
2. 在专用的 CUDA 拷贝流上为牺牲请求的每个 *KV* 块发起异步 GPU $\rightarrow$ CPU DMA 拷贝（`cudaMemcpyAsync(..., cudaMemcpyDeviceToHost)`），使数据传输与活跃的 GPU 计算重叠。
3. 释放 GPU 物理块，并将该请求移入 `swapped` 队列。
4. 稍后当 GPU 块空出时，发起 `cudaMemcpyAsync(..., cudaMemcpyHostToDevice)` 恢复这些 *KV* 块，直接从第 $t+1$ 个 *token* 继续 *decode*，无需重算 *Transformer* 各层。

### 5.3 定量盈亏平衡分析：重计算 vs. 交换

哪种策略更快？这取决于 **PCIe 往返传输延迟**（换出 + 换入）与 ***Prefill* 重计算延迟**的对比。

设：
* $S_{\text{KV\_tok}}$ = 每 *token* 的 *KV Cache* 字节数（例如 Llama-3-8B 采用 GQA-8、32 层、$d_{\text{head}}=128$、BF16：$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = 128\text{ KB/tok}$）。
* $L$ = 抢占时的总序列长度（$L_{\text{in}} + t$）。
* $\text{BW}_{\text{PCIe}}$ = 有效双向/单向 PCIe DMA *throughput*（例如 PCIe Gen4 x16 $\approx 25\text{ GB/s}$，PCIe Gen5 x16 $\approx 50\text{ GB/s}$）。
* $P_{\text{active}}$ = 模型激活参数量（例如 Llama-3-8B 为 $8\times 10^9$）。
* $F_{\text{eff}}$ = 有效 GPU *prefill* 计算 *throughput*（例如 H100 在 60% *MFU* 下约为 $\approx 600\text{ TFLOP/s}$）。

**1. 总 *Swap* 延迟（D2H + H2D）：**

$$T_{\text{swap}}(L) = \frac{2 \cdot L \cdot S_{\text{KV\_tok}}}{\text{BW}_{\text{PCIe}}}$$

对于 Llama-3-8B 在 $L = 4{,}096$ *token*、PCIe Gen4（$25\text{ GB/s}$）条件下：
* *KV* 大小 $= 4{,}096 \times 128\text{ KB} = 512\text{ MB} = 0.5\text{ GB}$。
* $T_{\text{swap}} = \frac{2 \times 0.5\text{ GB}}{25\text{ GB/s}} = 40\text{ ms}$。

**2. 总重计算延迟（*Compute-Bound Prefill*）：**

$$T_{\text{recompute}}(L) \approx \frac{2 \cdot P_{\text{active}} \cdot L}{F_{\text{eff}}}$$

对于 Llama-3-8B 在 H100（$600\text{ TFLOP/s}$）上：
* *Prefill* FLOPs $= 2 \times 8\times 10^9 \times 4{,}096 = 65.5\text{ TFLOPs}$。
* $T_{\text{recompute}} = \frac{65.5\text{ TFLOPs}}{600\text{ TFLOP/s}} \approx 109\text{ ms}$。（在有效算力 $200\text{ TFLOP/s}$ 的 A100 上，$T_{\text{recompute}} \approx 328\text{ ms}$。）

等一下——既然数值上 *swap* 似乎更短，为什么 **vLLM V1**（以及 SGLang）仍默认采用***Recomputation*** 而非 *CPU Swap*？
1. **注意力只在超长上下文中才占主导；线性层随 $L$ 线性扩展**，而且如果 GPU 算力尚有富余，或者通过 ***Chunked Prefill*** 将重计算交织进 *decode* *batch* 中，重计算**不需要预留任何 *pinned* 主机 RAM**、**不会造成 PCIe 总线争用**（否则会阻塞张量加载、网络通信与其他请求），也**无需任何额外的同步复杂度**。
2. **GQA / MLA 极大地缩小了 $S_{\text{KV\_tok}}$，而在另一端——小 GPU、老旧 PCIe Gen3（$12\text{ GB/s}$）或超大 70B 模型上情况则反转：** 注意对于 **Llama-3-70B**（$80$ 层、GQA-8 $\implies 320\text{ KB/tok}$）在单张 H100（或 TP=4）上：
   * 重计算 FLOPs 放大了 $9\times$（$70\text{B}$ 对比 $8\text{B}$），而 *KV* 大小仅放大了 $2.5\times$（$80$ 层对比 $32$ 层）！
   * 更关键的是：在 `recompute` 期间，该序列停留在 `waiting` 中，会抢占其他正在运行请求的算力 FLOPs；而 `swap`（若是异步的）则是与 GPU 计算并行地消耗 PCIe 带宽——*除非*主机 RAM 本身饱和，或者多个牺牲请求在单个 PCIe 根复合体上发生争用。
3. **失效模式——交换死锁 / 抖动（*Swapping Deadlock / Thrashing*）：** 如果 CPU *swap* 池被填满，或者在显存压力震荡时接连发生 `swap_in` 与 `swap_out`（“抢占震荡”），PCIe 带宽就会成为瓶颈，导致整个 *batch* 的 *ITL* 剧烈飙升。生产调度器通过**接纳 *watermark*** 与**重计算兜底（*recomputation fallback*）**来防范此问题。

---

## 6. 调度策略权衡：*TTFT* vs. *ITL*

交互式 LLM *serving* 受两项主要延迟 *Service Level Objectives*（SLO）约束：
* **TTFT（Time To First Token）：** 从请求到达至输出首个 *token* $y_1$ 的延迟（主要由队列等待时间 + *prefill* 计算耗时决定）。
* **ITL（Inter-Token Latency）/ TPOT（Time Per Output Token）：** *decode* 期间连续生成 *token* $y_k \to y_{k+1}$ 之间的延迟。

调度策略直接在这两项指标之间做出权衡：

### 6.1 FCFS（先来先服务）/ *Prefill* 优先
* **行为特征：** 只要 *KV* 显存允许，新到达的提示词会立即插队到排队的 *decode* 迭代之前执行 *prefill*（或以完整提示词为单位进行批处理）。
* **对 *TTFT* 的影响：** 最大限度降低新请求的 *TTFT*——只要有显存，无需在漫长的 *decode* 队列后等待。
* **对 *ITL* 的影响（生成卡顿）：** 对 *ITL* 尾延迟（$P99$）是灾难性的。若一个 4,096 *token* 的提示词到达并在 GPU 上独占执行长达 $150\text{ ms}$ 的整体式 *prefill*，*batch* 中每一个正在进行的 *decode* 请求都会被迫暂停 $150\text{ ms}$，导致 *ITL* 瞬间从 $15\text{ ms}$ 飙升至 $165\text{ ms}$（在流式界面中表现为肉眼可见的“卡顿”）。

### 6.2 *Decode* 优先（vLLM V0 默认策略）
* **行为特征：** 始终优先调度已处于 `running` 状态的 *decode* 请求（第一阶段）；只有当存在富余 *KV* 块与 *batch* 槽位时才运行 `waiting` 中的 *prefill*，且 *prefill* 受 `max_num_batched_tokens` 上限约束。
* **对 *ITL* 的影响：** 保护运行中的 *decode* 请求免受过早驱逐，一旦请求开始流式输出，尽量减少生成中断。
* **对 *TTFT* 的影响：** 在高到达负载（$\rho \to 1$）下，新请求会在 `waiting` 中积压，直到现有 *decode* 完成并释放槽位与块，从而推高 *TTFT* 尾延迟（$P95/P99$）。此外，一旦运行了一个未切分的整体式 *prefill*，它仍会阻塞当前 *decode* 步。

### 6.3 调度器策略对比矩阵

| 策略 | *TTFT* ($P99$) | *ITL* ($P99$) | *Throughput* | 主要失效模式 |
| :--- | :--- | :--- | :--- | :--- |
| **Static Batching** | 极高（等待成批 + 等待拖尾结束） | 批内较低，边界处出现巨大气泡 | 低（20%–40% 利用率） | *Padding* 与 *EOS* 拖尾气泡 |
| **FCFS / Prefill 优先** | 低（快速接纳） | **高 / 尖峰剧烈**（*prefill* 阻塞活跃 *decode*） | 高 | 生成卡顿；*KV* 耗尽迫使频繁抢占 |
| **Decode 优先（无切分）** | 高负载下中—高 | 中等（仍会被超大单次 *prefill* 阻塞） | 高 | 长提示词队头阻塞；*TTFT* 饥饿 |
| **Decode 优先 + *Chunked Prefill*** *（关卡 5）* | 均衡且可预测 | **低且平滑**（步长被 *chunk* 预算封顶） | 最高（将 *memory-bound decode* 搭便车附着在 *compute-bound prefill* 上） | 跨 *chunk* 重复读取 *KV* 带来轻微 *prefill* 开销 |

> **系统设计核心结论：** *Continuous batching* 消除了 *EOS* 气泡与 *padding* 浪费，而队列状态转换（`waiting` / `running` / `swapped`）防止了未知输出长度下的 *OOM* 崩溃。然而，**整体式 *prefill* 仍然将 *TTFT* 与 *ITL* 耦合在一起**——这正是关卡 5 与关卡 9 引入 ***Chunked Prefill*** 与 ***Prefill/Decode Disaggregation***（分离式推理）的直接动因。

---

## 导航

* [关卡 4 概览](./README.md)
* **下一篇：** [02 — 分页内存管理与 *PagedAttention*](./02-paged-memory-management-pagedattention.md)
