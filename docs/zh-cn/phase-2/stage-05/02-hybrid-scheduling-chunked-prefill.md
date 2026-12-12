# 02 — 混合调度：*Chunked Prefill* 与混合批处理

[← 上一篇：*Prefix Caching*](./01-context-reuse-prefix-caching.md) · [关卡 5 概览](./README.md) · [下一篇：*KV* 量化 →](./03-state-compression-kv-quantization.md)

---

当 LLM 服务器同时服务众多用户时，单个巨大的新入提示词可能会让 GPU 独占卡顿数秒之久，导致所有正在流式接收回复的用户出现文字卡顿。本节将阐明如何把长提示词切分成小片段，并将其与正在进行的 *token* 生成混排执行，从而让所有用户的流式输出保持顺滑。

## 核心概念与基础术语

* **Prefill、Decode 与 `<EOS>`：** ***Prefill*** 并行处理新提示词中的所有输入 *token*。***Decode*** 为每条活跃请求每次生成一个输出 *token*，直到模型输出称为 **`<EOS>`（End-of-Sequence）** 的特殊停止 *token*。
* **Continuous Batching（迭代级调度）：** 一种调度方法，服务器在*每一次 forward-pass 步（迭代）*上重新评估哪些请求处于活跃状态，允许新请求立即加入、已完成请求立即退出，无需等待整个 *batch* 全部命中 `<EOS>`。
* **TTFT、ITL、$P_{99}$ ITL 与 SLA：** **TTFT（Time-to-First-Token）**是用户等待首个输出 *token* 的时长。**ITL（Inter-Token Latency）**是连续流式输出 *token* 之间的间隔。**$P_{99}$ ITL** 是第 99 百分位（最坏尾部）间隔，必须控制在服务承诺的 **SLA（Service Level Agreement，服务等级协议）**目标之下。
* **HBM3、SRAM、Registers 与 Tensor Cores：** **HBM3（High Bandwidth Memory 3）**是 GPU 的主片外显存（例如 NVIDIA H100 SXM5 上为 $3.35\text{ TB/s}$）。**SRAM** 与 **registers**（寄存器）是紧邻 **Tensor Cores**（GPU 专用矩阵乘法硬件单元）的极小、超高速片上存储。
* **BF16、FP8、TFLOPS、MFU 与 Tensor Parallelism（TP）：** **BF16**（2 字节/数）与 **FP8**（1 字节/数）是紧凑浮点格式。**TFLOPS** 衡量每秒万亿次浮点运算；**MFU（Model FLOPs Utilization）**是有效模型运算达到峰值 TFLOPS 的比例。**Tensor Parallelism（TP=2）**将模型权重矩阵切分到 2 张 GPU 上协同计算每一步。
* **GEMM、MMA Tiles、RMSNorm、Residual Add 与 MLP（$d_{\text{ffn}}$）：** **GEMM** 是在称为 **MMA（Matrix Multiply-Accumulate）tiles** 的硬件分块上执行的稠密矩阵乘法。在每个 *Transformer* 层内，*token* 依次经过 **RMSNorm**（轻量归一化步）、**QKV** 与 **Output ($O$) 投影**、**Residual Add**（残差相加，将层输入加回输出）以及中间宽度为 $d_{\text{ffn}}$ 的 **MLP** 前馈块。
* **Roofline 模型、算术强度与 Ridge Point（$I_{\text{ridge}}$）：** **算术强度**指每从 HBM 读取一字节数据所执行的数学运算次数（$\text{FLOPs/byte}$）。**Roofline 模型**描绘性能随算术强度变化的曲线：低于硬件 ***ridge point***（$I_{\text{ridge}} = \text{Peak FLOP/s} \div \text{Peak HBM BW}$）时，GPU 饥饿地等待 HBM 读取；达到或高于 $I_{\text{ridge}}$ 时，*Tensor Cores* 满速运转。
* **Chunked Prefill、`max_num_batched_tokens` 与 Speculative Decoding：** ***Chunked Prefill*** 将长提示词切分为受单步 *token* 预算（**`max_num_batched_tokens`**）封顶的较小切片，使 *decode* 步永不被阻塞数秒。***Speculative decoding*** 是一种可选加速技术，由小草稿模型猜测 $k$ 个未来 *token*，再由主模型在一步内并行验证 $k+1$ 个 *token*。***Pareto Point***（帕累托最优点）指在不恶化另一个指标的前提下无法进一步改善 *TTFT* 或 *ITL* 的最优权衡点。
* **Ragged Tensor 与 RoPE（`position_id`）：** ***Ragged*（一维扁平）张量**将不等长请求中的 *token* 首尾相连打包进同一连续数组，不填充任何零。**RoPE（Rotary Position Embeddings）**利用整数 **`position_id`** 编码每个 *token* 在自身序列中的位置顺序。
* **PagedAttention、`block_table`、`slot_mapping` 与 `reshape_and_cache`：** ***PagedAttention*** 将 *KV Cache* 存放在由每条请求的 **`block_table`** 映射的固定大小物理内存块中。在注意力运行前，一个融合 GPU *kernel*（**`reshape_and_cache`**）依据 **`slot_mapping`** 索引数组将新算出的 $K$ 与 $V$ 向量散布写入其分配到的物理块。
* **因果掩码（左上对齐 vs. 右下对齐）：** **因果掩码**防止 *token* 关注未来的 *token*。当长度为 `q_len` 的查询块关注长度为 `kv_len` 的更长 *KV* 历史时，**右下对齐（*bottom-right alignment*）**将对角线向右平移 `kv_len - q_len`，使新查询 *token* 依然能看到所有更早缓存的 *token*。
* **Warp、Split-K、CTA、CSR 索引、FlashAttention Varlen 与 FlashInfer：** 一个 ***warp*** 是协同执行的 32 个 GPU 线程；一个 **CTA（Cooperative Thread Array / 线程块）**是共享片上 SRAM 的更大一组 *warp*。***Split-K*** 沿序列长度将单条 *decode* 注意力查询并行拆给多个 *warp* 并归约部分结果。**CSR（Compressed Sparse Row，压缩稀疏行）**利用偏移数组（`qo_indptr`、`kv_indptr`、`kv_page_indices`、`kv_last_page_len`）为 **FlashAttention-2/3**（`flash_attn_varlen_func`）和 **FlashInfer** 等 *kernel* 描述 *ragged batch* 中的变长（**varlen**）序列，避免额外的拆分/拼接拷贝以及 **CUDA *kernel* 启动开销**（CPU/驱动启动每个 GPU *kernel* 的时间成本）。
* **激活显存（Activation Memory）与 KV 读取放大（KV Read Amplification）：** **激活显存**是 *forward pass* 期间用来存放中间层输出的临时 VRAM。**KV 读取放大**指后续 *prefill* 分块反复重读先前分块的 *KV Cache* 块所带来的额外 HBM 读取流量。**自适应分块大小（*Adaptive chunk sizing*）**会在没有 *decode* 请求等待时动态调大分块尺寸以减少重复读取。

---

## 1. *Prefill*–*Decode* 干扰问题

*Continuous batching*（迭代级调度）消除了等待 *batch* 内所有请求命中 `<EOS>` 的停顿，允许新请求在生成中途随时加入。但在标准的 PyTorch `model(input_ids)` 调用中，*batch* 内的每一条序列仍必须一同完成该次 *forward pass* 后，采样器才能输出下一个 *token*。由于 *prefill* 与 *decode* 的计算持续时间存在根本性的不兼容，朴素的 *continuous batching* 依然深受 ***prefill-decode* 干扰**之苦。

### 1.1 为何未切分的 *Prefill* 会引发“生成卡顿”（*ITL* 尖峰）

考虑运行在 H100 SXM5（BF16 峰值 $989\text{ TFLOPS}$，HBM3 带宽 $3.35\text{ TB/s}$）上的 LLM *serving engine*，服务一个 70B 稠密模型（BF16 下跨 2×H100 TP=2 共 $140\text{ GB}$ 权重，或 FP8 下单张 H100）：

* **稳态 *Decode Batch*（$B = 64$ 条活跃序列）：**
  每次 *forward pass* 处理 $64$ 个 *token*（每条序列 1 个 *token*）。算术强度约为 $\approx 64\text{ FLOPs/byte}$——远低于 H100 的 *ridge point*（$\frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/byte}$）。
  从 HBM 读取 $70\text{ GB}$ 的 FP8 权重及 *KV Cache* 每次迭代大约耗时 $25$–$35\text{ ms}$。因此，活跃的流式用户观察到的是丝滑的**Token 间延迟（*ITL*）**，约为 $\sim 30\text{ ms}$（约 $\sim 33\text{ tokens/s}$）。
* **一条长提示词到达（$N_{\text{prompt}} = 16{,}384$ *tokens*）：**
  在***prefill* 优先**或**未分块（*non-chunked*）**调度器（例如 Sarathi 的基线 / 早期 Orca / 未开启 *chunked prefill* 的 vLLM v0）中，调度器要么：
  1. **暂停所有正在运行的 *decode***，单独运行这个 $16{,}384$-*token* 的 *prefill*；要么
  2. **将完整的 $16{,}384$-*token prefill*** 与这 64 个 *decode token* 捆绑进同一个巨型 *batch*。

无论哪种方式，执行 $16{,}384$ 个提示词 *token* 都需要约 $\sim 2 \times 70\times 10^9 \times 16{,}384 \approx 2.29 \times 10^{15}\text{ FLOPs}$。即便达到 $70\%$ *MFU*，这单次前向步也将耗费 **$1.65$–$3.3\text{ 秒}$**！

此刻每一个正在流式接收 *token* 的 *decode* 客户端都会遭遇一次**生成卡顿（*generation stall*）**：他们的 *ITL* 从 $30\text{ ms}$ 暴涨至 $2{,}000+\text{ ms}$（$P_{99}\text{ ITL}$ 飙升 $60\times$–$100\times$），造成严重的界面卡顿与 SLA 违约。

反之，若调度器严格让 *decode* 优先于等待中的 *prefill*（***decode* 优先**），则在持续的 *decode* 负载下等待请求会无限期饥饿，导致**首字延迟（*TTFT*）**崩溃。

---

## 2. *Chunked Prefill*：基于 *Token* 预算的混合批处理

***Chunked Prefill***（由 **Sarathi / Sarathi-Serve** 提出，并被 **vLLM**、**SGLang** 与 **TensorRT-LLM** 广泛采纳）通过**将*提示词长度*与*单次迭代计算时长*解耦**，彻底化解了 *TTFT*–*ITL* 两难困境。

### 2.1 核心机制：固定的 `max_num_batched_tokens` 预算

调度器不再将长度为 $N_{\text{prompt}}$ 的 *prefill* 视为不可分割的原子步骤，而是把任何超过配置 *token* 预算 $T_{\text{budget}}$（例如 `max_num_batched_tokens = 512` 或 `2048`）的提示词切分为连续的分块，每块大小 $c \le T_{\text{budget}}$。

在**每一个调度器节拍（迭代 $t$）**中：
1. **优先预留 *Decode* 槽位（*Decode* 优先分配）：**
   当前正在运行的 $B_{\text{dec}}$ 条 *decode* 序列每条恰好消耗本次迭代 *token* 预算中的 **1 个 *token***（若开启 *speculative decoding* 则为 $k+1$ 个 *token*）。
   $$T_{\text{rem}} = T_{\text{budget}} - B_{\text{dec}}$$
2. **将 *Prefill* 分块搭便车塞入剩余预算：**
   若 $T_{\text{rem}} > 0$，调度器从下一个排队中的 *prefill* 请求拉取 *token*：
   $$\text{chunk\_size} = \min\big(T_{\text{rem}},\ \text{req.remaining\_prefill\_tokens}\big)$$
   多个短 *prefill* 可以共同填满 $T_{\text{rem}}$，或者一个长 *prefill* 切走长度为 $T_{\text{rem}}$ 的一片并在迭代 $t+1$ 继续。
3. **构建单一的统一前向 *Batch*：**
   引擎将全部 $B_{\text{dec}}$ 个 *decode token* 与全部 $M$ 个 *prefill* 分块 *token* 拼接成一个**扁平一维 *ragged token* 张量**，总长度为 $T_{\text{batch}} = B_{\text{dec}} + \sum \text{chunk\_size} \le T_{\text{budget}}$。

### 2.2 *Roofline* 物理机制：“免费”的算力搭便车

为什么把 *prefill* 分块混入 *decode batch* 几乎不会增加 *decode* 的 *ITL*？让我们看一眼 **GPU *Roofline* 模型**：

* ***Ridge Point* ($I_{\text{ridge}}$)：**
  $$I_{\text{ridge}} = \frac{\text{Peak Compute (FLOP/s)}}{\text{Peak HBM Bandwidth (Byte/s)}}$$
  对于 H100 SXM5：
  * BF16：$\frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/byte}$
  * FP8：$\frac{1979 \times 10^{12}}{3.35 \times 10^{12}} \approx 590\text{ FLOPs/byte}$
* **线性层算术强度（$I_{\text{GEMM}}$）：**
  对于包含 $T_{\text{batch}}$ 个 *token*、权重矩阵 $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（每元素 $b_{\text{w}}$ 字节）的 GEMM $Y = XW$：
  $$I_{\text{GEMM}} = \frac{2 \cdot T_{\text{batch}} \cdot d_{\text{in}} \cdot d_{\text{out}}}{b_{\text{w}} \cdot d_{\text{in}} \cdot d_{\text{out}} + b_{\text{act}} \cdot T_{\text{batch}} (d_{\text{in}} + d_{\text{out}})} \approx \frac{2 \cdot T_{\text{batch}}}{b_{\text{w}}}\quad (\text{当 } d \gg T_{\text{batch}} \text{ 时})$$

在 BF16（$b_{\text{w}} = 2$ 字节）下：
* **纯 *Decode*（$B_{\text{dec}} = 32$）：** $I_{\text{GEMM}} \approx 32\text{ FLOPs/byte}$。*Tensor Cores* 利用率仅 **$\sim 10.8\%$**（$32 / 295$）；GPU 将 ~89% 的周期预算消耗在空等 HBM 读取权重上！
* **混合 *Batch*（$32\text{ decode} + 256\text{ prefill chunk} = 288\text{ tokens}$）：** $I_{\text{GEMM}} \approx 288\text{ FLOPs/byte} \approx I_{\text{ridge}}$。

由于形状为 `[d_in, d_out]` 的权重矩阵 $W$ 在该步中原本就已经为了那 32 个 *decode token* 从 HBM 流式加载进了片上 SRAM/寄存器，额外处理 $256$ 个 *prefill token* **直接复用了 SRAM/寄存器中完全相同的已加载权重**。从物理直觉上看，一旦把 `W` 搬到芯片上，在 GPU 触及算力天花板（`I_ridge`）之前，计算 `[288, d_in] @ [d_in, d_out]` 所需的挂钟时间几乎与 `[32, d_in] @ [d_in, d_out]` 相同。因此，加入 $256$ 个 *prefill token* 恰好让原本闲置的 *Tensor Cores* 饱和运转，却只为单步增加了极小的边际延迟——构建出一种**算力饱和（“无卡顿 / *stall-free*”）的调度**，使 *ITL* 在所有迭代中都稳定封顶（例如 $30$–$55\text{ ms}$）！

> [!TIP]
> **调优 `max_num_batched_tokens`：**
> * 将 `max_num_batched_tokens` 设在硬件 *ridge point* 附近（H100 上 BF16 为 $256$–$512$，FP8 为 $512$–$1024$），可为延迟敏感的交互式 *serving* 取得最佳的 ***ITL* vs. *TTFT* *Pareto* 最优点**。
> * 设置更大的预算（$2048$–$8192$）可提升 *prefill* *throughput*（长提示词所需的权重读取遍数更少），代价是每个分块步的稳态 *ITL* 更高。

---

## 3. 显存与注意力 *Kernel* 影响

在**单次 *forward pass*** 内同时混合 *decode token*（各自用 1 个查询关注过去的 $S_i$ 个 *KV token*）与部分 *prefill* 分块（用 $c$ 个查询关注 $S_{\text{prefix}} + c$ 个 *KV token*），会引入不可忽视的张量形状与 *kernel* 约束。

### 3.1 线性投影 vs. 注意力分流

1. **QKV、输出投影、MLP、RMSNorm、残差相加（*Token* 无关）：**
   无论 *token* 来自 *prefill* 分块还是 *decode* 序列，这些算子对其行为完全一致。引擎无需把序列填充为三维 `[B, max_seq_len, d_model]` PyTorch 张量（这会在 `<pad>` 零值上浪费算力与显存），而是将所有活跃 *token* 首尾相连打包成二维 *ragged* 矩阵 `[T_batch, d_model]`，并执行**单次融合 GEMM**——最大化 *Tensor Core tile* 效率（`128x256` MMA *tiles*）。
2. **RoPE（旋转位置编码）：**
   RoPE 依赖于每个 *token* 精确的 `position_id`（例如位于位置 $4{,}091$ 的 *decode token*，或覆盖位置 $[1024, 1535]$ 的第 3 个 *prefill* 分块）。由于 *token* 被扁平化为 `[T_batch, d_model]`，融合 RoPE *kernel* 会索引并行的一维 `positions[T_batch]` 元数据数组，为每一行施加正确的旋转角度。
3. **自注意力（序列相关——必须处理非对称 $L_q \neq L_{kv}$）：**
   不同于初始未分块 *prefill*（$L_q = L_{kv}$）或纯 *decode*（$L_q = 1, L_{kv} = S$），一个 ***chunked prefill* 步**具有：
   $$L_q = c \quad \text{且} \quad L_{kv} = S_{\text{prefix}} + c \quad (\text{对于第 } \ge 2\text{ 个分块，} S_{\text{prefix}} > 0)$$

### 3.2 当 `q_seqlen < kv_seqlen` 时的因果掩码偏移

在一个分块大小为 $512$ 的 2048-*token* 提示词的第 2 个分块中：
* *Token* $[0, 511]$ 在第 1 个分块期间就已经写入物理 *KV* 块中。
* 第 2 个分块传入查询 *token* $[512, 1023]$（$L_q = 512$），并对 *KV* 位置 $[0, 1023]$（$L_{kv} = 1024$）计算注意力。
* 局部查询索引 $q_{\text{local}} \in [0, 511]$ 对应于绝对序列位置 $p = S_{\text{prefix}} + q_{\text{local}} = 512 + q_{\text{local}}$。
* 在标准 PyTorch 中，`torch.tril(torch.ones(512, 1024))` 会将对角线对齐在**左上角**（`k <= q_local`），这会限制第 2 分块的首个 *token*（$q_{\text{local}} = 0$）只能看到 *KV* 位置 `0`，对 `[1..511]` 彻底失明！相反，**因果掩码**必须允许查询 $q_{\text{local}}$ 关注所有 *KV* 位置 $k \in [0, S_{\text{prefix}} + q_{\text{local}}]$——即**右下对齐因果掩码（*bottom-right aligned causal masking*）**（FlashAttention-2/3 在 `q_len <= kv_len` 时通过 `causal=True` 默认实现，对角线右移 `kv_len - q_len`）。

### 3.3 先写后读 *KV Cache* 语义与 *Kernel* 派发

在每一层 $l$ 执行注意力计算之前，*decode token* 与 *prefill* 分块 *token* 新投影出的 $K_{\text{new}}, V_{\text{new}}$ 会通过融合的 `reshape_and_cache` *kernel*（利用 `slot_mapping[T_batch]`）散布写入预分配的 *PagedAttention* 物理块。

对于注意力计算本身，引擎通常采用以下两种 *kernel* 策略之一：
* **策略 A——分流注意力派发（vLLM v0 / TensorRT-LLM）：**
  沿 *token* 维度将 QKV 投影输出拆分为 `prefill_qkv` 与 `decode_qkv`：
  * 将 `decode_qkv`（$L_q = 1$）路由至 ***PagedAttention***（针对高 $L_{kv}$、$L_q = 1$ 的 *split-K* / *Warp* 级归约进行了深度优化）。
  * 将 `prefill_qkv`（$L_q > 1$）路由至 **FlashAttention Varlen（带 `block_table` 的 `flash_attn_varlen_func`）**或 ***Chunked Paged FlashAttention***，直接从分页 *KV* 块读取先前分块。
  * 在执行 $O$-投影 GEMM 前，将输出重新拼接回 $[T_{\text{batch}}, d_{\text{model}}]$。
* **策略 B——统一 *Ragged Paged Attention*（FlashInfer / FlashAttention-3 统一 *Kernel*）：**
  通过 **CSR 索引的 *ragged* 查询描述符**（`qo_indptr`、`kv_indptr`、`kv_page_indices`、`kv_last_page_len`）统一处理 *decode*（$L_q = 1$）与 *prefill* 分块（$L_q = c$）。单个统一 *kernel*（或 FlashInfer 中的持久化 CTA 调度器）将小-$L_q$ 的 *decode tile* 与大-$L_q$ 的 *prefill tile* 无缝编排在一起，避免额外的拆分/拼接内存拷贝与 CUDA *kernel* 启动开销。

### 3.4 *Chunked Prefill* 的显存收益与代价权衡

1. **激活显存大幅缩减：**
   一个未分块的 $32\text{K}$-*token prefill* 会物化形状为 $[32768, d_{\text{ffn}}]$ 的中间 MLP/norm/残差激活值——对于 Llama-3-70B（$d_{\text{ffn}} = 28{,}672$，BF16），仅单个激活缓冲区就要消耗约 $\sim 1.88\text{ GB}$（峰值可达数 GB！）。在 $T_{\text{budget}} = 512$ 下分块可将峰值激活显存封顶在 $[512, 28672] \approx 29\text{ MB}$（**激活占用缩小 $64\times$**），释放出更多 VRAM 用于 *KV Cache* 块。
2. ***KV* 读取放大（重复读取前缀）：**
   注意将长达 $N$ 个 *token* 的提示词切分为 $K = N / c$ 个分块时的隐含代价：
   * 第 1 块写入 $c$ 个 *KV token* 并读取 $c$ 个 *KV token*。
   * 第 2 块读取 $2c$ 个 *KV token*（从 HBM 重读第 1 块的 *KV*！）。
   * 第 $K$ 块读取 $K \cdot c = N$ 个 *KV token*。
   跨全部 $K$ 个分块从 HBM 读取的 *KV Cache* 总字节数为：
   $$\text{KV\_Bytes\_Read} \propto \sum_{k=1}^{K} k \cdot c = \frac{K(K+1)}{2} c = \frac{N(N+c)}{2c}$$
   当 $N = 32{,}768$ 且 $c = 512$（$K = 64$）时，注意力 *kernel* 对第 1 块的 *KV* 块重复读取了 $64$ 次而非 $1$ 次！在极端长上下文（$>64\text{K}$）下，过小的分块尺寸（$c = 256$）会使注意力从 *compute-bound* 退化为 *HBM-bandwidth-bound*。生产级调度器通过在没有 *decode* 请求等待或 $S_{\text{prefix}}$ 较大时动态向上缩放分块大小（**自适应分块大小 / *Adaptive Chunk Sizing***）来应对此问题。
3. **首字延迟权衡（*Chunked Prefill TTFT* 代价）：**
   一条 $16\text{K}$-*token* 的提示词必须等到其*最后一个*分块完成才能输出首个 *token*。如果 *decode* 并发数 $B_{\text{dec}}$ 很高而 $T_{\text{budget}}$ 很小，$T_{\text{rem}}$ 就会萎缩，使该提示词的 *TTFT* 被拉长到更多轮迭代中。

---

## 4. 混合 *Batch* 组装流程图

```mermaid
flowchart TD
    Start["调度器节拍 (迭代 t)"] --> Init["设置 remaining_budget = max_num_batched_tokens"]
    Init --> DecLoop["遍历活跃 Decode 请求"]
    DecLoop --> CheckDec{"Decode 是否能放入 remaining_budget?"}
    CheckDec -->|"是"| AddDec["每条 decode 请求追加 1 个 token; remaining_budget -= 1"]
    CheckDec -->|"否 (预算已满)"| Preempt["将剩余 decode 推迟 / 抢占至下一节拍"]
    AddDec --> PrefillCheck{"remaining_budget > 0 且存在等待/分块 prefill?"}
    Preempt --> PrefillCheck
    PrefillCheck -->|"否"| Assemble["组装 Ragged Batch (T_batch <= max_num_batched_tokens)"]
    PrefillCheck -->|"是"| Slice["chunk = min(remaining_budget, req.num_prompt_tokens - req.num_computed_tokens)"]
    Slice --> AddPref["追加 chunk 个 token (位置: computed .. computed+chunk-1); remaining_budget -= chunk"]
    AddPref --> UpdateProg["req.num_computed_tokens += chunk (仅最终分块输出 logit)"]
    UpdateProg --> PrefillCheck
    Assemble --> Linear["统一 QKV + RoPE + 写入 Paged-KV Kernel"]
    Linear --> AttnDispatch{"注意力派发"}
    AttnDispatch -->|"q_len == 1 (Decode)"| PagedAttn["PagedAttention (覆盖 0..S)"]
    AttnDispatch -->|"q_len > 1 (Prefill 分块)"| FlashVarlen["Varlen Paged FlashAttention (0..prefix+chunk 上的右下对齐因果掩码)"]
    PagedAttn --> PostAttn["拼接输出 -> 统一 O-Proj + MLP -> 采样下一个 Tokens"]
    FlashVarlen --> PostAttn
```

---

## 5. 时序对比：未分块 *Prefill* vs. *Chunked Prefill*

下图对比了两个并发客户端：**Client A**（已经以 $30\text{ ms}$ *ITL* 顺滑地 *decode* *token* $t_1, t_2, t_3, \dots$）与 **Client B**（在 $t = 30\text{ ms}$ 时提交了一条庞大的 $8{,}192$-*token* 提示词）。

```mermaid
sequenceDiagram
    participant ClientA as "Decode 客户端 A (流式输出中)"
    participant ClientB as "Prefill 客户端 B (8192 tokens)"
    participant Unchunked as "朴素未分块调度器"
    participant Chunked as "Chunked Prefill 调度器 (预算 512)"

    Note over ClientA,Unchunked: 场景 1: 未分块 Prefill (生成卡顿)
    Unchunked-->>ClientA: t=30ms Token 1 (ITL = 30ms)
    ClientB->>Unchunked: t=35ms 提交 8192-token 提示词
    Unchunked->>Unchunked: 独占 GPU 运行完整 8192-token prefill (~900ms)
    Note over ClientA: 客户端 A 卡顿停滞 ~900ms (ITL 飙升 30 倍!)
    Unchunked-->>ClientB: t=935ms 首个 Token (TTFT = 900ms)
    Unchunked-->>ClientA: t=965ms Token 2 (ITL = 935ms!)

    Note over ClientA,Chunked: 场景 2: Chunked Prefill (平滑且封顶的 ITL)
    Chunked-->>ClientA: t=30ms Token 1 (ITL = 30ms)
    ClientB->>Chunked: t=35ms 提交 8192-token 提示词 (16 个约 511 大小的分块)
    loop 每约 ~45ms 一次迭代 (共 16 步)
        Chunked->>Chunked: Forward Batch = 1 Decode (A) + 511 Prefill 分块 (B)
        Chunked-->>ClientA: 平滑输出下一个 token (ITL ~ 45ms!)
    end
    Chunked-->>ClientB: t=755ms 最终分块完成 -> 首个 Token (TTFT ~ 720ms, 零卡顿)
```

---

## 导航

* [← 上一篇：*Prefix Caching*](./01-context-reuse-prefix-caching.md)
* [关卡 5 概览](./README.md)
* [下一篇：*KV Cache* 量化 →](./03-state-compression-kv-quantization.md)
