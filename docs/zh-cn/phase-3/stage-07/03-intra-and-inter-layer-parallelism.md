# 03. 层内与层间并行

[上一篇：Drafting 架构](./02-drafting-architectures.md) | [关卡 7 目录](./README.md) | [下一篇：专用并行策略（EP 与 SP）](./04-specialized-parallelism-ep-and-sp.md)

当语言模型的权重或显存需求超出单颗芯片能够容纳或快速读取的上限时，就必须将模型切分到多张 GPU 上。本指南介绍切分 *Transformer* 层的两种主要方式——在每一层*内部*切分以削减延迟，或者*跨层*切分以扩展容量与吞吐。

---

## 核心概念与术语

下文按逻辑依赖顺序定义了本文使用的全部硬件、模型与分布式系统术语：

* **权重（*Weights*）、激活值（*Activations*）与 *KV Cache*：** **权重**是模型学习得到的参数；***activations*** 是在层间流动的中间 *token* 向量；***KV cache*** 保存过去的 *Key* 和 *Value* 注意力向量，避免在生成过程中重复计算。
* ***BF16*、*FP8*、*HBM* 与 *VRAM*：** ***BF16***（每数 2 字节）和 ***FP8***（8 位浮点，每数 1 字节）是紧凑的数值格式。***HBM***（高带宽内存，*High-Bandwidth Memory*）是 GPU 封装内的超高速显存，也常称为 ***VRAM***（*Video RAM*）。
* ***Transformer* 层、注意力（*Attention*）、*MLP*、*SwiGLU*、*GeLU*/*SiLU* 与 *RMSNorm*：** 每个 ***Transformer* 层**包含一个**自注意力（*Self-Attention*）**模块（四个线性投影：$W_Q, W_K, W_V, W_O$）和一个 ***MLP***（多层感知机）前馈模块（$W_1, W_2$，或带有 $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ 的门控 ***SwiGLU***）。***GeLU*** 和 ***SiLU*** 是逐元素非线性激活函数；***RMSNorm***（均方根归一化）对激活向量做归一化；**残差连接（*residual connection*）**将模块的输入直接加到输出上（$X + Y$）。
* ***MHA*、*GQA*、*MQA*、*FlashAttention* 与 *PagedAttention*：** 在**多头注意力（*Multi-Head Attention*, *MHA*）**中，每个查询头（$H$）都拥有自己独立的 *Key*/*Value* 头（$H_{\text{kv}} = H$）。**分组查询注意力（*Grouped-Query Attention*, *GQA*）**在多个查询头组之间共享更少的 *KV* 头（$H_{\text{kv}} < H$）以节省 *KV cache* 显存；**多查询注意力（*Multi-Query Attention*, *MQA*）**则使用 $H_{\text{kv}} = 1$。***FlashAttention*** 和 ***PagedAttention*** 是高速、基于显存分块（*memory-tiled*）的 GPU 注意力 *kernel*。
* ***Prefill*、*Decode*、*Continuous Batching*、*Chunked Prefill*、*TTFT* 与 *ITL*：** ***Prefill*** 并行处理提示词（***TTFT*** = 首字延迟，*Time-To-First-Token*）；***Decode*** 顺序生成 *token*（***ITL*** = *token* 间延迟，*Inter-Token Latency*）。***continuous batching*** 动态地将已完成的请求从正在运行的 *batch* 中换出；***chunked prefill*** 将长提示词切分为固定大小的块，以免 *prefill* 阻塞 *decode*。
* ***NCCL* 与集合通信原语（`AllReduce`、`ReduceScatter`、`AllGather`、`Send/Recv`）：** ***NCCL***（*NVIDIA Collective Communications Library*）负责协调跨 ***ranks***（单个 GPU 编号 $0 \dots P-1$）的多 GPU 通信。`AllReduce(SUM)` 对所有 GPU 上的张量求和并将完整总和返回给每张 GPU；`ReduceScatter(SUM)` 求和并切分结果，使每张 GPU 仅保留唯一的一份 $1/P$ 切片；`AllGather` 将各 GPU 的 $1/P$ 切片重新拼接为完整张量并分发给每张 GPU；`Send/Recv` 在两张特定 GPU 之间执行点对点（***P2P***）传输。
* **互联架构（*NVLink*、*NVSwitch*、*PCIe*、*InfiniBand*、*RoCEv2*）：** ***NVLink*** 和 ***NVSwitch*** 是单台服务器节点内部超高速、低延迟的 GPU 间互联结构。***PCIe*** 是标准主板总线（对于高频 GPU 同步而言慢得多）。***InfiniBand*** 和 ***RoCEv2***（基于融合以太网的 *RDMA*）是连接*不同*服务器节点的高速网络架构。
* **张量并行（*Tensor Parallelism*, *TP*，*Megatron-LM* 列并行与行并行）：** 一种**层内并行（*intra-layer parallelism*）**，将每一层*内部*的单个权重矩阵切分到 $P$ 张 GPU 上。**列并行（*Column-Parallel*）**沿输出列方向垂直切分矩阵；**行并行（*Row-Parallel*）**沿输入行方向水平切分紧随其后的矩阵，从而可以用单次 `AllReduce` 汇总局部结果，同时降低每张 GPU 的 *VRAM* 占用与单请求 *ITL*。
* **序列并行（*Sequence Parallelism*, *SP*）：** *TP* 的一种扩展，通过将 `AllReduce` 拆解为 `ReduceScatter` + 本地归一化 + `AllGather`，在 `RMSNorm` 和残差相加步骤期间沿序列长度 $S$ 对重复的激活值进行分片，在不增加任何通信字节数的前提下将激活显存降低 $P$ 倍。
* **流水线并行（*Pipeline Parallelism*, *PP*）、阶段（$p$）、微批次（$m$）与流水线气泡（*Pipeline Bubble*）：** 一种**层间并行（*inter-layer parallelism*）**，将连续的网络层组分配给 $p$ 个 GPU **阶段（*stages*）**，并通过 *P2P* `Send/Recv` 向后传递隐藏状态。将一个 *batch* 拆分为 $m$ 个 **微批次（*micro-batches*）**可以让各阶段重叠工作，而在流水线填充与排空期间出现的空闲等待槽位则构成了 ***pipeline bubble***（$\frac{p-1}{m+p-1}$）。
* ***GPipe*、*1F1B* 与交错 *1F1B*（虚拟阶段 *Virtual Stages*）：** ***GPipe*** 先执行完全部 $m$ 个前向传播（$F$），再开始任何反向传播（$B$），训练时需占用 $O(m)$ 的激活显存。***1F1B***（*One-Forward-One-Backward*）在稳态下交替执行 $F$ 与 $B$，将激活显存降至 $O(p)$。**交错 *1F1B*** 为每张 GPU 分配 $v$ 个非连续的层块（**虚拟阶段**），以增加 $v$ 倍 *P2P* 传输为代价将 *bubble* 缩小 $v$ 倍。

---

## 1. 为何单 GPU *Serving* 会撞上硬性极限

一个 *BF16*（$2\text{ bytes/param}$）的 70B 稠密参数模型仅静态权重就需要 $70 \times 10^9 \times 2 = 140\text{ GB}$（尚未计入 *KV cache* 或激活值），已经超出了 $80\text{ GB}$ H100 的容量；而 *BF16* 的 405B 模型更是需要 $810\text{ GB}$（$11+$ 块 H100）。即便某个模型能*装进*单张 GPU（例如 *FP8* 的 70B 占 $70\text{ GB}$，可放入 $80\text{ GB}$ H100），单卡 $3.35\text{ TB/s}$ 的 *HBM* 带宽也将每 *token* 的理论最低 *decode* 延迟死死限制在 $\frac{70\text{ GB}}{3.35\text{ TB/s}} \approx 20.9\text{ ms}$（仅计算从 *HBM* 读取权重的时间）。因此，将模型切分到多张 GPU 上可以解决两个截然不同的问题：**总 *VRAM* 容量**与**聚合 *HBM* 带宽**。

将 *Transformer* 切分到 $P$ 张 GPU 上，需要决定沿着*哪个维度*进行划分：
* **层内并行（*Tensor Parallelism*, *TP*）：** 将每一层*内部*的各个权重矩阵切分到 $P$ 张 GPU 上，并在层边界通过高速集合通信（`AllReduce`）聚合局部结果。**同时降低每张 GPU 的 *VRAM* 占用和单请求延迟（*ITL*）**。
* **层间并行（*Pipeline Parallelism*, *PP*）：** 将连续的 *Transformer* 层组分配给不同的 GPU，在阶段之间点对点传递激活值。**提高集群总吞吐量与总 *VRAM* 容量**，但**不会降低单请求延迟**。

---

## 2. 张量并行（*Megatron-LM* 风格）

### 2.1 列并行紧接行并行的线性层

如果天真地将单次矩阵乘法 $Y = XW$ 切分到 $P$ 张 GPU 上，那么在*每一个*线性层之后都需要执行一次 `AllReduce` 或 `AllGather`。在一个标准 *Transformer* 层（注意力中有 4 个线性层 + *MLP*/*SwiGLU* 中有 2 或 3 个线性层）中，这种朴素切分每层需要 **4 到 7 次集合通信**！

***Megatron-LM* *Tensor Parallelism***（Shoeybi 等，2019）将**列并行线性层（*Column-Parallel Linear*）**直接与**行并行线性层（*Row-Parallel Linear*）**配对，使中间激活值无需通信即可保持跨 GPU 分片状态，从而将同步次数锐减至**每个 *Transformer* 层仅需 2 次 `AllReduce` 调用**（注意力后 1 次，*MLP* 后 1 次）。

#### *MLP* 模块的数学证明
考虑 PyTorch 中的标准两层 *MLP*（或门控 *SwiGLU MLP*）：输入张量 `X` 形状为 `[S, d]`（在全部 $P$ 张 GPU 上完全相同地复制），第一层线性权重 `W_1` 形状为 `[d, d_ff]`，逐元素非线性函数 $\sigma(\cdot)$（`F.gelu` 或 `F.silu`），以及第二层线性权重 `W_2` 形状为 `[d_ff, d]`：

1. **$W_1$ 的列并行切分：** 沿*列*（输出维度 $d_{\text{ff}}$，即 `torch.chunk(W_1, P, dim=1)`）将 $W_1$ 切分为 $P$ 个分片：
   $$W_1 = \big[\, W_1^{(0)} \;\big|\; W_1^{(1)} \;\big|\; \dots \;\big|\; W_1^{(P-1)} \,\big], \qquad W_1^{(r)} \in \mathbb{R}^{d \times (d_{\text{ff}}/P)}$$
   每个 GPU *rank* $r$ 使用复制的输入 $X$ 独立计算自己的局部分片：
   $$Z^{(r)} = \sigma\!\left(X W_1^{(r)}\right) \in \mathbb{R}^{S \times (d_{\text{ff}}/P)}$$
   由于 $\sigma(\cdot)$ 是**严格逐元素（*element-wise*）**操作，将其应用于拼接后的大张量与分别应用于每个分片完全等价：$\sigma([A_0 \mid A_1]) = [\sigma(A_0) \mid \sigma(A_1)]$。因此，$W_1$ 与 $W_2$ 之间**需要零通信**！（对于 *SwiGLU*，$W_{\text{gate}}$ 与 $W_{\text{up}}$ 均沿 $d_{\text{ff}}$ 做列并行切分，随后的逐元素乘积 `F.silu(X @ W_gate_r) * (X @ W_up_r)` 同样需要零通信。）

2. **$W_2$ 的行并行切分：** 沿*行*（输入维度 $d_{\text{ff}}$）切分 $W_2$，以匹配 $Z$ 的列分片：
   $$W_2 = \begin{bmatrix} W_2^{(0)} \\ W_2^{(1)} \\ \vdots \\ W_2^{(P-1)} \end{bmatrix}, \qquad W_2^{(r)} \in \mathbb{R}^{(d_{\text{ff}}/P) \times d}$$
   每个 GPU *rank* $r$ 计算出一个完整形状为 $[S, d]$ 的局部输出矩阵：
   $$Y^{(r)} = Z^{(r)} W_2^{(r)} \in \mathbb{R}^{S \times d}$$

3. **通过单次 `AllReduce` 精确求和：** 由分块矩阵乘法性质可得：
   $$Y = Z W_2 = \big[\, Z^{(0)} \;\big|\; \dots \;\big|\; Z^{(P-1)} \,\big] \begin{bmatrix} W_2^{(0)} \\ \vdots \\ W_2^{(P-1)} \end{bmatrix} = \sum_{r=0}^{P-1} Z^{(r)} W_2^{(r)} = \sum_{r=0}^{P-1} Y^{(r)}$$
   跨 $P$ 张 GPU 的单次 `AllReduce(SUM)` 对 $Y^{(r)}$ 求和，并将精确的完整张量 $Y \in \mathbb{R}^{S \times d}$ 返回给每个 *rank*（在加上残差连接 $X + Y$ 之前；注意：如果 $W_2$ 存在偏置项，偏置必须在 `AllReduce` *之后*添加，或仅在 *rank 0* 上添加，以免被乘以 $P$ 倍）。

### 2.2 多头与分组查询注意力（*MHA* / *GQA*）切分

自注意力在**注意力头（*attention heads*）**维度上具有天然的列并行性：
* **列并行 Q、K、V 投影：** 按注意力头切分 $W_Q, W_K, W_V$，使得 *rank* $r$ 持有 $H / P$ 个查询头与 $H_{\text{kv}} / P$ 个 *KV* 头。
* **零通信注意力计算：** 由于每个注意力头 $\text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_h}}\right) V_h$ 的计算与其他头完全独立，每张 GPU 都在本地**针对自己的 $H/P$ 个头独立运行 *FlashAttention*/*PagedAttention***，且仅存储 $1/P$ 的 *KV cache*！
* **行并行输出投影 $W_O$：** 沿行（对应拼接后的各个头）切分 $W_O$，使 *rank* $r$ 计算 $Y_{\text{attn}}^{(r)} = \text{Concat}(O_{\text{local}}) W_O^{(r)}$，随后执行 **1 次 `AllReduce(SUM)`**。

#### 关键边界情况：当 $H_{\text{kv}} < \text{TP}$ 时的 *GQA* / *MQA*
在现代 LLM 中（例如 Llama-3-70B 有 $H_Q = 64$ 个查询头和 $H_{\text{kv}} = 8$ 个 *KV* 头；Mistral-7B 有 $H_{\text{kv}} = 8$）：
* 若 $\text{TP} = 8$，每张 GPU 恰好分得 $64 / 8 = 8$ 个查询头和 $8 / 8 = 1$ 个 *KV* 头——整除无余数。
* 若 $\text{TP} = 16$（或 $H_{\text{kv}} = 4$ 的模型运行在 $\text{TP} = 8$ 上），则 $H_{\text{kv}} < \text{TP}$。你**无法**在不做跨 GPU *softmax* 归约的情况下切分单个 *KV* 头的 $d_{\text{head}}$ 维度。相反，推理引擎必须将每个 *KV* 头**复制**到 $\text{TP} / H_{\text{kv}}$ 张 GPU 上（从而在超出 $H_{\text{kv}}$ 张 GPU 后失去 *KV cache* 显存节省收益），或者改用上下文并行 / 流水线并行。

### 2.3 序列并行（*Sequence-Parallel*, *SP*）*LayerNorm* / *RMSNorm*

在标准的 *Megatron-LM* *TP* 中，`AllReduce` 的输入/输出（形状 $[B, S, d]$）以及紧随其后的 `RMSNorm` + 残差相加在全部 $P$ 张 GPU 上是**完全重复存储的**。在长上下文 *prefill*（例如 $S = 128{,}000$）期间，重复存储激活值会浪费 $P$ 倍的激活显存，并在所有 GPU 上重复计算 `RMSNorm`。

***Megatron* *Sequence Parallelism***（Korthikanti 等，2023）在不增加通信字节数的前提下消除了这种冗余：
* 将 `AllReduce(SUM)`（开销为 $2\frac{P-1}{P} M$ 字节）拆解为它的两个组成半部：
  1. 在行并行线性层（$W_O$ 或 $W_2$）末尾执行 **`ReduceScatter(SUM)`**，对局部结果求和并**沿序列维度 $S$ 散射**，使每个 *rank* $r$ 仅收到形状为 $[B, S/P, d]$ 的切片（开销：$\frac{P-1}{P} M$ 字节）。
  2. 在每个 *rank* 各自的 $[B, S/P, d]$ 分片上执行**本地残差相加 + `RMSNorm` / *Dropout***（激活显存减少 $P$ 倍，归一化 *FLOPs* 减少 $P$ 倍）。
  3. 在下一个列并行线性层（$W_{QKV}$ 或 $W_1$）之前立即执行 **`AllGather`**，重建完整的 $[B, S, d]$ 输入（开销：$\frac{P-1}{P} M$ 字节）。

总通信量与 `AllReduce` **在数学上完全相同**（$1\times$ `ReduceScatter` + $1\times$ `AllGather` = $2\frac{P-1}{P}M$），而非 *TP* 区域的激活显存则下降了 $P$ 倍。

### 2.4 为何 *TP* 能加速单请求延迟

由于每个 *rank* 仅从自己的 *HBM* 并行加载 $1/P$ 的权重（$W_{\text{total}} / P$ 字节）并读取 $1/P$ 的 *KV cache*，理想情况下的 *decode* 计算 + *HBM* 读取耗时下降为原来的 $1/P$：
$$T_{\text{TP}}(P) = \frac{T_{\text{single}}}{P} + 2 L \cdot T_{\text{AllReduce}}\!\left(\text{bytes} = 2 \cdot B \cdot S_{\text{step}} \cdot d\right)$$
对于 Llama-3-70B（$L = 80$ 层），每生成 1 个 *token* 就要经历 $2 \times 80 = 160$ 次 `AllReduce` 同步屏障！由于每次 *decode* `AllReduce` 传输的数据负载极小（在 $B=1, d=8192$ 时仅 $B \cdot d \cdot 2\text{ bytes} \approx 16\text{ KB}$），**通信严格处于延迟受限（*latency-bound*）状态**。因此，*TP* **仅在超低延迟的节点内 *NVLink*/*NVSwitch* 上才能高效扩展**（每次 `AllReduce` 约 $1\text{--}5\,\mu\text{s}$，160 次累计约 $0.2\text{--}0.8\text{ ms}$），而在 *PCIe* 或跨节点 *InfiniBand* 上则会性能崩溃（见专题 5）。

---

## 3. 流水线并行（*Pipeline Parallelism*, *PP*）

### 3.1 按层划分与流水线气泡（*Pipeline Bubble*）

**流水线并行**将 $L$ 个 *Transformer* 层按顺序切分为 $p$ 个阶段——就像在 PyTorch 中把一个 80 层的 `nn.Sequential` 模块拆开，把第 `0..19` 层放到 `cuda:0`，`20..39` 层放到 `cuda:1`，`40..59` 层放到 `cuda:2`，`60..79` 层放到 `cuda:3`。

与层内 `AllReduce` 屏障不同，阶段 $s$ 仅通过点对点 `NCCL Send/Recv` 将**隐藏状态张量** $H \in \mathbb{R}^{B \times S_{\text{step}} \times d}$ 发送给阶段 $s+1$（每次前向传播总计 $p - 1$ 跳）。用 PyTorch 的话说，如果 80 层模型切分到 4 张 GPU 上，GPU 0 运行 `layers[0:20](x)` 并把输出张量 `h` 发送给 GPU 1，GPU 1 运行 `layers[20:40](h)`，以此类推。阶段 $s$ 一旦交出 $H$，就可以立刻开始计算下一个微批次，而无需等待下游阶段。

* **朴素执行（无微批次）：** 如果单个 *batch* 依次穿过 GPU 0 $\to$ 1 $\to$ 2 $\to$ 3，任一时刻只有 1 张 GPU 在工作！当 GPU 1 计算第 20–39 层时，GPU 0、2、3 完全空闲。硬件利用率仅为 $\frac{1}{p}$（4 张 GPU 上只有 $25\%$），***pipeline bubble***（空闲占比）高达 $\frac{p - 1}{p} = 75\%$。
* **微批次化（$m$ 个 *micro-batches*）：** 将全局 *batch* $B$ 拆分为 $m$ 个更小的、大小为 $B / m$ 的微批次（例如 `torch.chunk(batch, m, dim=0)`）。GPU 0 一旦完成微批次 1，就把激活值传给 GPU 1 并立刻开始处理微批次 2，从而在稳态下让所有阶段同时保持忙碌。

### 3.2 *GPipe* vs. *1F1B*（以及交错 *1F1B*）调度策略

虽然**纯推理**只执行前向传播（微批次连续流经各个阶段而没有反向传播，不过 *prefill* 块与 *decode* 批次之间的差异仍会造成阶段不均衡气泡），但**流水线并行调度**是在训练与混合前/反向工作负载下形式化的（并决定了推理引擎分析气泡开销的方式）：

1. ***GPipe* 调度（全前向，全反向）：**
   * 阶段 0 在任何反向传播开始之前，先运行完所有 $m$ 个微批次的前向传播（$F_1, F_2, \dots, F_m$），然后再运行全部 $m$ 个反向传播（$B_m, \dots, B_1$）。
   * **气泡比例（*Bubble Fraction*）：** 每轮中有 $m$ 个时间槽用于有效的前向工作（训练时为 $2m$ 个前向+反向槽），另有 $p - 1$ 个空闲槽用于填充/排空流水线：
     $$\text{Bubble Fraction} = \frac{p - 1}{m + p - 1}$$
   * **显存缺陷：** 在训练中，每个阶段必须同时保留*所有 $m$ 个在途（*in-flight*）微批次*的激活值（$O(m)$ 激活显存）。

2. ***1F1B*（*One-Forward-One-Backward*）调度：**
   * 包含三个阶段：**预热（*Warmup*）**（阶段 $s$ 运行 $p - 1 - s$ 个前向微批次）、**稳态（*Steady State*）**（每个阶段严格交替执行 $1$ 次前向传播和 $1$ 次反向传播）以及**冷却（*Cooldown*）**（排空剩余的反向传播）。
   * **相同的气泡比例：** 依然是 $\frac{p - 1}{m + p - 1}$（当 $T_F \approx T_B$ 时，每个方向共需 $m + p - 1$ 个时间槽），**但是**需要同时保存激活值的最大在途微批次数从 $m$ 骤降至 **$p$**（$O(p)$ 显存而非 $O(m)$，从而允许使用更大的 $m$ 来压缩气泡！）。

3. **交错 *1F1B*（虚拟阶段 *Virtual Stages*）：**
   * 为每张 GPU 分配 $v$ 个非连续的、各包含 $L / (p \cdot v)$ 层的层块（例如 GPU 0 持有第 $\{0\text{--}9, 40\text{--}49\}$ 层，而非 $\{0\text{--}19\}$ 层）。
   * 将流水线气泡缩小 $v$ 倍：$\text{Bubble} \approx \frac{p - 1}{v \cdot m + p - 1}$，代价是阶段间 *P2P* 激活传输次数增加 $v$ 倍。

### 3.3 推理专属气泡分析及为何 *PP* 无法降低单请求延迟

在**纯推理**（仅前向的 *continuous batching*）中，没有反向传播——那么为什么仍然会出现流水线气泡？
1. ***Batch* / *Continuous-Batching* 排空与 *Prefill-Decode* 偏斜：** 如果微批次 1 是一个繁重的 $4096$-*token* *Prefill*（每阶段耗时 $20\text{ ms}$），而微批次 2 是一个轻量的 $B=32$ *Decode* 步（每阶段耗时 $2\text{ ms}$），下游每个阶段都将在重型 *prefill* 微批次后面空等停滞 $18\text{ ms}$！（*Chunked prefill* 通过让每个微批次的 *token* 数量大致相等来缓解此问题。）
2. **低并发（$m < p$）：** 当只有 $1$ 个请求（或 $1$ 个 *batch*）处于活跃状态时（$m = 1$），气泡比例为 $\frac{p - 1}{1 + p - 1} = \frac{p - 1}{p}$。

最关键的是，**流水线并行永远不会降低单请求延迟（*TTFT* 或 *ITL*）**：
* 无论这些层分布在多少张 GPU 上，单个 *token* 都必须**依次顺序穿过每一层**（$0 \to 1 \to \dots \to L-1$）。
* *PP* 下的单请求总延迟为：
  $$T_{\text{PP}}(B=1) = \sum_{s=0}^{p-1} T_{\text{stage}, s} + (p - 1) \cdot T_{\text{P2P\_hop}} \ge T_{\text{single\_GPU}}$$
  由于存在 $(p - 1)$ 次 GPU 间激活跳跃，它的单请求延迟总是比在（假设显存足够的）单张 GPU 上运行*略慢*。
* **为何在推理中使用 *PP*？** (1) 为了把超出单节点 *NVLink* 显存容量的模型扩展到**多台节点**上（跨越较慢的 *InfiniBand*/*Ethernet*）——在这种网络上，*TP* 每 *token* 160 次 `AllReduce` 会彻底摧毁延迟，而 *PP* 每 *token* 仅需发送 $p - 1$ 个微小的 *P2P* 张量！(2) 为了以极小的通信带宽代价扩展**系统总吞吐量**（跨越 $m \ge 4p$ 个并发微批次的 tokens/sec）。

---

## 4. 架构与执行流程图

### 4.1 *Megatron-LM* 列/行 *Tensor Parallelism* + *Sequence Parallelism*

```mermaid
flowchart LR
    Input["输入激活 X [B, S, d] (完全复制或 SP 分片)"] --> AG1["沿 S 维度执行 AllGather (若启用 Sequence Parallel)"]
    AG1 --> Fork["广播 / 复制输入 X [B, S, d]"]

    Fork --> GPU0_Col["GPU 0: 列并行 W_1^(0) [d, d_ff/P] -> SiLU"]
    Fork --> GPU1_Col["GPU 1: 列并行 W_1^(1) [d, d_ff/P] -> SiLU"]

    GPU0_Col -->|"Z^(0) [B, S, d_ff/P] (无通信)"| GPU0_Row["GPU 0: 行并行 W_2^(0) [d_ff/P, d]"]
    GPU1_Col -->|"Z^(1) [B, S, d_ff/P] (无通信)"| GPU1_Row["GPU 1: 行并行 W_2^(1) [d_ff/P, d]"]

    GPU0_Row -->|"局部和 Y^(0) [B, S, d]"| Sync["AllReduce(SUM) [标准 TP] 或 ReduceScatter(SUM) [Sequence Parallel]"]
    GPU1_Row -->|"局部和 Y^(1) [B, S, d]"| Sync

    Sync --> Out["精确总和 Y = Y^(0) + Y^(1) -> 残差相加 + RMSNorm"]
```

### 4.2 *1F1B* 流水线并行（4 GPUs）vs. 层内 *TP* 同步

```mermaid
sequenceDiagram
    participant G0 as "Stage 0 (Layers 0..19)"
    participant G1 as "Stage 1 (Layers 20..39)"
    participant G2 as "Stage 2 (Layers 40..59)"
    participant G3 as "Stage 3 (Layers 60..79)"

    Note over G0,G3: 对比部分 A - 1F1B 流水线调度 (层间 P2P, m=4 微批次)
    G0->>G1: 发送 F(mb1) 激活值
    par Warmup 重叠
        G0->>G0: 计算 F(mb2)
        G1->>G2: 计算 F(mb1) 并发送至 Stage 2
    end
    par Steady State 重叠
        G0->>G1: 发送 F(mb3)
        G1->>G2: 发送 F(mb2)
        G2->>G3: 发送 F(mb1)
    end
    Note over G3: Stage 3 完成 F(mb1)，在训练中启动 B(mb1) 或在推理中输出 token 1
    G3->>G2: 发送 B(mb1) 梯度 (1F1B 稳态交替执行 F 与 B)
    Note over G0,G3: Bubble = (p - 1) / (m + p - 1) = 3 / 7

    Note over G0,G3: 对比部分 B - 每个 TP 层内部 (层内 AllReduce)
    G0->>G1: TP Rank 0..3: 并行列/行 Attention -> AllReduce(SUM) #1
    G1->>G2: 在 RMSNorm 前所有 TP ranks 屏障等待
    G2->>G3: 并行列/行 MLP -> AllReduce(SUM) #2
    Note over G0,G3: L=80 层时每 token 产生 160 次 AllReduce 屏障
```

---

## 5. *TP* vs. *PP* 对比矩阵

| 属性 | 张量并行（*Tensor Parallelism*, *TP*） | 流水线并行（*Pipeline Parallelism*, *PP*） |
| :--- | :--- | :--- |
| **切分轴向** | 每层*内部*的权重矩阵行/列与注意力头 | 跨阶段的连续*完整网络层*分组 |
| ***KV Cache* 分片** | 每张 GPU 占 $1/P$（直到 $P > H_{\text{kv}}$） | 每张 GPU 占 $1/p$ 的层（始终精确） |
| **集合通信原语** | `AllReduce`（若启用 *SP* 则为 `ReduceScatter` + `AllGather`） | 相邻阶段间的点对点 `Send` / `Recv` |
| **每 *Token* 同步次数（$L=80$）** | $2L = 160$ 次阻塞式集合通信屏障 | $p - 1$ 次顺序阶段跳跃（例如 $p=4$ 时为 $3$ 次） |
| **单请求延迟（*ITL*）** | **改善**（约 $1/P$ 的计算/*HBM* 耗时） | **略微恶化**（增加 $p-1$ 次 *P2P* 跳跃；零加速） |
| **吞吐量扩展性** | 在较小 $P$ 时高，受限于 `AllReduce` 开销 | 当 $m \gg p$ 时高（可摊销流水线气泡） |
| **所需互联硬件** | ***NVLink* / *NVSwitch***（超低延迟、高带宽） | 可容忍跨节点 ***InfiniBand* / *RoCEv2*** |

---

[上一篇：Drafting 架构](./02-drafting-architectures.md) | [关卡 7 目录](./README.md) | [下一篇：专用并行策略（EP 与 SP）](./04-specialized-parallelism-ep-and-sp.md)
