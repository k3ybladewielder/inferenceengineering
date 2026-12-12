# 04. 专用并行策略：*Expert Parallelism*（*EP*）与 *Sequence Parallelism*（*SP*）

[上一篇：层内与层间并行](./03-intra-and-inter-layer-parallelism.md) | [关卡 7 目录](./README.md) | [下一篇：集合通信（NCCL）](./05-collective-communication-nccl.md)

稀疏多专家模型和百万 *token* 级提示词会击穿标准的层切分策略——要么把矩阵运算硬件浪费在极细小的切片上，要么让单条序列撑爆显存。本指南解释现代推理引擎如何在不牺牲数学精度、不打满网络链路的前提下，将 *experts* 分布到多张 GPU 上并切分超长提示词。

---

## 核心概念与术语

下文按依赖顺序定义了本文使用的全部模型架构、通信原语与并行概念：

* **注意力头（$H, H_{\text{kv}}, d_h$）、*GQA*、*Causal Attention* 与 *KV Cache*：** 自注意力将 *token* 投影为跨 $H$ 个查询头与 $H_{\text{kv}}$ 个维度为 $d_h$ 的 *KV* 头的 *Queries*（$Q$）、*Keys*（$K$）与 *Values*（$V$）（***GQA***，分组查询注意力，在多个查询组间共享更少的 *KV* 头）。在 ***causal attention*** 下，*token* $i$ 只能关注 $\le i$ 的 *token*。***KV cache*** 将历史 $K, V$ 向量保存在 ***HBM***（GPU 显存）中。
* ***FFN* / *MLP*、*Tensor Cores*、*GEMM*、*Grouped GEMM* 与 *Arithmetic Intensity*：** ***FFN* / *MLP*** 是每个 *Transformer* 层中的前馈模块。***Tensor Cores*** 执行矩阵-矩阵乘法（***GEMM***），以 ***FLOPs*** 衡量；***arithmetic intensity*** 是从内存每读取 1 字节所执行的 *FLOPs* 数。***Grouped GEMM***（例如 `torch._grouped_mm`、CUTLASS）在单个 GPU *kernel* 中同时执行许多不同尺寸的矩阵乘法。
* ***BF16*、*FP8*、量化（*Quantization*）与 *Per-Group Scales*：** ***BF16***（每元素 2 字节）和 ***FP8***（每元素 1 字节）是紧凑浮点格式。**量化**利用 ***per-group scales*** 将 *BF16* 激活值转换为 *FP8*，使网络与显存流量减半。
* **混合专家模型（*Mixture-of-Experts*, *MoE*）、路由/共享专家（*Routed/Shared Experts*）、路由器（$W_{\text{gate}}$）与 *Top-$k$* 路由：** ***MoE*** 层用一个包含 $E$ 个小型 **路由专家（*routed experts*）**（外加可选的始终激活的 **共享专家 *shared experts***）的集合取代单个大型 *FFN*。一个学到的 **路由器（*router*）**计算门控分数 $\text{softmax}(X W_{\text{gate}})$，仅将每个 *token* 路由给它的 ***top-$k$* 个专家**，从而在总参数量极其庞大的情况下保持极低的单 *token* 激活 *FLOPs*。
* **数据并行（*Data Parallelism*, *DP*）、张量并行（*TP*）与流水线并行（*PP*）：** ***DP*** 将独立的用户请求分配给每张 GPU（零共享 *KV cache*）；***TP*** 通过 `AllReduce` 跨 GPU 切分层内权重矩阵；***PP*** 将不同层分配给不同 GPU。
* **多头潜在注意力（*Multi-Head Latent Attention*, *MLA*）：** 一种注意力设计（如 DeepSeek-V2/V3），将每个 *token* 的 *Keys* 和 *Values* 压缩进单个低秩潜在向量（$d_c = 512$），而非存储独立的 *KV* 头。
* **集合通信（`AllReduce`、`AllGather`、`AllToAll`、`AllToAllv`、*P2P* `Send/Recv`）与 *NVSHMEM*：** `AllGather` 收集来自所有 GPU 的分片；`AllToAll` 执行个性化全交换，每张 GPU 向每个对等端发送不同数据块（`AllToAllv` 支持变长数据块）；**异步 *P2P* `Send/Recv`** 在后台流中于两张特定 GPU 间传输缓冲区。***NVSHMEM*** 支持 GPU 发起的直接内存传输（例如 DeepEP *kernels*）。
* **互联架构（*NVLink*、*NVSwitch*、*PCIe*、*InfiniBand NDR*、*Fat-Tree*、*RDMA*、对分带宽 *Bisection Bandwidth*）：** ***NVLink* / *NVSwitch*** 连接单台服务器节点内的 GPU；***PCIe*** 是较慢的主板总线；***InfiniBand (IB) NDR*** 通过 ***RDMA***（远程直接内存访问）交换机连接不同节点（通常采用 ***Fat-Tree*** 拓扑）。**对分带宽（*bisection bandwidth*）**是将网络一分为二的任意最窄切面上的总带宽。
* **专家并行（*Expert Parallelism*, *EP*）、*Dispatch*/*Combine*、容量因子（*Capacity Factor*）、掉队者（*Stragglers*）与双微批重叠（*Dual-Batch Overlap*）：** ***EP*** 在 $N_{\text{EP}}$ 张 GPU 上各放置 $E / N_{\text{EP}}$ 个完整 *expert*，并通过两次 `AllToAll` 集合通信（***Dispatch*** 与 ***Combine***）路由 *token*。**路由偏斜（*routing skew*）**（热门 *expert*）会产生 ***stragglers***，令同伴在 *Combine* 屏障处停滞等待。**容量因子（*Capacity Factor*, $C$）**通过丢弃多余 *token* 来限制每个 *expert* 处理的 *token* 上限，而 **无丢弃推理（*dropless inference*）**使用 `AllToAllv` 处理 100% 的 *token*。***Dual-batch overlap*** 将一个 *batch* 拆分为两个微批次，使一个微批次进行计算时另一个微批次同步进行通信。
* **上下文 / 序列并行（*Context / Sequence Parallelism*, *CP* / *SP*）、*Prefill* 与 *Chunked Prefill*：** 在 ***Prefill***（或 ***Chunked Prefill***）期间，将长输入序列（$S$）跨 $P$ 张 GPU 切分为长度为 $S/P$ 的块，使激活值与 *KV cache* 能够装入 *HBM*。
* ***DeepSpeed-Ulysses*：** 一种 *SP* 算法，利用 `AllToAll` 将张量从*序列分片*（$[B, S/P, H, d_h]$）转置为*头分片*（$[B, S, H/P, d_h]$），运行标准的本地 ***FlashAttention***，然后再转置回来——除非复制 *KV* 头，否则其扩展上限为 $P \le H_{\text{kv}}$。
* ***Ring Attention*、*Online Softmax*、双缓冲（*Double Buffering*）、*Zig-Zag* 切分与 *USP*：** ***Ring Attention*** 将查询块 $Q^{(r)}$ 固定在本地，通过与计算重叠的异步 *P2P* `Send/Recv` 将 $(K, V)$ 块沿 GPU 环轮转写入**双缓冲区（*double buffer*）**（两个交替使用的缓冲区，使传输与计算互不冲突）。***Online Softmax*** 利用运行时逐行最大值（$m_r$）和对数和指数（$l_r$）重缩放，增量合并本地注意力分块。***Zig-Zag* 切分**为每张 GPU 配对首尾块 $(C_r, C_{2P-1-r})$ 以均衡因果注意力 *FLOPs*。***USP***（*Unified Sequence Parallelism*）将节点内的 *Ulysses* 与跨节点的 *Ring Attention* 结合起来。

---

## 1. 面向混合专家模型（*MoE*）的 *Expert Parallelism*（*EP*）

### 1.1 为何标准 *Tensor Parallelism* 在前沿 *MoE* 模型上失效

现代前沿 *MoE* 模型（如 Mixtral-8x22B、拥有 256 个路由 *experts* + 1 个共享 *expert* 的 DeepSeek-V3 671B、Qwen3-MoE）每个 *token* 仅激活 $E$ 个 *experts* 中的 $k$ 个（例如 $E = 256$ 中激活 $k = 8$）。虽然**总参数量**极其庞大（需要多 GPU 甚至多节点 *VRAM*），但**每 *token* 激活 *FLOPs*** 却很小。

如果对 *MoE* 层直接套用纯 **张量并行（$\text{TP} = 8$ 或 $16$）**：
1. 每个 *expert* 的 *FFN* 中间维度 $d_{\text{expert}}$ 本身就很小（例如 DeepSeek-V3 中 $d_{\text{expert}} = 2048$，而稠密 70B 模型为 $18{,}432$）。将 $2048$ 切分到 $16$ 张 GPU 上会留下微小的 $[B_{\text{tok}}, 128]$ 矩阵——造成**灾难性的低 *GEMM* 效率**和 *Tensor Core* 算力浪费。
2. 更糟的是，在 *batch size* 为 $B$ 的 *decode* 阶段，每张 GPU 仍要在每层执行 $2 \times L$ 次 `AllReduce` 屏障，同时还要读取*多个*稀疏激活 *experts* 的权重。

***Expert Parallelism*（*EP*）** 通过将 $E$ 个 *experts* **分布到 $N_{\text{EP}}$ 张 GPU 上**，同时不在 $d_{\text{expert}}$ 维度上切分单个 *expert* 的权重矩阵，从而解决了这一问题：
* 每个 GPU *rank* $r \in \{0, \dots, N_{\text{EP}}-1\}$ 持有 $E / N_{\text{EP}}$ 个完整的 *experts*（例如当 $E = 256, N_{\text{EP}} = 64$ 时，每张 GPU 持有 $4$ 个完整 *experts*）。
* 与其让 *token* 停在原地而把每个 *expert* 的权重拆碎（产生微小低效的矩阵切片），不如让 ***token* 动态跨越网络前往持有其选中 *experts* 的 GPU**，在本地执行完整宽度的矩阵乘法，然后通过每 *MoE* 层两次 `AllToAll` 集合通信返回。

### 1.2 *Token* *Dispatch* 与 *Combine* 生命周期（`AllToAll`）

考虑每个 *DP*/注意力 *rank* 上的一批共 $T$ 个 *token*（隐藏维度为 $d$，*top-$k$* 路由）：

1. **本地门控与路由元数据：** 每张 GPU 计算路由器 *logits* $g = \text{softmax}(X W_{\text{gate}})$，并为每个本地 *token* $i \in \{1, \dots, T\}$ 选出 *top-$k$* *experts* $(e_{i,1}, \dots, e_{i,k})$ 及其门控权重 $(w_{i,1}, \dots, w_{i,k})$。
2. **元数据交换（`AllGather` 或小型 `AllToAll`）：** 各 *rank* 交换发往每个目标 *rank* 的 *token* 计数 `send_counts[r]`，使每张 GPU 都知道自己将从每个对等端接收多少个变长 *token*（这是 `ncclAllToAllv` / 动态缓冲区分配所必需的，除非采用固定容量填充）。
3. ***Token* 重排与分发（`AllToAll` #1，*Dispatch*）：**
   * 每个 *rank* 按目标 GPU *rank* 将 *token* 连续打包（类似于按 `dest_rank` 对张量排序，使发往每个对等端的切片在内存中连续；若一个 *token* 选中的 *experts* 位于不同 *rank* 上，则最多复制 $k$ 份——或者在分层节点限制路由中按目标节点去重！）。
   * 执行 `AllToAll`（具体为支持变长计数的 `AllToAllv`，类似于带不均匀切分的 `torch.distributed.all_to_all_single`），将 *token* 隐藏状态 $[T \cdot k, d]$ 路由至对应的 $N_{\text{EP}}$ 张 GPU。
4. **本地 *Grouped GEMM*（*Expert* 执行）：**
   * 每张 GPU 从全集群汇总所有被分配到其本地 $E/N_{\text{EP}}$ 个 *experts* 的 *token*，并运行单次 ***Grouped GEMM***（`torch._grouped_mm` / CUTLASS *Grouped GEMM*）——在单次 GPU *kernel launch* 内完成许多不同尺寸 `[n_tokens_e, d] @ [d, d_expert]` 的矩阵乘法，而非在 Python 中循环。
   * 由于来自 $N_{\text{EP}}$ 张不同 GPU 的 *token* 被汇集到了一起，每个 *expert* 每个 *batch* 收到的 *token* 数增加了 $N_{\text{EP}}$ 倍——大幅拉升了 *GEMM* 算术强度！
5. ***Token* 汇总与加权归约（`AllToAll` #2，*Combine*）：**
   * 第二次 `AllToAll` 将计算出的 *expert* 输出送回各自原本发起的 GPU。
   * 每个发起 GPU 将返回的每个 *expert* 输出乘以其对应的门控权重 $w_{i,j}$，并在 $j = 1, \dots, k$ 上求和（再加上任何本地共享 *expert* 的输出）。

#### 每 *MoE* 层的精确通信量
设每张 GPU 有 $T$ 个 *token*，隐藏维度为 $d$，激活 *top-$k$* 个 *experts*，元素字节数为 $b$（例如 *FP8 dispatch* 时 $b = 1$ 字节，*BF16 combine* 时 $b = 2$ 字节）：
* 假设跨 $N_{\text{EP}}$ 个 *rank* 均匀路由，则被分发的 $T \cdot k$ 个激活值中有 $\frac{N_{\text{EP}} - 1}{N_{\text{EP}}}$ 的比例会离开本地 GPU：
  $$V_{\text{dispatch}} = T \cdot k \cdot d \cdot b_{\text{dispatch}} \cdot \frac{N_{\text{EP}} - 1}{N_{\text{EP}}}, \qquad V_{\text{combine}} = T \cdot k \cdot d \cdot b_{\text{combine}} \cdot \frac{N_{\text{EP}} - 1}{N_{\text{EP}}}$$
* **硬件优化（*FP8 Dispatch*）：** 由于激活值无论如何都会在进入第一个 *expert* 线性层前被量化，像 DeepSeek-V3 这样的引擎会以 ***FP8* + *per-group scales***（每元素 $1\text{ byte}$ 而非 $2\text{ bytes}$）来 *dispatch* *token*，直接将 `AllToAll` #1 的网络带宽需求砍掉 **50%**，同时在 *combine* 阶段保持 *BF16* 以保证求和精度。

### 1.3 负载不均衡、*Capacity Factor* 与掉队者（*Stragglers*）

与每张 GPU 执行完全相同 *FLOPs* 的稠密 *TP* 不同，*EP* 饱受**动态路由偏斜（*dynamic routing skew*）**之苦：
* ***Straggler* 问题：** 如果 GPU 3 上的某个热门 *expert*（例如标点/语法专家）在一个 *batch* 中收到了 $40\%$ 的 *token*，而 GPU 7 只收到 $2\%$，那么**其余全部 $N_{\text{EP}} - 1$ 张 GPU 都会在 `AllToAll` #2 *combine* 屏障处停滞**，死等 GPU 3！
* ***Capacity Factor*（丢弃）vs. 无丢弃（`AllToAllv`）：**
  * *固定容量（$C$）：* 将每个 *expert* 的 *token* 上限设为 $C \cdot \frac{T \cdot k}{E}$（$C \in [1.0, 1.5]$）。这保证了确定性的缓冲区大小和固定延迟，**但一旦超出就会丢弃 *token***——在生产中会导致模型精度不可预测地下降。
  * *无丢弃推理（vLLM/SGLang 中的标准方案）：* 使用动态 `AllToAllv`（或类似 DeepEP 的 *NVSHMEM P2P kernels*），在不丢弃任何 *token* 的前提下处理 100% 的路由 *token*。
* **生产环境缓解手段：** (1) **冗余热门 *Expert* 复制：** 通过路由器计数的滚动指数移动平均追踪最热门的 $m$ 个 *experts*，将其复制到多张 GPU 上并在副本间分流；(2) **节点限制路由（*Node-Limited Routing*）：** 在训练时约束 *top-$k$* 路由（例如 DeepSeek-V3 限制每个 *token* 最多路由到 $N_{\text{nodes}}$ 个节点中的 $M = 4$ 个），使 `AllToAll` 流量保持局部化；(3) **共享 *Expert* 重叠：** 当 `AllToAll` #1 正在 *RDMA* 流上传输时，让 GPU 同时运行稠密共享 *experts* 的计算。

### 1.4 混合并行：`DP (Attention) + EP (MoE)` vs. `TP + EP`

在 $G$ 张 GPU 上应当如何组合注意力层与 *MoE* 层？

1. **经典的 `TP + EP`（或注意力用纯 `TP`，*MoE* 用 `EP`）：**
   * 注意力使用 `TP`（比如节点内 $\text{TP} = 8$）使 *KV cache* 切分 $8$ 倍，而 *MoE* 使用 $\text{EP} = 8$（或跨节点 $\text{EP} = 64$）。
   * ***Decode* 期的问题：** 在注意力的 `TP = 8` 下，全部 $8$ 张 GPU 处理*同一批* $B$ 个请求（或在 $H_{\text{kv}} < \text{TP}$ 时复制 *KV* 头）。特别是对于 **多头潜在注意力（*MLA*）**（DeepSeek-V2/V3），每个 *token* 只有 **1 个压缩潜在 *KV* 向量**（$d_c = 512$）！把 *MLA* 跨 $\text{TP} = 8$ 切分，会迫使你在全部 8 张 GPU 上将压缩 *KV cache* **重复存储 8 份**！

2. **现代的 `DP (Attention) + EP (MoE)`（DeepSeek-V3 / SGLang *Wide-EP* 架构）：**
   * 为注意力层运行 **数据并行（$\text{DP} = G$）**：每张 GPU 处理*不同的*用户请求（每张 GPU $B/G$ 个请求），持有**零重复的 *KV cache***（每张 GPU 上 100% 是独立不重复的 *KV* 条目）！
   * 在 *MoE* 边界处，通过跨全部 $G$ 张 GPU（通常横跨 $32$ 到 $128$ 张 H100/H800 GPU）的 `AllToAll` *dispatch*/*combine* 无缝切换为 **专家并行（$\text{EP} = G$）**。
   * 为了消除 `AllToAll` 延迟停顿，***Dual-Batch* / 双微批重叠**将本地 *batch* 拆分为两半（$B_A, B_B$）：当微批次 $B_A$ 在等待 `AllToAll` 网络传输时，GPU 同步执行微批次 $B_B$ 的注意力/共享 *expert* 计算！

---

## 2. 面向超长上下文的序列 / 上下文并行（*SP* / *CP*）

当服务超长上下文（$S = 128\text{k}$ 至 $2\text{M}$ *token*）时，**无论是 *TP* 还是 *PP* 都无法解决** *Prefill* 期间单请求的激活值与 *KV cache* 显存爆炸：
* 在 Llama-3-70B 上处理 $S = 1\text{M}$ *token* 时，注意力激活值与 *KV cache*（仅 *BF16* *KV* 就占 $320\text{ GB}$！）远超单 GPU 的 *HBM*——即便使用 $\text{TP}=8$，$H_{\text{kv}} = 8$ 也限制了 *TP* 无法扩展到 $8$ 张 GPU 以上！
* **上下文 / 序列并行（*CP* / *SP*）** 跨 $P$ 张 GPU 将序列维度 $S$ 切分为 $P$ 个长度为 $S/P$ 的块。真正的工程难点在于**自注意力**：块 $i$ 中的每一个查询 *token* 都必须能够关注块 $0 \dots i$ 中的**所有 *Key*/*Value* *token***。

两大主流算法解决了跨块注意力问题：***DeepSpeed-Ulysses*** 与 ***Ring Attention***。

### 2.1 *DeepSpeed-Ulysses*（`AllToAll` 头置换）

***DeepSpeed-Ulysses***（Jacobs 等，2023）完全无需编写定制的分布式注意力数学逻辑，而是通过**跨 GPU 转置切分轴**——类似于跨机器调用 `tensor.transpose(1, 2)`——在进入 *FlashAttention* 之前将*序列分片*切换为*头分片*：

1. **序列分片输入：** $P$ 张 GPU 中的每一张持有一段长度为 $S/P$ 的本地序列分片，形状 `[B, S/P, d]`，并独立计算本地的 Q、K、V 投影（`nn.Linear` 逐 *token* 运算，无需跨 GPU 通信）：
   $$Q^{(r)}, K^{(r)}, V^{(r)} \in \mathbb{R}^{B \times (S/P) \times H \times d_h}$$
2. **注意力前 `AllToAll`（序列切分 $\to$ 头切分）：**
   * 跨 $P$ 张 GPU 对 $Q, K, V$ 执行 `AllToAll`：每张 GPU 将其 `[B, S/P, H, d_h]` 张量沿头维度切分为 $P$ 个大小为 $H/P$ 的头组，将第 $j$ 组发送给 GPU $j$，同时接收自己那 $H/P$ 个头对应的其余序列块。用 PyTorch 术语来说，这是一次交换序列维度与头维度的分布式张量转置。
   * 每张 GPU 从持有*（部分序列，全部 $H$ 个头）*转变为持有***（完整序列 $S$，仅 $H/P$ 个头）***：
     $$Q_{\text{head}}^{(r)}, K_{\text{head}}^{(r)}, V_{\text{head}}^{(r)} \in \mathbb{R}^{B \times S \times (H/P) \times d_h}$$
3. **本地精确 *FlashAttention*：** 由于每张 GPU 现在都拥有其 $H/P$ 个头的**完整序列 $S$**，它可以在本地直接运行标准的单 GPU *FlashAttention-2/3*（就像 `F.scaled_dot_product_attention`），**无需任何定制的分布式注意力 *kernel*** 且原生支持因果掩码！
4. **注意力后 `AllToAll`（头切分 $\to$ 序列切分）：**
   * 对注意力输出 $O_{\text{head}}^{(r)} \in \mathbb{R}^{B \times S \times (H/P) \times d_h}$ 再执行一次 `AllToAll`，切换回序列分片布局 $[B, S/P, d]$，供后续行并行/*MLP* 层使用。

#### 精确通信量与硬性约束
* **每 GPU 每层的通信量：**
  设 $M_{\text{seq}} = B \cdot S \cdot d \cdot b$ 字节为单个完整激活张量的大小（$d = H \cdot d_h$）。历经 $4$ 次 `AllToAll` 调用（注意力前 $Q, K, V$ + 注意力后 $O$；对于 *GQA* 则为 $2 + 2\frac{H_{\text{kv}}}{H}$）：
  $$V_{\text{Ulysses}} = \left(2 + 2\frac{H_{\text{kv}}}{H}\right) \cdot \frac{P - 1}{P} \cdot \frac{M_{\text{seq}}}{P}$$
  注意分母中关键的 $\mathbf{1/P}$ 缩放因子：随着 $P$ 增大，*每张 GPU* 发送的字节数实际上是**减少**的！（集群总聚合流量保持 $O(S)$，分摊到 $P$ 条链路上。）
* **硬性架构限制（$P \le H_{\text{kv}}$）：** *Ulysses* **无法扩展到超过注意力头的数量**（对于 *KV* 来说即 $H_{\text{kv}}$，除非在 `AllToAll` 前复制 *KV* 头）。对于 $H_{\text{kv}} = 8$ 的 *GQA* 模型，*Ulysses* 在 $P = 8$ 张 GPU 处就会撞上硬墙！

### 2.2 *Ring Attention*（重叠 *P2P* *KV* 环 + *Online Softmax*）

***Ring Attention***（Liu 等，2023）将**查询 $Q^{(r)} \in \mathbb{R}^{B \times (S/P) \times H \times d_h}$ 固定**在 GPU $r$ 上，并使用与 *FlashAttention* 计算相重叠的异步点对点 `Send`/`Recv` 将 $K, V$ 块沿**逻辑环（*logical ring*）**在全部 $P$ 张 GPU 间循环传递。

#### 数学机制（分块 *Online Softmax*）
为什么每张 GPU 不能直接在每个块上计算 `softmax(Q_r @ K_j.T) @ V_j` 然后把结果求平均？因为 `softmax` 要在整个序列上用 $\sum_j \exp(\cdot)$ 做归一化——在看遍所有 $K_j$ 块之前，你根本不知道真正的分母！***Online Softmax*** 通过追踪运行时最大值 $m_r$ 与运行时指数和 $l_r$ 解决了这个问题，每当一个拥有更大最大值的新块到达时，都可以对之前的局部输出进行精确的数学重缩放。

假设 GPU $r$ 持有本地查询块 $Q^{(r)}$，并在环的第 $t$ 步收到块 $K^{(j)}, V^{(j)}$：
1. **本地分块注意力：** GPU $r$ 在 $(Q^{(r)}, K^{(j)}, V^{(j)})$ 上运行 *FlashAttention*，得到局部块输出 $\tilde{O}_{r,j}$、局部逐行最大值 $m_{r,j}$ 与局部对数和指数分母 $l_{r,j} = \sum \exp(S_{r,j} - m_{r,j})$。
2. **精确 *Online Softmax* 合并：** GPU $r$ 使用精确的 *FlashAttention* 重缩放规则更新其运行累加器 $(O_r, m_r, l_r)$：
   $$m_{\text{new}} = \max(m_r, m_{r,j}), \qquad l_{\text{new}} = e^{m_r - m_{\text{new}}} l_r + e^{m_{r,j} - m_{\text{new}}} l_{r,j}$$
   $$O_r \leftarrow \frac{e^{m_r - m_{\text{new}}} l_r \cdot O_r + e^{m_{r,j} - m_{\text{new}}} l_{r,j} \cdot \tilde{O}_{r,j}}{l_{\text{new}}}$$
3. **同步异步 *P2P* 环状轮转：** *就在* GPU $r$ 的 *Tensor Cores* 计算 $(Q^{(r)}, K^{(j)}, V^{(j)})$ 注意力的同时，其 CUDA 通信流异步地将 $(K^{(j)}, V^{(j)})$ 发送给 *rank* $(r+1) \bmod P$，并从 *rank* $(r-1) \bmod P$ 接收 $(K^{(j-1)}, V^{(j-1)})$ 存入**双缓冲区（*double buffer*）**。
4. 经过 $P$ 步环状轮转后，每张 GPU 都已关注过全部 $P$ 个 *KV* 块，并持有精确的最终输出 $O_r$。

#### 因果掩码负载不均衡与 *Zig-Zag*（条纹）*Ring Attention*
朴素的连续序列切分会导致严重的**因果负载不均衡（*causal load imbalance*）**：
* 在因果注意力下，*token* $i$ 只关注 $\le i$ 的 *token*。
* GPU $0$（持有 *token* $0 \dots \frac{S}{P}-1$）跳过了 $P-1$ 个未来 *KV* 块（仅完成总 *FLOPs* 的 $\frac{1}{P^2}$），而 GPU $P-1$（持有提示词末尾）需要关注**全部 $P$ 个 *KV* 块**（完成了总 *FLOPs* 的 $\frac{2P-1}{P^2}$——工作量最高可达 GPU 0 的 $(2P-1)$ 倍！）。
* **修复方案 — *Zig-Zag*（对称）切分：** 将序列切分为 $2P$ 个块 $\{C_0, C_1, \dots, C_{2P-1}\}$ 并为 GPU $r$ 分配一个**前部 + 后部配对** $(C_r, C_{2P-1-r})$！每张 GPU 的因果注意力总面积之和都等于**完全相同的常数** $\frac{1}{P} \cdot \frac{S^2}{2}$，从而在全部 $P$ 张 GPU 上恢复 100% 均衡的计算以及计算/通信重叠。

#### 计算-通信重叠条件
在 $P - 1$ 个环步的每一步中，GPU $r$ 通过带宽为 $BW_{\text{link}}$ 的互联链路传输大小为 $2 \cdot B \cdot (S/P) \cdot H_{\text{kv}} \cdot d_h \cdot b$ 字节的 $K^{(j)}, V^{(j)}$，同时以 *Tensor Core* 吞吐量 $F_{\text{peak}}$ 执行 $4 \cdot B \cdot (S/P)^2 \cdot H \cdot d_h$ *FLOPs*（因果掩码下为 $2\times$）：
$$T_{\text{comm}} \le T_{\text{comp}} \iff \frac{2 \cdot B (S/P) H_{\text{kv}} d_h b}{BW_{\text{link}}} \le \frac{2 \cdot B (S/P)^2 H d_h}{F_{\text{peak}}} \implies \frac{S}{P} \ge \frac{F_{\text{peak}}}{BW_{\text{link}}} \cdot \frac{H_{\text{kv}}}{H} \cdot b$$

**H100 具体计算：**
* $F_{\text{peak}} = 989\text{ TFLOP/s}$，*NVLink* 单向带宽 $BW_{\text{link}} = 450\text{ GB/s}$，*BF16* $b = 2\text{ B}$，*GQA* $H_{\text{kv}}/H = 1/8$：
  $$\frac{S}{P} \ge \frac{989 \times 10^{12}}{450 \times 10^9} \cdot \frac{1}{8} \cdot 2 \approx \mathbf{550\text{ tokens/GPU}}$$
* 通过 *InfiniBand NDR*（$BW_{\text{link}} = 50\text{ GB/s}$）：$\frac{S}{P} \ge 4{,}945\text{ tokens/GPU}$。因此，对于长上下文 *prefill*（$S/P \ge 8\text{k}$），***Ring Attention* 即使跨 *InfiniBand* 节点也能实现接近 100% 的通信隐藏**！

---

## 3. 通信量与互联对比

| 并行策略 | 集合通信 / 机制 | 每 GPU 每层搬运字节数 | 硬性扩展约束 | 理想互联架构 |
| :--- | :--- | :--- | :--- | :--- |
| **专家并行（*EP*）** | $2\times$ `AllToAllv`（*Dispatch* + *Combine*） | $2 \cdot T k d b_{\text{avg}} \frac{N_{\text{EP}}-1}{N_{\text{EP}}}$（单 *batch* 时无法重叠） | 负载偏斜 / 热门 *experts*；小 *batch* 延迟 | *NVLink*/*NVSwitch*（*decode*）或带双微批重叠的 *IB NDR* |
| ***DeepSpeed-Ulysses*（*SP*）** | $4\times$ `AllToAll`（Q, K, V, O 头置换） | $(2 + 2\frac{H_{\text{kv}}}{H}) \frac{P-1}{P} \frac{B S d b}{P}$ | **$P \le H_{\text{kv}}$**（不复制则无法超过 *KV* 头数） | 高对分带宽 *NVLink* / *Fat-Tree IB*（注意力内部无法隐藏 `AllToAll`） |
| ***Ring Attention*（*CP*）** | $(P-1)\times$ 异步 *P2P* `Send/Recv` $(K, V)$ | $2 (P - 1) \cdot B \frac{S}{P} H_{\text{kv}} d_h b$（总计，与计算**重叠**） | 要求本地块 $S/P \gtrsim 550\text{--}5\text{k}$ *token* 以隐藏通信；**仅限 *prefill*/*chunked-prefill*** | 容忍 ***PCIe* 与跨节点 *InfiniBand***（环形拓扑契合 *P2P* 链路） |
| **统一混合并行（*USP*）** | ***Ulysses* $\times$ *Ring* 二维网格** | 节点内 *NVLink* 用 *Ulysses*（$P_U \le H_{\text{kv}}$）；跨节点用 *Ring*（$P_R$） | 同时消除 *Ulysses* 头数上限与跨节点 `AllToAll` 瓶颈 | 节点内 *NVLink* + 跨节点 *InfiniBand* |

---

## 4. 架构与执行流程图

### 4.1 *Ring Attention*（*P2P KV* 环）vs. *DeepSpeed-Ulysses*（`AllToAll` 头置换）

```mermaid
flowchart TD
    SeqIn["长序列跨 4 张 GPU 分片: GPU r 持有 S/4 tokens, 全部 H 个头"]

    SeqIn --> U_Path["DeepSpeed-Ulysses 路径"]
    SeqIn --> R_Path["Ring Attention 路径"]

    U_Path --> U1["1. 本地 QKV 投影: [S/4, H, d_h]"]
    U1 --> U2["2. 注意力前 AllToAll: 转置 Seq <-> Heads"]
    U2 --> U3["3. 本地 FlashAttention: 完整序列 S, 仅 H/4 个头"]
    U3 --> U4["4. 注意力后 AllToAll: 转置 Heads <-> Seq -> [S/4, d]"]

    R_Path --> R1["1. 本地 QKV 投影: 形状为 [S/4, H, d_h] 的 Q_r, K_r, V_r"]
    R1 --> R2["2. 固定 Q_r 在本地; 对 K, V 块采用双缓冲"]
    R2 --> R3["3. 环步 t: FlashAttention(Q_r, K_j, V_j) + Online Softmax 合并"]
    R3 --> R4["4. 重叠异步 P2P Send/Recv: 将 K_j, V_j 传给 (r+1) mod 4"]
    R4 -->|"重复 P-1 次"| R3
```

### 4.2 重叠的 *Ring Attention* 计算与 *P2P KV* 轮转（4 GPUs）

```mermaid
sequenceDiagram
    participant G0 as "GPU 0 (Q_0)"
    participant G1 as "GPU 1 (Q_1)"
    participant G2 as "GPU 2 (Q_2)"
    participant G3 as "GPU 3 (Q_3)"

    Note over G0,G3: Step 0 - 计算本地块 + 启动异步环状 Send/Recv #1
    par Step 0 计算与通信重叠
        G0->>G0: FlashAttn(Q_0, K_0, V_0) -> 初始化 (O_0, m_0, l_0)
        G1->>G1: FlashAttn(Q_1, K_1, V_1) -> 初始化 (O_1, m_1, l_1)
        G2->>G2: FlashAttn(Q_2, K_2, V_2) -> 初始化 (O_2, m_2, l_2)
        G3->>G3: FlashAttn(Q_3, K_3, V_3) -> 初始化 (O_3, m_3, l_3)
        G0->>G1: Async Send (K_0, V_0)
        G1->>G2: Async Send (K_1, V_1)
        G2->>G3: Async Send (K_2, V_2)
        G3->>G0: Async Send (K_3, V_3)
    end

    Note over G0,G3: Step 1 - 对收到的 KV 执行 Online Softmax 合并 + 异步环状 Send/Recv #2
    par Step 1 计算与通信重叠
        G0->>G0: FlashAttn(Q_0, K_3, V_3) + Online Softmax 更新
        G1->>G1: FlashAttn(Q_1, K_0, V_0) + Online Softmax 更新
        G2->>G2: FlashAttn(Q_2, K_1, V_1) + Online Softmax 更新
        G3->>G3: FlashAttn(Q_3, K_2, V_2) + Online Softmax 更新
        G0->>G1: Async Send (K_3, V_3)
        G1->>G2: Async Send (K_0, V_0)
        G2->>G3: Async Send (K_1, V_1)
        G3->>G0: Async Send (K_2, V_2)
    end

    Note over G0,G3: Step 2 与 Step 3 完成剩余 2 次轮转 -> 精确的全上下文输出 O_0..O_3
```

---

[上一篇：层内与层间并行](./03-intra-and-inter-layer-parallelism.md) | [关卡 7 目录](./README.md) | [下一篇：集合通信（NCCL）](./05-collective-communication-nccl.md)
