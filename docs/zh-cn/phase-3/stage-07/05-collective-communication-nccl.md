# 05. 集合通信（`NCCL`）

[上一篇：专用并行策略（EP 与 SP）](./04-specialized-parallelism-ep-and-sp.md) | [关卡 7 目录](./README.md) | [完整教学大纲](../../syllabus.md)

将模型切分到多张 GPU 上，意味着这些芯片必须不断地通过导线与交换机交换局部结果。本指南剖析 GPU 间通信的物理规律、每一种集合通信操作的精确数据搬运量，以及为什么硬件布线决定了生产环境中哪种并行策略能够奏效。

---

## 核心概念与术语

下文按依赖顺序定义了本文引用的全部硬件组件、网络协议与集合通信原语：

* ***Rank*（$N$ 个 *Ranks*）、张量（*Tensor*）、*BF16*、*HBM* 与 *SM*：** ***rank*** 是参与通信的一组 $N$ 张 GPU 中的单个 GPU 进程。**张量**是数值的多维数组（此处以 ***BF16*** 存储，每个数 2 字节）。***HBM***（高带宽内存）是 GPU 封装内的超高速显存；***SM***（流式多处理器，*Streaming Multiprocessor*）是 GPU 计算核心簇。
* ***Prefill*、*Decode* 与 *ITL*：** ***Prefill*** 并行处理提示词（搬运兆字节级的大张量）；***Decode*** 一次生成一个 *token*（搬运千字节级的微小张量）；***ITL***（*Inter-Token Latency*）是相邻两个生成 *token* 之间的真实时间间隔。
* **出向（*Egress*）、入向（*Ingress*）与单向 vs. 双向带宽：** ***Egress*** 是离开 GPU 的数据；***ingress*** 是到达 GPU 的数据。**单向带宽（*unidirectional bandwidth*）**（$BW_{\text{link}}$，单位 GB/s）是单方向传输速率；**双向带宽（*bidirectional bandwidth*）**是发送 + 接收之和。
* ***Hockney* $\alpha\text{--}\beta$ 性能模型（$\alpha_{\text{lat}}, k_{\text{steps}}, V_{\text{link}}$）：** 将通信时间建模为 $k_{\text{steps}} \cdot \alpha_{\text{lat}} + V_{\text{link}} / BW_{\text{link}}$，从而将**延迟受限（*latency-bound*）**的小消息（由每跳握手延迟 $\alpha_{\text{lat}}$ 与顺序步数 $k_{\text{steps}}$ 决定）与**带宽受限（*bandwidth-bound*）**的大消息（由传输字节数 $V_{\text{link}}$ 除以 $BW_{\text{link}}$ 决定）区分开来。
* ***NCCL* 与集合通信原语（`ReduceScatter`、`AllGather`、`AllReduce`、`AllToAll`、`Broadcast`）：** ***NCCL***（*NVIDIA Collective Communications Library*）协调多 GPU 数据交换：
  * **`ReduceScatter`**：在全部 $N$ 个 *ranks* 上对张量逐元素求和，并让每个 *rank* $r$ 仅保留其唯一的 $1/N$ 归约切片。
  * **`AllGather`**：从所有 *ranks* 收集各自的 $1/N$ 切片，使每个 *rank* 都持有完整拼接后的张量。
  * **`AllReduce`**：在全部 $N$ 个 *ranks* 上对张量求和，并使每个 *rank* 获得完整总和（带宽最优的 *Ring* `AllReduce` = `ReduceScatter` + `AllGather`）。
  * **`AllToAll`（以及 `AllToAllv`）**：个性化交换，每个 *rank* 向其他每个 *rank* 发送不同的数据块（`AllToAllv` 支持变长块大小），零归约数学运算。
  * **`Broadcast`**：将张量从一个根 *rank* 复制到其余所有 $N-1$ 个 *ranks*。
* **算法带宽（`algbw`）vs. 总线带宽（`busbw`）：** `algbw`（$S / t$）将张量大小除以耗时；`busbw` 将 `algbw` 乘以 $2\frac{N-1}{N}$（针对 `AllReduce`）以反映链路上实际搬运的字节数，从而能够与原始硬件带宽进行公平对比。
* **全对分带宽（*Full Bisection Bandwidth*）、*Root Complex* 与 *NUMA*（*QPI*/*UPI*）：** **全对分带宽**意味着任意一半 GPU 都能同时以全链路速度与另一半 GPU 通信。***PCIe root complex*** 将主板 *PCIe* 插槽连接到 CPU；通过 ***QPI*/*UPI*** 的 ***NUMA***（非统一内存访问）指同一台服务器主板上两颗 CPU 之间较慢的跨插槽链路。
* ***NCCL* 算法（*Ring*、*Double Binary Tree*、*NVLS* / *SHARP*）：** ***Ring*** 沿环路顺序传递数据块（`AllReduce` 需 $2(N-1)$ 步），对大消息最优。***Double Binary Tree*** 使用两棵互补的生成树（$2\log_2 N$ 步），对小消息和多节点集群最优。***NVLS*（*NVLink SHARP*）** 利用 ***NVSwitch ASICs***（专用交换芯片）内部的 ***SHARP***（可扩展分层聚合与归约协议）***ALUs***（算术逻辑单元），在传输途中对向量求和并在 1 跳内**组播（*multicast*）**（一对多同时发送）结果。
* ***Oneshot* / *Twoshot* *P2P* `AllReduce` 与 `cudaIpcMemHandle`：** 定制 GPU *kernels*（用于 vLLM / TRT-LLM），针对微小的 *decode* 张量完全绕过 *NCCL*，通过 `cudaIpcMemHandle`（CUDA 进程间通信）映射对等端缓冲区，使单个 *SM kernel* 直接经由 *NVLink* 读取对等端数据。
* ***NCCL* 协议（*LL*、*LL128*、*Simple*）：** ***LL***（低延迟，*Low Latency*）将 4B 数据 + 4B 轮询标志打包进 8B 原子写（50% 链路效率，最低延迟）；***LL128*** 将 120B 数据 + 8B 标志打包进 128B 数据包（93.75% 效率）；***Simple*** 发送完整数据块并配合独立的 **内存屏障（*memory fence*）**（排序栅栏），在大张量上实现 ~100% 效率。
* **互联架构（*PCIe*、*NVLink*、*InfiniBand NDR*、*GPUDirect RDMA*、*RoCEv2*）：** ***PCIe Gen4/Gen5 x16*** 是标准主板通道。***NVLink 4.0/5.0* + *NVSwitch*** 是超高速节点内 GPU 互联（在 SXM/HGX/DGX 服务器内部，在 Blackwell NVL72 中最高可达 72 张 GPU）。***InfiniBand (IB) NDR*（400 Gbps）** 使用 ***GPUDirect RDMA***，让 ***NIC***（网卡）跨节点直接读写 GPU *HBM*。***RoCEv2*（400 GbE）** 是以太网 *RDMA*，在 `AllToAll` 突发流量下对 ***ECN***（显式拥塞通知）和 ***PFC***（基于优先级的流控）高度敏感。
* **并行策略（*TP*、*PP*、*DP*、*EP*、*SP*）：** *TP*（张量并行）、*PP*（流水线并行）、*DP*（数据并行）、*EP*（专家并行）和 *SP*（序列并行）是专题 3–4 介绍的多 GPU 模型切分模式。

---

## 1. 分布式集合通信的物理规律：*Hockney* 模型

跨越 $N$ 张 GPU 搬运大小为 $S$ 字节张量的每一次集合通信操作，都受限于两个基本物理参数（***Hockney* $\alpha\text{--}\beta$ 性能模型**）：
$$T_{\text{comm}}(S, N) = k_{\text{steps}}(N) \cdot \alpha_{\text{lat}} + \frac{V_{\text{link}}(S, N)}{BW_{\text{link}}}$$
其中：
* **$\alpha_{\text{lat}}$（每跳延迟）：** *Kernel launch* + 同步 + 导线传播 + 协议握手延迟（*NVLink* 上约 $1\text{--}3\,\mu\text{s}$，*PCIe* 或 *RDMA InfiniBand* 上约 $5\text{--}15\,\mu\text{s}$）。
* **$BW_{\text{link}}$（每 GPU 单向链路带宽）：** 每个 *rank* 的有效载荷带宽（*PCIe* 为 $25\text{--}50\text{ GB/s}$，*NVLink 4.0* 为 $450\text{ GB/s}$，*IB NDR* 为 $50\text{ GB/s}$）。
* **$k_{\text{steps}}(N)$：** 顺序通信步数（主导**小消息延迟受限的 *decode***，例如 $S = 16\text{ KB}$）。
* **$V_{\text{link}}(S, N)$：** 每张 GPU 通过其出向链路发送的总字节数（主导**大消息带宽受限的 *prefill* / `AllToAll`**，例如 $S = 128\text{ MB}$）。

理解**延迟受限（$S \to \text{KB}$）**与**带宽受限（$S \to \text{MB}$）**集合通信之间的精确分界，几乎就能解释分布式 LLM *serving* 中的每一个瓶颈。就像下载一个 1 KB 的 JSON API 响应耗时主要由网络往返握手时间（$\alpha_{\text{lat}}$）主导，而下载一个 10 GB 的数据集耗时主要由链路速度（$BW_{\text{link}}$）主导一样，一次微小的 $16\text{ KB}$ *decode* `AllReduce` 几乎把全部时间花在 $k_{\text{steps}} \cdot \alpha_{\text{lat}}$ 上，而一次 $128\text{ MB}$ 的 *prefill* `AllReduce` 几乎把全部时间花在 $V_{\text{link}} / BW_{\text{link}}$ 上。可以把它想象成寄一封单页信件与运送一个 10 吨集装箱的区别：信件的送达时间由固定的邮政分拣与中转跳数（$k_{\text{steps}} \cdot \alpha_{\text{lat}}$）主导，而集装箱的时间由高速公路的通行能力（$V_{\text{link}} / BW_{\text{link}}$）主导。在 PyTorch `torch.distributed` 中，*decode* 期间调用 `dist.all_reduce` 搬运的是微小的 `16 KB` 张量（一封信），而长上下文 *prefill* 期间调用它搬运的则是几十兆字节（集装箱）。

---

## 2. *NCCL* 原语与精确数据搬运公式

设 $N$ 为参与的 *rank* 数量，$S$ 为张量字节大小（具体而言，对于 `AllReduce`/`ReduceScatter`/`Broadcast`/`AllToAll` 是每个 *rank* 上的完整输入张量大小，而对于 `AllGather` 则是*重建后*完整输出张量的大小）。

### 2.1 `ReduceScatter`
* **语义：** 可以把 `ReduceScatter` 想象成 `sum(tensors, dim=0)` 紧接 `torch.chunk(..., N)[rank]`。每个 *rank* $r$ 从一个大小为 $S$ 字节、被划分为 $N$ 个 $S/N$ 字节块的缓冲区开始。它在所有 *ranks* 上逐元素求和，并让 *rank* $r$ **只保留第 $r$ 块**（大小为 $S/N$ 字节的归约结果）。
* **最优环状数据搬运量：**
  在由 $N$ 张 GPU 构成的逻辑环中，需要 $N - 1$ 个顺序环步；每一步中，每张 GPU 向其右邻居发送一个大小为 $S / N$ 字节的数据块，并将从左邻居收到的块累加进来。
  $$V_{\text{ReduceScatter}} = (N - 1) \cdot \frac{S}{N} = \mathbf{\frac{N - 1}{N} S \text{ bytes}}$$

### 2.2 `AllGather`
* **语义：** 可以把 `AllGather` 想象成 `torch.cat([shard_0, ..., shard_{N-1}])` 并复制到每张 GPU 上。每个 *rank* $r$ 从一个独有的 $S/N$ 字节分片开始。集合通信结束后，每个 *rank* 都持有大小为 $S$ 字节的完整拼接缓冲区。
* **最优环状数据搬运量：**
  需要 $N - 1$ 个环步；每一步沿环转发一个大小为 $S / N$ 字节的块，不做归约计算。
  $$V_{\text{AllGather}} = (N - 1) \cdot \frac{S}{N} = \mathbf{\frac{N - 1}{N} S \text{ bytes}}$$

### 2.3 `AllReduce`
* **语义：** 每个 *rank* $r$ 从大小为 $S$ 字节的缓冲区开始。集合通信结束后，每个 *rank* 都持有全部 $N$ 个缓冲区的逐元素归约结果（例如 `SUM`），大小同样为 $S$ 字节。
* **最优环状数据搬运量（`ReduceScatter` + `AllGather`）：**
  带宽最优的 *Ring* `AllReduce` 先执行 **1 个 `ReduceScatter` 阶段**（$N-1$ 步），紧接着执行 **1 个 `AllGather` 阶段**（$N-1$ 步），共计 $2(N - 1)$ 步：
  $$V_{\text{AllReduce}} = \frac{N - 1}{N} S + \frac{N - 1}{N} S = \mathbf{2 \frac{N - 1}{N} S \text{ bytes}}$$
  无论 $N$ 多大，每张 GPU 的流量都趋近于 $2S$ 字节——这使得 *Ring* `AllReduce` 达到**带宽最优**！
  * *总线带宽（`busbw`）vs. 算法带宽（`algbw`）：* *NCCL* 基准测试报告 $\text{algbw} = S / t$ 以及 $\text{busbw} = \text{algbw} \cdot 2\frac{N-1}{N}$。只有 $\text{busbw}$ 才应该拿来与原始硬件链路带宽进行比较！

### 2.4 `AllToAll`（以及 `AllToAllv`）
* **语义：** 个性化全对全交换。每个 *rank* $r$ 从被划分为 $N$ 个不同数据块 $[X_{r,0}, \dots, X_{r,N-1}]$（每块 $S/N$ 字节）的 $S$ 字节缓冲区开始，并将数据块 $X_{r, j}$ 专程发送给 *rank* $j$。
* **精确数据搬运量：**
  *Rank* $r$ 将自己的本地分片 $X_{r,r}$（$S/N$ 字节）留在本地显存中，其余 $N - 1$ 个分片通过互联结构发送出去：
  $$V_{\text{AllToAll}} = \mathbf{\frac{N - 1}{N} S \text{ bytes}}$$
  *关键警示：* 与 `AllReduce` 不同，`AllToAll` 执行**零网络内归约**，并且需要**全对分带宽（*full bisection bandwidth*）**！如果 $N$ 张 GPU 共享一个存在瓶颈的交换机或 *PCIe root complex*，`AllToAll` 会遭遇严重拥塞，因为 $N(N-1)$ 条数据流会同时穿越互联网络。

### 2.5 `Broadcast`
* **语义：** 一个根 *rank* 持有 $S$ 字节数据，并将其原样复制给其余全部 $N - 1$ 个 *ranks*。
* **数据搬运量与延迟：**
  * 从根发起的朴素星型/线性发送会在根节点造成 $(N-1)S$ 出向字节的灾难性瓶颈。
  * **树形 / 流水线环状广播：** 通过在环或二叉树上流水线化 $K$ 个分块，每条链路的搬运量降至 $\approx S + \frac{N-1}{K} S \to \mathbf{S \text{ bytes}}$，延迟步数为 $O(\log N)$（树）或 $N-1$ 个流水线步（环）。

### 2.6 *NCCL* 原语汇总表

| 原语 | 每 *Rank* 输入 | 每 *Rank* 输出 | 每 GPU 发送字节数（$V_{\text{link}}$） | 顺序步数（*Ring* / *Tree*） | 主要 LLM 推理角色 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ReduceScatter`** | $S$ | $S / N$ | $\frac{N-1}{N} S$ | $N - 1$（*Ring*） | *Megatron Sequence Parallelism* 中行并行线性层末尾 |
| **`AllGather`** | $S / N$ | $S$ | $\frac{N-1}{N} S$ | $N - 1$（*Ring*） | *SP* 中列并行线性层起始；*MoE* 元数据收集 |
| **`AllReduce`** | $S$ | $S$ | $2 \frac{N-1}{N} S$ | $2(N-1)$（*Ring*） / $2\log_2 N$（*Tree*） | 注意力 $W_O$ 与 *MLP* $W_2$ 之后的 *TP* 同步 |
| **`AllToAll`** | $S$ | $S$ | $\frac{N-1}{N} S$（均匀） | $N - 1$（直连 *P2P* / *Mesh*） | *MoE Expert Parallelism* *dispatch*/*combine*；*Ulysses SP* |
| **`Broadcast`** | $S$（根） | $S$（全部） | $\sim S$（流水线） | $O(\log_2 N)$（*Tree*） | 权重分发、控制元数据、*rank-0* 采样同步 |

---

## 3. *NCCL* 算法与协议：*Ring* vs. *Tree* vs. *NVLS*

*NCCL* 会根据张量字节大小 $S$、*rank* 数量 $N$ 以及检测到的 *NVSwitch*/*IB* 硬件，动态选择**算法**（拓扑调度）与**协议**（同步/缓冲模式）。

### 3.1 算法：*Ring* vs. *Tree* vs. *NVLS*（*NVLink SHARP*）

1. ***Ring* 算法：**
   * **机制：** $N$ 张 GPU 排成单向/双向逻辑环。
   * **延迟步数：** `AllReduce` 需 $2(N - 1)$ 步（随 $N$ **线性**增长：$N=8$ 时为 $14$ 跳，$N=64$ 时高达 $126$ 跳！）。
   * **带宽：** 达到最优的每 GPU $2\frac{N-1}{N} S$ 字节。
   * **最佳适用区间：** **大消息（$S \ge \text{数 MB}$）**，此时带宽主导延迟（例如长上下文 *Prefill* `AllReduce`）。

2. ***Double Binary Tree* 算法：**
   * **机制：** 构建两棵互补的生成树（使树 1 的叶节点成为树 2 的内部节点，从而让所有 GPU 链路保持忙碌），先执行向根汇集的 `Reduce` 上行过程，再执行向叶扩散的 `Broadcast` 下行过程。
   * **延迟步数：** **$2 \log_2 N$**（随 $N$ **对数**增长：$N=8$ 时仅需 $6$ 跳，$N=64$ 时仅需 $12$ 跳！）。
   * **带宽：** 在较小的 $N$ 上链路均衡度略逊于 *Ring*，但渐近仍为 $2S$。
   * **最佳适用区间：** **中小消息（$S \le 256\text{ KB}$）**与**多节点集群**，此时 $O(\log N)$ 延迟胜过 *Ring* 的 $O(N)$ 跳数！

3. ***NVLS*（*NVLink SHARP* — 硬件交换机内归约）：**
   * **硬件支持：** 配备 ***NVSwitch 3.0 / 4.0*** 的 Hopper/Blackwell HGX/DGX 节点（在 *NVSwitch ASICs* 内部直接集成了 ***SHARP*** 算术 *ALUs*）。
   * **机制：** GPU 无需再沿着软件环或软件树传递分块：
     1. 每张 GPU **一次性直接**将其 $S$ 字节发送进 *NVSwitch* 交换结构（向交换机执行 `Multicast` / `Reduce`）。
     2. ***NVSwitch* 硬件 *ASIC* 在交换芯片硅片内部实时对全部 $N$ 个向量求和**。
     3. *NVSwitch* 将精确归约后的 $S$ 字节结果同时**组播（*multicasts*）**回全部 $N$ 张 GPU！
   * **数据搬运量：** 每 GPU 链路流量从 $2\frac{N-1}{N}S$（$N=8$ 时约 $1.75S$）骤降至 **$1\times S$ 出向 + $1\times S$ 入向**（有效算法带宽接近翻倍，且达到 **1 跳延迟**！）。
   * **定制 *Oneshot* / *Twoshot* `AllReduce`（vLLM / TRT-LLM）：** 对于微小的 *decode* 张量（$S \le 256\text{ KB}$），即使没有 *NVLS*，推理引擎也会完全绕过 *NCCL*，运行定制的 **P2P 直连 *NVLink* `AllReduce` *kernels***（每张 GPU 通过 `cudaIpcMemHandle` / *NVLink* 读写指令在**单个 *SM kernel* 内**直接读取全部对等端的缓冲区，将环跳延迟压低至约 $1.5\text{--}3\,\mu\text{s}$！）。

### 3.2 *NCCL* 传输协议：*LL* vs. *LL128* vs. *Simple*

| *NCCL* 协议 | 同步机制 | 有效链路利用率 | 每跳延迟 | 适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| ***LL*（*Low Latency*）** | 将 4 字节数据 + 4 字节标志共同嵌入 8 字节原子写中（轮询标志，零内存屏障） | **50%**（一半比特是同步标志） | 最低（$\sim 1\,\mu\text{s}$） | 微小 *decode* 张量（$S \lesssim 32\text{ KB}$） |
| ***LL128*（*Low Latency 128B*）** | 使用 128 字节 *NVLink*/*PCIe* 缓存行数据包（120B 载荷 + 8B 标志） | **93.75%**（$15/16$） | 极低（$\sim 1.5\text{--}2\,\mu\text{s}$） | *NVLink* 上的中小张量（$32\text{ KB} \text{--} 1\text{ MB}$） |
| ***Simple*** | 完整分块传输 + 独立的内存屏障 / 标志通知 | **~100%** | 较高（$\sim 4\text{--}10\,\mu\text{s}$） | 大型 *prefill* / 权重传输（$S \ge 1\text{ MB}$） |

---

## 4. 互联拓扑对单 *Token* *ITL* 延迟的影响

### 4.1 硬件互联规格

| 互联结构 | 作用域 | 单向带宽（每 GPU） | 典型延迟（$\alpha_{\text{lat}}$） | 备注 |
| :--- | :--- | :---: | :---: | :--- |
| ***PCIe Gen4 x16*** | 节点内（CPU 路由 / *PCIe* 交换机） | $31.5\text{ GB/s}$（有效约 $25\text{ GB/s}$） | $10\text{--}20\,\mu\text{s}$ | 若禁用 *P2P*，常需跨越 *NUMA*/CPU *root complex* |
| ***PCIe Gen5 x16*** | 节点内 | $63.0\text{ GB/s}$（有效约 $52\text{ GB/s}$） | $8\text{--}15\,\mu\text{s}$ | `AllReduce` 跳数惩罚高；$\text{TP}=8$ *decode* 表现差 |
| ***NVLink 4.0* + *NVSwitch*（H100 SXM）** | 节点内（8 张 GPU 全互联） | **$450\text{ GB/s}$**（双向 $900\text{ GB/s}$） | **$1\text{--}3\,\mu\text{s}$** | 无阻塞全对分带宽 + *NVLS* 硬件 *SHARP* |
| ***NVLink 5.0* + *NVSwitch*（B200）** | 节点内（NVL72 最高 72 张 GPU） | **$900\text{ GB/s}$**（双向 $1.8\text{ TB/s}$） | **$1\text{--}2\,\mu\text{s}$** | 将单域 *TP*/*EP* 扩展至 72 张 Blackwell GPU |
| ***InfiniBand NDR*（400 Gbps）** | 跨节点（*GPUDirect RDMA*） | **$50\text{ GB/s}$** | **$5\text{--}15\,\mu\text{s}$**（*NIC* + 交换机跳） | 多节点 *PP*、*Ring Attn* 与宽 *EP* 的基石 |
| ***RoCEv2*（400 GbE）** | 跨节点（以太网 *RDMA*） | $50\text{ GB/s}$ | $10\text{--}30\,\mu\text{s}$ | 在 `AllToAll` 突发流量下对 *ECN*/*PFC* 拥塞敏感 |

### 4.2 定量计算：为何跨 *PCIe*/*IB* 运行 *TP* 会摧毁 *Decode ITL*

考虑在 $\text{TP} = 8$ 张 GPU 上以 *batch size* $B = 1$ 服务 **Llama-3-70B**（$L = 80$ 层，$d = 8192$，*BF16*）：
* **每次 `AllReduce` 的载荷：** $S = B \cdot d \cdot 2\text{ bytes} = 1 \cdot 8192 \cdot 2 = \mathbf{16\text{ KB}}$。这非常小——比单个 CPU L1 缓存还要小！
* **每生成一个 *token* 的 `AllReduce` 屏障数：** $2 \times L = \mathbf{160}$（80 层中每层在注意力 `O_proj` 后 1 次，在 *MLP* `Down_proj` 后 1 次）。
* **每 *token* 的 *HBM* 权重读取时间（8x H100 上的计算/*HBM* 基线）：**
  每张 GPU 以 $3.35\text{ TB/s}$ 读取 $140\text{ GB} / 8 = 17.5\text{ GB} \implies T_{\text{compute+HBM}} \approx \mathbf{5.2\text{ ms}}$。由于 $S = 16\text{ KB}$ 极小，带宽传输时间可以忽略不计；总通信耗时几乎完全由每 *token* 重复 160 次的**网络往返延迟**（$\alpha_{\text{lat}}$）主导。

现在评估三种拓扑下的 `AllReduce` 开销（假设 160 次屏障）：

1. **8x H100 SXM（*NVLink 4.0* + 定制 *Oneshot*/*NVLS*）：**
   * 每次 `AllReduce` 延迟 $\approx 3\text{--}5\,\mu\text{s}$（在 $16\text{ KB}$ 时，带宽耗时 $\frac{16\text{ KB}}{450\text{ GB/s}} = 0.035\,\mu\text{s}$ 可忽略——**100% 延迟受限！**）。
   * 每 *token* 的 *TP* 总通信开销：$160 \times 4\,\mu\text{s} \approx \mathbf{0.64\text{ ms}}$（仅约 $11\%$ 开销）。
   * **总 *ITL*：** $5.2 + 0.64 \approx \mathbf{5.84\text{ ms}}$（约 $171\text{ tokens/s}$）。

2. **8x H100 PCIe Gen5（无 *NVLink*，经 *PCIe* 交换机/*Root Complex* 走 *Ring*）：**
   * 标准 *NCCL Ring* `AllReduce` 需要 $2(N-1) = 14$ 个顺序跳数！按每 *PCIe* 跳约 $10\,\mu\text{s}$（若跨 *NUMA QPI*/*UPI* 双路 CPU 插槽则达 $25\,\mu\text{s}$）计算：
   * 每次 `AllReduce` 延迟 $\approx 40\text{--}120\,\mu\text{s}$（*Tree* 可将跳数减至 $6$，仍需约 $35\text{--}70\,\mu\text{s}$）。
   * 每 *token* 的 *TP* 总通信开销：$160 \times 60\,\mu\text{s} \approx \mathbf{9.6\text{ ms}}$（跨双路 *NUMA* 时高达 $20\text{ ms}$！）。
   * **总 *ITL*：** $5.2 + 9.6 = \mathbf{14.8\text{ ms}}$（通信吞噬了每个 *token* **65% 的时间**，彻底抹杀多 GPU 延迟收益——*PCIe* 节点应优先选择 ***PP*** 或**在同一 *root complex* 内做 $\text{TP}=2/4$**！）。

3. **跨 2 个节点共 8 张 GPU，通过 *InfiniBand NDR*（跨节点 *TP*=8）：**
   * 即使采用 *GPUDirect RDMA Tree* `AllReduce`，跨节点 *IB* 交换机跳跃 + *PCIe* 到 *NIC* 的往返仍会给每次 `AllReduce` 增加约 $25\text{--}50\,\mu\text{s}$。
   * $160 \times 35\,\mu\text{s} \approx \mathbf{5.6\text{ ms}}$ 的纯网络停滞时间（使 *ITL* 翻倍），在网络抖动与长尾延迟下表现更糟。
   * **生产黄金法则：** 永远不要让 ***TP*** 跨越节点边界（除非使用 GB200 NVL72 这类机柜级 *NVLink* 域）。将 ***TP* 严格限制在 *NVLink*/*NVSwitch* 域内**，而**跨节点扩展**则使用 **流水线并行（*PP*）**、**数据并行（*DP*）**、***Ring Attention*** 或 **计算重叠的 *MoE* 专家并行（*EP*）**。

---

## 5. 集合通信变换与 *Ring* 执行流程图

### 5.1 对比 `AllReduce`（`ReduceScatter` + `AllGather`）与 `AllToAll`

```mermaid
flowchart TD
    subgraph AR ["通过 ReduceScatter + AllGather 实现 AllReduce (4 GPUs, 张量大小 S)"]
        AR_In["初始状态: 每张 GPU r 持有完整局部向量 [A_r, B_r, C_r, D_r] (S bytes)"]
        AR_RS["阶段 1: ReduceScatter (搬运 (N-1)/N * S bytes) -> 每张 GPU 持有 1/4 归约和"]
        AR_Mid["GPU 0: Sum(A) | GPU 1: Sum(B) | GPU 2: Sum(C) | GPU 3: Sum(D)"]
        AR_AG["阶段 2: AllGather (搬运 (N-1)/N * S bytes) -> 将每份 1/4 总和广播给所有人"]
        AR_Out["最终状态: 每张 GPU 持有完整 [Sum(A), Sum(B), Sum(C), Sum(D)] (总计 2*(N-1)/N * S)"]
        AR_In --> AR_RS --> AR_Mid --> AR_AG --> AR_Out
    end

    subgraph A2A ["AllToAll 个性化交换 (4 GPUs, 张量大小 S)"]
        A2A_In["初始状态: GPU r 持有发往各个对等端的块 [X_r0, X_r1, X_r2, X_r3]"]
        A2A_Ex["单次直接交换 (搬运 (N-1)/N * S bytes, 零归约运算)"]
        A2A_Out["最终状态: GPU j 持有 [X_0j, X_1j, X_2j, X_3j] (Ranks x Chunks 的转置)"]
        A2A_In --> A2A_Ex --> A2A_Out
    end
```

### 5.2 4 张 GPU 上 *Ring* `AllReduce` 的逐拍执行过程

```mermaid
sequenceDiagram
    participant G0 as "GPU 0"
    participant G1 as "GPU 1"
    participant G2 as "GPU 2"
    participant G3 as "GPU 3"

    Note over G0,G3: 初始缓冲区划分为 4 个分块 [c0, c1, c2, c3]，每块大小 S/4
    Note over G0,G3: 阶段 1 - ReduceScatter (N - 1 = 3 个环步)

    par RS Step 1 (发送块 r, 累加进块 (r-1) mod 4)
        G0->>G1: Send c0(0)
        G1->>G2: Send c1(1)
        G2->>G3: Send c2(2)
        G3->>G0: Send c3(3)
    end
    Note over G0,G3: 各 GPU 将收到的块累加到本地块中 (例如 GPU 1 现持有 c0(0+1))

    par RS Step 2 (转发新累加的块)
        G0->>G1: Send c3(3+0)
        G1->>G2: Send c0(0+1)
        G2->>G3: Send c1(1+2)
        G3->>G0: Send c2(2+3)
    end

    par RS Step 3 (最后一次累加为每张 GPU 凑齐 1 个完整总和)
        G0->>G1: Send c2(2+3+0)
        G1->>G2: Send c3(3+0+1)
        G2->>G3: Send c0(0+1+2)
        G3->>G0: Send c1(1+2+3)
    end
    Note over G0,G3: 完整总和归属: GPU 0 持有 Sum(c1), GPU 1 持有 Sum(c2), GPU 2 持有 Sum(c3), GPU 3 持有 Sum(c0)

    Note over G0,G3: 阶段 2 - AllGather (N - 1 = 3 个环步, 仅拷贝)
    par AG Step 1
        G0->>G1: Send Sum(c1)
        G1->>G2: Send Sum(c2)
        G2->>G3: Send Sum(c3)
        G3->>G0: Send Sum(c0)
    end
    par AG Step 2
        G0->>G1: Send Sum(c0)
        G1->>G2: Send Sum(c1)
        G2->>G3: Send Sum(c2)
        G3->>G0: Send Sum(c3)
    end
    par AG Step 3
        G0->>G1: Send Sum(c3)
        G1->>G2: Send Sum(c0)
        G2->>G3: Send Sum(c1)
        G3->>G0: Send Sum(c2)
    end
    Note over G0,G3: 每张 GPU 现已持有完整 [Sum(c0), Sum(c1), Sum(c2), Sum(c3)] | 总计 = 2*(3/4)*S = 1.5*S bytes/GPU
```

---

[上一篇：专用并行策略（EP 与 SP）](./04-specialized-parallelism-ep-and-sp.md) | [关卡 7 目录](./README.md) | [完整教学大纲](../../syllabus.md)
