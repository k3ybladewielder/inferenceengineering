# 04 — 分布式 *MoE* 系统工程

> **页面导航：** [上一篇：03 — KV 状态传输](./03-kv-state-transport.md) | [关卡 9 目录](./README.md) | **下一篇：** [05 — 集群规模测算与 P/D 比例](./05-cluster-sizing-and-pd-ratio.md)

现代前沿 AI 模型通过为处理的每个词仅激活神经网络权重中的一小部分来节省算力，并将这些专精的子网络分布到数十张 GPU 上。本文档解释 GPU 如何在不被慢速 CPU、不均衡流量尖峰或空闲计算核心拖垮的前提下，跨网络将 *token* 精确路由到这些子网络。

---

## 核心概念与术语

下文按依赖顺序定义了本文使用的全部模型架构细节、GPU *kernel* 技术与网络原语：

### 1. 混合专家模型（*MoE*）与并行
* **混合专家模型（*MoE*）、路由专家（$E$）与 *Top-$K$* 门控：** 与其每层使用一个庞大的前馈网络（*FFN*），*MoE* 层拥有 $E$ 个较小的 **路由专家（*routed experts*）**（例如 256 个）。一个小型**门控网络（*gating network*）**（`Softmax(W_g x_i)`）为每个 *token* $x_i$ 打分，并仅激活得分最高的 *top-$k$* 个 *experts*（例如 $k=8$），从而在总参数量极大的同时保持极低的单 *token* 数学计算量（***FLOPs***）。
* ***SwiGLU FFN*（`Gate + Up` $\to$ `SiLU` $\to$ `Down`）与残差连接：** 每个 *expert* 是一个神经网络块，依次执行 `Gate` 与 `Up` 线性投影、`SiLU` 激活以及 `Down` 投影。**残差连接**将该层原始输入直接加到输出上。
* **数据并行（*DP*）、张量并行（*TP*）与专家并行（*EP*, $N_{\text{EP}}$）：** ***DP*** 在不同 GPU 上运行独立的注意力 *batch*；***TP*** 跨 GPU 切分矩阵；***EP*** 将 $E$ 个 *experts* 分片到 $N_{\text{EP}}$ 张 GPU 上（每张 GPU 持有 $E / N_{\text{EP}}$ 个 *experts*），因为 256+ 个 *experts* 超出了单台服务器的 ***HBM***（高带宽内存）容量。
* ***FP8*、*BF16*、*FP32* 与缩放因子：** ***FP8***（每数 1 字节）借助小型分块**缩放因子（*scale factors*）**使 *token* 体积比 ***BF16***（每数 2 字节）减半；最终的加权求和通常采用 ***FP32***（4 字节）或 *BF16* 以保证数值精度。

### 2. *All-to-All* 通信与 *DeepEP Kernels*
* **`All-to-All` *Dispatch* 与 *Combine*：** 由于一个 *token* 的 *top-$k$* *experts* 可能位于任意 GPU 上，***Dispatch*** 通过网络将每个 *token* 发送至托管其选中 *experts* 的 GPU，而 ***Combine*** 将 *expert* 输出送回原 GPU 进行加权求和。
* **为何 `ncclAlltoAll` / `ncclAlltoAllv` 会停顿：** NVIDIA 标准集合通信库（***NCCL***）提供用于变长交换的 `ncclAlltoAllv`，但它要求宿主机 CPU 提前知道确切的对等端 *token* 计数——迫使通信开始前必须插入一次额外的 `AllGather` + GPU 到 CPU 的 `cudaMemcpy` 同步停顿。
* ***DeepEP*、节点限制路由（*Node-Limited Routing*）、*NVLink* 与 *RDMA*：** ***DeepEP***（*DeepSeek Expert Parallelism*）用两个 GPU 原生 *kernels* 取代了 *NCCL*。在 *Prefill* 中，它利用**节点限制路由**（限制每个 *token* 至多路由到 $M$ 个服务器节点），通过跨节点 ***RDMA***（直接 *NIC* 到内存的网络传输）向每个目标节点**至多发送 1 份副本**，随后在节点内部通过超高速 ***NVLink*** 就地广播。
* ***IBGDA*（*InfiniBand GPUDirect Async*）、*NVSHMEM*、`RDMA Put`、*WQE*、*Doorbell* 与 *PCIe MMIO*：** 在低延迟 *Decode* 中，*DeepEP* 通过 ***NVSHMEM*** 使用 ***IBGDA***：GPU ***SMs***（流式多处理器）直接通过 ***PCIe MMIO***（内存映射 I/O）构造 *RDMA* 工作描述符（***WQEs***）并敲响 *NIC* 的 ***Doorbell***，彻底绕过宿主机 CPU，将 *token* 直接写入远端 GPU 显存（`RDMA Put`）。

### 3. 负载偏斜、*Capacity Factor* 与无丢弃 *Kernels*
* **辅助负载均衡损失、*Zipfian* 偏斜与掉队者（*Straggler*）：** 训练阶段使用*辅助负载均衡损失*来鼓励均匀使用各 *expert*，但真实推理流量呈现出**齐夫偏斜（*Zipfian skew*）**（少数“热门” *experts* 收到大多数 *token*——例如代码或 JSON 样板语法）。由于 `All-to-All Combine` 是一个同步屏障，所有 GPU 都必须等待最慢的那张 ***straggler*** GPU。
* **容量因子（*Capacity Factor*, $CF$）、*Token* 丢弃与填充浪费：** 早期的 *MoE* 系统将每个 *expert* 的缓冲区上限设为 $CF \times \text{average load}$。较小的 $CF$ 会静默**丢弃（*drops*）**多余 *token*（破坏推理输出）；较大的 $CF$ 会用零**填充（*pads*）**张量（浪费 *HBM*、网络带宽与 *FLOPs*）。
* **无丢弃 *MoE*（*Dropless MoE*）、*MegaBlocks*、`cub::DeviceScan::ExclusiveSum` 与 *Grouped GEMM*：** ***Dropless MoE***（如 *MegaBlocks*）同时避免了丢弃与填充。快速的 GPU 前缀和（`ExclusiveSum`）计算出按本地 *expert ID* 打包 *token* 的连续偏移（`gather`/`scatter`），随后单个持久化 ***Grouped GEMM*** *kernel*（在 ***CUTLASS*** 或 ***Triton*** 中）跨 *SMs* 执行变高矩阵乘法 `(M_e, N, K)`，仅将 `M_e` 向上对齐到 ***Tensor Core*** *tile* 倍数。

### 4. *Expert* 复制与计算/通信重叠
* ***EPLB*（*Expert Parallelism Load Balancer*）、逻辑 *Experts*（$E$）vs. 物理槽位（$S > E$）、*EMA* 与 *LPT* 装箱：** ***EPLB*** 在不丢弃 *token* 的前提下消除了掉队者：它预置额外的**物理 *expert* 槽位**（$S > E$），通过 *token* 计数的**指数移动平均（*EMA*）**追踪热门 *experts*，将热门 *experts* 跨 GPU 复制多份，并使用 ***LPT*（最长处理时间优先）**装箱算法平衡槽位负载。
* ***MFU* 与双微批乒乓（*Two-Batch Overlap* / *TBO*）：** 当 *Tensor Cores* 在 `All-to-All` 期间空等时，***MFU*（模型 *FLOPs* 利用率）**会暴跌。***TBO*** 将一个 *batch* 拆分为 Micro-Batch A 与 B 分布到 **`ComputeStream`** 与 **`CommStream`** 上，使一个微批次在计算注意力/*GEMM* 时，另一个微批次同时通过网络传输。
* ***CUDA Green Contexts*、`sm_count`、`CUDA_DEVICE_MAX_CONNECTIONS` 与 `cudaStreamWaitEvent`：** ***CUDA Green Contexts***（或显式 `sm_count` 网格限制）为 `CommStream` 保留专用的 *SMs*，以免 *GEMM* 饿死通信 *kernel*。设置 `CUDA_DEVICE_MAX_CONNECTIONS >= 8` 防止 CUDA 将 `ComputeStream` 与 `CommStream` 串行化到同一硬件队列上，而 `cudaStreamWaitEvent` 则在 GPU 内部同步两者。

---

## 1. *Expert Parallelism* 与 `All-to-All` 机制

前沿混合专家（*MoE*）架构——如 DeepSeek-V3（总参数 671B，激活 37B，256 个路由 *experts*，*top-$k = 8$*）、Qwen3-235B-A22B 以及 Mixtral-8x22B——将模型容量（总参数量）与每 *token FLOPs* 解耦。然而，以 *FP8* 运行 671B 参数（仅权重就约 671 GB，尚未计入 *KV Cache* 与激活值）依然超过了单台 8x H100 服务器的总 *HBM*（640 GB），必须进行多节点部署。

虽然注意力层可以使用数据并行（*DP*）或张量并行（*TP*），但在每个节点上完整复制 256 个 *experts* 会浪费海量 *HBM*，并在 *Decode* 期间退化为瘦长的 *memory-bound GEMVs*。**专家并行（*Expert Parallelism*, *EP*）** 将 $E$ 个路由 *experts* 跨 $N_{\text{EP}}$ 张 GPU 分片（每 GPU 持有 $E / N_{\text{EP}}$ 个 *experts*）。不同于稠密 PyTorch *MLP* 中 `x`（`[T_local, H]`）的每个 *token* 都乘以同一份本地权重，*EP* 将 *FFN* 块转化为一个**动态的、数据依赖的 `All-to-All` 分布式路由问题**：每个 *token* 必须穿过网络前往持有其选中 *experts* 的特定 GPU，在那里运行 *FFN*，然后再返回。

在将 $E$ 个路由 *experts* 分布到 $N_{\text{EP}}$ 张 GPU（大规模部署中通常 $N_{\text{EP}} = 16, 32, 64$，乃至高达 $320$）的 *MoE* 层中，每张 GPU 处理来自其注意力/*DP* 组的 $T_{\text{local}}$ 个本地 *token*。

### 分布式 *MoE* 四阶段执行周期

1. **门控 / *Top-$K$* 路由：**
   每张 GPU 计算门控 *logits* $s_i = \text{Softmax}(W_g x_i)$，并为每个本地 *token* $x_i \in \mathbb{R}^H$ 选出 *top-$k$* *expert IDs* $\{e_{i,1}, \dots, e_{i,k}\}$ 与权重 $\{g_{i,1}, \dots, g_{i,k}\}$。
2. **`All-to-All` *Dispatch*：**
   每张 GPU 将其 $T_{\text{local}}$ 个 *token* 散射发送给托管所选 *experts* 的远端 GPU。
   * **流量规模：** 若不去重，每个大小为 $H \cdot b_{\text{dtype}}$ 字节的 *token* 至多被发送 $k$ 次——导致每张 GPU 每层发送 $T_{\text{local}} \cdot k \cdot H \cdot b_{\text{dtype}}$ 字节。（在 *Dispatch* *之前*对隐藏状态进行 *FP8* 量化可将链路流量相比 *BF16* 削减 **50%**：例如 $H=7168 \implies$ *FP8* 下仅 $7\text{ KB/token}$ + 约 128 B 缩放因子）。
3. **本地 *Grouped GEMM*（*Expert FFN*）：**
   每张 GPU 针对分配到其本地 $E / N_{\text{EP}}$ 个 *experts* 的全部接收 *token* 执行 *SwiGLU FFN*（`Gate + Up` $\to$ *SiLU* $\to$ `Down`）。
4. **`All-to-All` *Combine*：**
   每张 GPU 将算好的 *expert* 输出向量送回发起 GPU，由发起 GPU 执行加权归约：
   $$y_i = \sum_{j=1}^{k} g_{i,j} \cdot \text{Expert}_{e_{i,j}}(x_i)$$

### 为何标准 `ncclAlltoAll` 会失效以及 *DeepEP* 风格 *Kernels* 如何解决

在 *MoE* 推理中使用通用的 `ncclAlltoAll` / `ncclAlltoAllv`（即 `torch.distributed.all_to_all` 背后的引擎）会带来毁灭性的瓶颈：
* **元数据同步停顿：** 在 *MoE* 中，路由到每个对等 GPU 的 *token* 数量每一步都在动态变化。`ncclAlltoAllv` 要求宿主机 CPU 提前获知确切的 `sendcounts`/`recvcounts`——迫使每层在启动 `AlltoAll` *之前*必须先做一次额外的 `AllGather` + GPU 到 CPU `cudaMemcpy` 同步停顿（等同于每层都在 PyTorch 里调用 `.cpu()`）！
* **缺乏节点级去重：** 如果一个 *token* 的 *top-8 experts* 中有 3 个落在节点 4 上，朴素的 *token* 级 `AlltoAll` 会穿过慢速 *InfiniBand* 网络向节点 4 发送 3 份完全相同的拷贝。
* **宿主机启动与环路延迟：** *NCCL kernel* 启动 + 宿主机代理线程会给每次集合通信增加约 15–30 µs 延迟，这在 *Decode* 期间是不可接受的（$60\text{ 层} \times 2\text{ 次集合通信} = 120$ 次屏障光启动抖动就会烧掉 3.6+ ms）。

***DeepEP*（*DeepSeek Expert Parallelism*）** 用两个专精的 GPU 原生通信 *kernels* 取代了 *NCCL*：

1. **高吞吐 *Kernel*（*Prefill* 与大 *Batch*）：**
   * **分层两级路由（*NVLink* + *RDMA*）：** 与其通过 *InfiniBand* 发送 $k$ 份拷贝，GPU 通过 *RDMA* 向每个不同的目标**节点** **至多发送 1 份** *token* $x_i$ 的拷贝（DeepSeek-V3 强制实施*节点限制路由*，将每个 *token* 限制在 8+ 个节点中的至多 $M = 4$ 个节点内！）。一旦这唯一一份拷贝抵达目标节点的接收 GPU，***NVLink*（450–900 GB/s）**便在节点内部就地将其广播给该节点上托管其他选中 *experts* 的所有对等 GPU。这将跨节点 *RDMA* 带宽需求降低了 **$2\times\text{–}4\times$**。
   * **零宿主机同步：** *Token* 计数通过非对称 *RDMA* 原子操作直接在 GPU 显存中交换，全程无需 CPU 介入。

2. **低延迟 *Kernel*（*Decode*、小 *Batch*）：**
   * 通过 *NVSHMEM* 使用 ***IBGDA*（*InfiniBand GPUDirect Async*）**：GPU *SMs* **直接从 CUDA 线程内部**通过 *PCIe MMIO* 构造 *RDMA WQEs* 并敲响 ConnectX *NIC* 门铃，彻底绕过宿主机 CPU！
   * 将 *FP8* 量化后的 *token* 直接写入远端 GPU 上预分配的非对称逐 *expert* 接收槽位（`RDMA Put` + 原子计数器自增），消除了中间暂存拷贝，跨 32–64 张 GPU 实现了 **~150–200 µs** 的端到端 `All-to-All` 延迟。
   * ***Combine* 量化/精度：** *Combine* 阶段返回 *BF16*（或 *FP32* 累加）向量，以在最终加权求和中保持数值精度。

---

## 2. *Expert* 负载不均衡与掉队者（*Straggler*）物理特性

由于 `All-to-All Combine` 是一个**同步屏障**，*EP* 组中的每一张 GPU 都必须等到最慢的那张 GPU 完成其本地 *Expert GEMMs* 后才能继续：

$$T_{\text{MoE\_step}} = T_{\text{dispatch}} + \max_{r \in \{0 \dots N_{\text{EP}}-1\}} T_{\text{GEMM}}(r) + T_{\text{combine}}$$

理论上，训练阶段的辅助负载均衡损失会鼓励均匀路由（每个 *expert* $\bar{n} = \frac{k \cdot T}{E}$ 个 *token*）。但在**真实推理流量**中，路由呈现出剧烈的**重尾 *Zipfian* 偏斜**：
* **领域与 *Token* 聚类：** 代码库、JSON 模式、多语言提示词或重复样板文本会反复触发特定的专精 *experts*。单个包含 256 个请求的 *batch* 可能会把 40% 的 *token* 发往仅仅 10% 的 *experts*。
* **掉队者放大效应：**
  * 在 ***Prefill*** 中（$T_{\text{global}} = 32,768$，$E = 256$，$k=8 \implies$ 平均 $1,024$ *tokens/expert*）：如果某张“热门” GPU 收到了 4 倍于平均值的负载（其本地 *experts* 收到 $4,096$ 个 *token*，而同伴仅收到 $600$ 个），那 $N_{\text{EP}}-1$ 张同伴 GPU 就会在 *Combine* 屏障处**空闲 75% 的时间**。
  * 在 ***Decode*** 中（每 GPU $B = 64$）：持有冷门 *experts* 的 GPU 可能只收到 $0\text{–}2$ 个 *token*（纯粹在权重读取上 *memory-bandwidth-bound*，只需从 *HBM* 加载 1–2 个 *experts*），而持有多个热门 *experts* 的 GPU 收到的 *token* 会命中其**全部**本地 *experts*，迫使从 *HBM* 完整读取每一个本地 *expert* 矩阵，将 *ITL* 拉高 $2\times\text{–}3\times$。

---

## 3. *Capacity Factor*：*Token* 丢弃 vs. 无丢弃 *Kernels*（*MegaBlocks*）

历史上，分布式 *MoE* 训练（GShard、Switch Transformer）使用静态**容量因子（*Capacity Factor*, $CF$）**来限制掉队者方差：

$$\text{Capacity}_{\text{expert}} = \left\lceil CF \cdot \frac{k \cdot T_{\text{global}}}{E} \right\rceil$$

### 为何固定 *Capacity Factor* 在生产推理中失效

* ***Token* 丢弃（$CF = 1.0\text{–}1.25$）：** 任何超出 $\text{Capacity}_{\text{expert}}$ 路由到 *expert* $e$ 的 *token* 都会被静默**丢弃**（其 *expert* 输出置零，仅通过残差连接）。虽然这封顶了最大 *GEMM* 时间并允许使用固定形状张量，但在推理期间丢弃 *token* 会导致**非确定性的精度退化**（一个请求的输出结果竟然取决于同一 *batch* 里恰好搭进了哪些其他租户的提示词！）。在推理和代码生成中，哪怕丢弃 2% 的 *token* 也会直接破坏语法或数学推导。
* **填充浪费（$CF \ge 2.0$）：** 将 $CF$ 设得足够高以避免丢弃，会迫使每个 *expert* 张量都用零填充至 $\text{Capacity}_{\text{expert}}$，浪费 2 倍 *HBM* 容量、2 倍 *PCIe*/*IB* 传输量以及 2 倍乘零的 *Tensor Core FLOPs*。

### 无丢弃 *MoE Kernels*（*MegaBlocks* 与 *Grouped GEMM*）

在朴素 PyTorch 中，执行变长 *expert batches* 要么需要把每个 *expert* 填充到固定的 3D 张量 `[E_local, Capacity, H]`（浪费 *FLOPs* 与 *HBM*），要么需要在 Python 中运行 `for e in range(E_local)` 循环调用小型 `torch.matmul`（招致沉重的 *kernel* 启动开销）。生产级推理引擎通过 **无丢弃 *MoE* 执行（*Dropless MoE*）** 同时消除了这两个问题：

1. **前缀和重排（`gather` / `scatter`）：**
   给定动态的每 *expert token* 计数 $[c_0, c_1, \dots, c_{E_{\text{local}}-1}]$，快速的 GPU `cub::DeviceScan::ExclusiveSum` 计算出精确的连续起始偏移 `offsets[e]`。*Tokens* 在 *HBM* 中被重排为一个按本地 *expert ID* 排序的稠密、**零填充**打包缓冲区。
2. **变长 *Grouped GEMM*（*MegaBlocks* / *CUTLASS* `GroupedGemm` / *Triton*）：**
   不再启动 $E_{\text{local}}$ 个独立的小型 *GEMM kernels*，也不再填充到统一形状，而是由**单个持久化 *Grouped GEMM kernel*** 跨 GPU 的 *SMs* 调度可变数量的线程块 *tiles* `(M_e, N, K)`——其中 `M_e = c_e` 正是 *expert* $e$ 的精确 *token* 数，仅向上对齐到 *Tensor Core tile* 的整数倍（例如 16 或 64）！
   * **零 *token* 丢弃**（与未批处理推理在数学上严格等价）。
   * **零浪费跨节点通信**（只有实际路由的 *token* 才穿越网络）。
   * **权衡：** 输出缓冲区必须按最坏情况本地累加来预留大小（或由总本地 *batch* $\sum c_e \le k \cdot T_{\text{global}}$ 动态界定），且极端的负载偏斜仍会产生掉队者——这必须通过 ***Expert* 复制**来解决。

---

## 4. 热门 *Experts* 的冗余复制（*EPLB*）

为了在*不*丢弃 *token* 的前提下消除掉队者，像 DeepSeek-V3 这样的系统部署了 ***EPLB*（*Expert Parallelism Load Balancer*）**——将**逻辑 *experts***（$E$）与**物理 *expert* 槽位**（$S > E$）解耦，非常类似于在分布式数据库中将热点分片复制到多台服务器上：

### *EPLB* 工作机制

1. **超额配置的物理槽位：**
   假设模型有 $E = 256$ 个逻辑 *experts* 分布在 $N_{\text{EP}} = 64$ 张 GPU 上。我们不再死板地每 GPU 放 $256 / 64 = 4$ 个 *experts*，而是分配 **$S = 320$ 个物理槽位**（每 GPU 5 个槽位 = 25% 冗余容量）。
2. **工作负载遥测（*EMA* 负载追踪）：**
   *Serving engine* 在一个滑动窗口（例如每 100–1,000 步或每几分钟）内追踪路由到每个逻辑 *expert* $e \in [0, 255]$ 的 *token* 计数的指数移动平均（*EMA*）$w_e$。
3. **冗余副本分配：**
   热门 *experts* 按其负载比例获得多个物理副本。例如，若 *Expert* `e=17` 收到 4 倍平均流量，*EPLB* 就在 4 张不同的 GPU/节点上为 `e=17` 分配 **4 个物理副本**，将单副本负载降回 1 倍。
4. **分层装箱（节点级 $\to$ GPU 级）：**
   *EPLB* 求解一个两阶段均衡划分问题：
   * *阶段 1（跨节点）：* 将逻辑 *expert* 组打包到各个节点上，使节点总流量均衡，并将经常协同激活的 *experts* 放置在一起以充分利用节点限制路由。
   * *阶段 2（节点内）：* 在节点内/跨节点复制最热门的 *experts*，并使用贪心最长处理时间优先（*LPT*）装箱算法将物理槽位分配给单张 GPU，使每张 GPU 的期望 *token* 总数 $\sum_{s \in \text{GPU}_r} \mathbb{E}[c_s]$ 几乎完全一致。
5. ***Dispatch* 期间的副本选择：**
   当一个 *token* 路由至逻辑 *expert* `e=17` 时，*Dispatch kernel* 确定性地（根据源 GPU *rank* 亲和度——若存在节点内副本则优先选择！——或者轮询 / 哈希取模 `num_replicas`）挑选其中一个物理副本，同时平衡**计算负载**与**跨节点 *RDMA* 流量**。

```mermaid
flowchart TD
    Tokens["传入 Token Batch (本地 GPU)"] --> Gate["Router / Top-K 门控 (选择逻辑 Experts)"]
    Gate --> EPLBMap["EPLB 副本选择器 (跨物理槽位的亲和度 / 轮询)"]
    
    subgraph Telemetry["EPLB 控制环 (异步 EMA)"]
        Stats["逐 Expert Token 计数器"] --> Planner["分层贪心装箱器 + 副本放置器"]
        Planner -.->|"周期性权重同步 / 槽位重映射"| EPLBMap
    end

    EPLBMap -->|"逻辑 e=17 (热门) 拆分至 4 个副本"| Dispatch["DeepEP All-to-All Dispatch (NVLink + IBGDA RDMA)"]

    subgraph EPCluster["EP 集群 (物理 Expert 槽位 S > E)"]
        subgraph GPU0["GPU 0"]
            S0["槽位 0: Expert 17 (副本 A)"]
            S1["槽位 1: Expert 42"]
        end
        subgraph GPU1["GPU 1"]
            S2["槽位 2: Expert 17 (副本 B)"]
            S3["槽位 3: Expert 99"]
        end
        subgraph GPUN["GPU N"]
            S4["槽位 4: Expert 17 (副本 C)"]
            S5["槽位 5: Expert 201"]
        end
    end

    Dispatch --> GPU0
    Dispatch --> GPU1
    Dispatch --> GPUN

    GPU0 --> GEMM0["Dropless Grouped GEMM"]
    GPU1 --> GEMM1["Dropless Grouped GEMM"]
    GPUN --> GEMMN["Dropless Grouped GEMM"]

    GEMM0 --> Combine["DeepEP All-to-All Combine (加权求和)"]
    GEMM1 --> Combine
    GEMMN --> Combine
    Combine --> Out["层输出隐藏状态"]
```

---

## 5. 计算 / 通信重叠：双微批乒乓（*Dual-Microbatch Ping-Pong*）

即便采用了 *DeepEP* 与 *EPLB*，跨节点网络上的 `All-to-All Dispatch` 与 `All-to-All Combine` 依然会消耗可观的挂钟时间（约占未流水线化单层步长的 30–50%）。在朴素顺序执行中：

```text
[ Attention ] -> [ AllToAll Dispatch (Tensor Cores 空闲!) ] -> [ Expert GEMM ] -> [ AllToAll Combine (Tensor Cores 空闲!) ]
```

在 `Dispatch` 与 `Combine` 两段期间，**100% 的 *Tensor Cores* 都在空转**，令模型 *FLOPs* 利用率（*MFU*）暴跌。

### 双微批乒乓流水线（*Two-Batch Overlap* / *TBO*）

由 **DeepSeek-V3** 首创（并被 SGLang/vLLM *TBO* 采纳），系统将传入的 `[B, H]` *token batch* 沿 *batch*/序列维度拆分为**两个独立的微批次：Micro-Batch A 与 Micro-Batch B（各自为 `[B/2, H]`）**，并在两条 *CUDA streams*（`ComputeStream` 与 `CommStream`）上并发执行，使 *NIC* 传输一个微批次的同时 *Tensor Cores* 正在计算另一个微批次：

1. **阶段 1（*Prefill*/*Decode* 起始）：** `ComputeStream` 执行 Micro-Batch A 的 **Attention**。
2. **阶段 2（*Ping*）：** `CommStream` 通过 *NVLink*/*RDMA* 发起 **Micro-Batch A 的 `All-to-All Dispatch`**，**与此同时** `ComputeStream` 执行 **Micro-Batch B 的 Attention**。
3. **阶段 3（*Pong*）：** 一旦 A 的 *Dispatch* 抵达，`ComputeStream` 执行 **Micro-Batch A 的 *Expert Grouped GEMM***，**与此同时** `CommStream` 发起 **Micro-Batch B 的 `All-to-All Dispatch`**。
4. **阶段 4（流水线稳态）：** `CommStream` 发起 **Micro-Batch A 的 `All-to-All Combine`**（一旦合并完成即接续 A 的第 $l+1$ 层注意力），**与此同时** `ComputeStream` 执行 **Micro-Batch B 的 *Expert Grouped GEMM***！

### 实现真正重叠的硬件约束

* ***SM* 划分（避免 *Kernel* 饿死）：** *DeepEP* 通信 *kernels* 仍需要占用少量 GPU *SMs*（H100 的 132 个 *SMs* 中通常约 16–24 个 *SMs*）来执行 *FP8* 打包、*NVLink* 拷贝与 *RDMA* 门铃敲响。如果并发的 *Grouped GEMM* 抢占了全部 132 个 *SMs*，通信 *kernel* 就会卡住等待 *SM* 槽位——彻底毁掉重叠！生产级引擎会限制 *GEMM* 的 *SM* 占用（通过 ***CUDA Green Contexts*** 或在 *CUTLASS*/*Triton* 中显式设置 `sm_count` 网格上限，例如为 `CommStream` 保留 20 个 *SMs*，为 `ComputeStream` 分配 112 个 *SMs*）。
* **防止流串行化（`CUDA_DEVICE_MAX_CONNECTIONS`）：** 设置 `CUDA_DEVICE_MAX_CONNECTIONS=1`（常用于训练以严格保持 `AllReduce` 顺序）会把不同的 *CUDA streams* 串行化到同一个硬件工作队列中，**直接破坏重叠**。分离式/*MoE* 推理需要多连接队列（`>= 8`）以及在 `ComputeStream` 与 `CommStream` 之间显式使用 CUDA 事件（`cudaStreamWaitEvent`）。
* **注意力前置 *MoE* 的权重与激活权衡：** 拆分为两个微批次会使每个微批次的 *GEMM* $M$ 维度减半；因此 *TBO* 在 ***Prefill*** 与 **大 *batch Decode***（$B \ge 64$）时能提升吞吐（此时减半 $M$ 仍能让 *Tensor Cores* 饱和），而在极小 *batch size*（$B \le 8$）时应优先使用单 *batch* 低延迟 `IBGDA`，以避免从 *HBM* 重复读取两遍 *GEMM* 权重！

```mermaid
sequenceDiagram
    autonumber
    participant Comp as "ComputeStream (112 SMs: Tensor Cores)"
    participant Comm as "CommStream (20 SMs: DeepEP NVLink + IBGDA)"
    participant Net as "互联结构 (NVSwitch + IB RDMA)"

    Note over Comp,Net: 采用双微批乒乓的第 l 层执行
    Comp->>Comp: MicroBatch A: Attention + Gate (第 l 层)
    
    par 重叠槽 1: Dispatch A 同时计算 Attn B
        Comp->>Comp: MicroBatch B: Attention + Gate (第 l 层)
    and
        Comp-->>Comm: 通知 A 已就绪可 Dispatch
        Comm->>Net: MicroBatch A: AllToAll Dispatch
    end

    par 重叠槽 2: Expert GEMM A 同时 Dispatch B
        Net-->>Comp: MicroBatch A tokens 已抵达
        Comp->>Comp: MicroBatch A: Dropless Grouped GEMM (Experts)
    and
        Comp-->>Comm: 通知 B 已就绪可 Dispatch
        Comm->>Net: MicroBatch B: AllToAll Dispatch
    end

    par 重叠槽 3: Combine A 同时计算 Expert GEMM B
        Comp-->>Comm: 通知 A expert 输出已就绪
        Comm->>Net: MicroBatch A: AllToAll Combine
    and
        Net-->>Comp: MicroBatch B tokens 已抵达
        Comp->>Comp: MicroBatch B: Dropless Grouped GEMM (Experts)
    end

    par 重叠槽 4: 第 l+1 层 Attn A 同时 Combine B
        Net-->>Comp: MicroBatch A 已合并 -> 第 l+1 层 Attention
        Comp->>Comp: MicroBatch A: Attention + Gate (第 l+1 层)
    and
        Comp-->>Comm: 通知 B expert 输出已就绪
        Comm->>Net: MicroBatch B: AllToAll Combine
    end
```

---

> **页面导航：** [上一篇：03 — KV 状态传输](./03-kv-state-transport.md) | [关卡 9 目录](./README.md) | **下一篇：** [05 — 集群规模测算与 P/D 比例](./05-cluster-sizing-and-pd-ratio.md)
