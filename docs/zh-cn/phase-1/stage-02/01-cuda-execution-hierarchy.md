# 01 — CUDA 执行层级

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 下一篇：[02 — GPU 显存层级](./02-gpu-memory-hierarchy.md)

---

本文档解释 NVIDIA GPU 如何组织并调度成千上万个并行任务——从程序员编写的代码一直下探到实际执行它的硅芯片硬件。理解这一执行层级是诊断大语言模型（*LLM*）推理为何停顿或让硬件空转的关键。

## 核心概念与术语

本指南中使用的所有技术术语、缩写、硬件单元与推理概念均按依赖顺序定义如下：

* **GPU（图形处理器）与 *Kernel*：** **GPU** 是一种包含数千个简单算术通道的处理器，旨在同时对大量数据元素运行同一个程序。***Kernel*** 则是编写用于跨数千个 GPU 工作单元并行执行的函数。
* ***Host* vs. *Device*：** ***Host*（主机）**指 CPU 及其主系统内存（RAM）；***Device*（设备）**指 GPU 及其专用显存。
* ***CUDA*（*Compute Unified Device Architecture*）与 *CUDA C++*：** NVIDIA 的并行计算平台及用于编写、编译和发射 GPU *kernels* 的 C++ 语言扩展。
* ***PTX ISA*、`nvcc`、`ptxas` 与 *SASS*：** ***ISA*（指令集架构）**是处理器所能理解的正式指令集合。***PTX*（*Parallel Thread Execution*）**是 NVIDIA 与具体硬件无关的虚拟汇编语言。编译器 **`nvcc`** 将 CUDA C++ 翻译为 PTX，汇编器 **`ptxas`** 再将 PTX 编译为 ***SASS*（*Streaming Assembler*）**，即特定 GPU 芯片真正执行的二进制机器指令。
* **计算能力（*Compute Capability*, `cc`）：** 一个版本号（如 Hopper H100 的 `cc 9.0` 或 Volta 的 `cc 7.0`），用于标识 NVIDIA GPU 的硬件代际与所支持的特性。
* ***SM*（流式多处理器，*Streaming Multiprocessor*）与 *GPC*（图形处理簇，*Graphics Processing Cluster*）：** ***SM*** 是 GPU 内部一个独立、自包含的处理复合体（例如 H100 GPU 拥有 132 个 *SMs*）。***GPC*** 是更高层级的硬件分组，将芯片上的多个 *SMs* 捆绑在一起。
* **寄存器（*Register*）与寄存器文件（*Register File*）：** **寄存器**是片上最快、最小的存储槽位，直接在 *SM* 内部保存单个 32 位数值。**寄存器文件**是 *SM* 内部所有 32 位寄存器的总池（H100 上每 *SM* 拥有 65,536 个寄存器）。
* ***SRAM*、共享内存（*Shared Memory*, *SMEM*）、L1/L2 缓存与指令缓存（*I-cache*）：** ***SRAM*（静态随机存取存储器）**是直接蚀刻在处理器硅片上的超高速存储器。每个 *SM* 拥有一块由***SMEM***（程序员显式管理的快速暂存器）与 **L1 数据缓存**（硬件自动管理的近期数据读取缓存）共享的 *SRAM* 池。**L2 缓存**是跨*所有* *SMs* 共享的更大容量片上缓存。**指令缓存（*I-cache*）**在每个 *SM* 内部保存近期取指的 *SASS* 指令。
* **全局内存（*Global Memory*）、局部内存（*Local Memory*）与 *HBM3*（高带宽内存 3）：** **全局内存**是所有 *SMs* 均可访问的 GPU 主大容量显存池，物理上由片外 ***HBM3***（3D 堆叠内存芯片）构成。**局部内存**是线程私有的溢出存储，物理上同样位于片外 *HBM3* 中（缓存在 L1/L2 中）。
* ***Thread*、*Thread Block*（*CTA*）、*Grid* 与 *Stream*：**
  * ***Thread*（线程）**是最小的执行单元：一条拥有各自线程索引和私有寄存器的独立指令序列。
  * ***Thread Block*（线程块）**——在 PTX 中正式称为 ***CTA*（协同线程阵列，*Cooperative Thread Array*）**——是一组在单个 *SM* 上共同运行的线程（最多 1,024 个），它们可以共享 *SMEM* 并互相同步。
  * ***Grid*（网格）**是单次 *kernel* 调用（`kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>`）所发射的全部 *Thread Blocks* 的集合。
  * ***Stream*（流）**是一个有序的 GPU 命令队列（包含 *kernels* 与内存拷贝），队列内命令按顺序执行。
* ***Thread Block Cluster* 与协作网格发射（*Cooperative Grid Launch*）：** ***Thread Block Cluster***（Hopper+）是一组保证在相邻 *SMs* 上同时运行的 *CTAs*，使它们能够直接协同。**协作网格发射**（`cudaLaunchCooperativeKernel`）是一种特殊的发射模式，允许整个 *Grid* 中的所有 *CTAs* 进行全局同步。
* ***GigaThread Engine*：** GPU 的全局硬件工作分派器，负责将 *Grid* 中的 *Thread Blocks*（*CTAs*）分配到拥有足够空闲资源的 *SMs* 上。
* ***Warp*、*Lane* 与 *SM Sub-Partition*：** ***Warp*** 是一个由 **32 个连续线程**组成的硬件组，在 *SM* 内部共同执行。*warp* 内的每个线程位置（$0 \dots 31$）称为一个 ***Lane***。每个 *SM* 被划分为 4 个 ***SM Sub-Partitions***（处理块），每个子分区拥有自己的 ***Warp Scheduler***（挑选下一个运行哪个 *warp* 的硬件）与 ***Dispatch Unit***（将指令送入执行流水线的硬件）。
* **程序计数器（*PC*）、*SIMD* 与 *SIMT*：** **程序计数器（*PC*）**追踪下一条待执行指令的内存地址。***SIMD*（单指令流多数据流，用于 `__m512` 等 CPU 向量寄存器）**在单个 *PC* 下将多个标量打包进一个宽向量寄存器。***SIMT*（单指令流多线程，用于 GPU）**允许程序员为单个线程编写标量代码，而硬件自动将 32 个线程分组为一个共享取指和译码的 *warp*。
* ***ALU*、*CUDA Core*、*FP32*、*INT32*、*Tensor Core*、*SFU*、*LSU* 与 *MIO Queue*：**
  * ***ALU*（算术逻辑单元）/ *CUDA Core*：** 执行标量数学与逻辑运算的硬件电路（例如 **FP32** = 32 位浮点；**INT32** = 32 位整数；`FFMA` = 融合乘加；`FADD` = 浮点加；`ISETP` = 整数比较；`BRA` = 分支跳转）。
  * ***Tensor Core*：** *SM* 上专用的矩阵乘法硬件单元。
  * ***SFU*（特殊函数单元，*Special Function Unit*）：** 专用于 `exp2`（以 2 为底的指数）和 `rsqrt`（平方根倒数）等超越函数的硬件。
  * ***LSU*（加载/存储单元）与 *MIO*（内存输入/输出）队列：** ***LSU*** 执行内存读写（`LDG` = 全局加载、`LDS` = 共享内存加载、`STS` = 共享内存存储、`ldmatrix` = 从 *SMEM* 加载矩阵分块）。***MIO*** 是向 *SMEM*、常量/纹理内存以及 *SFU* 供数的硬件 FIFO（先进先出）队列。
* ***Active Mask*、*Warp Divergence*、*Predication* 与独立线程调度（*ITS*）：**
  * ***Active Mask*（`__activemask()`）：** 一个 32 位的位掩码，指示 *warp* 中的 32 个 *lanes* 哪些在当前指令中处于激活状态。
  * ***Warp Divergence*（线程束分化）：** 当同一 *warp* 中的线程在 `if/else` 分支处走向不同路径时发生。
  * ***Predication*（谓词执行）：** 一种无分支技术，每个 *lane* 设置一个 1 位**谓词寄存器**（`P0`），并同时执行两条路径，但在未激活 *lanes* 上抑制寄存器写回。
  * ***ITS*（独立线程调度，*Independent Thread Scheduling*）：** 在 Volta（`cc >= 7.0`）中引入，*ITS* 为每个 *lane* 赋予独立的 *PC* 与调用栈，使得分化后的线程可以交错执行并使用 *warp* 内锁（`atomicCAS` = 原子比较并交换）而不会死锁，由**汇聚屏障（*Convergence Barriers*，`BSSY`/`BSYNC`）**及 *warp* 同步原语（`__shfl_sync`、`__ballot_sync`、`__shfl_down_sync`、`__reduce_add_sync`）协同控制。
* **硬件屏障（`__syncthreads()`、`bar.sync`、`mbarrier`）：** 同步点，*CTA* 内的线程在此暂停等待，直到所有参与线程（对于 Hopper 的 `mbarrier`，则是异步内存拷贝）完成为止。
* ***Occupancy*、*ILP*、*IPC*、*Scoreboard* 与 *RAW* 依赖：**
  * ***SM Occupancy*：** *SM* 上驻留的 *warps* 数与 *SM* 最大 *warp* 容量之比。
  * ***ILP*（指令级并行）：** 来自同一 *warp* 的多条相互独立的指令无需互相等待即可同时执行（常通过 `#pragma unroll` 循环展开来提高）。
  * ***IPC*（每周期指令数）：** 每个时钟周期平均发射的指令条数。
  * ***Scoreboard* 与 *RAW*（写后读）依赖：** 硬件 **scoreboard** 追踪在途指令；当一条指令必须等待前序指令完成寄存器写入后才能读取该寄存器时，即发生 **RAW 依赖**。
* ***Nsight Compute*（`ncu`）与停顿计数器：** **`ncu`** 是 NVIDIA 的离线 *kernel* 剖析器，报告精确的每周期 *warp* 停顿原因（`stall_long_scoreboard`、`stall_short_scoreboard`、`stall_wait`、`stall_barrier`、`stall_math_pipe_throttle`、`stall_mio_throttle`、`stall_drain`、`stall_no_instruction`、`stall_not_selected`）。
* **LLM 推理与数据搬运术语：**
  * ***Prefill* vs. *Decode*：** ***Prefill*** 并行处理所有输入 *prompt tokens*（计算密集型）；***Decode*** 每次生成一个输出 *token*（显存带宽密集型）。
  * ***Continuous Batching* / *Ragged Batches*：** 将不同 *prompt* 长度的请求动态打包进同一个 GPU *batch*。
  * ***FlashAttention* / *FlashDecoding* / *PagedAttention*（*split-K*）：** 分块注意力算法，将中间数据保留在 *SRAM* 中，并跨 *CTAs* 切分长序列（***split-K***）以减少 *HBM* 流量和尾延迟。
  * **量化（*FP8* / *FP4*）、*Softmax* 与 *FLOP/s*：** **量化**以更低精度（8 位 `FP8`、4 位 `FP4`）存储数值以削减显存流量；***Softmax*** 将原始得分转换为概率分布；***FLOP/s*** 为每秒浮点运算次数。
  * **`cp.async`、*TMA*（*Tensor Memory Accelerator*）与 *WMMA*：** 异步硬件拷贝机制（Ampere 上的 `cp.async`，Hopper 上的 `TMA`），无需停顿线程即可将分块从 *HBM/L2* 搬运至 *SMEM*；***WMMA*** 指 *Warp* 矩阵乘加 *Tensor Core* 操作。
  * ***Warp Specialization*：** 在同一个 *CTA* 内部分配生产者 *warps*（负责加载数据）和消费者 *warps*（负责执行计算）。

---

## 1. 软件抽象 vs. 硬件拓扑

当你在 PyTorch 中对 GPU 张量调用 `y = x + 1` 或 `torch.matmul(A, B)` 时，Python 解释器本身并不会遍历元素。相反，PyTorch 会向 GPU 分派一个已编译的 **CUDA *kernel***。在该 *kernel* 内部，程序员为单个工作单元（***Thread***）编写逻辑，并同时发射数百万个该工作单元的副本。

为了确保完全相同的已编译 *kernel* 无需修改即可在 28 个 *SM* 的笔记本 GPU 和 132 个 *SM* 的 H100 数据中心 GPU 上运行，CUDA 通过三级软件层级——***Grid***、***Thread Block*（*CTA*）** 与 ***Thread***——将算法并行度与物理核心数量解耦。GPU 硬件在运行时动态地将这些软件单元映射到 **流式多处理器（*SMs*）**、***SM Sub-Partitions*** 和 ***Warps*** 上：

| 软件概念 | 硬件映射 | 架构约束（Hopper H100 / cc 9.0） |
| :--- | :--- | :--- |
| ***Grid*** | 整个 GPU（跨越所有 *GPCs* 与 *SMs*） | 最大网格维度：$(2^{31}-1, 65535, 65535)$ 个块 |
| ***Thread Block*（*CTA*）** | 分配给单个 ***SM***（在该 *SM* 上运行直至完成） | 最多 $1024$ 线程/块；每 *SM* 最多 $32$ 个驻留块 |
| ***Warp***（32 线程） | 分配给单个 ***SM Sub-Partition***（*Warp Scheduler*） | 固定硬件宽度 $32$ 线程；每 *SM* 最多 $64$ 个驻留 *warps* |
| ***Thread*** | *Warp* 内的一个 ***Lane***（$0 \dots 31$） | 每线程最多 $255$ 个 32 位寄存器 |

> **关于 *CTA*（*Cooperative Thread Array*）的说明：** 在 NVIDIA PTX ISA 术语中，*Thread Block* 正式称为 ***CTA***。同一个 *CTA* 内的所有线程都可以通过快速硬件屏障（`__syncthreads()` / `bar.sync`）进行同步，并共享低延迟片上 *Shared Memory*（*SRAM*）。位于*不同* *CTAs* 中的线程在 *kernel* 执行期间无法安全地通过全局内存锁互相同步（否则有死锁风险），除非使用 Hopper ***Thread Block Clusters*** 或协作网格发射（`cudaLaunchCooperativeKernel`）。

### *Grid* $\to$ *Block* $\to$ *Warp* $\to$ *Thread* 向 *SMs* 的映射

将这一层级对应到 PyTorch 心智模型：若一个形状为 `[M, N]` 的 `torch.Tensor` 存放在片外**全局内存（*HBM*）**中，矩阵乘法 *kernel* 会将输出张量划分为 `[B_m, B_n]` 个分块（*tiles*）。每个 ***Thread Block*（*CTA*）**计算一个输出分块，使用片上 ***Shared Memory*（*SMEM*）**作为快速本地暂存数组来中转输入分块，并使用**寄存器**作为私有标量变量来累加部分和。覆盖所有分块的全部 *CTAs* 集合共同构成了 ***Grid***。

当通过 `kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(...)` 发射 *kernel* 时，***GigaThread Engine***（GPU 的全局硬件工作分派器）会遍历 *Grid* 中的 *CTAs*，并将它们分配给在四个维度上均拥有足够空闲硬件资源的 *SMs*：
1. ***Warp* 槽位**（可用 *warps* $\ge \lceil \text{threads\_per\_block} / 32 \rceil$）。
2. ***Block* 槽位**（至少 1 个 *CTA* 槽位可用）。
3. **寄存器**（*SM* 的 65,536 个寄存器文件中拥有足够的空闲寄存器满足该块需求）。
4. ***Shared Memory***（*SM* 的统一 L1/*SMEM* 池中拥有足够的动态 + 静态 *SMEM* 字节数）。

一旦 *CTA* 被放置到某个 *SM* 上，它**绝不会迁移**到另一个 *SM*——它会持有分配给自己的寄存器与 *SMEM*，并在该 *SM* 上运行至结束。在 *SM* 内部，*CTA* 立即被划分为每组 32 个连续线程的 *warps*，按 `linear_tid` 线性编号：

$$\text{linear\_tid} = t_x + t_y \cdot B_x + t_z \cdot (B_x \cdot B_y)$$

$$\text{warp\_id} = \left\lfloor \frac{\text{linear\_tid}}{32} \right\rfloor, \qquad \text{lane\_id} = \text{linear\_tid} \bmod 32$$

如果 `threads_per_block` 不是 $32$ 的整数倍（例如 $100$ 个线程），*SM* 仍然会分配 $\lceil 100 / 32 \rceil = 4$ 个 *warps*（$128$ 个硬件通道），而最后一个 *warp* 的第 $4 \dots 31$ 号通道将被永久屏蔽（`inactive`），白白浪费计算槽位。**经验法则：** 务必将 `blockDim.x`（或每块总线程数）配置为 $32$ 的倍数——理想情况下为 $128$、$256$ 或 $512$。

```mermaid
flowchart TD
    G["Kernel Grid (例如 1056 个 Thread Blocks / CTAs)"] --> GTE["GigaThread Engine (全局工作分派器)"]
    GTE -->|"根据空闲 Warps, Regs, SMEM 分配 CTAs"| SM0["SM 0 (H100 共 132 个 SMs 之一)"]
    GTE -->|"轮询 / 负载均衡"| SM1["SM 1 .. SM 131"]

    subgraph SM_Detail["SM 0 内部 (最多 64 个驻留 Warps / 2048 线程)"]
        CTA0["驻留 CTA A (256 线程 = 8 Warps)"]
        CTA1["驻留 CTA B (256 线程 = 8 Warps)"]
        SP0["Sub-Partition 0: Warp Scheduler 0 + Dispatch"]
        SP1["Sub-Partition 1: Warp Scheduler 1 + Dispatch"]
        SP2["Sub-Partition 2: Warp Scheduler 2 + Dispatch"]
        SP3["Sub-Partition 3: Warp Scheduler 3 + Dispatch"]

        CTA0 -->|"Warps 0, 4"| SP0
        CTA0 -->|"Warps 1, 5"| SP1
        CTA0 -->|"Warps 2, 6"| SP2
        CTA0 -->|"Warps 3, 7"| SP3
        CTA1 -->|"跨 Sub-Partitions 分布"| SP0
        CTA1 -->|"跨 Sub-Partitions 分布"| SP1
    end

    SM0 --> SM_Detail
    SP0 --> W0["Warp 0: 32 线程 (Lanes 0..31) 以 SIMT 执行"]
```

### 对 LLM 推理的物理影响

* **波次量化效应（*Wave Quantization*）：** NVIDIA H100 SXM5 拥有 **132 个 *SMs***。把 GPU 上每一轮并发执行的 *CTAs* 想象成一个“波次（*wave*）”。如果某个 *decode kernel* 发射了 $133$ 个 *CTAs* 的网格，而每个 *CTA* 恰好占满一整颗 *SM*（即 1 CTA/SM），那么前 $132$ 个 *CTAs* 会在 **Wave 1** 中并发运行，而最后那 $1$ 个 *CTA* 则在 **Wave 2** 中独自运行，期间 $131$ 个 *SMs*（**GPU 的 $99.2\%$**）完全闲置！仅增加了 $0.75\%$ 的工作量，延迟却几乎翻倍！在 PyTorch/TensorRT-LLM 中，这就是为什么选择能产生接近 $132$ 整数倍网格数的 *batch sizes*、张量并行切分或分块大小（例如 $132, 264, 528$），往往会带来延迟阶梯式骤降的原因。
* **变长 *Batches* 中的尾延迟：** 由于 *Grid* 必须等到最慢的那个 *CTA* 完成才算结束，跨 *CTAs* 的工作负载不均衡会造成严重的尾延迟。在不规则的 *continuous batching* 中，如果 *CTA* $k$ 处理长度为 $4096$ 的 *prompt*，而其他 *CTAs* 处理长度为 $128$ 的 *prompts*，最长的那个 *CTA* 就会钉死自己的 *SM* 槽位并拖慢整个 *kernel* 的完成时间（除非像 ***FlashDecoding*** / ***PagedAttention* split-K** 那样跨序列分块切分任务）。

---

## 2. *SIMT* 执行模型

传统 CPU 核心针对**单线程低延迟**优化：它将绝大部分硅片面积花在大容量缓存、分支预测器和乱序执行缓冲区上，以使单条指令流跑得尽可能快。GPU 则做出了截然相反的架构权衡，追求**大规模并行吞吐量**：它剥离了沉重的每线程控制逻辑，并在 32 个线程之间共享同一个取指和译码单元。

CPU 执行 ***SIMD***（单指令流多数据流）：软件显式地将 $8$ 或 $16$ 个标量打包进宽向量寄存器（`__m512`，概念上类似于微小的定长 NumPy 向量），并在单个程序计数器（*PC*）下执行一条向量指令。GPU 执行 ***SIMT***（单指令流多线程）：软件从*单个标量线程*的视角编写，拥有自己的线程索引（`threadIdx.x`）、寄存器和控制流，而硬件动态地将 $32$ 个线程分组为一个共享取指/译码带宽的 ***Warp***。

*SIMT* 的关键架构特性：
1. **摊销控制逻辑：** 每 $32$ 条执行通道只需 $1$ 套取指、译码与依赖检查单元，从而将远多得多的芯片面积献给 *ALUs* 和 *Tensor Cores*，而非分支预测器或乱序重排序缓冲区。
2. **线程私有寄存器，共享指令流：** 每个 *lane* $i \in [0, 31]$ 拥有私有的 32 位寄存器（`R0`、`R1`、...），因此一条 `ADD R2, R0, R1` 在一个发射周期内即可在 $32$ 组不同的寄存器上完成 $32$ 次独立加法。
3. **32 位活动掩码（*Active Mask*）：** 在任意周期，*warp* 都携带着一个 32 位的位掩码（`active_mask`，在 CUDA C++ 中可通过 `__activemask()` 查询），指示 $32$ 个线程中哪些针对当前发射的指令处于激活状态。

---

## 3. *Warp Divergence*、*Active Masks* 与独立线程调度

### Pre-Volta *SIMT* 栈 vs. Volta+ 独立线程调度

在 Python 或 CPU C++ 中，执行 `if/else` 分支的两个线程各自在独立的核心上运行。然而在 GPU *warp* 内部，全部 $32$ 个线程每个周期共享同一个指令发射槽位。当同一 *warp* 内的线程对依赖数据的分支（`if (cond) { A } else { B }`）求值结果不同时——例如 `if (x[tid] > 0)` 中一半元素为正、一半为负——就会发生 **线程束分化（*warp divergence*）**。由于 *warp* 一次只能发射一条指令流，硬件必须屏蔽掉未激活通道并串行化执行两条路径。

* **Pre-Volta（Kepler、Maxwell、Pascal — `cc` $\le 6.x$）：** *warp* 内的所有 $32$ 个线程共享**单个程序计数器（*PC*）**和一个硬件 ***SIMT Divergence Stack***（存放 `(reconvergence_PC, active_mask)`）。发生分化时，硬件将 `else` 路径压入栈中，完整执行 `if` 路径直到直接后支配（*post-dominator*）汇聚点，然后再弹出并执行 `else` 路径。因此，处于不同分支上的线程**永远无法交错执行**——如果一个线程在 `while (atomicCAS(...))` 循环中自旋等待*同一个* *warp* 内的另一个线程释放锁，GPU 就会直接**死锁**。
* **Volta 及更新架构（Volta、Turing、Ampere、Ada、Hopper、Blackwell — `cc` $\ge 7.0$）：** NVIDIA 引入了**独立线程调度（*ITS*, *Independent Thread Scheduling*）**。硬件为全部 $32$ 个 *lanes* 分别维护**每线程 *PC* 与每线程调用栈/状态**。
  * *warp* 调度器可以在子 *warp* 指令粒度上交错执行已分化的子组（保证 *warp* 内锁/互斥量的向前推进）。
  * 正因线程可能会偏离锁步状态，在 `cc` $\ge 7.0$ 上**隐式 *warp* 同步编程**（不加屏障就假定线程 $0..31$ 始终处于同一 *PC*）是非法的。诸如 `__shfl_sync(mask, ...)` 和 `__ballot_sync(mask, ...)` 等原语必须传入显式 `mask`，并通过 `ptxas` 生成的**汇聚屏障指令（`BSSY` / `BSYNC`）**完成硬件重汇聚。

### *Predication* vs. 分化串行化惩罚

CUDA 编译器（`nvcc` / `ptxas`）在面对分化分支时会在两种代码生成策略之间抉择：

1. **谓词执行（*Predicated Execution*，无分支掩码）：**
   对于简短的分支体（通常 $\le 4$–$8$ 条指令，且不含嵌套循环或内存屏障），`ptxas` 完全避免跳转指令。它为每个线程计算一个 1 位的**谓词寄存器**（`P0`），并用 `@P0` 或 `@!P0` 标记指令：
   ```text
   ISETP.GT.AND P0, PT, R2, 0, PT   ; P0 = 每个 lane 的 (R2 > 0)
   @P0  FFMA R4, R2, R3, R4         ; 由整个 warp 执行；!P0 的 lanes 抑制寄存器写回
   @!P0 FADD R4, R2, 1.0            ; 由整个 warp 执行；P0 的 lanes 抑制寄存器写回
   ```
   * **代价：** 总周期数 = $|\text{if}| + |\text{else}|$ 条指令，零分支/重汇聚开销，不扰乱指令缓存。即使 $100\%$ 的 *lanes* 都走 `P0`，`!P0` 指令依然会占用一个发射槽位。

2. **分化分支与串行化：**
   对于庞大的分支体或各 *lane* 迭代次数不同的循环，编译器生成条件分支指令（`@P0 BRA`）。硬件先执行路径 A 的激活子组（`mask = 0x0000FFFF`），此时路径 B 的 *lanes* 被屏蔽；随后切换至路径 B（`mask = 0xFFFF0000`），此时路径 A 的 *lanes* 被屏蔽。
   * **最坏情况串行化惩罚：** 在 32 路 `switch (threadIdx.x % 32)` 中，若每个 *lane* 执行长度为 $L$ 的不同代码路径，*warp* 必须发射 $32 \times L$ 个指令周期，而执行通道的利用率仅有 $1/32 = 3.125\%$——**吞吐量直接暴跌 $32\times$**。
   * **LLM 推理中的循环次数分化：** 假设一个 *warp* 在稀疏/不规则 *kernel* 中处理 $32$ 个 *tokens*，其中 $31$ 个 *tokens* 在 $10$ 次迭代后完成，而 $1$ 个 *token* 迭代了 $1000$ 次。全部 $32$ 个 *lane* 槽位都将被迫在 *SM* 上占据整整 $1000$ 次迭代，效率跌至 $1/32$！

### LLM *Kernels* 中的实用缓解手段

* **统一 *Warp* 控制流：** 确保分支条件仅依赖于 `warp_id` 或 `blockIdx` 而非 `lane_id`（例如以**分块粒度**进行因果注意力掩码——在 FlashAttention 中直接跳过对角线上方整块 $64 \times 64$ 的 key/value 分块，而非逐线程做分支判断）。
* ***Warp* 级原语：** 用 `__shfl_down_sync(0xffffffff, val, offset)` 或 `__reduce_add_sync`（`cc 8.0+`）替代 *warp* 内部的共享内存归约，使全部 $32$ 个线程遵循完全一致的控制流。

---

## 4. 零开销上下文切换与 *Warp* 调度

在 CPU 上，从 Thread A 切换到 Thread B 代价高昂：操作系统必须陷入内核态，将数十个寄存器保存到主存（RAM），再加载 Thread B 的状态——耗时数百至数千纳秒。为了在不切换线程的情况下隐藏内存延迟，CPU 依赖数 MB 乃至数百 MB 的巨型缓存。

GPU 采取了相反的路径：它们使用极小的缓存，转而在**每个 *SM* 上同时驻留数十个 *warps***，并在**每一个时钟周期执行零开销的 *warp* 上下文切换**。每当 Warp 0 因等待来自 HBM（约 ~400 周期之外）的数据而停顿时，*SM* 在紧接着的下一个时钟节拍立即发射 Warp 1 的指令，让算术单元在 Warp 0 的内存请求穿越芯片期间保持忙碌。

### 为何上下文切换耗费零周期

*SM* 的寄存器文件（**256 KB = 每 *SM* 65,536 个 32 位寄存器**）在 *CTA* 发射时即被**静态切分**给所有驻留 *warps*。你可以将其想象为给每个驻留 *warp* 预先分配好一张永久接好线的专属办公桌，而不是共用一张桌子并在每次换人时打包/拆包。由于每个驻留 *warp* 的寄存器、谓词与 *PCs* 在整个 *CTA* 生命周期内都物理接线驻留在 *SM* 硅片中：
* 从 Warp $3$ 切换到 Warp $17$ 需要**零内存拷贝**和**零寄存器保存**。
* *warp* 调度器只需在紧接着的下一个时钟沿驱动一个多路复用器，选中 Warp $17$ 的 *PC* 与寄存器组基址偏移即可。

### *SM Sub-Partition* 内部剖析（Ampere / Hopper / Blackwell）

每个 *SM* 被划分为 **4 个相同的 *SM Sub-Partitions***（处理块）。每个子分区包含：
* **1 个 *Warp Scheduler*** + **1 个 *Dispatch Unit***（每个时钟周期可从某个就绪 *warp* 发射 $1$ 条指令——在 Turing/Ampere 等双发射架构下在窄条件下可发射 $2$ 条独立指令，不过 Hopper/Ampere 的主吞吐为每子分区每周期 $1$ 条 *warp* 指令 = 每 *SM* 每周期 $4$ 条 *warp* 指令）。
* 最多 $16$ 个驻留 *warps* 的池（因为 $64\text{ warps/SM} \div 4\text{ sub-partitions} = 16\text{ warps/sub-partition}$）。
* 专用执行单元：32 个 FP32 *CUDA cores*（Hopper 上）、16 个 INT32 核心、1 个 *Tensor Core*，以及 *Load/Store/SFU* 访问端口。

在每一个时钟周期，每个 *Warp Scheduler* 分两步评估其分配到的 $\le 16$ 个 *warps*：
1. **停顿过滤（*Active* $\to$ *Eligible*）：** 只要属于驻留 *CTA*，*warp* 即为 *Active*。只有当它的下一条指令所有源操作数均已就绪、没有挂起屏障且目标执行流水线未拥塞时，它才变为 *Eligible*（合格/就绪）。
2. **调度策略（*Eligible* $\to$ *Issued*）：** 从 *Eligible* *warps* 池中，调度器使用硬件优先级启发式策略选出一个 *warp*——通常是 ***GTO*（*Greedy Then Oldest*）**或 ***LRR*（*Loose Round Robin*）**：
   * ***GTO*：** 持续从*同一个* *warp* 发射指令直到它停顿（最大化指令级并行与 L1 缓存局部性），然后再切换到等待时间最久（最老）的就绪 *warp*。

```mermaid
sequenceDiagram
    autonumber
    participant WS as "Warp Scheduler (Sub-Partition 0)"
    participant W0 as "Warp 0 (Active Mask 0xFFFFFFFF)"
    participant W1 as "Warp 1 (Active Mask 0xFFFFFFFF)"
    participant Pipe as "ALU / 内存流水线"

    Note over WS,Pipe: 周期 0-1: 内存停顿时的零开销上下文切换
    WS->>W0: 选择 Warp 0 (GTO 策略)，发射 LDG.E.128 R4, [addr]
    W0->>Pipe: 分派全局 HBM 读取 (~400 周期延迟)
    Note over W0: Warp 0 标记为 STALLED (stall_long_scoreboard)
    WS->>W1: 周期 1: 零周期切换至就绪的 Warp 1
    WS->>W1: 发射 FFMA R8, R2, R3, R8
    W1->>Pipe: 在 FP32 流水线上执行

    Note over WS,Pipe: 周期 2-5: Warp 1 内部的分化分支与串行化
    WS->>W1: 发射 ISETP + 分化 BRA (16 lanes 为 True, 16 lanes 为 False)
    W1->>Pipe: 执行路径 A (Mask 0x0000FFFF, 50% lanes 空闲)
    WS->>W1: 在 Warp 1 内部切换 PC 子组 (ITS)
    W1->>Pipe: 执行路径 B (Mask 0xFFFF0000, 50% lanes 空闲)
    WS->>W1: 执行 BSYNC 汇聚屏障 (Mask 恢复为 0xFFFFFFFF)

    Note over WS,Pipe: 周期 400+: 数据从 HBM3 抵达
    Pipe-->>W0: LDG 写入 R4，scoreboard 清除
    Note over W0: Warp 0 从 STALLED 转为 ELIGIBLE
    WS->>W0: 立即恢复执行 Warp 0，零恢复开销
```

---

## 5. 硬件 *Warp* 停顿原因（*Nsight Compute* 分类法）

当一个 *Warp Scheduler* 因为名下**零个** *warps* 处于 *eligible* 状态而无法发射指令时，*SM* 就会产生一个**未被掩盖的停顿周期（*unhidden stall cycle*）**，直接拉低实测 *FLOP/s* 或显存带宽。性能剖析工具（`ncu` / *Nsight Compute*）会精确统计每个周期每条 *warp* 未被发射的原因：

| 停顿原因（`ncu` 计数器） | 底层硬件条件 | LLM 推理中的典型成因与修复手段 |
| :--- | :--- | :--- |
| **`stall_long_scoreboard`** | 等待来自**全局/局部内存**（L1 未命中 $\to$ L2/HBM3）或纹理流水线的读取返回。 | ***Decode* 阶段的主导停顿。** 修复：提高 *occupancy*/*ILP*、向量化加载（`float4`）、使用 `cp.async` / Hopper *TMA* 预取，或量化权重（FP8/FP4）以削减读取字节数。 |
| **`stall_short_scoreboard`** | 等待 **Shared Memory（*SRAM*）**、特殊函数单元（`SFU`，如 `exp2`/`rsqrt`）或 **Tensor Core** / *MIO* 队列返回。 | *SMEM* *bank conflicts*，或未融合 *Softmax* 中冗长的 `exp2f` 链。修复：对 *SMEM* 分块进行 *padding*/*swizzle*，将 `SFU` 与 `FFMA` 或 `MMA` 重叠。 |
| **`stall_wait`（执行依赖）** | 等待固定延迟流水线冒险（例如 FP32 `FFMA` 约 ~4 周期的 RAW 依赖）。 | 内层循环 *ILP* 过低。修复：展开循环（`#pragma unroll`）并在每个线程中维护 2–4 个独立累加器。 |
| **`stall_barrier`** | *Warp* 抵达 `__syncthreads()`（`bar.sync`）或 `mbarrier`，正在等待同一 *CTA* 中较慢的 *warps*。 | 跨 *warps* 负载不均（例如只有 Warp 0 加载数据或分支长度不规则）。修复：使用异步生产者-消费者 `mbarrier`（*warp specialization*）替代粗粒度全 *CTA* 屏障。 |
| **`stall_math_pipe_throttle`** | *Warp* 已就绪，但目标数学单元（FP32、*Tensor Core*、*SFU*）的输入队列已满。 | 当 *Tensor Cores* 饱和时为**健康指标**（*compute-bound Prefill*）。若发生在 `SFU` 上，减少超越函数调用（如使用快速近似）。 |
| **`stall_mio_throttle`** | 馈送 *Shared Memory* / 常量 / 纹理 / *SFU* 的内存输入/输出（`MIO`）FIFO 队列已满。 | 连续发射了过多窄 32 位 *SMEM* 加载/存储。修复：加宽为 128 位 `LDS.128` / `STS.128` 或 `ldmatrix`。 |
| **`stall_drain`** | *Warp* 执行了 `EXIT`，正在等待未完成的全局存储或异步 *TMA*/*WMMA* 写入完成。 | *Kernel* 结束尾部阶段；除非 *kernels* 极小，否则通常无害。 |
| **`stall_no_instruction`** | 指令缓存（`I-cache`）未命中；正在从 L2/HBM 获取 *SASS* 操作码。 | 循环过度展开导致 *SASS* 二进制体积超出 L1 *I-cache*（~12–32 KB/SM）。修复：控制 `#pragma unroll` 展开因子。 |
| **`stall_not_selected`** | *Warp* **已处于 *Eligible* 状态**，但调度器本周期选择了另一个就绪 *warp*。 | **理想状态！** 证明存在充足的并发度，足以完全掩盖硬件延迟。 |

### 解读停顿比例
如果一个 *kernel* 显示 **60% `stall_not_selected`** 和 **30% `stall_math_pipe_throttle`**，说明该 *SM* 子分区正以接近 100% 的 *IPC* 发射指令且计算流水线已饱和。相反，如果 **75% 的周期是 `stall_long_scoreboard`** 且 **`stall_not_selected` 为 0%**，则子分区内的每一个 *warp* 都在同时阻塞等待 HBM——这意味着你必须要么通过更高的 *ILP*/*occupancy*/预取来隐藏该延迟，要么减少每 *FLOP* 传输的字节数。

---

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 下一篇：[02 — GPU 显存层级](./02-gpu-memory-hierarchy.md)
