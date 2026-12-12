# 04 — *Occupancy* 与现代架构（*Hopper* & *Blackwell*）

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[03 — 计算单元：CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md) | 下一篇：[05 — 硬件遥测](./05-hardware-telemetry.md)

---

本文档解释一个 GPU 处理单元同时能够驻留多少并行任务——以及为什么打满现代 GPU 依赖的是隐藏流水线延迟，而非一味追求最高 *occupancy*。随后深入剖析 NVIDIA *Hopper* 与 *Blackwell* 架构中专门面向大规模 Transformer 推理打造的硬件创新。

## 核心概念与术语

本指南中使用的所有技术术语、缩写、硬件单元与推理概念均按依赖顺序定义如下：

* ***SM*（流式多处理器）、*GPC*（图形处理簇）、*Warp*、*Warpgroup* 与 *CTA*：** ***SM*** 是 GPU 上的独立处理复合体；***GPC*** 是多个 *SMs* 组成的硬件簇。***Warp*** 是协同执行的 32 个线程；***Warpgroup***（Hopper+）是 4 个连续 *warps*（128 线程）。***CTA*（协同线程阵列）**或 *Thread Block* 是由 ***GigaThread Engine***（全局工作分派器）调度到单个 *SM* 上的一组 *warps*。
* **寄存器文件、*Shared Memory*（*SMEM*）、L1/L2 缓存、局部内存与 *HBM3/HBM3e*：** 每个 *SM* 拥有一个 256 KB **寄存器文件**（65,536 个 32 位寄存器）和一块在 ***SMEM***（程序员管理的暂存器）与 **L1 缓存**之间切分的统一 *SRAM* 池。**局部内存**是物理上位于片外 ***HBM3/HBM3e***（高带宽内存）中的寄存器溢出存储。**L2 缓存**跨所有 *SMs* 共享。
* ***SM Occupancy*（理论 vs. 实测）：** **理论 *Occupancy*** 是每 *SM* 驻留 *warps* 数与 *SM* 硬件最大容量（Ampere/Hopper/Blackwell 上为 64 *warps/SM*，Ada Lovelace 上为 48）的比值，受限于块槽位、*warp* 槽位、寄存器与 *SMEM*。**实测 *Occupancy*** 是通过硬件计数器测得的实际时间平均占用率（**DCGM `sm_occupancy`** 或 ***Nsight Compute* `sm__warps_active.avg.pct_of_peak_sustained_active`**）。
* **波次量化 / 尾部效应（*Wave Quantization / Tail Effect*）与屏障偏斜（*Barrier Skew*，`__syncthreads()`）：** 当 *CTAs* 数量不是 *SM* 容量的整数倍时发生 **Wave Quantization**，导致最后一个非满载波次中大部分 *SMs* 空闲。**Barrier Skew** 发生在快速 *warps* 在 `__syncthreads()` 处等待 *CTA* 内最慢的 *warp* 时，锁死 *SMEM*/寄存器。
* ***Little's Law*（$L = \lambda \times W$）、*ILP* 与向量化加载（`float4` / `LDG.E.128`）：** ***Little's Law*** 指出所需并发度（$L$）等于吞吐率（$\lambda$）乘以流水线延迟（$W$）。***ILP*（指令级并行）**——每线程发射多个独立操作，如四次 128 位 `float4`（`LDG.E.128`）加载——使更少的 *warps* 就能隐藏 *HBM* 延迟。
* **计算能力（`cc`）、工艺节点（`TSMC 4N`/`4NP`）与光罩极限（*Reticle Limit*）：** **计算能力**标识 GPU 的硬件代际（`9.0` = Hopper，`10.0` = Blackwell）。**TSMC 4N/4NP** 是半导体制造工艺节点。**光罩极限**（~$858\text{ mm}^2$）是光刻机单次曝光所能印制的单块硅裸片的最大物理面积。
* ***TMA*（*Tensor Memory Accelerator*）、*DMA* 与 `CUtensorMap`：** ***DMA*（直接内存访问）**是不占用计算线程即可自主拷贝内存的硬件。Hopper 的 ***TMA*** 是每 *SM* 的 DMA 引擎：单个线程传入一个 64 字节的 **Tensor Map（`CUtensorMap`）**描述符，*TMA* 即可在 *HBM/L2* 与 *SMEM* 之间拷贝多达 5D 的分块，并自动处理越界裁剪、***XOR swizzling***（避免 *bank-conflict*）以及跨集群的 ***TMA Multicast***。
* **`cp.async` vs. `mbarrier`：** **`cp.async`**（Ampere）是每线程的异步全局到 *SMEM* 拷贝；**`mbarrier`**（Hopper）是 *SMEM* 中的异步硬件屏障，追踪预期**事务字节数（*transaction bytes*）**并在 *TMA* 完成时自动翻转阶段。
* ***Warp Specialization* 与动态寄存器重分配（`setmaxnreg`）：** 在一个 *CTA* 内分配生产者 *warps*（*TMA* 数据加载）和消费者 *warps*（`wgmma.mma_async` 数学计算），利用 `setmaxnreg.dec.sync` / `setmaxnreg.inc.sync` 将寄存器预算从生产者让渡给消费者。
* ***Thread Block Cluster* 与 *DSMEM*（分布式共享内存）：** Hopper **Cluster** 通过 *SM-to-SM* 网络在同一个 *GPC* 内同时协同调度 2–16 个 *CTAs*，使它们能通过 ***DSMEM***（`mapa.shared::cluster`）直接读写并对彼此的 *SMEM* 执行原子操作。
* ***Transformer Engine*（`amax` 追踪）与 *NVLink 4.0*：** ***Transformer Engine*** 追踪每张量的绝对最大值（`amax`）以动态缩放 FP8（`E4M3`/`E5M2`）张量。***NVLink 4.0*** 是 900 GB/s 双向 GPU 到 GPU 互联，用于**张量并行（*TP*）**的 **`AllReduce`** 集合通信。
* ***Blackwell* 双芯粒（*Dual-Die Chiplet*）、*NV-HBI*、*NCCL*、*Kubernetes* 与 *NUMA*：** 为了突破光罩极限，Blackwell 通过 ***NV-HBI*（NVIDIA 高带宽接口）**——一座 10 TB/s 缓存一致性的硅桥——将两颗计算裸片键合在一起。对于 CUDA、***NCCL***（NVIDIA 集合通信库）与 ***Kubernetes***（容器编排器）而言，B200 表现为单一统一的 GPU，没有任何 ***NUMA*** 切分。
* **第 5 代 *Tensor Cores*、*TMEM*、`tcgen05.mma` 与 *MXFP4* / *NVFP4*：** Blackwell 每 *SM* 增加了 256 KB 用于矩阵累加器的 ***TMEM*（*Tensor Memory*）**、单线程发射的 **`tcgen05.mma`**（包括 2-CTA 协作 *MMA*），以及原生**微缩放 FP4（`MXFP4`/`NVFP4`）**，提供高达 9 PFLOPS 稠密（18 PFLOPS 稀疏）算力。
* ***NVLink 5.0*、*NVL72*、*MoE* 专家并行（`AllToAll`）、*NVLink-C2C* 与硬件解压：** ***NVLink 5.0*** 提供每 GPU 1.8 TB/s 双向带宽（可扩展至 72 卡 ***NVL72*** 机柜以支撑 ***MoE*** 混合专家 `AllToAll` 路由）。***NVLink-C2C*** 是连接 Blackwell GPU 与 **Grace ARM CPU**（`LPDDR5X` 内存）的 900 GB/s 一致性链路，用于 *KV-cache offloading*。**硬件解压引擎**以 800 GB/s 速率解压 **LZ4、Snappy 与 Deflate**，加速 *checkpoint* 加载和 ***RAG***（检索增强生成）流水线。
* **LLM *Kernel* 示例：** ***CUTLASS 3.x***（NVIDIA 模板库）、***FlashAttention-3***、***Split-K GEMM***、***LayerNorm***、***Prefill*** 与 ***Decode***。

---

## 1. *SM Occupancy*：理论、限制因素与现实

*SM* 之所以能隐藏从 *HBM* 读取数据的 ~400 周期延迟，靠的是每当当前 *warp* 停顿时立刻切换到另一个驻留 *warp*。***SM Occupancy*** 衡量这个 *warps* “候补席”有多满——具体定义为 *SM* 上活跃驻留的 *warps* 数与该 *SM* 架构支持的最大驻留 *warps* 数之比：

$$\text{Theoretical Occupancy} = \frac{\text{Resident Warps per SM}}{\text{Max Warps per SM}}$$

在 Ampere（A100）、Hopper（H100/H200）和 Blackwell（B200）上，每 *SM* 最大容量为 **$64$ 个 *warps*（$2048$ 个线程）**（在 Ada Lovelace L40S / `cc 8.9` 上最大为 **$48$ 个 *warps* / $1536$ 个线程**）。

### 硬件资源限制因素（理论 *Occupancy*）

当 *GigaThread Engine* 向一个 *SM* 调度 *Thread Blocks*（*CTAs*）时，单个 *SM* 上最多可同时共存的 *CTAs* 数量取决于以下四个独立硬件约束中的**最小值**：

$$\text{CTAs/SM} = \min\!\left(\text{Max CTAs/SM},\; \left\lfloor \frac{\text{Max Warps/SM}}{\text{Warps/CTA}} \right\rfloor,\; \left\lfloor \frac{\text{Regs/SM}}{\text{Regs/CTA}} \right\rfloor,\; \left\lfloor \frac{\text{SMEM/SM}}{\text{SMEM/CTA}} \right\rfloor\right)$$

Hopper（H100）每 *SM* 的具体上限：
1. **块槽位上限：** 最多 **$32$ *CTAs/SM***。（哪怕是极小的 1-*warp CTA*，每 *SM* 也最多只能达到 $32$ *warps/SM* $= 50\%$ *occupancy*，因为块槽位在 $32$ 个时就耗尽了！）。
2. ***Warp* 槽位上限：** 最多 **$64$ *warps/SM***（例如若 `blockDim = 256` = $8$ *warps*，最多驻留 $8$ *CTAs/SM*）。
3. **寄存器文件上限：** 每 *SM* **$65,536$ 个 32 位寄存器**。
   * *演算示例：* 假设一个 *FlashAttention kernel* 使用 $256$ 线程/*CTA*（$8$ *warps*），编译后每线程占用 $96$ 个寄存器。
   * 每 *warp* 寄存器 = $96 \times 32 = 3072$（对齐到 256 寄存器粒度 $\to 3072$）。
   * 每 *CTA* 寄存器 = $8 \times 3072 = 24,576$ 个寄存器。
   * $\lfloor 65536 / 24576 \rfloor = \mathbf{2\text{ CTAs/SM}} \implies 16\text{ warps/SM} \implies \mathbf{25\%\text{ 理论 Occupancy}}$。
   * *悬崖效应：* 只要每线程多用一点达到 **$129$ 个寄存器**，每 *CTA* 占用就跳涨到 $8 \times (136 \times 32) = 34,816$ 个寄存器 $\implies$ 只能驻留 **$1\text{ CTA/SM}$（$12.5\%$ *occupancy*）**！
4. ***Shared Memory* 上限：** H100 上每 *SM* 最多 **$228\text{ KB}$（$233,472\text{ B}$）*SMEM***。
   * *演算示例：* 一个 *CUTLASS GEMM kernel* 为多级双缓冲 $A/B$ 分块每 *CTA* 分配了 **$120\text{ KB}$** *SMEM*。即使每线程只用 $16$ 个寄存器，$\lfloor 228 / 120 \rfloor = \mathbf{1\text{ CTA/SM}}$。

### 理论 vs. 实测 *Occupancy*

**实测 *Occupancy***（通过硬件计数器实证测量，如 DCGM `sm_occupancy` 或 *Nsight Compute* `sm__warps_active.avg.pct_of_peak_sustained_active`）由于运行时动态特性必然严格 $\le$ 理论 *Occupancy*：
1. **波次量化 / 尾部效应：** 如果一个 *grid* 在 $132$ 个 *SMs* 上发射了 $150$ 个 *CTAs*（按每 *SM* $1$ *CTA* 计算），Wave 1 在所有 $132$ 个 *SMs* 上达到 $100\%$ 理论 *occupancy*，而 Wave 2 在 $18$ 个 *SMs* 上运行 $18$ 个 *CTAs*，留下 $114$ 个 *SMs* 完全空置（$0\%$ *occupancy*），将时间平均后的实测 *occupancy* 拖低至理论值的 $\sim 57\%$！
2. ***CTA* 内部屏障偏斜（`__syncthreads()`）：** 提前抵达 `exit` 或在屏障处等待的 *warps* 会一直驻留——锁住 *SMEM*/寄存器——直到 *CTA* 中最慢的那个 *warp* 完成。
3. **小网格规模：** 在 `batch_size = 1` 下使用未切分的 KV 头执行 *Decode* 时，可能仅向 $132$ 个 *SMs* 发射 $32$ 个 *CTAs*（无论块大小如何，*SM* 覆盖率都 $\le 24\%$）。

---

## 2. 为何不需要 100% *Occupancy*：用于延迟隐藏的 *Little's Law*

CUDA 编程中有一个流传甚广的迷思：*occupancy* 越高，性能就一定越好。实际上，***occupancy* 只是隐藏流水线延迟的一种手段**，它严格受 ***Little's Law***（与网络和数据库中所用的同一排队论原理）支配：

$$L = \lambda \times W$$

其中：
* $L$ = 使硬件流水线保持 100% 繁忙所需的**并发度**（每 *SM* 的在途操作数或字节数），
* $\lambda$ = 每 *SM* 的硬件峰值**发射速率 / 吞吐量**，
* $W$ = 硬件**流水线延迟**（周期数）。

想象一条往返耗时 400 个周期的高速公路：一旦路上的车辆数（$L$）多到足以让收费站（$\lambda$）在每一个周期都满负荷工作，再往路上塞入更多车并不会提高吞吐量——只会造成拥堵。在 *SM* 上，把 *occupancy* 硬推到 $100\%$ 会挤压每个线程可用的寄存器和 *Shared Memory*，迫使使用更小的分块或引发寄存器溢出。相反，顶尖性能的 LLM *kernels* 瞄准的是满足 *Little's Law* 所需的*最低* *occupancy*，从而把剩余的全部寄存器与 *SRAM* 倾注给更大的矩阵分块。

### 定量证明 1：*Compute-Bound Tensor Core GEMM*（H100）
* 一条 `wgmma` 流水线的延迟约为 $\sim 16$–$32$ 个周期，而每个子分区有 $1$ 个 *Tensor Core*，每几个周期可接收 $1$ 条宏指令。
* 只要有 **$1$ 个 *warpgroup*（$4$ *warps* = $6.25\%$ *occupancy*）**连续发射相互独立的 `wgmma` 指令（或 **$2$ 个 *warpgroups* = $8$ *warps* = $12.5\%$ *occupancy***），*Tensor Core* 流水线就已 $100\%$ 饱和！
* 高性能 *CUTLASS* / *FlashAttention-3* *kernels* 刻意将目标定在 **$25\%$–$50\%$ *occupancy***（每 *SM* $16$–$32$ 个 *warps*），以便每个线程都能在**寄存器**中容纳巨大的 $64 \times 128$ FP32 累加器分块（高达每线程 $200+$ 个寄存器）并在 ***Shared Memory*** 中维持深层多级流水线缓冲（高达每 *SM* $228\text{ KB}$），而绝不溢出到局部内存。

### 定量证明 2：*Memory-Bandwidth-Bound Decode*（H100）
* H100 峰值 *HBM3* 带宽 = $3.35\text{ TB/s}$ 分布在 $132$ 个 *SMs* 上 $\implies$ **每 *SM* $25.38\text{ GB/s}$**。
* 在 $1.83\text{ GHz}$ 时钟下，$\lambda = \frac{25.38\text{ GB/s}}{1.83\text{ GHz}} \approx \mathbf{13.9\text{ bytes/cycle per SM}}$。
* *HBM3* 往返延迟 $W \approx 400\text{ ns} \approx \mathbf{732\text{ cycles}}$。
* 根据 *Little's Law*，为了完全打满 *HBM3*，每 *SM* 所需的在途字节数为：
  $$L = 13.9\text{ B/cycle} \times 732\text{ cycles} \approx \mathbf{10.17\text{ KB per SM}}$$
* 如果每个 *warp* 发射单次向量化 `float4`（`LDG.E.128`）加载，则 $1$ 个 *warp* 让 $32 \times 16\text{ B} = \mathbf{512\text{ bytes}}$ 处于在途状态。因此，$10,170 / 512 \approx \mathbf{20\text{ warps/SM}}$（**$31.25\%$ *occupancy***）即可打满 *HBM3*！更进一步，如果每个线程在计算前发出 **$4$ 次独立的 `float4` 加载**（通过循环展开实现 **ILP = 4**），只需 **$5$–$8$ *warps/SM*（$\sim 12.5\%$ *occupancy*）**就能让每 *SM* 保持 $10+\text{ KB}$ 在途数据！

---

## 3. NVIDIA *Hopper* 架构（H100 / H200）

*Hopper*（计算能力 `9.0`，TSMC 4N，$80\text{B}$ 晶体管）引入了四项专门针对 Transformer *prefill/decode* 瓶颈设计的硬件原语：

### 1. *TMA*（*Tensor Memory Accelerator*）
在 Hopper 之前（Ampere `cp.async`），*warp* 中的每一个线程都必须自己计算 1D 全局指针偏移、检查张量边界条件（`if (row < M && col < N)`），并发射各自的 16 字节 `cp.async.cg` 指令——白白消耗寄存器、*ALU* 周期与 *LSU* 发射槽位。

Hopper 的 ***TMA*** 是**每个 *SM* 内部的专用硬件 *DMA* 引擎**：
* **单线程发射：** 只需**单个线程**（生产者 *warp* 的领头线程）执行 `cp.async.bulk.tensor.2d.shared::cluster.global`，仅需传入一个 64 字节的 **Tensor Map（`CUtensorMap`）**描述符与 $(x, y, z, \dots)$ 坐标（支持高达 5D 张量）。
* **自主硬件执行：** *TMA* 自主计算所有多维步长、将越界元素裁剪为零、实时应用 ***Shared Memory swizzling***（`128B`/`64B`/`32B`）以防止 *bank conflicts*，并以**零寄存器消耗**将整个分块（例如 $64 \times 128$ FP16 = $16\text{ KB}$）直接从 *HBM/L2* 拷贝进 *Shared Memory*！
* ***TMA Multicast*：** 在一个 *Thread Block Cluster* 内，来自 *HBM/L2* 的单次 *TMA* 读取可以**组播（*multicast*）**相同的矩阵分块（例如跨 *batch* 行复用的权重分块 $B$）到*多个 *SMs*** 的 *Shared Memory* 中，大幅削减 L2/*HBM* 读流量。
* **异步屏障（`mbarrier`）：** *TMA* 不再用 `__syncthreads()` 阻塞整个 *CTA*，而是递增 *Shared Memory* 中 `mbarrier` 对象上的硬件 **transaction bytes**，一旦精确的字节数落入 *SRAM*，硬件便自动翻转屏障阶段。

### 2. *Warp Specialization*（生产者-消费者数据流）
结合 *TMA* + `mbarrier` + `wgmma`，Hopper *kernels*（如 ***FlashAttention-3***、***CUTLASS 3.x***）将 *CTA* 内部的 *warps* 解耦为专职角色：
* **生产者 *Warpgroup*（1 个 *warp* / 1 个 *warpgroup*）：** 持续向环形 *Shared Memory* 缓冲（`Stages 0..3`）发射 *TMA* 加载，并通过 `setmaxnreg.dec.sync` 释放寄存器预算（降至例如每线程 $24$–$40$ 个寄存器！）。
* **消费者 *Warpgroup(s)*（1–2 个 *warpgroups*）：** 通过 `setmaxnreg.inc.sync` 认领释放出来的寄存器（最高可达每线程 $232$–$240$ 个寄存器！），等待 `mbarrier`，直接在 *SMEM* 分块上执行 `wgmma.mma_async`，并将 *Softmax*/*epilogue* 计算与下一次 *TMA* 加载重叠。

### 3. *Thread Block Clusters* 与分布式共享内存（*DSMEM*）
Hopper 在 CUDA 层级的 *Grid* 与 *Block* 之间插入了一个新层级：***Thread Block Cluster***（通常为 $2, 4, 8$，最多 $16$ 个 *CTAs*）。
* 硬件保证同一 *Cluster* 内的所有 *CTAs* 在同一个 ***GPC*（图形处理簇）**内的 *SMs* 上**同时**执行，并由专用的 ***SM-to-SM* 网络**相连。
* *CTA* $0$ 中的线程可以通过 ***DSMEM***（`mapa.shared::cluster`）直接在 *CTA* $1$ 的 *Shared Memory* 中执行加载、存储与硬件原子操作，全程无需触碰 L2 或 *HBM*！这对跨 *SM* 归约（如 *Split-K GEMM epilogues*、*LayerNorm* 或基于环的 *FlashAttention* 归约）至关重要。

### 4. *Transformer Engine* 与 *NVLink 4.0*
* ***Transformer Engine*：** 硬件/软件协同系统（`amax` 历史追踪 + 动态缩放因子），实现无缝的 FP8（`E4M3`/`E5M2`）执行并按层自动回退/重缩放。
* ***NVLink 4.0*：** 每张 H100 SXM5 配备 $18$ 条链路 $\times$ $50\text{ GB/s}$ 双向 = **$900\text{ GB/s}$** GPU 到 GPU 互联（单向各 450 GB/s），对 *decode* 期间低延迟的张量并行 `AllReduce` 不可或缺。

---

## 4. NVIDIA *Blackwell* 架构（B200 / GB200）

现代光刻机单次曝光印制单片硅芯片的面积存在物理上限——**光罩极限（*reticle limit*）**（$\sim 858\text{ mm}^2$）。Hopper H100 已经紧贴这一物理天花板，意味着 NVIDIA 无法再靠单纯做大单片裸片来把算力和 *HBM* 堆叠翻倍。Blackwell（计算能力 `10.0`，TSMC 4NP，$208\text{B}$ 晶体管）通过**一致性双芯粒（*coherent dual-die chiplet*）架构**跨越了单片光罩极限：

### 1. 双芯粒与 10 TB/s *NV-HBI*
* **光罩极限解法：** Blackwell 通过名为 ***NV-HBI*（*NVIDIA High-Bandwidth Interface*）**的超高密度硅中介层桥接，将**两颗满光罩尺寸的计算裸片**并排键合在一起。
* **10 TB/s 一致性互联：** *NV-HBI* 提供高达 **$10\text{ TB/s}$** 的芯片间带宽——甚至超过了 $8.0\text{ TB/s}$ 的 *HBM3e* 带宽——跨越统一的 126 MB L2 缓存维持完全的**缓存一致性**。对于 CUDA 软件、Kubernetes 和 *NCCL* 而言，B200 表现为**单个整体的 GPU**（程序员无需在两颗裸片之间做任何 *NUMA* 管理）。

### 2. 第 5 代 *Tensor Cores*、*TMEM* 与原生 *MXFP4/NVFP4*
* **原生微缩放 FP4（*MXFP4* / *NVFP4*）：** 在 *Tensor Core* 流水线内部直接硬件支持分块缩放 FP4（`E2M1` + 每 16 个元素 `E4M3` 或每 32 个元素 `E8M0` 缩放因子），单张 B200 即可爆发 **$9\text{ PFLOPS}$ 稠密算力（$18\text{ PFLOPS}$ 稀疏）**——达到 Hopper FP8 稠密峰值（$1.98\text{ PFLOPS}$）的 $4.5\times$。
* ***TMEM*（*Tensor Memory* — 每 *SM* 256 KB）：** 独立于通用寄存器的专用矩阵累加器内存，消除了巨大 $128 \times 256$ *MMA* 分块下的寄存器压力，并支持 **2-CTA 协作 `tcgen05.mma`**，让两个 *SMs* 通过 *DSMEM* 共享操作数。

### 3. *NVLink 5.0*、*NVLink-C2C* 与硬件解压引擎
* ***NVLink 5.0*：** $18$ 条链路 $\times$ $100\text{ GB/s}$ = 每 GPU **$1.8\text{ TB/s}$** 双向带宽（$2\times$ 于 Hopper），可扩展至 72 卡 NVLink 域（***NVL72***），提供 $130\text{ TB/s}$ 聚合交换矩阵，支撑超大规模 *MoE Expert Parallelism*（`AllToAll`）。
* ***NVLink-C2C*（Grace Blackwell GB200）：** 一致性的 **$900\text{ GB/s}$** 双向芯片间链路，将两颗 Blackwell GPU 连接到一颗 NVIDIA **Grace ARM CPU**（配备高达 $480\text{ GB}$ LPDDR5X）。它允许 Blackwell *SMs* 通过统一虚拟寻址以高带宽直接访问 CPU 内存——彻底革新 CPU 卸载的 *KV cache* 与冷启动权重流式加载。
* **硬件解压引擎：** 专用硅硬件单元，能够以高达 **$800\text{ GB/s}$** 的速度将 LZ4、Snappy 和 Deflate 格式直接解压入 *HBM/L2*，大幅加速 *checkpoint* 加载与压缩 *KV/RAG* 数据流水线。

```mermaid
flowchart TD
    subgraph B200["NVIDIA Blackwell B200 (单一统一 CUDA 设备, 208B 晶体管)"]
        direction LR
        subgraph DIE0["计算裸片 Die 0 (4 个 HBM3e 堆叠 = 96 GB, 4 TB/s)"]
            SM_D0["SMs (256KB RF + 256KB TMEM + 256KB L1/SMEM + TMA + 第5代 TC)"]
            L2_D0["63 MB L2 Cache 切片"]
            SM_D0 <--> L2_D0
        end

        NVHBI["NV-HBI 桥接: 10 TB/s 一致性片间互联"]

        subgraph DIE1["计算裸片 Die 1 (4 个 HBM3e 堆叠 = 96 GB, 4 TB/s)"]
            SM_D1["SMs (256KB RF + 256KB TMEM + 256KB L1/SMEM + TMA + 第5代 TC)"]
            L2_D1["63 MB L2 Cache 切片"]
            SM_D1 <--> L2_D1
        end

        L2_D0 <-->|"Cache-Coherent"| NVHBI
        NVHBI <-->|"Cache-Coherent"| L2_D1
    end

    DECOMP["硬件解压引擎 (800 GB/s LZ4/Snappy/Deflate)"] --> B200
    NVL5["NVLink 5.0 交换矩阵 (1.8 TB/s 双向 / GPU, 最高 NVL72)"] <--> B200
    C2C["NVLink-C2C (900 GB/s 一致性直连 GB200 Grace CPU LPDDR5X)"] <--> B200
```

---

## 5. `cp.async`（Ampere）vs. Hopper *TMA* *Warp-Specialized* 数据搬运

```mermaid
sequenceDiagram
    autonumber
    participant Prod as "Producer Warp (32 线程)"
    participant Cons as "Consumer Warpgroup (128 线程)"
    participant TMA as "Hopper TMA 硬件 DMA"
    participant SMEM as "Shared Memory + mbarrier"
    participant TC as "Tensor Cores (wgmma)"

    Note over Prod,TC: 传统 Ampere 模式 (所有 Warps 均做地址计算 + cp.async)
    Cons->>Cons: 每个线程各自计算 1D 全局指针与边界检查
    Cons->>SMEM: 128 线程发射 16B cp.async 指令 (高 RF/ALU 负载)
    Cons->>Cons: cp.async.wait_group + __syncthreads() (整个 CTA 停顿)

    Note over Prod,TC: Hopper Warp-Specialized TMA + wgmma 模式 (零停顿重叠)
    Prod->>Prod: setmaxnreg.dec (向 Consumer 释放寄存器)
    Cons->>Cons: setmaxnreg.inc (扩充累加器寄存器)
    Prod->>TMA: 单线程发射 1 次 TMA 2D 拷贝 + mbarrier.expect_tx(16KB)
    TMA->>SMEM: 自主 DMA 拷贝并 swizzle Tile K+1 直接进入 SMEM Stage 1
    Note over Cons,TC: 同时在 Stage 0 上计算 (零等待 Stage 1 DMA)
    Cons->>TC: 在 Stage 0 SMEM 描述符上发射 wgmma.mma_async
    TMA-->>SMEM: Tile K+1 完成 -> 硬件翻转 mbarrier Phase 0
    Cons->>SMEM: 等待 mbarrier Phase 0 (若已完成则立即返回)
    Cons->>TC: 立即在 Stage 1 上发射 wgmma，同时 TMA 预取 Stage 2
```

---

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[03 — 计算单元：CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md) | 下一篇：[05 — 硬件遥测](./05-hardware-telemetry.md)
