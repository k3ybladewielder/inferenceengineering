# 02 — GPU 显存层级

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[01 — CUDA 执行层级](./01-cuda-execution-hierarchy.md) | 下一篇：[03 — 计算单元：CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md)

---

本文档测绘了 NVIDIA GPU 内部的每一层存储体系——从超高速的每线程寄存器一直延伸到片外高带宽显存（*HBM*）——并解释数据布局与访问模式如何决定真实世界的带宽。掌握这些层级至关重要，因为 LLM 推理性能往往受限于字节搬运的速度，而非算术单元的计算速度。

## 核心概念与术语

本指南中使用的所有技术术语、缩写、硬件组件与推理概念均按依赖顺序定义如下：

* ***GPU*、*SM*（流式多处理器）、*Thread*、*Warp* 与 *CTA*（线程块）：** **GPU** 包含数十个独立的处理复合体，称为 ***SMs***（例如 H100 上有 132 个 *SMs*）。***Thread*** 是单条执行流；***Warp*** 是 32 个协同执行的线程组成的硬件组；***CTA*（协同线程阵列）**或 *Thread Block* 是在单个 *SM* 上运行的一组 *warps*。
* ***TFLOPS*、*TB/s* 与 *FMA*：** ***TFLOPS*** 代表每秒万亿次浮点运算；***TB/s*** 代表每秒太字节。***FMA*（融合乘加，*Fused Multiply-Add*）**是单条计算 $a \times b + c$ 的指令。
* ***CUDA Core*、*Tensor Core* 与 *GEMM*：** ***CUDA Cores*** 是 *SM* 上的标量算术流水线；***Tensor Cores*** 是单条指令即可完成整块矩阵乘法的专用硬件单元。***GEMM***（通用矩阵乘法）指稠密矩阵-矩阵乘法。
* **数值类型（`float`、`float2`、`float4`、`double`、*FP16*）：** **`float`** 是 32 位浮点数（4 字节）；**`float2`** 与 **`float4`** 是打包的 64 位（8 字节）和 128 位（16 字节）浮点向量；**`double`** 是 64 位浮点数（8 字节）；***FP16*** 是 16 位半精度浮点数（2 字节）。
* **片上 *SRAM* vs. 片外 *DRAM* / *HBM*（*HBM2e*、*HBM3*、*HBM3e*）：** ***SRAM***（静态随机存取存储器）是直接蚀刻在 GPU 计算裸片上的高速内存。***DRAM***（动态随机存取存储器）密度更高但更慢，位于裸片之外。***HBM***（高带宽内存——代际包括 ***HBM2e***、***HBM3***、***HBM3e***）将多层 *DRAM* 裸片垂直堆叠在紧邻 GPU 裸片的**硅中介层（*silicon interposer*）**（高密度硅桥接层）上，通过名为 ***TSVs*（硅通孔，*Through-Silicon Vias*）**的微观垂直导线相连。
* **寄存器文件（*RF*, *Register File*）与操作数收集器（*Operand Collector*）：** **寄存器文件**是每 *SM* 的 32 位寄存器池（`R0..R254`，`RZ` 硬连线为零），是片上最快的存储。**操作数收集器**是一个硬件暂存缓冲，当一条指令的多个源寄存器恰好位于同一个物理寄存器 *bank* 时，分周期收集这些源操作数。
* **局部内存（*Local Memory*）与寄存器溢出（*Register Spilling*）：** **局部内存**是线程私有的溢出存储，物理上位于**片外 *HBM***（缓存在 L1/L2 中），*而非*片上 *SRAM*。当 *kernel* 超出寄存器预算（由 `__launch_bounds__` 或 `-maxrregcount` 设定）或使用动态索引的局部数组时，编译器会将寄存器**溢出（*spill*）**到局部内存（`LDL` / `STL` 指令）。
* ***Shared Memory*（*SMEM*）、L1 数据缓存、L2 缓存与统一划分（*Unified Carveout*）：** 每个 *SM* 拥有一块统一的 *SRAM* 池，通过 `cudaFuncAttributePreferredSharedMemoryCarveout` 在程序员管理的 ***Shared Memory*（`__shared__`，通过 `LDS`/`STS` 访问）**与硬件管理的 **L1 数据缓存**之间动态划分。**L2 缓存**是通过交叉开关（*crossbar*）在所有 *SMs* 间共享的更大片上缓存，支持 **L2 持久化**（`cudaAccessPolicyWindow` / `cudaAccessPropertyPersisting`）以钉住热点数据。***DSMEM*（分布式共享内存）**允许 Hopper *Thread Block Cluster* 内的 *CTAs* 直接访问彼此的 *SMEM*。
* **全局内存（*Global Memory*）与 *UVA*（统一虚拟寻址）：** **全局内存**是由所有 *SMs* 共享的 GPU 主 *HBM* 池。***UVA*** 在主机 CPU 内存与 GPU 设备显存之间提供单一统一的虚拟地址空间。
* ***SRAM Bank*、*Bank Conflict*、*Broadcast* 与 *Multicast*：** *Shared Memory* 被划分为 **32 个独立的 4 字节 *SRAM banks***。当一个 *warp* 中的两个或多个线程访问映射到**同一个 *bank*** 的*不同* 4 字节字时，就会发生 ***Bank Conflict***，迫使硬件将该请求串行化为 $N$ 个重放阶段（引发 `stall_short_scoreboard`）。如果多个线程读取**完全相同**的 4 字节字，硬件会执行无冲突的 **广播（*Broadcast*）**（全 32 线程）或 **组播（*Multicast*）**（部分线程）。
* ***Padding*、*XOR Swizzling*、*CUTLASS*、*TMA*、`cp.async` 与 `ldmatrix`：** 在转置或分块数据时避免 *bank conflicts* 的技术。***Padding*** 添加哑列；***XOR Swizzling***（`Swizzle<B, M, S>`，用于 NVIDIA 的 ***CUTLASS*** 线性代数库）利用按位异或置换 *bank* 映射，同时保持 ***TMA***（Hopper 的 *Tensor Memory Accelerator* DMA 引擎）、**`cp.async`**（Ampere 的异步全局到 *SMEM* 拷贝）以及 **`ldmatrix`**（从 *SMEM* 到寄存器的无 *bank-conflict* 矩阵加载）所需的 2 的幂次形状。
* **伪通道（*Pseudo-Channels*）与 *DRAM* 行激活（`tRCD`、`tCAS`、`tRP`）：** 每个 *HBM* 堆叠暴露出一条切分为多个独立**伪通道**的宽总线。读取 *DRAM* 需要激活行（`tRCD`）、读取列（`tCAS`）与预充电（`tRP`），耗时数百个 GPU 周期。
* ***LSU*（加载/存储单元）、内存合并（*Memory Coalescing*）、128B *Cache Line* 与 32B *Sector*：** ***LSU*** 执行全局加载（`LDG`）与存储（`STG`）。***Coalescing*** 将一个 *warp* 内 32 个每线程地址合并成最少数量的硬件内存事务。L1/L2 缓存采用 **128 字节 *cache lines***，划分为四个 **32 字节 *sectors***；发生未命中（或 `.cg` 绕过 L1 加载）时，仅抓取实际触及的 32B *sectors*。
* **LLM 推理与剖析术语：** ***KV Cache*** 存储先前 *tokens* 的 Key/Value 张量；***MoE***（混合专家）使用路由器选择子网络；***RMSNorm***、***RoPE*** 与**量化反量化**是常见的逐元素/归一化算子；***FlashAttention*** 与 ***PagedAttention*** 将注意力得分矩阵（$S = QK^T$）留在 *SRAM*/寄存器中以避免往返 *HBM*。**`ptxas --verbose`** 与 ***Nsight Compute*（`ncu`）**（`l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`）用于诊断寄存器溢出与 *sector* 效率。

---

## 1. 显存层级概览：容量、带宽与延迟

在 PyTorch 中，调用 `tensor.cuda()` 会在 ***HBM*（全局内存）**中分配显存——例如 H100 上宣传的 80 GB 容量。然而，GPU 的算术单元无法直接在 *HBM* 上做运算。`torch.matmul(A, B)` 中 `A` 和 `B` 的每一个元素都必须从片外 *HBM* 出发，穿过共享 L2 缓存，进入 *SM* 的片上 *SRAM* 或寄存器文件，算完后再写出回去。

这使得 GPU 本质上是一台**渴望带宽的吞吐量引擎**。虽然 NVIDIA H100 SXM5 提供 $989\text{ TFLOPS}$（FP16）算力且 H200 提供 $4.8\text{ TB/s}$ 的 *HBM3e* 带宽，但将单个张量元素从 *HBM* 搬运到 *Tensor Core* 所消耗的能量与延迟，大约是对其已在寄存器或 *Shared Memory* 中的数据执行一次 *FMA* 的 **$100\times$**。因此，优化 LLM 推理的核心在于将数据保留在最快、最近的存储层级（寄存器与 *SMEM*），并尽可能减少往返 *HBM* 的次数。

| 存储层级 | 作用域 | 物理位置 | 典型容量（A100 / H100 / B200） | 带宽（每 *SM* 或聚合） | 访问延迟 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **寄存器文件（*RF*）** | 线程私有 | 片上 *SM SRAM* | **256 KB / SM**（$65,536 \times 32\text{-bit}$） | 聚合 $\sim 128+$ TB/s（每 SM $\sim 1+$ TB/s） | $\sim 0$–$2$ 周期（*operand collector*） |
| ***Shared Memory*（*SRAM*）** | 块 / 簇（`DSMEM`） | 片上 *SM* 统一 *SRAM* | 每 SM 最高 **164 KB**（A100）/ **228 KB**（H100, B200） | **每 SM 128 B/周期**（聚合 $\sim 30+$ TB/s） | $\sim 20$–$30$ 周期 |
| **L1 数据缓存** | *SM* 本地 | 片上 *SM* 统一 *SRAM* | **192 KB**（A100）/ **256 KB**（H100, B200）中的剩余部分 | 与 *SMEM* 共享（每 SM 128 B/周期） | $\sim 30$–$40$ 周期 |
| **L2 缓存** | 全设备（所有 *SMs*） | 共享片上交叉开关 | **40 MB**（A100）/ **50 MB**（H100）/ **126 MB**（B200） | $\sim 12$ TB/s（H100） | $\sim 150$–$250$ 周期 |
| **全局内存（*HBM3* / *HBM3e*）** | 全设备 + 主机（*UVA*） | 片外 3D 堆叠 *DRAM* | **80 GB**（A100/H100）/ **141 GB**（H200）/ **192 GB**（B200） | **2.0**（A100）/ **3.35**（H100）/ **4.8**（H200）/ **8.0 TB/s**（B200） | $\sim 350$–$500+$ 周期（$\sim 200$–$400\text{ ns}$） |
| **局部内存（*Local Memory*）** | 线程私有（溢出） | 物理位于 ***HBM***（缓存在 L1/L2） | 每线程栈按需分配 | 受限于 *HBM* | $\sim 30$–$500$ 周期 |

```mermaid
flowchart TD
    subgraph SM0["Streaming Multiprocessor 0 (H100: 共 132 个 SMs)"]
        TC["Tensor Cores & CUDA Cores"]
        RF["Register File: 256 KB / SM (65,536 x 32-bit 寄存器, ~0-2 周期)"]
        UNIFIED["统一 256 KB 片上 SRAM 池"]
        SMEM["Shared Memory: 最高 228 KB (32 Banks x 4B/周期, ~25 周期)"]
        L1["L1 数据缓存 + 纹理缓存 (~32 周期)"]
        TC <-->|"Operand Collectors"| RF
        RF <-->|"LDS / STS / ldmatrix / wgmma"| SMEM
        RF <-->|"LDG / STG (32B Sectors)"| L1
        UNIFIED --- SMEM
        UNIFIED --- L1
    end

    subgraph L2_TIER["全设备共享交叉开关 (Crossbar)"]
        L2["L2 Cache: 50 MB (H100) / 126 MB (B200) (~200 周期, 128B lines / 32B sectors)"]
    end

    subgraph HBM_TIER["3D 堆叠片外显存 (硅中介层)"]
        HBM["HBM3 / HBM3e 堆叠: 80-192 GB (3.35 - 8.0 TB/s, ~400 周期)"]
    end

    SMEM <-->|"TMA / cp.async (绕过 L1)"| L2
    L1 <-->|"32B Sector 未命中"| L2
    L2 <-->|"内存控制器 (64-bit Pseudo-Channels)"| HBM
```

---

## 2. 每线程寄存器与局部内存溢出

**寄存器文件（*RF*）**是每个 *SM* 上最快、也最大的片上存储：在 Volta、Ampere、Ada、Hopper 和 Blackwell 上均为 **$65,536$ 个 32 位寄存器（$256\text{ KB}$）**，均匀分布在 *SM* 的 4 个子分区中（每个子分区 $16,384$ 个寄存器）。

### 架构机制
* **每线程上限：** 单个线程最多可寻址 **255 个 32 位寄存器**（`R0..R254`，`RZ` 硬连线为零）。保存一个 64 位指针（`uint64_t`）或 `double` 会消耗 **2 个连续的 32 位寄存器**（`R4:R5`）。
* **分配粒度：** 寄存器并非按字节分配。在 Hopper/Ampere 上，寄存器按 *warp* 以 **256 个寄存器**的倍数分配（即全 *warp* 32 个线程中每线程按 $8$ 个寄存器的倍数对齐）。因此，每线程使用 $33$ 个寄存器在 *warp* 级别会向上取整到 $40$ 个寄存器/线程！
* **寄存器 *Bank Conflicts*：** 物理上，寄存器文件也是分 *bank* 的（例如每个子分区有 2 或 4 个 128 位/64 位端口的 *banks*）。当诸如 `FFMA R4, R0, R1, R2` 这样的指令需要在单个周期内读取 3 个源操作数时，若多个源寄存器位于同一个物理 *RF bank*，**操作数收集器（*Operand Collector*）**会跨周期缓冲这些操作数。编译器会通过调度寄存器分配来最小化 *RF bank conflicts*。

### 局部内存与寄存器溢出（*Register Spilling*）
当一个 *kernel* 使用了无法在编译期确定索引的线程局部数组（如动态索引 `float acc[8]; acc[i] = ...`，编译器无法将 `acc[i]` 映射到固定寄存器名）或超出了寄存器预算（超过 $> 255$ 个寄存器，或被 `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSm)` / `-maxrregcount=N` 限制）时，编译器会将寄存器**溢出（*spill*）**到**局部内存**（`LDL` / `STL` 指令）。因为寄存器是有限的片上硬件槽位，溢出就相当于 GPU 版的 Python 耗尽 RAM 并交换到磁盘——只不过这里的“磁盘”是片外 *HBM*。

> **重要警告：** “局部（*Local*）”内存是一个逻辑作用域，*绝非*高速物理内存！它物理上驻留在**片外 *HBM3/HBM3e*** 中（尽管缓存在 L1/L2 中）。在一个寄存器密集的 *FlashAttention* 或量化 *GEMM kernel* 中，意外的寄存器溢出向 L1/L2/*HBM* 注入成千上万个额外的 `STL`/`LDL` 字节，瞬间摧毁算术吞吐量与显存带宽。务必使用 `ptxas --verbose`（`used N registers, M bytes lmem`）或 *Nsight Compute*（`l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`）进行检查。

---

## 3. *Shared Memory*（*SRAM*）、L1 划分与 *Bank Conflicts*

每个 *SM* 包含一块统一的片上 *SRAM* 池（A100 上为 **192 KB**，H100 和 B200 上为 **256 KB**），在 **L1 数据缓存**与程序员管理的 ***Shared Memory*（`__shared__`）**之间动态共享。

### 统一 L1/*SMEM* 划分
在 *kernel* 发射时，CUDA 通过 `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct)` 配置切分比例：
* 在 **H100（共 256 KB）**上：每个 *CTA* 支持的 *Shared Memory* 分配最高可达 **228 KB**（剩余 28 KB 服务于 L1 缓存/*TMA*/保留元数据）。合法的 *SMEM* 划分档位包括 `0`、`8`、`16`、`32`、`64`、`100`、`132`、`164`、`196`、`228` KB。
* 选择更大的 *SMEM* 分块（例如为 *FlashAttention-3* 双缓冲 $Q/K/V$ 分块分配 164 KB）会将 L1 缓存缩减至 92 KB——当你已经在 *SRAM* 中显式管理数据复用、无需依赖硬件 L1 缓存时，这是最优策略。

### 32-*Bank* 架构与 *Bank Conflict* 数学
为了在不建造天价 32 端口存储单元的前提下，每个周期同时向 32 个线程交付 128 字节数据，*Shared Memory* 在物理上组织为 **32 个独立的 *SRAM banks***，每个 *bank* 宽 **4 字节（32 比特）**，每个时钟周期可服务一次 32 位读或写（就像超市里 32 条独立的收银通道）。连续的 32 位字按轮询方式跨 32 个 *banks* 映射：

$$\text{bank\_id}(\text{byte\_addr}) = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32$$

每 *SM* 无冲突的总 *SMEM* 带宽为：

$$32 \text{ banks} \times 4 \text{ bytes/cycle} = \mathbf{128\text{ bytes/cycle per SM}}$$

在 H100（132 个 *SMs*，$1.83\text{ GHz}$）上，全芯片聚合 *SMEM* 带宽超过 **$30.9\text{ TB/s}$**（比 *HBM3* 高出 $\sim 9.2\times$！）。

#### 冲突 vs. 广播 vs. 组播规则
当一个 *warp* 发射一条 *Shared Memory* 指令（`LDS` / `STS`）时：
1. **无冲突（1 次事务）：** 每个活动线程访问**不同的** *bank*（例如 `smem[tid]` $\to$ 线程 $i$ 命中 *bank* $i$）。
2. **广播（1 次事务，0 惩罚）：** 多个线程读取**完全相同的 4 字节字**地址（例如全部 32 个线程读取 `smem[0]`）。该 *bank* 仅提供一次该字，并通过交叉开关广播给所有请求 *lanes*。（部分线程读取同一字称为**组播 *multicast***，同样无冲突）。
3. **$N$ 路 *Bank Conflict*（$N$ 次串行化事务）：** 两个或多个线程访问映射到**同一个 *bank*** 的**不同 4 字节字**（例如 `smem[tid * 2]` 中，线程 $0$ 命中 `word 0 -> bank 0`，而线程 $16$ 命中 `word 32 -> bank 0`）。硬件将该 *warp* 请求拆分为 $N$ 个无冲突重放阶段，将有效 *SMEM* 带宽除以 $N$ 并推高 `stall_short_scoreboard`。
   * **最坏情况（32 路冲突）：** 步长为 $32$ 个 `float`（$128$ 字节）：`smem[tid * 32]`。全部 $32$ 个线程命中 Bank $0$ 上的 $32$ 个不同行 $\to$ **$32\times$ 串行化**！

#### 宽访问（`LDS.64` / `LDS.128`）
当线程从 *SMEM* 加载 64 位（`float2`）或 128 位（`float4`）向量时，硬件将 *warp* 拆分为**两个 16 线程阶段**（`LDS.64`）或**四个 8 线程阶段**（`LDS.128`），因为 $16 \times 8\text{ B} = 128\text{ B}$（占满全 32-*bank* 宽度）且 $8 \times 16\text{ B} = 128\text{ B}$。只有当*同一阶段内*的两个线程撞在同一个 *bank* 上时，才会发生 *bank conflict*。

### 消除 *Bank Conflicts*：*Padding* vs. *XOR Swizzling*
考虑在 *Shared Memory* 中转置或按列读取一个 $32 \times 32$ 的 `float` 分块 `tile[row][col]`：
* **朴素布局（`tile[32][32]`）：** 行访问 `tile[0][tid]` 无冲突，但列访问 `tile[tid][0]` 命中 `word_idx = tid * 32` $\to$ **32 路 *bank conflict***。
* ***Padding*（`tile[32][33]`）：** 添加 1 个哑列将行步长移位至 $33$ 个字。现在 `tile[tid][0]` 命中 `(tid * 33) % 32 = tid` $\to$ **0 次 *bank conflicts***！缺点：浪费 ~3% *SRAM*，且破坏了 `TMA` / `cp.async.cg` 所需的 128 位对齐。
* ***XOR Swizzling*（CUTLASS / FlashAttention `Swizzle<B, M, S>`）：** 保持 *TMA* 和 `ldmatrix` 所需的规整 2 的幂次形状（`32 x 32` 或 `64 x 64` FP16），并将高位行比特异或（XOR）进列 *bank* 比特中：
  $$\text{phys\_col} = \text{col} \oplus (\text{row} \bmod 8)$$
  每一行都干净地置换了自己的 *bank* 映射，保证无论行写入（来自 HBM/*TMA*）还是列/分块读取（进入 *Tensor Cores*）均实现 **0 次 *bank conflicts***，且零 *SRAM* 浪费。

---

## 4. L2 缓存持久化与 *HBM3* / *HBM3e* 物理特性

### 全设备共享 L2 缓存
不同于每 *SM* 私有的 L1，**L2 缓存**是一致性的，并通过片上交叉开关在**所有 *SMs*** 之间共享（在 Ampere/Hopper 上分为两个分区，中间由 *NVLink* 级速度的内部桥接相连）：
* **容量：** **40 MB**（A100）、**50 MB**（H100/H200）、**126 MB**（B200）。
* **L2 缓存驻留控制（Ampere+）：** 利用 `cudaStreamSetAttribute` 配合 `cudaAccessPolicyWindow`，*kernels* 可以将一块热点内存区域（如小型 embedding 表、*MoE* 路由器权重或活跃 *KV* 前缀页）标记为 `cudaAccessPropertyPersisting`（H100 上最高约 ~30 MB），防止对巨型权重矩阵的流式读取将热点元数据从 L2 中逐出。

### *HBM3* 与 *HBM3e* 架构
高带宽内存（*HBM*）之所以能达到每秒数 TB 的带宽，是用**直接通过 *TSVs*（硅通孔）键合在紧邻 GPU 计算裸片的硅中介层上的 3D 堆叠 *DRAM* 裸片**，取代了漫长的片外 PCB 走线（GDDR）：

| GPU | 显存技术 | 活跃堆叠数 | 总总线位宽 | 时钟 / 引脚速率 | 峰值带宽 | 容量 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A100 SXM4 (80GB)** | HBM2e | $5$ 堆叠 | $5120\text{-bit}$ | $3.2\text{ Gbps/pin}$ | **$2.039\text{ TB/s}$** | $80\text{ GB}$ |
| **H100 SXM5** | HBM3 | $5$ 堆叠 | $5120\text{-bit}$ | $5.24\text{ Gbps/pin}$ | **$3.35\text{ TB/s}$** | $80\text{ GB}$ |
| **H200 SXM** | HBM3e | $6$ 堆叠 | $6144\text{-bit}$ | $6.25\text{ Gbps/pin}$ | **$4.80\text{ TB/s}$** | $141\text{ GB}$ |
| **B200 SXM** | HBM3e | $8$ 堆叠 | $8192\text{-bit}$ | $8.00\text{ Gbps/pin}$ | **$8.00\text{ TB/s}$** | $192\text{ GB}$ |

**峰值带宽公式：**

$$\text{BW}_{\text{peak}} = \frac{\text{Bus Width (bits)}}{8} \times \text{Data Rate (Transfers/sec/pin)}$$

对于 H100：$(5120 / 8) \times 5.24 \times 10^9 \approx 3.35\text{ TB/s}$。对于 B200：$(8192 / 8) \times 8.0 \times 10^9 = 8.192 \approx 8.0\text{ TB/s}$（经协议/时钟校准后的有效值）。

每个 *HBM3* 堆叠暴露出一条 **1024 位接口**，拆分为 **16 个独立的 64 位伪通道**（或在 HBM3 中为 32 个 32 位伪通道）。由于 *DRAM* 行激活（`tRCD` + `tCAS` + `tRP`）加上交叉开关穿越耗时数十纳秒（$\sim 100$–$400+$ 个 GPU 周期），单个等待 *HBM* 的线程会无限期停顿。只有当数千个并发 32 字节请求让全部 $5 \times 16 = 80+$ 个伪通道持续流水线化运转时，*HBM* 带宽才会饱和。

---

## 5. 内存访问合并与 32B / 128B 事务

在 PyTorch 中，你经常听说在送入 *kernel* 前调用 `.contiguous()` 或避免非连续的 `.transpose()` 视图能大幅提速。背后的物理原因就是**内存合并（*memory coalescing*）**。

当一个包含 32 个线程的 *warp* 执行全局内存加载（`LDG`）或存储（`STG`）时，*SM* 内部的加载/存储单元（*LSU*）会检查全部 32 个每线程地址，并将它们**合并（*coalesce*）**为最少数量的硬件内存事务。如果 32 个线程读取 32 个相邻的 4 字节 `float`（`x[0]` 到 `x[31]`），硬件只需一趟就抓取一个 128 字节块。如果这 32 个线程读取相距很远的元素（例如沿行主序矩阵的一列向下读），硬件就必须发出 32 次独立的内存抓取，每次传输的大部分字节都被白白浪费。

### 128 字节 *Cache Lines* vs. 32 字节 *Sectors*
现代 NVIDIA GPU（Volta 至 Blackwell）的 L1 和 L2 缓存采用 **128 字节 *cache lines***，每行细分为**四个 32 字节 *sectors***：
* **L1 缓存行为：** *Tag* 分配粒度为 128 字节，***sector* 抓取粒度为 32 字节**。在 L1 未命中（或绕过 L1 的 `.cg` 非缓存加载）时，*SM* 仅向 L2/*HBM* 请求该 *warp* 实际触及的特定 **32 字节 *sectors***！（早期的 Kepler/Maxwell 即使在稀疏未命中时也要抓取完整的 128B 行；Volta+ 则采用 32B *sectors*。）
* ***DRAM* / L2 突发粒度：** *HBM3* 控制器按 **32 字节** *sectors* 提供服务（匹配 64 位伪通道 4 拍 $\times$ 8 字节 = 32 字节的突发传输）。

### 定量合并场景（32 位 `float` 加载 = 4 字节/线程 = 128 字节/*Warp*）

1. **情况 A — 对齐的单位步长（最优合并）：**
   `val = A[tid]`，其中 `A` 满足 128 字节对齐（`addr = base + 4 * tid`）。
   * 地址跨越 `[base, base + 127]`：**1 条 *cache line*（4 个连续 32B *sectors*）**。
   * 从 L2/*HBM* 传输的字节数：**$128\text{ B}$**。有效字节数：**$128\text{ B}$**。
   * **总线效率：$100\%$**（$1$ 次合并事务）。

2. **情况 B — 未对齐的单位步长：**
   `val = A[tid + 1]`，其中 `A` 满足 128 字节对齐（`addr = base + 4 + 4 * tid`）。
   * 地址跨越 `[base + 4, base + 131]`：跨越 128B 边界侵入第 5 个 *sector* 的前 4 个字节！
   * 抓取的 *Sectors*：**$5 \times 32\text{ B} = 160\text{ B}$** 传输，仅获得 $128\text{ B}$ 有效数据。
   * **总线效率：$128 / 160 = 80\%$**。

3. **情况 C — 跨步访问（`stride = 32` 个 `float` = 128B）：**
   读取行主序 `[N, 32]` 矩阵的一列：`val = M[tid * 32]`。
   * 线程 $0$ 读 `base + 0`；线程 $1$ 读 `base + 128`；... 线程 $31$ 读 `base + 3968`。
   * 每个线程命中**各自不同的 32 字节 *sector***！
   * 抓取的 *Sectors*：**$32 \times 32\text{ B} = 1024\text{ B}$** 传输，仅获得 $128\text{ B}$ 有效数据。
   * **总线效率：$128 / 1024 = 12.5\%$**（**浪费了 $8\times$ 的 *HBM* 带宽！**）。

4. **情况 D — 向量化合并加载（`float4` / `LDG.E.128`）：**
   每个线程加载 $16\text{ B}$（`float4`）：每 *warp* 加载 $32 \times 16\text{ B} = 512\text{ B}$ = **16 个连续 32B *sectors***（4 条 *cache lines*）。
   * 总线效率保持 **$100\%$**，同时取指/发射指令数与 *LSU* 队列压力下降 **$4\times$**——这对受限于显存带宽的 *RMSNorm*、*RoPE* 与量化反量化 *kernels* 至关重要。

```mermaid
sequenceDiagram
    autonumber
    participant Warp as "Warp (32 线程)"
    participant LSU as "SM Load/Store Unit + L1"
    participant L2 as "L2 Cache & HBM3 (32B Sectors)"
    participant SMEM as "Shared Memory (32 Banks x 4B)"

    Note over Warp,L2: 场景 1: 合并单位步长全局加载 (float A[tid])
    Warp->>LSU: 对 addr = base + 4*tid 发射 LDG.E.32 (128B 对齐)
    LSU->>LSU: 将 32 个地址合并为 1 行 (4 x 32B sectors)
    LSU->>L2: 请求 4 个 Sectors (总计 128B)
    L2-->>LSU: 返回 128B (100% 总线效率)
    LSU-->>Warp: 写入 32 个寄存器

    Note over Warp,L2: 场景 2: 跨步全局加载 (float M[tid * 32])
    Warp->>LSU: 每线程 stride = 128B 发射 LDG.E.32
    LSU->>LSU: 合并失败 - 32 个互不相连的 32B sectors
    LSU->>L2: 发出 32 次独立的 32B Sector 请求 (总计 1024B)
    L2-->>LSU: 为 128B 有效数据返回 1024B (12.5% 效率)
    LSU-->>Warp: 写入 32 个寄存器 (浪费 8x HBM 带宽)

    Note over Warp,SMEM: 场景 3: Shared Memory 2 路 Bank Conflict (smem[tid * 2])
    Warp->>SMEM: LDS.32 addr = tid * 8 字节 (bank = (tid * 2) mod 32)
    Note over SMEM: Thread 0 与 Thread 16 同时碰撞 Bank 0 (不同行)
    SMEM-->>Warp: 重放阶段 1 (服务 Threads 0..15, 16..31 停顿)
    SMEM-->>Warp: 重放阶段 2 (服务 Threads 16..31, 延迟 2x)
```

---

## 6. 对 LLM 推理的直接影响

* ***KV Cache* 布局与合并：** 在 PyTorch 中，张量的形状与维度排列顺序（`[num_blocks, num_heads, head_dim, block_size]` vs. `[num_blocks, num_heads, block_size, head_dim]`）决定了哪些元素在 *HBM* 中物理相邻。将 `head_dim = 128` 放在最内层（步长为 1 的维度）可以确保当一个 32 线程的 *warp* 加载某个 *token* 的 key/value 向量时，全部 32 个线程在单次合并的 128 字节/256 字节事务中读取连续地址。相反，若将 `block_size` 放在最内层，沿 `head_dim` 读取的线程就必须跨越 `block_size` 个元素，将一次合并读取变成跨步散射读取，直接丢弃 $87.5\%$ 的 *HBM3e* 带宽。
* ***PagedAttention* / *FlashAttention*：** 标准 PyTorch 注意力（`softmax(Q @ K.T) @ V`）会在 *HBM* 中物化 $O(N^2)$ 的注意力得分矩阵 $S = QK^T$，带来海量的显存读写。*FlashAttention* 根本不把 $S$ 写回 *HBM*——而是将 $Q, K, V$ 分块放进 ***Shared Memory*** 并将运行中的 *softmax* 累加器保留在**寄存器**中，使 *HBM* 流量暴降 $5\times$–$20\times$，从而将注意力算子从 *HBM-bound* 推向 *Tensor-Core-bound*。

---

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[01 — CUDA 执行层级](./01-cuda-execution-hierarchy.md) | 下一篇：[03 — 计算单元：CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md)
