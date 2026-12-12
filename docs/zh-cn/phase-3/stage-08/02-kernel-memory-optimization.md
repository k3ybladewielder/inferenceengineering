# 02 — *Kernel* 内存优化

[上一篇：Triton 编程模型](./01-triton-programming-model.md) | [关卡 8 目录](./README.md) | [下一篇：Operator Fusion 与 CUDA Graphs](./03-operator-fusion-and-cuda-graphs.md)

---

本指南解释数据如何在 GPU 的片外显存与计算单元之间移动，以及内存布局的选择如何决定大语言模型（*LLM*）推理的速度。下文使用的每一个硬件单元、内存层级、指令与优化术语都在首次使用前按依赖顺序加以定义。

## 核心概念与术语

### 1. GPU 计算与执行基础
* **GPU 与 *SM*（流式多处理器）：** GPU 包含许多独立的计算引擎，称为**流式多处理器（*Streaming Multiprocessors*, *SMs*）**（例如 NVIDIA H100 上有 132 个 *SM*）。每个 *SM* 拥有算术单元、*warp* 调度器、寄存器与片上内存。
* **线程（*Thread*）、*Warp*、*SIMT* 与 *CTA*（线程块）：** **线程**是单条顺序指令流。***warp*** 是 32 个以锁步方式执行相同指令的线程（***SIMT* — 单指令多线程**）。多个 *warps* 组成一个调度到单个 *SM* 上的**线程块 / *CTA*（协同线程阵列）**。
* ***Tensor Cores* 与 *MMA*（`mma.sync`、`FMA`、`ldmatrix`）：** ***Tensor Cores*** 是专用的 *SM* 硬件单元，用于执行高速矩阵乘累加（***MMA***）操作（`mma.sync`），而标准 *CUDA cores* 执行标量融合乘加（***FMA***）。`ldmatrix` 是一条 *warp* 级指令，将矩阵 *tiles* 从片上内存加载进 *Tensor Core* 寄存器。
* **精度格式（`FP32`、`FP16`、`BF16`、`FP8`、`INT8`、`uint4`）：** `FP32`（4 字节）是标准单精度浮点；`FP16` 与 `BF16`（2 字节）是半精度浮点（`BF16` 保留了 `FP32` 的宽动态范围）；`FP8` 与 `INT8`（1 字节）是紧凑的 8 位格式。在 *CUDA C++* 中，`uint4` 是 16 字节（128 位）的向量类型，而 `__nv_bfloat162` / `float2` 则将两个数值打包在一起。

### 2. GPU 内存层级与带宽物理特性
* ***HBM*（高带宽内存，如 *HBM3*）：** GPU 大容量的片外主显存（例如 H100 上为 80 GB、带宽约 3.35 TB/s），其往返延迟高达约 400–800 个时钟周期。
* ***L2 Cache* 与 *L1 Cache*：** 硬件管理的缓存，用于保存最近访问的 *HBM* 数据。***L2*** 由全部 *SM* 共享；***L1*** 容量较小，为每个 *SM* 私有。
* ***SRAM*（静态随机存取存储器）/ 共享内存（`smem`）：** 快速的、由程序员管理的片上内存（延迟约 20–30 个周期，H100 上每 *SM* 最高可达 228 KB），物理上与 *L1 cache* 统一，通过 `LDS`（*Load Shared*）与 `STS`（*Store Shared*）指令访问。
* **寄存器堆（*Register File*）、占用率（*Occupancy*）与寄存器溢出（`Local Memory`、`LDL`、`STL`、`lmem`）：** **寄存器**是每个线程私有的 0 周期片上存储（每 *SM* 有 65,536 个 32 位寄存器，每线程上限 255 个）。***Occupancy*** 是 *SM* 上活跃 *warp* 数占其硬件上限的比例。若 *kernel* 超出每线程寄存器上限（或超出 `__launch_bounds__` / `-maxrregcount` 设置的上限），`ptxas` 编译器会将变量**溢出（*spill*）**到 **本地内存（`lmem`）**，通过 `LDL`/`STL` 指令访问——而它物理上位于慢速片外 *HBM* 中。
* ***GEMM*、*Arithmetic Intensity* 与 *Ridge Point*：** ***GEMM*** 是通用矩阵乘法（$C = A \times B$）。***Arithmetic Intensity*** 是从内存每传输 1 字节所执行的 *FLOPs*（浮点运算次数）。***Ridge Point***（$\text{Peak Compute} / \text{Peak Bandwidth}$，H100 *BF16* 约为 295 FLOPs/Byte）是区分 *memory-bandwidth-bound* *kernels* 与 *compute-bound* *kernels* 的阈值。
* **自回归 *Decode*、*KV Cache*、*PagedAttention*、*FlashDecoding* 与 *ITL* / *TPOT*：** 在 LLM 文本生成（***decode***）期间，模型每次生成一个 *token*，读取模型权重以及过去 *token* 缓存的 *Key*/*Value* 向量（***KV Cache***）。***ITL*（*Inter-Token Latency*）/ *TPOT*（*Time Per Output Token*）衡量每个生成 *token* 的耗时。***PagedAttention*** 将 *KV cache* 存放在固定大小的块中；***FlashDecoding*** 将注意力跨这些块切分到多个 *SM* 上并行。

### 3. 内存事务、*Coalescing* 与 *Bank Conflicts*
* **128B 缓存行（*Cache Line*）、32B 内存扇区（*Memory Sector*）、步长（*Stride*）与 *Coalescing*：** 内存控制器以 **32 字节扇区（*sectors*）**与 **128 字节缓存行（*cache lines*）**为单位提取 *HBM* 数据。***Stride*** 是连续访问之间的元素步距。当 *warp* 的 **加载/存储单元（*LSU*）**执行全局加载（`LDG`）或存储（`STG`）时，***coalescing*** 将相邻线程的地址合并为最少数量的 32B 扇区 / 128B 缓存行事务。
* **向量化加载（`ld.global.v4.b32` / `LDG.E.128`）、*MLP* 与 *MIO* 队列：** **128 位向量化加载**用单条指令为每个线程提取 16 字节，在提高 **内存级并行（*Memory-Level Parallelism*, *MLP*）**（在途字节数）的同时减少 *LSU* 的 **内存输入/输出（*MIO*）**队列槽位占用。它要求 16 字节地址对齐（`addr % 16 == 0`），否则硬件会抛出 `CUDA_ERROR_MISALIGNED_ADDRESS`。
* **二维 *SRAM Tiling*：** 将小型矩形子矩阵（$B_M \times B_K$、$B_K \times B_N$）从 *HBM* 一次性加载到 *SRAM* 中，并在多次 *MMA* 运算中复用它们，以放大算术强度。
* **共享内存 *Bank Conflicts*（32 *Banks*）与 *XOR Swizzling*：** *SRAM* 被划分为 **32 个独立的 4 字节 *banks***。读取完全相同的字会干净地广播（***multicast***），而读取 32 个不同的 *banks* 只需 1 个周期。如果 $k$ 个线程读取落在*同一个* *bank* 中的*不同*字，硬件会将其串行化为 $k$ 遍（**$k$ 路 *bank conflict***）。***XOR swizzling*** 将列坐标与行索引做按位异或置换，在保持 16 字节对齐的同时彻底消除冲突。

### 4. 异步数据搬运与流水线化
* ***DMA*（直接内存访问）、`cp.async`、`commit_group` 与 `wait_group`：** `cp.async` 是 Ampere 及更新架构的硬件拷贝指令，可直接将数据从 *HBM*/L2 传输到 *SRAM*（就像 ***DMA*** 引擎），完全绕过寄存器。批次由 `cp.async.commit_group` 追踪，并由 `cp.async.wait_group N` 同步。
* ***TMA*（*Tensor Memory Accelerator*）与 `mbarrier`：** Hopper 的专用硬件单元（`cp.async.bulk.tensor`），单个线程即可触发整个多维 *tile* 在 *HBM* 与 *SRAM* 之间的传输，并由硬件自动完成边界检查与 *swizzling*，通过硬件 **`mbarrier`** 对象发出完成信号。
* **软件流水线（`num_stages = S`）：** 在 *SRAM* 中分配包含 $S$ 个 *tile* 槽位的环形缓冲区，使 `cp.async`/*TMA* 能够在 *Tensor Cores* 计算当前 *tile* 的同时从 *HBM* 异步预取未来的 *tiles*。

---

## 1. LLM 推理中的 GPU 内存物理瓶颈

在 NVIDIA H100 SXM5 上，*Tensor Cores* 在 *BF16*/*FP16* 下提供 **989 TFLOP/s** 的算力，而 *HBM3* 提供 **3.35 TB/s**（约 $3.35 \times 10^{12}$ bytes/s）的带宽。将两者相除得出 ***ridge point*** 约为 $\sim 295\text{ FLOPs/Byte}$。然而在自回归 LLM *decode*（`batch_size=1..16`）期间，加载权重与 *KV-cache* 张量平均每搬运 1 字节大约只执行 **1 到 16 次 *FLOPs***——比算力屋顶低了两个数量级。

由于 *decode* 根本上受制于跨越 *HBM*–L2–*SM* 接口搬运的字节数，哪怕 *kernel* 内部出现一个微小的内存布局缺陷——一次未合并的跨步访问、16 路共享内存 *bank conflict*、标量 16 位加载，或静默的寄存器溢出——都会立即转化为线性的延迟膨胀（更高的 *ITL* / *TPOT*）以及 GPU 集群预算的浪费。

---

## 2. 合并 *HBM* 读写（128B 缓存行与 32B 扇区）

GPU 内存控制器并不会从 *HBM* 单独抓取单个 2 字节（`bf16`）或 4 字节（`fp32`）的字。硬件以固定的空间单元执行内存事务：

* **L1 缓存行（*L1 Cache Line*）：** **128 字节**，对齐到 128 字节虚拟地址边界（`addr & ~127`）。
* **L2 / *HBM* 内存扇区（*Memory Sector*）：** **32 字节**（每条 128B 缓存行包含 4 个扇区）。在现代 NVIDIA 架构（Volta 至 Blackwell）上，L1 未命中时仅向 L2/*HBM* 转发实际触及的 **32 字节扇区**，而 L1 命中则会直接服务整条 128 字节缓存行。

当一个 ***Warp***（32 个以 *SIMT* 锁步执行的线程）执行全局加载（`LDG`）或存储（`STG`）时，加载/存储单元（*LSU*）会检查跨 `lane_id = 0..31` 生成的 32 个虚拟地址，并将落入同一 32B 扇区 / 128B 缓存行的地址**合并（*coalesces*）**为最少次数的内存事务。用 PyTorch 的术语来说，沿着最内层连续维度迭代（`x[i, :]`，步长 `1`）允许 *warp* 将 32 个相邻元素打包进单次缓存行请求；而索引跨步的列切片（`x[:, j]`，步长 `4096`）则会迫使内存控制器提取 32 条独立的缓存行，并丢弃超过 90% 的已传输字节。

### 定量对比：*Coalesced* 访问 vs. 跨步（*Strided*）访问

假设一个 *warp* 每个线程加载一个 ***FP32*（4 字节）**数值（总计 128 字节有效数据）：

1. **最优 *Coalesced* 访问（`stride = 1`）：**
   * 线程 $t \in [0, 31]$ 读取 `base + t * 4`（按 128B 对齐）。
   * 全部 32 个地址都落在**单条 128 字节缓存行内**（4 个连续的 32B 扇区）。
   * 总传输量 = $128\text{ B}$。**总线利用率 = $128 / 128 = 100\%$**。

2. **未对齐的 *Coalesced* 访问（偏移 +4 字节）：**
   * 线程 0 读取 `base + 4`，线程 31 读取 `base + 128`。
   * 跨越 2 条缓存行（5 个 32B 扇区 = $160\text{ B}$）。
   * **总线利用率 = $128 / 160 = 80\%$**。

3. **跨步访问（按列主序读取行主序矩阵，`stride = 4096`）：**
   * 线程 $t$ 读取 `base + t * 4096 * 4`。
   * 每一个线程都命中**一条不同的 128B 缓存行**和**一个不同的 32B 扇区**。
   * 硬件发出 **32 次独立的 32B 扇区事务** = 从 *HBM* 传输 $32 \times 32\text{ B} = 1,024\text{ B}$（如果 L1 分配整行，则高达 $32 \times 128\text{ B} = 4,096\text{ B}$！）。
   * 有效数据 = $128\text{ B}$。**有效 *HBM* 带宽暴跌至 $128 / 1,024 = 12.5\%$**（对于 *BF16* 2 字节读取更是低至 $64 / 1,024 = \mathbf{6.25\%}$——**足足慢了 16 倍**！）。

### LLM 推理失效模式：转置的 *KV Cache* 布局

在 *PagedAttention* 或定制 *FlashDecoding* *kernels* 中，选择将 *KV cache* 存为 `[num_blocks, block_size, num_kv_heads, head_dim]` 还是 `[num_blocks, num_kv_heads, head_dim, block_size]`，即决定哪个轴的 `stride == 1`，直接支配 *coalescing*。在注意力 $Q K^T$ 运算中，*warps* 将查询向量与多个 *token* 的键向量沿 `head_dim` 做点积。如果 `head_dim` 在最内层（`stride = 1`），32 条通道正好读取单个 *token* 的 $K$ 向量中的连续元素 -> 100% *coalesced*。反之，如果 `block_size` 在最内层且 *warp* 在未经 *SRAM* 中转的情况下直接跨 `head_dim` 读取，访问就会变成跨步访问，带宽骤降 8x–16x。

---

## 3. 显式 *SRAM*（共享内存）*Tiling*

每个 GPU 流式多处理器（*SM*）都包含一块高速的、由程序员显式管理的**片上 *SRAM***（共享内存，物理上与 *L1* 数据缓存统一）：

* **NVIDIA A100：** 每 *SM* 192 KB 统一 L1/*SMEM*（最高可配置 164 KB 作为 *SMEM*）。
* **NVIDIA H100：** 每 *SM* 256 KB 统一 L1/*SMEM*（最高可配置 **228 KB** 作为 *SMEM*）。
* **延迟与带宽：** *SRAM* 提供约 20–30 个周期的延迟，以及全 GPU 超过 **19–33 TB/s** 的聚合片上带宽——比 *HBM3*（3.35 TB/s，约 400–800 周期延迟）快大约 **6x–10x**。

### *Tiling* 物理原理：放大算术强度

假设我们要计算 *BF16*（每元素 2 字节）下的 *GEMM* $C = A \times B$，其中 $A \in \mathbb{R}^{M \times K}$，$B \in \mathbb{R}^{K \times N}$。如果不使用 *SRAM tiling*，计算每个元素 $C_{i,j}$ 都要直接从 *HBM* 读取 $A$ 的 $K$ 个元素和 $B$ 的 $K$ 个元素：
$$\text{Total HBM reads} \approx M N (2K) \cdot 2\text{ B} \implies I_{\text{naive}} = \frac{2MNK}{4MNK} = 0.5\text{ FLOPs/Byte}$$

借助 **二维 *SRAM Tiling***，线程块（*CTA*）利用了 `A[i, k]` 的每个元素会被 `B` 的 `N` 列复用、而 `B[k, j]` 的每个元素会被 `A` 的 `M` 行复用的特性。*CTA* 不再从慢速 *HBM* 反复流式读取 `A` 和 `B`，而是将小分块 $A_{\text{tile}} \in \mathbb{R}^{B_M \times B_K}$ 与 $B_{\text{tile}} \in \mathbb{R}^{B_K \times B_N}$ 一次性加载进高速片上共享内存，在寄存器/*Tensor Cores* 中完成所有外积 *MMA* 运算，并累加进常驻寄存器的 $C_{\text{tile}} \in \mathbb{R}^{B_M \times B_N}$：

* **每 *K*-步的 *FLOPs*：** $2 \cdot B_M \cdot B_N \cdot B_K$
* **每 *K*-步加载的 *HBM* 字节数：** $(B_M B_K + B_K B_N) \cdot 2\text{ B}$
* ***Tile* 算术强度：**
  $$I_{\text{tiled}} = \frac{2 B_M B_N B_K}{2 B_K (B_M + B_N)} = \frac{B_M B_N}{B_M + B_N}\text{ FLOPs/Byte}$$

当 $B_M = 128, B_N = 128$ 时，$I_{\text{tiled}} = \frac{16384}{256} = 64\text{ FLOPs/Byte}$（相比朴素执行放大了 128 倍）；而当 $B_M = 256, B_N = 256$（或使用 *FP8* 1 字节操作数）时，$I_{\text{tiled}}$ 突破 **256–512 FLOPs/Byte**，成功越过 H100 *Tensor Core* 的 *ridge point*！

---

## 4. 共享内存 *Bank Conflicts* 与 *XOR Swizzling* 布局

尽管 *SRAM* 比 *HBM* 快几个数量级，但 *warp* 内结构不良的访问模式会触发**共享内存 *Bank Conflicts***，悄无声息地将吞吐量拉低高达 32 倍。

### 硬件 *Bank* 架构

NVIDIA 共享内存在物理上被组织为 **32 个独立的内存 *banks***，每个 *bank* 宽 **4 字节（32 位）**——恰好匹配一个 *warp* 的 32 个线程，就像一个 32 通道的高速公路收费站，让全部 32 个线程能在单个时钟周期内同时读取 32 个独立的 4 字节数值。连续的 4 字节字以轮询（*round-robin*）方式映射到各个 *banks*：
$$\text{bank\_id} = \left\lfloor \frac{\text{byte\_offset}}{4} \right\rfloor \bmod 32$$

在单个周期内，32 个 *banks* 中的每一个可以服务**一次 32 位读或写**：
* **0 路冲突（1 周期）：** 一个 *warp* 中的所有 32 个线程访问 32 个*互不相同*的 *banks*，**或者**多个线程读取**完全相同的 32 位字**（硬件***multicast*/*broadcast***）。
* **$k$ 路 *bank conflict*（$k$ 个周期）：** 同一个 *warp* 中的 $k$ 个线程访问恰好落在*同一个* *bank* 中的*不同* 32 位字。硬件必须将该 *warp* 的 `LDS` / `STS` 指令串行拆分为 $k$ 遍重放！

*（注：对于 64 位 `LDS.64` 或 128 位 `LDS.128` / `ldmatrix`，*warp* 分 2 个或 4 个阶段执行，每阶段包含 16 或 8 个线程；冲突在每个硬件事务阶段内部独立评估。）*

### 经典失效模式：32 步长转置冲突

假设一个 *CTA* 在 *SRAM* 中存储了一个 $32 \times 32$ 的 `float32` *tile* `smem[32][32]`（概念上就是高速片上内存中的二维 NumPy/PyTorch 数组）：
* 按行访问 `smem[row][lane_id]`：线程 `lane_id` 访问 *bank* `(row * 32 + lane_id) % 32 = lane_id` -> **32 个互异 *banks* -> 0 冲突**，全部 32 个线程在 1 个时钟周期内完成。
* 按列访问 `smem[lane_id][col]`：线程 `lane_id` 访问 *bank* `(lane_id * 32 + col) % 32 = col` -> **全部 32 个线程撞在同一个 *bank* `col` 上 -> 32 路 *bank conflict*（慢 32 倍！）**，因为硬件不得不把这 32 个请求排成一队逐个处理。

### 修复方案 1（朴素）：行填充（`smem[32][33]`）
每行增加 1 个填充浮点元素会使每行的 `col` 所属 *bank* 错开 `+1`，从而让按列访问无冲突。**为何生产级 LLM *kernels*（CUTLASS、FlashAttention、Triton）避免使用填充：**
1. 浪费 *SRAM* 容量（降低了 `num_stages` 或 *occupancy*）。
2. **破坏奇数行上的 16 字节（128 位）对齐**（`33 * 4 = 132` 字节不能被 16 整除！），导致无法使用向量化 `cp.async.cg.shared.global.L2::128B`（要求 16 字节对齐）以及 *Tensor Core* `ldmatrix` 指令！

### 修复方案 2（生产级）：*XOR Swizzling* 布局

***XOR Swizzling*** 将每行内部的列坐标与行索引做按位异或置换，既保持了 **100% 的 16 字节向量对齐**和 **零 *SRAM* 字节浪费**，又同时为行向读取/写入（`cp.async` / `STS.128`）和列向/矩阵片段读取（`ldmatrix`）保证了 **0 路 *bank conflict***。

考虑一个由 **16 字节（128 位）块（*chunks*）**组成的 $8 \times 8$ *tile*（每个块跨越 4 个连续的 4 字节 *banks*，例如 $8\text{ 个 BF16 元素} = 16\text{ B} = 4\text{ banks}$，因此一行 8 个块 = $64\text{ 个 BF16 元素} = 128\text{ B} = 32\text{ banks}$）：

$$\text{phys\_chunk\_col} = \text{logical\_chunk\_col} \oplus (\text{row} \bmod 8)$$

观察对于固定的 `logical_chunk_col = 0`，跨行 `0..7` 会发生什么：
* 第 0 行：物理块 `0 ^ 0 = 0` -> *Banks* `0..3`
* 第 1 行：物理块 `0 ^ 1 = 1` -> *Banks* `4..7`
* 第 2 行：物理块 `0 ^ 2 = 2` -> *Banks* `8..11`
* ...
* 第 7 行：物理块 `0 ^ 7 = 7` -> *Banks* `28..31`

由于 $\oplus$ 是 $\{0..7\}$ 上的一个**双射**（一对一的可逆置换，零额外内存且无需除法）：
1. **行向 `cp.async`（固定 `row` 沿 `logical_chunk_col = 0..7` 执行 16 字节写入）：** 每个 `logical_chunk_col` 映射到不同的 `phys_chunk_col`，干净地铺满全部 32 个 *banks* -> **0 *bank conflicts***，且 16 字节对齐！
2. **列向 / `ldmatrix` 读取（8 个线程在固定 `logical_chunk_col` 处读取 `row = 0..7`）：** 每一行映射到不同的物理块（每块占 4 个 *banks*）-> **0 *bank conflicts***！

```mermaid
flowchart TD
    subgraph HBM_Access["HBM 全局内存访问 (1 Warp = 32 Threads)"]
        C1["Coalesced: 线程 i 读取 base + i*4B"] --> C2["1x 128B Cache Line (4x 32B Sectors)"]
        C2 --> C3["100% HBM 总线效率"]
        S1["Strided: 线程 i 读取 base + i*4096*4B"] --> S2["32x 不同 32B Sectors (搬运 1,024B)"]
        S2 --> S3["12.5% 效率 (8x 带宽坍塌)"]
    end

    subgraph SRAM_Swizzle["SRAM 32-Bank XOR Swizzling (跨 8 行的 16B 块)"]
        U1["未 Swizzle 的列读取 (row=0..7, chunk=0)"] --> U2["所有行均映射到 Chunk 0 (Banks 0..3)"]
        U2 --> U3["8 路 Bank Conflict (8x 串行化)"]
        X1["XOR Swizzled: phys_chunk = chunk XOR row"] --> X2["第 0..7 行分别映射到 Chunks 0..7 (Banks 0..31)"]
        X2 --> X3["0 路冲突 + 16B 对齐以支持 ldmatrix / cp.async"]
    end
```

---

## 5. 向量化加载（`ld.global.v4.b32` / 128 位加载）

即使 32 个线程读取连续内存，发射窄位宽的标量加载指令（如 *BF16* 的 `LDG.E.U16` 或 *FP32* 的 `LDG.E.32`）也会出于两个硬件原因而限制吞吐量：
1. **指令发射与 *LSU* 队列饱和：** 一个 *SM warp* 调度器每周期只能发射 1–2 条指令，且加载/存储单元的 *MIO*（内存输入/输出）队列深度有限。通过 16 位标量加载为一个 *CTA* 读取 4096 个 *BF16* 元素，需要的指令数和记分牌追踪槽位比 128 位加载多出 8 倍！
2. **内存级并行（*MLP*）：** 单条 **128 位向量化加载**（`ld.global.v4.b32`，在 *SASS* 中为 `LDG.E.128`）在一条指令内为每个线程加载 **16 字节**——即 **4 个 *FP32* 元素**、**8 个 *BF16*/*FP16* 元素**或 **16 个 *FP8*/*INT8* 元素**。横跨 32 线程的 *warp*，一条 `LDG.E.128` 就能让 $32 \times 16 = 512\text{ bytes}$（4 条完整的 128B 缓存行）同时处于在途请求状态。

### *CUDA C++* 向量化加载模式与对齐规则

```cpp
// 要求: reinterpret_cast<uintptr_t>(x) % 16 == 0 且 N % 8 == 0
__global__ void scale_bf16_vec128(const __nv_bfloat16* __restrict__ x,
                                  __nv_bfloat16* __restrict__ y,
                                  float scale, int N) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < N) {
        // 直接编译为 LDG.E.128 (PTX: ld.global.v4.b32)
        uint4 vec = *reinterpret_cast<const uint4*>(x + idx);
        __nv_bfloat162* bf2 = reinterpret_cast<__nv_bfloat162*>(&vec);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bf2[i]);
            f.x *= scale;
            f.y *= scale;
            bf2[i] = __float22bfloat162_rn(f);
        }
        // 直接编译为 STG.E.128 (PTX: st.global.v4.b32)
        *reinterpret_cast<uint4*>(y + idx) = vec;
    }
}
```

**严格对齐约束：** 如果指针未按 16 字节对齐（`addr % 16 != 0`），`ld.global.v4.b32` 会触发硬件陷阱 `CUDA_ERROR_MISALIGNED_ADDRESS`。在处理任意张量偏移（例如 `N` 为奇数的切片 *batch* 行）时，生产级 *kernels* 会使用一段标量序言（*prologue*）推进到第一个 16 字节边界，接着跑 `uint4` 主循环，最后用标量/谓词尾声（*epilogue*）收尾——或者交由 *Triton* 编译器处理，它会在 `BLOCK_N` 与基址指针满足对齐时自动发射 `LDG.E.128`，并在必要时安全退回到 `LDG.E.64` / `LDG.E.32`。

---

## 6. 寄存器压力与溢出到本地内存（*Local Memory*）

寄存器是 GPU 上最快的存储层级（通过指令操作数直接编码实现 **0 周期访问延迟**，全卡聚合带宽高达 ~80+ TB/s）。在 Ampere（A100）和 Hopper（H100）上，每个 *SM* 拥有一块 **256 KB 寄存器堆**，由 **65,536 个 32 位寄存器**组成，在驻留于该 *SM* 上的所有活跃 *warps* 之间动态共享，且硬件硬性规定**每线程至多使用 255 个寄存器**。

### 基于寄存器压力的 *Occupancy* 数学

假设一个 *kernel* 编译后每线程占用 $R_{\text{thread}}$ 个 32 位寄存器，且每个 *CTA* 启动 $W_{\text{CTA}}$ 个 *warps*（$32 \cdot W_{\text{CTA}}$ 个线程）。硬件按 *warp* 粒度分配寄存器（向上取整到分配粒度，例如 Hopper 上为每 *warp* 256 个寄存器）：

$$\text{Max Active Warps per SM} = \left\lfloor \frac{65,536}{R_{\text{thread}} \times 32} \right\rfloor$$

* $R_{\text{thread}} = 32 \implies 65536 / 1024 = 64$ *warps*/*SM*（H100 上 **100% 理论 *occupancy***）。
* $R_{\text{thread}} = 64 \implies 65536 / 2048 = 32$ *warps*/*SM*（**50% *occupancy***）。
* $R_{\text{thread}} = 128 \implies 65536 / 4096 = 16$ *warps*/*SM*（**25% *occupancy***）。
* $R_{\text{thread}} = 255 \implies 65536 / 8192 = 8$ *warps*/*SM*（**12.5% *occupancy***，每 *SM* 最多 1 个 8-*warp* 的 *CTA*）。

### 静默性能杀手：寄存器溢出到本地内存

当一个激进展开的 *kernel*（例如 *FP32* 下一个过大的 *FlashAttention* 累加器 *tile* `BLOCK_M=128, BLOCK_N=128`，将 16,384 个浮点数分布到 *CTA* 各个线程上）需要**超过每线程 255 个寄存器**（或超出了 `__launch_bounds__` / `-maxrregcount` 强制施加的上限）时会发生什么？每个线程私有的寄存器堆在物理上被封顶在 255 个 32 位槽位，因此任何装不下的活跃中间变量都必须被驱逐。

`ptxas` 编译器会将多余的活跃变量**溢出（*spills*）**到 **CUDA 本地内存（`LDL` / `STL` 指令）**中。尽管名字叫“本地（*Local*）”听起来很亲切，**本地内存在物理上驻留于片外 *HBM***（经 L1/L2 缓存，采用逐线程交错寻址）！

**为何溢出（*spilling*）会摧毁推理延迟：**
1. 每次被溢出寄存器的读写都将一个 0 周期操作数变成了 `LDL`/`STL` 访存指令。
2. 若工作集超出狭小的 L1/L2 缓存或引发逐出，溢出就会产生**额外的 *HBM* 读写流量**，直接从模型权重与 *KV cache* 口中抢夺带宽！
3. 你可以在编译期通过 `nvcc --ptxas-options=-v`（观察 `spill stores`、`spill loads` > 0 bytes）或在 *Triton* 中通过 `kernel.asm["ptx"]` / *Nsight Compute*（`lmem` 流量）立即发现溢出。

---

## 7. 异步 *Global-to-Shared* 预取（`cp.async` 与多级流水线）

在 Ampere（SM80）之前，将一个 *tile* 从 *HBM* 搬运到共享内存必须经过**寄存器堆**走两步：
1. `LDG`（`HBM -> Registers`）——占用寄存器并使 *warp* 停滞等待 *HBM* 返回。
2. `STS`（`Registers -> SRAM`）——额外消耗指令发射周期。

### Ampere `cp.async` 与 Hopper *TMA* 硬件旁路

Ampere 引入了 `cp.async`（`cp.async.ca.shared.global` / `cp.async.cg.shared.global`），允许 *warp* 触发一次**异步的直接类 *DMA* 拷贝 `HBM -> L2 -> SRAM`**，彻底绕过 *SM* 寄存器堆！

* **零寄存器占用：** 在途 *tile* 传输不消耗寄存器。
* **非阻塞执行：** *warp* 为 *tile* $k+1$ 发射 `cp.async`，用 `cp.async.commit_group` 标记该批次，然后立即继续对已经停在 *SRAM* 中的 *tile* $k$ 执行数学计算（`mma.sync` / `FMA`）。
* **选择性等待：** `cp.async.wait_group N` 仅在仍有超过 $N$ 个已提交异步组未完成时才暂停 *warp*（`wait_group 0` 等待全部；`wait_group 1` 等到除最新 1 组外全部完成）。

在 **Hopper（SM90）**上，***Tensor Memory Accelerator*（*TMA*）**（`cp.async.bulk.tensor`）更进一步：一个 *warpgroup* 中的**单个线程**只需发射一条 *TMA* 描述符指令，即可搬运整个多维 *tile*（高达数十 KB），并由硬件自动完成边界钳位、*XOR swizzling* 以及 `mbarrier` 完成信号通知——将所有其他线程彻底解放出来专心计算。

### 多级软件流水线数学（`num_stages = S`）

为了将 *HBM* 往返延迟 $L_{\text{HBM}}$（单位：周期）完全隐藏在 *tile* 计算耗时 $T_{\text{compute}}$（每 *K*-*tile* 的周期数）背后，我们在共享内存中分配一个包含 $S$ 级的环形缓冲区：

$$S \ge 1 + \left\lceil \frac{L_{\text{HBM}}}{T_{\text{compute}}} \right\rceil$$

* **序言（*Prologue*）：** 在主循环之前预先为第 $0, 1, \dots, S-2$ 级发射 `cp.async`。
* **稳态迭代 $k$：**
  1. `cp.async.wait_group (S - 2)` -> 保证 *tile* $k$ 已抵达 *SRAM* 缓冲区 `k % S`。
  2. `__syncthreads()` -> 确保所有 *warps* 在读取前均能看到 *tile* $k$。
  3. 在 *SRAM* 槽位 `k % S` 上执行 *Tensor Core MMA* 计算的**同时**，硬件 *DMA* 正在把 *tile* $k + S - 1$ 流式拉入 *SRAM* 槽位 `(k + S - 1) % S`！

### 双缓冲（$S = 2$）与多级软件流水线时序图

```mermaid
sequenceDiagram
    participant Warp as "Warp / Tensor Cores"
    participant SRAM as "SRAM Ring Buffer (Stage 0, Stage 1)"
    participant DMA as "cp.async / TMA Engine"
    participant HBM as "HBM3 Global Memory"

    Note over Warp,HBM: "Prologue: 将 Tile 0 预取到 Stage 0"
    Warp->>DMA: "cp.async(Tile 0 -> Stage 0) + commit_group"
    DMA->>HBM: "读取 Tile 0 (异步 DMA, 绕过寄存器)"
    Warp->>DMA: "cp.async.wait_group 0 + bar.sync"
    HBM-->>SRAM: "Tile 0 抵达 Stage 0"

    Note over Warp,HBM: "稳态: 将 Load(k+1) 与 Compute(k) 重叠"
    Warp->>DMA: "cp.async(Tile 1 -> Stage 1) + commit_group"
    par "并发硬件执行"
        DMA->>HBM: "从 HBM 读取 Tile 1 到 SRAM Stage 1"
    and
        Warp->>SRAM: "加载 Tile 0 片段 (ldmatrix) -> 执行 MMA(Tile 0)"
    end
    Warp->>DMA: "cp.async.wait_group 0 + bar.sync"
    HBM-->>SRAM: "Tile 1 在 Stage 1 就绪"

    Warp->>DMA: "cp.async(Tile 2 -> Stage 0) + commit_group"
    par "并发硬件执行"
        DMA->>HBM: "从 HBM 读取 Tile 2 到 SRAM Stage 0"
    and
        Warp->>SRAM: "加载 Tile 1 片段 -> 执行 MMA(Tile 1)"
    end
```

---

## 页面导航

* **上一篇：** [01 — Triton 编程模型](./01-triton-programming-model.md)
* **目录：** [关卡 8 概览](./README.md)
* **下一篇：** [03 — Operator Fusion 与 CUDA Graphs](./03-operator-fusion-and-cuda-graphs.md)
