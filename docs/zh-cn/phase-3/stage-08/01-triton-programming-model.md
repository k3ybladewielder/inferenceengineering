# 01 — *Triton* 编程模型

[关卡 8 目录](./README.md) | [下一篇：Kernel 内存优化](./02-kernel-memory-optimization.md)

---

本文档解释 ***Triton*** 如何让工程师在 Python 中通过直接操作矩形数据块而非单个线程，为大语言模型（*LLM*）推理编写高速 GPU 程序。在深入代码与编译器内部机制之前，下文按依赖顺序定义了贯穿本指南的全部硬件、编译器与推理术语。

## 核心概念与术语

### 1. GPU 硬件与内存层级
* **GPU（图形处理器）与 *SM*（流式多处理器）：** GPU 包含数十至上百个独立的计算单元，称为**流式多处理器（*Streaming Multiprocessors*, *SMs*）**（例如 NVIDIA H100 拥有 132 个 *SM*）。每个 *SM* 内部包含算术单元、*warp* 调度器、寄存器以及高速片上内存。
* ***Kernel*：** 被编译为在 GPU 上跨越众多工作者（*workers*）并行执行的函数。
* ***HBM*（高带宽内存，如 *HBM3* / *HBM3e*）：** GPU 大容量的片外主显存（例如 H100 上为 80 GB）。它提供极高的容量与带宽（H100 上约 3.35 TB/s），但返回数据需要约 400–800 个时钟周期。
* ***L2 Cache* 与 *L1 Cache*：** 由硬件管理的内存缓存，用于存放最近访问过的 *HBM* 数据。***L2 cache***（H100 上约 50 MB）由全部 *SM* 共享；***L1 cache*** 容量较小，为单个 *SM* 私有。
* ***SRAM*（静态随机存取存储器）/ 共享内存（`__shared__`）：** 位于每个 *SM* 内部的高速、由程序员显式管理的片上内存（延迟约 20–30 个周期，物理上与 *L1 cache* 统一）。
* **寄存器（*Registers*）与寄存器堆（*Register File*, *RF*）：** GPU 上最快、最小的存储（0 周期访问），由 *SM* 内的每个线程私有。如果一个 *kernel* 使用了过多寄存器（超过每线程 255 个寄存器的硬件上限），超出的变量会**溢出（*spill*）**到慢速片外 *HBM*（即所谓的“本地内存 *local memory*”）。
* **缓存行（128B *Cache Line*）与内存合并访问（*Memory Coalescing*）：** GPU 内存控制器按对齐的 128 字节 ***cache lines***（以及 32 字节 *sectors*）从 *HBM* 提取数据。当相邻线程请求相邻内存地址时，它们的请求会合并为最少次数的缓存行传输，这就是 ***coalescing***。
* **虚拟内存指针、步长（*Stride*）与页错误（*Page Fault*）：** **指针**保存虚拟内存地址。**步长（*stride*）**是沿着张量某一维度移动 1 步时在内存中需要跳过的元素数量。读写超出已映射虚拟内存页范围的数据会触发**页错误（*page fault*）**（即 CUDA `illegal memory access` 错误）。

### 2. GPU 执行模型（*CUDA SIMT* vs. *Triton SPMD*）
* **线程（*Thread*）与 *Warp*：** **线程**是 GPU 上最小的顺序执行单元。***warp*** 是由 32 个线程组成的线程束，它们以锁步（*lockstep*）方式同时执行完全相同的指令。
* **线程块（*Thread Block* / *CTA*，协同线程阵列）：** 被一起分配到同一个 *SM* 上以便共享 *SRAM* 并进行同步的一组 *warps*（最多 1,024 个线程）。
* ***CUDA C++* 与 *SIMT*（单指令多线程）：** NVIDIA 基于 C++ 的 GPU 编程模型。在 ***SIMT*** 中，程序员针对单个标量线程（线程块 `blockIdx` 内的 `threadIdx`）编写代码，硬件则将 32 个线程编组为一个 *warp*。
* **控制流分叉（*Control Flow Divergence*）：** 在 *SIMT* 中，如果同一个 *warp* 内的不同线程走入不同的 `if/else` 分支，硬件必须将两条路径顺序执行一遍并屏蔽掉不匹配的线程，从而降低效率。
* **同步屏障（`__syncthreads()`、`bar.sync`、`mbarrier`）：** 暂停 *CTA* 内所有 *warps* 直到每个 *warp* 都到达屏障的指令，确保 *SRAM* 写入在读取前全局可见。
* ***Warp Shuffle*（`__shfl_xor_sync`、`shfl.sync.bfly`）：** 一种高速硬件指令，直接在*同一个* *warp* 内的线程之间交换寄存器数值，无需经过 *SRAM*。
* ***Bank Conflicts* 与 *XOR Swizzling*：** *SRAM* 被划分为 32 个独立的 4 字节 ***banks***。若同一 *warp* 内的多个线程同时访问同一 *bank* 中的不同地址，硬件会将其串行化（***bank conflict***）。***XOR swizzling*** 利用按位异或对列索引进行置换，使并发访问落入不同的 *banks*。
* ***SPMD*（单程序多数据）与程序实例（`tl.program_id`）：** 一种独立工作者在不同数据切片上运行同一段程序的执行模型。在 ***Triton*** 中，每个工作者是一个**程序实例（*Program Instance*）**（编译为一个 *CTA*），由 `tl.program_id(axis)` 标识（类似于 CUDA 的 `blockIdx`）。
* ***Triton*、`@triton.jit`、*Tile*（`tl.tensor`）与 `tl.constexpr`：** ***Triton*** 是一种 Python GPU 语言及编译器（`@triton.jit` 标记一个待编译的 *kernel*）。不同于标量线程，*Triton* 变量是多维矩形数据块，称为 ***tiles***（`tl.tensor`），其维度必须是编译期确定的 2 的幂次常量（`tl.constexpr`）。

### 3. 数值格式、硬件单元与内存指令
* **精度格式（`FP32`、`FP16`、`BF16`、`FP8`、`int32`、`int64`）：**
  * `FP32`（32 位浮点，4 字节）：用于精确累加的标准单精度格式。
  * `FP16` / `BF16`（16 位浮点，2 字节）：用于 LLM 权重与激活值的半精度格式（`BF16` 保留了 `FP32` 宽广的数值范围）。
  * `FP8`（8 位浮点，1 字节）：用于高吞吐推理的超紧凑格式。
  * `int32` / `int64`：用于索引与指针算术的 32 位和 64 位有符号整数。
* ***Tensor Cores* 与 *MMA*（`wmma`、`mma.sync`、`wgmma`、`nvidia_mma`、`tl.dot`）：** 每个 *SM* 内部专用的矩阵数学硬件，在 *tiles* 上执行高速矩阵乘累加（***MMA***）指令（在 *Triton* 中为 `tl.dot`）。
* **向量化加载/存储（`LDG.E.128`、`STG`）与谓词加载（`@P0 LDG.E`、`SEL`）：** **向量化**指令用单条指令为每个线程加载或存储 128 位（16 字节），替代多条窄指令。**谓词（*predicated*）**加载（*Triton* 中的 `mask=`）会抑制越界通道的 *HBM* 事务，而 `SEL`（选择）指令则用安全的回退值（`other=`）填充被掩码屏蔽的寄存器。
* **异步预取（`cp.async`、*TMA*、`num_stages`）：** 硬件拷贝引擎（Ampere 上的 `cp.async`、Hopper 上的 ***TMA* — *Tensor Memory Accelerator***），可在 *SM* 计算较早 *tiles* 的同时，在后台将后续 *tiles* 从 *HBM* 流式传输至环形 *SRAM* 缓冲区（深度为 `num_stages`）。
* ***PTX* 缓存修饰符（`.ca`、`.cg`）与淘汰策略（`evict_first`、`evict_last`）：** 底层提示符，控制加载是同时缓存在 L1+L2（`.ca`）还是仅缓存于 L2（`.cg`），以及流式数据是否应被标记为优先从 L2 淘汰（`evict_first`），从而保护可复用的数据（`evict_last`）。

### 4. 编译器栈、自动调优与 LLM 推理概念
* ***Triton* 编译流水线（`AST`、`SSA`、`TTIR`、`TTGIR`、`LLVM IR`、`PTX`、`SASS`、`CUTLASS`）：**
  * **AST（抽象语法树）：** Python *kernel* 代码的树状结构。
  * **SSA（静态单赋值）：** 每个变量仅赋值一次的编译器中间形式。
  * **TTIR（*Triton IR*）：** 与硬件无关的 *tile* 级中间表示。
  * **TTGIR（*Triton GPU IR*）：** 面向 GPU 的中间表示，负责分配寄存器/*SRAM* 布局（`#triton_gpu.blocked`、`#triton_gpu.shared`、`#triton_gpu.nvidia_mma`、`#triton_gpu.dot_op`）、插入 `bar.sync` 以及调度 `cp.async`。
  * **LLVM IR 与 NVVM / NVPTX：** 进一步降级为 ***PTX***（NVIDIA 与硬件无关的虚拟汇编）的底层编译器 IR。
  * **SASS（`ptxas` / *Cubin*）：** 由 `ptxas` 汇编而成的原生 *SM* 机器码。***CUTLASS*** 是 NVIDIA 手工调优的矩阵运算 C++ 模板库。
* **启动网格（*Launch Grid*）、`cuLaunchKernel` 与 *GigaThread Engine*：** 通过 `cuLaunchKernel` 启动 *kernel* 时需指定 1D/2D/3D 的程序实例**网格**，GPU 的 ***GigaThread Engine*** 会将其分波次（*waves*）分发至各个 *SM*。
* ***L2 Cache Swizzling*（`tl.swizzle2d`、`GROUP_SIZE_M`）：** 重新排序 2D 网格索引，使多个 *SM* 并发执行一块紧凑的正方形输出 *tiles*，从而最大化共享 L2 缓存命中率。
* **自动调优（`@triton.autotune`、`BLOCK_SIZE`、`num_warps`、`num_stages`）：** 在针对给定输入形状首次运行时，对候选 *tile* 大小（`BLOCK_SIZE`）、每 *CTA* 的 *warp* 数（`num_warps`）与流水线级数（`num_stages`）进行基准测试，并缓存最快的配置。
* ***GEMM* 与 *Arithmetic Intensity*：** ***GEMM*** 即通用矩阵乘法（$C = A \times B$）。***Arithmetic Intensity*** 是从内存每搬运 1 字节所执行的 *FLOPs*；***memory-bandwidth-bound* *kernels*** 等待 *HBM* 传输，而 ***launch-latency-bound* *kernels*** 则等待 CPU 分发 *kernel*。
* **LLM 推理 *Kernels*（`RMSNorm`、`Residual Add`、`RoPE`、`KV Cache`、`PagedAttention`、`SwiGLU`、`Softmax`）：**
  * ***RMSNorm* 与 *Residual Add*：** 按均方根幅度归一化隐藏激活值，并加上跳跃连接（$h = x + r$）。
  * ***RoPE*（旋转位置编码）：** 通过旋转查询/键向量来编码 *token* 位置。
  * ***KV Cache* 与 *PagedAttention*：** 跨 *token* 缓存过去的 *Key*/*Value* 向量；***PagedAttention*** 将它们存放在固定大小的非连续内存块中。
  * ***SwiGLU* 与 *Softmax*：** ***SwiGLU*** 是一种门控前馈激活函数；***Softmax*** 将原始分数（*logits*）转化为概率。

---

## 1. 块级编程：跨程序实例的 *SPMD* vs. *CUDA SIMT*

在原生 *CUDA C++* 中，工程师使用 ***SIMT*（单指令多线程）**模型在**标量线程粒度**上编写 *kernels*。每一条指令都是从线程块（`blockIdx.x`, `blockDim.x`）内单个线程（`threadIdx.x`, `threadIdx.y`, `threadIdx.z`）的视角书写的。为了完成一次高吞吐的 *tile* 操作——例如加载一个二维激活块、沿行归约或喂给 *Tensor Cores*——CUDA 程序员必须手动完成：

1. 计算每个线程的全局坐标以及向量对齐。
2. 分配 `__shared__` 内存数组，并计算带填充或 *swizzled* 的块内索引以避免 *SRAM* *bank conflicts*。
3. 在生产者写入与消费者读取之间显式插入 `__syncthreads()` 屏障。
4. 实现 *warp* 级洗牌归约（`__shfl_xor_sync`），再紧接跨 *warp* 的共享内存归约。

***Triton*** 将编程抽象提升了一个层级，同时保留了对 *HBM* 流量与 *kernel fusion* 的裸金属级控制力。*Triton* 采用跨**程序实例（*program instances*）**（即 *tiles*）的**块级 *SPMD*（单程序多数据）**执行模型，而非单个线程。对于 PyTorch 用户，其心智模型非常直观：你不再编写每次只处理 `torch.Tensor` 某一行的 Python `for row_idx in range(M):` 循环，而是把该循环体写成 `@triton.jit` 函数，GPU 会同时执行全部 `M` 次迭代——每一次迭代作为独立的**程序实例**在流式多处理器（*SM*）上运行。

* **在 CUDA（*SIMT*）中：** 每个执行实例是一个*标量线程*；*kernel* 中的变量保存标量寄存器（`float`、`half`、`float4`），跨 *tile* 的并行性由 `threadIdx` 显式索引。
* **在 *Triton*（块级 *SPMD*）中：** 每个执行实例是整个**程序实例**（最终编译为一个 CUDA 线程块 / 协同线程阵列，即 *CTA*）。*Triton* *kernel* 内的变量是**多维寄存器/*SRAM* *tiles***（`tl.tensor`），其形状必须是编译期确定的 2 的幂次常量（`tl.constexpr`）。要求 `tl.constexpr` 形状使得 *Triton* 编译器能够在生成 GPU 机器码之前静态确定所需的确切硬件寄存器数量、*SRAM* 缓冲区大小与向量化加载指令——如果 *tile* 形状在运行时动态变化，这是无法做到的。

| 架构维度 | *CUDA C++*（线程级 *SIMT*） | *Triton*（块级 *SPMD*） |
| --- | --- | --- |
| ***Kernel* 逻辑单元** | 单个标量线程（`threadIdx`） | 整个 *tile* / *CTA*（`tl.program_id`） |
| **主要数据类型** | 标量 / 短向量（`float`、`float4`） | 2 的幂次 N 维张量 *tiles*（`[BLOCK_M, BLOCK_N]`） |
| **内存合并访问（*Coalescing*）** | 手动维护线程到地址的映射 | 编译器合成的分块布局（`#triton_gpu.blocked`） |
| ***SRAM* 与 *Bank Conflicts*** | 手动 `__shared__` 分配 + *XOR swizzling* | 编译器托管的 *SRAM* 缓冲区与布局转换 |
| **同步机制** | 显式 `__syncthreads()`、`bar.sync`、`mbarrier` | 由 *TTGIR* 降级 *pass* 隐式插入 |
| ***Tensor Core MMA*** | 显式 `wmma` / `mma.sync` / `wgmma` 片段 | 单条 `tl.dot(a, b)` 降级为 `nvidia_mma` |
| **控制流分叉** | 逐线程 *warp* 分叉掩码 | 整个 *tile* 统一；通过 `tl.where` / `mask=` 做逐元素掩码 |

由于 ***Triton* 用户代码中没有 `threadIdx` 的概念**，*Triton* 程序员不会在 *tile* 内部意外引入 *warp* 内控制流分叉，也不会把共享内存 *bank* 索引算错。相反，程序员只需表达每个程序实例拥有**哪一块数据 *tile*** 以及用**什么数学运算**变换这块 *tile*；而 *Triton* 编译器则会决定 *CTA* 内的 `num_warps * 32` 个硬件线程各自在寄存器中持有哪几个元素、如何通过 *SRAM* 中转，以及何时发射 `bar.sync`。

用 PyTorch 的话说，像 `y = x + r` 这样的标准 *eager* 操作会分发预编译好的 CUDA *kernels*，其中每个标量线程计算单个元素 `y[i] = x[i] + r[i]`。而在 *Triton* 中，你的 *kernel* 看起来就像在某个切片（例如一个 `[4096]` 的 *token* 行或一个 `[128, 128]` 的矩阵 *tile*）上运行的向量化 NumPy/PyTorch 代码，同时在数百个 *SM* 上并行飞驰。要求 *tile* 维度为编译期 2 的幂次常量（`tl.constexpr`），使得编译器能够用极快的移位操作而非慢速运行时除法，将这些 *tiles* 映射到 32 线程 *warps*、128 字节缓存行以及固定尺寸的 *Tensor Core* 指令上。

### 对 LLM 推理工程的影响

在标准稠密 *GEMM* 之外的 LLM 推理 *kernels*——例如**融合 *RMSNorm* + *Residual Add* + *FP8* 量化**、**融合 *RoPE* + *KV-Cache* 散射**、***PagedAttention decode*** 以及**融合 *SwiGLU***——绝大多数都处于 ***memory-bandwidth-bound*** 或 ***launch-latency-bound*** 状态。用纯 CUDA 达到 *HBM3*/*HBM3e* 理论带宽的 80–90%，需要编写数百行用于向量化加载、*warp* 归约与架构专属 `cp.async` 流水线的样板代码。而 *Triton* 让推理工程师能用大约 30 行 Python 代码精确表达融合后的 *HBM* 访问模式，同时生成足以媲美手工调优 *CUTLASS*/*CUDA C++* 的 *SASS* 代码。

---

## 2. `tl.program_id` 与启动网格映射

从 Python 启动一个 *Triton* *kernel* 时，你需要指定一个**启动网格（*launch grid*）**——一个 1D、2D 或 3D 元组 `(grid_x, grid_y, grid_z)`（或者一个根据自动调优后的 `BLOCK_SIZE` 元数据求值的 `lambda meta: (...)` 可调用对象）。从概念上讲，启动网格等价于嵌套的 Python `for` 循环遍历 `(pid_x, pid_y, pid_z)`，其中每次迭代彼此独立，并在 GPU 的各个 *SM* 上并发分发。在 *kernel* 内部，`tl.program_id(axis)` 返回当前程序实例沿着 `axis`（`0`、`1` 或 `2`）从零开始的整数索引，直接对应于 CUDA 的 `blockIdx.x`、`blockIdx.y` 与 `blockIdx.z`。

```python
pid_m = tl.program_id(axis=0)  # 类似于 blockIdx.x
pid_n = tl.program_id(axis=1)  # 类似于 blockIdx.y
pid_b = tl.program_id(axis=2)  # 类似于 blockIdx.z
```

### 推理 *Kernels* 中的网格映射策略

1. **1D 每行一个程序实例映射（*Norms*、*Softmax*、*RoPE*、逐元素操作）：**
   对于形状为 $[M, N]$ 的隐藏激活张量，其中 $M = B \cdot T$（*batch* $\times$ 序列 *tokens*）且 $N = d_{\text{model}}$，归约 *kernel* 为每个 *token* 行映射一个程序实例：
   $$\text{grid} = (M,)$$
   `row_idx = tl.program_id(0)`。在概念上，这相当于启动 $M$ 个并行的 Python 工作者，其中第 `row_idx` 号工作者处理 `X[row_idx, :]`。如果 $N$ 能装进 *SRAM*/寄存器（典型 LLM 的 $d_{\text{model}} \in [2048, 8192]$），则整行通过一个大小为 `BLOCK_N = triton.next_power_of_2(N)` 的向量化 *tile* 一次性加载。如果 $N$ 极大（例如融合交叉熵 / *Top-K* 采样中的词表 *logits* $V = 128,256$ 或 $151,936$），*kernel* 就在单个程序实例内部以 `BLOCK_N` 为分块步长循环处理。

2. **2D *L2-Cache* 友好的分组映射（*GEMM* / 线性投影）：**
   在朴素的 2D 网格 `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))` 中，CUDA 会沿着 `blockIdx.x`（行）或 `blockIdx.y` 顺序分发 *CTAs*。如果第 0 行在推进到第 1 行之前横跨了 64 个水平输出 *tiles*，那么运行第 0 行的 *SMs* 会把 $B$ 矩阵（`[K, N]`）全部 64 个列 *tiles* 流经 50 MB 的 *L2 cache*，在第 1 行甚至还没开始时就把早期的 $B$ *tiles* 淘汰出去了。于是后续每一行都会遭遇 *L2 cache misses*，不得不重新从慢速 *HBM* 提取 $B$。
   为了避免这一点，*Triton* *kernels* 将 `GROUP_SIZE_M` 行编成一组（`tl.swizzle2d` 或手动分组索引）：

   ```python
   pid = tl.program_id(axis=0)
   num_pid_m = tl.cdiv(M, BLOCK_M)
   num_pid_n = tl.cdiv(N, BLOCK_N)
   num_pid_in_group = GROUP_SIZE_M * num_pid_n
   group_id = pid // num_pid_in_group
   first_pid_m = group_id * GROUP_SIZE_M
   group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
   pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
   pid_n = (pid % num_pid_in_group) // group_size_m
   ```

   在 *SMs* 上并发执行一块 `GROUP_SIZE_M x GROUP_SIZE_M` 的正方形输出 *tiles*，能够最大化共享 *L2 cache* 在 $A$ 与 $B$ 两个矩阵 *tiles* 上的命中率，将有效 *HBM* 效率提升 15–30%。

---

## 3. 多维指针算术（`offs`、步长 *Strides*）

与通过 `tensor[i, j]` 抽象索引的 C 数组或 PyTorch 张量不同，***Triton* 直接在原始虚拟内存指针构成的张量上操作**。每一个指针算术表达式都会生成一个地址 *tile*（元素类型为 `tl.pointer_type` 的 `tl.tensor`）。

### 使用 `tl.arange` 与步长构造地址 *Tiles*

考虑一个形状为 `(M, N)`、内存步长为 `(stride_xm, stride_xn)` 的二维激活张量 `X`（在 Python 中通过 `X.stride(0), X.stride(1)` 获取——单位为*元素个数*，而非字节）。在 PyTorch 中，每个张量底层都由 GPU 显存中的一段平坦一维缓冲区支撑，而切片或转置视图（`X.transpose(0, 1)`）保留同一份缓冲区但改变了步长（`stride_xm != N` 或 `stride_xn != 1`）。*Triton* 利用这些精确步长，通过 NumPy/PyTorch 风格的广播（`[:, None]` 和 `[None, :]`）在寄存器中算出二维内存地址 *tile*。

在 *Triton* *kernel* 内部：

```python
row_id = tl.program_id(0)
# 一维索引向量: [0, 1, 2, ..., BLOCK_N - 1]
col_offs = tl.arange(0, BLOCK_N)
# 标量基址指针偏移到 row_id 起始处，并跨 col_offs 广播
x_ptrs = X_ptr + row_id * stride_xm + col_offs * stride_xn
```

对于形状为 `[BLOCK_M, BLOCK_N]` 的 **2D *tile***（例如从 *Paged KV Cache* 加载一个 $K$ 块，或加载 *GEMM* 矩阵）：

```python
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # 形状: [BLOCK_M]
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # 形状: [BLOCK_N]

# 使用 [:, None] 与 [None, :] 做外积广播 -> 形状: [BLOCK_M, BLOCK_N]
ptrs = Base_ptr + (offs_m[:, None] * stride_m + offs_n[None, :] * stride_n)
```

### 关键边界情况：`int32` 指针偏移溢出

默认情况下，`tl.arange(0, BLOCK)` 生成的是 `tl.int32` 值（范围为 $[-2^{31}, 2^{31}-1]$，最大约 $2.14 \times 10^9$）。在大上下文 LLM 推理中：

* 假设一个 *KV Cache* 张量的形状为 `[num_blocks=16384, num_kv_heads=8, block_size=16, head_dim=128]`，`stride_block = 8 * 16 * 128 = 16,384`。总元素数 = $268,435,456$（仍在 `int32` 范围内）。
* 现在假设一个 *batched prefill* 激活张量或巨大的 *KV* 池超过了 $2^{31}$ 个元素（例如 *BF16* 下的 16 GB = $8 \times 10^9$ 个元素！）。用 `int32` 计算 `row_id * stride_xm` 会静默地**回绕溢出为负偏移量**，导致非法内存访问或静默数据损坏！

**铁律：** 当张量元素数可能超过 $2^{31}$ 时，务必在乘法前将大的行/*batch* 索引或步长强制转换为 `tl.int64`（`row_id.to(tl.int64) * stride_xm`），同时在安全的情况下保持内层连续的 `tl.arange(0, BLOCK_N)` 为 `int32`（或按需提升）（注意：GPU 上的 64 位整数乘法使用模拟的/多周期 `IMAD` 指令，而 32 位 `IMAD` 只需单周期，因此仅对外部步长做类型提升）。

### `tl.make_block_ptr`（结构化块指针）

*Triton* 还为规则步长的 2D+ 张量提供了 `tl.make_block_ptr`，将 `base`、`shape`、`strides`、`offsets`、`block_shape` 与 `order` 封装在一起：

```python
a_block_ptr = tl.make_block_ptr(
    base=A_ptr,
    shape=(M, K),
    strides=(stride_am, stride_ak),
    offsets=(pid_m * BLOCK_M, 0),
    block_shape=(BLOCK_M, BLOCK_K),
    order=(1, 0),  # 内层维度 1 (K) 在内存中连续
)
```

`tl.make_block_ptr` 促成了两项重大编译器优化：
1. 通过 `boundary_check=(0, 1)` 与 `padding_option="zero"` 自动执行边界检查，无需手动广播掩码。
2. 在 Hopper（SM90）上直接降级为 ***TMA*（*Tensor Memory Accelerator*）**硬件描述符（`cp.async.bulk.tensor.2d`），将地址生成与边界钳位从 *SM* 寄存器卸载到专用硅片硬件上。

---

## 4. 边界掩码（`mask=...`, `other=0.0`）与缓存提示

由于 *Triton* 的 *tile* 维度（`BLOCK_M`、`BLOCK_N`）**必须是 2 的幂次**，真实世界中的 LLM 维度经常与 *tile* 尺寸不对齐：
* Qwen2.5-7B 隐藏维度：$d_{\text{model}} = 3584$（需要 `BLOCK_N = 4096`，留下 $512$ 个填充通道！）。
* Llama-3-8B / 70B 词表：$V = 128,256$（需要 `BLOCK_V = 131072` 或分块循环，其中最后一块仅部分元素有效）。
* *Continuous batching* 中的可变 *batch*/序列长度 $M = \sum_{r} L_r$（任意整数）。

在没有掩码的情况下加载或存储越界通道，要么会触发 CUDA `illegal memory access` 故障（如果跨越了虚拟内存页边界），要么会静默覆盖 PyTorch 缓存分配器中的相邻张量——因为 PyTorch 会把多个 `torch.Tensor` 分配紧挨着塞在同一个预分配的 GPU 显存池里！

### 掩码机制与 `other` 中性填充值

每一次 `tl.load` 和 `tl.store` 都接受一个与指针 *tile* 形状完全相同的布尔掩码张量：

```python
mask = col_offs < N
x = tl.load(x_ptrs, mask=mask, other=0.0)
```

* **`mask=False` 的硬件行为：** 在 NVIDIA GPU 上，`tl.load` 降级为谓词加载指令（`@P0 LDG.E ...`）或大小为 0 的掩码 `cp.async`。被掩码关闭的通道**不会发起任何 *HBM* 事务**，也**永远不会触发页错误**。
* **`other=...` 的关键作用：** 当 `mask=False` 时，该通道的目标寄存器原本会残留未初始化的垃圾数据（或者上一轮循环遗留在该寄存器里的陈旧数值！）。提供 `other=...` 会发射一条寄存器 `SEL`（选择）指令，或者用后续归约运算的精确中性单位元来初始化该寄存器：
  * **求和 / 均值 / *RMSNorm*（$\sum x_i^2$）：** `other=0.0` 确保填充通道对总和贡献 $0^2 = 0$，而最终除法使用真实的运行时 `N`（而非 `BLOCK_N`）。
  * ***Softmax*（$\max_i x_i$ 与 $\sum e^{x_i - m}$）：** 必须是 `other=-float("inf")`！如果你在 *Softmax* 中误设 `other=0.0`，当所有有效 *logits* 均为负数时（例如 $[-5.0, -3.0, -8.0]$），填充的 `0.0` 通道会在 `tl.max` 中胜出从而污染 `m`，并且 $e^{0.0 - m} = 1.0$ 会彻底破坏归一化分母 $\ell$！
  * **乘积归约：** `other=1.0`。
* **存储（*Stores*）：** `tl.store(y_ptrs, y, mask=mask)` 会彻底抑制越界通道的写入事务。

### 内存缓存修饰符与淘汰策略

`tl.load` 与 `tl.store` 暴露了对 LLM *decode* 带宽至关重要的 *PTX* 级缓存提示：

* `cache_modifier=".ca"`（在所有层级缓存：L1 + L2）——适用于权重或共享查询等可复用张量的默认设置。
* `cache_modifier=".cg"`（仅在全局层级缓存：仅 L2，绕过 L1）——避免冲刷掉狭小的每 *SM* *L1 cache*（例如流式读取庞大的 *KV cache*）。
* `eviction_policy="evict_first"`——将流式激活读取标记为最低 L2 优先级，防止它们将热门模型权重或共享前缀 *KV* 块挤出 50 MB 的 *L2 cache*（后者应标记为 `evict_last`）。

---

## 5. 编译器托管的 *SRAM* 布局与 *Coalescing*

在程序员从未指定 `threadIdx` 或 `__shared__` 的情况下，*Triton* 是如何将 `tl.sum(x * x, axis=1)` 或 `tl.dot(a, b)` 这类高层 *tile* 表达式翻译为 *warp* 同步的 *SASS* 机器码的？秘密在于附加在每一个张量 *SSA* 值上的 ***TTGIR*（*Triton GPU Intermediate Representation*）布局属性**。

### 核心 *TTGIR* 布局编码

1. **`#triton_gpu.blocked<{sizePerThread, threadsPerWarp, warpsPerCTA, order}>`**：
   描述逻辑 N 维张量是如何在**寄存器**中划分到 *CTA* 各个线程上的。
   * `order = [1, 0]`：维度 1（列）在 *warp* 内的相邻线程（`lane_id = 0..31`）之间变化最快。
   * `sizePerThread = [1, 4]`（针对 *BF16*/*FP32*）或 `[1, 8]`（针对 *FP16*/*BF16* = 16 字节）：每个线程在寄存器中持有 4 个或 8 个连续的列元素，促使编译器为每个 *warp* 发射单条 **128 位向量化合并加载指令（`LDG.E.128`）**！
   * `threadsPerWarp = [1, 32]`：一个 *warp* 的全部 32 条通道沿着 `order[0]` 跨越连续的列，保证一个 *warp* 向 *HBM* 请求单条对齐的 **128 字节缓存行**。
   * `warpsPerCTA = [4, 1]`：*CTA* 内的 4 个 *warps* 并发处理 4 个不同的行，行内归约时零跨 *warp* 通信！

2. **`#triton_gpu.shared<{vec, perPhase, maxPhase, order}>`**：
   描述 *tile* 如何驻留在 **共享内存（*SRAM*）** 中。当 `num_stages >= 2` 或某些布局转换无法纯在寄存器内完成时，*Triton* 会分配 *SRAM* 并自动计算出 ***XOR swizzling* 参数（`perPhase`、`maxPhase`、`vec`）**，从而在 *HBM*->*SRAM*（`cp.async`）与 *SRAM*->寄存器（`ldmatrix`）两种传输期间一举消除 *bank conflicts*。

3. **`#triton_gpu.nvidia_mma` 与 `#triton_gpu.dot_op`**：
   *Tensor Core* 指令（Ampere/Ada 上的 `mma.sync.aligned.m16n8k16`，或 Hopper 上的 `wgmma.mma_async.m64nNk16`）所强制要求的硬件寄存器片段布局。

### 自动布局转换与屏障插入

每当一个操作产出布局 A 的张量（例如合并加载后的 `#blocked`），而消费者需要布局 B（例如供 `tl.dot` 使用的 `#dot_op`，或供列归约使用的转置 `#blocked`）时：

* **同 *warp* / 低成本置换：** 直接降级为 *warp* 内寄存器洗牌（对于 `tl.sum` 或 `tl.max` 等归约操作使用 `shfl.sync.bfly`）。
* **跨 *warp* 置换（例如 `warpsPerCTA = [1, 4]` 跨 4 个 *warps* 执行行归约）：** 编译器分配一小块共享内存暂存区，发射 `STS`（写入共享内存），插入 `bar.sync`（`__syncthreads()`），然后读回并在 4 个 *warp* 代表之间完成归约。
* **死代码与冗余屏障消除：** 后续的 *TTGIR* 优化 *pass* 会合并相邻的布局转换并将 `bar.sync` 屏障数量降至最低。

### *Triton* 编译流水线

```mermaid
flowchart LR
    A["Python Kernel AST (@triton.jit)"] -->|"AST 访问器 + constexpr 特化"| B["Triton IR / TTIR (硬件无关的 Tile SSA)"]
    B -->|"目标无关优化 (CSE, 内联, LICM)"| C["Triton GPU IR / TTGIR (Blocked, Shared, MMA 布局)"]
    C -->|"Coalescing, Swizzling, cp.async 流水线化, 屏障插入"| D["LLVM IR (NVVM 内建函数, 显式 Thread/Warp 映射)"]
    D -->|"LLVM NVPTX 后端"| E["PTX 虚拟 ISA (硬件无关汇编)"]
    E -->|"ptxas 汇编器 (寄存器分配, 指令调度)"| F["SASS 二进制 Cubin (原生 SM 机器码)"]
```

---

## 6. 基于 `BLOCK_SIZE`、`num_warps` 与 `num_stages` 的 `@triton.autotune`

不同代际的 GPU（A100 vs. L40S vs. H100 vs. B200）以及不同输入形状（`N = 2048` vs. `N = 8192`）的最优 *kernel* 超参数差异巨大。硬编码 *tile* 尺寸白白浪费了 20–50% 的性能。*Triton* 的 `@triton.autotune` 装饰器会在每个不同形状键首次调用时，在目标芯片上对一组 `triton.Config` 候选配置进行基准测试，将最快的配置缓存在内存/磁盘中，并在之后以零运行时开销直接分发。

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 2048}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 4096}, num_warps=8, num_stages=4),
    ],
    key=["N"],  # 仅当隐藏维度 N 改变时重新自动调优
)
```

### 每个旋钮的物理意义与权衡

1. **`BLOCK_SIZE`（`BLOCK_M`、`BLOCK_N`、`BLOCK_K`）：**
   * **决定因素：** 算术强度（寄存器/*SRAM* 中的数据复用）、向量化宽度以及尾部填充浪费。
   * **过小：** 延迟隐藏不足、算术强度过低（在 *GEMM*/注意力中）、循环迭代次数过多，或产生过多 *CTAs* 引起调度器开销。
   * **过大：** 寄存器堆溢出（溢出到 *HBM* 本地内存！）、*SRAM* 容量耗尽（使每 *SM* 活跃 *CTA* 数跌至 1），或当 $N \ll \text{BLOCK\_N}$ 时造成大量尾部浪费。

2. **`num_warps`（每 *CTA* 的 *warp* 数；`threads_per_block = num_warps * 32`）：**
   * **决定因素：** *CTA* 内部并发度与归约延迟。
   * **权衡：** 每 *CTA* 更多 *warps*（例如 8 或 16 个 *warps* = 256 或 512 个线程）能在单个块内部更好地隐藏指令/内存延迟，并加速并行逐元素操作。但每个 *CTA* 会占用固定的 *SMEM* 分配，并共享 *SM* 的 65,536 个寄存器池（若每 *SM* 仅 1 个 *CTA*，每线程上限为 `65536 / (num_warps * 32)` 个寄存器；若驻留 2 个以上 *CTA* 则更少）。对于小行宽（`N <= 1024`），`num_warps=4` 可避免将线程浪费在跨 *warp* 屏障归约上；对于 `N >= 4096`，`num_warps=8` 或 `16` 则能打满 *HBM* 发射队列。

3. **`num_stages`（软件流水线环形缓冲区深度）：**
   * **决定因素：** 编译器使用 `cp.async`（Ampere+）或 *TMA*（Hopper+）从 *HBM* 异步预取到环形共享内存缓冲区的提前 *tile* 级数。从概念上讲，`num_stages` 就像 PyTorch 中的 `DataLoader(prefetch_factor=num_stages)`，将慢速数据抓取与当前计算重叠，使计算单元永不空闲等待下一批数据。
   * **`num_stages=1`：** 同步加载 -> 停滞约 500 周期等待 *HBM* -> 计算 -> 重复。
   * **`num_stages=3` 或 `4`：** 当 *Tensor Cores* / *ALUs* 在计算 *tile* $k$ 时，`cp.async` 引擎同步将 *tiles* $k+1$ 与 $k+2$ 从 *HBM* 流式拉入不同的 *SRAM* 环形缓冲区槽位，彻底隐藏 *HBM* 延迟。
   * **代价：** 将共享内存消耗乘以 `num_stages` 倍：
     $$\text{SMEM}_{\text{bytes}} \approx \text{num\_stages} \times \text{TileBytes}$$
     在 H100 上（每 *SM* 最大 228 KB *SMEM*），如果一个 *FP16* *GEMM* *tile* 占 64 KB（`BLOCK_M=128, BLOCK_N=128, BLOCK_K=64`），`num_stages=3` 需要 $192\text{ KB}$（可容纳 1 个 *CTA*/*SM*），而 `num_stages=4` 则需要 $256\text{ KB}$（> 228 KB，导致编译失败或静默回退级数！）。

### 程序网格向 GPU *SMs* 的分发过程

```mermaid
sequenceDiagram
    participant Host as "Host Python & Triton Runtime"
    participant Driver as "CUDA Driver & GigaThread Engine"
    participant SM0 as "SM 0 (Warp Schedulers + RF + SRAM)"
    participant SM1 as "SM 1 (Warp Schedulers + RF + SRAM)"
    participant HBM as "HBM3 / L2 Cache"

    Host->>Host: "按键 (M, N) 查询 autotune 缓存 -> 选定 Config"
    Host->>Driver: "cuLaunchKernel(cubin, grid=(M, 1, 1), block=(num_warps*32, 1, 1), smem_bytes)"
    Driver->>SM0: "分配程序实例 pid=0 (CTA 0)"
    Driver->>SM1: "分配程序实例 pid=1 (CTA 1)"
    Note over SM0,SM1: "硬件 GigaThread 跨所有 SM 调度 CTA 波次"
    SM0->>HBM: "为 tile pid=0 发起合并的 128B LDG / cp.async"
    SM1->>HBM: "为 tile pid=1 发起合并的 128B LDG / cp.async"
    HBM-->>SM0: "将缓存行返回至寄存器 / SRAM 各级"
    HBM-->>SM1: "将缓存行返回至寄存器 / SRAM 各级"
    SM0->>SM0: "在 CTA 0 内执行 warp shuffles / MMA / bar.sync"
    SM1->>SM1: "在 CTA 1 内执行 warp shuffles / MMA / bar.sync"
    SM0->>HBM: "对输出 tile pid=0 执行带掩码合并 STG 存储"
    SM1->>HBM: "对输出 tile pid=1 执行带掩码合并 STG 存储"
    Driver->>SM0: "SM0 完成 -> GigaThread 分发队列中的下一个 pid=K"
```

---

## 7. 完整注释 *Kernel* 实例：*Triton* 融合 *Residual Add + RMSNorm*

下面是一个完整的、生产级别的 *Triton kernel*，实现 **融合 *Residual Add + RMSNorm***：

$$h_i = x_i + r_i, \qquad y_i = \frac{h_i}{\sqrt{\frac{1}{N}\sum_{j=0}^{N-1} h_{j}^2 + \epsilon}} \cdot \gamma_i$$

注意这个单一 *kernel* 如何取代两个独立的 PyTorch *kernels*（`add` + `rms_norm`）、干净地写回更新后的残差 `h`（若下一个 *Transformer* 层需要）、在 `tl.float32` 中累加方差以防止 *BF16*/*FP16* 精度坍塌，并优雅地处理任意非 2 的幂次的 `N`。

```python
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=16, num_stages=1),
    ],
    key=["N", "BLOCK_N"],
)
@triton.jit
def fused_add_rmsnorm_kernel(
    X_ptr,          # [M, N] 输入激活 (BF16/FP16)
    R_ptr,          # [M, N] 残差流输入/输出 (BF16/FP16)
    W_ptr,          # [N]    RMSNorm gamma 权重 (BF16/FP16)
    Y_ptr,          # [M, N] 归一化输出 (BF16/FP16)
    stride_xm,      # X 的行步长（单位：元素）
    stride_rm,      # R 的行步长（单位：元素）
    stride_ym,      # Y 的行步长（单位：元素）
    N,              # 真实隐藏维度（无需是 2 的幂次）
    eps,            # 数值稳定性 epsilon (例如 1e-5 或 1e-6)
    BLOCK_N: tl.constexpr,  # 编译期 >= N 的 2 的幂次 tile 宽度
):
    # 1. SPMD 程序 ID: 1 个程序实例 (CTA) 独占恰好 1 个 token 行。
    #    转换为 int64 以防止 M * stride > 2^31 时发生 int32 指针溢出。
    row_id = tl.program_id(axis=0).to(tl.int64)

    # 2. 寄存器中的列偏移向量 [0, 1, ..., BLOCK_N - 1]。
    col_offs = tl.arange(0, BLOCK_N)
    #    边界掩码防止当 N 不是 2 的幂次（如 3584）时发生越界页错误。
    mask = col_offs < N

    # 3. 当前行的多维指针 tiles。
    x_ptrs = X_ptr + row_id * stride_xm + col_offs
    r_ptrs = R_ptr + row_id * stride_rm + col_offs
    y_ptrs = Y_ptr + row_id * stride_ym + col_offs
    w_ptrs = W_ptr + col_offs

    # 4. 从 HBM 合并、向量化 128 位加载到寄存器中。
    #    other=0.0 确保被掩码通道绝不会向方差和注入 NaN/垃圾数据。
    #    在寄存器中立即升维为 FP32 以保证累加精度。
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptrs, mask=mask, other=0.0).to(tl.float32)

    # 5. 完全在寄存器中完成融合残差相加（零中间 HBM 写入）。
    h = x + r

    #    将更新后的残差流写回 HBM 一次，供下一个 Transformer 块使用。
    tl.store(r_ptrs, h.to(R_ptr.dtype.element_ty), mask=mask)

    # 6. 沿 axis=0 计算均方（即当前 CTA 中的整行向量）。
    #    编译器将 tl.sum 降级为 warp shuffles (shfl.sync.bfly) + 极少 SMEM 同步。
    #    被掩码通道满足 h=0.0 -> h*h=0.0，故求和精确；除以真实 N 而非 BLOCK_N！
    sum_sq = tl.sum(h * h, axis=0)
    inv_rms = tl.rsqrt(sum_sq / N + eps)

    # 7. 加载 norm 权重（跨所有 token 行广播 -> 命中 L2 cache）。
    w = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)

    # 8. 归一化、缩放、转回输出 dtype (如 BF16)，并带掩码存储。
    y = (h * inv_rms) * w
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    assert x.is_cuda and residual.is_cuda and weight.is_cuda
    assert x.shape == residual.shape
    M, N = x.shape
    assert weight.shape == (N,)
    # 假设最内层维度连续（stride(-1) == 1）以实现 coalescing
    assert x.stride(-1) == 1 and residual.stride(-1) == 1

    y = torch.empty_like(x)
    # >= N 的下一个 2 的幂次（例如 N=3584 -> BLOCK_N=4096）
    BLOCK_N = triton.next_power_of_2(N)

    # 启动网格: M 个独立程序实例
    grid = (M,)
    fused_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        x.stride(0), residual.stride(0), y.stride(0),
        N=N, eps=eps, BLOCK_N=BLOCK_N,
    )
    return y
```

### 为何该 *Kernel* 能跑在硬件峰值上

* **寄存器常驻（*Register Residency*）：** `x`、`r` 和 `h` 从加载到最终存储全程常驻于 *SM* 寄存器堆中。当 `BLOCK_N = 4096` 且 `num_warps = 8`（256 个线程）时，每个线程仅持有 $4096 / 256 = 16$ 个元素（每数组 $16 \times 4\text{ B} = 64$ 字节 = 16 个 *FP32* 寄存器），远低于每线程 255 个寄存器的上限，保证零溢出到 *HBM* 本地内存。
* ***HBM* 带宽账本：** 未融合的 PyTorch（先 `residual += x`，再 `rmsnorm(residual)`）对 `add` 读写 $6\text{ bytes/elem}$ + 对 `rmsnorm` 读写 $4\text{ bytes/elem}$ = $10\text{ B/elem}$（若为两遍方差则为 $12\text{ B/elem}$）。而此融合 *Triton* *kernel* 仅读取 `x`（2B）、读取 `r`（2B）、写入 `r`（2B）、写入 `y`（2B）= 在单次 *kernel* 启动中仅搬运 **$8\text{ B/elem}$**（如果无需原地修改 `r`，例如在最终 *norm* 处，更降至 **$6\text{ B/elem}$**，实现 1.67x–2x 加速！）。
* **尾部与精度安全：** `mask = col_offs < N` + `other=0.0` + `/ N` 确保无论 `N` 是否为 2 的幂次，在数学上均与 *FP32* 参考 PyTorch 实现严格等价。

---

## 页面导航

* **目录：** [关卡 8 概览](./README.md)
* **下一篇：** [02 — Kernel 内存优化](./02-kernel-memory-optimization.md)
