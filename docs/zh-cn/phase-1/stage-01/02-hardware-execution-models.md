# 02 — 硬件执行模型

[上一篇：01 — 内存层级与总线](./01-memory-hierarchy-and-buses.md) | [关卡 1 目录](./README.md) | [下一篇：03 — 面向 I/O 与内存的 Linux 内部机制](./03-linux-internals-for-io-and-memory.md)

---

本文档对比 CPU、GPU 以及专用 AI 加速器（*NPUs*/*TPUs*）如何花费芯片面积与电能来执行程序——从而解释为什么每类处理器分别擅长 AI 推理中的不同阶段。下文在展开分析前，先以平实的语言界定涉及的每一项硬件、指令执行及 AI 推理术语。

## 核心概念与术语

### 1. 芯片预算、指标与存储构建模块
* **硅裸片（*Silicon Die*）、晶体管与 *TDP*：** 处理器芯片蚀刻在一块方形硅片（***die***）上，内含数十亿个微观开关（***transistors***）。***TDP*（热设计功耗，*Thermal Design Power*）**是散热系统必须散除的最大热量（单位：**瓦特 *Watts***），它限制了架构师可投入的功耗与芯片面积（$\text{mm}^2$）。
* **时钟周期（*Clock Cycle*）、*FLOP/s* 与 *TOPS*：** 处理器在内部时钟的每一次滴答（***clock cycle***）上推进执行步骤。***FLOP/s*** 衡量每秒浮点运算次数（小数算术速率），而 ***TOPS*** 衡量每秒万亿次（Tera）整数或低精度运算次数。
* **片上 *SRAM*、缓存（*L1/L2/L3*）、*Register File* 与 *Scratchpad*：** ***SRAM*** 是直接构建在处理器 *die* 上的高速存储器。处理器以三种方式使用它：**寄存器文件（*Register Files*）**（极小、超快，保存当前正在参与计算的精确数值）、**硬件缓存（*Hardware Caches*：*L1/L2/L3*）**（主存近期使用数据的自动副本）以及**暂存器（*Scratchpad SRAM*）**（由软件/编译器而非硬件显式管理的片上存储器）。
* ***HBM3* / *HBM3e*（高带宽内存）与 *Shared Memory*：** ***HBM*** 是垂直堆叠在 GPU *die* 旁的高速 DRAM（提供每秒数 TB 的带宽）。在每个 GPU 计算模块内部，***Shared Memory*** 是供协作线程共享的一小块高速片上 *SRAM*。
* ***ALUs*、*MACs*、*Tensor Cores*、*MMA* 与处理单元（*PEs*）：** ***ALUs*（算术逻辑单元）**是执行基础数学运算的电路。***MAC*（乘加运算，*Multiply-Accumulate*）**在一步内计算 $a \times b + c$。***Tensor Cores***（以及 ***MMA***，矩阵乘加单元）是每周期能够完成整个矩阵块乘法的专用 GPU 电路。在专用 AI 芯片中，每个简单算术节点称为一个**处理单元（*PE*, *Processing Element*）**。
* **数据格式（*FP32*、*FP16*、*BF16*、*INT8*、*INT32*）：** *FP32*（4 字节）、*FP16*（2 字节）和 *BF16*（2 字节，拥有更宽的指数范围）是十进制浮点格式。*INT8*（1 字节）和 *INT32*（4 字节）是精确的整数格式；*INT32* 常用于累加部分和以避免舍入损失。

### 2. CPU 指令执行与并行性
* **取指（*Instruction Fetch*）、译码（*Decode*）、程序计数器（*PC*）与 $\mu$ops：** 每个程序都是存储在内存中的一串机器指令。**程序计数器（*PC*, *Program Counter*）**追踪下一条要执行的指令。CPU **取指**、**译码**其含义，并在诸如 **x86-64**（变长 1–15 字节指令）这样的复杂架构上，将其拆解为更简单的内部**微操作（*micro-operations*, $\mu$ops）**，缓存在**已译码流缓冲区（*DSB* / $\mu$op cache）**中。**ARM64（`AArch64`）**使用固定 4 字节指令，使译码更为简洁。
* **分支预测（*Branch Prediction*：*TAGE*、*BTB*）与推测执行（*Speculative Execution*）：** 程序频繁遇到 `if/else` 决策（**条件分支 *conditional branches***）。CPU 不会停下来干等 `if` 的结果，而是使用硬件预测器——如 ***TAGE*** 预测器和**分支目标缓冲（*BTB*, *Branch Target Buffer*）**——来猜测分支走向并提前**推测执行（*speculatively execute*）**。如果猜错（***misprediction***），CPU 会丢弃推测执行的结果并重新启动，浪费 15–20 个时钟周期。
* **乱序执行（*Out-of-Order* / *OoO*）、*ILP*、*ROB* 与寄存器重命名（*RAT* / *PRF* / *GPRs*）：** 为了在单线程内部挖掘**指令级并行（*ILP*, *Instruction-Level Parallelism*）**，现代 CPU 只要输入就绪就会**乱序执行（*OoO*）**指令，而不必卡在某一次慢速内存读取后面。**重排序缓冲区（*ROB*, *Reorder Buffer*）**和**保留站（*Reservation Stations*）**容纳数百条在途 $\mu$ops，并确保它们依然严格按原程序顺序完成（“退休 *retire*”），从而使错误（**精确异常 *precise exceptions***）表现得干干净净。**寄存器重命名（*Register Renaming*）**利用**寄存器别名表（*RAT*, *Register Alias Table*）**将软件可见的**通用寄存器（*GPRs*）**映射到规模大得多的**物理寄存器文件（*PRF*）**上，消除伪 **WAR（*Write-After-Read*）**和 **WAW（*Write-After-Write*）**命名冲突。**加载/存储队列（*Load/Store Queue*）**执行**内存消歧（*memory disambiguation*）**，使后续读取能够安全地超越早期无关的写入。
* ***MIMD*（多指令流多数据流，*Multiple Instruction, Multiple Data*）：** 多核 CPU 运行 ***MIMD*** 模式——每个核心拥有独立的 *PC*，运行完全独立的操作系统线程与指令流。
* ***SIMD*（单指令流多数据流，*Single Instruction, Multiple Data*）：** 在单个核心内部，***SIMD*** 将多个数值（通道 *lanes*）打包进宽**向量寄存器（*vector registers*）**（例如 **AVX2** 中的 256 位 `YMM`、**AVX-512** 中的 512 位 `ZMM`、**Intel AMX** 中的二维 `TMM` *tiles*、**ARM NEON** 中的 128 位 `V` 寄存器，或可伸缩的 **ARM SVE/SVE2**，外加 ***VNNI*** AI 点积指令），并用单条指令对所有通道执行完全相同的数学运算。**谓词位掩码 / 操作掩码（*Predicate bitmasks* / *opmasks* `k0-k7`）**允许 *SIMD* 为剩余的**尾部元素（*tail elements*）**或 `if/else` 逻辑单独开启或关闭特定通道。

### 3. GPU 执行与 *SIMT* 并行性
* **流式多处理器（*SM*, *Streaming Multiprocessor*）与 *CUDA Cores*：** GPU 由数十个相同的计算模块构成，称为**流式多处理器（*SMs*）**，每个 *SM* 内部塞满了简单标量算术单元（***CUDA Cores***）、*Tensor Cores* 以及庞大的寄存器文件。
* ***SIMT*（单指令流多线程，*Single Instruction, Multiple Threads*）、*Warp* / *Wavefront* 与 *Lockstep*：** 在 ***SIMT*** 中，程序员像为单个线程一样编写代码，而 GPU 硬件自动将 **32 个线程分组为一个 *Warp***（NVIDIA）或将 **64 个线程分组为一个 *Wavefront***（AMD），它们共享一个取指单元并以**锁步（*lockstep*）**方式执行（或通过带每线程 *PC* 的**独立线程调度 *Independent Thread Scheduling***，但仍作为整体一起调度）。
* **活动执行掩码（*Active Execution Mask*）与线程束分化（*Warp Divergence*）：** 如果同一 *warp* 内的线程走向 `if/else` 的不同分支，就会发生 ***warp divergence***：GPU 使用 32 位 **Active Execution Mask** 先关闭路径 B 的线程以运行路径 A，然后翻转掩码运行路径 B，最后再**重新汇聚（*reconverge*）**（例如在 **post-dominator** 处或 `__syncwarp()`）。
* **线程超额订阅（*Thread Oversubscription*）、计分板（*Scoreboarding*）与零周期上下文切换：** GPU 不依赖巨型缓存来避免慢速 *HBM* 读取（`LDG.E`），而是在每个 *SM* 上同时驻留数十个 *warps*（***oversubscription***），将它们的所有寄存器都实时保存在片上。硬件 **scoreboard** 追踪哪些 *warps* 正在等待内存；当 Warp 0 停顿时，*warp* 调度器在 **0 个时钟周期**内切换至就绪的 Warp 1（应用 ***Little's Law***，用并行 *warps* 隐藏内存延迟）。

### 4. *NPUs*、脉动阵列（*Systolic Arrays*）与数据流架构
* **冯·诺依曼瓶颈（*The Von Neumann Bottleneck*）：** 传统 CPU 和 GPU 在取指令和读写中央寄存器文件上花费的能量，比实际做数学运算还要高出 10x–30x。
* ***NPU* / *TPU* 与脉动阵列（*Systolic Array*）：** ***NPUs*（神经网络处理器）**——如 Google ***TPUs***（及其 ***MXU*** 矩阵乘单元）、**AWS Inferentia/Trainium**、**Apple Neural Engine**、**Groq TSP** 和 **Cerebras**——将数千个 *PE* 连接成**二维脉动阵列（*2D Systolic Array*）**，数据在每个时钟节拍直接从邻居流向邻居，从而将取指开销摊销到整个矩阵运算上。
* **数据流（*Dataflow*：*Weight-Stationary* vs. *Output-Stationary*）：** ***Dataflow*** 描述矩阵元素如何穿过阵列。在 **权重固定（*Weight-Stationary*, *WS*）**模式中，权重驻留在 *PE* 寄存器中，激活值沿行流过，**部分和（`psum`）**沿列级联向下（要求输入端存在**三角偏斜 / 波前 *triangular skew / wavefront***）。在 **输出固定（*Output-Stationary*, *OS*）**模式中，每个 *PE* 原地累加一个输出元素，而权重和激活值从旁流过。
* ***VLIW*、*DMA*、静态形状（*Static Shapes*）、分片（*Sharding*）与尾延迟（*Tail Latency*）：** 专用空间芯片使用 ***VLIW*（超长指令字，*Very Long Instruction Word*）**编译器调度与软件管理的 ***DMA***，以**零抖动尾延迟（*zero-jitter tail latency*）**（无不可预测的尖峰）确定性地搬运张量——前提是张量形状预先已知（***static tensor shapes***）且能适配跨芯片布局（***multi-chip sharding***）。

### 5. 矩阵数学与 LLM 推理术语
* ***GEMM* vs. *GEMV*：** ***GEMM*** 是通用矩阵-矩阵乘法（$C = A \times B$，将 $M \times K$ 矩阵乘以 $K \times N$ 矩阵，其中 $d_{\text{model}}$ 通常是内维 $K$）。***GEMV*** 是通用矩阵-向量乘法（$M = 1$，将单个向量乘以权重矩阵）。
* **LLM 推理流水线（HTTP/gRPC、*BPE*、*FSM*、*Prefill*、*Decode*、*Continuous Batching*、*MoE*）：** 用户请求通过 **HTTP/gRPC** 抵达，经由 ***BPE*（字节对编码，*Byte-Pair Encoding*）** *tokenization* 拆分为 *token IDs*，并可能使用 ***FSM*（有限状态机，*Finite State Machine*）**语法掩码限制合法输出。***Prefill*** 一次性处理全部 *prompt tokens*（$M = \text{prompt length}$，非常适合 *GEMM*）。**自回归 *Decode*（*Autoregressive Decode*）**每步生成一个 *token* 直至出现 **`EOS_ID`**（序列结束符）并**采样（*sample*）**下一个 *token*；在 `batch_size = 1`（$M = 1$）时，它会变成受显存拖累的 *GEMV*，除非通过 ***Continuous Batching*** 将多个请求打包在一起。***MoE*（混合专家）**模型则将每个 *token* 动态路由到不同的子网络。

---

## 1. 芯片设计的根本权衡：延迟 vs. 吞吐量

每颗处理器都受限于固定的**晶体管与功耗预算**（例如在 ~300–700 W *TDP* 包络内包含 ~800 亿至 2,080 亿颗晶体管）。架构师必须决定如何将这块芯片面积分配给三个相互竞争的消耗者：

1. **控制逻辑（*Control Logic*）：** 取指/译码、分支预测器、乱序（*OoO*）调度器、重排序缓冲区以及 *warp*/线程分派器。
2. **片上 *SRAM* / 缓存：** L1/L2/L3 缓存、寄存器文件与 *scratchpad SRAMs*。
3. **算术逻辑单元（*ALUs*）：** 标量整数/浮点单元、*SIMD* 向量通道、*Tensor Cores* 或脉动 *Processing Elements*（*PEs*）。

这一核心分配抉择催生了三种截然不同的执行哲学，每一种都精准对应着 LLM *serving* 栈中的不同环节：

* **CPU（延迟优化的 *MIMD* + *SIMD*）：** 将 **~50–70%** 的 *die* 面积投入巨型 L1/L2/L3 缓存与复杂的 *OoO*/推测控制逻辑，仅留出 **~15–25%** 给 *ALUs*。目标：让*单个*不可预测、分支密集的线程（如 HTTP 解析、*BPE tokenization* 或 *continuous-batching* 调度）尽快完成。
* **GPU（吞吐量优化的 *SIMT*）：** 砍掉分支预测器与 *OoO* 调度器，缩小单线程缓存，并将 **~75–85%** 的 *die* 面积献给数千个 *ALUs*/*Tensor Cores* 与庞大的寄存器文件。目标：在*数万个*并行线程上最大化每秒聚合操作数（如 `X @ W` 投影和注意力 *kernels*）。
* **NPU / TPU（数据流 / 脉动阵列）：** 面向稠密线性代数消除逐操作的取指/译码和通用寄存器文件流量，将 *ALUs* 连成由软件管理 *SRAM* 支撑的空间网格。目标：在静态张量形状上实现最高的 **FLOP/s per Watt**（每瓦算力）与 **FLOP/s per $\text{mm}^2$**（每平方毫米算力）。

```mermaid
flowchart LR
    subgraph CPU["CPU Die 设计哲学 (延迟优化)"]
        direction TB
        C_Ctrl["复杂控制 (Fetch/Decode, TAGE 分支预测, OoO ROB, RAT)"]
        C_Cache["巨型多级缓存 (L1 64KB + L2 2MB + L3 32-384MB)"]
        C_ALU["少量宽 SIMD 核心 (AVX-512 / NEON)"]
        C_Ctrl --> C_ALU
        C_Cache <--> C_ALU
    end

    subgraph GPU["GPU SM 设计哲学 (吞吐量优化)"]
        direction TB
        G_Warp["简单顺序 Warp 调度器 (每 SM 4 个, 0 周期切换)"]
        G_RF["超大寄存器文件 (256 KB/SM) + 小型 Shared SRAM/L1"]
        G_ALU["高密度 CUDA Cores + Tensor Cores (每 Die 数千个)"]
        G_Warp --> G_ALU
        G_RF <--> G_ALU
    end

    subgraph NPU["NPU / TPU 设计哲学 (空间数据流)"]
        direction TB
        N_DMA["软件管理 DMA + VLIW 控制"]
        N_SRAM["大容量片上 Vector/Weight SRAM (数十 MB)"]
        N_Sys["2D 脉动阵列 (如 128x128 = 16,384 PEs, 近邻直连)"]
        N_DMA --> N_SRAM --> N_Sys
    end
```

---

## 2. CPU 执行模型：*MIMD*、乱序执行与 *SIMD*

多核服务器 CPU 在各核心间实现 ***MIMD*（多指令流多数据流）**——32 至 192 个核心中的每一个都运行独立的程序计数器（*PC*）、操作系统线程和指令流——并在每个核心内部辅以 ***SIMD*（单指令流多数据流）**向量流水线。

### 2.1 取指、译码与微操作（$\mu$ops）

1. **取指与变长译码：** 在 x86-64 上，指令长度从 **1 到 15 字节**不等。找出指令边界本质上是串行且昂贵的；现代核心将已经译码好的微操作（$\mu$ops）缓存在**已译码流缓冲区（*DSB* / $\mu$op cache）**（通常容量为 1.5K–4K $\mu$ops）中，以便在热循环中绕过复杂的 x86 译码器。ARM64（`AArch64`）采用固定 32 位指令，允许以更低功耗构建更宽、更简单的并行译码器。
2. **分支预测与推测执行：** 通用代码（如 JSON 解析器、*BPE tokenizers* 或请求调度器）中大约每 5–7 条指令就有 1 条是条件分支。CPU 不会让 15–20 级的流水线空等，而是查询 ***TAGE*（TAgged GEometric history length）**预测器 + **分支目标缓冲（*BTB*）**（准确率约 ~97–99%），并沿着预测路径推测性地取指和执行。
   * **误预测惩罚（*Misprediction Penalty*）：** 如果实际分支结果与预测不符，CPU 必须清空整条推测流水线与重排序缓冲区，白白损失 **15–20 个时钟周期**（~4–6 ns）的工作。

### 2.2 乱序执行（*OoO*）引擎

在顺序代码中，一次慢速内存读取并不意味着紧随其后的 50 条指令都依赖它。例如，若代码先计算 `a = x[0] + 1`，接着计算 `b = y[0] * 2`，`b` 对 `a` 没有任何数据依赖——如果 `x[0]` 未命中 L1 缓存并需要耗时 85 ns 从 DDR5 读取，一个朴素的顺序核心即使在 `y[0]` 已经躺在 L1 中的情况下也会干等 ~300 个周期。

为了从单个顺序线程中榨取**指令级并行（*ILP*）**，现代 CPU 运行着一台**乱序执行（*OoO*）**引擎：
* **寄存器重命名（*RAT* $\rightarrow$ 物理寄存器文件）：** 软件仅有 ~16 个架构寄存器名（如 `rax`、`rbx`），因此编译器会不断把相同的名字复用于无关变量。如果指令 2 要写入 `rax`，而指令 1 仍在等待读取 `rax` 的旧值，朴素核心就必须等待。硬件通过**寄存器别名表（*RAT*）**将 16 个软件名字映射到 **200–300+ 个物理寄存器**上，彻底消除这些伪 **WAR（*Write-After-Read*）**和 **WAW（*Write-After-Write*）**名冲突。
* **重排序缓冲区（*ROB*）与保留站（调度器）：** 容纳 **250–600+ 条在途 $\mu$ops**。即使指令 `i` 因等待 L3/DDR5 加载而停顿 300 个周期，相互独立的指令 `i+1 ... i+200` 只要输入就绪就会乱序执行。*ROB* 保存它们的计算结果，并严格按原程序顺序将它们**退休（*retire*）**，使异常（如段错误或除零错误）总能精准定位到引发它的那一行。
* **内存消歧（*Load/Store Queue*）：** 追踪在途的推测性加载与存储，使得后续读操作能够安全地越过指向不同内存地址的早期写操作提前执行。

### 2.3 *SIMD* 向量通道（*AVX-512* / *AMX* / *NEON*）

在单个核心内部，***SIMD*** 用单条指令同时处理打包在宽向量寄存器中的多个连续数据元素——这正是向量化 NumPy 和 PyTorch CPU 运算（在连续数组上执行 `c = a + b`，而非 Python `for` 循环）背后的硬件引擎：

| 架构 | 向量宽度 | FP32 通道数 | BF16 / FP16 通道数 | INT8 通道数 | 关键推理指令 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **x86 AVX2** | 256-bit（16 个 `YMM`） | 8 | 16（转换） | 32 | `VFMADD231PS` |
| **x86 AVX-512** | 512-bit（32 个 `ZMM`） | 16 | 32（`AVX512_BF16`） | 64（`VNNI`） | `VDPBF16PS`、`VPDPBUSD`、操作掩码 `k0-k7` |
| **Intel AMX** | 二维 *Tiles*（8 个 1KB `TMM`） | — | 16x32 $\times$ 32x16 MACs | 16x64 $\times$ 64x16 MACs | `TDPBF16PS`、`TDPBSSD`（每核每周期 2048 次 INT8 运算） |
| **ARM NEON** | 128-bit（32 个 `V` 寄存器） | 4 | 8（`FP16`/`BF16`） | 16（`SDOT`） | `VFMLA`、`BFMMLA`、`SDOT` |
| **ARM SVE / SVE2** | 128–2048-bit（可伸缩） | 4–64 | 8–128 | 16–256 | 向量长度无关的谓词循环 |

**向量通道掩码（*Vector Lane Masking*）：** AVX-512（`k0–k7`）和 ARM SVE 使用谓词位掩码在不产生分支的情况下，对循环中的尾部元素或 `if/else` 条件性地开启/禁用单个通道。然而，*SIMD* 仍然只有 **1 个指令指针**——程序员或编译器必须显式向量化循环、对齐/收集通道并处理尾部清理。

---

## 3. GPU 执行模型：*SIMT* 与大规模线程超额订阅

GPU 由数十乃至数百个**流式多处理器（*SMs*）**构成（例如 NVIDIA H100 上有 132 个 *SM*）。每个 *SM* 摒弃了 *OoO* 执行、分支预测和深层缓存，转而采用 ***SIMT*（单指令流多线程）**架构。

### 3.1 *SIMT* vs. *SIMD*：*Warp* 锁步与分化掩码

在 CPU *SIMD* 中，*程序员*或编译器必须在 1 个线程内显式将 16 个浮点数打包进一个 `__m512` 寄存器。而在 GPU ***SIMT*** 中，*程序员*只需为 **1 个逻辑线程**编写看似标量的代码（例如在 CUDA *kernel* 中计算单个输出元素 `idx = threadIdx.x + blockIdx.x * blockDim.x`），硬件会自动将 **32 个连续线程分组为一个 *Warp***（NVIDIA）或将 **64 个线程分组为一个 *Wavefront***（AMD RDNA/CDNA）：

* **独立状态，共享取指：** *warp* 内的每个线程拥有自己私有的 32 位寄存器与谓词状态，而全部 32 个线程共享同一个取指/译码单元，并以**锁步（*lockstep*）**方式执行同一条指令（或在 Volta+ 架构上通过 *Independent Thread Scheduling* 为每个线程维护各自的 *PC* 与调用栈，但仍以 *warp* 为粒度进行调度）。
* **活动执行掩码（32 位）：** 每个 *warp* 维护一个 32 位的 *active mask*。假设某个 *kernel* 运行如下代码：
  ```cuda
  if (token_id == EOS_ID) {
      finish_sequence(); // 路径 A
  } else {
      sample_next();     // 路径 B
  }
  ```
  如果 4 个线程命中了 `EOS_ID` 而另外 28 个线程没有（**线程束分化 *warp divergence***）：
  1. *warp* 调度器将路径 A 上那 4 个线程的 `ActiveMask = 0b...` 设为激活；其余 28 个通道处于**被掩码屏蔽（空闲）**状态，白白消耗执行槽位。
  2. 接着，调度器将掩码翻转至路径 B 的 28 个线程；最先的 4 个通道闲置。
  3. 执行在分支之后**重新汇聚（*reconverge*）**（在 *post-dominator* 处或 `__syncwarp()`）。
  * **代价：** 整个 *warp* 的执行时间变为 $T_{\text{Path A}} + T_{\text{Path B}}$，对于 $k$ 路分化分支，有效 *SIMD* 效率直接跌至 $1/k$！

### 3.2 延迟隐藏：大规模超额订阅 vs. 缓存

在 GPU 上，一次全局 HBM3/HBM3e 内存读取大约需要 **~350–500 个时钟周期**。既然每个 *SM* 只有区区 ~128–256 KB 的 L1/*Shared Memory*，GPU 为何不会陷入灾难性的停顿？

答案在于**跨超额订阅 *warps* 的零周期硬件上下文切换**：

* **庞大的片上寄存器文件：** NVIDIA H100 的单个 *SM* 拥有 **256 KB（65,536 $\times$ 32 位寄存器）**，且每个 *SM* 最多可同时驻留 **64 个 *warps*（2,048 个线程）**。所有 64 个 *warps* 的完整架构上下文同时**实时保存在硬件寄存器中**——既没有栈溢出（*stack spilling*），也没有操作系统上下文切换惩罚。
* **计分板与零周期 *Warp* 切换：** 每个 *SM* 配有 4 个 *warp* 调度器。在每一个时钟周期，每个调度器都会检查分配给它的 *warp* 池（最多 16 个 *warps*）：
  * 如果 Warp 0 发出了一条 *HBM* 加载指令（`LDG.E`）并停顿等待 ~400 个周期的数据返回，其计分板（*scoreboard*）会将 Warp 0 标记为*未就绪*。
  * 在**紧接着的下一个时钟周期（0 周期开销）**，调度器就会从已就绪的 Warp 1 发射一条指令，接着是 Warp 2、Warp 3，依此类推。
* **将 *Little's Law* 应用于 *Warps*：** 为了在 4 个 *warp* 调度器上用 4 周期的 *ALU* 指令完全掩盖 400 周期的 *HBM* 延迟，*SM* 必须在途保持足够多相互独立的 *warps*（以及指令级并行度），使得当调度器轮转一圈回到 Warp 0 时，它那耗时 400 周期的内存加载恰好已经返回。
* **缓存 vs. 超额订阅对比：**
  * **CPU 策略：** 使用 100+ MB 的 L3 缓存尽量阻止未命中发生；一旦未命中，动用昂贵的 *OoO ROB* 在*单个*线程内部向前窥视 ~200 条指令。
  * **GPU 策略：** 坦然接受 400 周期的未命中，舍弃 *OoO ROB*，并通过交错调度**数十个独立 *warps*** 让 *ALUs* 在后台等待期间保持 100% 满负荷运转。

---

## 4. NPU / TPU 执行模型：脉动阵列与专用数据流

即便在 GPU 上，每条标量或向量指令仍然要支付**取指 + 译码 + 读寄存器文件 + 写寄存器文件**的能量税（“冯·诺依曼瓶颈”）。每当 *CUDA core* 计算一次 `c = a * b + c` 时，它都必须从庞大的中央 *SRAM* 寄存器文件读取 `a`、`b` 和 `c`，再把新的 `c` 写回去——通过寄存器文件导线搬运操作数消耗的能量大约是 FP16 *MAC* 运算本身的 **~10x–30x**！

**神经网络处理器（*NPUs*）**——如 Google TPUs（*MXU*）、AWS Inferentia/Trainium、Apple Neural Engine 或 Groq TSP 等空间加速器——利用**二维脉动阵列（*2D Systolic Arrays*）**和**专用数据流（*dedicated dataflow*）**直击这一能耗与面积开销：它们像传递水桶的消防队列一样，直接把操作数从一个算术单元传递给下一个算术单元，在每次乘加之间完全不碰中央寄存器文件。

### 4.1 脉动阵列解剖

脉动阵列（例如 Google TPU v4/v5e 的 $128 \times 128$ *MXU* = **16,384 个 MACs**，或 TPU v1 的 $256 \times 256$ = **65,536 个 MACs**）是一个由简单**处理单元（*PEs*）**构成的二维网格，每个 *PE* 严格只与最近的正交邻居（北/南、东/西）相连：
* **没有逐 *PE* 指令流：** 一条粗粒度的矩阵指令（在 $128 \times 128$ 分块上执行 `MatMul`）就能驱动 16,384 个 *PEs* 连续运转数百个周期——将取指/译码开销摊销 **10,000 倍以上**。
* **本地导线中的数据复用：** 操作数从片上 *SRAM* 缓冲区进入阵列边缘，并在每个时钟节拍**有节奏地从一个 *PE* 泵送到下一个 *PE***（类似心脏泵血——故名 *systolic* 脉动），中间结果全程无需返回中央寄存器文件。

### 4.2 数据流模式：*Weight-Stationary* vs. *Output-Stationary*

矩阵乘法 $C = A \times B$（$M \times K$ 乘以 $K \times N$）如何映射到 $R \times C$ 的 *PE* 阵列上，定义了所谓的**数据流（*dataflow*）**：

1. **权重固定（*Weight-Stationary*, *WS*）数据流** *（用于 Google TPU MXU）*：
   * **机制：** 权重分块 $W$（$K \times N$）预先加载进各个 *PE* 的本地寄存器并**保持固定（*stationary*）**。激活值向量（$A$ 的行）自左向右沿行流过；部分和（`psum`）自上而下沿列流动，逐级累加 $psum_{\text{out}} = psum_{\text{in}} + a \times w$。
   * **偏斜时序（*Wavefront*）：** 为了确保部分和与对应的激活元素在完全相同的时钟周期抵达每个 *PE*，第 $r$ 行的输入会被延迟 $r$ 个时钟周期（形成三角偏斜）。
   * **权衡：** 在 $M$ 个激活步期间实现零权重搬运！当 $M$（*batch size* 或 *prefill prompt* 长度）足够大（$M \ge R$）以摊销权重预加载周期时极为理想。**弱点：** 如果 $M=1$（单请求 *LLM decode*），耗时百余周期加载的权重分块仅仅为了流过 **1 行**激活值——权重加载延迟将占据主导，阵列利用率瞬间崩塌！

2. **输出固定（*Output-Stationary*, *OS*）数据流** *（常见于端侧/移动 NPU 及特定 GEMM 引擎）*：
   * **机制：** 每个 *PE* 在一个专用的高精度（FP32/INT32）累加器寄存器中拥有一个输出元素 $C_{i,j}$ 并**保持固定**。激活元素 $A_{i,k}$ 水平流过，权重元素 $B_{k,j}$ 垂直流过网格；经过 $K$ 个周期后，计算完成的 $C_{i,j}$ 被排出。
   * **权衡：** 省去了每个周期在 *PE* 之间搬运宽 32 位部分和的开销（降低了导线功耗与累加器精度流量），在 $K$（内缩减维，如 $d_{\text{model}} = 4096$ 或 $8192$）较大时能最大化复用率。

3. **专用空间 / 编译器调度数据流** *（如 Groq TSP、Cerebras）*：
   * 彻底取消硬件缓存、动态仲裁器与 DRAM 控制器，转而采用巨量片上 *SRAM*（数百 MB）与**确定性 *VLIW*/空间路由**。编译器静态知晓每个字节抵达每个 *ALU* 的精确周期，从而实现**零抖动尾延迟**——代价是要求严格的静态张量形状，且当权重超出片上 *SRAM* 时必须进行多芯片分片（*sharding*）。

---

## 5. 执行时间线对比：CPU vs. GPU vs. NPU

下图追踪了每种架构如何处理各自的典型工作负载：CPU 上不可预测的控制/内存步骤、GPU 上因 *HBM* 停顿的并行 *kernel*，以及 NPU 上偏斜的 $2 \times 2$ 权重固定脉动波。

```mermaid
sequenceDiagram
    autonumber
    participant CPU as "CPU Core (OoO + L1/L3)"
    participant GPU_S as "GPU Warp 调度器"
    participant GPU_W0 as "GPU Warp 0"
    participant GPU_W1 as "GPU Warp 1"
    participant NPU_PE as "NPU 脉动网格 (WS)"

    Note over CPU: 延迟优化执行 (单线程)
    CPU->>CPU: 取指/译码 + TAGE 分支预测
    CPU->>CPU: 加载 X -> L1/L3 未命中 (在 ROB 上停顿 ~85 ns)
    CPU->>CPU: 等待期间 OoO 乱序执行独立操作 i+1..i+40
    CPU->>CPU: X 抵达 -> 按序退休 (retire)

    Note over GPU_S,GPU_W1: 吞吐量优化执行 (0 周期超额订阅)
    GPU_S->>GPU_W0: 周期 1 - 发射 HBM LDG (停顿 ~400 周期)
    GPU_S->>GPU_W1: 周期 2 - 0 周期切换，发射 Tensor Core MMA
    GPU_S->>GPU_W1: 周期 3..N - 跨 64 个 warps 保持 ALUs 饱和
    GPU_W0-->>GPU_S: 周期 401 - 计分板将 Warp 0 标记为 Ready

    Note over NPU_PE: 脉动权重固定数据流 (每次 MAC 零取指)
    NPU_PE->>NPU_PE: 将权重分块 W 预加载至 PE 寄存器 (固定不动)
    NPU_PE->>NPU_PE: 周期 t - 将 A[0,0] 流式输入 PE(0,0)，计算 psum
    NPU_PE->>NPU_PE: 周期 t+1 - 向东传递 A[0,0] 至 PE(0,1)，向南传递 psum 至 PE(1,0)
    NPU_PE->>NPU_PE: 周期 t+K - 将算完的输出行 C[0,*] 排出至 SRAM
```

---

## 6. 对比总结与 LLM 推理工作负载映射

| 维度 | CPU（*MIMD* + *SIMD*） | GPU（*SIMT*） | NPU / 脉动阵列 |
| :--- | :--- | :--- | :--- |
| **首要优化目标** | 最小化单线程延迟 | 最大化并行吞吐量 | 在稠密静态矩阵乘上实现最高 *TOPS/Watt* |
| **延迟隐藏机制** | 大容量 L1/L2/L3 缓存 + *OoO ROB* | 大规模线程/*warp* 超额订阅（0 周期切换） | 编译器调度的 *SRAM* 预取 + 空间流水线 |
| **分支处理能力** | 硬件 *TAGE* 预测器（误预测 ~15–20 周期） | 谓词 *warp* 掩码（串行化分化路径） | 弱/缺失；要求静态形状或回退至主机 |
| **理想 LLM 推理角色** | HTTP/gRPC 解析、*BPE tokenization*、*continuous batching* 调度器、*FSM* 语法掩码 | ***Prefill GEMM***（*Tensor Cores*）与 ***Decode GEMV***（高 *HBM* 带宽 + *warp* 并行） | 大 *batch* ***Prefill*** 与固定形状稠密 ***GEMM***；若无权重流式传输或批处理，则在 $M=1$ *decode* 时表现挣扎 |
| **典型失效模式** | 在稠密 *Transformer* 矩阵乘上饥饿（受限于算力与 DDR5 带宽） | 不规则 *MoE* 路由/*sampling* 中的 *warp divergence*；微小网格（$M=1$）导致 *SM* 利用率不足 | 当 $M \ll \text{ArrayDim}$ 时阵列利用率严重崩塌（例如在 $128 \times 128$ 阵列上仅激活 1 行 = $0.78\%$ *MAC* 利用率） |

### 对 LLM 推理的具体启示：为何 $128 \times 128$ 阵列痛恨 Batch=1 *Decode*
在 2,048 *token* *prompt* 的 ***Prefill*** 阶段（$M = 2048$），一个 $128 \times 128$ 的权重固定脉动阵列（或 *Tensor Core MMA* 单元）连续不断地处理 $16$ 个完整的 $128$ 行分块，使全部 **16,384 个 *PEs* 同时处于激活状态**（算力利用率 ~90%+）。

而在 `batch_size = 1`（$M = 1$）的**自回归 *Decode*** 阶段：
* 流过每个权重分块的仅有 **1 个激活向量**！
* 在 $128 \times 128$ 权重固定阵列中，你花费 128 个周期加载权重，却只用 **1 个周期**流过这个 *token* 向量——除非你把 $B \ge 64\text{--}128$ 个并发 *decode* 请求批处理在一起（把 *GEMV* 变回 *GEMM*，这正是关卡 4 中 ***Continuous Batching*** 的核心动机），或者依靠高带宽 ***HBM3e* + GPU *SIMT warps*** 直接将权重大规模流式读入 *CUDA*/*Tensor* 寄存器。

---

## 页面导航

* **上一篇：** [01 — 内存层级与总线](./01-memory-hierarchy-and-buses.md)
* **上级：** [关卡 1 目录](./README.md)
* **下一篇：** [03 — 面向 I/O 与内存的 Linux 内部机制](./03-linux-internals-for-io-and-memory.md)
