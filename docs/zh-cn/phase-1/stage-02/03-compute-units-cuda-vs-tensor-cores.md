# 03 — 计算单元：*CUDA Cores* vs. *Tensor Cores*

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[02 — GPU 显存层级](./02-gpu-memory-hierarchy.md) | 下一篇：[04 — Occupancy 与现代架构](./04-occupancy-and-modern-architectures.md)

---

本文档对比每颗 NVIDIA GPU 内部的两类算术引擎——标量 *CUDA Cores* 与面向矩阵的 *Tensor Cores*——并解释驱动现代 LLM 推理的低精度数值格式。理解这些单元如何处理数据并累加部分和，是在不牺牲模型精度的前提下最大化吞吐量的关键。

## 核心概念与术语

本指南中使用的所有技术术语、缩写、硬件单元与数值格式均按依赖顺序定义如下：

* ***SM*（流式多处理器）、*SM Sub-Partition*、*Warp* 与 *Warpgroup*：** ***SM*** 是 GPU 内部一个独立的处理复合体（划分为 4 个 ***SM Sub-Partitions***）。***Warp*** 是共同执行的 32 个线程；***Warpgroup***（Hopper 引入）是横跨全部 4 个子分区、作为单一集合单元行动的 4 个连续 *warps*（**128 个线程**）。
* ***Thread Block*（*CTA*）与寄存器文件 / *Shared Memory*（*SMEM*）：** ***CTA*（协同线程阵列）**是运行在 *SM* 上的线程块。**寄存器文件**是每 *SM* 最快的 32 位数值存储；***Shared Memory*（*SMEM*）**是 *CTA* 内线程共享的高速片上 *SRAM* 暂存存储器。
* ***ALU* 与 *CUDA Core*：** ***ALU*（算术逻辑单元）**执行基本数学与逻辑运算。***CUDA Cores*** 是 *SM* 的标量 *ALU* 流水线，每线程每周期执行一条指令（例如 `FFMA`，**融合乘加 / *FMA***，计算 $d = a \times b + c$）。
* ***FLOP*、*FLOP/s*、*TFLOPS*、*PFLOPS* 与 *MAC*：** ***FLOP*** 是单次浮点运算（一次 *FMA* 计为 2 个 *FLOPs*：一次乘法 + 一次加法）。***TFLOPS*** = $10^{12}$ FLOP/s；***PFLOPS*** = $10^{15}$ FLOP/s。***MAC*（乘加）**是一对乘加运算（2 个 *FLOPs*）。
* ***TDP*（热设计功耗）：** 芯片设计所能消散的最大持续热量/功耗（单位：瓦特），它限制了重负载下的持续加速时钟频率。
* ***Tensor Core*、*MMA* 与 *GEMM*：** ***Tensor Cores*** 是专用矩阵运算硬件引擎，在一条宏指令中执行 ***MMA*（矩阵乘加，*Matrix Multiply-Accumulate*）**——计算 $D_{M \times N} = A_{M \times K} \times B_{K \times N} + C_{M \times N}$（$2MNK$ FLOPs）。***GEMM*** 是稠密矩阵-矩阵乘法。
* **冯·诺依曼 / 寄存器文件瓶颈与脉动阵列：** **冯·诺依曼 / 寄存器文件瓶颈**发生在标量核心花费在读取/写回寄存器操作数上的带宽超过实际计算本身之时。*Tensor Cores* 利用**类脉动点积阵列（*systolic-style dot-product arrays*）**，仅加载一次矩阵分块并将其广播给乘法器阵列，将 $O(MK + KN)$ 字节的读取转化为 $O(MNK)$ 次 *MACs*。
* **2:4 结构化稀疏（*2:4 Structured Sparsity*）：** 一种硬件加速模式，要求每 4 个连续权重中至少有 2 个为零，使 *Tensor Cores* 能够跳过零值并将吞吐量翻倍。
* ***PTX* 矩阵指令（`mma.sync`、`ldmatrix`、`wgmma.mma_async`、`tcgen05.mma`）与 *TMEM*：**
  * **`mma.sync`**（Ampere）：*Warp* 级（32 线程）同步 *MMA*，使用通用寄存器，通常经由 **`ldmatrix`**（一种无 *bank-conflict* 的矩阵加载指令）从 *SMEM* 加载。
  * **`wgmma.mma_async`**（Hopper）：*Warpgroup* 级（128 线程）异步 *MMA*，通过 64 位**矩阵描述符（`smem_desc`）**直接从经过 *swizzle* 的 *SMEM* 中读取矩阵 $B$（以及可选的 $A$），由 `wgmma.fence`、`wgmma.commit_group` 和 `wgmma.wait_group` 管理。
  * **`tcgen05.mma` 与 *TMEM*（张量内存 *Tensor Memory*）**（Blackwell）：单线程发射的第 5 代 *MMA*，使用 ***TMEM***——每 *SM* 独立于寄存器文件之外的 256 KB 专用矩阵累加器内存——并支持跨成对 *SMs* 的 **2-CTA 协作 *MMA***。
* **浮点数解剖（符号 *Sign*、指数 *Exponent*、尾数 *Mantissa/Significand*、偏置 *Bias*、次正规数 *Subnormal*、*Binade*、`Inf`/`NaN`、*ULP*）：**
  * 浮点数编码为 $1$ 个**符号位（$S$）**、$E$ 个**指数（*Exponent*）**位（减去**指数偏置** $b$）以及 $M$ 个**尾数（*Mantissa / significand*）**小数位。
  * **次正规数（*Subnormal*）**以降低的精度表示接近零的极小数值；***binade*** 是一个 2 的幂次区间 $[2^k, 2^{k+1})$。
  * **`Inf` / `NaN`** 是表示无穷大（Infinity）和非数值（Not-a-Number）的特殊比特模式。
  * ***ULP*（末位单元，*Unit in the Last Place*）**是两个相邻可表示数之间的间距；**吞噬 / 大数吃小数（*Swamping / Absorption*）**发生在一个较大的累加和的 *ULP* 超过新加入的小项，导致后者被舍入为零之时。
  * **混合精度累加与 *Epilogue*：** 将低精度输入相乘并累加到高精度 ***FP32* 累加器**中，仅在 ***epilogue***（最终输出步骤）向下转换精度。
* **低精度格式（`FP32`、`FP16`、`BF16`、`INT8`、`FP8 E4M3/E5M2`、`FP4 E2M1`、`MXFP4`、`NVFP4`、`W4A4`）：**
  * ***FP32*** `(1,8,23)` 和 ***FP16*** `(1,5,10)` 是 IEEE 32 位和 16 位浮点数；***BF16*（*Brain Float 16*）** `(1,8,7)` 牺牲尾数位数以换取 *FP32* 般的宽动态范围。***INT8*** 是 8 位整数。
  * ***FP8*（`E4M3` 与 `E5M2`，OFP8 标准）：** 8 位浮点数；`E4M3` 省去 `Inf` 以换取额外精度（推理理想选择），而 `E5M2` 保留 `Inf` 与更宽动态范围（用于梯度/离群值）。
  * ***FP4*（`E2M1`）、*MXFP4* 与 *NVFP4*：** 4 位浮点数（`E2M1`）仅有 16 种比特模式；**微缩放（*Microscaling*）**为每块元素共享一个缩放因子——***MXFP4***（OCP 标准：32 个元素 + 8 位 `E8M0` 2 的幂次缩放因子）和 ***NVFP4***（Blackwell：16 个元素 + `E4M3` 缩放因子）。***W4A4*** 表示 4 位权重与 4 位激活值。
* **LLM 推理术语：** **Transformer 线性层（`QKV`、`O`、`FFN`）**、**激活函数（`SiLU`、`GELU`）**、**`RMSNorm`**、**`Softmax`（`exp2`、`rcp`）**、***RoPE***、***KV Cache***、**困惑度（*Perplexity*，衡量文本预测质量的指标，越低越好）**以及 ***DeepSeek-V3***（该开源权重模型的训练/推理分析揭示了 Hopper 约 ~14 比特的 *FP8* 中间累加宽度）。

---

## 1. *CUDA Cores* vs. *Tensor Cores*：架构分野

在 PyTorch 中，一个 Transformer 层运行两类截然不同的数学运算：稠密矩阵乘法（`QKV`、`O` 和 `FFN` 模块的 `nn.Linear` 投影）与逐元素或归约运算（`SiLU`、`RMSNorm`、`Softmax`、`RoPE`）。在每个流式多处理器（*SM*）内部，NVIDIA 提供了两类与这两种负载完美匹配的算术硬件：

1. ***CUDA Cores*（标量 *ALU* 流水线 — *FP32*、*INT32*、*FP64*）：**
   每周期为每个线程 *lane* 执行一条标量指令——典型为 **FMA（融合乘加）** `FFMA`：
   $$d = a \times b + c \quad (\text{每条指令 } 2\text{ FLOPs})$$
   用于地址计算、循环控制、逐元素激活（`SiLU`、`GELU`）、`RMSNorm`、`Softmax`（`exp2`、`rcp`）、*RoPE* 三角函数与 *sampling*。
   * **Hopper H100 SXM5 数量：** 每 *SM* 配备 $128$ 个 FP32 核心、$64$ 个 INT32 核心与 $64$ 个 FP64 核心（跨 $132$ 个 *SMs* 共 $16,896$ 个 FP32 核心）。
   * **H100 FP32 峰值：** $132\text{ SMs} \times 128\text{ cores} \times 2\text{ FLOPs/cycle} \times 1.98\text{ GHz} \approx \mathbf{67\text{ TFLOPS}}$。

2. ***Tensor Cores*（矩阵乘加单元 — *MMA*）：**
   专用硬件矩阵引擎，在单条宏指令内执行块级**矩阵乘加**运算：
   $$D_{M \times N} = A_{M \times K} \times B_{K \times N} + C_{M \times N} \quad (2MNK\text{ FLOPs})$$
   * **Hopper H100 SXM5 数量：** 每 *SM* 配备 $4$ 个**第 4 代 *Tensor Cores***（每个 *SM* 子分区 $1$ 个 = 总计 $528$ 个 *Tensor Cores*）。
   * **H100 稠密峰值：** **$989\text{ TFLOPS}$**（FP16/BF16）、**$1979\text{ TFLOPS}$**（FP8/INT8）；开启 2:4 结构化稀疏后提升 **$2\times$**。
   * **Blackwell B200 稠密峰值（第 5 代 *Tensor Cores*）：** **$2250\text{ TFLOPS}$**（BF16/FP16）、**$4500\text{ TFLOPS}$**（FP8）、**$9000\text{ TFLOPS}$**（FP4/MXFP4）。

### 为何 *Tensor Cores* 能提供比 *CUDA Cores* 高出 $15\times$–$30\times+$ 的 *FLOPs*

一个自然的问题是：为什么 NVIDIA 不直接把标量 *CUDA Cores* 堆多 $16\times$，而要专门建造 *Tensor Cores*？答案在于**冯·诺依曼 / 寄存器文件瓶颈**：一个朴素的标量 FP32 *CUDA Core* 在执行一次 $16 \times 16 \times 16$ 的 *GEMM*（$2 \times 16^3 = 8192$ FLOPs）时，必须发射 $4096$ 条 `FFMA` 指令，读取 $3 \times 4096 = 12,288$ 个寄存器操作数并将 $4096$ 个结果写回寄存器文件——在算力扩展之前就早已**打满了指令发射带宽与寄存器文件读端口**。简而言之，喂给标量 *ALUs* 的导线远比硅片上的晶体管先耗尽带宽。

*Tensor Cores* 通过空间硬件数据流（点积树 / 类脉动阵列数据通路）打破了这一**冯·诺依曼 / 寄存器文件瓶颈**：
1. **硬件操作数复用：** 矩阵分块 $A_{M \times K}$ 和 $B_{K \times N}$ 仅加载*一次*进内部 *Tensor Core* 操作数缓冲，然后水平/垂直广播给乘加树阵列。读取 $O(MK + KN)$ 字节即可触发 $O(MNK)$ 次 *MAC* 运算。
2. **大幅削减控制开销：** 单条 Hopper `wgmma` 指令（`m64n256k16`）仅凭跨一个 *warpgroup* 的**一次**取指/译码，就能触发 $2 \times 64 \times 256 \times 16 = \mathbf{524,288\text{ FLOPs}}$！
3. **低位宽硅片面积缩放：** 将两个 $b$ 比特尾数相乘需要一个 $O(b^2)$ 规模的整数乘法器阵列。从 FP32（24 位尾数）$\to$ FP16（11 位）$\to$ FP8（4 位）$\to$ FP4（2 位），乘法器面积呈平方级缩小，使相同的芯片面积与功耗包络内能塞进 $16\times$–$64\times$ 更多的 *MACs*。

| 指标（H100 每 *SM* 每时钟周期） | FP32 *CUDA Cores* | FP16/BF16 *Tensor Cores*（第 4 代） | FP8 *Tensor Cores*（第 4 代） |
| :--- | :---: | :---: | :---: |
| **每 *SM* 单元数** | $128$ 个标量核心 | $4$ 个 *Tensor Cores* | $4$ 个 *Tensor Cores* |
| **每 *SM* 每周期 *FMA* 运算** | $128$ | $2,048$（每 TC $512$） | $4,096$（每 TC $1,024$） |
| **每 *SM* 每周期 *FLOPs*** | $256$ | $4,096$ | $8,192$ |
| **相对于 FP32 *CUDA Core* 的每周期倍率** | $1\times$ | **$16\times$** | **$32\times$** |
| **H100 SXM5 系统峰值（稠密）** | $67\text{ TFLOPS}$ | $989\text{ TFLOPS}$（$14.8\times$） | $1,979\text{ TFLOPS}$（$29.5\times$） |

*（注：系统峰值倍率略低于 $16\times$/$32\times$，是因为 H100 SXM5 在 TDP 约束下 *Tensor Core* 持续加速频率约为 $\sim 1.83\text{ GHz}$，而 FP32 最高频率为 $1.98\text{ GHz}$。）*

```mermaid
flowchart LR
    subgraph CUDA_PIPE["CUDA Core 标量 FMA 流水线 (1 线程 = 1 标量 FMA)"]
        direction TB
        C_RF["Register File (每线程读 3 x 32b)"] --> C_DEC["发射 FFMA (2 FLOPs/线程)"]
        C_DEC --> C_ALU["128 个标量 FMA 单元 / SM (256 FLOPs/周期/SM)"]
        C_ALU --> C_WB["Register File 写回 (每个周期)"]
    end

    subgraph TC_PIPE["Hopper Tensor Core MMA 流水线 (Warpgroup = 128 线程)"]
        direction TB
        T_SMEM["Shared Memory (Tiles A 与 B) + 寄存器"] --> T_LD["1 条宏指令: wgmma.mma_async (m64n256k16)"]
        T_LD --> T_ARR["4 个脉动点积阵列 / SM (沿 N 广播 A, 沿 M 广播 B)"]
        T_ARR --> T_RED["多项融合点积归约 (FP32 累加器)"]
        T_RED --> T_WB["将分块 D 写回寄存器 (4096 FP16 或 8192 FP8 FLOPs/周期/SM)"]
    end
```

---

## 2. 矩阵指令与操作数布局（`mma.sync`、`wgmma`、`tcgen05`）

*Tensor Cores* 的编程模型历经了三代 PTX 指令的演进：

### 1. Ampere *Warp* 级同步 *MMA*（`mma.sync`）
* **作用域：** $1$ 个 *Warp*（$32$ 线程）同步执行一个小分块，例如 `mma.sync.aligned.m16n8k16.f32.f16.f16.f32`。
* **操作数布局：** 全部 $32$ 个线程协作将 $A$（$16 \times 16$）、$B$（$16 \times 8$）和 $C/D$（$16 \times 8$）的片段保存在各自的**通用寄存器**中。
  * 线程 $t \in [0, 31]$ 根据 `(groupID = t / 4, threadID_in_group = t % 4)` 持有特定的非连续元素。
  * 软件通常使用 `ldmatrix.sync.aligned.m8n8.x4.shared.b16` 将 $4$ 个 $8 \times 8$ 子分块从 *Shared Memory* 直接加载到 `mma.sync` 所需的精确分布式寄存器布局中，且无 *bank conflicts*。
* **局限：** 将 $A$ 和 $B$ 同时从 *Shared Memory* 中转进寄存器会消耗海量寄存器带宽与寄存器文件容量，限制了分块大小 $N$ 并压低了 *occupancy*。

### 2. Hopper *Warpgroup* 异步 *MMA*（`wgmma.mma_async`）
* **作用域：** $1$ 个 ***Warpgroup*** = **$4$ 个连续 *warps*（$128$ 线程）**，横跨 *SM* 的全部 $4$ 个子分区作为单一集合单元协同工作！
* **直接 *Shared Memory* 操作数：** `wgmma` 通过 64 位矩阵描述符（`smem_desc`，指定基址、主步长与 *swizzle* 模式：`128B`、`64B`、`32B` 或 `none`）**直接从 *Shared Memory* 读取**矩阵 $B$（以及可选的矩阵 $A$）——矩阵 $B$ 完全绕过寄存器文件！
* **分块形状：** FP16/BF16 为 `m64nNk16`（其中 $N \in \{8, 16, \dots, 256\}$），FP8 为 `m64nNk32`。
* **异步流水线：** `wgmma` 通过硬件组在后台异步执行：
  ```text
  wgmma.fence.sync.aligned;                  // 确保先前的寄存器/SMEM 写入可见
  wgmma.mma_async.sync.aligned.m64n128k16... // 发射异步矩阵乘
  wgmma.commit_group.sync.aligned;           // 封装一批已发射的 wgmma 操作
  wgmma.wait_group.sync.aligned 0;           // 等待直到在途组数 <= 0
  ```

### 3. Blackwell 第 5 代 *MMA*（`tcgen05.mma` + *Tensor Memory*）
* ***TMEM*（*Tensor Memory*）：** Blackwell 每 *SM* 额外增加了 **$256\text{ KB}$ 专用 *Tensor Memory***，与 $256\text{ KB}$ 通用寄存器文件分离。`tcgen05.mma` 将累加器 $D$ 直接写入 *TMEM* 并从 *SMEM* 或 *TMEM* 读取 $A/B$，由**单个线程**发射（消除了 128 线程 *warpgroup* 的同步开销！），甚至支持集群中成对 *SMs* 之间的 **2-CTA 协作 *MMA***。

```mermaid
sequenceDiagram
    autonumber
    participant WG as "Warpgroup (4 Warps / 128 线程)"
    participant RF as "Register File (Tile A + Acc D)"
    participant SMEM as "Shared Memory (Swizzled Tile B)"
    participant TC as "4x Hopper Tensor Cores"

    Note over WG,TC: 执行 wgmma.mma_async.m64n128k16 (FP16 输入, FP32 累加)
    WG->>RF: ldmatrix / 加载 Fragment A 与先前的累加器 C 到寄存器
    WG->>WG: wgmma.fence.sync.aligned (排序寄存器与 SMEM 可见性)
    WG->>TC: 发射 wgmma.mma_async (传入 A/C 的 RF 句柄与 B 的 SMEM 描述符)
    TC->>SMEM: 直接从 swizzled SMEM banks 流式读取 Tile B (绕过 RF)
    TC->>RF: 从 RF 流式读取 Tile A 与累加器 C
    WG->>WG: wgmma.commit_group (warpgroup 可自由重叠 SFU/TMA 工作)
    TC->>TC: 在 4 个 Tensor Cores 上执行 262,144 FP16 FLOPs (内部 FP32 累加)
    WG->>WG: wgmma.wait_group 0 (读取 D 前排空组)
    TC-->>RF: 将更新后的 FP32 累加器 D 写回 Warpgroup 寄存器
```

---

## 3. 累加精度与硬件舍入微妙之处

在 Transformer 线性层（`QKV`、`O`、`FFN`）中，单个输出神经元计算的点积跨越隐藏维度 $K$（范围从 $4096$ 到 $16384+$）。如果你对 `float16` 张量调用 `torch.matmul`，可能会以为整个点积都在 16 位算术下完成。实际上，完全在低精度下计算长度为 $K$ 的点积会导致严重的数值崩溃：

1. **吞噬 / 大数吃小数（*Swamping / Absorption*）：** 浮点数只有固定比特数的精度（尾数）。随着累加和不断变大，相邻可表示数之间的间距（***ULP***，末位单元）逐渐拉宽。在 FP16（10 位尾数，单位舍入误差 $\epsilon \approx 2^{-11} \approx 4.88 \times 10^{-4}$）中，一旦运行部分和达到 $S = 2048$，其 *ULP* 便高达 $2048 \times 2^{-10} = 2.0$。任何小于 $1.0$ 的后续乘积都会被直接舍入为零并彻底消失！
2. **上溢（*Overflow*）：** FP16 在 $\pm 65,504$ 处饱和；将数千个正乘积相加极易上溢为 `Inf`/`NaN`。

**硬件解决方案 — 混合精度累加：**
*Tensor Cores* 通过分离输入存储精度与内部求和精度来解决这一问题：它们对低精度输入（$A_{\text{FP16/BF16/FP8}} \times B_{\text{FP16/BF16/FP8}}$）做乘法，并将结果累加到 ***FP32* 累加器**（24 位尾数，最大值 $\sim 3.4 \times 10^{38}$）中，返回 FP32 的 $D$（仅在 *epilogue* 完成偏置/残差/激活融合后才向下转换为 BF16/FP8）。

> **重要的 Hopper FP8 累加注意事项：** 尽管 Hopper 的 FP8 `wgmma` 向软件暴露了 `f32` 累加器输出，硬件工程师与实证基准测试（如 *DeepSeek-V3*）发现，Hopper 的 FP8 *Tensor Core* 内部点积加法器树在 $K=32$ 归约步期间使用**缩减后的中间尾数宽度（~14 比特 / 等价于 ~FP22 精度）**，之后才提升至 FP32！在超长 $K$ 累加时，这会引入微妙的 ~14 比特舍入漂移，除非软件每隔 $K_{\text{block}} = 128$ 个元素定期将中间部分和提升回真正的 FP32 CUDA-core 寄存器。Blackwell 的第 5 代 *Tensor Cores* 恢复了全精度累加路径。

---

## 4. 低精度浮点格式（*FP16*、*BF16*、*FP8*、*FP4*）

每一种类 IEEE 浮点格式都使用 $1$ 个符号位（$S$）、$E$ 个指数位（偏置 $b = 2^{E-1}-1$）与 $M$ 个尾数（小数）位编码数值：

$$\text{Normal Value} = (-1)^S \times 2^{\text{exp} - b} \times \left(1 + \frac{\text{mant}}{2^M}\right)$$

| 格式 | 布局 `(S, E, M)` | 指数偏置 | 最大有限值 | 最小正规数 | 精度（尾数） | 在 LLM 推理中的主要角色 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| ***FP32*** | `(1, 8, 23)` | $127$ | $3.40 \times 10^{38}$ | $1.18 \times 10^{-38}$ | $\sim 7$ 位十进制数字 | 主累加器、*Softmax*/*LayerNorm* 统计量、*RoPE* 角度 |
| ***FP16*** | `(1, 5, 10)` | $15$ | **$65,504$** | $6.10 \times 10^{-5}$ | $\sim 3.3$ 位十进制数字 | 早期权重/激活（未缩放时易上溢） |
| ***BF16*** | `(1, 8, 7)` | $127$ | **$3.39 \times 10^{38}$** | $1.18 \times 10^{-38}$ | $\sim 2.4$ 位十进制数字 | 默认 LLM 权重与激活（拥有 FP32 动态范围，体积减半） |
| ***FP8 E4M3*** | `(1, 4, 3)` | $7$ | **$448$**（无 `Inf`） | $2^{-6} = 0.015625$ | 每 *binade* $8$ 步 | **前向传播权重、激活与 *KV Cache***（更高精度） |
| ***FP8 E5M2*** | `(1, 5, 2)` | $15$ | **$57,344$**（有 `Inf`） | $2^{-14} \approx 6.1 \times 10^{-5}$ | 每 *binade* $4$ 步 | 梯度与极端离群值张量（FP16 范围，低精度） |
| ***FP4 (E2M1)*** | `(1, 2, 1)` | $1$ | **$6.0$**（无 `Inf`/`NaN`） | $1.0$（次正规数 `0.5`） | 每 *binade* $2$ 步 | 仅权重量化或**分块缩放（*MXFP4/NVFP4*）** W4A4 推理 |

### *FP8*：`E4M3` vs. `E5M2` 设计权衡
* **`E4M3`（`1.4.3`）：** 为了在仅有 4 个指数位的情况下挽回额外动态范围，OFP8 标准**省去了 `Inf`**，仅保留唯一的最大编码 `S.1111.111` 表示 `NaN`。因此，`S.1111.110` 可表示 $\pm 2^{(15-7)} \times (1 + 6/8) = \pm 256 \times 1.75 = \mathbf{\pm 448}$！由于 LLM 推理不计算梯度，放弃 `Inf` 并最大化尾数位数（$3$ 位）使得 **`E4M3`** 成为 FP8 权重、激活值以及 FP8 *KV Cache* 的通用标准。
* **`E5M2`（`1.5.2`）：** 遵循标准 IEEE `Inf`/`NaN` 规则（保留 `exp = 31`），提供 $\pm 57,344$ 的最大范围，代价是只有 $2$ 位尾数（$25\%$ 的相对量化步长）。主要用于训练梯度或罕见的具有巨大激活尖峰的层。

### *FP4*（`E2M1`）与微缩放（*MXFP4* / *NVFP4*）
原生 4 位 `E2M1` 总共只有 $16$ 种比特模式——严格仅能编码以下 $8$ 个正数幅值：
$$\{0,\; 0.5,\; 1.0,\; 1.5,\; 2.0,\; 3.0,\; 4.0,\; 6.0\}$$
及其负数。在 LLM 中，权重矩阵和激活值往往包含少数巨大的“离群值（*outlier*）”通道（例如幅值高达 $10$–$100$），同时夹杂着数百万个极小值（约 $0.01$–$0.5$）。若仅用一个全张量（*per-tensor*）缩放因子把整块 `[4096, 4096]` 矩阵映射到 $[-6.0, +6.0]$，缩放因子就必须迁就那个离群值，从而把 99% 的正常权重碾碎成 `0` 或 `0.5`，彻底摧毁模型 *perplexity*。

现代芯片在硬件层面通过**微缩放（*Microscaling*，分块缩放 *Block-Scaled FP4*）**解决这一问题：
1. ***MXFP4*（OCP 微缩放标准，Blackwell 第 5 代 *Tensor Core*）：**
   * 沿 $K$ 归约维度将每 **$32$ 个连续 FP4 元素**划分为一组，共享一个 **8 位 `E8M0` 缩放因子**（纯 2 的幂次 $2^{e-127}$，0 位尾数）。
   * 有效显存占用：$4 + \frac{8}{32} = \mathbf{4.25\text{ bits/element}}$。
2. ***NVFP4*（NVIDIA Blackwell 专有微缩放）：**
   * 采用更紧凑的 **$16$ 元素分块大小**，搭配一个 **FP8 `E4M3` 缩放因子**（允许细粒度小数缩放而非粗糙的 2 的幂次），外加一个二级 FP32 全张量缩放因子。
   * 有效显存占用：$4 + \frac{8}{16} = \mathbf{4.5\text{ bits/element}}$。
   * *Tensor Core* 在硬件内部直接读取 FP4 数值及其分块缩放因子，并在 $K$ 点积内循环中**直接应用该缩放**——以接近 BF16 的精度提供 **$2\times$ 于 FP8 的吞吐量（B200 稠密峰值 $9\text{ PFLOPS}$）**以及 **$2\times$ 的 *HBM* 带宽压缩**。

---

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[02 — GPU 显存层级](./02-gpu-memory-hierarchy.md) | 下一篇：[04 — Occupancy 与现代架构](./04-occupancy-and-modern-architectures.md)
