# 03 — *Operator Fusion* 与 *CUDA Graphs*

[上一篇：Kernel 内存优化](./02-kernel-memory-optimization.md) | [关卡 8 目录](./README.md) | [下一篇：精确注意力算法](./04-exact-attention-algorithms-flashattention.md)

---

本指南阐述两种互补的加速大语言模型（*LLM*）推理的核心技术：**算子融合（*Operator Fusion*）**（将多个 GPU 操作合并以避免缓慢的内存往返）与 ***CUDA Graphs***（将一整串 GPU 操作录制下来，使 CPU 能够通过单次调用启动全部操作）。下文使用的每一个硬件、编译器与 *serving* 术语都在首次使用前按依赖顺序加以定义。

## 核心概念与术语

### 1. GPU 架构与执行开销
* ***HBM*（高带宽内存）、*L2 Cache* 与寄存器：** ***HBM*** 是 GPU 大容量的片外主显存（高带宽，延迟约 400–800 个周期）。***L2 Cache***（H100 上约 50 MB）由全部 ***SMs*（流式多处理器）**共享。**寄存器**是每个 *SM* 内部 0 周期访问的私有片上存储。
* ***CTA*（线程块）、*Warp* 与 *Wave Quantization*：** ***warp*** 是协同执行的 32 个线程；***CTA*** 是调度到单个 *SM* 上的一组 *warps*。当 *kernel* 启动的 *CTAs* 数量少于 GPU 的 *SM* 总数（例如 H100 有 132 个 *SM*）时就会发生 ***wave quantization***，导致其余 *SM* 空闲。
* **即时执行（*Eager Execution*）与 *ATen* 分发器：** PyTorch 的默认模式，Python 及其 C++ 张量分发器（***ATen***）一次一个地提交每个 GPU *kernel*。
* **CPU *Kernel* 启动路径（`cudaLaunchKernel`、*QMD*、*Pinned Memory*、*PCIe MMIO*、*GigaThread*）：** 每次 *eager* 启动都要求 CPU 与 CUDA 驱动在主机端 **固定（*pinned*，不可换页）内存**中构造一个 ***QMD*（队列元数据 *Queue Meta Data*）**命令包，并敲响 ***PCIe MMIO*（内存映射 I/O）**门铃，让 GPU 的 ***GigaThread*** 调度器分发该 *kernel*。这需要大约 5–20 微秒（µs）的 CPU 时间；当 GPU *kernel* 执行时间短于 5–20 µs 时，GPU 就会停滞等待 CPU（即 ***CPU-launch-bound***）。

### 2. LLM 构建块、精度与融合概念
* ***Transformer* 块、注意力、*MLP* 与线性投影（`QKV`、`O_proj`、`Gate/Up`、`Down`、`LM head`）：** 每个 *Transformer* 层运行**注意力**（针对 *Query*/*Key*/*Value* 的 `QKV` 投影，随后是 `O_proj`）与前馈 ***MLP***（`Gate/Up` 与 `Down` 投影）。最后的 **`LM head`** 将隐藏状态投影到词表概率。***GQA*（分组查询注意力）**在多个查询头之间共享 *Key*/*Value* 头。
* ***GEMM*、*GEMV*、*FLOPs* 与 *Arithmetic Intensity*：** ***GEMM*** 是通用矩阵乘法；***GEMV*** 是矩阵-向量乘法（小 *batch* *decode*）。***FLOPs*** 是浮点运算次数。***Arithmetic Intensity*** 是从 *HBM* 每搬运 1 字节所执行的 *FLOPs*；***memory-bound*** 操作等待 *HBM* 带宽。
* **精度格式（`FP32`、`BF16`、`FP8` E4M3、`INT8`、`W8A8`）：** `FP32`（4 字节）、`BF16`（2 字节）、`FP8` E4M3（1 字节，最大值 448.0）、`INT8`（1 字节整数）以及 `W8A8`（8 位权重与 8 位激活）。
* **非 *GEMM* 推理操作（`Residual Add`、`RMSNorm`、`RoPE`、`KV Cache Scatter`、`SwiGLU` / `SiLU`、`AbsMax`）：**
  * ***Residual Add*：** 加上跳跃连接（$h = x + r$）。
  * ***RMSNorm*：** 均方根层归一化（$\frac{h}{\text{rms}(h)} \odot \gamma$）。
  * ***RoPE*：** 旋转位置编码（按 *token* 位置旋转 Q/K 向量）。
  * ***KV Cache Scatter*：** 将新产生的 *Key*/*Value* 向量写入 ***KV Cache***（存储的历史 *token*）。
  * ***SwiGLU*（`SiLU * Gate`）：** 门控 *MLP* 激活函数，其中 $\text{SiLU}(z) = z / (1 + e^{-z})$。
  * **动态量化（`AbsMax`）：** 在运行时计算一行的最大绝对值（`amax`），以将 *BF16* 数值缩放进 *FP8*/*INT8*。
* **底层 GPU 指令（`LDG.E.128`、`STG.E.128`、`shfl.sync.bfly`、`MUFU.EX2`）：** 128 位合并全局加载/存储、*warp* 内蝶形洗牌归约（无需 *HBM*/*SRAM* 即可交换寄存器值），以及特殊函数单元以 2 为底的指数运算（`2^x`）。
* **算子融合（垂直 vs. 水平）、尾声融合（*Epilogue Fusion*）与 *Grouped GEMM*：**
  * **垂直（生产者-消费者）融合：** 将顺序操作合并入单个 *kernel*，使中间结果留在寄存器中，无需写入并再次从 *HBM* 读取（**中间 *HBM* 实体化**）。***Epilogue fusion*** 将逐元素操作直接附加在 *GEMM* 末尾。
  * **水平（兄弟/并行）融合：** 将共享同一输入的并行分支（例如 `Q/K/V` 或 `Gate/Up`）合并成单个更宽的 *GEMM*，或者跨 ***MoE*（混合专家模型）** *experts* 或 ***Multi-LoRA*** 适配器批量执行独立 *GEMMs*（***Grouped GEMM***）。

### 3. 编译器、*Serving Engines* 与 *CUDA Graphs*
* **编译器与库（`torch.compile` / *TorchInductor*、*XLA*、*TensorRT*、*Triton JIT*、*cuBLAS*、*NCCL*、*TP*、`AllReduce`）：** 图编译器（`TorchInductor`、`XLA`、`TensorRT`）与 ***Triton JIT*** 自动融合 *kernels*；***cuBLAS*** 运行厂商优化的 *GEMMs*；***TP*（张量并行）** 利用 ***NCCL* `AllReduce`** 集合通信跨 GPU 切分网络层。
* ***Serving Engines* 与注意力 *Kernels*（`vLLM`、`SGLang`、`TensorRT-LLM`、`PagedAttention`、`FlashDecoding`、`FlashInfer`）：** 生产级 LLM *serving* 运行时；***PagedAttention*** 将 *KV cache* 存放在由 `block_tables` 索引的固定大小块中，而 ***FlashDecoding*** 和 ***FlashInfer*** 则跨这些块并行计算注意力。
* ***CUDA Stream*、*DAG* 与 *CUDA Graph*（`cudaStreamBeginCapture`、`cudaGraph_t`、`cudaGraphInstantiate`、`cudaGraphExec_t`、`cudaGraphLaunch`、`torch.cuda.CUDAGraph`）：** ***CUDA Stream*** 是有序的 GPU 命令队列；***DAG*** 是 *kernel*/内存依赖的有向无环图。***CUDA Graph*** 在 `cudaStreamBeginCapture` 期间将操作录制为一个 `cudaGraph_t` *DAG*，通过 `cudaGraphInstantiate` 编译固定地址与命令缓冲区为 `cudaGraphExec_t`，并通过单次 CPU 调用（`cudaGraphLaunch`）重放全部 *kernels*。
* **图内存池（*Graph Pool*）与分段 *CUDA Graphs*（*Piecewise CUDA Graphs*）：** `graph_pool_handle()` 允许多个按 *batch size* 分桶的图共享同一个私有 GPU 内存池。**分段（混合）*CUDA Graphs*** 将静态的线性层/归一化块捕获进图中，同时在图段之间以 *eager* 模式运行动态长度的注意力。

---

## 1. *Eager* *Transformer* 执行的双重税负

在现代 *Transformer* 块（如 Llama-3、Qwen2.5、Mistral）中，稠密矩阵乘法（`QKV`、`O_proj`、`Gate/Up`、`Down`）占据了超过 99% 的算术 *FLOPs*。然而当你剖析一个未融合的 PyTorch *decode* 步（`batch_size=1..16`）时，**非 *GEMM* 的 *memory-bound* 操作**（`Residual Add`、`RMSNorm`、`RoPE`、`KV Cache Scatter`、`SiLU * Gate`、`Dynamic FP8/INT8 Quantization`）往往吞噬了 **30% 到 60% 的总挂钟延迟**。

这笔“税负”源自两个截然不同的物理根源：

1. **中间 *HBM* 实体化（*Intermediate HBM Materialization*）：** 在 *eager* PyTorch 中，写出 `h = x + r; h_norm = rmsnorm(h); q = quantize(h_norm)` 会在每一步都在片外 *HBM* 中分配一个全新的 `torch.Tensor`。每个算子从 *HBM* 读取输入，在寄存器中执行微不足道的算术运算，然后把完整的中间张量写回 *HBM*——仅仅几微秒之后，下一个 *kernel* 又把完全相同的张量从 *HBM* 原封不动地读回来。
2. **CPU *Kernel* 启动开销：** 每一次独立的 *kernel* 调用都会产生约 5–20 µs 的 CPU/驱动分发开销（如果以 *eager* 模式运行，还要加上 Python/*ATen* 开销）。对于一个 80 层的模型，每个 *decode* 步要发射 500–800 个微小 *kernels*，单是 CPU 分发就会注入数毫秒纯粹的 GPU 空闲气泡。

**算子融合（*Operator Fusion*）** 消除了 (1) 并减少了 *kernel* 数量；***CUDA Graphs*** 消除了 (2)。

---

## 2. *Kernel Fusion*：消除中间 *HBM* 实体化

### 案例研究 A：融合 `Residual Add + RMSNorm + Dynamic FP8/INT8 Quantization`

考察在 *FP8*/*W8A8* 量化 LLM 中进入每个注意力或 *MLP* 块之前的归一化流水线。假设有 $M = B \cdot T$ 个 *token*，隐藏维度 $d = 8192$，激活 `x` 与 `residual` 为 ***BF16*（每元素 2 字节）**，量化输出 `q_out` 为 ***FP8*/*INT8*（每元素 1 字节）**，每 *token* 动态缩放因子 `scale` 为 ***FP32***（$4 / 8192 \approx 0.0005\text{ B/elem}$，可忽略）。

#### 未融合的 PyTorch 执行（4 次独立 *Kernel* 启动）
1. ***Kernel* 1（`Residual Add`）：** $h = x + r$
   * 读 `x`（2B）+ 读 `r`（2B）+ 写更新后的 `h`（2B）= **6 bytes/elem**。
2. ***Kernel* 2（`RMSNorm`）：** $\hat{h} = \frac{h}{\text{rms}(h)} \odot \gamma$
   * 读 `h`（2B）+ 写 `h_norm`（2B）= **4 bytes/elem**（注：`gamma` 在全部 $M$ 行间共享并命中 *L2 cache*）。
3. ***Kernel* 3（`AbsMax Reduction`）：** $s_m = \max_j |\hat{h}_{m,j}| / Q_{\max}$
   * 读 `h_norm`（2B）+ 写 `scale`（~0B）= **2 bytes/elem**。
4. ***Kernel* 4（`Quantize & Cast`）：** $q = \text{clamp}(\text{round}(\hat{h} / s))$
   * 读 `h_norm`（2B）+ 写 `q_out`（1B）= **3 bytes/elem**。

**未融合 *HBM* 总流量：** $6 + 4 + 2 + 3 = \mathbf{15\text{ bytes/elem}}$，跨越 **4 次 *HBM* 往返**与 **4 次 *kernel* 启动**。

#### 融合单遍 *Kernel*（1 次 *Kernel* 启动）
单个 *CTA* 独占一个长度为 $d$ 的 *token* 行 $m$（`BLOCK_N = 8192`）：
1. 一次性将 `x`（2B）和 `r`（2B）加载进寄存器（`LDG.E.128`）。
2. 在 *FP32* 寄存器中计算 `h = x + r`；将更新后的残差 `h`（2B）写回 *HBM* 一次（`STG.E.128`），供下一层使用。
3. 通过 *warp-shuffle* 归约（`shfl.sync.bfly`）计算 `sum(h * h)` -> 在寄存器中求得 `inv_rms = rsqrt(mean_sq + eps)`。
4. 加载 `gamma`（*L2* 缓存命中），**完全在寄存器中**计算 `h_norm = h * inv_rms * gamma`。
5. 在寄存器中通过 *warp-shuffle* 归约计算行 `amax = max(abs(h_norm))` -> `scale = amax / 448.0`（针对 *FP8* E4M3）。
6. 在寄存器中量化 `q = (h_norm / scale).to(fp8)`，并将 `q_out`（1B）与 `scale` 一次性写入 *HBM*！

**融合后 *HBM* 总流量：** $2 + 2 + 2 + 1 = \mathbf{7\text{ bytes/elem}}$，仅需 **1 次 *kernel* 启动**（如果无需写回残差张量，例如在最终 *LM head* 之前，更降至 **5 bytes/elem**）。

$$\text{流量缩减} = \frac{15}{7} = \mathbf{2.14\times\text{ 更少 HBM 字节}} \quad (\text{且启动次数减少 } \mathbf{4\times})$$

### 案例研究 B：融合 `SiLU * Gate`（*SwiGLU* 激活）

现代 LLM（Llama、Qwen、Gemma）采用门控 *MLPs*：
$$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}, \qquad \text{SiLU}(z) = \frac{z}{1 + e^{-z}}$$

当 `W_gate` 与 `W_up` 被水平拼接成一个 `[d, 2 * d_ff]` 投影矩阵、产出 `[M, 2 * d_ff]` 时：
* **未融合：** `silu(gate)` 读 `gate`（2B）+ 写 `tmp`（2B）= 4B；`mul(tmp, up)` 读 `tmp`（2B）+ 读 `up`（2B）+ 写 `out`（2B）= 6B -> **每个输出元素 10 字节**（每个输入元素 5B）。
* **融合 `silu_and_mul`：** 读 `gate`（2B）+ `up`（2B），在 *FP32* 寄存器中计算 `gate * sigmoid(gate) * up`（`MUFU.EX2`），写 `out`（2B）-> **每个输出元素 6 字节**（**带宽流量减少 1.67 倍**，如果进一步与随后对 `out` 的 *FP8* 量化融合，更降至 **4 bytes/elem**！）。

```mermaid
flowchart TD
    subgraph Unfused["未融合流水线: 15 Bytes/Elem + 4 次启动"]
        U0["HBM: x (2B) + r (2B)"] -->|"读取 4B"| U1["Kernel 1: Add"]
        U1 -->|"将 h (2B) 写回 HBM"| U2["HBM: h"]
        U2 -->|"读取 h (2B)"| U3["Kernel 2: RMSNorm"]
        U3 -->|"将 h_norm (2B) 写回 HBM"| U4["HBM: h_norm"]
        U4 -->|"读取 h_norm (2B)"| U5["Kernel 3: Row AbsMax"]
        U5 -->|"再次读取 h_norm (2B)"| U6["Kernel 4: FP8 Cast"]
        U6 -->|"将 q (1B) 写入 HBM"| U7["HBM: q_out"]
    end

    subgraph Fused["融合单遍 Kernel: 7 Bytes/Elem + 1 次启动"]
        F0["HBM: x (2B) + r (2B)"] -->|"单次合并读取 (4B)"| F1["Registers: h = x + r"]
        F1 -->|"写回更新后的残差 (2B)"| F2["HBM: r_out"]
        F1 -->|"Warp Shuffle 平方和 + 归一化"| F3["Registers: h_norm"]
        F3 -->|"Warp Shuffle AbsMax + FP8 缩放"| F4["Registers: q_fp8"]
        F4 -->|"单次合并写入 (1B)"| F5["HBM: q_out"]
    end
```

---

## 3. 水平融合 vs. 垂直融合

编译器优化 *pass*（例如 `torch.compile` / *TorchInductor*、*XLA*、*TensorRT*）以及手写推理引擎沿着两条正交的图轴对 *kernel fusion* 进行分类：

| 属性 | 垂直（生产者-消费者）融合 | 水平（兄弟 / 并行）融合 |
| --- | --- | --- |
| **图拓扑** | 顺序链：$A \rightarrow B \rightarrow C$ | 共享同一输入或同类操作的独立并行分支：$X \rightarrow B_1, X \rightarrow B_2, \dots$ |
| **主要硬件收益** | 消除生产者与消费者之间的中间 *HBM* 读写 | 消除对同一输入的冗余 *HBM* 读取、提高 *GEMM* $N$ 维算术强度、解决 *SM wave quantization* |
| **LLM 推理示例** | `Add -> RMSNorm -> FP8 Quant`；`RoPE -> KV Cache Scatter`；`QK^T -> Softmax -> PV`（*FlashAttention*）；`GEMM -> Bias -> Activation`（*epilogue fusion*） | 将 `Q, K, V` 投影合并为单个 `W_qkv` *GEMM*；将 `W_gate` + `W_up` 合并为 `W_gate_up` *GEMM*；跨 *MoE experts* 或 *multi-LoRA* 适配器的 *Grouped GEMM* |
| **硬性结构限制** | 在**全局跨 *CTA* 归约**（当归约轴超出 1 个 *CTA*）、不兼容的 *tile* 布局（例如 *GEMM* 输出 `[M, N]` 紧接跨 `M` 归约）或寄存器/*SMEM* 溢出处中断 | 要求相同的权重/激活或借助 *Grouped GEMM* 指针间接寻址；过度拼接若导致合并后 $N$ 膨胀过大，反而会降低单分支 *L2* 局部性 |

### 为何水平 `QKV` 与 `Gate/Up` 融合在物理上至关重要

以 Llama-3-8B 上 `batch_size = 1` 的 *decode* 为例（$d = 4096$，*GQA* 8 个 *KV* 头 $\implies d_Q = 4096, d_K = 1024, d_V = 1024$）：
* **分离的 `Q`、`K`、`V` *GEMVs*：** 启动 3 个 *kernels*。将输入激活 `x`（$1 \times 4096 \times 2\text{ B} = 8\text{ KB}$）读取 3 次，支付 3 倍启动开销，且 `K_proj` / `V_proj` 的输出维度 $N = 1024$ 极小——如果每个 *CTA* 计算 128 列，`K_proj` 在 **132-*SM* 的 H100** 上仅仅启动 $1024 / 128 = 8$ 个 *CTAs*（**94% 的 *SMs* 完全空闲！**）。
* **水平融合的 `QKV` *GEMM*（`[1, 4096] @ [4096, 6144]`）：** 仅读取 `x` 一次，发起 1 次 *kernel* 启动，并派生出 $6144 / 128 = 48$ 个 *CTAs*（或跨越全部 132 个 *SMs* 的 *split-K CTAs*），在单波次内打满 *HBM* 带宽。

---

## 4. *CUDA Graph* 捕获（`cudaStreamBeginCapture` / `torch.cuda.CUDAGraph`）

### CPU *Kernel* 启动瓶颈解剖

当 PyTorch 以 *eager* 模式执行模型时，GPU 并不会自主地循环遍历各层。相反，GPU 就像一个动作飞快的工人，干完一件活就得停下来等经理（CPU）派发下一条指令。对于**每一个单独的 *kernel***，宿主机 CPU 都必须走完一条漫长的软硬件路径：
1. Python 解释器执行方法调用（约 2–5 µs）。
2. PyTorch *ATen* 分发器解析 `dtype`、设备、步长以及 *autograd*/分配器元数据（约 3–10 µs）。
3. CUDA 运行时调用 `cudaLaunchKernel` -> CUDA 驱动在主机端 *pinned pushbuffer* 内存中构造 GPU **命令包（*QMD* — *Queue Meta Data*）**，并敲响 *PCIe MMIO* 门铃（约 3–5 µs）。
4. GPU 前端（*Pusher* / 主机接口）通过 *PCIe* 取回 *QMD*，并将网格分发给 *GigaThread*。

**每个 *kernel* 的总 CPU 启动延迟：** **约 5–20 µs**（在未编译的 Python 中常达 20–40 µs）。

现在计算一个 80 层模型（例如运行在 $4\times$ 或 $8\times$ H100 *TP* 上的 Llama-3-70B）的 *decode* 账本：
* 每个 *Transformer* 层大约执行 6–8 个 *kernels*（`AllReduce` + `Add+RMSNorm` + `QKV` + `RoPE` + `FlashDecoding` + `O_proj` + `AllReduce` + `Add+RMSNorm` + `GateUp` + `SwiGLU` + `Down`）。
* 跨 80 层：每生成 1 个 *token* 约 $\sim 600$ 个 *kernels*。
* 纯 CPU 启动开销：$600 \times 12\text{ µs} = \mathbf{7.2\text{ ms}}$！
* 与此同时，`batch_size = 1` 在 $8\times$ H100 *TP* 上的实际 GPU 计算/*HBM* 执行时间仅仅 **~4–6 ms**！

当 GPU *kernel* 持续时间（$T_{\text{gpu}} \approx 5\text{ µs}$）短于 CPU 启动间隔（$T_{\text{cpu}} \approx 12\text{ µs}$）时，GPU 爆发工作 5 µs，然后就**彻底空闲 7 µs** 傻等 CPU 推送下一个 *kernel*！这使整个集群陷入 ***CPU-launch-bound***，而非 *HBM-bandwidth-bound*。

### *CUDA Graphs* 的底层工作原理

***CUDA Graph*** 将*工作定义（work definition）*与*工作提交（work submission）*分离开来。你不再逐个启动 *kernels*，而是将一整个由 CUDA 操作（*kernels*、`cudaMemcpyAsync`、`cudaMemsetAsync`、*NCCL* 集合通信、流事件）构成的 *DAG* 录制进一个由驱动预编译的可执行对象（`cudaGraphExec_t`）中，然后通过**单次 CPU 调用**（`cudaGraphLaunch`）重放全部 600 个 *kernels*。

#### *CUDA C++* / PyTorch（`torch.cuda.CUDAGraph`）生命周期

1. **预热（*Warmup*，捕获前）：** 在一条非默认的侧流（`torch.cuda.Stream`）上运行 2–3 次 *eager forward pass*。这能保证 *cuBLAS* 句柄、*Triton JIT* 编译、*NCCL* 通信器以及 PyTorch 缓存分配器的内存块均已完成初始化（因为在捕获期间执行 `cudaMalloc` 或动态宿主机-设备同步是非法的！）。
2. **捕获（`cudaStreamBeginCapture`）：** 将该流切换至捕获模式。此时调用 `cudaLaunchKernel` **不会**敲响 GPU 门铃；相反，CUDA 驱动会拦截每一个 *kernel* 指针、网格/块维度、共享内存大小、参数缓冲区与事件依赖（`cudaStreamWaitEvent` / `cudaEventRecord`），在内存中构建出一张 *DAG*（`cudaGraph_t`）。
3. **实例化（`cudaGraphInstantiate`）：** 将 `cudaGraph_t` 编译为 `cudaGraphExec_t`，预先校验 *kernel* 参数，并在 *pinned*/设备内存中预先填充好 GPU 硬件命令 *pushbuffers*。
4. **重放（`cudaGraphLaunch` / `graph.replay()`）：** CPU 写入单条启动命令（约 1–3 µs）。GPU 主机接口背靠背连续流式送出全部 600 个 *kernel QMDs*，*kernel* 间的硬件切换延迟仅为**亚微秒级（约 0.5–1.5 µs）**，且**全程零 CPU 介入**！

```python
import torch

# 1. 预分配静态输入/输出设备缓冲区（固定虚拟地址）
static_input_ids = torch.zeros((batch_size,), dtype=torch.long, device="cuda")
static_positions = torch.zeros((batch_size,), dtype=torch.long, device="cuda")
static_logits = torch.empty((batch_size, vocab_size), dtype=torch.bfloat16, device="cuda")

# 2. 在侧流上预热（对于 cuBLAS / Triton / 分配器稳定性至关重要）
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model.decode_step(static_input_ids, static_positions)
torch.cuda.current_stream().wait_stream(s)

# 3. 捕获 CUDA Graph
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_logits.copy_(model.decode_step(static_input_ids, static_positions))

# 4. 运行时推理循环（零 Python/ATen/驱动启动开销！）
def run_decode(new_token_ids: torch.Tensor, new_positions: torch.Tensor) -> torch.Tensor:
    # 在重放之前将动态数据拷贝到固定的 GPU 地址中。
    # 直接重新赋值 (static_input_ids = new_token_ids) 会失败，因为已捕获图的
    # 编译命令缓冲区中硬编码了原始张量的内存指针。
    static_input_ids.copy_(new_token_ids)
    static_positions.copy_(new_positions)
    g.replay()  # 单次 cudaGraphLaunch（整个 80 层模型仅需约 2 us CPU 时间！）
    return static_logits
```

### *Eager Launch-Bound Decode* vs. 单次调用 `cudaGraphLaunch`

```mermaid
sequenceDiagram
    participant CPU as "Host CPU (Python + CUDA Driver)"
    participant GPU as "GPU Command Processor & SMs"

    Note over CPU,GPU: "情形 1: Eager PyTorch Decode (CPU-Launch-Bound)"
    CPU->>CPU: "Python + ATen 分发 (~12 us)"
    CPU->>GPU: "cudaLaunchKernel(RMSNorm)"
    GPU->>GPU: "执行 RMSNorm (4 us) -> 空闲 8 us 等待！"
    CPU->>CPU: "Python + ATen 分发 (~12 us)"
    CPU->>GPU: "cudaLaunchKernel(QKV_Proj)"
    GPU->>GPU: "执行 QKV_Proj (18 us)"
    CPU->>CPU: "Python + ATen 分发 (~12 us)"
    CPU->>GPU: "cudaLaunchKernel(RoPE)"
    GPU->>GPU: "执行 RoPE (3 us) -> 空闲 9 us 等待！"

    Note over CPU,GPU: "情形 2: CUDA Graph Replay (GPU 饱和)"
    CPU->>GPU: "cudaGraphLaunch(graphExec) (~2 us 单次调用)"
    Note over CPU: "CPU 彻底解放，可用于下一批调度 / tokenization"
    GPU->>GPU: "执行 RMSNorm (4 us) -> 硬件切换 (<1 us)"
    GPU->>GPU: "执行 QKV_Proj (18 us) -> 硬件切换 (<1 us)"
    GPU->>GPU: "执行 RoPE (3 us) -> 执行 FlashDecoding -> ..."
```

---

## 5. 静态形状约束、*Batch Bucketing* 与填充

由于 `cudaGraphInstantiate` 在捕获时刻就将**每一个虚拟内存指针、张量步长、网格维度以及标量 *kernel* 参数**冻结进了硬件 *pushbuffers* 中，已捕获的 *CUDA Graph* 具有严格的运行时不变性要求：

### 什么会破坏 *CUDA Graph* 捕获或重放
1. **捕获内部发生 CPU-GPU 同步：** 调用 `tensor.item()`、`.cpu()`、`torch.nonzero()`，或宿主机端动态 `if seq_len > threshold:` 会直接抛出 `cudaErrorStreamCaptureUnsupported`。在捕获期间，*kernels* 只是被录制进蓝图而并未在 GPU 上真正执行，因此 CPU 无法回读运行时张量值来做 Python 控制流决策。
2. **动态内存分配（`cudaMalloc` / `cudaFree`）：** 所有中间激活必须驻留在捕获时录制下的确切虚拟地址上（PyTorch 通过私有的 `graph_pool_handle()` 来管理这一点）。
3. **改变张量形状 / *batch size*：** 如果 `batch_size` 从 `7` 变为 `12`，`cudaGraphExec_t` 内部固化的 *GEMM* 网格维度 `(cdiv(M, BLOCK_M), ...)` 与 *kernel* 标量参数 `M=7` 就会失效。

### *Serving Engines*（vLLM、SGLang、TensorRT-LLM）中的生产缓解策略

1. **预分配静态元数据缓冲区：**
   在 *PagedAttention decode* 中，每次迭代都有不同的 `block_tables` 与 `context_lens` 值。推理引擎不再重新分配这些张量，而是预分配固定最大容量的 GPU 缓冲区（`static_block_tables[MAX_BATCH, MAX_BLOCKS]`、`static_seq_lens[MAX_BATCH]`），并在 `g.replay()` 之前通过 `cudaMemcpyAsync` 将当前步的值拷贝进去。*地址*保持恒定，只有 *HBM* 内部的*内容*在变化。

2. ***Batch Size Bucketing* 与填充（*Padding*）：**
   *Continuous batching* 在每一步都会产生任意的活跃 *batch size* $b \in [1, B_{\max}]$。为 $1..512$ 中的每一个整数都捕获一张独立的图会白白浪费数 GB 显存去存放图描述符与激活池。相反，引擎只捕获离散的 **分桶（*buckets*）**：
   * **小 *batch* 处细粒度**（此处填充浪费占比最大）：例如 `[1, 2, 4, 8, 12, 16, 24, 32]`。
   * **大 *batch* 处粗粒度**（例如以 16 或 32 为步长，直至 `max_num_seqs = 256` 或 `512`）。
   * 运行时，一个包含 $b = 13$ 个 *token* 的活跃 *batch* 会被填充 3 个虚拟 *token*（指向一个虚拟暂存 *KV* 块）凑整到桶 $B = 16$，然后执行 `graphs[16].replay()`。
   * **共享内存池（`torch.cuda.graph_pool_handle()`）：** 所有分桶的图共享**同一个** PyTorch 私有内存池（先由最大桶 $B_{\max}$ 分配管理，随后较小桶复用已保留的虚拟地址），使激活 *VRAM* 额外开销接近于零！

3. **分段 / 混合 *CUDA Graphs*（*Chunked Prefill* 与动态注意力）：**
   当变长 *prefill token* 或复杂的 *FlashInfer* 工作区规划无法干净地装入单张静态图时，vLLM v1 / SGLang 等引擎会使用 **分段 *CUDA Graphs***（*piecewise CUDA Graphs*）：将线性投影、归一化和 *MLPs* 按 *token* 数分桶捕获为静态图，而将动态的注意力分发以 *eager* 方式（或通过单独更新的 *kernel* 节点）运行在图段之间——在不牺牲任意序列长度灵活性的同时，保留约 85–90% 的启动开销节省收益。

---

## 页面导航

* **上一篇：** [02 — Kernel 内存优化](./02-kernel-memory-optimization.md)
* **目录：** [关卡 8 概览](./README.md)
* **下一篇：** [04 — 精确注意力算法（FlashAttention）](./04-exact-attention-algorithms-flashattention.md)
