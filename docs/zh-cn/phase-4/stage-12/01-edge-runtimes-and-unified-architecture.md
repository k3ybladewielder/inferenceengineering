# 01 — *Edge Runtimes* 与统一内存架构

[← 关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md) · [下一篇：云边协同架构 →](./02-hybrid-cloud-edge-architectures.md)

---

直接在笔记本电脑、台式机和 Web 浏览器上运行大语言模型——而非在远程数据中心——需要适配小得多的内存池、更慢的数据总线以及更严格的操作系统限制。本指南解析三大主流本地执行引擎背后的硬件约束与软件架构：`llama.cpp`、Apple Silicon *MLX* 与浏览器端 *WebGPU*。

## 核心概念与基础术语

在深入硬件数学与运行时内部机制之前，下文按依赖顺序定义了本文中使用的每一个技术术语、缩写与硬件机制：

* ***Token* 与自回归 LLM 推理：** ***token*** 是大语言模型（***LLM***，基于 ***Transformer*** 架构的神经网络）读取和输出的基本文本单元（大约相当于四分之三个英文单词）。**自回归推理（*Autoregressive inference*）**指每次生成一个 *token*，并将每个新生成的 *token* 反馈回模型以预测下一个 *token*。
* **模型权重（Weights）、*Logits* 与困惑度（*Perplexity*）：** **权重**（参数）是存储在神经网络内部的学习得到的数值。***Logits*** 是模型在选出下一个 *token* 之前针对词表中每个 *token* 输出的未经归一化的原始预测分数。**困惑度**衡量语言模型预测文本的准确程度（越低越好；困惑度上升意味着质量退化）。
* ***Batch Size*（$B$）、*Prefill* 与 *Decode*：** ***Batch size*（$B$）**是单次前向传播中共同处理的用户请求数（典型单用户本地会话为 $B = 1$）。推理分为两个阶段：***Prefill*** 并行处理整个输入 *prompt* 以产出第一个 *token*（受限于原始计算速度，即 ***compute-bound***），而 ***Decode*** 逐个生成后续 *tokens*（受限于从内存读取权重的速度，即 ***memory-bandwidth-bound***）。
* ***TTFT* 与 *TPOT*：** ***Time to First Token*（*TTFT*）**是用户从提交 *prompt* 到第一个输出 *token* 出现的等待时间。***Time Per Output Token*（*TPOT*）**是 *decode* 期间相邻输出 *tokens* 之间的平均时间间隔（其倒数 $1/\text{TPOT}$ 即为每秒生成 *tokens* 数 $\text{tok/s}$）。
* ***KV Cache*（*Key-Value Cache*）：** 存储所有先前已处理 *tokens* 的中间注意力“Key”与“Value”张量的内存缓冲区，使其无需在每个 *decode* 步重新计算。
* ***RAM*、*DDR5*、*LPDDR5/5X*、*VRAM*、*GDDR6X* 与 *HBM3/3e*：** ***RAM***（或 ***DRAM***）是 CPU 使用的主系统内存；***DDR5*** 是标准台式机/笔记本内存，而 ***LPDDR5 / LPDDR5X*** 是焊接在移动处理器或 Apple Silicon 旁的低功耗内存。***VRAM*** 是显卡（GPU）上的专用显存：消费级独立 GPU 使用 ***GDDR6X***，而数据中心 GPU（如 NVIDIA H100/B200）使用堆叠 ***HBM3 / HBM3e*（高带宽显存）**。
* **内存带宽（$\text{BW}_{\text{effective}}$）：** 数据从 RAM 或 *VRAM* 传输至处理器计算单元的速率（单位为 GB/s 或 TB/s）。
* **独立 GPU（*Discrete GPU*）、集成显卡（*iGPU*）与 *PCIe*：** **独立 GPU** 是自带 *VRAM* 的独立显卡，通过 ***PCIe*（*Peripheral Component Interconnect Express*）**——一种比板载 *VRAM* 慢得多的物理扩展总线（例如 PCIe 4.0 x16）——连接到 CPU。**集成显卡（*iGPU*）**则与 CPU 位于同一芯片封装上并共享主系统 RAM。
* ***Tensor Cores*、*FLOPs* 与 *MFU*：** ***Tensor Cores*** 是现代 GPU 上专用的硬件矩阵乘法单元。***FLOPs*** 统计浮点数学运算次数，而 ***Model FLOPs Utilization*（*MFU*）**是芯片理论峰值计算速度在执行期间实际达到的比例。
* ***FP16* 与量化（`bpw`）：** ***FP16*（16 位浮点）**用 2 字节存储每个数值。**量化**将权重压缩为更小的格式（如 4 位或 2 位整数），以缩小内存占用并加速 *memory-bound decode*。***Bits per weight*（`bpw`）**是计入压缩元数据后每个权重的平均存储位数。
* **分块量化（*Block Quantization*）、反量化（*Dequantization*）与 `vec_dot`：** 将权重按固定大小的小组（块，例如 32 个权重）存储并共享一个缩放因子（`d`）。在执行**向量点积（`vec_dot`）**之前的一瞬间，权重会在处理器寄存器内部被解包（**反量化**）回 16 位数字。
* ***K-Quants*（`Q4_0`、`Q4_K_M`、`Q5_K_M`、`Q6_K`）：** `Q4_0` 是一种传统 4 位分块格式，每 32 个权重共享一个缩放因子。***K-quants*** 采用两级层级结构：256 个权重组成“超级块（*super-blocks*）”，划分为 8 个各含 32 个权重的子块，每个子块拥有独立的缩放因子与最小值偏移（`dmin`），防止个别离群权重毁掉整个块的精度。后缀 `_S`、`_M`、`_L` 应用混合精度（将敏感层提升为 `Q5_K` 或 `Q6_K`）。
* ***IQ-Quants*（`IQ4_NL`、`IQ4_XS`、`IQ2_XXS`、`IQ3_XXS`）与 `imatrix`：** 超低比特量化，使用非线性查找表（***LUTs***）或多维向量码本（E8 晶格网格）替代均匀整数步长。它们依赖**重要性矩阵（`imatrix`）**——一种预先计算的校准遍历，测量哪些权重通道对激活值最为关键，从而在重要通道上最小化量化误差。
* ***SIMD*（`AVX2`、`AVX-512`、`AMX`、`NEON`、`i8mm`、`SME`）：** **单指令多数据（*SIMD*）**使 CPU 能用一条数学指令同时处理多个数字。x86 CPU 使用 `AVX2`、`AVX-512` 与矩阵扩展（`AMX`）；ARM/Apple CPU 使用 `NEON`、`i8mm` 与 `SME`。
* **缓存行（*Cache Line*）与对齐（*Alignment*）：** CPU 以称为**缓存行**的固定大小分块（通常为 64 字节）从 RAM 取数。**对齐**确保张量起始字节偏移量是 32 或 64 字节的倍数，使 *SIMD* 加载不会跨越边界而触发**跨行拆分加载惩罚（*split-load penalties*）**。
* **虚拟内存、*Page Cache*、缺页中断（*Page Fault*）、`mmap()` 与直接 I/O：** 操作系统为程序提供映射到物理 RAM 页的**虚拟内存**地址，并将最近读取的磁盘块缓存在 ***page cache*** 中。**`mmap()`**（POSIX）与 **`MapViewOfFile`**（Windows）将 ***NVMe SSD*** 上的文件直接映射进虚拟内存（“零拷贝”加载），无需 `malloc` + `read` 拷贝；**缺页中断**在首次访问时惰性加载每个 4 KB 页面，而 **`madvise(MADV_WILLNEED)`** 则提示操作系统异步预取页面。
* **`llama.cpp`、`ggml` 与 *GGUF*（v3）：** **`llama.cpp`** 是基于 **`ggml`** 张量库构建的 C/C++ 边缘推理运行时，支持 CPU *SIMD* 与 GPU 后端（NVIDIA ***CUDA***、Apple ***Metal***、***Vulkan*** 与 ***SYCL***）。***GGUF*（*GGML Universal File*, v3）**是其单文件二进制格式，存储文件头、模型元数据、分词器 *tokens* 与对齐的张量数据。
* **混合层卸载（`-ngl`、`-ot`）、`cudaMemcpyAsync`、Amdahl 定律与 *MoE*：** **`-ngl`（`--n-gpu-layers`）**告诉 `llama.cpp` 的调度器（`ggml_backend_sched`）将多少个 *Transformer* 层放在 GPU 上运行而将剩余层留在 CPU 上，并通过 **`cudaMemcpyAsync`** 经由 *PCIe* 传输中间激活值。**Amdahl 定律**指出整体加速比受限于未加速的最慢部分（CPU RAM 带宽）。***MoE*（*Mixture of Experts*）**模型每个 *token* 仅激活少量“专家”子网络；**`-ot`（张量覆盖）**可将稠密注意力保留在 GPU 上，同时从 CPU RAM 流式读取稀疏专家。
* **Apple Silicon *SoC*、*ANE*、统一内存架构（*UMA*）、`MTLBuffer` 与 `iogpu.wired_limit_mb`：** Apple ***SoC*（片上系统）**将 CPU、GPU 与 ***ANE*（Apple 神经网络引擎）**集成于同一封装内，共享单一的**统一内存架构（*UMA*）** *LPDDR5/5X* 内存池。由于 CPU 与 GPU 共享相同的物理地址（Apple ***Metal*** 框架中的 `MTLResourceStorageModeShared` **`MTLBuffer`**），两者间拷贝字节数为零。**联动内存（*Wired memory*）**是被锁定不可换出到磁盘的 RAM；macOS 通过 **`iogpu.wired_limit_mb`** 限制 GPU 联动内存上限。
* ***MLX*、惰性求值（*Lazy Evaluation*）、计算 *DAG*、*Kernel Fusion*、*JIT* 与缓冲区别名（*Buffer Aliasing*）：** ***MLX*** 是 Apple 面向 *UMA* 的数组框架。与即时执行不同，**惰性求值**将算子记录成一张**有向无环图（*DAG*）**，仅在调用 `mx.eval()`（或 `mx.async_eval()`）时才编译并运行。***Kernel fusion*** 通过 ***JIT*（即时编译）**将相邻算子（如 ***RoPE*** 位置编码、***RMSNorm*** 与 ***SwiGLU*** 激活）合并为单个 GPU 程序（***compute shader***），而 **缓冲区别名**则原地复用已死亡的中间缓冲区。
* **Metal `threadgroup` *SRAM*、`simdgroup`、*FlashAttention*、`qmv` / `qmm`：** 每个 Apple GPU 核心拥有高速片上 **`threadgroup` *SRAM***（$32\text{–}64\text{ KB}$），用于分块计算注意力（***FlashAttention***）。一个 **`simdgroup`** 是 32 个锁步执行的 GPU 线程组（类似于 *CUDA warp*），具备快速寄存器归约（`simd_sum()`）与矩阵指令（`simdgroup_multiply_accumulate`）。**`qmv`**（量化矩阵-向量乘）处理 $B=1$ *decode*，而 **`qmm`** 处理多 *token prefill*。
* ***WebGPU*、*WGSL*、*Dawn*/*Tint*、*wgpu*/*Naga* 与原生着色器 IR（*MSL*、*SPIR-V*、*DXIL*）：** ***WebGPU*** 是用于沙盒化 GPU 计算的浏览器 API。着色器使用 ***WGSL*（WebGPU 着色语言）**编写，由 ***Tint***（Chromium 的 ***Dawn*** 中）或 ***Naga***（Firefox 的 ***wgpu*** 中）校验，并编译为 ***MSL***（macOS）、***SPIR-V***（Linux/Android Vulkan）或 ***DXIL***（Windows）。
* ***Web Worker*、*WebAssembly*（`wasm32`、`SIMD128`）、*FSM*、`maxBufferSize` 与 *OPFS*：** ***Web Worker*** 在后台线程运行任务，避免冻结浏览器主 UI（***DOM***）。***WebAssembly*（`wasm32`）**通过 128 位 *SIMD*（`SIMD128`）运行编译后的 C/C++/Rust 代码，但使用 32 位指针，将堆上限限制在 4 GB（在浏览器 ***OOM*** 强杀标签页前的实际可用上限约为 ~2 GB）。***FSM*（有限状态机）**强制执行 JSON 等结构化输出。**`maxBufferSize`** 与 **`maxStorageBufferBindingSize`** 限制单个 `GPUBuffer` 的分配大小，需要从 ***OPFS*（源私有文件系统）**或 ***Cache API*** 分块流式加载权重。

---

## 1. 端侧 LLM 推理的物理规律

将自回归 LLM 推理从数据中心加速器（拥有 $3.35\text{–}8.0\text{ TB/s}$ *HBM3/3e* 与 $80\text{–}192\text{ GB}$ *VRAM* 的 H100/B200）迁移到消费级笔记本电脑、工作站与浏览器标签页上，会同时改变每一项硬件约束：

1. ***Decode* 依然严格受限于内存带宽：** 在 *batch size* $B = 1$（典型的单用户交互式边缘会话）下，生成一个 *token* 需要将全部量化模型权重 $M_{\text{weights}}$ 外加活跃 *KV Cache* $M_{\text{KV}}$ 从内存流式传输进计算单元：
   $$\text{TPOT}_{\text{ideal}} = \frac{M_{\text{weights}} + M_{\text{KV}}}{\text{BW}_{\text{effective}}}$$
   在消费级硬件上，内存带宽跨越两个数量级：
   * **宿主机 *DDR5-5600* 双通道 CPU：** 理论 $\sim 89.6\text{ GB/s}$（持续实测 $\sim 65\text{ GB/s}$）。一个 4-bit 8B 模型（$M_{\text{weights}} \approx 4.8\text{ GB}$）产出速率 $\le 13.5\text{ tok/s}$。
   * **Apple Silicon 统一内存（*LPDDR5/5X*）：** $100\text{–}120\text{ GB/s}$（M2/M3 基础版）、$400\text{ GB/s}$（M3 Max）、$546\text{ GB/s}$（M4 Max）、$800\text{ GB/s}$（M2 Ultra）。在 M4 Max（持续 $\sim 440\text{ GB/s}$）上，同一个 4.8 GB 模型可达到 $\sim 90\text{ tok/s}$。
   * **消费级独立 GPU（例如 RTX 4090 *GDDR6X*）：** $1{,}008\text{ GB/s}$ *VRAM*，但容量受限于 $24\text{ GB}$，且通过 ***PCIe 4.0 x16***（单向有效速率 $\sim 25\text{ GB/s}$）桥接至宿主机 RAM。
2. ***Prefill* 计算不对称性：** 笔记本 *iGPU* 与浏览器 *WebGPU* 缺乏可与服务器 GPU 匹敌的 *Tensor Core* 密度，导致长上下文 *prefill*（$4\text{K–}16\text{K}$ *tokens*）主导首 *Token* 时间（*TTFT*）。
3. **激进量化与零拷贝加载：** 由于边缘 RAM/*VRAM* 十分稀缺（$8\text{–}32\text{ GB}$ 且需与 OS 和浏览器共享），亚 5-bit 分块量化格式（`Q4_K_M`、`IQ4_XS`、*MLX* 4-bit）与内存映射（`mmap`）零拷贝加载成为必选项而非可选项。

---

## 2. `llama.cpp` 与 *GGUF* 二进制格式

`llama.cpp`（构建于 `ggml` 张量库之上）是经典的 C/C++ 边缘推理运行时，专为跨异构 CPU *SIMD*（`AVX2`、`AVX-512`、`AMX`、`ARM NEON`/`i8mm`/`SME`）与 GPU 后端（`CUDA`、`Metal`、`Vulkan`、`SYCL`）执行量化 *Transformers* 而设计。与将整个模型放入专用 *HBM* 的服务器 GPU 不同，消费级笔记本与浏览器要么必须在 CPU RAM 与独立 GPU *VRAM* 之间切分模型层，要么在 Apple Silicon 上共享单一统一内存池：

### 2.1 *GGUF* 二进制布局与零拷贝 `mmap()` 机制

早期格式（*GGML* v1–v3、PyTorch `.pt` *pickles*）存在未对齐偏移、架构元数据缺失或任意代码执行漏洞等问题。***GGUF*（*GGML Universal File*，当前为 v3）**强制采用专为 POSIX `mmap()` 与 Windows `MapViewOfFile` 设计的自包含、单文件、对齐感知二进制布局：

```text
+-----------------------------------------------------------------------+
| 1. Header (24 bytes)                                                  |
|    magic: "GGUF" (0x46554747) | version: uint32 (3)                   |
|    tensor_count: uint64       | metadata_kv_count: uint64             |
+-----------------------------------------------------------------------+
| 2. Metadata Key-Value Store (可变长度)                                 |
|    general.architecture ("llama"), general.alignment (默认: 32 B)      |
|    llama.context_length, llama.rope.freq_base, tokenizer.ggml.tokens  |
+-----------------------------------------------------------------------+
| 3. Tensor Info Array (tensor_count 个条目)                             |
|    name (string), n_dims (uint32), dims[n_dims] (uint64),             |
|    type (ggml_type 枚举: F16, Q4_K, IQ4_XS, ...), offset (uint64)      |
+-----------------------------------------------------------------------+
| 4. Alignment Padding (零字节填充至 general.alignment 的整数倍)           |
+-----------------------------------------------------------------------+
| 5. Contiguous Tensor Data Section (连续张量数据区)                      |
|    每个张量起始于 (data_base + offset)，按 alignment 对齐               |
|    (例如针对 AVX-256 为 32 字节 / 针对 AVX-512 缓存行为 64 字节)         |
+-----------------------------------------------------------------------+
```

**为何 `general.alignment` 对推理性能至关重要：**
* 当 `llama.cpp` 通过 `mmap(..., PROT_READ, MAP_SHARED, fd, 0)` 打开 `.gguf` 文件时，操作系统将文件的 *page-cache* 页面直接映射进虚拟内存，而无需将字节拷贝进堆缓冲区（`malloc` + `read`）。
* 确保每个张量的字节偏移至少按 `32` 字节对齐（或按 *AVX-512* 缓存行 64 字节对齐，或按页对齐直接 I/O 的 4096 字节对齐），可保证 *SIMD* 向量加载指令（`_mm256_load_si256` / `_mm512_load_si512` / `vld1q_u8`）绝不会跨越对齐边界或触发跨行拆分加载微架构惩罚。
* *Cold-start* 延迟从数秒的磁盘到 RAM 反序列化降至亚毫秒级虚拟映射；物理页面在首次遍历模型层时惰性缺页加载（或通过 `madvise(MADV_WILLNEED)` 异步预取）。

### 2.2 分块量化：传统格式 vs. *K-Quants* vs. *IQ-Quants*

每一种 `llama.cpp` 量化格式都将权重打包进固定大小的块中，以便在乘加指令（`vec_dot`）之前立即在寄存器内完成反量化。

#### 传统量化（`Q4_0`、`Q8_0`）
* **`Q4_0`：** 分组大小 $g = 32$ 个权重。存储 $1 \times \text{FP16}$ 缩放因子 $d$（$2\text{ B}$）+ $32$ 个有符号 4 位半字节（$16\text{ B}$）= 每 $32$ 个权重占 $18\text{ B}$ = **$4.50\text{ bits/weight (bpw)}$**。
* 重建公式：$w_i = d \cdot (q_i - 8)$，其中 $q_i \in \{0, \dots, 15\}$。由于缺乏非对称最小值偏移且在 32 个权重上共用较粗的动态范围，单个权重中的离群值就会压垮整个块的精度。

#### *K-Quants*（`Q4_K_M`、`Q5_K_M`、`Q6_K`）—— 超级块与双缩放因子
为消除离群值敏感性同时避免缩放开销爆炸，***K-quants*** 将权重组织为**包含 256 个权重的超级块（*super-blocks*）**，再细分为 **8 个各含 32 个权重的子块**（两级分层量化）：

* **`Q4_K` 块结构体（每 256 个权重占 144 字节 = 4.50 bpw）：**
  1. `d`（`ggml_fp16_t`，$2\text{ B}$）：子块缩放因子的超级块总缩放。
  2. `dmin`（`ggml_fp16_t`，$2\text{ B}$）：子块最小值的超级块总缩放。
  3. `scales[12]`（$12\text{ B} = 96\text{ bits}$）：位打包的 6 位量化缩放因子 $s_b \in [0, 63]$ 与 6 位量化最小值 $m_b \in [0, 63]$，覆盖全部 $8$ 个子块（$8 \times 6 + 8 \times 6 = 96\text{ bits}$ —— 零比特浪费！）。
  4. `qs[128]`（$128\text{ B}$）：256 个打包的 4 位无符号量化权重 $q_i \in [0, 15]$。
  * **精确反量化公式：** 对于子块 $b = \lfloor i / 32 \rfloor$ 内的权重 $i$：
    $$w_i = (d \cdot s_b) \cdot q_i - (d_{\min} \cdot m_b)$$
  * 注意其精妙之处：尽管占用**与 `Q4_0` 完全相同的 $4.50\text{ bpw}$** 内存，但 `Q4_K` 在每 32 个权重上实现了非对称 `[min, max]` 拟合，同时将 *FP16* 文件头摊销到 256 个权重上！

* **`Q5_K` 块结构体（每 256 个权重占 176 字节 = 5.50 bpw）：** 相同的文件头（`d`、`dmin`、`scales[12]`）外加 `qh[32]`（$32\text{ B}$，存放每个权重的第 5 个高位比特）以及 `qs[128]`（$128\text{ B}$）。
* **混合精度配方（`_S`、`_M`、`_L`）：** 如 `Q4_K_M` 这样的 *GGUF* 量化后缀并*不会*把每个张量都变成 `Q4_K`。相反，`llama-quantize` 会应用敏感度感知的混合精度：
  * **高敏感度张量**（`token_embd`、`output.weight`、关键层的 `attn_v`、首尾层以及半数中间层的 `ffn_down`）被提升至 **`Q6_K`**（$6.5625\text{ bpw}$，每 256 权重占 210 B）或 **`Q5_K`**。
  * **其余张量**（`attn_q`、`attn_k`、`ffn_gate`、`ffn_up`）保留 **`Q4_K`**。
  * 结果：**`Q4_K_M` 平均约为 $\sim 4.85\text{ bpw}$**，而在 7B–70B 模型上保持了与 *FP16* 几乎无法区分的困惑度；**`Q5_K_M` 平均约为 $\sim 5.68\text{ bpw}$**。

#### *IQ-Quants*（`IQ2_XXS`、`IQ3_S`、`IQ4_XS`、`IQ4_NL`）—— 晶格与重要性矩阵量化
在低于 4 bits per weight 时，标量均匀网格会急剧退化。***IQ-quants*** 结合了两项技术：
1. **重要性矩阵（`imatrix`）：** 事先通过 *FP16* 模型跑一遍简短的校准语料并记录每个输入通道 $j$ 的激活平方幅值 $I_j = \sum_t x_{t,j}^2$（从概念上讲，就是衡量在 `y = x @ W.T` 中 `x` 的哪些列承载了最大的信号能量）。量化过程最小化加权重建误差 $\sum_j I_j (W_{ij} - \hat{W}_{ij})^2$，从而重点保护显著的权重通道。
2. **非线性与向量晶格码本：**
   * **`IQ4_NL` / `IQ4_XS`（$\sim 4.25\text{ bpw}$）：** 用固定的 16 项非线性高斯最优查找表（`kvalues_iq4nl = [-127, -104, ..., 113]`）取代均匀 4 位整数，由 4 位半字节索引，以寄存器/共享内存中微不足道的 *LUT* 延迟换取更低的量化均方误差。
   * **`IQ2_XXS`（$\sim 2.06\text{ bpw}$） / `IQ3_XXS`（$\sim 3.06\text{ bpw}$）：** 使用**基于 E8 晶格灵感码本的向量量化**。每组 8 个权重被联合编码为一个索引，指向紧凑的预计算归一化 8D 向量网格，外加打包符号位与超级块 *FP16* 缩放因子——使 70B 模型（$\sim 19\text{ GB}$）能够装入单张 $24\text{ GB}$ 消费级 GPU！

| 格式 | 块 / 超级块大小 | 有效比特/权重 | 8B 模型大小 | 缩放结构 | 主要硬件目标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Q4_0` | 32 | $4.50\text{ bpw}$ | $\sim 4.5\text{ GB}$ | 1 个 *FP16* 缩放，对称 | 传统 CPU/GPU |
| `Q4_K_M` | 256 | $\sim 4.85\text{ bpw}$ | $\sim 4.9\text{ GB}$ | 2 个 *FP16* + 6-bit 子缩放/最小值（混入 `Q6_K`） | 通用 CPU/Metal/CUDA 默认首选 |
| `Q5_K_M` | 256 | $\sim 5.68\text{ bpw}$ | $\sim 5.7\text{ GB}$ | 2 个 *FP16* + 6-bit 子缩放/最小值 + 第 5 位 | 质量优先的边缘部署 |
| `IQ4_XS` | 256 | $\sim 4.25\text{ bpw}$ | $\sim 4.3\text{ GB}$ | 非线性 16 项 LUT + `imatrix` | 显存容量受限的 *VRAM* |
| `IQ2_XXS` | 256 | $\sim 2.06\text{ bpw}$ | $\sim 2.1\text{ GB}$ | 8D 向量网格 + 符号位 + `imatrix` | 极限压缩（24 GB 跑 70B） |

### 2.3 混合 CPU/GPU 层卸载（`-ngl`）

当模型超过独立 GPU *VRAM*（例如在 $24\text{ GB}$ RTX 4090 + $64\text{ GB}$ DDR5 宿主机 RAM 上运行 $40\text{ GB}$ 的 `Q4_K_M` 70B 模型）时，`llama.cpp` 的 `ggml_backend_sched` 通过 `--n-gpu-layers`（`-ngl`）将 *Transformer* 层 $[0, L-1]$ 切分：

* **计算图分区：** 层 $[0, K-1]$（或依据调度器分配的顶层）及其对应的 *KV Cache* 切片驻留在 GPU 后端（`CUDA`/`Vulkan`）；层 $[K, L-1]$、嵌入层或 `output` 头（若 *VRAM* 耗尽）则在 CPU 上执行（`ggml_backend_cpu`）。
* ***PCIe* 同步惩罚：** 每次前向传播都会在 CPU↔GPU 切分点跨越 *PCIe* 传输隐藏状态激活张量 $X \in \mathbb{R}^{B \times d_{\text{model}}}$（`cudaMemcpyAsync` + 流同步）。虽然在 $B=1$ 时 $X$ 本身极小（$8192 \times 2\text{ B} = 16\text{ KB}$，仅耗时 $\sim 5\text{–}15\ \mu\text{s}$），但**内存带宽瓶颈**在跨层间严格服从 Amdahl 定律！
* **带宽崩塌数学：** 考虑一个 40 GB 模型在 RTX 4090（$1{,}008\text{ GB/s}$）与 DDR5-5600 CPU（持续 $65\text{ GB/s}$）之间 50/50 切分：
  $$T_{\text{token}} = \frac{20\text{ GB}}{1{,}008\text{ GB/s}} + \frac{20\text{ GB}}{65\text{ GB/s}} \approx 19.8\text{ ms} + 307.7\text{ ms} = 327.5\text{ ms} \implies 3.05\text{ tok/s}$$
  相比全 GPU 执行（$25.2\text{ tok/s}$），**哪怕只将 50% 的权重卸载到 CPU，吞吐量也会暴跌 $\sim 88\%$**，因为 CPU *DRAM* 每字节速度比 *GDDR6X* 慢 $15\times$。因此，混合卸载是一种**容量求生机制**，而非线性加速手段。（注：像 Mixtral 或 DeepSeek 这样的 *MoE* 模型能从 `-ot` 张量覆盖卸载中获得非对称收益：将稠密注意力 + *KV* + 路由器固定在 GPU 上，而从 CPU RAM 流式读取稀疏激活的 *FFN* 专家矩阵）。

---

## 3. Apple Silicon 上的 *MLX*：统一内存与惰性 Metal 计算图

与被狭窄 *PCIe* 总线分隔的 x86 + 独立 GPU 系统不同，Apple Silicon *SoC*（M1–M4 系列）将 CPU 核心、GPU 核心与 Apple 神经网络引擎（*ANE*）物理集成在同一芯片/中介层上，连接至一个统一且硬件一致性的 ***LPDDR5/LPDDR5X* 内存池**。

### 3.1 统一内存架构（*UMA*）与零拷贝共享

在 Apple Silicon *UMA* 中，CPU 与 GPU 共享完全相同的物理 *DRAM* 地址：
* **分配原语：** 当 *MLX* 分配一个 `mlx::core::array` 时，其 Metal 后端调用 `MTLDevice::newBufferWithLength:options:MTLResourceStorageModeShared`。CPU 指针（`buffer.contents`）与 GPU 设备句柄指向**完全相同的物理内存页**。
* **零拷贝生命周期：** CPU 端分词、通过 `mmap`/磁盘加载权重、GPU 端写入 *KV Cache* 以及 CPU 端采样/*logits* 检查，**跨总线需要零字节 `memcpy`**。同步纯粹是一个执行屏障（`MTLCommandBuffer` 完成信号 / 栅栏），而非物理字节搬运。
* **macOS 联动内存上限（`iogpu.wired_limit_mb`）：** 由于 macOS 需与操作系统内核及其他应用共享 RAM，Metal 驱动会强制设定一个默认的 GPU 联动内存上限（通常约为物理 RAM 的 $\sim 66\%\text{–}75\%$，例如 $128\text{ GB}$ Mac Studio 上约为 $\sim 85\text{ GB}$）。超过该上限会导致 Metal 分配失败或引发换页震荡。生产级 Apple Silicon 部署会通过 `sudo sysctl iogpu.wired_limit_mb=...` 显式提高此上限，同时为 macOS 内核页表留出 $8\text{–}16\text{ GB}$ 余量。

### 3.2 惰性求值图与动态 *Kernel Fusion*

与为每个 Python 算子（`x + y`、`* scale`、`silu`）单独派发 GPU *kernel* 的 PyTorch 即时执行模式不同，*MLX* 采用**惰性求值（*lazy evaluation*）**（`mlx::core::eval`）：

```python
import mlx.core as mx

# 此时尚未在 Metal 上执行任何操作；MLX 仅记录一张计算 DAG：
q = mx.fast.rope(q_proj(x), dims=64, traditional=False, base=500000.0, scale=1.0, offset=pos)
k = mx.fast.rope(k_proj(x), dims=64, traditional=False, base=500000.0, scale=1.0, offset=pos)
scores = (q @ k.transpose(0, 1, 3, 2)) * scale  # 仍然是惰性 DAG 节点！
probs = mx.softmax(scores, axis=-1)

# 物化边界触发编译、算子融合与 Metal 命令编码：
mx.eval(probs)
```

**在 `mx.eval()` 处发生了什么：**
1. **拓扑图遍历与死代码消除：** 未被引用的中间分支被直接剪除。
2. **逐元素与广播 *Kernel Fusion*：** 相邻逐元素算子（例如残差相加 + *RMSNorm*，或 *SwiGLU* `silu(gate) * up`）通过 *MLX* 的 *JIT* Metal 代码生成器动态融合为单个 Metal 计算着色器，消除中间 *DRAM* 往返。
3. **缓冲区别名与生命周期复用：** 由于调度器能看到直至 `eval()` 边界的整张计算图，已死亡的中间 `MTLBuffer` 会被原地复用于下游激活值，无需归还给 Metal 分配器。
4. **异步流水线化：** 调用 `mx.async_eval(next_token)` 允许 CPU 在 GPU 执行第 $t+1$ 步 Metal 命令缓冲区的同时，并发准备第 $t+1$ 步的图并采样第 $t$ 个 *token*。

### 3.3 Metal 计算着色器与 `simdgroup` 量化 *Kernels*

在 Metal 后端内部，*MLX* 会派发针对 Apple GPU 微架构优化的自定义 `.metal` 计算 *kernels*：
* **`threadgroup` *SRAM*：** 每个 Apple GPU 核心暴露 $32\text{ KB}$（较新代际为 $64\text{ KB}$）高速 `threadgroup` 内存，用于分块存放 $Q, K, V$ 块（*FlashAttention* 风格的 `mx.fast.scaled_dot_product_attention`）。
* ***SIMD-Group* 矩阵数学：** 对于 *compute-bound prefill*，Metal 提供 `simdgroup_half8x8` / `simdgroup_float8x8` 原语（`simdgroup_multiply_accumulate`），类似于 *warp* 级的 *Tensor Core MMA* 指令。
* **用于 *Decode* 的融合量化矩阵-向量乘（`qmv`）：** 在 $B=1$ *decode* 期间，*MLX* 将 4 位权重打包存放在 `uint32_t` 字中（每 32 位字含 8 个权重），并配以按组（`group_size=64` 或 `128`）的 *FP16* 缩放因子与偏置。每个 Metal *threadgroup* 将激活向量的切片加载进 `threadgroup` 内存，直接从 *UMA LPDDR5* 合并读取 `uint32_t` 打包权重，通过位移/掩码提取半字节（`(w >> 4) & 0xF`），在 *FP16* 寄存器内反缩放，并用 `simd_sum()` 跨 32 线程 `simdgroup` 归约。这能跑满 Apple Silicon 原始 *LPDDR5* 带宽的 $>85\%$。

---

## 4. *WebGPU*：浏览器内沙盒化 GPU 推理

***WebGPU***（已随 Chromium、Safari 与 Firefox Nightly 发布）无需原生二进制文件即可在浏览器标签页内暴露现代计算着色器，驱动着 **WebLLM（MLC-LLM）**、**Transformers.js（ONNX Runtime Web）**与 **wllama** 等引擎。

### 4.1 浏览器执行栈

```text
[JS / Web Worker 线程]
   |-- 在 WebAssembly (WASM + SIMD128) 中完成分词与 JSON/语法 FSM
   |-- 调度前向传播 -> 调用 navigator.gpu API
   v
[浏览器 GPU 进程 (通过 Chromium Dawn / Firefox wgpu 进行沙盒化 IPC)]
   |-- 校验 WGSL 着色器，对缓冲区绑定执行边界检查 (Tint / Naga)
   |-- 编译 WGSL -> Metal MSL (macOS) / Vulkan SPIR-V (Linux/Android) / DXIL (Windows)
   v
[OS 图形驱动与物理 GPU]
```

在生产环境中必须运行于 ***Web Worker*** 内部：浏览器主 UI 线程上的同步 JS 循环或 *WASM* 分词会把 *DOM* 渲染冻死在 0 FPS。

### 4.2 *WGSL* 计算着色器与硬件限制

*WebGPU* 着色器使用 ***WGSL*（*WebGPU Shading Language*）**编写。与 *CUDA* 或 Metal 不同，*WGSL* 强制实施严格的内存安全（对缓冲区访问进行边界钳位），并暴露更为保守的硬件抽象：

```wgsl
struct Params { M: u32, K: u32, group_size: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f16>;
@group(0) @binding(2) var<storage, read> w_packed: array<u32>; // 8 个 4-bit 权重
@group(0) @binding(3) var<storage, read> scales: array<f16>;
@group(0) @binding(4) var<storage, read_write> out: array<f16>;

var<workgroup> smem_acc: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn q4_matvec(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    // 合并读取 u32 打包权重 -> 位解包 -> f16 FMA -> workgroup 树形归约
}
```

与 *CUDA*/Metal 相比，*WebGPU* 的关键架构限制包括：
1. **无直接 *Tensor Core* 内联指令：** 标准 *WGSL* 1.0 没有可移植的 `wmma`/`mma` 矩阵指令，将 *prefill MFU* 限制在向量 *ALU*/*FMA* 吞吐量（不过在受支持 GPU 上启用 `enable f16;` 可使寄存器容量与 *ALU* 吞吐翻倍，而 `enable subgroups;` 可启用 `subgroupAdd` 硬件归约而无需共享内存树形屏障）。
2. **硬性 `GPUBuffer` 与绑定大小上限：** `GPUAdapter.limits` 限制单个缓冲区分配：
   * `maxBufferSize`：规范默认最低为 **$256\text{ MB}$**；在 `requestDevice({ requiredLimits })` 中显式申请时，桌面适配器通常授予 **$1\text{–}4\text{ GB}$**。
   * `maxStorageBufferBindingSize`：默认为 **$128\text{ MB}$**（通常封顶在 $1\text{–}2\text{ GB}$）。如果模型的嵌入矩阵或拼接权重缓冲区超出此上限，运行时**必须跨多个 `GPUBuffer` 对象切分张量**，并将它们绑定到不同的 `@binding` 槽位，或执行多轮派发分块 *GEMM*。
   * `maxComputeWorkgroupStorageSize`：通常为 **$16\text{ KB–}32\text{ KB}$**，限制了 *FlashAttention* 的分块（*tile*）大小。
3. ***WASM* 4 GB 上限与标签页 *OOM*：** *WebAssembly*（`wasm32`）使用 32 位指针，给 JS/*WASM* 堆设下了 **$4\text{ GB}$** 的硬性架构上限（在 Chromium 的 V8/PartitionAlloc *OOM killer* 杀掉标签页前，实际可用上限约 **$\sim 2\text{ GB}$**）。因此，模型权重必须以小分块（$32\text{–}128\text{ MB}$ 分片）从 ***Cache API* / *OPFS*（源私有文件系统）**流式写入 `GPUBuffer`（通过 `device.queue.writeBuffer`），并立即从 JS/*WASM* 堆释放，以免 CPU RAM 镜像占满 GPU *VRAM*。
4. **着色器编译抖动：** 首次加载时通过 Tint/Naga 将几十条 *WGSL* 计算管线转换为 *SPIR-V*/*MSL*/*DXIL* 可能使启动卡顿 $1\text{–}5\text{ 秒}$，除非在模型下载期间异步预编译管线。

---

## 5. 架构对比：独立 *PCIe* vs. Apple *UMA* vs. *WebGPU*

```mermaid
flowchart TD
    subgraph PCIe["独立 GPU + CPU (llama.cpp 混合 -ngl)"]
        C1["宿主机 CPU + DDR5 RAM (65 GB/s)"] <-->|"PCIe Gen4 x16 (~25 GB/s 拷贝)"| G1["独立 GPU VRAM (1008 GB/s, 24 GB)"]
        C1 -->|"mmap .gguf (K-Quant/IQ)"| D1["NVMe SSD"]
        G1 --> K1["CUDA / Vulkan Kernels"]
    end

    subgraph UMA["Apple Silicon 统一内存 (MLX)"]
        U1["共享 LPDDR5X 池 (400-800 GB/s, 最高 192 GB)"]
        U1 <-->|"零拷贝 MTLBuffer"| CPU2["Apple CPU + AMX"]
        U1 <-->|"零拷贝 MTLBuffer"| GPU2["Metal GPU + simdgroup"]
        K2["惰性 DAG -> 融合 Metal 着色器"] --> GPU2
    end

    subgraph Web["浏览器沙盒标签页 (WebGPU / WebLLM)"]
        OPFS["OPFS / Cache API 分片"] -->|"分块流式加载 (<2 GB WASM 堆)"| WASM["Web Worker + WASM 分词器"]
        WASM -->|"WebGPU IPC (maxStorageBufferBindingSize)"| Tint["Dawn/Tint 或 wgpu/Naga 校验器"]
        Tint -->|"WGSL -> MSL / SPIR-V / DXIL"| GPUBuf["浏览器 GPUBuffer 池"]
    end
```

---

## 6. 执行时序：`llama.cpp` 混合卸载 vs. *MLX* 零拷贝 Metal

```mermaid
sequenceDiagram
    participant App as "客户端应用"
    participant CPU as "宿主机 CPU / WASM"
    participant Bus as "PCIe 总线 / 统一总线"
    participant GPU as "GPU 后端 (CUDA 或 Metal)"

    Note over App,GPU: 路径 A - llama.cpp 混合 CPU/GPU (-ngl 部分卸载)
    App->>CPU: "1. 分词 prompt 并启动层循环"
    CPU->>Bus: "2. H2D cudaMemcpyAsync(X_hidden, 16 KB)"
    Bus->>GPU: "3. 在 VRAM 中执行第 0..K-1 层 (1008 GB/s)"
    GPU->>Bus: "4. D2H cudaMemcpyAsync(X_mid) + 流同步"
    Bus->>CPU: "5. 在 DDR5 CPU 上执行第 K..L-1 层 (65 GB/s 瓶颈)"
    CPU->>App: "6. 在 CPU 上采样 logits (延迟由第 5 步主导)"

    Note over App,GPU: 路径 B - Apple Silicon MLX (零拷贝 UMA)
    App->>CPU: "1. 构建惰性计算 DAG (无 Metal 派发)"
    CPU->>CPU: "2. mx.eval() 融合算子 + 绑定共享 MTLBuffer"
    CPU->>GPU: "3. 提交 MTLCommandBuffer (总线拷贝 0 字节)"
    GPU->>GPU: "4. Metal qmv/qmm kernels 直接读取 LPDDR5X (546 GB/s)"
    GPU-->>CPU: "5. 栅栏完成 -> CPU 原地读取采样出的 token ID"
    CPU->>App: "6. 流式输出 token 同时 async_eval 准备第 t+1 步"
```

---

## 导航

* **上级：** [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md)
* **下一篇：** [02 — 云边协同架构 →](./02-hybrid-cloud-edge-architectures.md)
