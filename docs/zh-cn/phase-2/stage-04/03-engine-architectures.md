# 03 — Engine 架构解析：vLLM、SGLang、TensorRT-LLM 与 TGI

[上一篇：02 — 分页内存管理与 *PagedAttention*](./02-paged-memory-management-pagedattention.md) | [关卡 4 概览](./README.md) | [下一篇：04 — *Constrained Decoding* 与结构化输出](./04-constrained-decoding-structured-outputs.md)

---

仅凭高速 GPU 数学 *kernel* 并不能保证大语言模型服务器跑得快。由于 CPU 必须在每个 *token* 步之前解析网络请求、管理内存表并下发 GPU 任务，**一个 *serving engine* 如何组织其 CPU 控制面（*control plane*）**，往往决定了真实场景下的 *throughput* 与延迟上限。

## 核心概念与基础术语

本模块中使用的所有运行时、系统与 *serving engine* 术语均按依赖顺序定义如下：

* **CPU 控制面（Control Plane）vs. GPU 热路径（Hot Path）：** **CPU 控制面**负责 HTTP 网络通信、*tokenization*、调度决策与 *kernel* 启动；**GPU 热路径**指在 GPU 上执行的矩阵与注意力 *kernel* 流水线。
* **CUDA Kernels 与基础库（`FlashAttention`、`FlashInfer`、`Triton`、`CUTLASS`、`cuBLASLt`、`Marlin`、`EETQ`、`ContextFMHA`、`XQA`、`SASS`）：** **CUDA *kernels*** 是并行 GPU 函数。`FlashAttention`、`FlashInfer` 和 `ContextFMHA` 是融合注意力 *kernel*；`Triton` 将类 Python 的 *kernel* 代码编译为 GPU 指令；`CUTLASS` 与 `cuBLASLt` 是 NVIDIA 矩阵计算库；`Marlin` 与 `EETQ` 是量化权重 *kernel*；**`XQA`** 是 NVIDIA 用 **`SASS`**（原始 GPU 机器汇编）编写的 *warp* 特化 *decode* 注意力 *kernel*。
* **量化与权重格式（`Safetensors`、`mmap`、`FP8`、`INT4-AWQ`、`W4A8`）：** **`Safetensors`** 是一种安全的二进制权重格式，常通过 **`mmap`**（内存映射文件，将磁盘文件直接映射到虚拟内存）加载。**`FP8`**、**`INT4-AWQ`** 与 **`W4A8`** 将权重/激活值压缩至 8 位或 4 位数值以减少 HBM 传输量。
* **多 GPU 并行（`TP`、`PP`、`NCCL`、`MPI`、`torch.distributed`）：** **TP**（*Tensor Parallelism*，张量并行）将每层的矩阵切分到多张 GPU 上；**PP**（*Pipeline Parallelism*，流水线并行）将不同层放置在不同的 GPU 上。**`NCCL`**（*NVIDIA Collective Communications Library*，例如 `AllReduce`）、**`MPI`** 与 **`torch.distributed`** 负责在多卡间同步张量。
* **Python GIL、`asyncio`、HTTP/JSON 与 SSE：** **GIL**（*Global Interpreter Lock*，全局解释器锁）是 Python 的互斥锁，同一时刻只允许一个线程执行 Python 字节码。**`asyncio`** 是 Python 的协作式事件循环。**SSE**（*Server-Sent Events*）通过长连接 HTTP 增量流式返回生成的 *token*。
* **Tokenization、Detokenization 与 UTF-8 增量（Delta）：** ***Tokenization*** 将提示词文本转换为整数 *token* ID；***detokenization*** 将输出 *token* ID 还原为增量的 **UTF-8** 文本块。
* **编译模型（Eager、JIT、`torch.compile`、CUDA Graphs、AoT）：** **Eager** 模式逐个执行 PyTorch 算子；**JIT**（*Just-in-Time*，即时编译，如 `torch.compile`）在运行时动态融合算子；**CUDA Graphs** 记录一组固定的 GPU *kernel* 启动序列，使 CPU 只需一次调用即可重放。**AoT**（*Ahead-of-Time*，提前编译）在服务启动前将整个模型编译并自动调优为一个静态二进制执行计划（`.engine`）。
* **IPC、ZeroMQ（`ZMQ`）、gRPC（`tonic`/`grpcio`）与 UDS：** **IPC**（*Inter-Process Communication*，进程间通信）借助 **ZeroMQ（`ZMQ`）** 消息套接字、共享内存或基于 **UDS**（*Unix Domain Sockets*，高速本地操作系统管道）的 **gRPC**（二进制远程过程调用协议）在操作系统进程之间交换数据。
* **Rust、`tokio` 与 `axum`：** **Rust** 是一门无 GIL 的编译型系统语言；**`tokio`** 是其异步运行时，**`axum`** 是其 HTTP Web 框架。
* **Automatic Prefix Caching（APC）vs. RadixAttention（Radix Tree、LPM、LRU）：** **APC** 通过对固定大小块的内容做哈希来缓存 *KV* 块。***RadixAttention*** 将所有活跃与历史 *KV* 槽位存放在 **Radix Tree**（压缩前缀树）中以实现 *token* 级复用，配合 **LPM**（*Longest-Prefix-Match*，最长前缀匹配）调度以及对未引用叶节点（`lock_ref == 0`）的 **LRU**（*Least-Recently-Used*，最近最少使用）淘汰。
* **Overlap Scheduling 与 `FutureIndices`：** ***Overlap scheduling***（重叠调度）在 GPU 执行第 $t$ 步的同时在 CPU 上准备第 $t+1$ 步的 *batch*，借助 **`FutureIndices`**（设备侧 GPU 内存占位符），使第 $t+1$ 步无需等待 CPU-GPU 同步（`cudaStreamSynchronize`）即可入队启动。
* **Inflight Batching、DSL 与 Constrained Decoding（`XGrammar`、`Outlines`、`llguidance`、Jump-Forward）：** ***Inflight Batching*** 是 TensorRT-LLM 对 *continuous batching* 的称呼。**DSL**（*Domain-Specific Language*，领域特定语言）是用于编排多步 LLM 工作流的嵌入式编程接口。***Constrained decoding*** 引擎（`XGrammar`、`Outlines`、`llguidance`）对采样 *token* 施加文法约束，而 ***Jump-Forward Decoding*** 则直接快进确定性的 *schema* 模板字符。

---

## 1. 为何控制面架构决定了 GPU 效率

一个常见误区是认为 LLM *serving* 速度完全由 GPU *CUDA kernel*（*FlashAttention*、*FP8 GEMM*）决定。实际上，当运行中小规模模型（例如在 H100 上跑 8B）或高张量并行配置（例如在 TP=8 上跑 70B）时，**CPU 控制面往往会成为主要瓶颈**。

以 FP8 精度下的 Llama-3-8B 运行在 H100 SXM（$3.35\text{ TB/s}$ HBM3）上为例：
* 权重体积 $\approx 8\text{ GB}$。
* 低批大小下理想的 *memory-bandwidth-bound decode* 单步耗时：
  $$T_{\text{GPU\_step}} \approx \frac{8\text{ GB}}{3.35\text{ TB/s}} \approx 2.4\text{ ms}$$
* 如果 CPU 每步在 Python 全局解释器锁（GIL）、JSON/HTTP 序列化、*tokenizer*/*detokenizer* 调用、调度器队列扫描以及 PyTorch *kernel* 派发开销（每次 `forward pass` 数百个 `nn.Module` 算子都会分别触发一次 CPU 到 GPU 的 `cudaLaunchKernel` 驱动调用）上耗费 $1.2\text{ ms}$，**GPU 在步与步之间就会有 33% 的时间处于闲置状态**！

生产级 *serving engine* 在三个根本维度上拉开了差距：**如何将 CPU 控制面与 GPU 热路径隔离**、**如何管理 *KV* 显存**，以及**采用提前编译（*AoT*）还是即时编译（*JIT*）执行图**。

---

## 2. vLLM 架构（V0 vs. V1 多进程引擎）

### 2.1 经典 vLLM V0 执行循环

vLLM V0 通过五个模块化抽象确立了基于 *PagedAttention* 的 *serving* 蓝图：

1. **`AsyncLLMEngine`（入口与事件循环）：** 将 `LLMEngine` 封装在 FastAPI / OpenAI 兼容服务器背后的异步 `asyncio` 循环中。接收 HTTP 请求、对提示词进行 *tokenize*、将 `SequenceGroup` 对象推入引擎，并通过 `asyncio.Queue` 将 *detokenize* 后的文本增量流式返回。
2. **`Scheduler`：** 在 `waiting`、`running` 和 `swapped` 双向队列上执行逐迭代的 *continuous batching* 循环（详见[模块 01](./01-dynamic-scheduling-continuous-batching.md)），输出 `SchedulerOutputs`（包含需要 *prefill*/*decode* 的序列、需要 *CoW* 拷贝的块以及需要 *swap* 的块）。
3. **`BlockSpaceManager`（v1/v2）：** 持有逻辑到物理的 `BlockTable` 映射、`FreeBlockQueue`、`ref_count` 追踪以及可选的基于块哈希的 *Automatic Prefix Caching*（*APC*）。向调度器返回物理块 ID 与 *CoW* 拷贝对。
4. **`Executor`（`GPUExecutor` / `MultiprocessingGPUExecutor` / `RayGPUExecutor`）：** 将 `ExecuteModelRequest` 元数据从驱动进程广播至所有张量并行 / 流水线并行工作进程。
5. **`Worker` 与 `ModelRunner`：** 每个 GPU *rank* 运行一个包含 `ModelRunner` 的 `Worker`。在每一步中，`ModelRunner` 负责：
   * 将调度器元数据转换为 GPU 张量（`input_ids`、`positions`、`slot_mapping`、`block_tables`、`seq_lens`、`AttentionMetadata`）。
   * 执行 *forward pass*（对于纯 *decode batch*，重放已捕获的 **CUDA Graphs**——针对每种批大小预先录下约 300+ 次 GPU *kernel* 启动的完整序列，使 CPU 只需一次调用即可重放，实现零 Python/CUDA 派发开销；对于 *prefill*，则使用 eager PyTorch + FlashAttention/FlashInfer）。
   * 运行 `Sampler`（*logits* $\to$ 惩罚项 $\to$ *temperature*/top-$k$/top-$p$ $\to$ *token* ID）并将采样得到的 *token* 返回给驱动进程。

**V0 在大规模负载下暴露的瓶颈：**
* **共享事件循环与 GIL 争用：** HTTP 解析、*detokenization* 与 `LLMEngine.step()` 在同一个 Python 进程内竞争资源，高并发流打到 API 时会引发明显抖动。
* **冗余的每步元数据重建：** 每一次迭代，CPU 都要从头重新构造完整的 `AttentionMetadata` 与 `block_tables` 数组并跨工作进程序列化，在 CPU 上消耗 $1\text{–}3\text{ ms}$/步。
* **分离的 *Prefill*/*Decode* 代码路径：** 早期 V0 将 *prefill* 与 *decode* 分开调度，混合负载下会产生计算空隙。

### 2.2 vLLM V1 多进程引擎重构

vLLM V1 对架构进行了彻底重构，以最小化 CPU 开销并将 I/O 与 GPU 调度隔离开来：

* **基于 ZeroMQ（`ZMQ`）的严格进程隔离：**
  * **`APIServer` 进程：** 无状态前端，负责 HTTP/OpenAI 协议解析、**高性能 Rust 后端 *tokenization*/*detokenization*** 以及 SSE 流式输出。通过 ZMQ IPC 套接字异步通信。
  * **`EngineCore` 进程：** 专用的紧凑循环 CPU 进程，持有**统一调度器（Unified Scheduler）**（通过分块 *token* 预算统一处理 *prefill* 与 *decode*）和 ***KV Cache* 管理器**（支持前缀缓存的块表）。
  * **`Worker` 进程（每张 GPU 一个）：** 通过 ZMQ/共享内存监听 `EngineCore` 并驱动 `ModelRunner`。
* **持久化输入 *Batch* 状态（仅增量更新 / Delta-Only）：** `Worker` 不再每步重建完整的 *batch* 张量（`input_ids`、`block_tables`），而是在 CPU/*pinned memory* 中维护持久化的 `InputBatch` 缓冲区，每步**仅应用增量差异**（新增/移除的请求以及新追加的块 ID）。
* **分段 `torch.compile` + CUDA Graphs：** 利用 `torch.compile` 融合逐元素算子（RMSNorm、RoPE、SiLU*Mul），同时将注意力层剥离为自定义 CUDA *kernel*（`FlashAttention-3` / `FlashInfer`），针对不同批大小与 *token* 数量捕获分段 CUDA Graphs。
* **异步调度重叠：** 将第 $t+1$ 步的 CPU 调度与第 $t$ 步的 GPU 前向执行重叠，消除步间 GPU 气泡。

---

## 3. SGLang 架构

**SGLang**（Structured Generation Language）从底层即围绕 ***KV* 前缀复用**、**零开销 CPU 调度**以及**深度集成的结构化输出执行**进行设计。

### 3.1 组件流水线
1. **前端 *DSL* 与 HTTP 服务器（`TokenizerManager`）：** 处理 HTTP/OpenAI 请求或编译后的 SGLang *DSL* 程序，执行异步 *tokenization*/*detokenization*，并通过 ZMQ 与后端通信。
2. **后端 `Scheduler`（单进程事件循环）：** 持有三个紧密耦合的组件：
   * **`RadixCache`：** 将 *token* 序列映射到 *KV* 槽位的前缀树。
   * ***Continuous Batching* 与 *Chunked Prefill* 调度器：** 采用最长前缀匹配（*LPM*）调度顺序（优先接纳在 Radix 树中命中缓存前缀最长的等待请求，在淘汰发生前最大化缓存命中率）。
   * ***Constrained Decoding* 引擎：** 集成支持 ***Jump-Forward Decoding*** 的 XGrammar / Outlines / `llguidance` 有限状态机。
3. **`TpModelWorker` / `ModelRunner`：** 通过 **FlashInfer** / Triton / 自定义 CUDA *kernel* + CUDA Graphs 执行模型各层，使用 `ReqToTokenPool`（映射请求索引 $\to$ *token* *KV* 索引）和 `TokenToKVPool`（页大小 $B=1$ 或 $B=16/64$ 的分页 *KV* 存储）。

### 3.2 *RadixAttention*（动态 Radix 树 *KV Cache*）
不同于 vLLM V0 固定块哈希表（仅能匹配 `block_size` = 16 个 *token* 的整数倍），***RadixAttention*** 将所有缓存的 *KV* 状态（包括活跃请求与已完成的历史请求！）统一管理在一棵 **Radix Tree（压缩前缀树）**中：
* **边（Edges）：** 变长的 *token* ID 序列，直接映射到物理 *KV Cache* 槽位切片。
* **自动多模式复用：** 无需用户显式标注，即可自动覆盖多轮对话历史、少样本示例共享、思维树（*Tree-of-Thoughts*）分支以及多智能体子调用分叉。
* **LRU 叶节点淘汰：** 已完成请求的路径在 `lock_ref = 0` 的状态下保留在 Radix 树中直至需要显存；当空闲 *KV* 空间不足时，叶节点按最近最少使用（LRU）顺序被淘汰（仅限于 `lock_ref == 0`）。

### 3.3 零开销 CPU 调度器（重叠调度 / *Overlap Scheduling*）
在传统引擎中，CPU 的执行链路为：`Schedule(t) -> Launch GPU(t) -> Wait/Sync -> Sample(t) -> Schedule(t+1)`。通常 Python 必须把采样出的 *token* 读回主机端（例如 `next_token.item()`，这会触发隐式的 `cudaStreamSynchronize` 屏障），才能获知 *token* ID 与 `<EOS>` 状态并构建第 $t+1$ 步——导致 GPU 工作时 CPU 在干等，随后 CPU 调度时 GPU 又在干等。

SGLang 的 **Zero-Overhead Scheduler** 在独立 CPU 线程/流上运行**单步前瞻流水线（*one-step lookahead pipeline*）**：
1. 当 GPU 在 `compute` CUDA 流上执行第 $t$ 步 *forward pass* 时，CPU 立即为第 $t+1$ 步构建 *batch* 元数据——**乐观假设第 $t$ 步没有任何运行中的请求命中 EOS**！
2. 由于 *token* $y_t$ 尚未采样完成，第 $t+1$ 步的 `input_ids` 引用的是**设备端占位符索引（`FutureIndices`）**，指向第 $t$ 步采样器正在写入输出 *token* 的 GPU 显存地址。
3. 一个极轻量的 GPU *kernel* 在设备端完成 `FutureIndices -> input_ids` 的解析，全程无需任何 CPU 同步屏障（`cudaStreamSynchronize`），第 $t+1$ 步的 *kernel* 甚至**在第 $t$ 步 GPU 尚未算完时就已入队到 CUDA 流中**！
4. 一个步长之后，当第 $t$ 步的采样 *token* 异步传回 CPU 时，若某条请求确实命中了 `<EOS>`，调度器只需丢弃它多算的那 1 个 *token* 的第 $t+1$ 步结果，并在第 $t+2$ 步释放其 *KV* 槽位即可。

**效果：** 暴露在关键路径上的 CPU 调度开销从每步 $\sim 1\text{–}3\text{ ms}$ 降至**实质上的 $0\text{ ms}$**，在高速模型（8B–32B）以及 *speculative*/*constrained* 循环上带来显著加速。

### 3.4 前端 *DSL*
SGLang 提供了嵌入式 Python *DSL*（`@sgl.function`、`sgl.gen()`、`sgl.select()`、`sgl.fork()`、`sgl.join()`）：
* 将复杂的多轮 LLM 工作流（例如 *Chain-of-Thought* + JSON 提取 + 并行验证分支）编译为一个**异步数据流图**。
* 无需手动编排 HTTP 请求，即可自动利用 `RadixCache` 中的 **`fork`/`join` *KV* 前缀共享**以及独立 `fork()` 分支间的 **批处理并行性（*batch parallelism*）**。

---

## 4. TensorRT-LLM 架构

**TensorRT-LLM**（NVIDIA）代表了**提前编译（*AoT*）C++ 运行时**范式，以牺牲部分 Python 灵活性为代价换取极致的裸金属芯片效率。它不在服务期动态解释 PyTorch `nn.Module` 层，而是在服务器启动前将整张模型图编译为针对特定硬件调优的静态 C++ 执行计划。

### 4.1 提前编译（*AoT*）图编译（`trtllm-build`）
不同于启动时直接加载 HuggingFace Safetensors 并动态运行 PyTorch/CUDA Graph 模块的 vLLM/SGLang，经典的 TensorRT-LLM 采用“先构建、再服务”的两阶段工作流：
1. **模型定义与权重转换：** 使用 TensorRT-LLM 的声明式 Python 图 API（`tensorrt_llm.models`，构建 `INetworkDefinition` 符号计算图）定义模型，并将权重转换/量化（FP8、INT4-AWQ、W4A8）为 TensorRT-LLM *checkpoint*。
2. **编译器优化与 `.engine` 序列化（`trtllm-build`）：** TensorRT 构建器会执行以下操作：
   * **激进的图级模式融合：** 将 `QKV` 投影融合为单个宽 GEMM，将 `RoPE + Quantize + KV Cache Write` 融合为单个 *kernel*，将 `NCCL AllReduce + Residual Add + RMSNorm` 融合在一起（降低 NCCL 延迟与 HBM 往返次数），并将注意力层替换为定制的 **XQA / FMHA 插件**。
   * **硬件特定 *Kernel* 自动调优：** 在目标 GPU SKU（如 H100 `sm_90`）上针对预期的 `(M, N, K)` 形状基准测试数百种 CUTLASS/cuBLASLt GEMM *tile* 配置，并静态分配共享暂存工作区缓冲区。
   * **输出：** 生成序列化的二进制 **TensorRT Engine Plan（`.engine`）**，绑定到特定的 GPU 架构、TP/PP *rank* 数量、`max_batch_size` 与 `max_num_tokens`。

*（注：较新的 TensorRT-LLM 版本也在 *AoT* `.engine` 流水线之外引入了 PyTorch 后端运行时路径，以降低快速模型迭代时的构建摩擦，同时保留定制的 TRT-LLM C++ *kernel* 与 *Inflight Batching*。）*

### 4.2 C++ *Inflight Batching* 运行时（`Executor`）
在服务阶段，`.engine` 计划由一个**纯 C++ 多线程运行时**（`tensorrt_llm::executor::Executor` / `TrtGptModelInflightBatching`）加载，整个调度与 *forward pass* 循环中**不存在任何 Python 解释器或 GIL**：
* **`BatchManager`（C++）：** 实现 *continuous batching*（即“Inflight Batching”）、分块上下文（*chunked prefill*）、面向流水线并行的 *micro-batching* 以及 *KV Cache* 块复用（带分页块与 Radix/哈希前缀复用的 `KvCacheManager`）。
* **零拷贝 C++ *Kernel* 执行：** 直接将 TensorRT 执行上下文（`IExecutionContext::enqueueV3`）入队到 CUDA 流中，通过 C++ MPI/NCCL 线程编排多 GPU TP/PP。
* **定制注意力 *Kernels*：** 使用 **ContextFMHA**（针对 *prefill* 的融合多头注意力）和 **XQA**（使用 SASS/CUDA 编写的极度优化的分页 GQA/MQA *warp* 特化 *decode kernel*）。

---

## 5. TGI（Text Generation Inference）架构

**TGI**（Hugging Face）开创了 **Rust 控制面 + Python GPU 分片（*Shard*）混合架构**——在 HTTP/网络边界结合 Rust 的无锁高并发能力，同时在模型侧保留 PyTorch 迅速跟进新模型生态的优势。

### 5.1 三层进程架构
1. **`router`（Rust / `axum` / `tokio`）：**
   * 暴露兼容 OpenAI 的 HTTP/SSE 入口。
   * 通过 HuggingFace `tokenizers` 执行**原生 Rust *tokenization* 与流式 *detokenization***（在字符串解码以及通过 Rust 版 `outlines-core` 进行正则/JSON 校验期间完全绕开 Python GIL）。
   * 在 Rust 中运行 ***Continuous Batching* 队列与调度器**（`Queue` 追踪等待请求、*token* 预算与活跃 *batch* 状态）。
2. **基于 Unix Domain Sockets 的 gRPC（`tonic` $\leftrightarrow$ `grpcio`）：**
   * Rust 路由器不每步发送完整请求历史，而是通过本地 UDS gRPC 向 Python 后端发送轻量的 ***batch* 状态增量（*deltas*）**：
     * `Prefill(new_batch)` — 为新请求初始化 *KV* 槽位并执行 *prefill* + 首个 *token*。
     * `Decode(cached_batch_ids)` — 将所有活跃缓存 *batch* 推进 1 个 *token*。
     * `FilterBatch(keep_request_ids)` — 丢弃已完成请求并释放其 *KV* 块。
     * `ClearCache` — 重置时清空状态。
3. **`text-generation-server`（Python 模型分片，每张 GPU 1 个进程）：**
   * 通过 `safetensors`（`mmap`）加载 HuggingFace 权重，并利用 `torch.distributed` / NCCL 切分至多卡。
   * 执行 FlashAttention-2 / PagedAttention / Marlin / EETQ *kernel*，在 Python 分片进程内部本地维护 GPU *KV Cache* 块表，采样下一个 *token* ID，并将 `(token_id, logprob, stop_reason)` 通过 gRPC 流式回传给 Rust 路由器。

**架构权衡：** 将 HTTP、*tokenization* 与 *batch* 排队卸载到 Rust 使 TGI 在高连接并发（10,000+ SSE 客户端）下极具韧性。然而，除非实现了重叠调度，否则在 Rust（`router`）与 Python（`model_shard`）之间每步维护一次同步的 **gRPC 往返边界**，会为每个 *decode* 迭代增加约 $\sim 0.3\text{–}1.0\text{ ms}$ 的 IPC 与 Python 分片派发开销。

---

## 6. 四大引擎架构横向对比

### 6.1 结构化流水线对比图

```mermaid
flowchart TD
    subgraph VLLM["vLLM V1 (Python + ZMQ 多进程)"]
        V_API["APIServer 进程\n(HTTP + 高速 Tokenizer)"] -->|"ZMQ IPC"| V_Core["EngineCore 进程\n(统一调度器 + KV 管理器)"]
        V_Core -->|"ZMQ 增量更新"| V_Work["Worker 进程\n(torch.compile + CUDA Graphs)"]
    end

    subgraph SGL["SGLang (Python + 重叠调度 + Radix)"]
        S_API["TokenizerManager / DSL\n(HTTP + 异步 Detok)"] -->|"ZMQ IPC"| S_Sched["Scheduler 进程\n(RadixCache + 零开销重叠调度)"]
        S_Sched -->|"FutureIndices 流"| S_Work["TpModelWorker\n(FlashInfer + CUDA Graphs)"]
    end

    subgraph TRT["TensorRT-LLM (AoT C++ 运行时)"]
        T_Build["AoT 构建: trtllm-build\n(图融合 + .engine 计划)"] -.->|"启动时加载"| T_Exec
        T_API["C++ / Triton 前端\n(HTTP/gRPC + Tokenizer)"] --> T_Exec["C++ Executor 运行时\n(BatchManager + KvCacheManager)"]
        T_Exec -->|"零 GIL C++ enqueueV3"| T_GPU["TensorRT Engine + XQA\n(融合 NCCL + FP8/FP4 Kernels)"]
    end

    subgraph TGI["Hugging Face TGI (Rust + Python 混合)"]
        H_Router["Rust Router (tokio/axum)\n(HTTP + Rust Tokenizers + 队列)"] -->|"UDS gRPC (Prefill/Decode 增量)"| H_Shard["Python Model Shards\n(PyTorch + FlashAttn/PagedAttn)"]
    end
```

### 6.2 HTTP 请求端到端执行时序图

```mermaid
sequenceDiagram
    autonumber
    participant Client as HTTP 客户端
    participant Front as 前端 / API Server
    participant Tok as Tokenizer
    participant Sched as 调度器 + KV 管理器
    participant GPU as GPU 模型 Worker

    Client->>Front: POST /v1/chat/completions (prompt, schema)
    Front->>Tok: 将提示词字符串编码为 token_ids
    Tok-->>Front: prompt_ids [L_in]
    Front->>Sched: 提交请求 (IPC / 队列)
    Sched->>Sched: 匹配 Prefix Cache 并分配物理 KV 块
    Sched->>GPU: Step t 派发 (Ragged Prefill Batch + Block Tables)
    GPU-->>Sched: 采样出的 token y_1 (异步 Future / IPC 返回)
    Note right of Sched: 支持重叠调度的引擎在读取 y_1 前已启动 Step t+1
    Sched-->>Front: 流式返回 token_id y_1
    Front->>Tok: 增量 Detokenize y_1 -> UTF-8 delta
    Tok-->>Client: SSE delta 内容分片

    loop Decode 步 t+1 .. EOS
        Sched->>GPU: Step t+k 派发 (1 个 decode token + Block Tables)
        GPU-->>Sched: 采样出的 token y_k
        Sched-->>Front: 流式返回 y_k (或发出 EOS 信号并释放 KV 块)
        Front-->>Client: SSE delta / [DONE]
    end
```

### 6.3 综合工程权衡矩阵

| 维度 | **vLLM (V1)** | **SGLang** | **TensorRT-LLM** | **TGI** |
| :--- | :--- | :--- | :--- | :--- |
| **编译模型** | JIT：`torch.compile`（分段）+ CUDA Graphs | JIT：Torch + FlashInfer/Triton + CUDA Graphs | **AoT：** `trtllm-build` 编译静态 `.engine` 计划 *（PyTorch 后端也在演进中）* | JIT / Eager PyTorch + CUDA Graphs + FlashAttn/Marlin |
| **热路径语言** | Python（`EngineCore` + `Worker`）+ C++/CUDA *kernels* | Python（重叠调度器）+ C++/CUDA/Triton | **纯 C++ 运行时**（`Executor`）+ CUDA/SASS | **Rust**（`router`）+ gRPC + **Python**（`model_shard`） |
| **CPU 调度器开销** | V1 中极低（隔离的 `EngineCore` + 持久化增量 *batch*） | **近乎零暴露开销**（单步异步重叠调度器） | **极小**（原生多线程 C++，零 GIL） | 低—中（高速 Rust 路由器，但存在每步 UDS gRPC 跳转） |
| ***KV* 前缀复用** | 基于块哈希的 *APC*（`block_size` 粒度，如 16） | ***RadixAttention***（*token* 级压缩 Radix 树 + LPM） | 分页 *KV* 块复用（C++ `KvCacheManager` 中的哈希复用） | 块级前缀缓存（较新版本中支持） |
| **启动 / 部署耗时** | 快（数秒—数分钟；直接加载 Safetensors） | 快（数秒—数分钟；直接加载 Safetensors） | **慢**（需数分钟—数小时按 GPU/TP 编译并自动调优 `.engine`） | 快（数秒—数分钟，通过 `mmap` 加载 Safetensors） |
| ***Constrained Decoding*** | 可插拔（XGrammar、Outlines、Guidance） | **一等公民集成**（XGrammar/Outlines + *Jump-Forward* + *DSL*） | 原生 XGrammar / `llguidance` C++ 集成 | Rust 路由器内置原生 `outlines-core` |
| **最适生产场景** | 最广泛的模型/硬件支持（AMD/TPU/CUDA）、LoRA、通用 *serving* | 智能体工作流、多轮前缀复用、结构化 JSON、高 RPS 中小模型 | 在固定 NVIDIA SKU（H100/B200）与稳定模型配置下追求极限原始 *throughput*/延迟 | 与 Hugging Face Hub 深度集成的高并发 HTTP/SSE 接入 |

---

## 导航

* **上一篇：** [02 — 分页内存管理与 *PagedAttention*](./02-paged-memory-management-pagedattention.md)
* [关卡 4 概览](./README.md)
* **下一篇：** [04 — *Constrained Decoding* 与结构化输出](./04-constrained-decoding-structured-outputs.md)
