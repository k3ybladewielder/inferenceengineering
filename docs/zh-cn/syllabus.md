# 大语言模型推理工程 — 完整教学大纲

[返回课程概览](./README.md) | [24 周执行计划](./schedule.md)

本教学大纲将 LLM 推理工程的 **12 个理论与技术关卡**与 **12 个实战作品集项目**统一组织起来，使每一个理论模块都能直接驱动对应系统的构建与 *benchmark* 验证。

整个课程分为 **4 个宏观阶段**，从 *bare metal*（硬件架构与 GPU *kernel*）一路延伸至边缘部署与生产级 *unit economics*。

---

## 第一阶段：硬件基础、芯片物理与模型解剖

*核心目标：理解 GPU 计算背后的物理规律、显存与算力瓶颈，以及现代 Transformer 模型的数学原理。*

### 关卡 1：系统基础

* **技术专题：** 面向推理的 C/C++ 或 Rust、Python 性能剖析（`py-spy`、`cProfile`）、Linux 底层机制（内存管理、I/O）、内存层级（L1/L2、RAM、NVMe）以及 CPU vs. GPU vs. NPU 执行模型。
  * *内存层级与总线（Memory Hierarchy & Buses）：* 寄存器、L1/L2/L3 缓存、DDR5 RAM、*PCIe Gen4/Gen5* 带宽、NVMe 与访问延迟 vs. *throughput*。
  * *硬件执行模型（Hardware Execution Models）：* *MIMD*/*SIMD* 架构（CPU）、*SIMT*/大规模并行（GPU）以及 *Systolic Arrays* 与专用数据流（NPU）。
  * *面向 I/O 与内存的 Linux 内部机制（Linux Internals）：* 虚拟内存、*Page Cache*、`mmap`（内存映射文件）、*zero-copy I/O*、*huge pages*、*pinned memory*（`mlock`）与 *NUMA* 拓扑。
  * *热路径上的 C/C++ 与 Rust（C/C++ and Rust on the Hot Path）：* 手动内存管理、*RAII*、*ownership/borrowing*、*SIMD* 向量指令（AVX-512/NEON）、线程并行（OpenMP / Rayon）与 *zero-copy FFI*（`PyO3`/`maturin`、`nanobind`、*DLPack* 协议）。
  * *Python 性能剖析（Python Profiling）：* *GIL* 瓶颈、火焰图（*flamegraphs*，`py-spy`）、确定性剖析（`cProfile`）、内存分配追踪（`tracemalloc`）与 `torch.profiler`。
* **学习交付物：** 编写 *profiling* 脚本，定位简单推理流水线中的 CPU/*GIL* 瓶颈与 *PCIe* 传输开销。
  * *步骤 1 — 基线与火焰图：* 使用 `py-spy` 与 `torch.profiler` 对 *tokenization* + *forward pass* + *sampling* 循环进行插桩，分离 CPU 耗时与 GPU 空闲时间。
  * *步骤 2 — 总线瓶颈（Host-to-Device）：* 测量张量拷贝延迟（`pin_memory=True` vs. *pageable memory*）以及隐式同步（`tensor.item()`、`.cpu()`）。
  * *步骤 3 — 权重加载与热路径加速：* 使用 `mmap`（Rust/C++）实现权重读取，并通过 *FFI* 用原生代码重写 *sampler* 或预处理逻辑，验证延迟降低效果。

### 关卡 2：GPU 架构与现代芯片

* **技术专题：** *CUDA* 架构与 *Tensor Cores*、*HBM3e* 显存带宽、*Streaming Multiprocessor (SM) occupancy*、*Hopper*（H100/H200）与 *Blackwell*（B200）架构特性、*chiplet* 设计以及使用 `nvidia-smi` 与 *DCGM* 的硬件遥测。
  * *CUDA 执行层级：* *Grids*、*Thread Blocks*、*Warps*（32 线程）、*SIMT* 执行、*warp divergence* 与 *warp scheduling*。
  * *GPU 显存层级：* 每线程寄存器、共享内存（*Shared Memory* / *SRAM*）、*L1/L2 Cache*、全局显存（*HBM3* / *HBM3e*）与内存合并访问（*coalescing*）。
  * *计算单元：* *CUDA Cores*（FP32/INT32）vs. *Tensor Cores*（*MMA* — 支持 FP16、BF16、FP8、FP4 的矩阵乘累加）。
  * *Occupancy 与现代架构：* *SM Occupancy*（受限于寄存器与共享内存）、*Hopper*（*TMA* — *Tensor Memory Accelerator*、*Transformer Engine*、*NVLink 4.0*）以及 *Blackwell*（双芯粒 *dual-die chiplet*、*NVLink-C2C*、原生 *FP4* *microscaling* 支持）。
  * *硬件遥测：* `nvidia-smi dmon`、*DCGM*（*Data Center GPU Manager*）、*SM Active*、*SM Occupancy*、*Tensor Active* 与 *DRAM Bandwidth Utilization* 指标。
* **学习交付物：** 测绘目标 GPU 的理论 $\text{FLOP/s}$ 与显存带宽极限，用于后续 *Roofline* 分析。
  * *步骤 1 — 规格采集：* 提取加速频率（*boost clocks*）、*SM* 数量、位宽与 *HBM*/*GDDR* 速率，计算各精度下的理论峰值算力（$\text{FLOP/s}$）与显存带宽（$\text{GB/s}$）。
  * *步骤 2 — Ridge Point 计算：* 确定区分 *memory-bound* 与 *compute-bound* 操作的临界算术强度（$\text{FLOPs/Byte} = \frac{\text{Peak FLOP/s}}{\text{Peak Bandwidth}}$）。
  * *步骤 3 — 实测峰值验证：* 运行由 *DCGM* 监控的微基准测试（大型稠密 *GEMM* 与 *STREAM* 向量拷贝），记录真实芯片上可达到的实际峰值。

### 关卡 3：*Transformer* 与 *MoE* 推理剖析

* **技术专题：** **Prefill**（*compute-bound*）与 **Decode**（*memory-bandwidth-bound*）的物理差异、*KV Cache* 数学、注意力显存、*arithmetic intensity*、*Mixture-of-Experts*（*MoE*）路由以及长上下文可扩展性。
  * *推理阶段剖析：* *Prefill*（矩阵-矩阵乘法 *GEMM*，高 *arithmetic intensity*，*compute-bound*）vs. *Decode*（矩阵-向量乘法 *GEMV*，低 *arithmetic intensity*，*memory-bandwidth-bound*）。
  * *KV Cache 数学：* 每 *token* 字节数的精确计算（$2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_param}$），以及 *MHA*、*MQA*、*GQA* 和 *MLA*（*Multi-Head Latent Attention*）的影响。
  * *注意力显存与长上下文：* 注意力机制的 $O(N^2)$ 二次方复杂度 vs. 基于 *tiling* 的显存线性化、*RoPE scaling* 以及 *KV Cache* 随 *batch size* 的线性增长。
  * *Mixture-of-Experts (MoE) 架构：* 总参数量 vs. 每 *token* 激活参数量、门控网络（*Top-K* 路由）、*expert capacity* 以及 *decode* 阶段的 *HBM* 权重读取瓶颈。
  * *效率指标：* 逐层 *arithmetic intensity*（*QKV proj*、*Attention*、*FFN*/*MoE*）、*MFU*（*Model FLOPs Utilization*）与 *MBU*（*Model Bandwidth Utilization*）。
* **学习交付物：** 用 Python 实现解析计算器，根据 *batch size* 与序列长度精确预测 *KV Cache* 显存占用与理论 *MFU*。
  * *步骤 1 — 参数与 KV Cache 建模：* 实现 Hugging Face `config.json` 解析器，计算静态权重显存以及不同 *batch* 和上下文长度下的动态 *KV Cache* 增长曲线。
  * *步骤 2 — FLOPs 与搬运字节数估算：* 分别为 *Prefill* 与 *Decode* 计算单次 *forward pass* 的精确 *FLOPs* 与 *HBM* 搬运字节数（同时支持稠密与 *MoE* 模型）。
  * *步骤 3 — PyTorch 实测校准：* 对照 `torch.cuda.max_memory_allocated()` 验证显存预测，并将（基于 *Roofline* 的）理论最短耗时与实测延迟进行对比。

---

## 第二阶段：*Serving Engines*、内存与模型压缩

*核心目标：掌握生产级 serving 框架，优化显存利用率，并在不破坏输出质量的前提下压缩模型体积。*

### 关卡 4：*Serving Engines* 与 *Constrained Decoding*

* **技术专题：** vLLM、SGLang、TGI 与 TensorRT-LLM 的内部架构；*Continuous Batching*、*PagedAttention*、结构化输出解码以及语法引导生成。
  * *动态调度：* *Static batching* vs. *Continuous Batching*（迭代级调度 *iteration-level scheduling*）、*prefill*/*decode* 队列与请求抢占（*request preemption*）。
  * *分页内存管理：* *PagedAttention*、物理/逻辑块表、内部/外部碎片消除以及面向 *beam search* / *parallel sampling* 的 *Copy-on-Write*。
  * *Engine 架构：* vLLM 执行循环、SGLang *RadixAttention* 与前端 *DSL*、TensorRT-LLM *ahead-of-time* 图编译以及 TGI Rust/Python 混合架构。
  * *Constrained Decoding（结构化输出）：* 正则表达式、上下文无关文法（*CFG*）、确定性有限自动机（*DFA*）、下推自动机（*pushdown automata*）以及将 JSON/Pydantic 模式编译为词表掩码。
  * *Logit Masking 与 Jump-Forward Decoding：* 在 *softmax* 前向无效 *token* 施加 $-\infty$ 掩码，并在无需 *forward pass* 的情况下确定性地推进多个结构性 *token*。
* **实战项目 4 — *Grammar-Constrained Decoding Engine*：** 使用 *Context-Free Grammars*（*CFG*）或有限状态机实现自定义 *sampling* 循环，在 *logit*/*token* 层面强制保证 100% 合法的 JSON/Pydantic 输出。
  * *能力展示：* 无需依赖脆弱的 *prompt engineering*，即可为智能体提供确定性的数据契约保障。

### 关卡 5：*KV Cache* 与内存层级

* **技术专题：** *Prefix Caching*（*RadixAttention*）、*Chunked Prefill*、*KV Cache* 量化（*FP8*/*INT8*）、分层 *offloading*（`GPU → CPU → SSD`）、多轮会话复用以及淘汰策略（*LRU*）。
  * *上下文复用：* vLLM 基于块哈希的 *Automatic Prefix Caching*（*APC*）vs. SGLang 动态前缀树（*RadixTree*）。
  * *混合调度：* *Chunked Prefill*（切分长 *prompt*，在同一 *batch* 中混合 *prefill* 与 *decode* *token* 以防止 *ITL* 尖峰）。
  * *状态压缩：* 动态/静态 *KV Cache* 量化（*FP8 E4M3*、*INT8*、*INT4*）及 *per-channel*/*per-token* 缩放以缓解 *outliers*。
  * *Offloading 层级：* 显存、*Pinned Host RAM*（专用 *CUDA Streams* 上的 `cudaMemcpyAsync`）与 NVMe 存储（*GPUDirect Storage* / Linux `io_uring`）之间的异步数据搬运。
  * *管理策略：* 缓存淘汰策略（*LRU*、*LFU*、面向活跃会话的优先级感知淘汰）以及跨内存层级的防抖动（*thrashing*）机制。
* **实战项目 3 — *Hierarchical KV-Cache Offloader*：** 构建内存管理器，在不阻塞 *decode* 循环的前提下，将非活跃 *KV* 块从 GPU 显存异步 *spill* 到 CPU RAM 并进一步落盘至 NVMe SSD。
  * *能力展示：* 在有效控制显存成本的同时服务超大上下文智能体。

### 关卡 6：大规模量化与压缩

* **技术专题：** *FP4*、*FP8* 与 *INT8* 格式；训练后量化方法（*AWQ*、*GPTQ*）；稀疏性；*mixed-precision* *serving*；以及对 *perplexity* 下降与延迟/*throughput* 收益的严谨评估。
  * *数值表示：* 低精度浮点（*FP8 E4M3/E5M2*、*FP4* / *NF4* / *MXFP4*）、对称/非对称整数（*INT8*、*INT4*）与缩放因子（*per-tensor*、*per-channel*、*group-wise*）。
  * *Outliers 与校准：* 大模型中的 *activation outliers*、*SmoothQuant*（将量化难度从激活值迁移至权重）、*AWQ*（*Activation-Aware Weight Quantization*）与 *GPTQ*（Hessian 近似）。
  * *硬件执行：* 仅权重量化（*W4A16* — 在寄存器中实时反量化以加速 *memory-bound* *decode*）vs. 权重-激活量化（*W8A8* / *FP8* — 直接调用 *Tensor Cores* 以加速 *compute-bound* *prefill*）。
  * *稀疏性：* 2:4 结构化稀疏（*NVIDIA Sparse Tensor Cores*）与训练后剪枝（*pruning*）。
  * *科学质量评估：* *Perplexity* 计算（WikiText-2 / C4）、*logit* 分布 *KL divergence* 以及推理/编程评测套件（`lm-evaluation-harness`）。
* **实战项目 6 — *FP4 Quantization & Calibration Pipeline*：** 将开源模型校准至 *FP4*/*INT4*，测量精确的 *perplexity* 退化（及推理基准），并与 *FP16*/*BF16* 对比延迟收益和显存缩减。
  * *能力展示：* 在数学上严格证明质量 *trade-off* 的同时压缩模型以适配更小规格硬件。

---

## 第三阶段：*Kernels*、高级并行与分布式系统

*核心目标：编写贴近芯片的底层代码，并将超大模型（稠密与 MoE）扩展至多 GPU 与多节点集群。*

### 关卡 7：*Speculative Decoding* 与高级并行

* **技术专题：** *Draft-Target* 流水线、*Medusa* 与 *EAGLE* 头、*Tensor Parallelism*（*TP*）vs. *Pipeline Parallelism*（*PP*）vs. *Expert Parallelism*（*EP*）以及面向超长上下文的 *Sequence Parallelism*（*Ring Attention*）。
  * *Speculative Decoding 基础：* 通过并行验证打破 *memory-bound* *decode* 瓶颈，以及修正的 *rejection sampling* 算法（从数学上严格保证目标模型输出分布不变）。
  * *Drafting 架构：* 独立草稿模型（*Draft-Target*）、多 *token* 辅助解码头（*Medusa*）、特征级外推（*EAGLE* / *EAGLE-2*）以及无模型草稿（*n-gram* / *Lookahead decoding*）。
  * *层内与层间并行：* *Tensor Parallelism*（Megatron-LM 风格，配合 `AllReduce` 的行/列切分）vs. *Pipeline Parallelism*（*micro-batching*，削减 *pipeline bubbles*）。
  * *专用并行策略：* *Expert Parallelism*（面向 *MoE* 的 *EP*）与 *Sequence / Context Parallelism*（*Ulysses*、将 *P2P* 通信与注意力计算重叠的 *Ring Attention*）。
  * *集合通信：* *NCCL* 原语（`AllReduce`、`AllGather`、`ReduceScatter`、`AllToAll`）以及互联拓扑对单 *token* 延迟的影响。
* **实战项目 7 — *Speculative Decoding Harness*：** 部署本地轻量 *draft* 模型（如 2B）生成多个候选 *token*，交由重型 *target* 模型（如 70B）在单次 *forward pass* 中完成并行验证。
  * *能力展示：* 精通 *memory-bound* *decode* 物理机制，在不改变数学输出分布的前提下实现约 2 倍 *speedup*。

### 关卡 8：*Kernel* 级优化

* **技术专题：** *Triton* 编程、*FlashAttention-3*、*CUDA Graphs*、*operator fusion*、自定义注意力 *kernels*、基于 NVIDIA *Nsight Compute* 的深度剖析以及 *Roofline* 模型分析。
  * *Triton 编程模型：* *Block-level programming*、`tl.program_id`、指针算术、边界掩码以及对 `BLOCK_SIZE` 与 `num_warps` 的 *autotuning*。
  * *Kernel 内存优化：* 合并 *HBM* 读写（*coalescing*）、显式使用 *SRAM*（*Shared Memory*）、消除 *bank conflicts* 与向量化加载。
  * *Operator Fusion 与 CUDA Graphs：* *Kernel* 融合（将 *RMSNorm* + *Residual Add* + 量化合并为单次 *HBM* 读写通道）以及利用 *CUDA Graph* 捕获消除 CPU 端 *kernel launch* 开销。
  * *精确注意力算法：* *Online Softmax*、*SRAM* 中的 Q/K/V *tiling*（*FlashAttention-2*）以及 *Hopper* 上基于 *TMA* 的 *warp-specialized* 异步化 + *FP8*（*FlashAttention-3*）。
  * *Profiling 与 Roofline 分析：* NVIDIA *Nsight Compute*（`ncu`），解读 *Memory Throughput*、*Compute (SM) Throughput* 与 *Warp Stall Reasons* 指标，并在 *Roofline* 图上完成实测点绘制。
* **实战项目 1 — *Custom Triton Kernel Optimizer*：** 用 *Triton* 编写融合 *RMSNorm* 或 *FlashAttention* *kernel*，通过 *Nsight Compute* 剖析显存带宽利用率，并与原生 PyTorch（`torch.compile`）对比性能。
  * *能力展示：* 具备远超调用现成 API 的芯片级优化与 *Roofline* 分析能力。

### 关卡 9：分布式与分离式推理（*Disaggregated Inference*）

* **技术专题：** 多节点 *serving*、*NVLink*/*InfiniBand*/*RDMA* 互联、分离式 *Prefill* 与 *Decode* 资源池、*MoE expert parallelism* 以及 *Prefill*/*Decode* 节点比例调优。
  * *高速网络互联：* *NVLink* / *NVSwitch*（节点内）、*InfiniBand*、*RoCEv2*、*RDMA*（*Remote Direct Memory Access*）以及 *GPUDirect RDMA*（绕过 CPU 的跨节点 GPU 直传）。
  * *分离式架构（Prefill/Decode Disaggregation）：* 将 *Prefill* 实例（针对稠密算力优化）与 *Decode* 实例（针对显存带宽优化）物理隔离，彻底消除 *prefill* 对 *ITL* 的干扰。
  * *状态传输：* 通过 *RDMA*/*NIXL* 将 *KV Cache* 块从 *Prefill* 实例直接序列化并传输至 *Decode* 实例。
  * *分布式 MoE 系统工程：* 跨 GPU 的 *All-to-All* *token* 路由、*expert load imbalance*、*capacity factor*、热点 *experts* 冗余路由以及计算/通信重叠。
  * *集群容量规划：* 根据输入/输出长度分布与 *SLO* 目标（*TTFT* vs. *ITL*）计算 *Prefill-to-Decode ratio*。
* **实战项目（按序执行或集成实现）：**
  * **项目 2 — *Disaggregated Prefill/Decode Cluster*：** 编排请求路由，将计算密集型 *prefill* 调度至高 FLOP/s GPU（如 H100），将带宽受限型 *decode* 调度至带宽/性价比优化 GPU（如 L40S），并通过 *RDMA*/*InfiniBand* 传输 *KV Cache*。（*展示通过分离推理的两个物理阶段实现全局 MFU 最大化*）。
  * **项目 5 — *MoE Expert-Parallel Router*：** 将 *Mixture-of-Experts* 模型权重跨多张 GPU 进行 *sharding*，优化 *all-to-all* 通信开销并均衡各 *expert* 负载。（*展示大规模驾驭前沿稀疏架构的工程能力*）。

---

## 第四阶段：FinOps、智能路由、*Edge* 与作品集

*核心目标：将技术基础设施转化为具备高韧性与经济可行性的系统，并以公开 benchmark 佐证成果。*

### 关卡 10：*Autoscaling*、FinOps 与推理经济学

* **技术专题：** 基于队列的自动扩缩容（*KEDA*）、*cold start* 缓解（通过 *GDS*/S3 快速加载权重）、*Spot* GPU 编排、每百万 *tokens* 成本建模、*MFU* 追踪与多 *tenant* 预算控制。
  * *基于推理指标的 Autoscaling：* 为何传统 CPU/GPU 利用率指标对 LLM 失效；使用 *KEDA* 依据请求队列深度、等待 *prefill* 的 *token* 数与 *KV Cache* 块饱和度进行扩缩容。
  * *Cold Start 缓解：* 容器镜像优化（*lazy pulling* / *eStargz*）、从 S3/NVMe 直接向显存并行流式加载 *checkpoint*（*GPUDirect Storage* / *Run:ai Model Streamer*）以及高速本地存储缓存。
  * *Spot 编排与高可用：* 处理中断通知（*spot preemption notices*）、对活跃 *SSE*/*streaming* 连接执行 *graceful draining* 以及状态迁移。
  * *推理 Unit Economics：* 结合 GPU 小时单价、实际 *MFU* 与平均占用率的每百万输入/输出 *token* 成本公式；成本随 *batch size* 变化的曲线分析。
  * *多租户治理（Multi-Tenant Governance）：* 精确 *token* 计量（*prompt* + *completion* + *cached tokens*）、动态配额与资源隔离。
* **实战项目 8 — *Queue-Based GPU Autoscaler (FinOps)*：** 构建由 *KEDA* 驱动的自动扩缩容系统，依据待处理 *token* 队列深度动态供给 *Spot* GPU 实例，并在队列清空时执行优雅 *drain*。
  * *能力展示：* 具备 *unit economics* 工程思维，杜绝空闲 GPU 浪费预算。

### 关卡 11：*AI Gateway*、路由与可靠性

* **技术专题：** 智能模型路由、*fallback* 链路、*semantic caching*、基于 *token* 的 *rate limiting*（*TPM*/*RPM*）、*TTFT* 与 *ITL* *SLO*、面向智能体的 *session-aware* 路由、可观测性以及 *chaos testing*。
  * *动态路由与 Model Cascading：* *Prompt* 复杂度分类（*token* 熵值、轻量级训练分类器、结构化规则），实现本地小模型与云端前沿大模型之间的级联路由。
  * *Semantic Caching：* 低延迟 *embedding* 模型、内存向量索引（*HNSW*）、校准余弦相似度阈值以防止误命中以及基于上下文的缓存失效策略。
  * *Session-Aware 路由（Sticky/Prefix-Aware Routing）：* 将同一智能体的后续轮次或共享前缀定向发送至显存中已预热对应 *KV Cache* 的特定副本。
  * *流量控制与可靠性：* 基于 *token* 估算的令牌桶限流（*TPM*）、熔断器（*circuit breakers*）、指数退避重试（*exponential backoff*）以及多供应商/多区域 *fallback* 链路。
  * *可观测性与 Chaos Engineering：* 通过 OpenTelemetry/Prometheus 采集细粒度指标（*TTFT*、*ITL*/*TPOT*、端到端延迟、*cache hit ratio*、排队时间），并执行受控故障注入（HTTP 503、延迟尖峰、副本下线）。
* **实战项目（同一 *Gateway* 的核心组件）：**
  * **项目 9 — *Semantic AI Gateway & Cache*：** 为入站 *prompt* 生成 *embedding*，查询相似度 >98% 的向量索引并直接返回缓存响应，完全绕过 GPU 推理。（*证明最快、最省钱的 token 是根本无需生成的 token*）。
  * **项目 10 — *Multi-Model Complexity Router*：** 分析 *prompt* 熵值或复杂度，将简单请求路由至本地量化 8B 模型，将复杂推理交由前沿大模型（如 405B）。（*展示在不降低用户体验的前提下大幅压缩成本*）。

### 关卡 12：*Edge Inference* 与作品集

* **技术专题：** *On-device* 推理（Apple Silicon *MLX*、`llama.cpp`、浏览器端 *WebGPU*）、发布严谨 *benchmark*（延迟、*throughput*、成本）、*kernel* 优化技术写作与架构 *teardowns*。
  * *Edge Runtimes 与统一内存架构：* `llama.cpp` 与 *GGUF* 格式（*K-quants* 量化、CPU/GPU 混合执行）、*MLX*（利用 Apple Silicon 零拷贝统一内存）以及 *WebGPU*（在客户端浏览器运行模型的 *WGSL* *compute shaders*）。
  * *云边协同架构（Hybrid Cloud-Edge）：* 侦测云端性能退化或中断，并透明 *failover* 至紧凑型本地模型（1B–4B）以保障应用连续性。
  * *科学 Benchmarking 方法论：* 规范的 GPU *warmup*、真实流量生成（*Poisson* 到达分布、ShareGPT 等具备真实输入/输出分布的数据集）、噪声隔离与分位数测量（P50、P95、P99）。
  * *Pareto 前沿分析：* 在严格 *SLA* 约束下绘制并解读关联**每百万 *tokens* 成本 vs. *TTFT* vs. 单 GPU 总 *Throughput*** 的 *Pareto* 曲线。
  * *工程技术传播：* 架构 *teardowns* 写作范式、源码/汇编分析（*PTX*/*SASS*）以及 100% 可复现工程制品发布。
* **实战项目（毕业设计 *Capstone* 与成果展示）：**
  * **项目 11 — *WebGPU / MLX Edge Fallback*：** 当云端 API 返回 HTTP 503 时，自动切换至浏览器端（*WebGPU*）或 Apple Silicon 本地（*MLX*）运行的 ~3B 模型作为生存兜底机制。（*展示在云端故障时将算力下沉至边缘的韧性架构*）。
  * **项目 12 — *Public Inference Benchmark Teardown*：** 发表包含完整 *Pareto* 曲线（**成本 vs. *TTFT* vs. *Throughput***）的技术文章，在特定硬件配置下深度对比 vLLM、SGLang 与 TensorRT-LLM。（*展示基础设施评估的科学严谨性与高水准技术表达能力*）。

---

## 关卡与实战项目映射表

| 阶段 | 理论关卡 | 对应实战项目 |
| --- | --- | --- |
| **1. 芯片与模型解剖** | 关卡 1、2 与 3 | *KV Cache* / *MFU* 计算器与硬件 *Profiling* |
| **2. *Engines* 与内存** | 关卡 4：*Serving Engines* | **项目 4：** *Grammar-Constrained Decoding Engine* |
| **2. *Engines* 与内存** | 关卡 5：*KV Cache* 层级 | **项目 3：** *Hierarchical KV-Cache Offloader* |
| **2. *Engines* 与内存** | 关卡 6：量化与压缩 | **项目 6：** *FP4 Quantization & Calibration Pipeline* |
| **3. *Kernels* 与扩展** | 关卡 7：*Speculative Decoding* | **项目 7：** *Speculative Decoding Harness* |
| **3. *Kernels* 与扩展** | 关卡 8：*Kernel* 优化 | **项目 1：** *Custom Triton Kernel Optimizer* |
| **3. *Kernels* 与扩展** | 关卡 9：分布式推理 | **项目 2：** *Disaggregated Prefill/Decode Cluster*<br>**项目 5：** *MoE Expert-Parallel Router* |
| **4. 生产与作品集** | 关卡 10：*Autoscaling* 与 FinOps | **项目 8：** *Queue-Based GPU Autoscaler* |
| **4. 生产与作品集** | 关卡 11：*AI Gateway* 与可靠性 | **项目 9：** *Semantic AI Gateway & Cache*<br>**项目 10：** *Multi-Model Complexity Router* |
| **4. 生产与作品集** | 关卡 12：*Edge* 与作品集 | **项目 11：** *WebGPU / MLX Edge Fallback*<br>**项目 12：** *Public Inference Benchmark Teardown* |
