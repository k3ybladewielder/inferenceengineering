# 24 周执行计划

[返回课程概览](./README.md) | [完整教学大纲](./syllabus.md)

本执行计划共安排 **24 周（6 个月）**，保持可持续且严谨的学习节奏，将底层架构的理论学习与全部 12 个工程项目的代码实现及实证验证紧密结合。

每周遵循**周一至周六**的节奏（假设每天投入约 1.5–2 小时专注时间）：

* **第 1–2 天：** 理论基础学习、论文精读与架构文档梳理。
* **第 3–5 天：** 代码、*kernel* 或基础设施的实战实现与调试。
* **第 6 天：** *Profiling*、严谨 *benchmarking*（指标采集、压力测试）以及仓库中的技术文档沉淀。

---

## 第一阶段：硬件基础、芯片物理与模型解剖（第 1–4 周）

*阶段目标：在接触任何 serving framework 之前，掌握硬件物理机制并构建显存与 FLOPs 解析预测工具。*

| 周次 | 关卡 / 重点 | 执行计划 | 交付物与验证标准 |
| --- | --- | --- | --- |
| **第 1 周** | [**关卡 1：** 系统基础（上）](./syllabus.md#关卡-1系统基础) | • **理论：** 内存层级（L1/L2/L3、RAM、NVMe）、CPU vs. GPU vs. NPU 执行模型、*PCIe* 总线瓶颈。<br>• **实践：** 使用 `py-spy` 与 `cProfile` 对 Python 脚本进行 *profiling*；定位 *GIL* 开销与 *host-to-device* 内存拷贝。 | 展示在简单推理流水线中消除 CPU/内存瓶颈的 *profiling* 报告。 |
| **第 2 周** | [**关卡 1：** 系统基础（下）](./syllabus.md#关卡-1系统基础) | • **理论：** Linux 内核机制（*page cache*、`mmap`、*zero-copy I/O*、*NUMA* 节点）以及高性能绑定所需的 C++/Rust 基础。<br>• **实践：** 使用 `mmap` 实现快速张量加载器（`safetensors`），并测量磁盘到 RAM 的读取耗时。 | 在数 GB 权重文件上对比标准加载与 `mmap` 加载的 *benchmark*。 |
| **第 3 周** | [**关卡 2：** GPU 架构与现代芯片](./syllabus.md#关卡-2gpu-架构与现代芯片) | • **理论：** *CUDA* 架构（*Warps*、*Threads*、*Blocks*）、*Tensor Cores*、*HBM3e* 带宽、*SM occupancy* 以及 *Hopper*（H100）与 *Blackwell*（B200）架构差异。<br>• **实践：** 使用 `nvidia-smi` 与 *DCGM* 实时监控硬件遥测（*SM clock*、显存带宽利用率、*PCIe* *throughput*）。 | 用于后续 *Roofline* 分析的开发 GPU 技术规格图谱（*FP16*/*FP8* TFLOPs 与 GB/s 带宽）。 |
| **第 4 周** | [**关卡 3：** *Transformer* 与 *MoE* 解剖](./syllabus.md#关卡-3transformer-与-moe-推理剖析) | • **理论：** *Prefill*（*compute-bound*）与 *Decode*（*memory-bandwidth-bound*）的物理特性、精确 *KV Cache* 数学、*arithmetic intensity* 及 *MoE* 路由。<br>• **实践：** 构建 Python 库/CLI，为稠密与 *MoE* 架构计算 *KV Cache* 显存占用与理论 *MFU*。 | **解析推理计算器（*Analytical Inference Calculator*）**，经 PyTorch 实测分配显存校准验证。 |

---

## 第二阶段：*Serving Engines*、内存与模型压缩（第 5–10 周）

*阶段目标：深入理解最前沿 serving engines 的内部原理，并构建前三个核心工程组件。*

| 周次 | 关卡 / 项目 | 执行计划 | 交付物与验证标准 |
| --- | --- | --- | --- |
| **第 5 周** | [**关卡 4：** *Serving Engines* 内部原理](./syllabus.md#关卡-4serving-engines-与-constrained-decoding) | • **理论：** vLLM、SGLang、TGI 与 TensorRT-LLM 架构；*Continuous Batching* 机制与 *PagedAttention* 块管理。<br>• **实践：** 在本地启动 vLLM 与 SGLang，观察并发负载下的调度器日志，并分析内存碎片情况。 | 记录各 *engine* 如何管理请求队列与 *KV* 块分配的技术对比报告。 |
| **第 6 周** | [**项目 4：** *Grammar-Constrained Decoding*](./syllabus.md#关卡-4serving-engines-与-constrained-decoding) | • **理论：** 结构化解码、有限状态机（*FSM*）以及采样阶段的 *logit masking*。<br>• **实践：** 使用 *Context-Free Grammars*（*CFG*）构建自定义采样循环，确保 100% 遵循 JSON/Pydantic 模式。 | **项目 4 完成：** 包含 1,000 条复杂嵌套生成样本的测试套件，语法错误率为 0%，并附带每 *token* 开销测量。 |
| **第 7 周** | [**关卡 5：** *KV Cache* 与内存层级](./syllabus.md#关卡-5kv-cache-与内存层级) | • **理论：** *Prefix Caching*（*RadixAttention*）、*Chunked Prefill*、*KV Cache* 量化（*FP8*）与淘汰策略（*LRU*、*LFU*）。<br>• **实践：** 模拟多轮对话负载，测量在长 *system prompt* 上启用 *prefix caching* 后的 *TTFT*（*Time to First Token*）收益。 | 长多轮对话场景下的 *cache hit rate* 与延迟下降实证分析。 |
| **第 8 周** | [**项目 3：** 分层 *KV-Cache Offloader*](./syllabus.md#关卡-5kv-cache-与内存层级) | • **理论：** 基于 *CUDA Streams*（`cudaMemcpyAsync`）的异步传输、*pinned*（*page-locked*）内存与 NVMe 直接 I/O。<br>• **实践：** 实现不活跃 *KV* 块的分层管理器（`VRAM → CPU RAM → NVMe SSD`），确保不阻塞 *decode* 线程。 | **项目 3 完成：** 长上下文会话 *benchmark*（例如 64k+ *tokens*），证明在无 *Out-Of-Memory* 错误下显存保持稳定。 |
| **第 9 周** | [**关卡 6：** 量化与压缩](./syllabus.md#关卡-6大规模量化与压缩) | • **理论：** *FP4*、*FP8*、*INT8* 数值格式；训练后校准算法（*AWQ*、*GPTQ*）、稀疏性以及 *mixed-precision serving*。<br>• **实践：** 运行现有量化流水线，分析线性层中激活值 *outliers* 的分布特征。 | 逐层敏感度研究，揭示激进量化在哪些层对表征退化影响最大。 |
| **第 10 周** | [**项目 6：** *FP4* 量化流水线](./syllabus.md#关卡-6大规模量化与压缩) | • **理论：** 精度退化评估指标：*perplexity*（WikiText-2）、输出分布 *KL divergence* 与推理能力基准。<br>• **实践：** 将开源模型校准至 *FP4*/*INT4*，运行质量评估套件并测量实际的 *tokens/s* 提升与显存缩减。 | **项目 6 完成：** 在仓库发布量化数学 *trade-off* 对比表（*Perplexity* vs. VRAM vs. *Throughput*）。 |

---

## 第三阶段：*Kernels*、高级并行与分布式系统（第 11–18 周）

*阶段目标：下沉至芯片层编写自定义 kernels，并将大模型（稠密与 MoE）扩展至多 GPU 与多节点。*

| 周次 | 关卡 / 项目 | 执行计划 | 交付物与验证标准 |
| --- | --- | --- | --- |
| **第 11 周** | [**关卡 7 & 项目 7：** *Speculative Decoding*](./syllabus.md#关卡-7speculative-decoding-与高级并行) | • **理论：** *Draft-Target* 流水线、*Medusa*/*EAGLE* 预测头以及保证输出分布完全一致的 *rejection sampling* 数学原理。<br>• **实践：** 实现将轻量 *draft* 模型（如 1B–3B）与大型 *target* 模型（如 32B–70B）在单步验证中衔接的 *harness*。 | **项目 7 完成：** 绘制不同领域（代码 vs. 文本）下 *acceptance rate* 与净 *decode* 加速比曲线图。 |
| **第 12 周** | [**关卡 7：** 高级并行](./syllabus.md#关卡-7speculative-decoding-与高级并行) | • **理论：** *Tensor*（*TP*）vs. *Pipeline*（*PP*）vs. *Expert*（*EP*）vs. *Sequence Parallelism*（*Ring Attention*）；*NCCL* 集合通信原语（`AllReduce`、`AllGather`、`AllToAll`）。<br>• **实践：** 对跨 GPU 的 *NCCL* 通信开销进行 *profiling*，计算网络开销抵消计算收益的临界拐点。 | 依据模型规模与网络拓扑选择并行策略的架构决策图。 |
| **第 13 周** | [**关卡 8：** *Kernel* 级优化](./syllabus.md#关卡-8kernel-级优化) | • **理论：** **Triton** 块级编程模型、共享内存（*SRAM*）、全局内存访问合并（*coalescing*）、*CUDA Graphs* 与 *operator fusion*。<br>• **实践：** 编写基础 Triton *kernel*（向量加法、*fused softmax*）并检查生成的 *PTX*。 | 在 `atol=1e-5` 容差内与 PyTorch 数值验证一致的入门级功能 *kernel*。 |
| **第 14 周** | [**项目 1：** 自定义 Triton *Kernel* 优化器](./syllabus.md#关卡-8kernel-级优化) | • **理论：** 在线 **FlashAttention-3** 算法、*Roofline* 模型分析（算力 vs. 显存带宽）以及 NVIDIA *Nsight Compute* 指标。<br>• **实践：** 在 Triton 中实现融合 *RMSNorm* 或 *Attention* *kernel*，使用 *Nsight Compute* 剖析并优化 *occupancy* 与访存模式。 | **项目 1 完成：** *Roofline* 图表与性能基准测试，展示相比原生 PyTorch 更贴近理论硬件极限的效果。 |
| **第 15 周** | [**关卡 9：** 分布式与分离式推理](./syllabus.md#关卡-9分布式与分离式推理disaggregated-inference) | • **理论：** 分离式 *Prefill* 与 *Decode* 资源池架构、*NVLink*/*InfiniBand* 互联以及通过 *RDMA* 直接传输 *KV*。<br>• **实践：** 配置两个隔离进程/节点之间的通信以模拟角色分离（一个节点生成 *KV*，另一个节点消费 *KV*）。 | 跨独立实例传输 *KV* 状态的原型系统及网络延迟测量数据。 |
| **第 16 周** | [**项目 2：** 分离式 *Prefill*/*Decode* 集群](./syllabus.md#关卡-9分布式与分离式推理disaggregated-inference) | • **理论：** 基于平均输入与输出长度分布动态平衡 *Prefill*/*Decode* 节点比例（*P/D ratio tuning*）。<br>• **实践：** 构建编排器，将计算密集型请求路由至算力优化实例，将 *decode* 路由至带宽/成本优化实例。 | **项目 2 完成：** 仿真/实机部署证明在长 *prompt* 突发负载下提升全局 *MFU* 并稳定 *ITL*（*Inter-Token Latency*）。 |
| **第 17 周** | [**关卡 9（*MoE*）：** 稀疏路由内部机制](./syllabus.md#关卡-9分布式与分离式推理disaggregated-inference) | • **理论：** *Mixture-of-Experts* 模型物理特性（DeepSeek/Mixtral）、*expert load imbalance* 与 *capacity factor*。<br>• **实践：** 对 *MoE* 模型进行插桩，记录不同数据集上每个 *expert* 的激活频率。 | 路由分布统计分析及 *straggler* 瓶颈（过载 *experts*）识别报告。 |
| **第 18 周** | [**项目 5：** *MoE Expert-Parallel* 路由器](./syllabus.md#关卡-9分布式与分离式推理disaggregated-inference) | • **理论：** 优化多 GPU 网络上的 *All-to-All* 通信，以实现 *token* 在分布式 *experts* 之间的路由。<br>• **实践：** 实现跨 GPU 的 *expert* 权重 *sharding* 与动态负载均衡。 | **项目 5 完成：** 分布式 *MoE* 层延迟 *benchmark*，展示降低 *All-to-All* 同步耗时的成效。 |

---

## 第四阶段：FinOps、智能路由、*Edge* 与作品集（第 19–24 周）

*阶段目标：将技术基础设施整合为面向 unit economics 优化的高可用平台，并以严谨的科学方法公开发布成果。*

| 周次 | 关卡 / 项目 | 执行计划 | 交付物与验证标准 |
| --- | --- | --- | --- |
| **第 19 周** | [**关卡 10 & 项目 8：** *Autoscaling* 与 FinOps](./syllabus.md#关卡-10autoscalingfinops-与推理经济学) | • **理论：** 事件驱动自动扩缩容（*KEDA*）、*cold start* 缓解（权重流式加载）、*Spot* GPU 以及每百万 *tokens* 成本建模。<br>• **实践：** 构建基于待处理 *token* 队列深度的 *autoscaler*，支持优雅 *drain* 以避免中断进行中的生成请求。 | **项目 8 完成：** 合成负载测试（正弦波流量），证明自动扩容能力以及 *scale-down* 期间零请求丢失。 |
| **第 20 周** | [**关卡 11 & 项目 9：** *Semantic AI Gateway*](./syllabus.md#关卡-11ai-gateway路由与可靠性) | • **理论：** 生产环境 *SLO*（*TTFT*、*ITL*、*TPOT*）、基于 *token* 的 *rate limiting*、可观测性（OpenTelemetry/Prometheus）与向量 *semantic caching*。<br>• **实践：** 用 Python/Rust 实现 *gateway*，快速生成 *prompt* *embedding*，并在相似度超过 98% 时直接返回缓存响应。 | **项目 9 完成：** 可运行的 *gateway* 及遥测仪表盘，展示 *cache hit* 率、估算节省金额与亚 10ms 命中延迟。 |
| **第 21 周** | [**项目 10：** *Multi-Model Complexity Router*](./syllabus.md#关卡-11ai-gateway路由与可靠性) | • **理论：** *Prompt* 复杂度评估（熵值、轻量分类器、结构化启发式规则）与高可用 *fallback* 链路。<br>• **实践：** 在 *gateway* 中集成决策路由器，将简单查询路由至本地量化 8B 模型，将复杂推理任务路由至前沿大模型。 | **项目 10 完成：** 交叉评估证明在混合基准测试中保持 >95% 质量的同时平均降低约 60% 成本。 |
| **第 22 周** | [**关卡 12 & 项目 11：** *Edge Inference Fallback*](./syllabus.md#关卡-12edge-inference-与作品集) | • **理论：** *On-device* 执行（浏览器端 *WebGPU*、Apple Silicon *MLX*、带 *GGUF* 的 `llama.cpp`）与 *hybrid-edge* 架构。<br>• **实践：** 配置通过 *WebGPU*/*MLX* 运行的 ~3B 模型，当云端 *gateway* 注入故障（HTTP 503 / *chaos testing*）时自动接管推理。 | **项目 11 完成：** 演示视频与代码，展示在模拟网络中断期间平滑的云端到边缘切换。 |
| **第 23 周** | [**关卡 12（上）：** *Benchmark* 实验设计](./syllabus.md#关卡-12edge-inference-与作品集) | • **理论：** 科学的推理 *benchmarking* 方法论（GPU *warmup*、*Poisson* 到达分布、P50/P95/P99 分位数）。<br>• **实践：** 自动化运行可复现测试套件，在多种负载画像（短对话、长 *RAG*、高并发）下对比 **vLLM vs. SGLang vs. TensorRT-LLM**。 | 完整数据集，记录各 *engine* 的原始 *TTFT*、*ITL*、总 *throughput* 与每百万 *tokens* 成本指标。 |
| **第 24 周** | [**项目 12：** 公开推理 *Benchmark Teardown*](./syllabus.md#关卡-12edge-inference-与作品集) | • **理论：** 效率前沿可视化（*Pareto* 曲线）与系统工程技术写作。<br>• **实践：** 绘制 *Pareto* 曲线（**成本 vs. *TTFT* vs. *Throughput***），完善全部 12 个仓库的文档并发布技术 *teardown* 文章。 | **项目 12 完成：** 公开发表技术文章并附带可复现代码库，圆满完成整个路线图闭环。 |

---

## 执行与基础设施建议

1. **GPU 成本控制：** **第 1–10 周**与 **第 19–22 周**几乎完全可以在单张本地 GPU 或低成本 *Spot* 实例（如 RTX 4090 或 L4）上完成。请将云端算力额度集中预留给需要多 GPU 实例（如 2x 或 4x H100/A100 *Spot*）的 **第 12、14、15–18 与 23–24 周**。
2. **单一仓库（*Study Monorepo*）：** 建议维护按阶段划分目录的仓库（`/phase-1`、`/phase-2` 等），每个项目均附带一份 `README.md`，详细说明：*所选架构、假设、benchmark 方法论以及结果图表*。
