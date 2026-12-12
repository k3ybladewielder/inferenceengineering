# 01. 基于推理指标的 *Autoscaling*

**导航：** [← 关卡 10 概览](./README.md) | **主题 01 / 05** | [下一篇：*Cold Start* 缓解 →](./02-cold-start-mitigation.md)

---

*Autoscaling* 会随着用户需求的上升与下降自动增减计算服务器，从而在保证应用快速响应的同时避免资金浪费。传统的 Web 服务器扩缩容规则对大语言模型（LLM）完全失效，因为 AI 服务器会在传统 CPU 与内存监控器无法察觉的维度上发生过载——这就要求我们采用专门的 AI 感知信号与精密的时序控制。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个技术术语、指标与系统组件，使每个概念均仅建立在通俗解释或前序已定义术语之上：

### A. LLM 推理与 GPU 硬件基础
* ***Token*：** LLM 处理文本的基本单位（在英文中大约对应 3–4 个字符或 0.75 个单词）。文本在送入模型前会先转换为数字 *token ID*（***tokenization***），处理完成后再转换回可读文本（***detokenization***）。
* **权重（Weights，$P$ 个参数）：** 构成已训练 AI 模型的学习得到的数值。一个“70B”模型拥有 700 亿个参数。
* ***FP16* 与 *FP8*（16 位 / 8 位浮点数）：** 用于存储权重并执行数学运算的紧凑数值格式。*FP16* 每个数值占用 2 字节；*FP8* 每个数值占用 1 字节，可将显存占用减半并将计算速度翻倍。
* ***GPU*（图形处理器）、*SM*（*Streaming Multiprocessor*）与 *Tensor Core*：** 专为大规模并行数学运算而构建的专用处理器。*SM* 是 GPU 内部的单个计算块（一颗 H100 拥有 132 个 *SM*），而 ***Tensor Cores*** 则是每个 *SM* 内部以极高速度执行矩阵乘法的专用硬件电路。
* ***FLOP* / *GFLOPs* / *TFLOPS*：** **浮点运算（*Floating-Point Operation*）**指一次算术步骤（例如两个小数相乘或相加）。*GFLOPs* = 十亿（$10^9$）次运算；*TFLOPS* = 每秒万亿（$10^{12}$）次运算。
* ***CUDA* 与 *CUDA Kernel*：** NVIDIA 面向 GPU 的编程平台。***CUDA kernel*** 是在 GPU *SM* 上执行的单个并行函数。***CUDA Graph* 捕获（*capture*）**会在启动时记录一段固定顺序的 *kernel* 启动序列，使 CPU 能够通过单次调用以极低开销重放它们。
* ***VRAM* 与 *HBM* / *HBM3*（高带宽显存）：** ***VRAM***（Video RAM）是焊接在 GPU 封装上的专用高速显存。***HBM3*** 是 *VRAM* 的一种高带宽堆叠变体（例如 H100 SXM 上为 80 GB 容量、3.35 TB/s 带宽）。
* ***PCIe*（*Peripheral Component Interconnect Express*）：** 连接宿主机 CPU、系统 RAM 与 GPU、存储驱动器及网卡的高速扩展总线。
* ***Prefill* vs. *Decode*：** LLM 的生成过程分为两个截然不同的阶段：
  * ***Prefill*：** 并行处理整个用户输入 *prompt* 以产生第一个输出 *token*。该阶段属于 ***compute-bound***（受限于 *Tensor Core* 的 *FLOPs*）。
  * ***Decode*：** 逐个按顺序生成后续输出 *token*。每一步都要从 *HBM* 中读取全部模型权重，使 *decode* 成为 ***memory-bandwidth-bound***（受限于 *HBM* 传输速度而非算力速度）。
* ***Batch Size*（$B$）与 *GEMV*：** ***Batch size*** 指在单个 GPU 计算步中共同处理的用户请求数。在 `batch = 1` 时，*decode* 执行的是 ***GEMV*（通用矩阵-向量乘法）**，仅为了生成一个 *token* 就必须从 *HBM* 读取整个模型。
* ***MFU*（*Model FLOPs Utilization*）与 *MBU*（*Model Bandwidth Utilization*）：** ***MFU*** 是 GPU 理论峰值算力（*TFLOPS*）实际被利用的百分比；***MBU*** 是 GPU 峰值 *HBM* 显存带宽（TB/s）实际被利用的百分比。
* ***KV Cache*（*Key-Value Cache*）：** *VRAM* 中的一段内存缓冲区，用于存储先前 *token* 的中间注意力数据，使模型无需在每个 *decode* 步骤重新计算整段对话历史。
* ***LLM Serving Engine*（vLLM、SGLang、TensorRT-LLM）：** 在 GPU 上运行 LLM 的专用服务器软件。***Continuous Batching*** 是这些引擎内部的调度技术，能够在每一个 *token* 步动态加入新请求并移除已完成请求，而无需等待整个 *batch* 全部结束。
* ***PagedAttention*、*RadixAttention* 与 *Automatic Prefix Caching*（*APC*）：** *serving engines* 内部的显存管理技术。***PagedAttention***（vLLM）将 *KV Cache* 划分为固定大小的小块（例如 16 tokens/block）以消除 *VRAM* 碎片浪费。***RadixAttention***（SGLang）与 ***APC*** 将共享的 *prompt* 前缀（例如长系统指令）存储在可复用的块树中，避免重复前缀被重新计算。
* ***Preemption*（抢占）、*Recomputation*（重计算）与 *Swapping*（换出）：** 当引擎在生成中途耗尽空闲 *KV Cache* 块时，***preemption*** 会暂停活跃请求并释放其显存块——要么丢弃 *KV* 数据以便后续***重计算***，要么通过 *PCIe* 将其***换出***（拷贝）到较慢的宿主机 RAM 中。

### B. GPU 遥测与朴素指标为何误导
* ***NVML*（`nvidia-smi`）与 *DCGM*（*Data Center GPU Manager*）：** 用于报告 GPU 健康状况与硬件计数器的 NVIDIA 工具。
  * **`GPU-Util`（`DCGM_FI_DEV_GPU_UTIL`）：** 仅衡量*至少有一个 CUDA kernel 正在运行的时间百分比*——而非 *Tensor Cores* 的忙碌程度。一个因显存带宽阻塞的 *kernel* 仍会报告约 100%。
  * **`DCGM_FI_DEV_SM_ACTIVE` 与 `DCGM_FI_DEV_PIPE_TENSOR_ACTIVE`：** 更深层的硬件计数器，分别衡量处于活跃状态的 *SM* 比例以及 *Tensor Core* 流水线的活跃度。
  * **`DCGM_FI_DEV_FB_USED`：** GPU 上已分配的 *VRAM* 帧缓冲总显存。由于 *serving engines* 在启动时会为 *KV Cache* 预分配一块静态的 `gpu_memory_utilization` 内存池（例如 90% 的 *VRAM*），无论服务器是空闲还是过载，`FB_USED` 都会始终平直地停留在 90%。
* ***ZMQ* / *Ray IPC*：** Python/C++ *serving engines* 用于在 HTTP 服务器与 GPU *worker* 进程之间传递消息的进程间通信（*Inter-Process Communication*）库。

### C. 推理延迟、吞吐与 *SLO* 指标
* ***TTFT*（*Time to First Token*）：** 从请求到达至第一个输出 *token* 生成的总耗时。
* ***ITL*（*Inter-Token Latency*）/ *TPOT*（*Time Per Output Token*）：** 流式输出期间相邻两个连续输出 *token* 之间的时间间隔。
* ***SSE*（*Server-Sent Events*）：** 一种 HTTP 流式传输协议，用于在 *token* 生成时将其逐个推送给客户端。
* ***QPS* 与 *P99*：** ***QPS***（*Queries Per Second*）是请求到达速率；***P99*** 是第 99 百分位延迟（99% 的请求低于该阈值完成）。
* ***SLA* / *SLO*、错误预算（*Error Budget*）与燃烧率（*Burn Rate*）：** ***SLA***（服务等级协议）或 ***SLO***（服务等级目标）是一项可靠性目标（例如“99% 的请求满足 $\text{TTFT} \le 500\text{ ms}$”）。**错误预算**是允许的失败率（$1 - 0.99 = 1\%$）。***Burn rate*** 衡量该预算相对于目标的消耗速度（燃烧率为 `6.0` 表示错误发生速度是允许上限的 6 倍）。
* **引擎 `/metrics` 信号：** 由 vLLM/SGLang 暴露的应用层计数器：
  * **`num_requests_waiting`（`vllm:num_requests_waiting` / `sglang:num_queue_reqs`）：** 已排队等待 *KV Cache* 块或 *prefill* 预算（`max_num_batched_tokens`）而尚未被调度的请求数。
  * **`num_requests_running`：** 当前在 *decode batch* 中处于活跃状态的请求数。
  * **`gpu_cache_usage_perc`：** 当前已被占用的逻辑 *PagedAttention* *KV* 块比例（与静态 `FB_USED` 不同，它反映真实的显存压力）。

### D. Kubernetes、监控与 *Autoscaling* 控制理论
* **无状态微服务（*Stateless Microservices*，REST API、gRPC）：** 不在请求间保留状态内存、能够随 CPU 或 RAM 干净扩展的传统 Web 服务。
* **Kubernetes 原语：**
  * ***Pod*、*Deployment* 与 *ReplicaSet*：** ***Pod*** 是 Kubernetes 中最小的可部署单元（包含一个或多个容器）；***ReplicaSet*** 维持目标数量的相同 *Pod*；***Deployment*** 管理 *ReplicaSet* 的更新。
  * **`kubelet`、`kube-scheduler` 与 `cAdvisor`：** `kubelet` 是运行 *Pod* 的节点代理；`kube-scheduler` 将待调度 *Pod* 分配至节点；`cAdvisor` 采集容器 CPU/RAM 使用量（`cpu_usage_seconds_total / cpu_quota`、`container_memory_working_set_bytes`）。
  * ***CRD*（*Custom Resource Definition*）：** 向 Kubernetes API 添加新对象类型的扩展机制。
  * ***Karpenter* / *Cluster Autoscaler* 与 `nvidia.com/gpu` *Device Plugin*：** 节点级自动扩缩器，每当 *Pod* 因等待由 NVIDIA *device plugin* 注册的 GPU 而卡在 `Pending` 状态时，即供应新的云端 GPU 虚拟机（例如 AWS `g6e` 或 `p5`）。
  * ***AI Gateway* / Envoy 负载均衡器：** 使用 **least-queue**（最少队列）或 **prefix-aware**（前缀感知）策略将入站请求路由至健康 *Pod* 的智能反向代理。
* **Prometheus、VictoriaMetrics、*PromQL* 与 *Recording Rules*：** 以固定 `scrape_interval`（例如 5 秒）**抓取（*scrape*）** `/metrics` 端点的时序监控数据库。***PromQL*** 是用于聚合这些指标的查询语言，而 ***recording rules*** 则用于预计算复杂的 *PromQL* 表达式。
* **Kubernetes *HPA*（*Horizontal Pod Autoscaler*）：** 原生控制器，使用基础 CPU/RAM（`metrics.k8s.io`）或外部指标（`external.metrics.k8s.io`）对 *Pod* 数量进行扩缩容。
* ***KEDA*（*Kubernetes Event-Driven Autoscaling*）：** 一个附加组件（`keda-operator` + `keda-metrics-apiserver`），通过 `ScaledObject` *CRD* 配置，将 *PromQL* 查询结果送入 *HPA*，并增加**缩容至零（*scale-to-zero*）**能力（`0 <-> 1` 副本，可选由 ***KEDA HTTP Add-on*** 触发）。
* **控制论保护机制：**
  * **稀释陷阱（*Dilution Trap*）：** 当新启动的 *Pod* 以 `0%` 负载加入集群时，跨 *Pod* 的 `avg()` 指标会突然下跌，误导 *HPA* 以为负载已消退并过早缩容。
  * **稳定窗口（`stabilizationWindowSeconds`）与滞后控制（*Hysteresis* / 施密特触发器 *Schmitt Trigger*）：** 结合等待周期与非对称阈值设计（快速扩容、缓慢缩容）并设置**死区（*deadband* / 保持区间）**，防止频繁上下抖动（***flapping***）以及 *KV Cache* 震荡（*thrashing*）。
  * **`pod-deletion-cost` 与 `preStop`：** 一个 Kubernetes 注解（`controller.kubernetes.io/pod-deletion-cost`），指示 *ReplicaSet* 在缩容时优先删除哪个 *Pod*（成本最低者优先），配合 **`preStop`** 生命周期钩子实现活跃流的优雅排空。

---

## 1. 为何传统基础设施指标对 LLM 完全失效

在传统的无状态微服务（REST API、gRPC *workers*）中，Kubernetes *Horizontal Pod Autoscaler*（*HPA*）依赖宿主机/容器的 **CPU 利用率**（`cpu_usage_seconds_total / cpu_quota`）或**内存工作集**（`container_memory_working_set_bytes`）来推断饱和度。将这些信号——或是来自 `nvidia-smi` / *DCGM* 的朴素 GPU 遥测——套用到 LLM *serving engines*（vLLM、SGLang、TensorRT-LLM）上会导致灾难性的误扩缩容：*Pod* 要么在微不足道的流量下永久保持最大扩容，要么在请求于队列中大量超时时却拒绝扩容。对于习惯在 PyTorch 训练期间看到 `nvidia-smi` 显示 `100%` 利用率并以为 GPU 正在满负荷计算的*data scientist* 而言，推理的行为模式截然不同，因为单序列生成受限于显存带宽而非算术吞吐量。

### 1.1 `GPU-Util` 的幻觉（`NVML utilization.gpu`）

NVIDIA 管理库（*NVML*）指标 `GPU-Util`（由 *DCGM* 导出为 `DCGM_FI_DEV_GPU_UTIL`）**并不**衡量计算饱和度、*Tensor Core* 占用率或 *FLOP* 效率。它仅衡量一个二值采样结果：*在过去一个采样窗口（通常为 166 ms 至 1 s）内，至少有一个 CUDA kernel 在至少一个 Streaming Multiprocessor（SM）上执行的时间百分比*。

以一颗 **NVIDIA H100 SXM**（989 TFLOPS *FP16* / 1,979 TFLOPS *FP8*，3.35 TB/s *HBM3* 带宽）在 **`batch = 1`** *decode* 下服务 **70B *FP8*** 模型（70 GB 权重）为例：

* **每 *token* 浮点运算量：** $\approx 2 \times P = 140\text{ GFLOPs}$。
* **每 *token* *HBM* 流量：** 以约 75% *MBU* 从 3.35 TB/s 读取 70 GB 权重（外加少量 *KV Cache*）耗时：
  $$t_{\text{step}} \approx \frac{70\text{ GB}}{3.35\text{ TB/s} \times 0.75} \approx 27.9\text{ ms}$$
* **实际有效计算利用率（*MFU*）：**
  $$\text{MFU} = \frac{140\text{ GFLOPs} / 0.0279\text{ s}}{1,979,000\text{ GFLOP/s}} = \frac{5.02\text{ TFLOP/s}}{1,979\text{ TFLOP/s}} \approx 0.25\%$$
* **上报的 `GPU-Util`：** 由于矩阵-向量乘法（`GEMV`）*kernels* 在每个 *token* 迭代的整整 27.9 ms 内持续停顿等待 *HBM* 显存事务，GPU 上有 **98–100% 的时间都处于有 *kernel* 活跃的状态**。

因此，**单个 `batch=1` 的流就会把 `GPU-Util` 钉死在 ~100%，而此时 99.75% 的 *Tensor Core* *FLOP* 算力正处于闲置状态**。反过来，在 `batch=64` *decode* 时，`GPU-Util` 读数依然是 ~100%，但吞吐量却提升了近 60 倍！如果 *HPA* 配置为 `GPU-Util > 70%` 时扩容，只要有一个用户发来一条 *prompt*，集群就会立刻扩容至 `maxReplicas`，在几乎没有实际负载的情况下烧掉巨额 GPU 预算。

```text
Batch = 1  Decode:  [Tensor Cores: 0.25% busy] [HBM Bus: 75% busy]  --->  NVML GPU-Util = 99%
Batch = 64 Decode:  [Tensor Cores:  16% busy]  [HBM Bus: 85% busy]  --->  NVML GPU-Util = 100%
Prefill (4K tok):   [Tensor Cores:  55% busy]  [HBM Bus: 30% busy]  --->  NVML GPU-Util = 100%
```

即便是更深层的 *DCGM* 指标如 `DCGM_FI_DEV_SM_ACTIVE` 或 `DCGM_FI_DEV_PIPE_TENSOR_ACTIVE`，也无法作为独立的 *autoscaling* 触发器：
* `SM_ACTIVE` 在 *memory-bound* *decode* 期间依然饱和（`batch=1` 会在全部 132 个 H100 *SM* 上启动线程块以执行并行归约）。
* `PIPE_TENSOR_ACTIVE` 在 *compute-bound* *prefill* 期间飙升（`40–70%`），而在 *decode* 期间跌至接近零（`<5%`）——这意味着一个 *KV Cache* 已彻底耗尽、正同时运行 100 条 *decode* 流的 *Pod* 反而会报告*极低*的 *Tensor Core* 利用率！

### 1.2 静态 *VRAM* 预分配使显存指标彻底失效

现代 *serving engines* 实现了 ***PagedAttention***（vLLM）或 ***RadixAttention***（SGLang）。在进程启动时，引擎会在加载模型权重与 *CUDA* 上下文后测量剩余可用 GPU *VRAM*，然后**立即分配一块单体连续的 *KV Cache* 内存池**，覆盖 `gpu_memory_utilization`（通常为 `0.90`，即总 *VRAM* 的 90%）。

对于一张运行 35 GB 模型且设置 `gpu_memory_utilization = 0.90` 的 80 GB H100：
* **在 0 个并发请求（完全空闲）时：** `DCGM_FI_DEV_FB_USED` = **72.0 GB (90%)**。
* **在 100 个并发请求（*KV Cache* 99% 满载、请求开始失败/被抢占）时：** `DCGM_FI_DEV_FB_USED` = **72.0 GB (90%)**。

在 Kubernetes `kubelet`、`cAdvisor` 和 *DCGM exporter* 眼中，GPU 显存利用率从生到死都是一条固定在 90% 的水平直线。

### 1.3 宿主机 CPU 利用率与 GPU 饱和度解耦

*serving engine* 的 Python/C++ 调度器与 HTTP API 服务器通常消耗 1–3 个宿主机 CPU 核心，用于请求解析、*tokenization*、*detokenization* 以及 *ZMQ*/*Ray IPC*。无论 GPU 正在运行 1 个还是 150 个并发 *decode* 请求，宿主机 CPU 利用率都会保持在相对较低的水平（例如 8 核 *Pod* 限额的 15–35%），除非 *tokenization* 本身在超长 *prompt* 上遇到瓶颈。更糟糕的是，如果请求因等待引擎内部队列中的 *KV* 块而停滞，CPU 利用率会骤降至接近 0%——导致基于 CPU 的 *HPA* 在系统最过载的时刻反而执行**缩容**！

| 指标来源 | 空闲时上报值 | `batch=1` 时上报值 | *KV* 饱和（过载）时上报值 | 对 LLM *HPA* 的评价 |
| :--- | :--- | :--- | :--- | :--- |
| **NVML `GPU-Util`** | 0% | 95–100% | 100% | **无用**（在 `batch=1` 即饱和） |
| **DCGM `FB_USED`（*VRAM*）** | 90% | 90% | 90% | **无用**（静态内存池预分配） |
| **DCGM `TENSOR_ACTIVE`** | 0% | < 2% | ~5%（*decode*）/ 60%（*prefill*） | **误导**（对 *KV* 耗尽完全盲区） |
| ***Pod* CPU 利用率** | ~5% | ~12% | ~15–25%（阻塞时下跌） | **危险**（在队列阻塞时反而缩容） |

---

## 2. 真正的推理级 *Autoscaling* 信号

有效的 LLM *autoscaling* 需要直接从 *serving engine* 的 `/metrics` Prometheus 端点抓取**应用层遥测数据**，因为只有引擎自身的块管理器与 *continuous batching* 调度器才知道真实的剩余容量（正如 `nvidia-smi` 无法看到 Python `queue.Queue` 或 PyTorch 张量池有多满一样）。

### 2.1 请求队列深度与排队 *Prefill Tokens*

衡量过载的首要先行指标是等待队列：
* **`vllm:num_requests_waiting`**（或 SGLang 的 `sglang:num_queue_reqs`）：已通过 HTTP 准入、但因 *KV Cache* 块不足或 *prefill token* 预算限制（`max_num_batched_tokens`）而**尚未被调度**进活跃 `RUNNING` *batch* 的请求整数计数。
* **为何仅看请求数存在盲区（待处理 *Prefill Tokens*）：** 一个排队的 64,000 *token* 请求所消耗的 *prefill* 算力大约是 128 *token* 对话轮次的 $500\times$（二次方注意力计算量更是超过 $500\times$），且占用的 *KV Cache* 块也是 $500\times$。
  * 更优信号：**总排队 *prefill tokens* 数**（$\sum_{r \in \text{WAITING}} L_{\text{prompt}}(r)$），通过自定义 *gateway*/*sidecar* 仪表盘指标或引擎队列 *token* 指标导出。
  * 当 `num_requests_waiting > 0` 时，**每一个新到达请求的 *TTFT* 都会严格增加相当于整个队列排空时间的延迟**。

### 2.2 *KV Cache* 块饱和度（`gpu_cache_usage_perc`）

与 `FB_USED` 不同，引擎会精确追踪预分配 *PagedAttention* 块表的逻辑占用率：
$$\text{gpu\_cache\_usage\_perc} = \frac{N_{\text{blocks\_allocated\_or\_pinned}}}{N_{\text{blocks\_total}}}$$
*（注：开启 Automatic Prefix Caching 后，未被当前请求引用的已缓存前缀块是可被淘汰的，不应计入硬分配压力；引擎会暴露活跃/不可淘汰块的使用率，或明确区分已缓存块与活跃块）。*

***KV* 饱和悬崖（为何等到 95% 再扩容为时已晚）：**
1. 假设某副本拥有 10,000 个 *KV* 块（每块 16 *tokens* = 160,000 *tokens* 容量），当前利用率已达 **85%**（40 条活跃 *decode* 序列共占用了 8,500 个块）。
2. 每条序列以约 50 tokens/s 的速度生成，每条序列每分钟约消耗 $\sim 3.1\text{ blocks/s}$ $\implies$ 整个活跃 *batch* 合计以 $124\text{ blocks/s}$ 的速度增长 *KV* 占用！
3. 剩余的 1,500 个块将在 **12 秒**内填满——即便此时没有任何新请求到达。
4. 一旦 `free_blocks == 0`，调度器就会执行 ***preemption***：驱逐最近到达的 `RUNNING` 序列并释放其 *KV* 块（要么丢弃 *KV Cache* 以便后续***重计算***，要么通过 *PCIe* 将块***换出***至宿主机 RAM）。这两种处理都会使尾部 *TTFT* 和 *ITL* 暴涨 5x–20x，且换出操作占用的 *PCIe* 带宽会拖慢整个 *batch*。

因此，**`gpu_cache_usage_perc` 的目标阈值必须设定在 `0.65–0.75` 左右**，以便为在途 *decode* 膨胀与 *cold-start* 供应延迟留出结构性缓冲。

### 2.3 活跃 *Batch* 并发数与 *Token* 吞吐量

* **`vllm:num_requests_running`**：当前共享 *decode* 步的活跃序列数。当 *prompt* 很短时（此时 *KV Cache* 占用可能低于 30%，但 `B = 256` 已开始因计算/注意力开销导致 *ITL* 恶化），该指标可作为极佳的辅助保护信号。
* ***Token* 生成速率 vs. *Prefill* 速率**：`rate(vllm:generation_tokens_total[1m])` 与 `rate(vllm:prompt_tokens_total[1m])`。将到达 *token* 速率与单副本最大可持续吞吐量对比，可实现预测性容量规划。

### 2.4 *SLO* 错误预算燃烧率（*TTFT* 与 *ITL*）

队列深度与 *KV* 使用率只是**代理（*proxy*）**指标；真正的业务契约是延迟：
* ***TTFT*（首 *Token* 时间）：** `vllm:time_to_first_token_seconds_bucket`
* ***ITL* / *TPOT*（*Token* 间延迟）：** `vllm:time_per_output_token_seconds_bucket`

在生产级 *FinOps* 系统中，我们不会直接依据原始 *P99* 延迟来扩缩容（因为在低 *QPS* 下噪声极大——5 个请求里有 1 个慢请求就会让 *P99* 飙升），而是计算**多窗口 *SLO* 燃烧率（*burn rate*）**：

$$\text{ErrorRate}(W) = 1 - \frac{\sum_{\text{pod}} \text{increase}(\text{ttft\_bucket}\{\text{le}="0.5"\}[W])}{\sum_{\text{pod}} \text{increase}(\text{ttft\_count}[W])}$$

$$\text{BurnRate}(W) = \frac{\text{ErrorRate}(W)}{1 - \text{SLO}_{\text{target}}}$$

举例而言，若 *SLA* 保证 **99.0% 的请求达成 $\text{TTFT} \le 500\text{ ms}$**（$\text{错误预算} = 1 - 0.99 = 0.01$），而在 2 分钟窗口内有 6% 的请求超过了 500 ms，则燃烧率为 $\frac{0.06}{0.01} = 6.0$。当 $\text{BurnRate}(2\text{m}) > 3.0$ 时触发扩容，能够捕捉到那些 *KV Cache* 看似健康（如 55%）且队列很短、但长上下文 *prefill* 因计算饱和而违背 *TTFT* *SLO* 的场景。

---

## 3. 基于 *KEDA*（*Kubernetes Event-Driven Autoscaling*）的自动扩缩容

原生 Kubernetes *HPA* 原生仅能理解 CPU/内存（`metrics.k8s.io`）；自定义/外部指标需要额外布署指标适配器。***KEDA*** 优雅地解决了这一问题：它同时充当指标采集/求值器与外部指标服务器（`external.metrics.k8s.io`）来驱动底层 Kubernetes *HPA*，同时还补充了原生 *HPA*（`minReplicas >= 1`）所欠缺的**缩容至零（`0 -> N` 与 `N -> 0`）**支持。

### 3.1 *KEDA* 组件架构与控制回路

1. **引擎 `/metrics` 端点：** 每个 vLLM/SGLang *Pod* 在 `8000` 端口暴露 Prometheus 指标。
2. **Prometheus / VictoriaMetrics：** 每 5–10 秒抓取一次 *Pod*（`scrape_interval: 5s`——标准 30–60 秒抓取间隔对突发 LLM 流量来说远远太慢）。
3. ***KEDA Operator*（`keda-operator`）：** 监听 `ScaledObject` *CRD*。每隔 `pollingInterval`（例如 `10s`），它决定是否激活（通过 HTTP add-on 或 *gateway* 唤醒信号实现 `0 <-> 1` 副本），并为 `1 <-> maxReplicas` 注册一个 *HPA* 对象。
4. ***KEDA Metrics APIServer*（`keda-metrics-apiserver`）：** 将来自 Prometheus 的 *PromQL* 查询结果提供给 Kubernetes `kube-controller-manager` 的 *HPA* 循环（该循环每 `--horizontal-pod-autoscaler-sync-period` 运行一次，默认为 `15s`）。
5. ***Kube-Scheduler* 与 *Karpenter* / *Cluster Autoscaler*：** 当 *HPA* 增加 `spec.replicas` 时，新创建的 `Pod` 对象进入 `Pending`（`Insufficient nvidia.com/gpu`）状态，进而触发 *Karpenter* 供应 GPU 节点。

### 3.2 生产级 *KEDA* `ScaledObject` 规约

下面是一个结合了 ***KV Cache* 压力**、**排队 *prefill* 压力**与 ***TTFT SLO* 燃烧率**的多信号 `ScaledObject` 配置：

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: llama3-70b-autoscaler
  namespace: inference
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-llama3-70b
  pollingInterval: 10          # KEDA 每 10 秒检查一次激活状态并暴露指标
  cooldownPeriod: 300          # 从 1 缩容至 0 前等待 5 分钟
  minReplicaCount: 1           # 仅在配合 KEDA HTTP Add-on 或冷启动 < 20s 时设为 0
  maxReplicaCount: 16
  fallback:
    failureThreshold: 3
    replicas: 4                # Prometheus 不可达时的安全兜底副本数
  advanced:
    restoreToOriginalReplicaCount: false
    horizontalPodAutoscalerConfig:
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 15
          policies:
            - type: Percent
              value: 100       # 允许在突发流量期间快速将集群规模翻倍
              periodSeconds: 30
            - type: Pods
              value: 4         # 或每 30 秒最多增加 4 个副本
              periodSeconds: 30
          selectPolicy: Max
        scaleDown:
          stabilizationWindowSeconds: 420   # 7 分钟滞后保护窗口，防止抖动
          policies:
            - type: Pods
              value: 1         # 每 120 秒最多排空下线 1 个副本
              periodSeconds: 120
          selectPolicy: Min
  triggers:
    # 信号 1：PagedAttention KV Cache 饱和度（每 Pod 目标 <= 70%）
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_kv_cache_usage_avg
        query: |
          avg(vllm:gpu_cache_usage_perc{namespace="inference", deployment="vllm-llama3-70b"})
        threshold: "0.70"
        activationThreshold: "0.05"
    # 信号 2：等待请求队列深度（每 Pod 目标 <= 2 个等待请求）
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_num_requests_waiting_avg
        query: |
          avg(vllm:num_requests_waiting{namespace="inference", deployment="vllm-llama3-70b"})
        threshold: "2"
    # 信号 3：TTFT 500ms SLO 燃烧率（99% SLO -> 错误预算 0.01）
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_ttft_slo_burn_rate
        query: |
          (
            1 - (
              sum(rate(vllm:time_to_first_token_seconds_bucket{deployment="vllm-llama3-70b",le="0.5"}[2m]))
              / clamp_min(sum(rate(vllm:time_to_first_token_seconds_count{deployment="vllm-llama3-70b"}[2m])), 0.001)
            )
          ) / 0.01
        threshold: "3.0"
```

### 3.3 *HPA* 扩缩容数学与“稀释陷阱（*Dilution Trap*）”

对于每个触发器，Kubernetes *HPA* 按以下公式计算期望副本数：
$$\text{desiredReplicas}_i = \left\lceil \text{currentReadyReplicas} \times \frac{\text{currentMetricValue}_i}{\text{desiredThreshold}_i} \right\rceil$$
并在所有触发器中取 $\max_i(\text{desiredReplicas}_i)$。

**边界情况 —— 指标稀释振荡陷阱：**
假设 `currentReadyReplicas = 2`，两个 *Pod* 的 `gpu_cache_usage_perc` 均为 `0.85`，且 `threshold = 0.70`：
$$\text{desiredReplicas} = \left\lceil 2 \times \frac{0.85}{0.70} \right\rceil = \lceil 2.43 \rceil = 3$$
现在 3 号 *Pod* 启动完成并转为 `Ready`，但其 *KV Cache* 使用率为 `0.00`（因为负载均衡器尚未将足够多的长周期 *decode* 会话路由给它）。此时立即发生：
* `avg(gpu_cache_usage_perc)` 跌至 $(0.85 + 0.85 + 0.00)/3 = 0.567$。
* *HPA* 重新计算：$\lceil 3 \times \frac{0.567}{0.70} \rceil = \lceil 2.43 \rceil = 3$（从 2 扩到 3 时还安全，**但是**如果 1–2 号 *Pod* 上的流量略微回落到 `0.75`，平均值变为 $(0.75 + 0.75 + 0)/3 = 0.50$，得出 $\lceil 3 \times 0.50 / 0.70 \rceil = \lceil 2.14 \rceil = 3$；而当回落到 `0.68` 时，平均值变成 $0.453 \implies \lceil 1.94 \rceil = 2$，直接触发过早缩容！）。
* 反之，如果因 *sticky*/*prefix* 路由导致某一个 *Pod* 的 `num_requests_waiting = 12`，而另外 3 个 *Pod* 为 `0`，`avg()` 会给出 `3`，低估热点压力；而使用 `max()` 则能在局部不均衡时依然触发扩容。使用配合 `metricType: Value` 的 **`sum(metric)`**（此时 *HPA* 直接计算 `sum / target_per_pod`，而不是乘以 `ReadyPods * avg`）可以彻底消除新 *Pod* 以零温负载加入时的稀释效应。

---

## 4. 控制理论：稳定窗口、滞后控制与队列排空物理机制

扩缩 GPU *Pod* 本质上比扩缩 CPU *Pod* 困难得多，因为**执行延迟（$T_{\text{cold}}$）长达 30 至 180 秒**，而流量突发往往发生在 **1 至 5 秒**内。

### 4.1 供应滞后与余量规划（队列积压数学）

设：
* $\lambda$：入站 *token* 到达速率（tokens/s）。
* $\mu$：单副本可持续 *token* 服务速率（tokens/s）。
* $N$：当前活跃副本数。
* $T_{\text{cold}}$：从指标越限到新 *Pod* 服务出第一个 *token* 的端到端耗时（抓取延迟 + *HPA* 同步 + 节点启动 + 权重流式加载 + *CUDA Graph* 捕获）。

在满足 $\lambda > N \cdot \mu$ 的阶跃式流量激增期间，系统在等待扩容完成的过程中会积压待处理量 $Q$：
$$Q_{\text{accumulated}} = (\lambda - N \cdot \mu) \cdot T_{\text{cold}}$$

假设当前有 $N = 2$ 个副本（每副本 $\mu = 1,500$ tok/s $\implies$ 总容量 3,000 tok/s），流量突然跃升至 $\lambda = 4,500$ tok/s，且 $T_{\text{cold}} = 60\text{ s}$：
$$Q_{\text{accumulated}} = (4,500 - 3,000) \times 60 = 90,000\text{ tokens}$$
如果 *HPA* 等到 *KV Cache* 达到 `0.95` 才触发扩容（假设此时仅剩 20,000 *tokens* 的空闲 *KV* 空间），集群在 60 秒启动期内就会遭受 **70,000 *tokens* 的抢占/拒接**！相反，通过将扩容阈值设为 `0.70`（或利用第 02 章的技术将 $T_{\text{cold}}$ 从 180s 压缩至 15s），集群就能在不违反 *TTFT SLO* 的前提下吸收这波突发流量。

### 4.2 非对称滞后控制（施密特触发器模式）

由于 *KV Cache* 会话具有有状态且长生命周期的特征（例如单次生成 10–60 秒，或长达数分钟的前缀缓存），激进缩容会导致***KV Cache* 震荡（*thrashing*）**与 *cold-start* 震荡：
* **快速扩容（*Fast Scale-Out*）：** `stabilizationWindowSeconds: 0–15s`。若抓取间隔存在波动，可在 *PromQL* 中使用 `max_over_time(...[30s])`，防止瞬时下跌取消本应发生的扩容。
* **缓慢缩容（*Slow Scale-In*）：** `stabilizationWindowSeconds: 300–600s`（5–10 分钟）+ 严格步进缩容（每 2 分钟最多 1 个 *Pod*）。此外，只有当**所有**压力信号均处于低位时，副本才应具备缩容资格——在多个触发器上执行 *HPA* `max()` 天然满足这一要求（只要 *KV Cache* > 目标值、*或* 队列 > 目标值、*或* 燃烧率 > 目标值，*HPA* 都会拒绝缩容；Kubernetes *HPA* 默认还在目标值周围强制执行 $\pm 10\%$ 的容差死区）。
* **基于 *Recording Rules* 的双阈值滞后控制：** 若需要更宽的死区（例如在 `0.75` 以上扩容、在 `0.40` 至 `0.75` 之间保持不变、仅在低于 `0.40` 时缩容），可将 *PromQL* 查询封装在实现双阈值钳位的 Prometheus *recording rule* 中，使 *HPA* 仅在需要扩容时看到 `>= 1.0`，仅在持续深度空闲时才看到 `< 0.8`。

### 4.3 缩容目标选择与 *Pod* 删除成本

默认情况下，Kubernetes *ReplicaSet* 缩容会优先删除未就绪的 *Pod*、其次是容器数最少的 *Pod*、然后是最新创建的 *Pod*——这可能会误杀一个正持有 50 GB 热门 *Automatic Prefix Cache* 或 40 条活跃 32K-*token* *SSE* 流的 *Pod*！
* 通过轻量级 *sidecar* 或指标控制器动态设置 `controller.kubernetes.io/pod-deletion-cost`：
  $$\text{deletion\_cost} = (\text{active\_requests} \times 1000) + \text{round}(\text{prefix\_cache\_hit\_rate} \times 500)$$
  Kubernetes 会优先删除删除成本**最低**的 *Pod*（先清理空闲/最冷的 *Pod*），从而保护活跃流与温热的前缀缓存。

---

## 5. 端到端架构与扩缩容时序

### 5.1 *KEDA* 指标抓取与扩缩容控制回路

```mermaid
flowchart TD
    P1["vLLM Pod 1 (/metrics: KV=82%, Wait=6)"] -->|"5s 间隔抓取"| PROM["Prometheus / VictoriaMetrics"]
    P2["vLLM Pod 2 (/metrics: KV=79%, Wait=4)"] -->|"5s 间隔抓取"| PROM

    PROM -->|"PromQL 触发器 (KV, Waiting Tokens, TTFT Burn)"| KEDA["KEDA Operator 与 Metrics API Server"]
    KEDA -->|"external.metrics.k8s.io"| HPA["Kubernetes HPA 控制器 (15s 同步 + Hysteresis)"]

    HPA -->|"desiredReplicas = max(KV, Wait, Burn)"| DEP["Deployment / ReplicaSet (2 -> 4 Pods)"]
    DEP -->|"Pending GPU Pods"| KARP["Karpenter / Cluster Autoscaler"]
    KARP -->|"供应 GPU 节点 (g6e / p5)"| CLOUD["云厂商 API"]

    CLOUD -->|"节点 Ready + GPU Device Plugin"| SCHED["kube-scheduler"]
    SCHED -->|"绑定 Pod 3 与 Pod 4"| ENGINE["Pod 3 与 4 预热 (权重 + CUDA Graphs)"]
    ENGINE -->|"Readiness 200 OK"| LB["AI Gateway / Envoy 负载均衡器"]
    LB -->|"路由新 Prefills (Least-Queue / Prefix-Aware)"| P1
    LB -->|"路由新 Prefills"| ENGINE
```

### 5.2 流量激增 -> *KV* 饱和 -> *KEDA* 扩容 -> 队列排空

```mermaid
sequenceDiagram
    participant Clients as "API 客户端"
    participant GW as "AI Gateway / LB"
    participant Pod1 as "vLLM Pod 1-2 (已就绪)"
    participant Prom as "Prometheus"
    participant KEDA as "KEDA + HPA"
    participant Karp as "Karpenter + 云端"
    participant Pod3 as "vLLM Pod 3-4 (新建)"

    Clients->>GW: "突发 3x 流量激增 (长 Prompts)"
    GW->>Pod1: "转发 Prefill + Decode 流"
    Note over Pod1: "KV 块达到 85%，num_requests_waiting 跃升至 18"
    Pod1-->>GW: "TTFT 从 200ms 恶化至 1.4s (SLO Burn > 4x)"

    Prom->>Pod1: "抓取 /metrics (5s 间隔)"
    KEDA->>Prom: "计算 PromQL (avg KV=0.85 > 0.70, Wait=18 > 2)"
    KEDA->>KEDA: "HPA 计算 max(ceil(2*0.85/0.7), ceil(2*18/2)) -> 从 2 扩容至 4"
    KEDA->>Karp: "创建 Pod 3 与 Pod 4 (Pending nvidia.com/gpu)"
    Karp->>Pod3: "供应 Spot/On-Demand GPU 节点 + 流式加载权重"

    Note over Pod1: "余量缓冲 (15% KV) 在 T_cold 期间吸收 decode 膨胀"
    Pod3-->>GW: "Readiness Probe 200 OK (T_cold = 25s)"
    GW->>Pod3: "将新入站请求切换至空闲 KV 队列"
    Pod1-->>Clients: "完成活跃 decode 流，等待队列排空至 0"

    Note over KEDA: "流量回落，KV 降至 30%，Wait=0"
    KEDA->>KEDA: "Hysteresis 保持 420s 稳定窗口后再执行缩容"
    KEDA->>Pod3: "优雅缩容 4 -> 2 (优先删除 pod-deletion-cost 最低者)"
```

---

## 6. 常见失效模式与运维检查清单

| 失效模式 | 根本原因 | 修复方案 |
| :--- | :--- | :--- |
| **扩容前爆发 *Preemption* 风暴** | `gpu_cache_usage_perc` 阈值设得过高（`0.90+`）或 `scrape_interval` 过慢（`60s`）。 | 将阈值降至 `0.65–0.70`，将 Prometheus 抓取间隔设为 `5s`，并将 *HPA* 扩容稳定窗口设为 `0–15s`。 |
| **抖动（每 2 分钟反复扩/缩容）** | `scaleDown.stabilizationWindowSeconds` 过短；新 *Pod* 以 `0%` 负载加入时平均值指标被稀释。 | 将缩容稳定窗口设为 `300–600s`，限制每 120s 最多缩容 1 个 *Pod*，并改用 `sum(metric)` 容量查询。 |
| ***HPA* 对长上下文 *Prefill* 风暴盲视** | 仅根据 `num_requests_waiting` 扩容（例如 2 个各含 100K *tokens* 的请求在计数上显得微不足道）。 | 在 `ScaledObject` 中增加**排队 *prefill tokens*** 触发器与 ***TTFT SLO* 燃烧率**触发器。 |
| **缩容杀掉活跃的 2 分钟 *SSE* 流** | Kubernetes 未检查活跃负载就任意删除最新/最老的 *Pod*。 | 动态更新 `pod-deletion-cost`，并配置优雅排空（`preStop` + 就绪摘除）。 |

---

**导航：** [← 关卡 10 概览](./README.md) | **主题 01 / 05** | [下一篇：*Cold Start* 缓解 →](./02-cold-start-mitigation.md)
