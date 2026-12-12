# 03. *Spot* 编排与高可用韧性

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：*Cold Start* 缓解](./02-cold-start-mitigation.md) | **主题 03 / 05** | [下一篇：推理 *Unit Economics* →](./04-inference-unit-economics.md)

---

云厂商以 60% 至 85% 的折扣出售闲置未用的 GPU 服务器——称为 ***Spot*** 或 ***Preemptible***（可抢占）实例——但它们可能仅提前 30 至 120 秒发出通知便收回这些服务器。本章讲解如何可靠地在 *Spot* GPU 上运行 AI 推理，使得当某台服务器被回收时，活跃的用户流能够干净地完成，或在另一台机器上无缝继续而不发生连接中断。

## 核心概念与基础术语

下文按依赖顺序定义了本文中引用的每一个云端、网络、Kubernetes 与 LLM 机制：

### A. 云端 GPU 容量、定价与区域
* ***COGS*（*Cost of Goods Sold*）与毛利率（*Gross Margin*）：** ***COGS*** 是交付 AI *tokens* 所需的直接基础设施成本；**毛利率**是从营收中扣除 *COGS* 后剩余的利润。
* ***Hyperscalers* 与 *Neoclouds*：** 大型通用云厂商（**AWS**、**GCP**、**Azure**）以及专注于 GPU 的新兴专业云厂商。
* ***On-Demand*、*Reserved Instances* / *Savings Plans* 与 *Spot* / *Preemptible* GPUs：** ***On-Demand***（按需）GPU 按全价租用且无计划性中断。***Reserved Instances* / *Savings Plans*** 为 1–3 年承诺期提供 30–45% 的折扣。***Spot Instances* / *Spot VMs*** 是以 60–85% 折扣出售的富余容量，云厂商可在短时间内随时收回。
* ***Region*、*Availability Zone*（*AZ*）、*GPU SKU* 与 `InsufficientInstanceCapacity`（*ICE*）：** ***Region*** 是一个地理区域（如 `us-east-1`），内部划分为彼此隔离的数据中心，称为**可用区（*AZs*）**（`us-east-1a/b/c`）。***SKU*** 指具体的服务器/GPU 型号（如 AWS `g6e`、`p4d`、`p5`；GCP `a2`、`a3`、`g2`；Azure `ND`、`NC`）。***ICE*** 是当容量池中没有富余 *Spot* GPU 可用时返回的错误。

### B. 中断信号、操作系统信号与 Kubernetes 排空
* ***IMDS* / *IMDSv2*（`169.254.169.254`）、*Metadata Server* 与 *Scheduled Events*：** 每台云虚拟机都在链路本地 IP `169.254.169.254`（或在 GCP 上为 `metadata.google.internal`）暴露一个本地**实例元数据服务（*IMDS*）**。轮询该接口可在 AWS 上提前 120 秒检测到回收通知（***IMDSv2***）、在 GCP 上提前 30 秒检测到（***Metadata Server*** / ***ACPI G2 Soft Off*** 电源信号），或在 Azure 上提前 30 秒检测到（***Scheduled Events***）。
* ***AWS Rebalance Recommendation*、*EventBridge* 与 *SQS*：** 当某个 *Spot* 池面临较高回收风险时，AWS 会在 120 秒倒计时开始*之前*发出的早期预警，通过 ***EventBridge***（事件总线）路由至 ***SQS*** 消息队列。
* ***Karpenter*、`NodePool` 与 *AWS Node Termination Handler*（*NTH*）：** ***Karpenter*** 是一款 Kubernetes 节点自动扩缩器，负责供应替补 GPU 并按 **`weight`**（权重）排定池优先级（例如 *Spot* `weight: 100`，*On-Demand* 兜底 `weight: 10`），随后当 *Spot* 容量恢复时通过 ***descheduler*** 将工作负载**整合（*consolidating*）**回 *Spot*。***NTH*** 是一个监听 *IMDS*/*SQS* 并发起 *graceful draining* 的集群控制器/*DaemonSet*。
* **`kubectl cordon`（`node.spec.unschedulable`）、`SIGTERM`、`SIGKILL` 与 `terminationGracePeriodSeconds`：** ***Cordoning*** 将节点标记为不可调度，使新 *Pod* 不会再落到该节点上。**`SIGTERM`** 是礼貌的 Unix 关停信号；若进程在 **`terminationGracePeriodSeconds`** 之后仍未退出，**`SIGKILL`** 会强制终止进程（在 AWS 上必须设为 `110s`，在 GCP/Azure 上必须设为 `25s`，而不能沿用 Kubernetes 默认的 `30s`）。

### C. 网络、代理与入口切断
* ***TCP Socket*、*TLS* 与 *SSE*（`text/event-stream`）：** ***TCP socket*** 是一条持久化的网络连接（经 ***TLS*** 加密）。***SSE*** 是一种 HTTP 流式传输格式，通过单条长连接将生成的 *tokens* 逐个推送出去。
* **HTTP 状态码（`200`、`502`、`503`）、`EOF` 与 `Retry-After`：** `200 OK` 表示成功；`502 Bad Gateway` / `EOF`（*End-of-File*）表示流传输中途连接断裂；带 `Retry-After: 0` 的 `503 Service Unavailable` 告知代理立即在另一台服务器上重试尚未开始的请求。
* **`readinessProbe`、`EndpointSlice`、`kube-proxy`（`iptables`/`IPVS`）与 *Envoy `xDS`* / *ALB*：** Kubernetes 通过 **`readinessProbe`** 检查 *Pod* 健康状态。当 *Pod* 变为 `NotReady` 时，Kubernetes 更新 **`EndpointSlice`** 记录，并传播至 **`kube-proxy`**（内核 `iptables`/`IPVS` 路由规则）和负载均衡器（***Envoy `xDS`*** 或 AWS ***ALB***）以停止发送新流量。
* **惊群重试风暴（*Thundering-Herd Retry Storm*）：** 一种级联故障，几十个被切断的客户端同时向存活 *Pod* 重试完整 *prompt*，瞬间打满它们的 *KV Cache*。

### D. *Token* 续传与在线 *KV* 状态迁移
* **自回归解码（*Autoregressive Decoding*）、`token_ids`、`max_tokens`、`temperature` 与 RNG `seed`：** LLM 基于所有前置 *tokens*（`token_ids`）每次生成一个 *token*，在达到 `max_tokens` 时停止，其随机性由 `temperature` 与随机数生成器 **`seed`** 控制。
* ***Token-State Continuation*（`event: drain_handoff`）：** 一种由 ***AI Gateway*** 缓存已发送给用户的 *tokens* 的模式；如果 *Spot Pod* 必须提前退出，它会发送 `drain_handoff`，*gateway* 随后在保持客户端 *SSE socket* 不断开的前提下，于健康 *Pod* 上透明地重做 `prompt + emitted_tokens` 的 *prefill*。
* ***GQA*（*Grouped-Query Attention*）、`KV heads` 与 *FP16*：** 一种让多个查询头共享更少 Key/Value 头的注意力设计（`n_kv = 8`），大幅缩小 *FP16*（2 字节/数）*KV Cache* 的显存占用。
* ***GPUDirect RDMA*、*InfiniBand* / *RoCEv2* 与分离式 *KV* 传输（*NIXL* / *Mooncake* / *LMCache*）：** ***RDMA***（*Remote Direct Memory Access*）通过超高速 ***InfiniBand*** 或 ***RoCEv2***（*RDMA over Converged Ethernet*）网络（200 Gbps = 25 GB/s）直接将内存从一台服务器的 GPU *VRAM* 拷贝至另一台服务器，并由 *NIXL*、*Mooncake* 或 *LMCache* 等 *KV* 传输引擎编排。

---

## 1. *Spot* / *Preemptible* GPU 经济学与波动性

对于任何 LLM 推理平台而言，云端 GPU 基础设施都是 *COGS*（销售成本）中占比最大的支出项。*Hyperscalers* 与 *neoclouds* 将富余、未预留的 GPU 容量以 ***Spot Instances*（AWS）**、***Spot VMs*（GCP）** 或 ***Spot Virtual Machines*（Azure）** 的形式大幅打折出售，代价是云厂商保留在短通知期内随时收回 *VM* 的权利。

### 1.1 折扣套利 vs. 中断通知窗口

| 云厂商 | 相比 *On-Demand* 的典型 GPU 折扣 | 中断通知窗口 | 信号机制 |
| :--- | :--- | :--- | :--- |
| **AWS EC2 Spot** | **60% – 75%**（如 `g6e` / `p4d` / `p5`） | **120 秒**硬性通知（+ 更早的 *Rebalance Recommendation*） | *IMDSv2*（`spot/instance-action`）、*EventBridge* -> *SQS* |
| **GCP Spot VMs** | **60% – 85%**（如 `a2` / `a3` / `g2`） | **30 秒**硬性通知 | Metadata（`instance/preempted`）、*ACPI G2 Soft Off*、`SIGTERM` |
| **Azure Spot VMs** | **60% – 80%**（如 `ND` / `NC` 系列） | **30 秒**硬性通知 | *Azure Scheduled Events IMDS*（`scheduledevents`） |

*单位成本示例：* 若一台 8× H100 节点的价格从 ***On-Demand* \$32.00/hr** 降至 ***Spot* \$11.50/hr**（64% 折扣），每百万 *tokens* 的原始算力成本会直接下降 **2.78 倍**——这往往就是负毛利与正毛利之间的全部差距。

### 1.2 朴素 *Spot* 执行为何会摧毁 LLM 可靠性

将传统的无状态微服务 *Spot* 模式直接套用到 LLM 推理引擎上，会引发四种严重故障：
1. **长寿命 *SSE* 流断裂：** 一次活跃的对话或智能体推理生成会在单条有状态的 HTTP `text/event-stream`（*SSE*）*TCP* 连接上持续 10–90 秒。Kubernetes 默认的 `SIGTERM` + 30 秒 `SIGKILL` 会在句子说到一半时直接切断 30–100 条并发用户流。
2. **浪费 *KV Cache* 与 *Prefill* 算力：** 杀掉一个持有 60 GB 温热 *KV* 状态的 *Pod*，会使此前为这些请求执行的所有 *prefill FLOPs* 付诸东流。
3. **惊群重试风暴：** 当 100 条客户端流同时因 HTTP `502/EOF` 失败时，客户端/SDK 会立刻向剩余副本重试完整的 *prompt*——瞬间打爆健康 *Pod* 的 *KV* 饱和度并引发级联抢占！
4. **缓慢的 Kubernetes 端点摘除：** 即使在收到 `SIGTERM` 之后，`kube-proxy` 的 `iptables`/`IPVS` 规则与入口负载均衡器（`Envoy`、`ALB`）仍会在 2–15 秒内继续将*新*到达的请求路由给垂死的 *Pod*，除非显式将其切断。

---

## 2. 云端中断信号检测与控制面钩子

具备韧性的 *Spot* *serving* 取决于能否在 **< 2 秒**内检测到云厂商的回收通知，并立即将**准入切断（*admission cut-off*）**与**执行终止（*execution termination*）**分离。从概念上讲，如果一颗 *Spot* GPU 在生成中途被回收，剩余工作完全可以在另一颗健康 GPU 上恢复，就像调用 `model.generate(input_ids=torch.cat([prompt_ids, generated_ids]))` 一样——既可以在 *gateway* 重新对 *token IDs* 执行 *prefill*，也可以直接通过 *RDMA* 拷贝已计算好的 *KV Cache* 张量。

### 2.1 实例元数据轮询与 *EventBridge* 队列

每家云厂商都会在节点链路本地的实例元数据服务（`169.254.169.254`）中暴露抢占通知：

* **AWS *IMDSv2*：** 每 2 秒轮询一次 `GET http://169.254.169.254/latest/meta-data/spot/instance-action`（需携带 *IMDSv2* 会话令牌）。正常时返回 HTTP `404`；在强制终止前整整 120 秒返回 HTTP `200` 及 JSON `{"action": "terminate", "time": "2026-11-24T21:10:00Z"}`。
  * ***AWS Rebalance Recommendation*：** 轮询 `spot/rebalance-recommendation`（或通过由 ***Karpenter*** 或 ***AWS Node Termination Handler*（*NTH*）** 队列处理模式消费的 ***EventBridge* -> *SQS*** 进行订阅）。当 AWS 检测到某 *Spot* 池回收风险升高时，该信号甚至会在中断通知到来的*数分钟前*触发——让集群在 120 秒排空倒计时开始**之前**就提前启动替补 GPU 节点！
* **GCP *Metadata Server*：** 使用 `wait_for_change=true` 轮询 `GET http://metadata.google.internal/computeMetadata/v1/instance/preempted`（请求头 `Metadata-Flavor: Google`）（挂起的 GET 请求会在状态从 `FALSE` 翻转为 `TRUE` 时瞬时返回，提供完整的 30 秒时间）。
* **Azure *Scheduled Events*：** 轮询 `GET http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01`（请求头 `Metadata: true`），查找 `EventType: "Preempt"`。

### 2.2 收到通知后的 Kubernetes 控制面动作

当 ***Karpenter***（原生 *SQS* 中断处理器）或 ***Node Termination Handler*（*DaemonSet*）** 检测到中断的那一刻：
1. **隔离节点（`kubectl cordon`）：** 将 `node.spec.unschedulable = true` 标记生效，使 `kube-scheduler` 无法再将任何新 *Pod* 调度到该垂死 *VM* 上。
2. **触发替补供应：** *Karpenter* 立即创建替补 GPU 节点（选择当前未在发生回收的替代 *AZ* 或 *GPU SKU*），使 *cold-start* 与排空窗口重叠执行！
3. **通知 *Pod* 排空 *Sidecar* / 就绪端点：** 节点代理并非直接发送 `SIGTERM`（或者即使发送 `SIGTERM`，也确保引擎能干净捕获），而是调用推理 *Pod* 上的本地排空钩子（`POST http://pod-ip:8080/admin/drain`），并配置**较长的 `terminationGracePeriodSeconds`**：
   * AWS（120 秒通知）：设置 `terminationGracePeriodSeconds: 110`。
   * GCP / Azure（30 秒通知）：设置 `terminationGracePeriodSeconds: 25`。

---

## 3. 活跃 *SSE* 连接的 *Graceful Draining* 与状态迁移

一旦 *Pod* 进入 `DRAINING` 状态，两条严格的不变量将支配整个倒计时窗口：**零新请求准入**，以及**零在途 *token* 丢失**。

### 3.1 瞬时入口切断（就绪摘除 + 引擎拒绝）

仅依赖 Kubernetes `SIGTERM` 来将 *Pod* 从 Service `EndpointSlice` 对象中移除会引入危险的 **2–10 秒竞态窗口**：
* `kubelet` 周期性运行 `readinessProbe`（默认 `periodSeconds: 10, failureThreshold: 3` $\implies$ 在 Kubernetes 将该 *Pod* 标记为 `NotReady` 之前就要耗费 **30 秒**！）。
* 即便标记为 `NotReady` 之后，`EndpointSlice` 的更新还必须传播到 `kube-proxy` 或 Envoy *xDS* 端点。

**生产级修复 —— 纵深防御：**
1. **快速就绪探针：** 将 `readinessProbe` 设为 `periodSeconds: 1, failureThreshold: 1, timeoutSeconds: 1`，探测 `/health/ready`。当 `/admin/drain` 被触发（或收到 `SIGTERM`）时，`/health/ready` 在 **< 1 ms** 内翻转为 `503 Service Unavailable`，约 1–2 秒内即可将 *Pod* 从 Envoy/*Gateway* 路由中摘除。
2. **引擎级准入闸门（`503` + `Retry-After: 0`）：** 在那 1–2 秒传播竞态窗口内到达垂死 *Pod* 的任何请求，都会在进入等待队列或执行 *prefill* *之前*被直接拒绝，返回 HTTP `503` 及响应头 `X-Inference-Draining: true`。*AI Gateway* 立即将该未开始的请求透明重试到健康副本上，实现**零 GPU 算力浪费**与 **< 5 ms 重试延迟**。
3. **切勿缓慢关闭空闲 Keep-Alive，切勿直接杀掉活跃 *SSE*：** 确保 Envoy/*Gateway* 能够区分流开始前的 `503` 拒绝（可安全重试）与流传输中途的 `EOF`。

### 3.2 方案 A：排空至自然完成（AWS 120 秒窗口）

对于标准交互式对话/补全工作负载（剩余生成通常为 100–2,000 *tokens*，以 40–80 tokens/s 计算约需 **2 至 50 秒**），**110 秒足以让约 98–99.9% 的活跃 *SSE* 流自然完成**：
* 引擎冻结 `WAITING` 队列（或将等待中的请求拒绝并重新路由回 *gateway*），同时继续推进 `RUNNING` *continuous batch*，直至 `num_requests_running == 0`。
* 由于没有新的 *prefills* 进入该 *Pod*，GPU *batch size* 单调缩小，反而会**加速剩余排空请求的 *ITL***，使它们更快完成！
* 一旦 `active_streams == 0`，引擎立即以状态码 `0` 干净退出，提前释放节点。

### 3.3 方案 B：无缝客户端续传与 *KV* 状态迁移（30 秒窗口 / 长推理）

在 **GCP/Azure（30 秒通知）**上，或者在 **AWS** 上遇到某条智能体/推理请求在距离 `SIGKILL` 仅剩 $T - 10\text{ s}$ 时仍有 4,000+ *tokens* 尚未生成的情况：

#### 模式 1：*Gateway* 缓冲的 *Token* 状态续传（零客户端连接断开）
由于 LLM 自回归解码在给定精确前缀 `prompt + generated_tokens_so_far` 时是确定性/无状态的：
1. **AI Gateway / 编排代理**（负责终结客户端的公网 *TLS*/*SSE* *TCP socket*）会为每条活跃请求缓冲已经流式发送给客户端的 `token_ids`（或文本分块）序列。
2. 在 $T_{\text{deadline}}$（例如 AWS 上距离 `SIGKILL` 前 10 秒，或 GCP 上前 5 秒），正在排空的 *Pod* 发出一条干净的内部控制帧（`event: drain_handoff`，包含 `last_token_id` 与 `finish_reason: "preempted"`）并关闭上游后端连接。
3. *AI Gateway* **保持客户端的下游 *SSE socket* 持续打开**，拼接 `original_prompt + tokens_emitted_so_far`，向一个健康副本派发续传请求（设置 `max_tokens = original_max_tokens - emitted_count` 并保留 `temperature=0` 或 RNG `seed`）。
4. **成本与延迟：** 在一台 H100 *FP8* 副本上重新 *prefill* 一个 4,000 *token* 的上下文仅需 **~100–200 ms**。在终端用户看来，输出流只是轻微停顿了 150 ms 便在句中继续输出，全程没有丢失任何 *token* 或出现 HTTP 错误！

#### 模式 2：基于 *RDMA* / 共享 *NVMe* 的在线 *KV Cache* 块迁移
当上下文极其庞大（**64K–128K *tokens***）时，在目标副本上重新计算 *prefill* 需要 **5–15 秒**，这会在 30 秒 GCP 通知窗口下破坏连续性。
* 借助分离式 *KV* 传输引擎（**基于 *GPUDirect RDMA* 的 *NIXL* / *Mooncake* / *LMCache***）：
  * 在 **Llama-3-70B（8 个 *KV heads* 的 *GQA*，80 层，*FP16*）**上，一个 128K *token* 上下文占用：
    $$2 \times 80 \times 8 \times 128 \times 2\text{ bytes} \times 128{,}000 = 41.94\text{ GB}$$
  * 通过 **200 Gbps *InfiniBand* / *RoCEv2 RDMA*（25 GB/s）**，将整份 128K *KV* 状态直接从垂死 *Spot* GPU 的 *VRAM* 迁移至健康副本的 *VRAM* 仅需 **~1.7 秒**——游刃有余地落在哪怕 30 秒的 GCP 抢占窗口之内！
  * 若使用标准 **10–25 Gbps 以太网（1.2–3.0 GB/s）**，搬运 42 GB 需要 **14–35 秒**——对于 30 秒抢占而言太慢，此时更宜采用 *Token* 状态续传（模式 1），或在更早收到 `Rebalance Recommendation` 时提前向高速共享 *NVMe*/*Redis* 写入检查点。

---

## 4. 混合 *On-Demand* 基座 + *Spot* 突发容量架构

对于严格 *SLA* 等级，生产级推理平台绝不会 100% 运行在 *Spot* 上，因为云厂商会周期性地出现**区域性 *Spot* 容量枯竭（`InsufficientInstanceCapacity`）**，导致整个 *Region* 内零 *Spot* GPU 可用。

### 4.1 三层容量池策略

1. **第一层 —— *On-Demand* / *Reserved* 基座池（占峰值的 20%–40%，覆盖昼夜低谷的 100%）：**
   * 按可预测的 24/7 基础流量谷底设定规模（使基座利用率保持 >75%，最大化 *Reserved Instance* / *Savings Plan* 的 30–45% 折扣）。
   * 永不被抢占；当 *Spot* 容量暂时消失时可瞬间承接流量。
   * **超长上下文会话**或**粘性前缀缓存**的理想归宿，因为这些请求的迁移成本最高。
2. **第二层 —— 多 *AZ* / 多 *SKU* 分散化 *Spot* 突发池（占峰值的 60%–80%）：**
   * **跨 *AZ* 分散：** *Spot* 容量池按 `(Region, AvailabilityZone, InstanceType)` 相互隔离。将 *Karpenter* `NodePool` 配置横跨所有 *AZs*（`us-east-1a/b/c/d`）及多种兼容的 GPU 机型系列（例如 `g6e.12xlarge` [4× L40S]、`p4d.24xlarge` [8× A100]、`p5.48xlarge` [8× H100]，或单卡 `g6e.xlarge` vs `g6e.2xlarge`），可避免单一池耗尽。
   * **跨 *SKU* 等效性说明：** 不同 *GPU SKU* 需要匹配各自的服务配置（例如 70B *FP8* 可运行在 1× H200、2× H100 或 4× L40S 上）。应在统一 *AI Gateway* 路由器背后为每种 *SKU* 系列维护独立的 *Deployment*/*KEDA* 目标，并按延迟/队列深度加权调度，而非将异构 GPU 混入同一个 *Deployment* 中。
3. **第三层 —— 自动 *On-Demand* 溢出兜底（*Spillover*）：**
   * 配置双 *Karpenter* `NodePool` 优先级（或设定 `capacity-type: ["spot", "on-demand"]`，其中 *Spot* 池 `weight: 100`，*On-Demand* 兜底 `weight: 10`）。
   * 若 *Spot* 供应返回 `InsufficientInstanceCapacity`，*Karpenter* 在数秒内自动回落至 *On-Demand*，使 *KEDA* 扩容绝不会卡死在 `Pending` *Pod* 上。一旦 *Spot* 容量恢复，定时运行的 ***descheduler* / *Karpenter consolidation*** 循环会优雅地将 *On-Demand* 突发节点排空并迁回更便宜的 *Spot* 节点。

---

## 5. 架构与抢占时序图

### 5.1 混合 *On-Demand* 基座 + *Spot* 突发容量架构

```mermaid
flowchart TD
    REQ["入站推理流量"] --> GW["AI Gateway (SSE 代理 + 流式 Token 缓冲区)"]

    GW -->|"基线流量 + 有状态长上下文"| OD_POOL["第一层: On-Demand / Reserved 基座池 (始终可用)"]
    GW -->|"弹性突发流量"| SPOT_POOL["第二层: 多 AZ / 多 SKU Spot 池 (便宜 60-80%)"]
    GW -->|"Spot 枯竭兜底"| SPILL["第三层: On-Demand 溢出池 (自动整合回迁)"]

    KEDA["KEDA + HPA (队列 / KV 饱和度)"] -->|"扩容 Pending Pods"| KARP["Karpenter 调度器"]
    KARP -->|"权重 100 (主突发池)"| SPOT_POOL
    KARP -->|"权重 10 (ICE 兜底)"| SPILL

    SQS["AWS EventBridge / SQS + IMDS 轮询器"] -->|"Rebalance 通知 (主动预判)"| KARP
    SQS -->|"120s / 30s 抢占通知"| NTH["Node Termination / Drain 控制器"]
    NTH -->|"Cordon + /admin/drain"| SPOT_POOL
```

### 5.2 *Spot* 抢占通知 -> 就绪摘除 -> 优雅 *SSE* 排空与续传

```mermaid
sequenceDiagram
    participant Cloud as "云端 IMDS / EventBridge"
    participant Drain as "Karpenter / Drain 控制器"
    participant SpotPod as "Spot vLLM Pod"
    participant GW as "AI Gateway (SSE 代理)"
    participant HealthyPod as "健康副本 (On-Demand/Spot)"
    participant Client as "终端用户客户端"

    Client->>GW: "活跃 SSE 流 A (短请求) 与流 B (长推理)"
    GW->>SpotPod: "为 A 和 B 流式生成 tokens"

    Cloud-->>Drain: "T=0s: 抢占通知 (AWS 120s / GCP 30s)"
    par 瞬时切断与主动替补
        Drain->>Drain: "Cordon 节点 + 立即拉起替补 GPU 节点"
        Drain->>SpotPod: "POST /admin/drain (将 /health/ready 翻转为 503)"
    end

    Note over SpotPod: "新入站 POST 请求收到 503 Retry-After:0 并反弹至 HealthyPod"
    SpotPod-->>Client: "T=25s: 流 A 经由 GW 自然完成 (零影响)"

    Note over SpotPod,GW: "T=105s (T-15s 硬截止期限): 流 B 仍在生成"
    SpotPod-->>GW: "发送内部事件: drain_handoff (最后输出的 token)"
    Drain->>SpotPod: "SIGTERM -> 干净退出 (其余流已全部排空)"

    GW->>HealthyPod: "重放 prompt + 流 B 已缓冲 tokens (150ms FP8 prefill)"
    HealthyPod-->>GW: "无缝恢复增量 token 流"
    GW-->>Client: "沿用同一条 SSE TCP socket 继续输出 (客户端零断连)"
```

---

## 6. 运维边界情况与常见陷阱

| 边界情况 | 影响 | 缓解措施 |
| :--- | :--- | :--- |
| **AWS 上 `terminationGracePeriodSeconds` 保留默认 30 s** | `kubelet` 提前 90 秒发送 `SIGKILL`，无谓切断活跃的 *SSE* 流。 | 在 AWS *Spot Pod* 上设为 `terminationGracePeriodSeconds: 110`；在 GCP/Azure 上设为 `25`。 |
| ***Gateway* 对流中途的 HTTP 200 *SSE* 断连盲目重试** | 客户端收到重复的响应开头（例如两遍 `"Sure, here..."`）。 | *Gateway* 缓冲已输出 *token* 计数，并**从精确的字节/*token* 偏移量**无感拼接续传。 |
| **非确定性采样破坏续传语气** | 句中切换随机采样会产生轻微的措辞偏移。 | 传递请求 `seed`，或使用 `prompt + generated_tokens` 无缝续传（实践中几乎不可察觉）。 |
| **单个 *Spot AZ* 内的所有副本同时被回收** | 集群在 30 秒内损失 50% 容量（该 *AZ* 出现 `InsufficientInstanceCapacity`）。 | 分散部署在 $\ge 3$ 个 *AZ* + $\ge 2$ 种 GPU 实例类型，并保留第一层 *On-Demand* 基座。 |

---

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：*Cold Start* 缓解](./02-cold-start-mitigation.md) | **主题 03 / 05** | [下一篇：推理 *Unit Economics* →](./04-inference-unit-economics.md)
