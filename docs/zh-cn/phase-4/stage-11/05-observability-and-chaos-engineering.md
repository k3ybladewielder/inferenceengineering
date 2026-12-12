# 05 — 可观测性与 *Chaos Engineering*

[← 上一篇：04 — 流量控制与可靠性](./04-traffic-control-and-reliability.md) | [关卡 11 概览](./README.md)

---

聚合请求计时器既无法诊断流式 LLM 的卡顿，也无法证明容错机制在真实 GPU 故障下有效工作。本文讲解面向生产级 *AI gateways* 的分阶段推理指标、端到端分布式追踪以及受控故障注入实验。

## 核心概念与基础术语

* ***OpenTelemetry*（*OTel*）、*OTLP*、*Prometheus*、*Tempo*/*Jaeger* 与 *Grafana*：** ***OpenTelemetry*** 是通过 ***OTLP***（OpenTelemetry 协议，通常基于 gRPC）发射指标与链路追踪的厂商中立标准。***Prometheus***（或 ***Mimir***）抓取并存储时序指标；***Tempo*** 与 ***Jaeger*** 存储分布式链路追踪；***Grafana*** 可视化仪表盘并通过 ***Alertmanager*** 路由告警。
* **分阶段推理指标（`TTFT`、`ITL`、`TPOT`、`E2E`、`Goodput`）：** ***TTFT*（*Time to First Token*）**衡量直到第 1 个 *token* 到达的等待时间。***ITL*（*Inter-Token Latency*）**衡量连续 *decode tokens* 之间的每一个单步间隔，暴露流中途冻结。***TPOT*（*Time Per Output Token*）**是单请求平均 *decode* 时间（它会掩盖单步停顿）。***E2E* 延迟**是直到 `EOS`（序列结束）的总时间。***Goodput*** 仅统计*同时*满足 *TTFT* 与 *ITL* ***SLOs***（服务等级目标）的每秒请求数（`req/s`）。
* **队列等待、*Prefill*、*KEDA* 与活跃 *KV* 利用率：** **队列等待时间**是在引擎调度器中等待 GPU ***Tensor Core prefill*** 开始的时间，用于驱动 ***KEDA***（*Kubernetes Event-Driven Autoscaling*）与有界负载溢出。**活跃 *KV* 利用率**追踪 GPU ***HBM*** 中已分配的 *Key-Value* 缓存块；超过 $85\%$ 就有触发 ***KV* 淘汰震荡**（活跃请求被 ***preemption***）或 ***OOM***（显存溢出）的风险。
* **不可加百分位数、*HDR* 直方图与 *Prometheus Native Histograms*：** 百分位数（如 ***P99***）不能跨 *Pod* 求平均——必须先将原始直方图桶计数相加。***HDR*（高动态范围）直方图**与 ***Prometheus Native Histograms*（*DDSketch*）**采用对数/指数分桶，无需手动调桶即可在 $1\text{ ms}$ 至 $100,000\text{ ms}$ 范围内维持 $\le 1\%$ 的相对误差。
* **标签基数（*Label Cardinality*）与 *WAL*：** **标签基数**指唯一指标标签组合的数量；无界 ID（`user_id`、`request_id`）会耗尽 Prometheus RAM 与 ***WAL***（预写日志）I/O。
* **分布式追踪、W3C `traceparent`、*Spans* 与 *RDMA*/*NIXL*：** **分布式追踪**利用标准化的 **W3C `traceparent`** 请求头与 ***OTel GenAI Semantic Conventions***（`gen_ai.*` 属性），将跨 *Gateway*、*Router*、*Prefill*、***RDMA*/*NIXL***（零拷贝 *KV* 传输）与 *Decode workers* 的计时操作（***spans*** 与 ***span events***）串联起来。
* ***Prometheus Exemplars*：** 附着在直方图分桶增量上的采样 `(trace_id, value, timestamp)` 指针，使在 Grafana 中点击一个异常点即可直接跳转至其分布式链路追踪。
* ***Chaos Engineering*、爆炸半径（*Blast Radius*）与故障注入工具：** ***Chaos Engineering*** 在受控**爆炸半径**（如金丝雀流量）内配合自动**错误预算**中止机制测试系统韧性，所用工具包括 ***Chaos Mesh***（`HTTPChaos`）、Linux **`tc netem`**（网络延迟/抖动注入）、`SIGKILL` *Pod* 强杀，以及 **`nvidia-smi`**（将 GPU ***SM*** 频率锁低以模拟**灰故障**）。
* ***SSE*、*TCP RST* 与 *EOF*：** ***SSE*（*Server-Sent Events*）**是 HTTP *token* 流式协议；流中途崩溃会表现为意外的 ***TCP `RST`***（连接重置）或 ***EOF***（文件结束）。

---

## 1. 细粒度 LLM 推理遥测（*OpenTelemetry* 与 *Prometheus*）

传统微服务可观测性仅追踪粗粒度的 `http_requests_total` 与 `http_request_duration_seconds`。对于流式 LLM 推理，聚合请求耗时几乎毫无用处：一条耗时 $4\text{ s}$ 的 $50$-*token* 回复让人觉得系统坏了，而一条耗时 $10\text{ s}$ 的 $1,000$-*token* 回复（$100\text{ tok/s}$）却显得瞬间完成。生产级 *AI Gateways* 与推理引擎必须埋点**分阶段物理指标**。

### 1.1 精确指标定义与测量边界

| 指标 | 精确数学定义 | 测量的物理阶段 | 主要故障诊断 |
| :--- | :--- | :--- | :--- |
| ***TTFT***（首 *Token* 时间） | $t_{\text{first\_non\_empty\_token\_sent}} - t_{\text{request\_received\_at\_gateway}}$ | *Gateway* 开销 + 队列等待 + *Prefill* + 第 1 步 *decode* | 高 *TTFT* 指示**队列积压**、**冷前缀缓存**或 ***compute-bound prefill* 饱和**。 |
| ***ITL***（*Token* 间延迟） | 对所有 $i \ge 2$，$\Delta t_i = t_{\text{token}_i} - t_{\text{token}_{i-1}}$ | 单次自回归 *decode* 迭代 | 捕获**单步停顿**（*KV* 抢占、*chunked-prefill* 干扰、GC 暂停、*RDMA* 抖动）。 |
| ***TPOT***（每输出 *Token* 时间） | $\frac{t_{\text{EOS}} - t_{\text{first\_token}}}{N_{\text{out}} - 1}$ | 单请求平均 *decode* 时间 | 适用于单位成本与平均流式速度；**会掩盖流中途冻结！** |
| ***E2E* 延迟** | $t_{\text{EOS}} - t_{\text{request\_received}} = \text{TTFT} + \sum_{i=2}^{N_{\text{out}}} \text{ITL}_i$ | 完整请求生命周期 | 客户端感知的总完成时间；决定 *worker* 连接占用时长。 |
| **队列等待时间** | $t_{\text{scheduled\_on\_gpu}} - t_{\text{enqueued\_in\_engine}}$ | 调度器积压 | 在 *TTFT* 违反 *SLOs* 之前触发 ***KEDA autoscaling*** 与**有界负载溢出**。 |
| ***Prefill* 持续时间** | $t_{\text{first\_logit\_complete}} - t_{\text{scheduled\_on\_gpu}}$ | 纯 *Tensor Core prefill* 计算 | 隔离出前缀缓存效率与 *prompt* 长度缩放（$O(L)$ / $O(L^2)$）。 |
| ***Token* 吞吐与 *Goodput*** | $\text{tok/s}$（输入与输出分别统计）；***Goodput*** = *同时*满足 $\text{TTFT} \le S_1$ 与 $\text{ITL}_{\text{P99}} \le S_2$ 的 $\text{req/s}$ | 有效集群产出 | 防止以牺牲用户体验为代价通过过载 *batch* 制造虚假的容量提升。 |
| **缓存命中率** | 语义：$\frac{\text{sem\_hits}}{\text{total\_reqs}}$；前缀：$\frac{\text{cached\_prompt\_tokens}}{\text{total\_prompt\_tokens}}$ | *Gateway* 向量命中率与 GPU *Radix*/*APC* 复用 | 验证路由粘性与嵌入阈值健康度。 |
| **活跃 *KV* 利用率** | $\frac{\text{allocated\_kv\_blocks}}{\text{total\_kv\_blocks}}$（+ 抢占计数器） | GPU *HBM* 压力 | 预警即将发生的 ***KV* 淘汰震荡**或 *OOM*/换出停顿（$>85\%$ 告警）。 |

### 1.2 平均值为何撒谎：*ITL* vs. *TPOT* 与尾部百分位数

设想一次 $100$-*token* 生成，其中 $98$ 个 *decode* 步平稳运行在 $20\text{ ms}$，但在第 $50$ 个 *token* 时一个长 *prompt* 触发了一次长达 $2,000\text{ ms}$ 的 *KV Cache* 抢占暂停：
* **平均 *TPOT*：** $\frac{98 \times 20 + 2000}{99} = \mathbf{40.0\text{ ms}}$（$25\text{ tok/s}$ —— 在均值仪表盘上看起来完全健康！）。
* **单步 *ITL P99*：** **$\mathbf{2,000\text{ ms}}$** —— 用户在句子中间经历了长达 2 秒的刺眼卡死！

同理，在 Grafana 中跨 16 个 *Pod* 对 *P99* 延迟求平均（`avg(p99_ttft)`）在数学上是错误的——百分位数不可相加。你必须先跨所有 *Pod* 聚合**原始直方图分桶**（`histogram_quantile(0.99, sum by (le, model) (rate(llm_ttft_seconds_bucket[5m])))`）。

### 1.3 经典分桶直方图 vs. 原生 / *HDR* 直方图

LLM 延迟跨越 **4–5 个数量级**——从 $3\text{ ms}$ 的语义缓存命中到 $45,000\text{ ms}$ 的长推理 *E2E* 轨迹：
* **固定线性分桶失效：** 粗糙分桶（`[0.1, 0.5, 1.0, 5.0, 10.0]`）会彻底毁掉 $<50\text{ ms}$ *ITL* 与缓存命中的分辨率（在 `0` 到 `100 ms` 之间做线性插值会产生巨大的 *P99* 误差），而为每个指标标签增加 100 个细粒度分桶又会撑爆 Prometheus 时序内存。
* ***HDR*（高动态范围）直方图与 *Prometheus Native Histograms*（*DDSketch*）：**
  * ***HDR* 直方图**使用**对数指数 + 有界精度尾数**（如 2–3 位有效数字）编码数值，以极低内存保证在 $1\text{ ms}$ 至 $100,000\text{ ms}$ 范围内一致实现 **$\le 1\%$ 相对误差**。
  * ***Prometheus Native Histograms***（稀疏指数分桶）消除了抓取期手工调桶的负担，并支持无插值失真的精确跨 *Pod* 合并。

### 1.4 标签基数卫生规范

每一个唯一的标签组合都会创建一个独立的 Prometheus 时间序列（占用约 ~3 KB RAM + *WAL* 刷写开销）：
* **允许（有界基数）：** `model`、`tier`、`region`、`replica_pool`、`cache_status`（`hit_l1`、`hit_semantic`、`miss`）、`finish_reason`（`stop`、`length`、`error`、`cancelled`）。
* **严禁放入指标（无界基数）：** `request_id`、`trace_id`、`user_id`、`session_id`、`prompt_hash`。把 `user_id` 放到一个 30 桶的直方图上，只要有 $10^5$ 个用户就会制造 **$3 \times 10^6$ 条时间序列**，直接打崩 Prometheus！高基数标识符必须严格放进 ***OpenTelemetry Traces*** 与 ***Prometheus Exemplars*** 中。

---

## 2. 贯穿 *Gateway* → *Router* → *Prefill* → *Decode* 的分布式追踪

当单个请求遭遇 $4.2\text{ s}$ 的 *P99 TTFT* 尖峰时，指标只告诉你*发生*了尖峰；**分布式追踪**则告诉你这 4.2 秒究竟耗在了流水线的*哪一处*——就像 `torch.profiler` 将慢速训练步拆解为 DataLoader 等待、CPU 派发与 *CUDA kernel* 时间一样：

### 2.1 端到端 W3C `traceparent` 上下文传播

*AI Gateway* 在入口处注入 **W3C Trace Context** 请求头（`traceparent: 00-<128bit-trace-id>-<64bit-span-id>-01`）并将其传播至每一跳——包括**跨分离式 *Prefill* $\to$ *RDMA*/*NIXL KV* 传输 $\to$ *Decode workers***（通过将 `traceparent` 附着到 *KV* 传输控制面 RPC 元数据中实现！）：

1. `gateway.ingress`（根 *Span*）
   * `gateway.rate_limit.reserve`（`token_est`, `tpm_remaining`）
   * `gateway.semantic_cache.lookup`（`embed_ms`, `hnsw_ms`, `top_cosine`, `guardrail_result`）
   * `gateway.dynamic_router`（`classifier_ms`, `p_frontier`, `selected_tier`）
   * `gateway.prefix_lb`（`matched_prefix_tokens`, `target_replica`, `spillover_triggered`）
2. `engine.prefill`（服务端/生产者 *Span*）
   * `engine.scheduler.queue_wait`（`queue_depth`, `pending_prefill_tokens`）
   * `engine.prefill.forward`（`kv_cache_hit_tokens`, `computed_tokens`）
   * `engine.kv_transfer.rdma`（`bytes_transferred`, `nic_bw_gbps`）*（在分离式集群中）*
3. `engine.decode`（消费者/流式 *Span*）
   * *Span Event*：`gen_ai.first_token`（精确标记 *TTFT* 边界！）
   * *Span Event*：`gen_ai.fallback_triggered` / `gen_ai.itl_stall`（若 $\Delta t_i > 250\text{ ms}$）
   * 属性（*OTel GenAI Semantic Conventions*）：`gen_ai.system`、`gen_ai.request.model`、`gen_ai.usage.input_tokens`、`gen_ai.usage.output_tokens`、`gen_ai.response.finish_reasons`。

### 2.2 *Prometheus Exemplars*（打通指标与链路追踪）

当某个请求超过 *SLO* 阈值时（或通过蓄水池采样），***Exemplar*** 会把采样的 `(trace_id, value, timestamp)` 元组直接附着到 Prometheus 直方图分桶增量上。在 Grafana 中点击 ***P99 TTFT* 热力图**上的一个异常点，即可直接跳进对应的 Jaeger/Tempo 分布式链路，清楚看到 `prefill-pod-07` 上出现了 `queue_wait = 3,850 ms`！

---

## 3. 可观测性与 *Chaos Engineering* 架构

```mermaid
flowchart TD
    Client["客户端流量 + 合成探测"] --> GW["AI Gateway (OTel SDK + Chaos 过滤器)"]
    ChaosCtrl["Chaos 控制器 (Chaos Mesh / 故障策略)"] -.->|"1. HTTP 503 风暴"| GW
    ChaosCtrl -.->|"2. tc netem 延迟 / 抖动"| Net["Gateway <-> 副本网络"]
    ChaosCtrl -.->|"3. SIGKILL / OOM Pod 强杀"| P1["Prefill / Decode 副本 1"]
    ChaosCtrl -.->|"4. nvidia-smi 锁频降频"| P2["副本 2 (灰故障)"]

    GW -->|"W3C traceparent"| Net
    Net --> P1
    Net --> P2

    GW -->|"OTLP gRPC 链路 + 指标"| Col["OTel Collector"]
    P1 -->|"OTLP + /metrics"| Col
    P2 -->|"OTLP + /metrics"| Col

    Col -->|"Exemplars + Native Histograms"| Prom["Prometheus / Mimir"]
    Col -->|"完整 Span 树"| Tempo["Tempo / Jaeger 追踪存储"]
    Prom --> Graf["Grafana SLO 仪表盘 + Alertmanager"]
    Tempo --> Graf
```

---

## 4. 面向 LLM 推理韧性的 *Chaos Engineering*

*Chaos Engineering* 是在**受控爆炸半径内对分布式系统开展实验**的工程学科，用于在真实线上事故暴露出超时配置错误或重试风暴之前，实证容错机制（*circuit breakers*、有界负载溢出、流中途续传 *fallback*、*KEDA autoscaling*）在真实故障物理条件下确实有效。

### 4.1 混沌实验协议（安全不变量）
每一次混沌实验都遵循四项严格控制：
1. **稳态假设（*Steady-State Hypothesis*）：** 在注入前量化正常行为（例如：*“在 200 RPS 混合负载下，Goodput $\ge 99.5\%$，P99 TTFT $\le 1.2\text{ s}$，P99 ITL $\le 80\text{ ms}$，零跨租户泄露。”*）。
2. **爆炸半径收敛：** 仅针对镜像真实流量的专用预发布影子集群，或单个可用区内严格划定的金丝雀切片（`x-chaos-eligible: true` / $\le 5\%$ 非关键流量）。
3. **自动中止条件：** 若全局错误预算燃烧率超阈值，或健康 *fallback* 容量趋于饱和（$>85\%$ *KV* 利用率），立即停止故障注入。
4. **验证可观测性 + 恢复：** 除非**同时**满足用户 *SLOs* 守住*且* *OTel* 链路/Prometheus 告警准确诊断出所注入的故障，否则绝不能宣布混沌测试通过！

### 4.2 LLM 专属故障注入场景

| 故障类别 | 注入机制 | 暴露的目标失效模式 | 预期 *Gateway* 行为 |
| :--- | :--- | :--- | :--- |
| **1. HTTP 503 / 429 风暴** | Envoy / *Gateway* 故障过滤器或 *Chaos Mesh* `HTTPChaos` 对 $40\%$ 的主区域响应返回 `503`。 | 重试风暴（缺少全抖动）、`Half-Open` 下的非原子 *circuit breaker* 惊群。 | 熔断器在 $<5\text{ s}$ 内完成 `CLOSED -> OPEN`；流量干净切换至备用区域；`Half-Open` 探针限制为 $k=3$。 |
| **2. 合成网络延迟尖峰** | 在副本 *Pod* 或 *gateway* 出口执行 Linux `tc qdisc add dev eth0 root netem delay 600ms 250ms distribution normal`。 | 缺失读取/*TTFT* 超时、卡死 *SSE* 流无限挂起、对冲风暴放大。 | 对冲请求在 $t_{\text{hedge}}$ 触发并取消慢速落败者；*SLO* 感知 *circuit breaker* 因 *TTFT* 违约跳闸；*SSE* 保活机制检测出卡死链路。 |
| **3. 副本 *OOM* / `SIGKILL` 强杀** | 当副本持有 30 条活跃流与热门 *KV Cache* 时，在 *decode* 中途执行 `kubectl delete pod vllm-rep-0 --grace-period=0 --force` 或 `kill -9`。 | 流中途静默 *TCP* 截断、一致性哈希环重映射风暴、承接流量的剩余副本发生级联 *OOM*。 | 有界负载路由器剔除死亡节点；其余节点优雅溢出而不突破 *KV* 上限；*gateway* 为活跃流执行**流中途续传 *fallback***！ |
| **4. GPU 温控 / 时钟降频（灰故障）** | 锁低 GPU *SM* 时钟（`nvidia-smi -lgc 300,300`）或注入单步 *kernel* 休眠，使 *decode* 速度恶化 $5\times$ 但仍返回 `HTTP 200`。 | 朴素 `200 OK` 健康检查让降频 GPU 无限留在轮转池中，彻底毁掉 *P99 ITL*！ | *Gateway* 追踪每副本滚动 `P95_ITL > 100 ms` -> 触发 ***SLO* 感知 *Circuit Breaker*** -> 自动隔离灰故障 GPU！ |

---

## 5. 混沌注入的流中途故障与追踪恢复时序

下方时序图追踪了一次在 `Replica 1` *decode* 中途执行的端到端 **Chaos `SIGKILL` 实验**，验证 **W3C `traceparent` *spans***、**流中途续传恢复**与 **Prometheus *SLO* 指标**协同工作无间。

```mermaid
sequenceDiagram
    participant Client as "客户端 / 压测生成器"
    participant GW as "AI Gateway"
    participant Chaos as "Chaos 控制器"
    participant R1 as "副本 1 (主)"
    participant R2 as "副本 2 (Fallback)"
    participant OTel as "OTel Collector / Prom"

    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>GW: "开启根 Span (trace_id=9a4f...)"
    GW->>R1: "转发 prompt + traceparent: 00-9a4f...-01"
    R1-->>GW: "流式返回 tokens 1..85 (TTFT=190 ms)"
    GW-->>Client: "转发 SSE 分块 1..85 (缓冲 partial_text)"

    Note over Chaos,R1: "混沌注入: 生成中途硬 SIGKILL"
    Chaos->>R1: "SIGKILL Pod (优雅期 0s)"
    R1-->>GW: "在第 85 个 token 处出现 TCP RST / 意外 EOF"

    GW->>GW: "记录 Span Event: stream_interrupted + 熔断 Circuit(R1)"
    GW->>R2: "流中途续传 (partial_text + traceparent: 00-9a4f...-02)"
    R2-->>GW: "流式返回续传 tokens 86..240"
    GW-->>Client: "转发 SSE 分块 86..240 + [DONE] (客户端零错误)"

    GW-)OTel: "导出 Trace 9a4f (展示 R1 prefill + R1 失败 + R2 恢复)"
    GW-)OTel: "递增 fallback_total{reason='mid_stream_reset'} + 记录 E2E HDR 直方图"
```

---

[← 上一篇：04 — 流量控制与可靠性](./04-traffic-control-and-reliability.md) | [关卡 11 概览](./README.md)
