# 关卡 11：*AI Gateway*、路由与可靠性

[返回课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)

---

## 关卡概述

在前面的关卡中，我们专注于优化单个推理引擎（*Continuous Batching*、*PagedAttention*、*Prefix Caching*、量化、自定义 *Kernels*），并将其扩展至分离式 GPU 集群与自动扩缩容组。然而，裸 *serving* 副本——哪怕是经过高度调优的 vLLM、SGLang 或 TensorRT-LLM 部署——也无法独立实施跨集群的 *unit economics*、语义去重、前缀亲和调度、租户 *token* 治理或多供应商容错。

**关卡 11** 直接坐落于 *serving* 层之上的 ***AI Gateway* 与控制面层**。其核心使命是确保：
1. **绝不浪费昂贵的 GPU *FLOPs*** 在那些本可通过缓存响应、小型量化模型或已驻留于 *HBM* 中的温热 *KV Cache* 块来回答的查询上。
2. 在突发多租户工作负载、热门前缀与上游灰故障（*gray failures*）下，**尾部延迟（*P95*/*P99 TTFT* 与 *ITL*）**依然保持可预测。
3. **可靠性与可观测性**能够通过细粒度的 *OpenTelemetry*/*Prometheus* 遥测与受控的 *Chaos Engineering*，在生产事故发生前得到实证检验。

### 端到端 *AI Gateway* 请求流水线

```mermaid
flowchart LR
    Client["客户端 / 智能体"] --> RL["1. 令牌桶限流器 (TPM / ITPM / OTPM)"]
    RL -->|"429 Too Many Requests"| Client
    RL --> SC["2. Semantic Cache (ONNX Embedder + HNSW + Guardrails)"]
    SC -->|"命中 > 0.98 (<10 ms)"| OTel["遥测 (OTel + Prometheus)"]
    SC -->|"命中 > 0.98 (<10 ms)"| Client
    SC -->|"缓存未命中"| DR["3. 动态路由器 / Cascade 分类器"]
    DR -->|"简单查询"| Small["8B 量化层级"]
    DR -->|"复杂查询"| Frontier["前沿大模型层级 (70B / 405B / MoE)"]
    Small -->|"低置信度升级"| Frontier
    Small --> PR["4. Session 与 Prefix-Aware 负载均衡器"]
    Frontier --> PR
    PR --> CB["5. Circuit Breaker 与 Fallback 链路"]
    CB -->|"主节点健康"| RepA["副本 A (温热 KV Cache)"]
    CB -->|"熔断打开 / 503 / SLO 违约"| RepB["备用区域 / 供应商"]
    RepA --> OTel
    RepB --> OTel
    Chaos["Chaos 故障注入器"] -.->|"503 / 延迟 / SIGKILL"| RepA
```

---

## 主题索引

| # | 文档 | 核心技术重点 |
| :---: | :--- | :--- |
| **01** | [**动态路由与 *Model Cascading***](./01-dynamic-routing-and-model-cascading.md) | *Prompt* 复杂度评分（*token* 熵值、*perplexity*、ModernBERT/DeBERTa 分类器、*AST* 启发式规则、*RouteLLM* 矩阵分解）、带输出验证器的投机式 *model cascading*，以及延迟–成本–质量 *Pareto* 权衡。 |
| **02** | [***Semantic Caching***](./02-semantic-caching.md) | 亚 5 ms 量化 *ONNX*/*TensorRT* 双编码器、*HNSW* 与 *IVF-PQ* 向量索引（Redis、Qdrant、Milvus）、`0.98+` 余弦校准、词法/数值/否定词护栏（*guardrails*）、*RAG*/租户失效策略以及多轮对话陷阱。 |
| **03** | [***Session-Aware* 与前缀路由**](./03-session-aware-and-prefix-routing.md) | 为何轮询（*round-robin*）会摧毁 *RadixAttention*/*APC* 命中率、*Jump*/有界负载一致性哈希、*KV* 亲和度 + 队列深度复合路由（SGLang Router、vLLM Production Stack、NVIDIA Dynamo），以及缓存命中率与尾部延迟边界。 |
| **04** | [**流量控制与可靠性**](./04-traffic-control-and-reliability.md) | 预检 *token* 估算与完成后 *TPM* 对账、基于 `5xx` 与 *SLO* 违约的 `Closed`/`Open`/`Half-Open` *circuit breakers*、对冲请求（*hedged requests*）、全抖动指数退避以及流中途优雅 *fallback* 续传。 |
| **05** | [**可观测性与 *Chaos Engineering***](./05-observability-and-chaos-engineering.md) | *OTel*/*Prometheus* 直方图（*TTFT*、*ITL* vs. *TPOT*、*E2E*、队列等待、*KV* 利用率）、*HDR*/原生直方图 vs. 平均值陷阱、跨分离式 *prefill*/*decode* 的 W3C `traceparent` 传播以及混沌故障注入。 |

---

## 导航

* **上级：** [课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 10：*Autoscaling*、*FinOps* 与推理经济学](../stage-10/README.md)
* **开始阅读：** [01 — 动态路由与 *Model Cascading*](./01-dynamic-routing-and-model-cascading.md)
* **下一关卡：** [关卡 12：*Edge Inference* 与作品集 →](../stage-12/README.md)
