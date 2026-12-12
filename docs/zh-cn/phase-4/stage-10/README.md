# 关卡 10：*Autoscaling*、*FinOps* 与推理经济学

**导航：** [课程概览](../../README.md) | [完整教学大纲](../../syllabus.md) | **第四阶段：*FinOps*、智能路由、*Edge* 与作品集**

---

## 关卡概述

高性能推理 *kernels* 与分布式 *serving* 拓扑能够解决单节点或静态集群上的*峰值*效率问题，但生产级 LLM 平台的成败取决于**弹性、韧性与 *unit economics***。如果一个集群在 15 分钟流量高峰期运行在 90% *MFU*，却在其余 23 小时里有 85% 的时间处于闲置状态、需要 6 分钟才能完成新副本的 *cold start*、因 *Spot* 抢占而中断活跃的流式生成，或者允许单个喧闹租户（*noisy tenant*）耗尽共享的 *PagedAttention* *KV Cache*，那么整体毛利率依然会被彻底摧毁。

关卡 10 将底层推理系统物理机制与云原生编排及金融工程衔接起来：

1. **基于推理指标的 *Autoscaling*：** 通过 *KEDA* 与 Kubernetes *HPA* 滞后控制（*hysteresis*），使用引擎内部的队列深度、待处理 *prefill tokens*、*KV Cache* 饱和度以及 *SLO* 燃烧率（*burn-rate*）信号，取代失效的 OS/硬件利用率触发器（`GPU-Util`、CPU、静态 *VRAM* 分配）。
2. ***Cold Start* 缓解：** 结合容器镜像延迟拉取（*eStargz*、*SOCI*、*EROFS*）、本地 NVMe *DaemonSet* 缓存，以及绕过宿主机 *Page Cache* 直接并行流式写入 GPU *VRAM* 的 *checkpoint* 加载技术（*GPUDirect Storage*、*Run:ai Model Streamer*、*Tensorizer*），将长达 3–8 分钟的 Kubernetes GPU Pod *cold start* 压缩至数十秒级。
3. ***Spot* 编排与高可用韧性：** 融合云端中断处理器、瞬时准入切断（*admission cut-off*）、*graceful draining*、*token*/*KV* 状态续传以及多层级 *On-Demand* + *Spot* 容量池，在不中断面向用户的 *Server-Sent Events*（*SSE*）流的前提下，获取可抢占算力带来的 60–80% 云端 GPU 成本降幅。
4. **推理 *Unit Economics*：** 基于 GPU 每小时成本、*MFU*、*MBU*、*KV Cache* 驻留时间与昼夜占用率，从第一性原理推导出精确的数学成本公式（每百万输入/输出 *tokens* 成本）；量化输出相比输入 3x–10x 的成本不对称性、*batch size* 的 *Pareto* 前沿，以及跨 H100、H200、B200 与 L40S 的 SKU 选型。
5. **多租户治理（*Multi-Tenant Governance*）：** 实现精确的 *token* 类型计量（缓存前缀、可见输出、隐藏推理、工具调用）、原子化两阶段 *TPM*/*RPM*/并发配额、调度器层面的 *noisy-neighbor* 隔离（*Deficit Round Robin*、每租户 *KV* 上限、*S-LoRA* 隔离），以及幂等的 *chargeback* 遥测流水线。

---

## 主题索引

| # | 文档 | 核心重点与关键机制 |
| :--- | :--- | :--- |
| **01** | [基于推理指标的 *Autoscaling*](./01-inference-metric-driven-autoscaling.md) | `GPU-Util` 与静态 *VRAM* 指标的失效模式；`num_requests_waiting`、排队 *prefill tokens*、`gpu_cache_usage_perc`、*SLO* 燃烧率；*KEDA* `ScaledObject` *PromQL* 触发器、*HPA* 数学模型、非对称稳定窗口与滞后控制。 |
| **02** | [*Cold Start* 缓解](./02-cold-start-mitigation.md) | 6 阶段 *cold-start* 拆解；镜像延迟拉取（*eStargz*、*AWS SOCI*、*EROFS*/*SquashFS*）；利用 *GPUDirect Storage*（`cuFile`）、*Run:ai Model Streamer* 与 *Tensorizer* 绕过宿主机 *Page Cache*；本地 NVMe *DaemonSet*、*JIT*/*CUDA Graph* 缓存与备用气球池（*standby balloon pools*）。 |
| **03** | [*Spot* 编排与高可用韧性](./03-spot-orchestration-and-resilience.md) | *Spot* 定价与 30s–120s 中断窗口（AWS/GCP/Azure）；*IMDS* 轮询、*Node Termination Handler* 与 *Karpenter*；就绪摘除（*readiness drop*）+ `503` 准入切断；*SSE* *graceful draining* vs. *token* 状态续传与 *RDMA* *KV* 迁移；混合 *On-Demand* 基座 + *Spot* 突发容量池。 |
| **04** | [推理 *Unit Economics*](./04-inference-unit-economics.md) | 从 $C_{\text{gpu}}$、$\Phi_{\text{peak}}$、$\beta_{\text{HBM}}$、*MFU*、*MBU* 与占用率 $U_{\text{avg}}$ 第一性原理推导每百万输入/输出 *tokens* 成本；输出成本高出 3x–10x 的物理驱动因素；成本 vs. *Batch Size* vs. *ITL* 的 *Pareto* 曲线；H100 vs. H200 vs. B200 vs. L40S SKU 选型。 |
| **05** | [多租户治理](./05-multi-tenant-governance.md) | 细粒度 *token* 分类法（未缓存、前缀缓存、可见输出、推理、工具调用）；两阶段 Redis Lua *TPM*/*RPM*/并发预留与对账；*Deficit Round Robin*（*DRR*）公平排队、*KV* 配额上限、前缀缓存与 *LoRA* 隔离；*Kafka*/*ClickHouse* *chargeback* 流水线。 |

---

## 导航

* **上级：** [课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 9：分布式与分离式推理](../../phase-3/stage-09/README.md)
* **开始阅读：** [01 — 基于推理指标的 *Autoscaling*](./01-inference-metric-driven-autoscaling.md)
* **下一关卡：** [关卡 11：*AI Gateway*、路由与可靠性 →](../stage-11/README.md)
