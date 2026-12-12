# 关卡 09：分布式与分离式推理（*Disaggregated Inference*）

> **页面导航：** [文档根目录](../../README.md) | [完整教学大纲](../../syllabus.md)

**第三阶段 — *Kernels*、高级并行与分布式系统**

单节点推理最终会撞上两堵物理高墙：前沿模型面临的总 *HBM* 容量与带宽上限，以及当计算受限的 ***Prefill*** 与带宽受限的 ***Decode*** 共享同一块硅片时引发的根本性资源争用。关卡 9 从单节点 *kernels* 迈向**数据中心级分布式推理架构**。它系统建立高速互联网络的物理原理、物理 *Prefill*/*Decode* 分离机制、零拷贝 *KV cache* 传输、大规模稀疏混合专家模型（*MoE*）的 *Expert Parallelism*，以及为异构 *serving* 集群进行容量规划与动态重平衡的解析数学。

---

## 架构演进脉络

```mermaid
flowchart LR
    S1["01. 高速网络互联\n(NVLink 4/5, IB NDR/XDR, RoCEv2, GPUDirect RDMA)"] --> S2["02. 分离式 P/D 架构\n(消除 TTFT 与 ITL 互相干扰)"]
    S2 --> S3["03. KV 状态传输\n(NIXL, UCX, 逐层流式传输, TP 重分片)"]
    S2 --> S4["04. 分布式 MoE 系统工程\n(DeepEP All-to-All, EPLB, 微批重叠)"]
    S3 --> S5["05. 集群规模测算与 P/D 比例\n(解析测算, 负载区态翻转, 弹性重平衡)"]
    S4 --> S5
```

---

## 关卡 9 课程索引

| 序号 | 文档 | 核心工程重点 |
| :--- | :--- | :--- |
| **01** | [**高速网络互联**](./01-high-speed-network-fabrics.md) | *NVLink 4.0*（900 GB/s）vs. *NVLink 5.0*（1,800 GB/s）、*NVSwitch* 一致性域、*InfiniBand NDR*（400G）/ *XDR*（800G）基于信用的流控、*RoCEv2 PFC*/*ECN*/*DCQCN* 调优、`libibverbs` 零拷贝内核旁路，以及跨越 *PCIe* 交换机的 *GPUDirect RDMA*。 |
| **02** | [**分离式 Prefill/Decode 架构**](./02-disaggregated-prefill-decode-architecture.md) | 为何共置 *Prefill* 与 *Decode* 会恶化 *TTFT* 与 *ITL*；异构 GPU 选型；*DistServe*、*Splitwise*、*Mooncake* 与 *NVIDIA Dynamo*/*NIXL* 架构；端到端请求生命周期；背压与失效模式。 |
| **03** | [**KV 状态传输**](./03-kv-state-transport.md) | *KV* 字节量数学计算；*NIXL*、*UCX* 与 *Mooncake Transfer Engine*；*Push* vs. *Pull* 语义；逐层流水线化 *KV* 流式传输；*PagedAttention* 散射-聚集 vs. 连续暂存；非对称 *TP*/*GQA* 头重分片；`ibv_reg_mr` 预注册。 |
| **04** | [**分布式 MoE 系统工程**](./04-distributed-moe-systems-engineering.md) | *Expert Parallelism*（*EP*）`All-to-All` *dispatch*/*combine*；*DeepEP* `IBGDA` *kernels*；重尾负载不均衡与掉队者（*stragglers*）；*capacity factor* vs. 无丢弃 *MegaBlocks Grouped GEMM*；*EPLB* 热门 *expert* 复制；双微批乒乓重叠。 |
| **05** | [**集群规模测算与 P/D 比例**](./05-cluster-sizing-and-pd-ratio.md) | 根据 $\lambda$、$L_{\text{in}}$、$L_{\text{out}}$、前缀缓存命中率 $\rho$、硬件吞吐 $R_P, R_D$、*KV VRAM* 容量界限与排队余量解析推导 $N_P : N_D$；*Chat* vs. *RAG* vs. *Agentic Coding* 区态翻转；动态角色切换。 |

---

## 跨关卡依赖关系

* **上游基础：** 关卡 9 直接构建于**第一阶段的 *Roofline* 物理与 *KV Cache* 算术**、**第二阶段的 *PagedAttention* 与 *Continuous Batching***、**[关卡 7](../../syllabus.md#stage-7-speculative-decoding--advanced-parallelism) 的 *Tensor*/*Pipeline*/*Expert Parallelism* 原语**，以及**[关卡 8](../../syllabus.md#stage-8-kernel-level-optimization) 的硬件感知 *kernels*** 之上。
* **下游集成：** 本关卡建立的遥测信号、*MFU* 剖析与动态 *P/D* 资源池比例，将直接驱动 **[第四阶段（关卡 10–12）](../../syllabus.md#phase-4-finops-intelligent-routing-edge--portfolio)** 中的 ***KEDA* 基于队列的自动扩缩容、*Spot* 优雅排空与推理 *unit economics***。

---

## 页面导航

* **上级导航：** [文档根目录](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 8：Kernel 级优化](../stage-08/README.md)
* **开始阅读：** [01 — 高速网络互联](./01-high-speed-network-fabrics.md)
* **下一关卡：** [关卡 10：Autoscaling、FinOps 与经济学 →](../../phase-4/stage-10/README.md)
