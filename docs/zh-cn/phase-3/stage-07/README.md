# 关卡 07：*Speculative Decoding* 与高级并行

[课程概览](../../README.md) | [完整教学大纲](../../syllabus.md) | [24 周执行计划](../../schedule.md)

---

## 概述

关卡 7 将单 GPU 显存带宽物理特性与多 GPU、多节点分布式执行连接起来。自回归 LLM *decoding* 的根本瓶颈在于 ***HBM* 显存带宽**（低 *arithmetic intensity* 的 *GEMV* 运算每步仅生成一个 *token* 却要读取数 GB 模型权重），而前沿稠密模型与混合专家模型（*Mixture-of-Experts*, *MoE*）早已超出单个加速器的 *VRAM* 容量、算力预算或上下文长度上限。

本关卡涵盖在不牺牲数学精确性的前提下突破单 GPU *decode* 延迟与容量墙的两大核心架构杠杆：

1. ***Speculative Decoding* 与 *Drafting* 架构（专题 1–2）：** 用闲置的 *Tensor Core* *FLOPs* 换取更低的 *Inter-Token Latency*（*ITL*），在单次 *batched* *forward pass* 中并行验证 $\gamma$ 个候选 *token*，同时在数学上严格保持目标模型的精确概率分布。
2. **并行拓扑与集合通信（专题 3–5）：** 将权重、网络层、*experts* 以及超长序列切分到多张 GPU 和多个节点上——并精确量化每种切分方案在 *PCIe*、*NVLink*/*NVSwitch* 与 *InfiniBand* 网络结构上的 `NCCL` 通信开销。

---

## 关卡 7 专题目录

| # | 专题 | 核心重点 |
| :---: | :--- | :--- |
| **01** | [**Speculative Decoding 基础**](./01-speculative-decoding-foundations.md) | *Memory-bound* *decode* 物理机制、并行验证、精确 *rejection sampling* 证明、加速比与最优 $\gamma^*$ 推导 |
| **02** | [**Drafting 架构**](./02-drafting-architectures.md) | *Draft-Target*、*Medusa*（并行 *MLP* 头 + *tree attention*）、*EAGLE* / *EAGLE-2* / *EAGLE-3*（特征外推 + 动态树）、*N-gram* / *Prompt Lookup* / *Lookahead Jacobi decoding* |
| **03** | [**层内与层间并行**](./03-intra-and-inter-layer-parallelism.md) | *Megatron-LM* 列/行 *Tensor Parallelism*（每层 2 次 `AllReduce`）、*Sequence Parallelism*（`ReduceScatter` + `AllGather`）、*Pipeline Parallelism*（*GPipe*、*1F1B*、*bubble* 公式、*throughput* vs. 延迟） |
| **04** | [**专用并行策略（EP 与 SP）**](./04-specialized-parallelism-ep-and-sp.md) | *MoE* *Expert Parallelism*（`AllToAll` *dispatch*/*combine*、负载不均衡、混合 *TP*+*EP*）、*DeepSpeed-Ulysses* vs. *Ring Attention* 重叠 *P2P* *KV* 轮转 |
| **05** | [**集合通信（NCCL）**](./05-collective-communication-nccl.md) | `AllReduce`、`AllGather`、`ReduceScatter`、`AllToAll`、`Broadcast` 字节数公式；*Ring* vs. *Tree* vs. *NVLS*（*SHARP*）；*PCIe* vs. *NVLink* vs. *InfiniBand* 对单 *token* *ITL* 的影响 |

---

## 页面导航

* **上级导航：** [课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 6：大规模量化与压缩](../../phase-2/stage-06/README.md)
* **开始阅读：** [01 — Speculative Decoding 基础](./01-speculative-decoding-foundations.md)
* **下一关卡：** [关卡 8：Kernel 级优化 →](../stage-08/README.md)
