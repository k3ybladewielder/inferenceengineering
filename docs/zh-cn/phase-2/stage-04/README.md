# 关卡 4：*Serving Engines* 与 *Constrained Decoding*

[返回文档概览](../../README.md) | [完整教学大纲](../../syllabus.md)

---

## 关卡概览

关卡 4 标志着从第一阶段单请求 *Transformer* 物理机制向**多租户、生产级 LLM *serving* 系统**的跨越。在生产环境中高效运行大语言模型，必须同时解决两个相互耦合的系统工程问题：

1. **在随机、变长负载下最大化 GPU 利用率：** 请求以异步方式到达，其输入提示词长度（$L_{\text{in}}$）差异悬殊，生成输出长度（$L_{\text{out}}$）也不可预测。由于自回归 *decoding* 严格受限于显存带宽（*memory-bandwidth-bound*），*serving engine* 必须将数十乃至数百条并发序列打包在同一 *batch* 中执行，同时避免因 *padding* 填充、已完成槽位空转或连续显存耗尽而引发停顿。
2. **在不破坏 *batching* 效率的前提下强制执行确定性结构契约：** 生产级智能体（*agents*）、工具调用（*tool-calling*）流水线与信息抽取系统要求 100% 符合语法规范的输出（JSON、SQL、*EBNF* 文法），这需要将形式化 *schema* 编译为每一步的 GPU *logit bitmask*，并通过快进确定性结构 *token* 来加速生成，同时保持 *KV Cache* 在数学上的严格一致性。

---

## 专题模块

| # | 专题文档 | 核心技术范围 |
| :---: | :--- | :--- |
| **01** | [动态调度与 Continuous Batching](./01-dynamic-scheduling-continuous-batching.md) | *Static batching* vs. 迭代级调度（*Orca*）、*selective batching*、`waiting`/`running`/`swapped` 队列、抢占机制（重计算 vs. *CPU swap*）以及 *TTFT* 与 *ITL* 的权衡。 |
| **02** | [分页内存管理与 PagedAttention](./02-paged-memory-management-pagedattention.md) | 连续 *KV* 碎片化物理机制、逻辑到物理块表、固定大小 *KV* 块、引用计数、*Copy-on-Write*（*CoW*）以及 *CUDA* 注意力 *kernel* 内部的虚拟地址转换。 |
| **03** | [Engine 架构解析：vLLM、SGLang、TensorRT-LLM 与 TGI](./03-engine-architectures.md) | 深度剖析 **vLLM**（V0 与 V1 多进程引擎）、**SGLang**（*RadixAttention*、零开销重叠调度器、前端 *DSL*）、**TensorRT-LLM**（*AoT* `.engine` 静态计划、C++ *inflight batching*）以及 **TGI**（Rust 路由器 + gRPC + Python 分片）。 |
| **04** | [Constrained Decoding 与结构化输出](./04-constrained-decoding-structured-outputs.md) | 乔姆斯基层级（*Regex*/*DFA* vs. *CFG*/*PDA*）、JSON Schema 编译、*BPE* *token* 边界对齐陷阱，以及 Outlines、XGrammar 和 `llguidance` 中的预计算 *token* 掩码索引。 |
| **05** | [Logit Masking 与 Jump-Forward Decoding](./05-logit-masking-and-jump-forward-decoding.md) | *Softmax* 前 $-\infty$ 掩码数学原理、CPU vs. GPU *bitmask kernel*、采样流水线执行顺序（*temperature*/top-$k$/top-$p$）、确定性 *jump-forward* 快进以及 *KV Cache* 与 *BPE* 一致性。 |

---

## 关卡 4 中的系统耦合关系

```mermaid
flowchart LR
    Req["入站请求\n(变长 L_in、L_out、Schema)"] --> Sched["01: Continuous Batching\n调度器 (Waiting/Running/Swapped)"]
    Sched --> Paged["02: PagedAttention\nBlock Tables 与 CoW"]
    Sched --> Eng["03: Serving Runtime\n(vLLM / SGLang / TRT-LLM / TGI)"]
    Paged --> Eng
    Req --> Grammar["04: 文法编译器\n(JSON Schema -> DFA/PDA)"]
    Grammar --> Mask["05: GPU Bitmask 与\nJump-Forward Decoding"]
    Eng --> Mask
    Mask --> Out["合法 Token 流\n与一致的 KV Cache"]
```

---

## 导航

* **上级：** [文档概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 3：*Transformer* 与 *MoE* 推理剖析](../../phase-1/stage-03/README.md)
* **开始阅读：** [01 — 动态调度与 *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md)
* **下一关卡：** [关卡 5：*KV Cache* 与内存层级 →](../stage-05/README.md)
