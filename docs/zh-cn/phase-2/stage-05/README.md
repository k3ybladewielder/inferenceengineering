# 关卡 5：*KV Cache* 与内存层级

[推理工程文档](../../README.md) · [完整教学大纲](../../syllabus.md) · **关卡 5**

---

## 概览

在现代自回归大语言模型（LLM）*serving* 中，Key-Value（*KV*）缓存既是实现每步 $O(1)$ *token* 生成的核心支柱，也是 GPU 高带宽显存（HBM）的最大消耗者。随着上下文窗口从 $8\text{K}$ 扩展至 $128\text{K}$–$1\text{M}$ *token*，且多轮智能体工作流反复共享庞大的系统提示词、工具定义与检索语料，朴素的逐请求 *KV* 分配机制会在两种失效模式下崩溃：

1. **冗余的 *Prefill* 计算：** 为共享的提示词前缀重复计算完全相同的 *KV* 投影，既浪费 *Tensor Core* FLOPs，又推高首字延迟（*TTFT*）。
2. **VRAM 容量与干扰瓶颈：** 无界增长的 *KV* 状态会耗尽 GPU HBM、限制最大并发批大小（$B_{\max}$），并迫使长 *prefill* 阻塞活跃的 *decode* 迭代——引发 *token* 间延迟（*ITL*）急剧飙升。

关卡 5 深入剖析将 *KV Cache* 从扁平、短暂的 GPU 缓冲区改造为**内容寻址、压缩化、可调度且分层级联的内存体系**的五大架构支柱。

## 关卡 5 课程索引

| # | 专题 | 核心系统机制 |
| :--- | :--- | :--- |
| **01** | [上下文复用：*Prefix Caching*](./01-context-reuse-prefix-caching.md) | 基于块哈希的 *Automatic Prefix Caching*（vLLM 链式 XXH3/SHA-256 哈希）vs. 动态压缩前缀树（SGLang *RadixAttention*）、最长前缀匹配、缓存感知调度与 *TTFT* 坍缩。 |
| **02** | [混合调度：*Chunked Prefill*](./02-hybrid-scheduling-chunked-prefill.md) | *Prefill*-*decode* 干扰、基于 *token* 预算的批处理（`max_num_batched_tokens`）、*decode* 期间 *Tensor Cores* 的 *Roofline* 饱和、*ITL* 尾延迟封顶以及部分 *KV* 前缀上的 *varlen*/*paged* 注意力。 |
| **03** | [状态压缩：*KV Cache* 量化](./03-state-compression-kv-quantization.md) | 动态/静态量化（*FP8 E4M3*、*INT8*、*INT4*）、缩放粒度、Key 的通道维 *outliers*（*pre-RoPE* vs. *post-RoPE*）vs. Value 的 *token* 维方差、非对称 *KIVI* 风格布局以及融合反量化 *kernel*。 |
| **04** | [*Offloading* 层级：`VRAM → RAM → NVMe`](./04-offloading-hierarchy.md) | PCIe vs. HBM 带宽物理特性、*pinned* 主机内存、双流 `cudaMemcpyAsync` + `cudaEvent` 重叠、*GPUDirect Storage*（`cuFile`）、Linux `io_uring`、`O_DIRECT` 与异步预取。 |
| **05** | [管理策略与 *Eviction*](./05-management-policies-eviction.md) | 引用计数块固定（*pinning*）、*LRU*/*LFU* vs. 成本与深度感知淘汰、准入过滤器、水位线滞回以及防止多层缓存 *thrashing* 与 NVMe 写放大。 |

---

## 这些机制如何在生产级 *Serving Engine* 中协同工作

```mermaid
flowchart LR
    Req["入站请求 (Tokens + Session ID)"] --> Match["1. 前缀匹配器 (APC 哈希表 / RadixTree)"]
    Match -->|"前缀命中 (部分/全部)"| Pin["2. 固定命中块 (ref_count++)"]
    Match -->|"缓存未命中 (增量后缀)"| Sched["3. Chunked Prefill 调度器 (Token 预算)"]
    Pin --> TierCheck{"KV 块驻留层级?"}
    TierCheck -->|"VRAM (HBM)"| Attn["5. 融合 Paged Attention + 反量化"]
    TierCheck -->|"Pinned RAM / NVMe"| Prefetch["4. 异步预取 (拷贝流 / GDS / io_uring)"]
    Prefetch --> Attn
    Sched --> Attn
    Attn --> WriteKV["6. 写入时量化 (FP8 / INT4 KIVI)"]
    WriteKV --> Evict["7. 分层 Eviction 与准入管理器"]
```

---

## 导航

* **上级：** [主文档索引](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 4：*Serving Engines* 与 *Constrained Decoding*](../stage-04/README.md)
* **开始阅读：** [01 — 上下文复用：*Prefix Caching*](./01-context-reuse-prefix-caching.md)
* **下一关卡：** [关卡 6：大规模量化与压缩 →](../stage-06/README.md)
