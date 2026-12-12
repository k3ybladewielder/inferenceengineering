# 关卡 3：*Transformer* 与 *MoE* 推理剖析

[返回文档概览](../../README.md) | [返回完整教学大纲](../../syllabus.md)

---

## 关卡概述

关卡 1 与关卡 2 已经从芯片层级建立了 CPU、操作系统内存子系统、*CUDA* 流式多处理器（*SMs*）、*Tensor Cores* 以及 *HBM3/HBM3e* 显存层级的运作规律。**关卡 3** 将这些物理硬件约束直接映射到现代自回归 ***Transformer*** 与**混合专家（*MoE*, *Mixture-of-Experts*）**模型的数学原理与张量数据流上。

大语言模型（*LLM*）推理并非一种均匀的工作负载。单次生成请求会经历两个物理特性截然相反的阶段——***Prefill*** 与 ***Decode***——它们的瓶颈恰好位于 GPU *Roofline* 脊点（*ridge point*）的两侧。与此同时，自回归 ***KV Cache*** 将原本无状态的神经网络执行转化为受显存容量与显存带宽主导的有状态问题，而 ***MoE*** 架构则将激活 *FLOPs* 与总 *HBM* 参数容量解耦。

掌握关卡 3 将为你提供分析方程，使你在发射哪怕一个 *kernel* 之前，就能从第一性原理精确预测显存（*VRAM*）容量、理论最低延迟、最优 *batch size* 以及硬件效率（***MFU*** vs. ***MBU***）。

```mermaid
flowchart LR
    T1["01. 阶段解剖: Prefill (GEMM) vs Decode (GEMV)"] --> T2["02. KV Cache 数学: MHA, MQA, GQA, MLA"]
    T2 --> T3["03. 长上下文显存: Tiling, RoPE, SWA, Sinks"]
    T1 --> T4["04. MoE 架构: Top-K 路由与 HBM 瓶颈"]
    T3 --> T5["05. 效率指标: 逐层 Roofline, MFU 与 MBU"]
    T4 --> T5
```

---

## 主题目录

| # | 文档 | 核心技术聚焦 | 主导核心方程 |
| :---: | :--- | :--- | :--- |
| **01** | [**推理阶段解剖：Prefill vs. Decode**](./01-inference-phase-anatomy-prefill-vs-decode.md) | *GEMM* vs. *GEMV* 物理差异、*arithmetic intensity* 推导、扩 *batch* 直至 *Roofline* 脊点、*TTFT* vs. *ITL/TPOT* | $I = \frac{M N K}{M K + K N + M N}$ (BF16) |
| **02** | [**KV Cache 数学计算**](./02-kv-cache-mathematics.md) | *MHA*、*MQA*、*GQA* 与 *DeepSeek MLA* 每 *token* 状态大小的精确计算；直至 128k 上下文的数值占用测算 | $2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b$ |
| **03** | [**注意力显存与长上下文**](./03-attention-memory-and-long-contexts.md) | 朴素 $O(N^2)$ 注意力 vs. $O(N)$ 分块 *online softmax*、*RoPE* 缩放（*Linear*、*NTK*、*YaRN*）、*SWA* 与 *attention sinks* | $m^{(j)}, \ell^{(j)}, O^{(j)}$ 在线递推 |
| **04** | [**Mixture-of-Experts (MoE) 架构**](./04-mixture-of-experts-architectures.md) | 总参数量 vs. 激活参数量、*Top-$K$* *softmax/sigmoid* 路由、负载均衡、共享专家与 *decode HBM* 瓶颈 | $P(\text{hit}) = 1 - \left(1 - \frac{K}{E}\right)^B$ |
| **05** | [**效率指标：MFU 与 MBU**](./05-efficiency-metrics-mfu-and-mbu.md) | 跨 *QKV*、*Attention*、*Output*、*FFN/MoE* 的逐层 *FLOPs* 与搬运字节数；面向 *Prefill* 的 *MFU* vs. 面向 *Decode* 的 *MBU* | $\text{MFU} = \frac{\text{FLOP/s}}{\text{Peak FLOP/s}}$, $\text{MBU} = \frac{\text{B/s}}{\text{Peak BW}}$ |

---

## 核心架构启示

1. **两个相反的物理阶段：** *Prefill* 通过稠密矩阵-矩阵乘法（***GEMM***）同时处理 $M = B \cdot S_{\text{prompt}}$ 个 *tokens*，获得极高的 *arithmetic intensity* 并打满 *Tensor Cores*（*compute-bound*）。*Decode* 则通过类矩阵-向量乘法（***GEMV***）每步处理 $M = B$ 个 *tokens*，为了微不足道的算术计算而从 *HBM* 读取整张权重矩阵与 *KV Cache*（*memory-bandwidth-bound*）。
2. **大规模下的有状态显存主导：** 在长上下文与高并发下，*KV Cache* 按 $O(B \cdot S)$ 线性膨胀，在 *VRAM* 中常常反超静态模型权重。架构演进——***GQA*** 与 ***MLA***——正是为了在保留表达能力的同时压低每 *token* 字节乘数而生。
3. ***Online Softmax* 消除 $O(N^2)$ *HBM* 分配：** 注意力的计算量在序列长度上仍为二次方（$O(N^2 d)$ *FLOPs*），但 *SRAM tiling* 与 *online softmax* 重缩放不变量将注意力的 *HBM* 激活占用从 $O(N^2)$ 降至 $O(N)$。
4. **稀疏性节省 *FLOPs*，却未必缩短 *Decode* 延迟：** *MoE* 削减了每 *token* 的激活 *FLOPs*，但在小 *batch* 下，少量 *tokens* 就会触发不成比例的大量专家——迫使 *HBM* 以极低的 *arithmetic intensity* 流式读取几乎所有专家权重。
5. **与阶段对齐的效率指标：** 用 ***MFU*** 评价 *Decode* 引擎极具误导性，因为物理规律将小 *batch* 下的 *Decode MFU* 死死限制在个位数百分比以下；***MBU*** 才衡量引擎打满真正瓶颈（*HBM* 带宽）的程度。反之，***MFU*** 直接衡量 *Prefill* 效率。

---

## 页面导航

* **上级导航：** [文档概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 2：GPU 架构与现代芯片](../stage-02/README.md)
* **开始阅读：** [01. 推理阶段解剖：Prefill vs. Decode](./01-inference-phase-anatomy-prefill-vs-decode.md)
* **下一关卡：** [关卡 4：Serving Engines 与 Constrained Decoding →](../../phase-2/stage-04/README.md)
