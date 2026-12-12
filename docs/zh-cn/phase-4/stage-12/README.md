# 关卡 12：*Edge Inference* 与作品集

[推理工程文档首页](../../README.md) · [完整教学大纲](../../syllabus.md) · **关卡 12**

---

## 概览

关卡 1 至关卡 11 建立了在数据中心 GPU 集群中运营大语言模型所需的芯片物理、*kernels*、分布式拓扑、*FinOps* 经济学以及 *gateway* 路由架构。**关卡 12** 沿两条汇聚的系统工程主线完成闭环：

1. **客户端侧执行与韧性（*Edge* 与混合系统）：** 将量化 LLM 推理直接下沉至消费级芯片——CPU、Apple Silicon 统一内存（*MLX*）、`llama.cpp` *GGUF* 混合执行以及沙盒化的浏览器 GPU（*WebGPU*/*WGSL*）——并构建确定性、隐私保护的云边 *failover*，使应用在遭遇上游中断、限流耗尽与离线切换时依然不会丢失对话状态。
2. **科学严谨性与系统工程传播（*Benchmarking* 与作品集）：** 避免陷入闭环 *coordinated omission* 陷阱地评估推理引擎，构建受 *SLA* 约束的多目标 *Pareto* 前沿（每百万 *tokens* 成本 vs. *TTFT* vs. *ITL* vs. *Goodput*），并发表扎根于 *Triton IR*、*PTX* 与 *SASS* 硬件汇编分析的可复现架构 *teardowns*。

---

## 关卡 12 主题索引

| # | 主题 | 核心系统机制 |
| :--- | :--- | :--- |
| **01** | [***Edge Runtimes* 与统一内存架构**](./01-edge-runtimes-and-unified-architecture.md) | `llama.cpp` *GGUF* 二进制布局（`mmap`、对齐、*K-quants* `Q4_K_M`/`Q5_K_M`、*IQ-quants*、混合 CPU/GPU `-ngl` 卸载）、Apple Silicon *MLX*（统一内存架构零拷贝 `MTLBuffer`、惰性求值图、Metal `simdgroup` *kernels*），以及浏览器 *WebGPU*（*WGSL* *compute shaders*、*WASM* 编排、`maxBufferSize` 与标签页内存约束）。 |
| **02** | [**云边协同架构**](./02-hybrid-cloud-edge-architectures.md) | 上游故障检测（`429`/`503`、*TTFT*/*ITL* 流看门狗、*circuit breakers*）、向 1B–4B 本地模型的无缝状态交接、边缘 *VRAM* 预算下的上下文窗口截断/摘要、本地 *PII* 路由/脱敏，以及端侧草稿/云端验证的投机协同。 |
| **03** | [**科学 *Benchmarking* 方法论**](./03-scientific-benchmarking-methodology.md) | GPU 预热（*Triton JIT*、*CUDA* 分配器池化、*CUDA Graph* 捕获）、开环 *Poisson*/突发到达过程 vs. 闭环 *coordinated omission*、真实重尾数据集（ShareGPT、LongBench）、温控/*DVFS*/缓存噪声隔离，以及跨 *TTFT*、*ITL*、*TPOT* 与 *E2E* 延迟的 *P50*/*P95*/*P99* 报告规范。 |
| **04** | [***Pareto* 前沿分析**](./04-pareto-frontier-analysis.md) | 跨每百万 *tokens* 成本、*TTFT*、*ITL* 与 *Goodput* 的多目标 *Pareto* 支配；硬 *SLA* 掩码（`P99 TTFT <= 500 ms`、`P99 TPOT <= 50 ms`）vs. 原始吞吐量陷阱；扫描并发度、*TP* 度、精度与引擎以定位 *Pareto* 拐点（*Pareto knee*）；跨 *GPU SKUs* 归一化 *unit economics*。 |
| **05** | [**工程技术传播**](./05-engineering-technical-communication.md) | 六段式架构 *teardown* 结构、阅读与批注编译器降级栈（*Triton TTIR*/*TTGIR*、NVIDIA *PTX*、通过 `cuobjdump`/`ncu` 获取 *SASS*），以及打包 100% 可复现工程制品（固定容器摘要、确定性随机种子、原始 *JSONL* 轨迹、自动化绘图流水线）。 |

---

## 端到端关卡 12 架构

```mermaid
flowchart LR
    subgraph Edge["客户端与 Edge 执行"]
        Client["客户端应用 (浏览器 / 笔记本)"] --> Router["混合策略引擎 (PII + Watchdog)"]
        Router -->|"云端健康且非敏感"| Cloud["云端集群 (vLLM / SGLang / TRT-LLM)"]
        Router -->|"503 / 429 / 离线 / PII"| Local["Edge 运行时 (WebGPU / MLX / llama.cpp)"]
    end

    subgraph Eval["科学评估与报告"]
        Cloud --> Bench["开环 Poisson 压测框架"]
        Local --> Bench
        Bench --> Trace["不可变 JSONL 遥测"]
        Trace --> Pareto["SLA 掩码 Pareto 前沿"]
        Cloud --> Silicon["IR / PTX / SASS 剖析器"]
        Pareto --> Teardown["可复现架构 Teardown"]
        Silicon --> Teardown
    end
```

---

## 导航

* **上级：** [主文档索引](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 11：*AI Gateway*、路由与可靠性](../stage-11/README.md)
* **开始阅读：** [01 — *Edge Runtimes* 与统一内存架构](./01-edge-runtimes-and-unified-architecture.md)
