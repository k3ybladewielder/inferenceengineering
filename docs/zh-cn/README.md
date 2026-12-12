# 大语言模型推理工程（LLM Inference Engineering）

本项目是一个结构化的 **24 周**工程课程体系与作品集 *monorepo*，专注于 **LLM Inference Engineering**——涵盖从 *bare-metal* 硬件物理特性与自定义 GPU *kernel* 到分布式 *serving*、FinOps 以及 *edge fallback* 架构的全部内容。

项目目标是将底层系统理论与 **12 个带 *benchmark* 的具体工程项目**紧密结合，通过实证指标（延迟、*throughput*、显存带宽、*MFU* 与 *unit economics*）验证每一项优化。

## 交互式路线图与学习网站

您可以通过位于 [`../../index.html`](../../index.html) 的静态交互式网站浏览课程体系并追踪学习进度（可直接在浏览器中打开，或在 `inferenceengineering/` 目录启动本地 HTTP 服务，例如 `python3 -m http.server`）：

* **同步进度追踪：** 在主路线图（`../../index.html`）、任意阶段概览页（`../../pages/zh-cn/phase-*/index.html`）或每个关卡页面顶部（`../../pages/zh-cn/phase-*/stage-*.html`）勾选已完成关卡。进度保存在浏览器的 `localStorage` 中，并在页面、标签页及三种语言版本（`PT | EN | 简体中文`）之间实时同步。
* **筛选与搜索：** 按完成状态（`全部`、`待完成`、`已完成`）筛选关卡，跨专题与交付物进行关键词检索，并展开或收起关卡详情。
* **滚动阅读进度条：** 每个 HTML 页面（路线图、阶段页、关卡页与学习指南）顶部均配有阅读进度条，随页面滚动实时追踪阅读进度。
* **渲染版学习指南：** `docs/` 下的所有 Markdown 指南在 `../../pages/docs/` 中均配有对应的 HTML 页面，完整渲染 LaTeX 数学公式（KaTeX）与 Mermaid 架构图。

<p align="center">
  <img src="../infe-eng-page2.gif" alt="交互式路线图演示" width="680" />
</p>

## 文档结构

* [**完整教学大纲 (`syllabus.md`)**](./syllabus.md) — 涵盖全部 4 个阶段、12 个关卡、核心技术专题、学习交付物以及 12 个实战作品集项目。
* [**24 周执行计划 (`schedule.md`)**](./schedule.md) — 按周推进的执行计划（周一至周六节奏）、交付物、验证标准及 GPU 成本管理建议。

### 分阶段与分关卡学习模块

详尽的技术学习指南（按关卡及教学大纲中的每个专题拆解，配备 Mermaid 架构流程图与执行时序图）分别组织在各阶段目录中：

* **`phase-1/` — 硬件基础、芯片物理与模型解剖** *（第 1–4 周）*
  * [关卡 1：系统基础](./phase-1/stage-01/README.md)
  * [关卡 2：GPU 架构与现代芯片](./phase-1/stage-02/README.md)
  * [关卡 3：*Transformer* 与 *MoE* 推理剖析](./phase-1/stage-03/README.md)
* **`phase-2/` — *Serving Engines*、内存与模型压缩** *（第 5–10 周）*
  * [关卡 4：*Serving Engines* 与 *Constrained Decoding*](./phase-2/stage-04/README.md)
  * [关卡 5：*KV Cache* 与内存层级](./phase-2/stage-05/README.md)
  * [关卡 6：大规模量化与压缩](./phase-2/stage-06/README.md)
* **`phase-3/` — *Kernels*、高级并行与分布式系统** *（第 11–18 周）*
  * [关卡 7：*Speculative Decoding* 与高级并行](./phase-3/stage-07/README.md)
  * [关卡 8：*Kernel* 级优化](./phase-3/stage-08/README.md)
  * [关卡 9：分布式与分离式推理（*Disaggregated Inference*）](./phase-3/stage-09/README.md)
* **`phase-4/` — FinOps、智能路由、*Edge* 与作品集** *（第 19–24 周）*
  * [关卡 10：*Autoscaling*、FinOps 与推理经济学](./phase-4/stage-10/README.md)
  * [关卡 11：*AI Gateway*、路由与可靠性](./phase-4/stage-11/README.md)
  * [关卡 12：*Edge Inference* 与作品集](./phase-4/stage-12/README.md)

## 核心支柱

1. **芯片与模型物理：** 内存层级、*CUDA* / *Tensor Cores*、*Roofline* 建模、*Prefill* 与 *Decode* 瓶颈以及 *KV Cache* 数学计算。
2. **生产级 *Serving* 与压缩：** *Continuous Batching*、*PagedAttention*、*Grammar-Constrained Decoding*、分层 *KV Offloading* 与 *FP4*/*FP8* 量化。
3. ***Kernels* 与分布式扩展：** *Speculative Decoding*、*Triton kernels*、*FlashAttention*、*Nsight Compute* 性能剖析、分离式 *Prefill*/*Decode* 集群以及 *MoE Expert Parallelism*。
4. **弹性与经济学：** 基于队列的 GPU *autoscaling*（*KEDA*）、*Semantic AI Gateways*、*Complexity Routing*、*WebGPU*/*MLX* *Edge Fallback* 以及 *Pareto* 前沿 *benchmarking*。
