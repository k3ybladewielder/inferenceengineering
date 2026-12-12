# LLM Inference Engineering — Study Roadmap

**English (Default)** · [Português](./README.pt.md) · [简体中文](./README.zh-cn.md)

Documentary and curriculum base for **LLM Inference Engineering (24 Weeks · 4 Phases · 12 Stages · 60 Modules · 12 Benchmarked Projects)**, designed to guide engineers from bare-metal hardware physics, memory hierarchies, and custom GPU kernels through production serving engines, quantization, distributed/disaggregated inference, FinOps autoscaling, intelligent routing, and edge fallback architectures.

Open the [**Interactive Roadmap (`index.html`)**](../index.html) to browse phases visually and track your study progress directly in the browser.

## Available Languages

* **English (`en/`, default):** [Overview](./en/README.md) · [Complete Syllabus](./en/syllabus.md) · [24-Week Schedule](./en/schedule.md)
* **Português (`pt/`):** [Visão Geral](./pt/README.md) · [Syllabus Completo](./pt/syllabus.md) · [Cronograma de 24 Semanas](./pt/schedule.md)
* **简体中文 (`zh-cn/`):** [课程概览](./zh-cn/README.md) · [完整教学大纲](./zh-cn/syllabus.md) · [24周执行计划](./zh-cn/schedule.md)

---

## How to Study Iteratively Using the Site

The roadmap is structured as a continuous, iterative study loop combining the interactive landing page ([`index.html`](../index.html)), HTML stage workbooks (`pages/`), and deep Markdown study modules (`docs/`).

1. **Launch the main roadmap and configure your workspace**
   * Open [`../index.html`](../index.html) directly in a browser or serve the repository root locally (`python3 -m http.server`).
   * Select your preferred language (`PT`, `EN`, or `简体中文`) in the top bar. Language choice is persisted in `localStorage` (`ie_lang_v1`) across all pages.

2. **Target each study iteration with filters and search**
   * On the landing page, use the status chips (`All`, `Pending`, `Completed`) to isolate remaining work and the search box to locate specific concepts or tools (e.g., `KV Cache`, `Triton`, `PagedAttention`, `RDMA`).
   * If starting from scratch, follow **Phases 1 through 4** sequentially, as each stage builds directly on the hardware physics, serving primitives, and kernel foundations established earlier.

3. **Work through the stage page and modular guides**
   * Open any phase overview (e.g., [Phase 1](../pages/en/phase-1/index.html)) or jump straight into a stage page (e.g., [Stage 01](../pages/en/phase-1/stage-01.html)) to inspect the full stage guide (`.stage-guide`), topic index, study/project deliverable, and interactive completion status.
   * Study the **5 detailed modules per stage** under `pages/docs/` (with KaTeX mathematical typesetting, Mermaid diagrams, and a top scroll-reading progress bar) or read the source Markdown files in `docs/<lang>/`.

4. **Complete hands-on benchmarks and projects before marking completion**
   * Only check off a stage as completed after implementing and benchmarking its deliverable or portfolio project (profiling scripts, KV-cache calculators, Triton kernels, serving engines, or FinOps pipelines).
   * Completion state is saved locally in `localStorage` (`inference_engineering_roadmap_v1`) and stays synchronized across the main roadmap, phase pages, stage pages, and all three languages.

5. **Review empirically before advancing**
   * Before starting a new phase, switch the filter to `Completed` to revisit Roofline limits, KV Cache formulas, and SLO tradeoffs from earlier phases—especially **Phase 1**, which grounds all latency, memory-bandwidth, and MFU calculations.
   * Follow the recommended **Monday–Saturday cadence** over 24 weeks outlined in the [24-Week Schedule](./en/schedule.md), or use `Reset progress` whenever you want to run a fresh study cycle.

---

## Directory Layout

```text
inferenceengineering/
├── index.html                        # Interactive landing page (PT / EN / ZH-CN)
├── docs/
│   ├── README.md                     # Documentation hub (English default)
│   ├── README.pt.md                  # Documentation hub in Portuguese
│   ├── README.zh-cn.md               # Documentation hub in Simplified Chinese
│   ├── infe-eng-page2.gif            # Interactive roadmap demo GIF
│   ├── en/                           # Complete English curriculum
│   │   ├── README.md · syllabus.md · schedule.md
│   │   └── phase-1/ .. phase-4/      # 12 stages · 60 study modules
│   ├── pt/                           # Complete Portuguese curriculum
│   │   ├── README.md · syllabus.md · schedule.md
│   │   └── phase-1/ .. phase-4/
│   └── zh-cn/                        # Complete Simplified Chinese curriculum
│       ├── README.md · syllabus.md · schedule.md
│       └── phase-1/ .. phase-4/
└── pages/
    ├── en/ · pt/ · zh-cn/            # HTML phase and stage pages with progress sync
    └── docs/                         # Rendered HTML documentation pages
```
