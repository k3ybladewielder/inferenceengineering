# LLM Inference Engineering — 学习路线图

[English (Default)](./README.md) · [Português](./README.pt.md) · **简体中文**

本仓库提供 **LLM Inference Engineering（24 周 · 4 个阶段 · 12 个关卡 · 60 篇学习模块 · 12 个带 *benchmark* 的工程项目）** 的完整课程体系与文档基础，面向系统工程师，从 *bare-metal* 硬件物理特性、内存层级与自定义 GPU *kernel* 起步，循序深入生产级 *serving engine*、量化压缩、分布式与分离式推理（*disaggregated inference*）、FinOps 自动扩缩容、智能路由以及 *edge fallback* 架构。

您也可以直接打开[**交互式学习路线图（`index.html`）**](../index.html)，在浏览器中直观浏览各阶段内容并同步记录学习进度。

## 可用语言

* **English（`en/`，默认）：** [Overview](./en/README.md) · [Complete Syllabus](./en/syllabus.md) · [24-Week Schedule](./en/schedule.md)
* **Português（`pt/`）：** [Visão Geral](./pt/README.md) · [Syllabus Completo](./pt/syllabus.md) · [Cronograma de 24 Semanas](./pt/schedule.md)
* **简体中文（`zh-cn/`）：** [课程概览](./zh-cn/README.md) · [完整教学大纲](./zh-cn/syllabus.md) · [24周执行计划](./zh-cn/schedule.md)

---

## 如何利用页面进行迭代式学习

本路线图围绕“主页规划 → 关卡研读 → 模块精修 → 实测打卡 → 经验复盘”的闭环设计，将交互式主页（[`index.html`](../index.html)）、HTML 关卡页面（`pages/`）与深度 Markdown 模块（`docs/`）融为一体。

1. **打开交互式主页并完成基础设置**
   * 在浏览器中直接打开 [`../index.html`](../index.html)，或在仓库根目录启动本地静态服务（`python3 -m http.server`）。
   * 在顶部导航栏切换语言（`PT`、`EN` 或 `简体中文`）。语言偏好保存在浏览器的 `localStorage`（`ie_lang_v1`）中，并在所有页面间保持同步。

2. **使用状态筛选与搜索锁定本轮学习目标**
   * 在主页使用状态筛选按钮（`全部`、`待完成`、`已完成`）聚焦未完成内容，并使用搜索框按关键词快速检索技术概念或工具（例如 `KV Cache`、`Triton`、`PagedAttention`、`RDMA`）。
   * 若从头系统学习，建议按**第 1 至第 4 阶段**顺序推进，因为后续关卡直接建立在前期硬件物理特性、*serving* 原语与 *kernel* 基础之上。

3. **结合关卡页面与详细模块进行深度研读**
   * 进入对应阶段页面（例如[第一阶段中文页面](../pages/zh-cn/phase-1/index.html)）或直接打开关卡页面（例如[关卡 01](../pages/zh-cn/phase-1/stage-01.html)），查看完整的关卡导学（`.stage-guide`）、专题索引、学习/项目交付物及完成状态。
   * 随后在 `pages/docs/` 中阅读该关卡的 **5 个详细模块**（支持 KaTeX 数学公式渲染、Mermaid 架构/时序图以及顶部阅读进度条），或直接查阅 `docs/<lang>/` 下的 Markdown 原文。

4. **完成实战 *benchmark* 与项目后再勾选进度**
   * 只有在实际完成代码实现与实证 *benchmark* 验证（*profiling* 脚本、*KV Cache* 计算器、Triton *kernel*、*serving engine* 或 FinOps 流水线）后，才将对应关卡标记为已完成。
   * 完成状态保存在本地 `localStorage`（`inference_engineering_roadmap_v1`）中，并在主页、阶段页、关卡页以及三种语言版本之间自动同步。

5. **依托实测指标进行螺旋式复盘**
   * 开启新阶段前，可点击 `已完成` 筛选器快速回顾先前阶段的 *Roofline* 极限、*KV Cache* 公式与 SLO *trade-off*——尤其是支撑全课程延迟、显存带宽与 *MFU* 计算的**第一阶段**。
   * 建议按照[24 周执行计划](./zh-cn/schedule.md)保持**周一至周六**的稳定节奏；如需重新开始新一轮学习，可随时点击 `重置进度`。

---

## 目录结构

```text
inferenceengineering/
├── index.html                        # 交互式路线图主页（PT / EN / ZH-CN）
├── docs/
│   ├── README.md                     # 文档总览（英文默认版）
│   ├── README.pt.md                  # 葡萄牙语文档总览
│   ├── README.zh-cn.md               # 简体中文文档总览
│   ├── infe-eng-page2.gif            # 交互式路线图演示 GIF
│   ├── en/                           # 英文完整课程
│   │   ├── README.md · syllabus.md · schedule.md
│   │   └── phase-1/ .. phase-4/      # 12 个关卡 · 60 篇理论模块
│   ├── pt/                           # 葡萄牙语完整课程
│   │   ├── README.md · syllabus.md · schedule.md
│   │   └── phase-1/ .. phase-4/
│   └── zh-cn/                        # 简体中文完整课程
│       ├── README.md · syllabus.md · schedule.md
│       └── phase-1/ .. phase-4/
└── pages/
    ├── en/ · pt/ · zh-cn/            # 支持进度同步的阶段与关卡 HTML 页面
    └── docs/                         # 由 Markdown 渲染生成的 HTML 文档页面
```
