# 关卡 6：大规模量化与压缩

**第二阶段 — *Serving Engines*、内存与模型压缩**

[← 返回文档索引](../../README.md) · [完整教学大纲](../../syllabus.md)

---

## 关卡概览

大语言模型推理运行在两个物理机制截然不同的区间之中：**受限于显存带宽的 *memory-bandwidth-bound* 自回归 *decode***（每生成一个 *token* 都迫使 GPU 从 HBM 向 SRAM/寄存器流式读取数 GB 的权重，而仅执行极少的算术运算）以及**受限于算力的 *compute-bound* *prefill***（长输入提示词打满 *Tensor Core* 的矩阵乘加吞吐）。

**量化与压缩**通过降低权重与激活值的位宽及结构密度，直接击中这两大瓶颈——同时缩减总 VRAM 占用，使更大模型能够装入更少、更廉价的 GPU。然而，由于大语言模型存在突现的通道维激活 *outliers*、不均衡的权重显著性以及硬件格式失配，朴素的四舍五入取整会彻底摧毁模型精度。

关卡 6 系统覆盖大规模模型压缩的端到端物理机制、核心算法、芯片执行路径与科学验证方法：

1. **比特级格式与缩放数学：** 低精度浮点格式（`FP8`、`FP4`、`NF4`、`MXFP4`/`MXFP8`）与整数格式（`INT8`、`INT4`）如何在动态范围与尾数精度之间权衡，以及缩放粒度如何决定元数据开销与 GEMM 内层循环融合。
2. ***Outliers* 与训练后校准：** 为何参数量超过 ~6.7B 的模型会涌现极端的通道维激活 *outliers*，以及 *SmoothQuant*、*AWQ* 和 *GPTQ* 如何通过尺度迁移、显著性保护与二阶 Hessian 误差补偿从数学上化解这一难题。
3. **芯片执行物理（*W4A16* vs. *W8A8*）：** 为何仅权重的寄存器即时反量化（`Marlin`）主导小批 *decode*，而原生 8 位 *Tensor Core* 执行（`FP8`/`INT8`）主导 *prefill* 与大 *batch*——并给出精确的 *Roofline* 交叉批大小推导。
4. **结构化稀疏与剪枝：** NVIDIA `2:4` 结构化稀疏 *Tensor Cores* 如何借助 2 比特元数据索引存储压缩非零块，*Wanda* 与 *SparseGPT* 如何在不重新训练的前提下完成剪枝，以及稀疏性如何与低比特量化在 *Roofline* 上产生非平凡交互。
5. **科学质量评估：** 为何滑动窗口 *perplexity* 只是必要而非充分条件，*logit* *KL divergence* 如何揭示 `argmax` 看不到的分布偏移，以及 `lm-evaluation-harness`、工具调用与 *Needle-in-a-Haystack* 测试如何防范静默的灾难性退化。

---

## 专题索引

| # | 专题 | 核心概念 |
| :--- | :--- | :--- |
| **01** | [数值表示](./01-numerical-representation.md) | `FP8`（`E4M3`/`E5M2`）、`FP4`（`E2M1`）、`NF4`、OCP `MXFP4`/`MXFP8`（`E8M0`）、对称/非对称 `INT8`/`INT4`、缩放粒度 |
| **02** | [*Outliers* 与校准](./02-outliers-and-calibration.md) | 突现激活 *Outliers*（>6.7B）、*SmoothQuant* 尺度迁移、*AWQ* 显著性缩放、*GPTQ* 逆 Hessian 误差补偿 |
| **03** | [硬件执行：*W4A16* vs. *W8A8*](./03-hardware-execution-w4a16-vs-w8a8.md) | *W4A16* 寄存器即时反量化（`Marlin`）vs. *W8A8* 原生 *Tensor Core MMA*、*Roofline* 交叉批大小 $B^*$ |
| **04** | [稀疏性与 *Pruning*](./04-sparsity-and-pruning.md) | NVIDIA `2:4` 结构化稀疏、2 比特元数据开销、*Wanda* 与 *SparseGPT*、`2:4` 与 `INT4`/`FP8` 的叠加组合 |
| **05** | [科学质量评估](./05-scientific-quality-evaluation.md) | 滑动窗口 *Perplexity*（WikiText-2/C4）、*Logit KL Divergence*、`lm-evaluation-harness`（MMLU/GSM8K/HumanEval/IFEval）、隐蔽失效模式 |

---

## 关卡架构导图

```mermaid
flowchart LR
    A["01 数值格式 (FP8, FP4, NF4, MXFP4, INT4/8)"] --> B["02 校准与 Outliers (SmoothQuant, AWQ, GPTQ)"]
    B --> C["03 硬件执行 (W4A16 Marlin vs W8A8 MMA)"]
    B --> D["04 稀疏性与 Pruning (2:4 稀疏 TC, Wanda, SparseGPT)"]
    C --> E["05 科学评估 (PPL, KL-Div, Harness, NIAH)"]
    D --> E
```

---

## 导航

* **上级：** [文档索引](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 5：*KV Cache* 与内存层级](../stage-05/README.md)
* **开始阅读：** [01 — 数值表示](./01-numerical-representation.md)
* **下一关卡：** [关卡 7：*Speculative Decoding* 与高级并行 →](../../phase-3/stage-07/README.md)
