# 关卡 08：*Kernel* 级优化

[返回课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)

**第三阶段：*Kernels*、高级并行与分布式系统**

---

## 关卡概述

高层 *serving engines*（vLLM、SGLang、TensorRT-LLM）只有当底层的计算与访存 *kernels* 彻底消除冗余的 *HBM* 流量、硬件流水线气泡以及 CPU 分发延迟时，才能真正发挥出 GPU 硅片的理论极限。在 LLM 推理中，***decode*** 阶段绝大多数情况下受限于 *HBM* 显存带宽和 *kernel* 启动开销，而 ***prefill*** 阶段则受限于 *Tensor Core* 吞吐量以及注意力的 $O(N^2)$ 复杂度扩展。

关卡 8 从 *serving engine* 抽象层直接下潜至 **GPU 流式多处理器（*SM*）**、***Warp Scheduler***、**共享内存（*SRAM*）**以及 **CUDA 驱动/运行时**边界。它构建了在 *Triton* 中编写自定义融合 *kernels*、设计无 *bank conflict* 的内存流水线、通过 *CUDA Graphs* 消除启动开销、理解从 *FlashAttention-1* 到 *Hopper* *FlashAttention-3* 的精确分块注意力算法，以及借助 NVIDIA *Nsight Compute* 和分层 *Roofline* 建模定量诊断硬件瓶颈所需的全部理论与实战基础。

### 端到端优化闭环

```mermaid
flowchart TD
    A["1. 在 Triton 中编写 Tile Kernel (SPMD, Pointers, Masks, Autotune)"] --> B["2. 优化内存层级 (128B Coalescing, XOR SRAM, cp.async)"]
    B --> C["3. 消除数据流量与启动开销 (垂直/水平融合, CUDA Graphs)"]
    C --> D["4. 分块精确注意力 (Online Softmax, FA-2 Split-Q, FA-3 TMA/WGMMA)"]
    D --> E["5. 性能剖析与验证 (ncu SOL, Warp Stalls, 分层 Roofline)"]
    E -->|"Memory-Bound 或高 Stalls"| B
    E -->|"Launch-Bound 间隙"| C
    E -->|"接近 Roofline 天花板"| F["生产级推理 Kernel"]
```

---

## 专题目录

| # | 专题 | 核心技术概念 |
| --- | --- | --- |
| **01** | [**Triton 编程模型**](./01-triton-programming-model.md) | 块级 *SPMD* 执行、`tl.program_id`、2D/3D 步长指针算术、边界掩码与中性填充（`other`）、编译器托管的 *TTGIR* *SRAM* 布局与 *coalescing*、`@triton.autotune`（`BLOCK_SIZE`、`num_warps`、`num_stages`）、带注释的融合 *RMSNorm* *kernel* |
| **02** | [**Kernel 内存优化**](./02-kernel-memory-optimization.md) | 128B *cache lines* 与 32B *sectors*、*coalesced* vs. 跨步 *HBM* 访问、显式 *SRAM tiling*、32 *bank* 共享内存物理特性与 *XOR swizzling*、128 位向量化加载（`ld.global.v4.b32`）、寄存器压力与 *HBM* 本地内存溢出（*spilling*）、`cp.async` 与 *TMA* 多级软件流水线 |
| **03** | [**Operator Fusion 与 CUDA Graphs**](./03-operator-fusion-and-cuda-graphs.md) | 通过 *kernel fusion* 削减 *HBM* 字节流量（`Residual + RMSNorm + FP8/INT8 Quant`、`SwiGLU`）、水平融合 vs. 垂直融合、CPU 启动开销物理机制（约 5–20 µs/*kernel*）、`cudaStreamBeginCapture` / `torch.cuda.CUDAGraph`、静态形状约束、*batch bucketing* 与填充 |
| **04** | [**精确注意力算法**](./04-exact-attention-algorithms-flashattention.md) | 为何标准注意力会在 *HBM* 中实体化 $O(N^2)$ 中间矩阵、单遍 *Online Softmax*（$m, \ell, \alpha$）、*FlashAttention-1* vs. *FlashAttention-2* 外层 $Q$ 分块、*FlashAttention-3* *Hopper* *warp-specialization*（*TMA Producers*、*WGMMA Consumers*、*Ping-Pong softmax* 重叠）、*FP8 Hadamard* 非相干处理 |
| **05** | [**Profiling 与 Roofline 分析**](./05-profiling-and-roofline-analysis.md) | `ncu --set full` *kernel replay* 机制、*SpeedOfLight*（`Memory Throughput %` vs. `Compute (SM) Throughput %`）、*Warp Stall Reasons*（`long_scoreboard`、`math_pipe_throttle`、`barrier`、`short_scoreboard`）、*occupancy* vs. 延迟隐藏与 *wave quantization*、实证 H100 *Roofline* 绘图 |

---

## 页面导航

* **上级导航：** [第三阶段概览与项目文档](../../README.md) | [完整教学大纲（关卡 8）](../../syllabus.md#stage-8-kernel-level-optimization)
* **上一关卡：** [← 关卡 7：Speculative Decoding 与高级并行](../stage-07/README.md)
* **开始阅读：** [01 — Triton 编程模型](./01-triton-programming-model.md)
* **下一关卡：** [关卡 9：分布式与分离式推理 →](../stage-09/README.md)
