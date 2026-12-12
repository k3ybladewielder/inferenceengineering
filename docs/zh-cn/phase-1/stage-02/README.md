# 关卡 2：GPU 架构与现代芯片

[返回课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)

---

## 概述

现代大语言模型（*LLM*）推理性能完全受限于 GPU 芯片的物理约束：成千上万个并发线程如何跨流式多处理器（*SMs*）调度，字节如何从 *HBM3/HBM3e* 经由缓存与 *SRAM* 搬运至寄存器文件（*register files*），*Tensor Cores* 如何通过脉动矩阵运算摊销显存带宽，以及 NVIDIA *Hopper*（H100/H200）和 *Blackwell*（B200/GB200）中的架构创新如何消除数据搬运与量化瓶颈。

本关卡构建了关于 NVIDIA GPU 硬件架构、执行语义、显存物理机制以及生产级硬件遥测的第一性原理心智模型——为后续的 *Roofline* 建模（关卡 3）、*serving engine* 优化（第二阶段）以及自定义 *Triton/CUDA kernel* 工程（第三阶段）奠定基础。

---

## 主题目录

| # | 文档 | 核心硬件聚焦 | 关键技术要点 |
| :--- | :--- | :--- | :--- |
| **01** | [CUDA 执行层级](./01-cuda-execution-hierarchy.md) | *Grids*、*Thread Blocks*（*CTAs*）、*Warps*（32 线程）与 *SM* 硬件映射 | *SIMT* 执行、*Independent Thread Scheduling*（Volta+）、*active masks*、*predication* vs. *divergence* 串行化惩罚；零开销 *warp* 上下文切换、*warp schedulers* 与硬件停顿原因（内存依赖、执行依赖、*barriers*） |
| **02** | [GPU 显存层级](./02-gpu-memory-hierarchy.md) | *Register File*（256 KB/SM）、*Shared Memory*/*L1*、*L2* 缓存与 *HBM3/HBM3e* | 每线程寄存器压力与 *local memory spilling*；32 *bank* 架构、*bank conflicts*、广播与 *swizzling*；共享 *L2* 持久化策略与 *HBM* 堆叠/通道物理；32B *sector* 与 128B *cache-line* 事务、*coalesced* vs. 跨步访问计算与向量化加载 |
| **03** | [计算单元：CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md) | 标量 *FMA*（`FFMA`）vs. 矩阵乘加（`mma.sync`、`wgmma`、`tcgen05.mma`） | 操作数布局、脉动复用以及为何 *Tensor Cores* 比 FP32 *CUDA Cores* 快 $15\times$–$30\times+$；累加精度（FP32 累加器 vs. FP16/BF16/FP8 特性）与精确比特格式：*FP16*、*BF16*、*FP8*（*E4M3* vs. *E5M2*）及 *FP4*/*MXFP4*/*NVFP4* |
| **04** | [Occupancy 与现代架构（Hopper & Blackwell）](./04-occupancy-and-modern-architectures.md) | 理论 vs. 实测 *SM occupancy*、*Hopper* 特性与 *Blackwell* 双芯粒设计 | 硬件资源限制（寄存器、*SMEM*、*warp/block* 槽位）与 *Little's Law* 延迟隐藏；*Hopper* *TMA*、异步 `mbarrier`、*Thread Block Clusters*、*DSMEM*、*Transformer Engine* 与 *NVLink 4.0*；*Blackwell* 10 TB/s *NV-HBI*、*NVLink 5.0*/*NVLink-C2C*、带 *TMEM* 与原生 *MXFP4/NVFP4* 的第 5 代 *Tensor Cores* 及硬件解压引擎 |
| **05** | [硬件遥测（`nvidia-smi` & DCGM）](./05-hardware-telemetry.md) | `nvidia-smi dmon` vs. `dcgmi dmon` 硬件计数器与瓶颈诊断 | `sm_active`、`sm_occupancy`、`tensor_active` 与 `dram_active` 的精确硬件定义，以及 *NVLink/PCIe* 吞吐、降频位掩码与 *ECC* 计数；识别 *compute-bound*、*memory-bandwidth-bound*、*launch/latency-bound*、*interconnect-bound* 与热/功耗降频的遥测特征，以及为何 `GPU-Util` 会误导 LLM 工程师 |

---

## 页面导航

* **上级导航：** [第一阶段 / 文档概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **上一关卡：** [← 关卡 1：系统基础](../stage-01/README.md)
* **开始阅读：** [01 — CUDA 执行层级](./01-cuda-execution-hierarchy.md)
* **下一关卡：** [关卡 3：Transformer 与 MoE 推理剖析 →](../stage-03/README.md)
