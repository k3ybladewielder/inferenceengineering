# 关卡 1：系统基础

[返回课程概览](../../README.md) | [完整教学大纲](../../syllabus.md)

---

## 概述

现代大语言模型（*LLM*）推理引擎——无论是 *vLLM*、*SGLang*、*TensorRT-LLM* 还是自定义 *runtime*——本质上都是包裹在 Python 控制平面中的分布式、硬件加速的系统级程序。当一个推理部署在拥有高速 *Tensor Cores* 的情况下，依然遭遇高首字延迟（*TTFT*，*Time-to-First-Token*）、抖动的词元间延迟（*ITL*，*Inter-Token Latency*）、缓慢的冷启动（*cold starts*）或低 GPU 利用率时，根本原因往往隐藏在**模型架构之下**：例如 *PCIe DMA* 停顿、虚拟内存 *page faults*、*NUMA* 跨 *socket* 流量、Python *GIL* 竞争，或者调度器/*tokenizer* *hot path* 上未合并的 CPU 缓存访问。

**关卡 1：系统基础** 旨在构建贴近 *bare-metal* 的底层心智模型，使你能够严谨地推理数据在 CPU、内存、存储、互联总线、操作系统 *kernel* 以及加速器之间搬运的每一个字节与执行的每一个时钟周期。

```mermaid
flowchart LR
    Disk["NVMe 存储 (10-80 us, 7-14 GB/s)"] -->|"Page Cache / mmap / GDS"| HostMem["DDR5 主机 RAM 与 NUMA (70-100 ns, 300-460 GB/s)"]
    HostMem -->|"基于 PCIe Gen4/Gen5 的 Pinned DMA"| GPU["GPU / NPU 加速器 (SIMT / Systolic)"]
    HostMem -->|"64B Cache Lines (L3 -> L2 -> L1)"| CPU["主机 CPU (MIMD + AVX-512/NEON)"]
    CPU -->|"Zero-Copy FFI & DLPack"| Native["C++ / Rust Hot Path"]
    Native -->|"异步 Kernel Launch (无 GIL)"| GPU
    Profiler["性能剖析栈 (py-spy, cProfile, tracemalloc, torch.profiler)"] -.->|"观测停顿与 Bubbles"| CPU
    Profiler -.->|"CUPTI 时间线"| GPU
```

---

## 主题目录

| # | 文档 | 核心系统聚焦 | 对 LLM 推理的直接影响 |
| :--- | :--- | :--- | :--- |
| **01** | [内存层级与总线](./01-memory-hierarchy-and-buses.md) | *Registers*、L1/L2/L3 *caches*、64B *cache lines*、DDR5、*PCIe Gen4/Gen5*（`128b/130b`）、NVMe、*Little's Law* | 冷启动权重加载时间、H2D/D2H *KV offloading* 上限、单核与多核带宽饱和度 |
| **02** | [硬件执行模型](./02-hardware-execution-models.md) | CPU（*MIMD/SIMD*、*OoO*、*branch prediction*）、GPU（*SIMT warps*、0 周期 *oversubscription*）、NPU（*Weight/Output-Stationary Systolic Arrays*） | 为何 CPU 负责 *tokenization*/调度、为何 GPU 能隐藏 *HBM* 延迟，以及为何 NPU 擅长 *Prefill GEMM* 但在 `batch=1` *Decode* 时利用率不足 |
| **03** | [面向 I/O 与内存的 Linux 内部机制](./03-linux-internals-for-io-and-memory.md) | 虚拟内存、*TLBs*、2MB/1GB *Huge Pages*、*Page Cache*、`mmap`、*zero-copy I/O*、`mlock`/`cudaHostAlloc`、*NUMA* | 亚毫秒级 `safetensors` 加载、通过 *pinned memory* 避免 2x–5x *PCIe DMA* 降速、消除跨 *socket* *UPI/xGMI* 惩罚 |
| **04** | [热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md) | 手动内存管理、*RAII*、Rust *ownership/borrowing*、*AoS* vs. *SoA*、*false sharing*、*AVX-512/NEON*、OpenMP/Rayon、`PyO3`/`nanobind`、*DLPack* | 跨 Python/Rust/C++/GPU 的 *zero-copy* 张量共享（`DLManagedTensor`）、高 *throughput* *sampling*、语法掩码与 *tokenization* |
| **05** | [Python 性能剖析](./05-python-profiling.md) | Python *GIL* 机制、`py-spy` *flamegraphs*、`cProfile`、`tracemalloc`、`torch.profiler` 与 *Perfetto* 追踪 | 定位 *GIL* 导致的 GPU 饥饿、诊断 CPU *launch overhead*、检测内存泄漏，以及消除隐式 `.item()` / `.cpu()` 同步停顿 |

---

## 页面导航

* **上级导航：** [第一阶段 / 文档概览](../../README.md) | [完整教学大纲](../../syllabus.md)
* **开始阅读：** [01 — 内存层级与总线](./01-memory-hierarchy-and-buses.md)
* **下一关卡：** [关卡 2：GPU 架构与现代芯片 →](../stage-02/README.md)
