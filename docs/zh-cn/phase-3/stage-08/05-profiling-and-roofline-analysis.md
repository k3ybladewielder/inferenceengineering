# 05 — *Profiling* 与 *Roofline* 分析

[上一篇：精确注意力算法](./04-exact-attention-algorithms-flashattention.md) | [关卡 8 目录](./README.md)

---

本指南说明如何使用 NVIDIA 的性能剖析工具与 ***Roofline* 模型**来度量 GPU *kernel* 的硬件效率，从而将性能瓶颈定位从盲目猜测转化为精确的工程修复。下文使用的每一个剖析工具、硬件计数器、停顿指标与 *Roofline* 术语都在首次使用前按依赖顺序加以定义。

## 核心概念与术语

### 1. 性能剖析工具与硬件测量
* ***Nsight Systems*（`nsys`）vs. *Nsight Compute*（`ncu`）：** `nsys` 是系统级时间线剖析器（微秒到秒级），覆盖 CPU 线程、*kernel* 启动间隙、*CUDA Streams* 与 *PCIe*/*NVLink* 传输。`ncu` 是单 *kernel* 微架构剖析器，深入检查 GPU 内部的硬件计数器。
* ***PMU*（硬件性能监控单元）、计数器复用（*Counter Multiplexing*）与 *Kernel Replay*：** ***PMUs*** 是位于每个 ***SM*（流式多处理器）**、缓存与内存控制器内部的物理事件计数器。由于一个 *SM* 仅有 8–32 个物理计数器槽位，`ncu` 通过 ***Kernel Replay*** 来收集数百个指标：它先为 GPU 显存打快照，用不同的计数器组重放运行该 *kernel* 15–45+ 遍，并在各遍之间恢复显存。

### 2. GPU 执行、内存层级与指令
* ***Warp*、*CTA*（线程块）、*Warp Scheduler* 与 *PC*（程序计数器）：** ***warp*** 是协同执行的 32 个线程；***CTA*** 是单个 *SM* 上的线程块。每个时钟周期，*SM* 的 ***Warp Scheduler*** 检查每个 *warp* 的 ***PC***（当前指令地址），挑选一个**就绪（*eligible*）**的 *warp* 发射指令，或者记录它为何**停顿（*stalled*）**。
* **GPU 内存层级（`HBM/DRAM`、`L2`、`L1/TEX`、`SRAM`、`Local Memory`）：** 片外 ***HBM/DRAM***（约 3.35 TB/s，约 500 周期延迟）、共享 ***L2 Cache***（约 12 TB/s）、每 *SM* 私有的 ***L1/TEX Cache* 与共享内存（*SRAM*）**（约 30+ TB/s，约 25 周期，32 *banks*），以及 **本地内存（`lmem`）**（线程寄存器溢出时使用的片外 *HBM*）。
* ***SM* 计算流水线（`Tensor Pipe`、`FP32 FMA`、`INT32`、`SFU / XU`、`LSU`）：** ***Tensor Cores***（`HMMA`/`GMMA`）执行矩阵数学；***FP32* `FMA`** 与 ***INT32*** 运行标量浮点/整数运算；***SFU / XU***（特殊函数单元）运行 `exp2f`（`MUFU.EX2`）与平方根倒数（`RSQ`）；***LSU***（加载/存储单元）处理内存操作。
* **关键指令与技术（`LDG.E.128`、`LDL`/`STL`、`LDS`、`ldmatrix`、`SHFL`、`S2R`、`cp.async`、*TMA*、`bar.sync`、`mbarrier`、*XOR Swizzling*）：** 128 位全局加载（`LDG.E.128`）、寄存器溢出加载/存储（`LDL`/`STL`）、共享内存加载（`LDS`、`ldmatrix`）、*warp* 洗牌（`SHFL`）、特殊寄存器读取（`S2R`）、异步 *HBM* 到 *SRAM* *DMA*（`cp.async`、Hopper ***TMA***）、屏障（`bar.sync`、`mbarrier`）以及无 *bank conflict* 的 ***XOR swizzling***。

### 3. *SpeedOfLight*、*Warp Stalls*、*Occupancy* 与 *Wave* 效应
* ***SpeedOfLight*（`SOL`）、`Compute (SM) %` 与 `Memory %`：** `ncu` 的顶层摘要，展示 *kernel* 在 *SM* 计算流水线（`sm__throughput...`）与内存子系统（`gpu__compute_memory_throughput...`）上相对于硬件持续峰值的最高利用率。
* **关键 *Warp* 停顿原因（`Warp State Statistics`）：**
  * **`stall_long_scoreboard`：** *Warp* 正在等待一次慢速的片外 *SM* 加载（命中 L2/*HBM* 的 `LDG`，或寄存器溢出的 `LDL`）。
  * **`stall_math_pipe_throttle`：** 操作数已就绪，但目标数学单元（*Tensor Core*、*FP32* 或 *SFU*）已 100% 满载。
  * **`stall_barrier`：** *Warp* 正在 `__syncthreads()` / `bar.sync` / `mbarrier` 处等待同 *CTA* 内的其他 *warps*。
  * **`stall_short_scoreboard`：** *Warp* 正在等待一次快速的 *SM* 本地操作（`LDS`/`ldmatrix`、L1 命中、`SHFL`、`S2R`），通常因 *SRAM bank conflicts* 而飙升。
* **理论 vs. 实测 *Occupancy*、*Little's Law* 与 *ILP*：** **理论 *occupancy*** 是 *kernel* 的 *CTA*/寄存器/*SRAM* 占用所允许的 *SM warp* 槽位最大比例；**实测 *occupancy***（`sm__warps_active...`）是运行期间的时间平均活跃比例。根据 ***Little's Law***（$\text{Concurrency} = \text{Bandwidth} \times \text{Latency}$），具有高 ***ILP*（指令级并行）**和 `LDG.E.128` 的 *kernels* 仅需 25–50% 的 *occupancy* 即可打满 *HBM*。
* ***Wave Quantization*、持久化 *Kernels*（*Persistent Kernels*）与 *Split-K*：** 启动一个不是 GPU *SM* 数量整数倍的 *CTA* 网格（例如在 132 个 *SMs* 上启动 133 个 *CTAs*）会让剩余 *SMs* 在最后一波中闲置（**尾部效应 *tail effect***）。**持久化 *Kernels***（每个 *SM* 常驻 1 个 *CTA* 从工作队列拉取任务）与 ***Split-K***（跨 *CTAs* 切分矩阵归约）可消除尾部波次。

### 4. *Roofline* 模型与 LLM 推理区间
* ***Roofline* 模型、*Arithmetic Intensity*（$I$）、*Ridge Point*（$I^*$）与分层 *Roofline*：** 在双对数坐标图上绘制 $I = \text{FLOPs} / \text{Bytes}$ 与可达成性能 $P = \min(P_{\text{peak}}, \text{BW}_{\text{peak}} \times I)$ 的关系。***Ridge Point***（$I^* = P_{\text{peak}} / \text{BW}_{\text{peak}}$）分隔了 *memory-bound* 斜坡与 *compute-bound* 平台。**分层 *Roofline*** 利用 *SASS FLOP* 计数器（`FADD`、`FMUL`、`FFMA`、`TensorOps`）与 `gpu__time_duration.sum`，在同一张图上分别为 *HBM*（`dram__bytes.sum`）、L2（`lts__t_bytes.sum`）与 L1/*SMEM*（`l1tex__t_bytes.sum`）绘制各自的屋顶。
* **LLM 区间与优化手段（`Prefill GEMM`、`Decode GEMV`、`W4A16`/`FP8`、`2:4 Sparsity`、`Operator Fusion`、`Split-Q`、`FA-3 Ping-Pong`）：** ***Prefill GEMM*** 是 *compute-bound*；***Decode GEMV*** 是 *HBM-bound*。**`W4A16`/`FP8` 量化**与 ***Operator Fusion*** 提高 $I$；**`2:4 Sparsity`** 通过 50% 结构化剪枝使 *Tensor Core* 峰值翻倍；***Split-Q*** 与 ***FlashAttention-3 Ping-Pong*** 减少屏障并将 *WGMMA* 与 *SFU Softmax* 重叠。

---

## 1. NVIDIA *Nsight Compute*（`ncu --set full`）工作机制

在优化 LLM 推理流水线时，PyTorch 内置的 `torch.profiler` 仅能显示算子名称和 *kernel* 总耗时——它无法告诉你为什么某个 *kernel* 在 GPU 内部跑得慢。为此，你需要在两个不同的时间尺度上使用互补的 NVIDIA 工具：
* ***Nsight Systems*（`nsys`）：** 系统级时间线剖析器（微秒到秒级）。捕获 CPU Python/C++ 线程、CUDA 驱动启动调用、流并发、*PCIe*/*NVLink* 传输以及 *kernel* 间启动间隙——非常适合诊断 *CUDA Graph* 优化机会与宿主机-设备同步停顿。
* ***Nsight Compute*（`ncu`）：** 单 *kernel* 微架构剖析器。拦截单个 CUDA *kernel*，并查询每个 *SM*、L1/TEX 缓存、L2 分片与 *HBM* 控制器内部的**硬件性能监控单元（*PMUs*）**，报告精确的时钟周期数、*warp* 停顿分布、*bank conflicts* 以及 *Roofline* 利用率。

### 生产环境 CLI 调用方式

切勿用 `--set full` 去剖析整段 100-*token* 的自回归生成循环——每个被剖析的 *kernel* 都会重放几十遍。应在预热之后隔离出精确的目标 *kernel* 调用：

```bash
# 跳过预热迭代后，剖析特定 Triton/CUDA kernel 的单次启动
ncu --set full \
    --kernel-name "regex:fused_add_rmsnorm.*" \
    --launch-skip 5 \
    --launch-count 1 \
    --target-processes all \
    -o rmsnorm_profile \
    python bench_kernel.py
```

* `--set full`：收集所有内置指标区块（`SpeedOfLight`、`SpeedOfLight_RooflineChart`、`MemoryWorkloadAnalysis`、`ComputeWorkloadAnalysis`、`SchedulerStats`、`WarpStateStats`、`Occupancy`、`SourceCounters`）。
* **无头模式导出 CSV/CLI 摘要：** `ncu --import rmsnorm_profile.ncu-rep --page details` 或 `--csv --metrics ...`。

### 为何 `ncu` 会重放 *Kernels*：硬件 *PMU* 计数器复用

一个 NVIDIA *SM* 仅包含少数固定数量的物理 *PMU* 计数器寄存器（通常每遍只能同时激活 8–32 个硬件事件计数器）。然而 `--set full` 需要收集**数百种不同的硬件指标**（*DRAM* 读写扇区、L2 命中率、*Tensor Core* 流水线周期、15+ 种 *warp* 停顿原因、共享内存 *bank conflicts*）。

为了在不产生互相干扰的前提下测量全部指标，`ncu` 使用 ***Kernel Replay***（默认模式）：
1. 在启动目标 *kernel* 之前，`ncu` 将该 *kernel* 触及（或可能触及）的所有可变 GPU 设备内存页打快照存入保存缓冲区（或宿主机/*pinned RAM*）。
2. `ncu` 以第 1 组 *PMU* 配置启动第 1 遍 *kernel*，读取计数器，**将修改过的 GPU 显存精确恢复至 *kernel* 执行前状态**，然后挂载第 2 组 *PMU* 重新启动第 2 遍——如此重复 **15 到 45+ 遍重放**。
3. **关键注意事项：** **千万不要**将 `ncu` 捕获中的挂钟时间戳当作端到端 *serving* 延迟；`ncu` 会串行化流并注入重放开销。但是，**单遍的 *SM* 周期数（`gpc__cycles_elapsed`）、吞吐量百分比以及 *Roofline FLOPs*/字节数**都是精确的物理硬件测量值！

```mermaid
sequenceDiagram
    participant CLI as "ncu CLI / Profiler 守护进程"
    participant Target as "CUDA 目标进程"
    participant Mem as "GPU 显存快照管理器"
    participant PMU as "SM 与内存硬件 PMUs"

    CLI->>Target: "拦截 cuLaunchKernel(target_kernel)"
    Target->>Mem: "保存可变 GPU 设备显存状态 (Pre-Kernel)"
    loop "第 k 遍 = 1 .. N (通常 15 到 45 遍)"
        CLI->>PMU: "配置第 k 组指标的 PMU 计数器"
        CLI->>Target: "确定性地重放 target_kernel"
        Target->>PMU: "在 SMs / L2 / HBM 上执行并累加计数器"
        PMU-->>CLI: "读取第 k 遍的原始硬件计数值"
        CLI->>Mem: "将 GPU 显存恢复至 Pre-Kernel 快照"
    end
    CLI->>Target: "恢复正常执行 (Kernel Replay 完成)"
    CLI->>CLI: "汇总 SOL %、Warp Stalls、Roofline 生成 .ncu-rep"
```

---

## 2. 解读 *SpeedOfLight*（`SOL`）：内存 vs. 计算吞吐量

任何 `ncu` 报告的第一个面板都是 **GPU *Speed Of Light* 吞吐量（*SOL*）**，它报告相对于目标 GPU 持续硬件峰值的两个汇总百分比：

1. **`Compute (SM) Throughput [%]`**（`sm__throughput.avg.pct_of_peak_sustained_elapsed`）：
   所有 *SM* 执行流水线（*Tensor Core* `HMMA`/`GMMA`、*FP32* `FMA`、*INT32*、*SFU* `XU`、加载/存储发射）中的最高利用率。
2. **`Memory Throughput [%]`**（`gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`）：
   GPU 内存子系统所有层级（`DRAM/HBM Bandwidth %`、`L2 Cache Throughput %` 以及 `L1/TEX / Shared Memory Throughput %`）中的最高利用率。

### 解读 *SOL* 四象限

| `Compute (SM) %` | `Memory %` | 物理区间 | 典型 LLM *Kernel* 与诊断行动 |
| --- | --- | --- | --- |
| **低（< 50%）** | **高（> 75%）** | ***Memory-Bound*** | *Decode GEMV*、*RMSNorm*、*RoPE*、*Softmax*。检查 `Memory Workload Analysis`，确认究竟是 ***DRAM*/*HBM*** 饱和（对流式访问而言是最优状态！），还是 ***L1*/*SMEM*** 饱和（*bank conflicts*！），抑或 ***L2*** 饱和。 |
| **高（> 75%）** | **低（< 60%）** | ***Compute-Bound*** | 大 *batch Prefill GEMM*、*FlashAttention-3*。检查 `Compute Workload Analysis` -> 验证瓶颈单元是 ***Tensor Pipe***，而非 *FP32*/*SFU*（`exp2f` 节流）。 |
| **高（> 75%）** | **高（> 75%）** | **均衡 / *Ridge-Point*** | 最优的中等 *batch GEMM* 或充分分块的注意力。接近理论硬件极限。 |
| **低（< 50%）** | **低（< 50%）** | **延迟 / 停顿受限（*Latency / Stall-Bound*）！** | 网格过小 / *SM* 波次利用率不足、过多 `__syncthreads()`、未合并的串行内存停顿，或寄存器溢出。**切勿盲猜——立即检查 `Warp State Statistics`。** |

---

## 3. *Warp* 停顿原因（`Warp State Statistics`）

在每一个时钟周期，*SM Warp Scheduler* 都会检查分配到其分区中的所有驻留 *warps*。每个 *warp* 要么处于 **就绪（*Eligible*）**（所有输入操作数均已在寄存器中准备完毕，可立即发射指令），要么 **已发射（*Issued*）**（被调度器选中在该时钟周期执行），要么处于 **停顿（*Stalled*）**（阻塞在等待内存、数学硬件或屏障上）。*Nsight Compute* 通过 `smsp__pcsamp_warps_issue_stalled_*` 对 *PC*（程序计数器）停顿原因进行采样，并报告每条指令在各种停顿状态下耗费的平均周期数。

理解这**四种关键停顿原因**，能将 *kernel* 优化从盲猜变成确定性工程：

### 1. `stall_long_scoreboard`（长记分牌 / 全局内存等待）
* **硬件含义：** *Warp* 试图执行一条指令，但其源寄存器仍在等待一个**变长延迟的片外 *SM* 内存加载**（命中 L2 或 *HBM* 的 `LDG`，或者来自本地内存的寄存器溢出 `LDL`）返回数据。
* **LLM *Kernels* 中的根本原因：**
  * 未使用 `cp.async` / *TMA* 多级预取的同步全局加载（`num_stages = 1`）。
  * 低 *occupancy*（每 *SM* 活跃 *warp* 数过少，无法掩盖约 400–800 周期的 *HBM* 延迟）。
  * 未合并读取（32 倍扇区重放拉长了返回时间）或寄存器溢出（`LDL`/`STL`）。
* **具体修复：** 启用多级软件流水线（`num_stages = 3..4`），配合合并的 `stride = 1` 使用 128 位向量化加载（`LDG.E.128`），将寄存器数压低至 255 以下以消除溢出，或增加 `num_warps` / 每 *SM* 活跃 *CTAs*。

### 2. `stall_math_pipe_throttle`（执行流水线饱和）
* **硬件含义：** *Warp* 的下一条指令已就绪（全部操作数都在寄存器中），**但目标数学执行单元已经 100% 忙于**服务此前 *warps* 的指令。
* **关键辨析（健康节流 vs. 病态节流）：**
  * **健康节流：** 在 *GEMM* 或 *FlashAttention* *kernel* 中，如果 *Tensor Cores*（`HMMA` / `GMMA`）达到 85–95% 利用率，高 `stall_math_pipe_throttle` 意味着你**成功打满了计算硅片**！
  * **病态节流：** 在注意力或激活 *kernels* 中，如果 `stall_math_pipe_throttle` 是由 ***SFU / XU*（`MUFU.EX2`、`RSQ`）**或 ***FP32* 流水线**引起的，同时 *Tensor Cores* 却在旁边闲坐，那么说明非矩阵乘操作（例如 *Softmax* `exp()`、*FP32* 重缩放或 `int64` 地址算术）正在拖垮整个 *kernel*！
* **具体修复（针对病态情况）：** 用 `exp2f` 替代 `expf`，将循环不变除法（`1/sqrt(d)`）外提，将 *Softmax* 除法推迟到尾声（*FA-2*），跨 *warpgroups* 重叠 *SFU* 与 *WGMMA*（*FA-3 Ping-Pong*），或保持内层偏移量为 `int32`。

### 3. `stall_barrier`（*CTA* 同步等待）
* **硬件含义：** *Warp* 抵达了线程块屏障（`__syncthreads()`、`bar.sync` 或 Hopper `mbarrier` 等待），正在空闲等待同一 *CTA* 内的兄弟 *warps* 抵达。
* **根本原因：**
  * *Warp* 工作负载不均衡（例如在因果 *FlashAttention* 中，*Warp 0* 提前撞上因果掩码早早完工，而 *Warp 3* 仍在处理完整的 $K$-*tiles*）。
  * 内层循环中屏障过多（例如每步都做跨 *warp* *SMEM* 归约，而非采用 *Split-Q* 或 *warp shuffles*）。
  * *Warp-specialized* *kernels* 中的生产者-消费者速率失配（生产者 *TMA warps* 跑得比消费者快，或反之）。
* **具体修复：** 用 *warp* 内 `__shfl_xor_sync` 替代 *CTA* 级 `__syncthreads()` 归约，将 *warps* 划分从 *Split-K* 改为 *Split-Q*（彻底消除屏障），或重新平衡生产者/消费者 *warpgroup* 比例。

### 4. `stall_short_scoreboard`（共享内存 / 短延迟等待）
* **硬件含义：** *Warp* 正在等待一个**固定/短延迟的 *SM* 本地操作**——主要是共享内存加载（`LDS`、`ldmatrix`）、*L1 cache* 命中、*warp shuffle*（`SHFL`）或特殊寄存器读取（`S2R`）。
* **根本原因：**
  * **共享内存 *Bank Conflicts*！** 一个 16 路或 32 路 *bank conflict* 会把约 25 周期的 *SRAM* 加载拉长到 400+ 周期，在数据上伪装成巨大的 `stall_short_scoreboard` 尖峰！
  * 缺乏指令交错（发出 `LDS` 后紧接着就在下一条指令上对该寄存器做 `FMA`/`MMA`，暴露了 20–30 周期的 *SRAM* 延迟）。
* **具体修复：** 对 *SRAM* 布局应用 ***XOR swizzling***（在 `ncu` 中验证 `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` 降至 0），并在 `ldmatrix` 与 `mma` 之间展开/交错独立数学指令。

---

## 4. *Occupancy* vs. 延迟隐藏与 *Wave Quantization*

### 理论 vs. 实测 *Occupancy*

* **理论 *Occupancy*：** 给定 *kernel* 的资源占用，每个 *SM* 上能够同时驻留的硬件 *warp* 槽位最大百分比（例如 Hopper H100 / Ampere A100 为 64 *warps*/*SM*；GA102/Ada 为 48 *warps*/*SM*）：
  $$\text{Occupancy}_{\text{theo}} = \frac{\min\left(W_{\max}, \; C_{\max} \cdot W_{\text{CTA}}, \; \left\lfloor \frac{\text{SMEM}_{\max}}{\text{SMEM}_{\text{CTA}}} \right\rfloor \cdot W_{\text{CTA}}, \; \left\lfloor \frac{R_{\max}}{R_{\text{thread}} \cdot 32} \right\rfloor\right)}{W_{\max}}$$
* **实测 *Occupancy*（`sm__warps_active.avg.pct_of_peak_sustained_active`）：** 执行期间实际观测到的时间平均活跃 *warps* 占比。即使理论 *occupancy* 为 100%，如果网格过小或存在尾部不均衡，实测 *occupancy* 也会暴跌。

### 破除“100% *Occupancy*”迷思（*Little's Law*）

GPU 优化中一个广为流传的误区是“将 *occupancy* 拉满到 100% 就能获得最快速度”。**事实上，性能顶尖的 *GEMM* 和 *FlashAttention-3* *kernels* 通常只运行在 25% 到 50% 的 *occupancy*（每 *SM* 16–32 个 *warps*）！**

将 ***Little's Law*** 应用于 *SM* 的内存流水线（类似于保持足够多并发异步 I/O 请求以打满高延迟网络链路），打满 *HBM* 带宽所需的在途字节数（或独立请求数）为：
$$\text{Required Concurrency} = \text{Bandwidth}_{\text{SM}} \times \text{Latency}_{\text{HBM}}$$

以一颗 H100 *SM* 为例：
* 全卡 *HBM3* 带宽 = $3,350\text{ GB/s}$ 分摊到 $132\text{ SMs} \implies$ 每 *SM* 约 $25.4\text{ GB/s}$。
* 在 $1.83\text{ GHz}$ *SM* 时钟下，即每 *SM* 每周期 $\approx \mathbf{13.9\text{ bytes/cycle}}$。
* 若 $L_{\text{HBM}} \approx 500\text{ cycles}$，则每个 *SM* 需要 **$13.9 \times 500 \approx 6,950\text{ bytes}$（约 54 条缓存行）**同时在途，才能完全隐藏 *HBM* 延迟。
* 如果一个 *kernel* 通过**指令级并行（*ILP*）**和 **128 位向量化加载（`LDG.E.128`）**实现并发：单个 32 线程 *warp* 发射一条 `LDG.E.128` 就会把 $32 \times 16 = 512\text{ bytes}$ 推入在途队列！仅仅 **14 个 *warps*/*SM*（约 22% *occupancy*）**——甚至 **4–8 个 *warps*** 通过 `cp.async` 发射 2–4 个独立预取——就足以打满整条 *HBM* 管道！
* 反之，强行追求 100% *occupancy* 会把寄存器压死在每线程 32 个，迫使 *tile* 尺寸（$B_M, B_N$）萎缩、算术强度暴跌并引发寄存器溢出。

### *Wave Quantization*（尾部效应）

一块 NVIDIA H100 SXM5 有 **132 个 *SMs***。假设一个 *kernel* 启动 $G$ 个 *CTAs*，且每个 *SM* 恰好能容纳 1 个 *CTA*：
* 启动 $G = 132$ 个 *CTAs* 在 **1 个完整波次（*wave*）**内执行完毕（**100% *SM* 利用率**）。
* 启动 $G = 133$ 个 *CTAs* 会迫使执行 **2 个波次**：第 1 波运行 132 个 *CTAs*；第 2 波仅运行 **1 个 *CTA*，而另外 131 个 *SMs* 彻底闲置！**平均 *SM* 利用率骤降至 $133 / (2 \times 132) = \mathbf{50.4\%}$——仅仅多出 1 个块就招致近 **2 倍的延迟惩罚**！

正因如此，生产级 *Triton*/CUDA *kernels* 会仔细调优 `BLOCK_M`/`BLOCK_N`，或者采用 **持久化 *Kernels*（*Persistent Kernels*）**（恰好启动 `132` 个工作者 *CTAs*，从原子工作队列中动态拉取 *tiles*）和 ***Split-K***，以确保总网格尺寸是 *SM* 数量的整数倍。

---

## 5. 实证 *Roofline* 绘图与分层屋顶

***Roofline* 模型**（Williams 等，2009）在**双对数坐标（*log-log scale*）**上绘制 *kernel* 的实证 **算术强度（*Arithmetic Intensity*）**（$I$，x 轴）与 **可达成性能（*Attainable Performance*）**（$P$，y 轴），受限于 GPU 的物理硅片上限。从物理上讲，总 *kernel* 运行时间受限于两个资源中较慢的一个：$T_{\min} = \max(\text{FLOPs} / P_{\text{peak}}, \; \text{Bytes} / \text{BW}_{\text{peak}})$。将 $\text{FLOPs}$ 除以 $T_{\min}$ 即可得到下方的 *Roofline* 方程：

### 精确 *Roofline* 方程与 H100 具体数值

1. **算术强度（$I$）：**
   $$I = \frac{\text{Total Useful FLOPs}}{\text{Total Bytes Transferred (at tier } \tau\text{)}} \quad \left[\frac{\text{FLOPs}}{\text{Byte}}\right]$$
2. **可达成性能天花板（$P_{\text{roof}}(I)$）：**
   $$P_{\text{roof}}(I) = \min\left(P_{\text{peak}}, \; \text{BW}_{\text{peak}} \times I\right)$$
3. ***Ridge Point*（$I^*$）：** 分隔 ***Memory-Bound* 斜坡** 与 ***Compute-Bound* 平台** 的临界强度：
   $$I^* = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}}$$

对于 **NVIDIA H100 SXM5**（$3.35\text{ TB/s}$ *HBM3*，约 $12\text{ TB/s}$ *L2* 持续带宽）：

| 计算单元 / 精度 | 峰值算力（$P_{\text{peak}}$） | *HBM3 Ridge Point*（$I^*_{\text{HBM}}$） | *L2 Ridge Point*（$I^*_{\text{L2}}$） |
| --- | --- | --- | --- |
| ***FP32 CUDA Cores*** | $67\text{ TFLOP/s}$ | $67 / 3.35 = \mathbf{20.0\text{ FLOP/B}}$ | $67 / 12 \approx \mathbf{5.6\text{ FLOP/B}}$ |
| ***FP16 / BF16 Tensor Cores*** | $989\text{ TFLOP/s}$ | $989 / 3.35 = \mathbf{295.2\text{ FLOP/B}}$ | $989 / 12 \approx \mathbf{82.4\text{ FLOP/B}}$ |
| ***FP8 Tensor Cores*** | $1,979\text{ TFLOP/s}$ | $1,979 / 3.35 = \mathbf{590.7\text{ FLOP/B}}$ | $1,979 / 12 \approx \mathbf{164.9\text{ FLOP/B}}$ |

### 分层 *Roofline*（*HBM* + *L2* + *L1*/*SMEM*）

当一个 *kernel* 展现出极高的 *L2 cache* 复用率时（例如跨多个 *token* 读取小型权重矩阵，或 *FlashDecoding* 读取共享查询），单条 *HBM Roofline* 可能会误导工程师。如果你只用 *FLOPs* 除以 `dram__bytes.sum`，一个 *kernel* 看上去可能**位于 *HBM Roofline* 上方**——这在物理上是完全可能的，因为那些字节是由更快的 ***L2 Cache*（约 12 TB/s）**或 ***L1*/*SMEM*（约 30+ TB/s）**提供的！

因此，*Nsight Compute* 的 `--section SpeedOfLight_RooflineChart`（以及 `HierarchicalRoofline`）利用各层级专属的算术强度在同一张图上绘制**三条嵌套的带宽天花板**：
* $I_{\text{HBM}} = \text{FLOPs} / \text{HBM Bytes}$（`dram__bytes.sum`）对比 *HBM3* 屋顶（$3.35\text{ TB/s}$）。
* $I_{\text{L2}} = \text{FLOPs} / \text{L2 Bytes}$（`lts__t_bytes.sum`）对比 *L2* 屋顶（约 $12\text{ TB/s}$）。
* $I_{\text{L1}} = \text{FLOPs} / \text{L1/SMEM Bytes}$（`l1tex__t_bytes.sum`）对比 *L1*/*SMEM* 屋顶（约 $30+\text{ TB/s}$）。

如果 $P_{\text{achieved}}$ 在 $I_{\text{HBM}} < I^*$ 处远低于 ***HBM* 屋顶**，说明存在 *HBM* 低效（未合并读取、停顿、低 *wave occupancy*）。如果 $I_{\text{HBM}}$ 已经紧贴 *HBM* 屋顶，**唯一**能跑得更快的办法就是沿着 x 轴向右移动（通过**量化 `W4A16`/`FP8`** 或 **算子融合**提高 $I$！）。

### 对数坐标 H100 分层 *Roofline* 图（*BF16 Tensor Core* 峰值）

*（坐标轴按 $\log_{10}$ 尺度绘制：x 轴显示算术强度 $I \in [0.25, 4096]$ FLOPs/Byte；y 轴显示 $\log_{10}(\text{GFLOP/s})$，其中 $3.0 = 1\text{ TFLOP/s}$，$4.0 = 10\text{ TFLOP/s}$，$5.0 = 100\text{ TFLOP/s}$，$6.0 = 1,000\text{ TFLOP/s}$。）*

```mermaid
xychart-beta
    title "H100 SXM5 分层 Roofline (BF16: 989 TFLOP/s 峰值, 3.35 TB/s HBM3, 12 TB/s L2)"
    x-axis ["0.25", "1", "4", "16", "64", "256", "1024", "4096"]
    y-axis "Log10 性能 (GFLOP/s)" 2.8 --> 6.2
    line [2.92, 3.53, 4.13, 4.73, 5.33, 5.93, 6.00, 6.00]
    line [3.48, 4.08, 4.68, 5.28, 5.89, 6.00, 6.00, 6.00]
```

*下方折线 = *HBM3* 屋顶（$3.35\text{ TB/s}$，*Ridge* 在 $I^* = 295\text{ FLOP/B}$，*BF16 Decode GEMV* 位于 $I \approx 1..8$ 附近，*Prefill GEMM* / *FA-3* 位于 $I \ge 300$）。上方折线 = *L2 Cache* 屋顶（约 $12\text{ TB/s}$，*Ridge* 在 $I^* = 82\text{ FLOP/B}$）。*

### 从 *Nsight Compute* 提取 *Roofline* 坐标

```bash
# 收集精确的 FLOPs 与 DRAM/L2 字节数以进行实证 Roofline 绘图
ncu --metrics \
  sm__sass_thread_inst_executed_op_fadd_pred_on.sum,\
  sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
  sm__sass_thread_inst_executed_op_ffma_pred_on.sum,\
  sm__ops_path_tensor_src_bf16_dst_fp32.sum,\
  dram__bytes.sum,\
  lts__t_bytes.sum,\
  gpu__time_duration.sum \
  --csv python bench_kernel.py > roofline_raw.csv
```

根据 CSV 输出计算：
$$\text{Total FLOPs} = \text{FADD} + \text{FMUL} + 2 \cdot \text{FFMA} + \text{TensorOps}$$
$$I_{\text{HBM}} = \frac{\text{Total FLOPs}}{\text{dram\_\_bytes.sum}}, \qquad P_{\text{empirical}} = \frac{\text{Total FLOPs}}{\text{gpu\_\_time\_duration.sum (seconds)} \times 10^{9}}\text{ [GFLOP/s]}$$

---

## 6. 端到端瓶颈诊断决策流

```mermaid
flowchart TD
    Start["运行 ncu --set full -> 检查 SOL Throughput %"] --> CheckQuadrant{"Compute % vs Memory %"}

    CheckQuadrant -->|"Memory > 75%, Compute < 50%"| MemBound["Memory-Bound 区间 (Ridge Point 左侧)"]
    MemBound --> CheckTier{"哪一层级饱和? (HBM vs L2 vs L1/SMEM)"}
    CheckTier -->|"DRAM/HBM 饱和"| OptHBM["最优流式传输: 融合算子, 量化 (W4A16/FP8) 以提高强度 I"]
    CheckTier -->|"L1/SMEM 饱和"| OptSMEM["检查 Bank Conflicts -> 应用 XOR Swizzling"]
    CheckTier -->|"低扇区效率 (< 50%)"| OptCoal["未合并访问 -> 修复 Stride-1 对齐并使用 LDG.E.128"]

    CheckQuadrant -->|"Compute > 75%, Memory < 60%"| CompBound["Compute-Bound 区间 (Ridge Point 右侧)"]
    CompBound --> CheckPipe{"检查流水线利用率与 stall_math_pipe_throttle"}
    CheckPipe -->|"Tensor Pipe 饱和"| OptDone["接近硅片峰值 (使用 FP8 / 2:4 Sparsity 抬高屋顶)"]
    CheckPipe -->|"SFU / FP32 流水线饱和"| OptSFU["削减非矩阵乘 FLOPs: exp2f, 延迟 Softmax, FA-3 Ping-Pong"]

    CheckQuadrant -->|"两者均 < 50% (Latency / Stall-Bound)"| LatBound["Latency-Bound 区间 (低于两个屋顶！)"]
    LatBound --> CheckStall{"检查排名第一的 Warp Stall 原因"}
    CheckStall -->|"stall_long_scoreboard"| FixLong["增加 cp.async/TMA 级数, 修复寄存器溢出 (LDL/STL), 提高 Occupancy"]
    CheckStall -->|"stall_short_scoreboard"| FixShort["修复 SRAM Bank Conflicts (XOR Swizzle), 交错独立数学指令"]
    CheckStall -->|"stall_barrier"| FixBar["用 Warp Shuffles 替代 bar.sync, 均衡 Causal Tiles / Warpgroups"]
    CheckStall -->|"低实测 Occupancy / Wave Tail"| FixGrid["调优 BLOCK_SIZE / Split-K / Persistent Kernel 为 SM 数量整数倍"]
```

---

## 页面导航

* **上一篇：** [04 — 精确注意力算法（FlashAttention）](./04-exact-attention-algorithms-flashattention.md)
* **目录：** [关卡 8 概览](./README.md)
* **课程体系：** [完整教学大纲](../../syllabus.md)
