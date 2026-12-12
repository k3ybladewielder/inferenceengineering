# 05 — 硬件遥测（`nvidia-smi` & *DCGM*）

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[04 — Occupancy 与现代架构](./04-occupancy-and-modern-architectures.md)

---

本文档解释如何在生产环境中测量 GPU 究竟在做什么、为什么常见的表面指标会产生严重误导，以及如何根据硬件计数器诊断 LLM *serving* 瓶颈。掌握这些遥测层级可以避免 GPU 算力浪费与错误的自动扩缩容配置。

## 核心概念与术语

本指南中使用的所有技术术语、缩写、硬件计数器与推理概念均按依赖顺序定义如下：

* **遥测与监控层级（`nvidia-smi`、*NVML*、*DCGM*、`ncu`）：**
  * ***NVML*（NVIDIA 管理库）与 `nvidia-smi`：** 轻量级驱动 API 与命令行工具（`nvidia-smi dmon`），轮询粗粒度的操作系统/驱动状态，如温度、功耗、频率以及是否有 *kernel* 在运行。
  * ***DCGM*（数据中心 GPU 管理器）与 `nv-hostengine`：** NVIDIA 的生产级遥测守护进程（`nv-hostengine`）及命令行工具（`dcgmi dmon`），以极低开销（~0.2%–1%）采样真实的硅片活动计数器，常导出至 ***Prometheus***（开源时序监控系统）。
  * ***Nsight Compute*（`ncu`）：** 离线 *kernel* 剖析器，通过重放 *kernels* 来检查 *warp* 停顿、缓存命中率与 ***Roofline***（算力 vs. 显存带宽天花板）行为——开销过大（$10\times$–$50\times$ 减速），不能用于线上真实流量。
* ***PMC*（性能监控计数器）/ *PMU* 与驱动 *IOCTL*：** 位于 *SMs*、L2、*HBM* 与 *NVLink* 内部的专用硬件计数器——统称为 ***PMU*（性能监控单元）**——*DCGM* 通过操作系统 ***IOCTL***（向 GPU 驱动发出的输入/输出控制类系统调用）读取并重置它们。
* **`GPU-Util`（`sm`）vs. *DCGM* 剖析字段（`DCP` / `DCGM_FI_PROF_*`）：** `GPU-Util` 仅测量 GPU 上存在*至少一个*活跃 *kernel* 的时间百分比（哪怕只有一个线程！）。真实的芯片利用率需要 *DCGM* 剖析（`DCP`）计数器：
  * **`sm_active`：** 存在 $\ge 1$ 个驻留 *warp* 的周期占比，在所有 *SMs* 上取平均。
  * **`sm_occupancy`：** 跨所有 *SMs* 和周期的总 *warp* 槽位（例如每 *SM* 64 个）被占用的比例。
  * **`tensor_active`：** *Tensor Core* 矩阵流水线处于活跃状态的周期占比。
  * **`dram_active`：** *HBM* 读写总线实际传输数据的周期占理论峰值周期的比例。
  * **`fp16/fp32/fp64_active`：** 非 *Tensor* 的标量 *CUDA Core ALU* 流水线执行指令的周期占比。
* ***PCIe Root Complex*、*H2D* 与 *P2P NVLink*：** ***PCIe***（*Peripheral Component Interconnect Express*）是连接 CPU 与 GPU 的主板总线；***H2D*** 指主机到设备内存拷贝；***P2P*（点对点）*NVLink*** 是绕过 *PCIe* 的直连高速 GPU 到 GPU 互联。
* ***TDP*、频率（`pclk`、`mclk`）、温度（`gtemp`、`mtemp`）与降频（`nvmlClocksThrottleReasons`）：** ***TDP*（热设计功耗）**是最大功耗预算（H100 SXM5 为 700 W）。`pclk` 是 *SM* 处理器时钟频率；`mclk` 是 *HBM* 显存时钟频率；`gtemp`/`mtemp` 是 GPU 与 *HBM* 温度。**降频（*Clock Throttling*）**在触及功耗上限（`SwPowerCap`）、过热（`HwThermalSlowdown`）或外部 **PSU**（电源供应单元）紧急信号（`HwPowerBrakeSlowdown`）时自动降低频率；而 `SyncBoost` / `ApplicationsClocksSetting`（`nvidia-smi -ac`）用于手动锁定频率。
* ***ECC*、*SECDED*、*SBE/DBE*、`Xid`、*Row Remapping* 与 *RMA*：** ***ECC*（纠错码）**使用 ***SECDED*（单错纠错、双错检出）**保护 *HBM3/HBM3e* 免受比特翻转影响。***SBE***（单比特错误）可自动纠正；***DBE***（双比特错误）不可纠正并会触发致命的 **`Xid`** 驱动错误。***Row Remapping*** 在 GPU 重置时永久退役故障 *HBM* 行；若硬件备用行耗尽，则 GPU 需要 ***RMA***（返厂换修）。
* **LLM 推理与系统术语：**
  * ***Prefill* vs. *Decode*、*Chunked Prefill* 与 *P/D Disaggregation*：** ***Prefill*** 并行处理 *prompt tokens*（***GEMM***：稠密矩阵-矩阵乘，*compute-bound*）；***Decode*** 每步生成一个 *token*（低 *batch size* 下为 ***GEMV***：矩阵-向量乘，*memory-bandwidth-bound*）。***Chunked Prefill*** 将 *prefill* 分块与 *decode* 混合调度；***P/D Disaggregation*** 将 *prefill* 和 *decode* 分离到不同的 GPU 上。
  * ***TTFT* 与 *ITL*：** ***TTFT***（首字延迟）是 *prefill* 延迟；***ITL***（词元间延迟）是相邻两个生成 *token* 之间的间隔。
  * ***Continuous Batching*、*Speculative Decoding* 与 *W4A16*：** ***Continuous Batching*** 动态打包活跃请求；***Speculative Decoding*** 在单步内并行验证多个草稿 *tokens*；***W4A16*** 使用 4 位权重与 16 位激活值。
  * ***CUDA Graphs*、Python *GIL*、算子融合与 *NCCL* 集合通信：** ***CUDA Graphs*** 以极小 CPU 开销重放录制好的 *kernel* 序列；**Python *GIL*** 可能成为 CPU 侧分派瓶颈；**算子融合**合并小型 *kernels*；***NCCL*** 执行 **`AllReduce`**（用于**张量并行 / *TP***）与 **`AllToAll`**（用于 ***MoE* 专家并行 / *EP***）。
  * ***Serving Engines* 与 *Kernels*：** **vLLM / SGLang**（LLM *serving* 框架）、***FlashAttention***、***RoPE***、***Softmax*** 以及**局部内存 / 32B *sector* 浪费**（已在文档 02 中介绍）。

---

## 1. 遥测层级：*NVML*（`nvidia-smi`）vs. *DCGM* 剖析计数器

当 PyTorch 或 vLLM 服务变慢时，第一反应往往是运行 `nvidia-smi`。然而，`nvidia-smi` 仅查询高层次的操作系统驱动状态——它根本看不见 *SMs*、*Tensor Cores* 或 *HBM* 总线内部发生了什么。在生产环境中诊断 LLM *serving* 瓶颈，必须区分**粗粒度的 OS/驱动存在性指标**与**周期精确的硅片性能监控计数器（*PMCs*）**：

| 工具 / 层级 | 底层机制 | 开销 | 关键信号 | 盲区 |
| :--- | :--- | :--- | :--- | :--- |
| **`nvidia-smi dmon`** | *NVML* 轮询驱动状态 | 可忽略（$\ll 0.1\%$） | `sm`（`GPU-Util`）、`mem`、`pwr`、`gtemp`、`mtemp`、`pclk`、`mclk`、`fb`、`rxpci`、`txpci`、`sbecc`、`dbecc` | `GPU-Util` 仅测量*是否存在 kernel*，**不是** *SM* 或 *Tensor* 饱和度；无法区分 *Prefill* 与 *Decode* 饱和。 |
| ***DCGM*（`dcgmi dmon`）** | 硬件 *PMCs*（位于 *SMs*、L2、*HBM*、*NVLink* 内的性能监控单元） | 极低（100ms–1s 采样时 $\sim 0.2$–$1\%$） | `sm_active`、`sm_occupancy`、`tensor_active`、`dram_active`、`fp16/fp32`、`nvlink_tx/rx`、`throttle_reasons` | 跨采样窗口聚合（如 100ms–1s）；若 *prefill* 与 *decode* 在同一采样窗内交替运行，信号会混合。 |
| ***Nsight Compute*（`ncu`）** | 每次 *kernel* 发射的全硬件 *PMC* 重放 | 极高（捕获期间 $10\times$–$50\times$ 减速） | 逐 *kernel* *warp* 停顿原因、L1/L2 命中率、*bank conflicts*、*Roofline* FLOPs/Byte | 仅限离线 *kernel* 调试；切勿在生产实时流量中运行。 |

---

## 2. `nvidia-smi` 中的 `GPU-Util` 陷阱

运行 `nvidia-smi dmon -s pucvmet -d 1` 会输出如下实时表格：

```text
# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec   mclk   pclk     fb   rxpci  txpci  sbecc  dbecc
# Idx      W      C      C      %      %      %      %    MHz    MHz     MB    MB/s   MB/s    err    err
    0    310     54     60    100     42      0      0   2619   1830  74210     120     45      0      0
```

**为何 `sm = 100%`（`GPU-Util`）对 LLM 工程师极具误导性：**
在 *NVML* 中，`GPU-Util`（`dmon` 中的 `sm` 列）**并不**衡量 GPU 的 132 个 *SMs* 或 528 个 *Tensor Cores* 中有多少正在做有用功。它被严格定义为一个二值的时间存在性检查：

$$\text{GPU-Util} = \frac{\text{采样窗口内 GPU 上有 } \ge 1 \text{ 个活跃 kernel 的时间}}{\text{总采样窗口时长}} \times 100\%$$

* **病态反例：** 假设你编写了一个毫无优化的 Python *decode loop*，在一个 `while` 循环里连续不断地发射 `gridDim = 1, blockDim = 1` 的 *kernel*（$132$ 个 *SMs* 中仅占用 $1$ 个 *SM* 上的 $1$ 个线程——**GPU 容量的 $0.0004\%$！**）。`nvidia-smi` 依然会自豪地报告 **`GPU-Util = 100%`**！
* 相反，在真实的 `batch_size = 1` LLM *Decode* 中，*memory-bound* *kernels* 让 GPU 上 $98\%$ 的时间都至少有一个 *kernel* 在运行（`GPU-Util = 98%`），而 *Tensor Cores* 却有 $97\%$ 的时间处于空闲，功耗也徘徊在 $700\text{ W}$ TDP 中的区区 $280\text{ W}$！
* 同理，`mem`（`DCGM_FI_DEV_MEM_COPY_UTIL`）报告的是发生内存读写事务的时间占比——**而非**峰值 TB/s 带宽的利用率百分比！

**绝不要用 `nvidia-smi` 的 `GPU-Util` 来做自动扩缩容或宣称算力效率。** 请改用 *DCGM* 硬件剖析计数器（`DCP` 字段）。

---

## 3. *DCGM* 剖析指标的精确定义（`dcgmi dmon`）

为了看清芯片硅片究竟在做什么，*Data Center GPU Manager*（*DCGM*）通过低开销的操作系统驱动 *IOCTL* 调用，读取直接布线在 *SMs*、*Tensor Cores*、*HBM* 内存控制器与 *NVLink* 端口中的硬件**性能监控计数器（*PMCs*）**。*DCGM* 通过 **剖析字段 ID（`1001+`）**暴露真实的硅片活动，可通过 `dcgmi dmon -e 1001,1002,1003,1004,1005,1009,1010,1011,1012 -d 500` 采样：

| 指标名称 | *DCGM* 字段 ID 与符号 | 精确硬件公式 | 物理意义与诊断区间 |
| :--- | :--- | :--- | :--- |
| **`sm_active`** | `1002`（`DCGM_FI_PROF_SM_ACTIVE`） | $\frac{\sum_{i=1}^{N_{\text{SM}}} \text{Cycles}(\ge 1 \text{ warp resident on SM}_i)}{N_{\text{SM}} \times \text{Total Elapsed Cycles}}$ | **空间与时间 *SM* 覆盖率。** $< 0.5$ 表明网格规模过小（低 *batch size*、波次量化）或 *kernels* 之间存在 CPU/Python 发射间隙。 |
| **`sm_occupancy`** | `1003`（`DCGM_FI_PROF_SM_OCCUPANCY`） | $\frac{\sum_{i=1}^{N_{\text{SM}}} \text{Sum of Resident Warps on SM}_i}{N_{\text{SM}} \times \text{Max Warps/SM} \times \text{Total Elapsed Cycles}}$ | ***Warp* 槽位利用率**（归一化至例如每 *SM* $64$ *warps*）。对于寄存器密集的 *FlashAttention*/*GEMM*，较低的 *occupancy*（$0.20$–$0.40$）是**健康的**；但在简单逐元素 *kernels* 中若伴随 `stall_long_scoreboard` 则属于异常。 |
| **`tensor_active`** | `1004`（`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`） | $\frac{\sum_{i=1}^{N_{\text{SM}}} \text{Cycles Tensor Core Pipe Active on SM}_i}{N_{\text{SM}} \times \text{Total Elapsed Cycles}}$ | ***Tensor Core* 算力饱和度。** $> 0.60$–$0.85$ = *Compute-Bound Prefill* / 大 *GEMM*。*Decode* 期间 $< 0.15$ = *Memory-Bandwidth-Bound* 或非 *MMA* 开销。 |
| **`dram_active`** | `1005`（`DCGM_FI_PROF_DRAM_ACTIVE`） | $\frac{\text{Active HBM Read+Write Bus Cycles}}{\text{Theoretical Peak HBM Data Pin Cycles}}$ | **真实的 *HBM* 带宽利用率。** H100 上 `0.80` $= 0.80 \times 3.35\text{ TB/s} \approx 2.68\text{ TB/s}$ 持续带宽！$> 0.65$ 且伴随低 `tensor_active` = *Memory-Bandwidth-Bound Decode*。 |
| **`fp16/fp32/fp64_active`** | `1006`–`1008` | 非 *Tensor* 标量 *CUDA Core ALU* 流水线（`FP32`/`FP16`/`FP64`）执行指令的周期占比 | 高 `fp32_active`（$>0.30$）伴随低 `tensor_active`，发出了存在大量未融合 *Softmax*、*RoPE*、反量化或标量回退的信号！ |
| **`pcie_tx` / `pcie_rx`** | `1009` / `1010`（`DCGM_FI_PROF_PCIE_*_BYTES`） | 经由 *PCIe Root Complex* 发送/接收的字节/秒 | 在 *H2D* 权重加载、CPU *KV-cache offloading* 或缺少 *P2P NVLink*（被迫回退到 *PCIe*）时飙升。 |
| **`nvlink_tx` / `nvlink_rx`** | `1011` / `1012`（`DCGM_FI_PROF_NVLINK_*_BYTES`） | 跨所有活跃 *NVLink* 通道发送/接收的字节/秒 | 衡量张量并行（`AllReduce`）与 *MoE* 专家并行（`AllToAll`）交换矩阵的饱和度（H100 上限：单向 $450\text{ GB/s}$ / 双向 $900\text{ GB/s}$）。 |

> **重要的归一化细节：** 注意只要每个 *SM* 上有*哪怕 1 个 warp* 活跃，`sm_active` 就是 $1.0$；而只有当每个 *SM* 的全部 $64$ 个 *warp* 槽位在 100% 的流逝周期内都被占满时，`sm_occupancy` 才为 $1.0$。因此，**`sm_occupancy` $\le$ `sm_active`** 恒成立！

---

## 4. 降频、频率与 *ECC* 可靠性计数器

如果时钟频率被暗中锁死，或者 *HBM* 正在后台悄无声息地重试比特错误，硅片计数器就毫无意义：

### 1. 温度与功耗降频（`DCGM_FI_DEV_CLOCK_THROTTLE_REASONS`）
H100 SXM5 的最高功耗可达 **$700\text{ W}$ TDP**（$1830$–$1980\text{ MHz}$ *SM* 加速频率），并在 GPU 温度（`gtemp`）约 **$83$–$85^\circ\text{C}$** 或 *HBM* 结温（`mtemp`）**$95^\circ\text{C}$** 时触发降频。关键位掩码标志（`nvmlClocksThrottleReasons`）：
* **`SwPowerCap`（`0x0004`）：** 在稠密 FP8/BF16 *Prefill* 期间触及 $700\text{ W}$ 功耗上限时的正常动态降频。如果 `pclk` 远低于标称加速频率，请对比功耗上限（`nvidia-smi -q -d POWER`）与最大 *TDP*。
* **`HwThermalSlowdown`（`0x0040`）：** **严重数据中心告警。** 风扇/液冷故障或风道受阻导致硅片超出温度上限，频率被砍掉 $30\%$–$50\%$，引发整个 *TP* 组的 *TTFT*/*ITL* 剧烈飙升！
* **`HwPowerBrakeSlowdown`（`0x0080`）：** 外部电源/机柜电源架触发了紧急降功耗信号；频率被钳位至最低安全频率。
* **`SyncBoost`（`0x0010`） / `ApplicationsClocksSetting`：** 通过 `nvidia-smi -ac` 手动锁定频率（常用于基准测试以消除热漂移方差）。

### 2. *ECC* 错误计数器（*HBM3/HBM3e* 健康状态）
*HBM3/HBM3e* 实现了 ***SECDED*（单错纠错、双错检出）**以及片内 *ECC*：
* **`SBE`（`DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` / `AGG_TOTAL`）：** 硬件以可忽略的延迟自动纠正单比特翻转。特定 *HBM* 堆叠上 *SBE* 速率突然激增（例如每小时 $>100$ 次）是 *HBM* 硬件即将失效的先兆。
* **`DBE`（`DCGM_FI_DEV_ECC_DBE_VOL_TOTAL`）：** **不可纠正的双比特错误。** 会立即损坏张量显存或触发致命的 CUDA 异常（`Xid 48` / `Xid 63` / `Xid 95`）。现代 Ampere/Hopper/Blackwell GPU 会在下次 GPU 重置时触发 ***Row Remapping***（`DCGM_FI_DEV_ROW_REMAP_PENDING`）以永久退役故障 *HBM* 行；若重映射行耗尽硬件备用槽位，则必须将该 GPU 排空下线并 *RMA* 返修。

---

## 5. 从遥测特征诊断 LLM 推理工作负载

通过关联 `sm_active`、`sm_occupancy`、`tensor_active`、`dram_active`、`nvlink_tx/rx` 与 `power`，每一种 LLM 瓶颈都会产生 unmistakable（一目了然）的硬件特征指纹：

| 工作负载状态 | `sm_active` | `sm_occupancy` | `tensor_active` | `dram_active` | `nvlink_tx/rx` | 根本原因与可落地修复手段 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. *Compute-Bound*（健康 *Prefill*）** | $0.95$–$1.00$ | $0.25$–$0.60$ | **$0.65$–$0.90$** | $0.20$–$0.50$ | 低–中 | **最优 *Prefill*。** *Tensor Cores* 饱和；功耗接近 *TDP*（$650$–$700\text{ W}$）。继续提速：量化为 FP8/FP4（$2\times$ FLOPs）或横向扩展 GPU。 |
| **2. *Memory-BW-Bound*（健康 *Decode*）** | $0.85$–$0.99$ | $0.30$–$0.70$ | **$0.02$–$0.15$** | **$0.70$–$0.92$** | 低–中 | **经典 *GEMV Decode* 物理特征。** *HBM3/e* 总线忙于流式读取权重与 *KV cache*。修复：增大 *batch size*（*Continuous Batching*）、量化权重/*KV*（W4A16/FP8）或 *Speculative Decoding*。 |
| **3. *Launch* / CPU / *GIL*-Bound** | **$0.10$–$0.45$** | $0.05$–$0.25$ | $< 0.05$ | $< 0.20$ | 低 | **GPU 饥饿！** 微小的未批处理 *kernels*、Python 开销或主机 `.cpu()` 同步点导致 *kernels* 间存在大量空隙。修复：***CUDA Graphs***、算子融合、C++/Rust *tokenizer*。 |
| **4. *Interconnect-Bound*（*TP* / *MoE EP*）** | $0.40$–$0.75$ | $0.20$–$0.50$ | $0.15$–$0.40$ | $0.20$–$0.45$ | **接近上限** | *SMs* 在 *NCCL* `AllReduce` / `AllToAll` 屏障内空等。修复：将 *TP* 度数缩减至节点内 *NVLink*、重叠通信与计算，或使用 FP8/INT8 集合通信。 |
| **5. 未合并访问 / 寄存器溢出停顿** | $0.90$–$0.99$ | **$0.08$–$0.18$** | $< 0.10$ | $0.50$–$0.80$ | 低 | 高 `dram_active` 却伴随*极低有效吞吐量*，源于跨步 32B *sector* 浪费或局部内存寄存器溢出。修复：在 `ncu` 中审计 *kernel*、转置张量布局、降低寄存器压力。 |
| **6. 过热 / 功耗降频** | 高 | 正常 | 暴跌 $20$–$40\%$ | 暴跌 $20$–$40\%$ | 正常 | `pclk` 被钳位在加速频率之下；`throttle_reasons` 报告 `HwThermalSlowdown`。修复：立即检查机柜散热 / 液冷回路 / 风扇曲线。 |

```mermaid
flowchart TD
    START["采集 DCGM 遥测 (100ms-1s 窗口): sm_active, tensor_active, dram_active, nvlink, throttle"] --> THR{"检查频率与降频标志?"}
    THR -->|"HwThermalSlowdown 或 HwPowerBrake"| ACT_THR["硬件降频: 修复机柜散热 / PSU / 功耗上限"]
    THR -->|"频率正常"| SMA{"sm_active > 0.70?"}

    SMA -->|"否 (< 0.70)"| NVL{"nvlink_tx/rx 接近交换矩阵上限?"}
    NVL -->|"是"| ACT_NVL["Interconnect-Bound (TP AllReduce / MoE AllToAll): 降低 TP 度数或重叠通信"]
    NVL -->|"否"| ACT_CPU["Launch / CPU / 尾部受限: 启用 CUDA Graphs, 融合 Kernels, Split-K, 修复 Python GIL"]

    SMA -->|"是 (>= 0.70)"| TENS{"tensor_active > 0.55?"}
    TENS -->|"是"| ACT_COMP["Compute-Bound (健康 Prefill): 量化 FP8/FP4 或横向扩展"]
    TENS -->|"否 (< 0.55)"| DRAM{"dram_active > 0.65?"}
    DRAM -->|"是"| ACT_MEM["Memory-BW-Bound (Decode): 增大 Batch Size, W4A16/FP8 权重+KV, Speculative Decoding"]
    DRAM -->|"否"| ACT_LAT["延迟 / 依赖 / Bank-Conflict 停顿: 在 Nsight Compute (ncu) 中检查 Warp Stalls"]
```

---

## 6. 跨越 *Prefill* 与 *Decode* 的 *DCGM* 采样时序

在生产级 LLM *serving engines*（vLLM / SGLang）中，单张 GPU 会在 *compute-bound* 的 ***Prefill*** 批次与 *memory-bandwidth-bound* 的 ***Decode*** 步骤之间快速交替（或者通过 *Chunked Prefill* 混合执行）。理解 *DCGM* 如何采样硬件 *PMCs*，就能明白为什么亚秒级采样间隔（如 `100 ms`）或分阶段解耦指标如此关键：

```mermaid
sequenceDiagram
    autonumber
    participant Engine as "Serving Engine (vLLM / SGLang)"
    participant GPU as "H100 Silicon (132 SMs + PMU 计数器)"
    participant HostD as "nv-hostengine (DCGM 守护进程)"
    participant Prom as "Prometheus / dcgmi dmon"

    Note over Engine,GPU: t = 0ms 到 80ms: Prefill 阶段 (4096-token prompt, 稠密 GEMM)
    Engine->>GPU: 发射 FlashAttention + FP8 GEMM Kernels
    GPU->>GPU: 硬件 PMU 累加 Tensor Pipe 与 SM Active 计数器 (tensor_active=0.82, dram_active=0.35)

    Note over Engine,GPU: t = 80ms 到 200ms: Decode 阶段 (Batch=16, 12x 10ms GEMV 步)
    Engine->>GPU: 为 Decode 步重放 CUDA Graph
    GPU->>GPU: 硬件 PMU 累加 HBM DRAM 引脚计数器 (dram_active=0.84, tensor_active=0.07)

    Note over HostD,Prom: t = 200ms: DCGM 剖析采样节拍
    Prom->>HostD: 轮询 DCGM_FI_PROF_* 字段 (200ms 窗口)
    HostD->>GPU: 通过驱动 IOCTL 读取并重置硬件 PMU 累加器
    GPU-->>HostD: 返回增量计数 (40% Prefill + 60% Decode 混合)
    HostD-->>Prom: 输出 sm_active=0.94, tensor_active=0.37, dram_active=0.64
    Note over Prom: 注意: 粗粒度 1s 窗口会混合 Prefill 与 Decode - 请使用 50-100ms 节拍或 P/D 分离获取纯净信号
```

### 现场排查实用 CLI 参考

```bash
# 1. 查看 GPU 0 上可用的 DCGM 剖析指标
dcgmi dmon -l

# 2. 以 500ms 分辨率流式查看真实硬件计数器 (SM Active, Occupancy, Tensor, DRAM, PCIe, NVLink)
dcgmi dmon -i 0 -e 1002,1003,1004,1005,1009,1010,1011,1012 -d 500

# 3. 检查时钟频率、功耗、温度降频原因以及 ECC 错误
dcgmi dmon -i 0 -e 100,101,112,140,150,155,310,311 -d 1000
# (100=SM 时钟, 101=显存时钟, 112=降频原因, 140=温度, 150=功耗, 155=总能耗, 310/311=SBE/DBE)
```

---

[关卡 2 目录](./README.md) | [完整教学大纲](../../syllabus.md) | 上一篇：[04 — Occupancy 与现代架构](./04-occupancy-and-modern-architectures.md)
