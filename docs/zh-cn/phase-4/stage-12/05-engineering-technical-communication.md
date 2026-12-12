# 05 — 工程技术传播

[← *Pareto* 前沿分析](./04-pareto-frontier-analysis.md) · [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md) · [下一篇：关卡 12 概览 →](./README.md)

---

撰写一篇值得信赖的系统级 *teardown*，意味着要将高层的延迟数字一路贯通到 GPU 芯片上执行的具体指令，同时将所有内容打包成能让另一位工程师独立复现的工程制品。本指南定义了严谨推理工程报告的结构、编译器检查工作流以及制品标准。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个技术术语、编译器表示、GPU 硬件计数器与可复现性概念：

* **工程 *Teardown*、可证伪假设（*Falsifiable Hypothesis*）与消融开关（*Ablation Toggles*）：** ***teardown*** 是一份实证系统报告，旨在证明某项性能改动*为何*奏效。它以一个**可证伪假设**（数据可以推翻的具体定量预测）开篇，并通过**消融开关**（每次仅启用或禁用一个优化标志）使每项加速都精确归因于其直接成因。
* ***SLA*、*Pareto Knee*、`TTFT`/`ITL`/`TPOT`/`E2E`、`P50`/`P95`/`P99` 与 *eCDF*：** **服务等级协议（*SLA*）**设定硬性延迟上限；***Pareto knee*** 是合规权衡曲线上吞吐量与延迟的最佳平衡工作点。***TTFT***（首 *Token* 时间）、***ITL***（*Token* 间延迟）、***TPOT***（每输出 *Token* 时间）与 ***E2E***（端到端）延迟均以 ***P50*/*P95*/*P99*** 百分位数报告，并绘制为 ***eCDFs***（经验累积分布函数）而非平均值。
* **开环 *Poisson*（$\lambda$）、`ignore_eos` 与 `client_dispatch_skew`：** **开环 *Poisson*（$\lambda$）**按独立于服务器完成时间的指数时间表派发请求。**`ignore_eos`** 强制固定输出 *token* 计数以保证系统对比公平。**`client_dispatch_skew`** 衡量客户端事件循环实际发出请求相对于预定时间戳的滞后程度。
* **软硬件不变量（`SKU`、`VBIOS`、`CUDA`/`cuBLAS`/`NCCL`、`NVLink`、`NUMA`、`DVFS`）：** 压测前记录的固定环境属性：**GPU *SKU***（精确芯片型号）、***VBIOS***（GPU 固件）、***CUDA*/*cuBLAS*/*NCCL***（NVIDIA 计算、线性代数与多 GPU 通信库）、**`nvidia-smi topo -m`**（*PCIe* vs. ***NVLink*** 互联拓扑）、***NUMA***（多插槽 CPU 内存绑定），以及锁定频率以防止 ***DVFS***（动态电压与频率调节）加速漂移。
* ***Roofline* 边界、显存带宽利用率与 *Warp*：** ***Roofline* 边界**将 *kernel* 归类为受限于显存带宽还是受限于计算速度。在 NVIDIA GPU 上，一个 ***warp*** 是在 ***Streaming Multiprocessor*（*SM*）**（GPU 核心计算块）内部同步锁步执行的 32 个线程组。
* **GPU 显存层级（`HBM`、`L1/L2`、`Shared Memory / SMEM`、`Local Memory`、`TMA`、`cp.async`）：** ***HBM*** 是大容量的片外 GPU 显存；***L1*/*L2*** 是硬件缓存；***Shared Memory*（*SMEM*）**是由一个 ***CTA*（协同线程阵列 / threadblock）**内各 *warps* 共享的高速片上暂存内存。**`cp.async`** 与 Hopper 的 ***TMA*（*Tensor Memory Accelerator*，`UTMALDG`）**在后台异步将数据从 *HBM* 拷贝至 *SMEM*，同时 ***Tensor Cores*** 并行执行矩阵运算（**`wgmma` / `QGMMA`**）。
* **GPU 编译器降级栈（`DSL`、`MLIR`、`SSA`、`LLVM IR`、`TTIR`、`TTGIR`、`PTX`、`SASS`）：** 高级 ***Triton*** Python *kernels*（一种 ***DSL***，领域特定语言）依次经过四个降级阶段：
  1. ***TTIR*（*Triton IR*，`.ttir`）：** 处于 ***SSA*（静态单赋值）**形式下的目标无关 ***MLIR***（多级中间表示），每个变量仅赋值一次，从而可验证代数融合（例如合并 ***RMSNorm***、***FP8*** 缩放与类型转换）。
  2. ***TTGIR*（*Triton GPU IR*，`.ttgir`）：** 目标感知的物理布局分配，验证**合并（*coalesced*）**的 128 位内存加载（将相邻线程读取合并为单次事务）与异步流水线化（`num_stages`）。
  3. ***PTX*（*Parallel Thread Execution*，`.ptx`）：** 从 ***LLVM IR*** 发射的虚拟、可移植 NVIDIA 汇编，使用无限数量的虚拟寄存器。
  4. ***SASS*（*Streaming Assembler*）：** 针对特定 GPU 架构（`sm_80` Ampere、`sm_89` Ada、`sm_90a` Hopper、`sm_100a` Blackwell）的真实原生二进制机器码，由 **`ptxas`** 编译进 **`.cubin`** 二进制文件，并可通过 **`cuobjdump --dump-sass`** 转储查看。
* ***SASS* 与 *Nsight Compute*（`ncu`）诊断：** **`ncu`** 是 NVIDIA 的硬件计数器剖析器。核心信号包括：
  * **寄存器溢出（*Register Spilling*，`STL`/`LDL`、`.local`）：** 超出每线程 255 个寄存器的硬件限制而溢出到慢速片外 *HBM* **`.local`** 内存。
  * **占用率（*Occupancy*）：** *SM* 上活跃 *warps* 与硬件最大值的比值，用于掩盖 *HBM* 延迟。
  * **记分牌屏障（`DEPBAR`）与 `stall_long_scoreboard`：** 硬件等待指令，*warps* 在此暂停直至异步内存加载完成。
  * **共享内存存储体冲突（*Bank Conflicts*）与 *XOR Swizzling*：** 线程同时访问同一个 *SMEM* 存储体时引发的争用；通过置换分块索引（***XOR swizzling***）消除。
  * **分支发散（*Warp Divergence*）vs. 谓词执行（*Predication*）：** 同一 *warp* 内线程走入不同 `if/else` 分支（`bra`）导致的串行化，对比无分支条件执行（**谓词执行**，`selp`）。
  * **流水线饱和（`ALU` / `MIO` / *Tensor*）：** 判定执行瓶颈究竟在 *Tensor Core* 矩阵计算，还是在向量 ***ALU***（算术逻辑单元）/ ***MIO***（内存输入输出，如 ***RoPE*** 位置编码或 *softmax*）流水线。
* ***OCI* 容器摘要（`@sha256`）、`JSONL`（`.jsonl.zst`）、`Makefile` 与 `Polars`：** ***OCI* 容器摘要（`@sha256:...`）**是 Docker/容器镜像不可变的加密指纹（不同于可变的 `:latest` 标签）。***JSONL***（JSON Lines，用 Zstandard 压缩为 **`.jsonl.zst`**）每行存储一条原始请求记录。**`Makefile`** 自动化复现流程（`make reproduce`），而 **`Polars`** 是用于将轨迹聚合为图表的高速 DataFrame 库。

---

## 1. 构建系统工程级架构 *Teardowns*

一份可信的推理工程 *teardown* **绝不是**贴几张无坐标柱状图的营销博客（“引擎 X 快了 2.4 倍！”）。它是一篇实证系统论文，旨在让挑剔的资深工程师能够从**应用层 *SLA*** 一路验证因果链直达 **GPU 指令发射槽位**，并在独立硬件上复现每一个数字。

### 经典的 6 段式 *Teardown* 结构

| 章节 | 目的与必备内容 | 预防的失效模式 |
| :--- | :--- | :--- |
| **1. 假设与可证伪断言** | 开篇陈述定量且基于物理的预测（例如：*“启用 FP8 KV Cache + FlashInfer 可在 $B=64$ 时将 Llama-3-70B decode TPOT 降低 28%，使合规 P99 Pareto knee 从 1,450 移至 1,920 tok/s/GPU”*）。 | 事后挑拣数据与含糊的定性吹嘘。 |
| **2. 实验设置与工作负载** | 精确模型 ID + 权重 *SHA-256*、量化配方、*prompt*/输出 *token* 分布（直方图/分位数）、开环 *Poisson* $\lambda$ 网格、`ignore_eos` 设置以及显式 *SLA* 边界。 | 对比不匹配的 *token* 预算或合成定长伪影。 |
| **3. 软硬件不变量** | *GPU SKU*、*VBIOS*、驱动版本、*CUDA*/*cuBLAS*/*NCCL* 版本、引擎 git commit SHA、锁定的 *SM*/*HBM* 时钟、`nvidia-smi topo -m`（*PCIe*/*NVLink* 拓扑）、*NUMA* 绑定与容器摘要。 | 将硬件/驱动差异或 *DVFS* 睿频误归因为软件优化。 |
| **4. 实证测量结果** | 完整百分位数表格（*TTFT*、*ITL*、*TPOT*、*E2E* 的 `P50/P95/P99`）、*eCDF* 曲线、*SLA* 掩码 *Pareto* 曲线，以及逐项**消融开关**（独立隔离每个标志/*kernel*）。 | 用均值掩盖尾部延迟，或把 5 项改动打包成一个无法归因的差值。 |
| **5. 根因芯片级分析** | 将宏观延迟差值关联至 *Roofline* 边界、*Nsight Compute*（`ncu`）硬件计数器、显存带宽利用率、*warp* 停顿分布与 *IR*/*PTX*/*SASS* 检验。 | 把引擎当作魔法黑盒，未能证明改动*为何*奏效。 |
| **6. 可复现性制品** | 固定 *OCI* 容器摘要、确定性随机种子、一键运行脚本、原始逐请求 *JSONL* 轨迹，以及自动化图表生成代码。 | 无法验证的截图与“在我集群上能跑”的不可复现性。 |

---

## 2. 阅读并批注 GPU 编译器降级栈（IR → PTX → SASS）

为了证明某项 *kernel* 优化确实消除了冗余 *HBM* 往返、寄存器溢出或共享内存存储体冲突，系统工程师会检查从高级 Python/*Triton* 代码一路到底层原生硬件机器码的全部四个降级阶段——追踪高级的 `tl.load` 或 `torch.matmul` 究竟如何编译成真实芯片指令：

### 2.1 第 1 与第 2 阶段：*Triton TTIR* 与 *TTGIR*

编写或审计 *Triton kernels* 时（设置 `TRITON_DUMP_IR=1` 或检查 `~/.triton/cache/<hash>/`），*Triton* 在进入 *LLVM* 之前会产出两份 *MLIR* 中间表示：

1. ***TTIR*（*Triton IR* —— `.ttir`）：** 目标无关的张量分块 *SSA* 形式（`tt.load`、`tt.dot`、`arith.mulf`、`tt.store`）。用于验证代数融合：例如确认 `RMSNorm` + `FP8 scale` + `cast` 已合并为单次 `tt.store`，而非将中间 *FP16* 张量物化回全局 *HBM*。
2. ***TTGIR*（*Triton GPU IR* —— `.ttgir`）：** 目标感知的物理布局分配。需要重点审计的关键批注：
   * `#triton_gpu.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1]}>` —— 验证沿内维度的合并 128 位（`8 x fp16`）连续向量加载。
   * `triton_gpu.async_copy_global_to_shared` / `tt_nvgpu.wgmma` —— 确认异步 `cp.async` / Hopper *TMA* 流水线（`num_stages >= 3`）将全局内存延迟与 *Tensor Core* 数学计算重叠隐藏。
   * **危险信号 —— `triton_gpu.convert_layout`：** 经由共享内存（`alloc_tensor`）绕行的过多布局转换，表明生产者/消费者布局不匹配，会白白消耗共享内存带宽并引入同步屏障（`gpu.barrier`）。

### 2.2 第 3 阶段：NVIDIA *PTX*（虚拟 ISA —— `.ptx`）

`ptxas` 将 *LLVM IR* 编译为 ***PTX*（*Parallel Thread Execution*）**——一种带类型、拥有无限虚拟寄存器且可跨代际 NVIDIA *SM* 移植的汇编语言：

```ptx
// PTX 示例片段：128 位向量化非一致性全局加载 + Hopper MMA
ld.global.nc.v4.b32 {%r12, %r13, %r14, %r15}, [%rd4];   // 16 字节合并加载
cp.async.cg.shared.global [%r20], [%rd8], 16;          // 异步 16B 拷贝绕过 L1 -> SMEM
wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 ... // Hopper Warp-Group Tensor Core MMA
```

**在 *PTX* 中检查什么：**
* **向量化宽度：** `ld.global.v4.b32`（128 位）vs. 标量 `ld.global.f16`（16 位，浪费 $8\times$ 指令发射槽位！）。
* **谓词执行与分支发散：** 内层循环中的 `@%p1 bra BB_SLOW;` 标示着 *warp* 分支发散；简单的 `@%p1 selp.b32` 则表明无分支谓词执行。
* **内存空间限定符：** 确认 `.shared`、`.global` 符合预期，且不存在意外的 `.local` 加载/存储（`.local` 意味着发生了寄存器溢出！）。

### 2.3 第 4 阶段：*SASS*（通过 `cuobjdump` / `ncu` 查看原生流式汇编）

*PTX* **并非**真正在芯片上执行的代码——`ptxas` 会执行寄存器分配、指令调度与记分牌屏障插入，最终产出 ***SASS***，即针对 `sm_80`（Ampere）、`sm_89`（Ada）、`sm_90a`（Hopper）或 `sm_100a`（Blackwell）的真实二进制微架构 ISA。

直接从已编译的 `.cubin` 或 PyTorch/*Triton* 共享对象中提取 *SASS*：
```bash
# 转储已编译扩展或 Triton 缓存中所有内嵌 cubins 的 SASS
cuobjdump --dump-sass kernel.cubin > kernel.sass

# 或者通过 Nsight Compute 检查与源码行及停顿原因关联的实时 kernel SASS
ncu --set full --kernel-name regex:flash_fwd -o profile_report python bench_step.py
```

**阅读与批注真实 *SASS* 指令：**

```text
/*01a0*/  LDG.E.128.CONSTANT R4, [R2.64] ;       /* 合并 128 位全局加载至 R4..R7 */
/*01b0*/  LDGSTS.E.BYPASS.128 [UR4], [R8.64] ;   /* 绕过 L1 缓存的异步 global->shared 传输 */
/*01c0*/  UTMALDG.2D [UR6], [UR8] ;              /* Hopper TMA 2D 异步张量加载至 SMEM */
/*01d0*/  DEPBAR.LE SB0, 0x0 ;                   /* 在记分牌 0 上等待异步加载落地 */
/*01e0*/  QGMMA.64x128x16.F32.F16.F16 R16, descA, descB ; /* Hopper Warp-Group Tensor Core MMA */
/*01f0*/  STS.128 [R12], R24 ;                   /* 128 位共享内存存储 (检查 bank conflicts) */
/*0200*/  STL.64 [R1+0x10], R30 ;                /* 危险信号: 本地内存寄存器溢出! */
```

**用于 *Teardowns* 的五大高信号 *SASS* 与 `ncu` 诊断指标：**
1. **寄存器溢出（`STL` / `LDL`）：** 表明线程寄存器压力超出了 255 个寄存器的硬件上限（或 `--maxrregcount` 上限），导致变量溢出到**片外 *HBM* 本地内存**（虽缓存于 L1/L2，但在高压下仍具毁灭性）。修复：减小分块大小（`BLOCK_M/N`）或循环展开深度。
2. **占用率 vs. 寄存器数：** 打印在 `cuobjdump --dump-resource-usage` 中（`REG:128 STACK:0 SHARED:49152`）。在 Hopper 上（每 *SM* $65{,}536$ 个 32 位寄存器），每线程 $128$ 个寄存器将活跃线程限制在 $65{,}536 / 128 = 512$ 线程/*SM*（$25\%$ 理论占用率），这在 *decode* 期间可能不足以掩盖 *HBM* 延迟。
3. **长记分牌停顿（`ncu` 中的 `stall_long_scoreboard`）：** *Warps* 在 `DEPBAR` 处停顿等待全局 `LDG` / `UTMALDG` 内存返回——这是 ***memory-bandwidth-bound decode kernel*** 或 `num_stages` 软件流水线深度不足的直接硬件特征。
4. **共享内存存储体冲突（`l1tex__data_bank_conflicts_pipe_lsu_mem_shared`）：** `LDS`/`STS` 指令跨越 32 个共享内存存储体反复重放；在 *TTGIR*/*CUDA* 中通过对分块列索引进行 *XOR swizzling* 解决。
5. **双发射与流水线饱和：** 在 `ncu` 中检查 `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed`，可证明 *prefill* 是否真正打满了 *Tensor Cores*（$>75\%$），还是卡死在 `ALU`/`MIO` 流水线上执行 *softmax*/*RoPE*/反量化解包。

---

## 3. 打包 100% 可复现的工程制品

没有可复现制品的工程 *teardown* 在几周内就会随着上游容器与 pip 依赖漂移而失效。务必将每一份发布的基准测试打包为一个**自包含、不可变的验证包**：

### 3.1 制品检查清单

1. **固定 *OCI* 容器摘要（绝不使用 `:latest`）：**
   ```dockerfile
   # 固定精确的 SHA-256 清单摘要，而非可变标签
   FROM nvcr.io/nvidia/vllm@sha256:8f3c9e1a... AS runtime
   ```
2. **自动化环境清单（`env_manifest.json`）：** 在预热阶段前于启动时自动采集：
   * `nvidia-smi --query-gpu=name,vbios_version,driver_version,clocks.sm,clocks.mem,power.limit --format=csv`
   * `nvidia-smi topo -m`（验证 *NVLink*/*PCIe switch* 拓扑）
   * `pip freeze`、`git rev-parse HEAD`、`uname -a`、`lscpu` 以及全部引擎 CLI 参数与环境变量（`NCCL_*`、`VLLM_ATTENTION_BACKEND`、`FLASHINFER_*`）。
3. **确定性随机种子：** 向数据集采样器、开环 *Poisson* 到达间隔生成器与请求采样参数（`temperature=0` 或固定 `seed`）传入显式种子，使独立运行能够重放完全一致的到达偏移与 *prompt* 序列。
4. **原始不可变逐请求 *JSONL* 轨迹（`traces/<config_id>.jsonl.zst`）：** 切勿仅发布聚合后的 CSV 或 PNG 图表！保留原始逐请求记录能让第三方重新计算任意分位数、验证 `client_dispatch_skew`、过滤边界情况，或绘制其他 *SLA* 阈值：
   ```json
   {
     "config_id": "vllm-0.6.4-llama70b-fp8-tp4-rps16",
     "req_id": 412,
     "seed": 42,
     "prompt_tokens": 1842,
     "output_tokens": 318,
     "t_scheduled_ns": 1732482012045120000,
     "t_dispatch_ns": 1732482012045410000,
     "t_first_token_ns": 1732482012289100000,
     "token_timestamps_ns": [1732482012289100000, 1732482012316400000, "..."],
     "status": "ok"
   }
   ```
5. **声明式一键绘图与验证（`Makefile`）：** `make reproduce` 拉取固定摘要镜像、执行预热 + 开环扫描、写入 `.jsonl.zst`、运行 Python/*Polars* 聚合脚本，并重新生成文章中发表的每一张 SVG/PNG *Pareto* 图与 *eCDF* 图。

---

## 4. 可复现 *Teardown* 与验证工作流

```mermaid
flowchart TD
    Hyp["1. 可证伪假设 (物理与 Roofline 预测)"] --> Env["2. 固定 OCI 摘要 + 锁定 GPU 时钟 + 环境清单"]
    Env --> Run["3. 确定性开环扫描 (带种子的 Poisson + ShareGPT)"]
    Run --> Raw["4. 原始逐请求 JSONL 遥测 (.jsonl.zst)"]
    Run --> Prof["5. 芯片级审计 (Triton TTIR/TTGIR -> PTX -> cuobjdump SASS 与 ncu)"]
    Raw --> Plot["6. 自动化 SLA 过滤与 Pareto 绘图脚本"]
    Prof --> Teardown["7. 公开发布 Teardown (断言 + 消融 + 芯片级实证)"]
    Plot --> Teardown
```

---

## 5. 外部读者复现与断言校验时序

```mermaid
sequenceDiagram
    participant Reader as "外部审稿人"
    participant Repo as "Teardown 制品仓库"
    participant Docker as "固定 OCI 容器"
    participant Prof as "cuobjdump 与 Nsight Compute"

    Reader->>Repo: "1. 克隆仓库 + 检查 Makefile 与 SHA-256 摘要"
    Reader->>Repo: "2. 在归档 JSONL 轨迹上运行 plot_pareto.py (验证数学与 SLA 掩码)"
    Repo-->>Reader: "生成的 Pareto 图与 P50/P95/P99 表格与已发表图表完全一致"
    Reader->>Docker: "3. 在目标 GPU 上以锁定频率启动固定容器"
    Docker->>Docker: "4. 执行预热 + 带种子的开环 Poisson 压测框架"
    Docker-->>Reader: "输出全新原始 JSONL 轨迹 + env_manifest.json"
    Reader->>Prof: "5. 对目标 kernel 运行 ncu + cuobjdump --dump-sass"
    Prof-->>Reader: "确认零 STL 溢出、128 位 LDG/WGMMA 以及停顿原因均与断言吻合"
```

---

## 导航

* **上一篇：** [← 04 — *Pareto* 前沿分析](./04-pareto-frontier-analysis.md)
* **上级：** [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md)
