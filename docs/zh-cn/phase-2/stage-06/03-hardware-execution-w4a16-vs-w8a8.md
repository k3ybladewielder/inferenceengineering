# 03 — 硬件执行：*W4A16* vs. *W8A8*

[← 02 — *Outliers* 与校准](./02-outliers-and-calibration.md) · [关卡 6 索引](./README.md) · **下一篇：** [04 — 稀疏性与 *Pruning* →](./04-sparsity-and-pruning.md)

---

在 4 比特与 8 比特量化之间做选择，绝不仅仅是一个精度权衡——它取决于 GPU 的瓶颈究竟是从显存搬运模型权重，还是执行算术运算。本文从第一性原理推导出 8 比特原生算力反超 4 比特权重压缩的精确批大小阈值，并阐明专用 GPU *kernel* 如何以接近硬件物理极限的效率执行这两种模式。

## 核心概念与基础术语

本文中使用的所有技术术语、数值格式、*Roofline* 指标与 GPU *kernel* 机制均按依赖顺序定义如下：

1. **推理区间与 *Serving* 系统：**
   * **Prefill、Decode 与 Continuous Batching：** *Prefill* 并行处理全部提示词 *token*；*decode* 每步为每位活跃用户生成一个输出 *token*。*Continuous batching* 将来自多条并发请求的 *token* 打包进一个大小为 $B$ 的矩阵乘法 *batch*。
   * **`vLLM`、`SGLang`、`TensorRT-LLM`、`DeepSeek-V3` 与 `MoE`：** 广泛使用的 LLM *serving* 引擎（`vLLM`、`SGLang`、`TensorRT-LLM`），以及 `DeepSeek-V3`——一种将 *token* 路由至专用子网络的前沿 *Mixture-of-Experts*（`MoE`）模型。
   * **GEMM、归约维度（$K$）与尾声（Epilogue）：** 通用矩阵乘法（对于 $X \in \mathbb{R}^{B \times K}, W \in \mathbb{R}^{K \times N}$ 计算 $Y = XW$），沿内维 $K$ 求和。*Epilogue* 是 $K$-循环结束后的最终步骤，用于施加缩放因子并写出输出。

2. **精度方案与量化操作：**
   * **`FP32`、`FP16`、`BF16`、`FP8`（`E4M3`）、`INT8`、`INT4`、`UINT4`、`FP4`、`MXFP8` 与 `MXFP4`：** 32 位、16 位、8 位与 4 位浮点及整数格式（`MXFP8`/`MXFP4` 使用 32 元素硬件块缩放）。
   * **`W4A16` vs. `W8A8`：** 权重/激活位宽方案（*W4A16* = 4 比特权重、16 比特激活；*W8A8* = 8 比特权重、8 比特激活）。
   * **组大小（$g=128$）、缩放因子（$s_X, s_W$）、零点（$z_w$）、`RMSNorm` 与 `SwiGLU`：** *Group-wise* 缩放沿 $K$ 维每 $g$ 个权重共享一个缩放因子/零点；`RMSNorm`（归一化）与 `SwiGLU`（门控 MLP 激活）是紧邻线性投影前的 *Transformer* 层。
   * **反量化 vs. 在线激活量化（静态 vs. 动态）：** 反量化在计算前将 4 比特权重解包为 `FP16`/`BF16`；在线激活量化在运行时将激活 $X$ 转为 8 比特，采用离线校准好的固定缩放因子（`static per-tensor`）或每行 *token* 即时计算的缩放因子（`dynamic per-token`）。

3. **GPU 架构与 *Roofline* 性能模型：**
   * **HBM 带宽（$BW$）、L2 缓存、共享内存（`SMEM`）与寄存器：** 从片外主显存（HBM/HBM3）到片上 L2 缓存、每线程块 `SMEM` 与每线程寄存器的 GPU 内存层级。
   * **FLOPs、TFLOPS、TOPS 与峰值算力（$P_{16}, P_8$）：** 浮点运算次数（FLOPs）、每秒万亿次浮点运算（TFLOPS）与每秒万亿次整数运算（TOPS）。$P_{16}$ 与 $P_8$ 分别表示 16 比特与 8 比特 *Tensor Core* 峰值吞吐。
   * **算术强度（$I$）、*Ridge Point*（$I_{\text{ridge}}$）与 *Roofline* 模型：** 算术强度是每从 HBM 搬运一字节数据所执行的 FLOPs。*Ridge Point*（$P/BW$）分隔了显存受限执行与算力受限执行；*Roofline* 模型将 *kernel* 耗时界定为 $\max(\text{Memory Time}, \text{Compute Time})$。
   * **算力拐点（$B_{\text{knee}}$）与交叉批大小（$B^*$）：** $B_{\text{knee}}$ 是 *kernel* 触及算力天花板的批大小；$B^*$ 是 *W8A8* 反超 *W4A16* 的批大小。
   * **NVIDIA A100、H100（Hopper）与 B200（Blackwell）：** 连续几代 NVIDIA 数据中心 GPU 架构。

4. **GPU *Kernel* 与底层指令机制：**
   * **SM、Threadblock、Warp、Lane 与 Occupancy：** 流式多处理器（SM）是独立的 GPU 计算簇（H100 上有 132 个）；一个 *threadblock* 运行在单个 SM 上；一个 *warp* 是 32 个锁步执行的线程（每个线程称为一个“lane”）；*occupancy* 衡量活跃 *warp* 让 SM 保持繁忙的程度。
   * **`cublasGemmEx` 与 Marlin *Kernel*：** `cublasGemmEx` 是 NVIDIA 的标准矩阵乘法库调用。`Marlin` 是一种融合 *W4A16* *kernel*，在寄存器内部反量化 `INT4` 权重而无需向 HBM 写入临时 `FP16` 张量。
   * **Tensor Core 片段、`HMMA`（`m16n8k16`）、`IMMA`（`m16n8k32`）与 `wgmma`：** 硬件矩阵乘法指令：`HMMA`（16 位浮点）、`IMMA`（8 位整数）与 `wgmma`（Hopper 线程束组异步 MMA，直接从 `SMEM` 读取操作数）。
   * **`LDG.E.128`、`ld.shared.v4.u32`、`shfl.sync`（`__shfl_xor_sync`）与 Bank Conflicts：** 128 位向量化内存加载（`LDG`/`ld.shared`）、*warp* 内寄存器洗牌（`shfl.sync`）以及 `SMEM` 存储体冲突（导致线程串行化的访问碰撞）。
   * **ALU、`I2F.F16.S32`、`LOP3.B32` 魔数偏置（`0x6400`）、`HSUB2`、`HFMA2`、`half2` 与 `ULP`：** CUDA 核心算术逻辑单元（ALU）；`I2F` 是较慢的整数转浮点指令。`LOP3.B32` 是一条三输入按位逻辑指令，将 `INT4` 半字节拼入 `FP16`（通过十六进制 `0x6400` 表示 `1024.0 + q`，此处 ULP = `1.0`），随后在 `half2` 寄存器上执行两路打包的 `FP16` 减法（`HSUB2`）与融合乘加（`HFMA2`）。
   * **`cp.async` 双缓冲、`TMA` 与 Split-K：** 异步 HBM 到 `SMEM` 拷贝（`cp.async` 与 Hopper 的硬件 `TMA` 引擎），使数据搬运与计算重叠；*Split-K* 沿 $K$ 维跨多个线程块切分计算，使小 *batch* 也能打满所有 SM。
   * **`FP22` 内部累加：** Hopper `FP8` *Tensor Cores* 在每一步内部将中间点积尾数截断为 14 比特（`FP22`），因此在长归约上需要周期性地提升至 `FP32` CUDA 核心累加。

---

## 1. 两个物理区间，两种量化范式

单一的量化方案无法同时优化**低 *batch* *decode*** 与**高 *batch* *prefill***。为理解其中原因，考察线性投影 $Y = X W$（$X \in \mathbb{R}^{B \times K}$，$W \in \mathbb{R}^{K \times N}$，其中 $B$ 为 GEMM *batch* 中的总 *token* 数——要么是 *prefill* 中的提示词 *token*，要么是 *continuous batching decode* 中的并发请求）如何映射到 GPU 芯片上：

* ***W4A16*（仅权重量化）：** 权重以 4 比特整数/浮点数（`INT4`/`UINT4`/`FP4`）形式存储在 HBM 中，流式读入片上寄存器，由 CUDA 核心**即时**解包并反量化为 `FP16`/`BF16`，随后在 **16 位 *Tensor Cores***（`HMMA`）内与 `FP16`/`BF16` 激活值相乘。
  * **收益：** 相比 8 比特将 HBM 权重流量减半（约 `~0.5` B/param 对比 `1.0` B/param），相比 `FP16` 缩减至四分之一。
  * **上限：** 计算吞吐依然受限于 **`FP16` *Tensor Core* 峰值**（外加寄存器反量化 ALU 周期）。
* ***W8A8*（`FP8` / `INT8` 权重-激活量化）：** 权重与激活值均存储/量化为 8 比特（`FP8 E4M3` 或 `INT8`），并直接送入**原生 8 位 *Tensor Cores***（`IMMA` / `FP8 wgmma`），提供 **2× 于 `FP16` *Tensor Cores* 的峰值算力 FLOP/s**。
  * **收益：** *Tensor Core* 算力天花板翻倍（非常适合 *compute-bound prefill* 与大 *batch decode*）。
  * **下限：** 从 HBM 读取的权重字节数是 *W4A16* 的 **2×**（`1.0` B/param 对比 `~0.516` B/param）。

---

## 2. *Roofline* 推导：交叉批大小 $B^*$

让我们从第一性原理出发，推导出在现代数据中心 GPU 上 *W8A8* 反超 *W4A16* 的精确 *token* 批大小 $B^*$。

### 2.1 参考硬件规格

| GPU 架构 | HBM 带宽 ($BW$) | `FP16` *Tensor Core* 峰值 ($P_{16}$) | `FP8 / INT8` *Tensor Core* 峰值 ($P_8$) | `FP16` *Ridge Point* ($I_{\text{ridge}, 16} = P_{16}/BW$) | `FP8/INT8` *Ridge Point* ($I_{\text{ridge}, 8} = P_8/BW$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA A100-80GB SXM** | $2.039\text{ TB/s}$ | $312\text{ TFLOPS}$ | $624\text{ TOPS}$（`INT8`） | **$153.0\text{ FLOP/B}$** | **$306.0\text{ OP/B}$** |
| **NVIDIA H100 SXM5** | $3.350\text{ TB/s}$ | $989\text{ TFLOPS}$ | $1{,}979\text{ TFLOPS}$（`FP8/INT8`） | **$295.2\text{ FLOP/B}$** | **$590.7\text{ FLOP/B}$** |
| **NVIDIA B200 SXM** | $8.000\text{ TB/s}$ | $2{,}250\text{ TFLOPS}$ | $4{,}500\text{ TFLOPS}$（`FP8/INT8`） | **$281.3\text{ FLOP/B}$** | **$562.5\text{ FLOP/B}$** |

*（所有 *Tensor Core* 数值均为稠密非稀疏峰值；$P_8 = 2 P_{16}$。）*

### 2.2 算术强度与执行时间方程

对于 $Y = X W$，其中 $X \in \mathbb{R}^{B \times K}$ 且 $W \in \mathbb{R}^{K \times N}$（对应 PyTorch `torch.matmul(X, W)`），计算 $B \times N$ 个输出元素中的每一个都需要 $K$ 次乘法与 $K$ 次加法：

$$\text{Total FLOPs} = 2 B K N$$

为了判断该矩阵乘法究竟受限于 HBM 显存带宽还是 *Tensor Core* 计算速度，我们统计每种精度下精确的 HBM 传输字节数（假设 *W4A16* 采用组大小 $g=128$ 与 `FP16` 缩放因子，两者输出 $Y$ 均为 `BF16`）：

* ***W4A16*（$g=128$，对称 `INT4`）：**
  $$\text{Bytes}_{\text{W4A16}} = \underbrace{2 B K}_{X\text{ (FP16)}} + \underbrace{\left(0.5 + \frac{2}{128}\right) K N}_{W\text{ (0.5156 B/param)}} + \underbrace{2 B N}_{Y\text{ (FP16)}}$$
* ***W8A8*（`FP8` / `INT8`，*per-token*/*per-channel* 缩放）：**
  $$\text{Bytes}_{\text{W8A8}} = \underbrace{1 B K}_{X\text{ (8-bit)}} + \underbrace{1.0 K N}_{W\text{ (8-bit)}} + \underbrace{2 B N}_{Y\text{ (FP16/BF16)}} + \underbrace{4(B + N)}_{\text{缩放因子 (可忽略)}}$$

在标准 *Roofline* 模型下，GPU 将内存传输与算术计算重叠，因此理想 *kernel* 延迟 $T(B)$ 受限于耗时更长的那个瓶颈——HBM 内存时间或 *Tensor Core* 计算时间（其中 ***Ridge Point*** $I_{\text{ridge}} = P / BW$ 正是两者耗时相等时的精确 FLOPs-per-byte 比值）：

$$T_{\text{W4A16}}(B) = \max\!\left( \frac{\text{Bytes}_{\text{W4A16}}}{BW}, \; \frac{2 B K N}{P_{16}} \right), \qquad T_{\text{W8A8}}(B) = \max\!\left( \frac{\text{Bytes}_{\text{W8A8}}}{BW}, \; \frac{2 B K N}{P_{8}} \right)$$

### 2.3 推导精确交叉点 $B^*$

首先考察 $B \ll K, N$ 的渐近区间（典型 LLM 维度 $K, N \in [4096, 28672]$，因此当 $B < 500$ 时 $2BK$ 与 $2BN$ 相比 $KN$ 非常小）：

1. **在 $B = 1$（单请求 *Decode*）处：**
   两个 *kernel* 都严格受限于显存带宽：
   $$\frac{T_{\text{W8A8}}(1)}{T_{\text{W4A16}}(1)} \approx \frac{1.0 \, K N}{0.5156 \, K N} \approx \mathbf{1.94\times}$$
   ***W4A16* 比 *W8A8* 快接近 2 倍！**

2. ***W4A16* 的算力拐点（$B_{\text{knee, W4A16}}$）：**
   *W4A16* 在如下位置从显存受限过渡到算力受限（`FP16` *Tensor Core* 天花板）：
   $$\frac{2 B K N}{P_{16}} = \frac{0.5156 \, K N}{BW} \implies B_{\text{knee, W4A16}} = 0.2578 \cdot \frac{P_{16}}{BW} = 0.2578 \cdot I_{\text{ridge}, 16}$$
   * 在 **H100** 上：$B_{\text{knee, W4A16}} \approx 0.2578 \times 295.2 \approx \mathbf{76\text{ tokens}}$。
   * 在 **A100** 上：$B_{\text{knee, W4A16}} \approx 0.2578 \times 153.0 \approx \mathbf{39\text{ tokens}}$。

3. ***W8A8* 的算力拐点（$B_{\text{knee, W8A8}}$）：**
   *W8A8* 在显存受限区停留得久得多，因为它读取约 ~2× 更多的权重字节，同时拥有 2× 更高的算力峰值 $P_8 = 2 P_{16}$：
   $$\frac{2 B K N}{2 P_{16}} = \frac{1.0 \, K N}{BW} \implies B_{\text{knee, W8A8}} = \frac{P_{16}}{BW} = I_{\text{ridge}, 16}$$
   * 在 **H100** 上：$B_{\text{knee, W8A8}} \approx \mathbf{295\text{ tokens}}$。
   * 在 **A100** 上：$B_{\text{knee, W8A8}} \approx \mathbf{153\text{ tokens}}$。

4. **交叉批大小 $B^*$：**
   在 $B_{\text{knee, W4A16}}$ 与 $B_{\text{knee, W8A8}}$ 之间，*W4A16* 的延迟随 $B$ 线性上升（$\frac{2BKN}{P_{16}}$），而 *W8A8* 的延迟依然平躺在 HBM 带宽天花板上（$\frac{1.0 KN}{BW}$）。令两者相等即可解出精确交叉点：
   $$\frac{2 B^* K N}{P_{16}} = \frac{1.0 \, K N}{BW} \implies \boxed{B^* = \frac{P_{16}}{2 \cdot BW} = \frac{1}{2} I_{\text{ridge}, 16}}$$

   代入具体硬件参数（并针对 $K = N = 8192$ 计入激活字节 $X, Y$ 进行修正）：
   * **计入 $X, Y$ 流量的精确公式：**
     $$\frac{2 B^* K N}{P_{16}} = \frac{K N + B^*(K + 2N)}{BW} \implies B^* = \frac{K N}{\frac{2 K N}{I_{\text{ridge}, 16}} - (K + 2N)}$$
   * **在 NVIDIA H100 SXM5（$I_{\text{ridge}, 16} = 295.2$）上：**
     * 理想渐近值：$B^* \approx \frac{295.2}{2} \approx \mathbf{148\text{ tokens}}$。
     * 修正值（$K=N=8192$）：$B^* \approx \mathbf{158\text{ tokens}}$。
     * 计入 *W4A16* 寄存器反量化开销（在中等 $B$ 下 `HMMA` 实际利用率降低约 10%–20%）与 `FP8` 动态量化开销：**H100 上的实测交叉点通常落在 $B^* \in [96, 160]$ *tokens***。
   * **在 NVIDIA A100-80GB（$I_{\text{ridge}, 16} = 153.0$）上：**
     * 理想渐近值：$B^* \approx \frac{153.0}{2} \approx \mathbf{76\text{ tokens}}$。

5. **超过 $B_{\text{knee, W8A8}}$（*Prefill* 与大 *Batch*，例如 $B = 2048$）：**
   两者都严格处于算力受限状态：
   $$\frac{T_{\text{W4A16}}(B)}{T_{\text{W8A8}}(B)} = \frac{P_8}{P_{16}} = \mathbf{2.0\times}$$
   ***W8A8* 比 *W4A16* 快整整 2 倍！**

### 2.4 *Roofline* 延迟对比（`H100 SXM5`，$K=N=8192$）

```mermaid
xychart-beta
    title "H100 执行时间 vs 批大小 B (W4A16 vs W8A8, 越低越好)"
    x-axis "Batch Tokens B" ["1", "32", "76", "148", "295", "512", "1024"]
    y-axis "相对时间 (以 B=1 W8A8 = 1.0 归一化)" 0 --> 4.0
    line [0.52, 0.52, 0.52, 1.00, 2.00, 3.47, 6.94]
    line [1.00, 1.00, 1.00, 1.00, 1.00, 1.74, 3.47]
```

*（序列 1（较早抬升）：`W4A16 (Marlin)` 在 $B \approx 76$ 处撞上 `FP16` 算力顶棚。序列 2（平缓更久）：`W8A8 (FP8)` 直到 $B \approx 295$ 才脱离显存受限区。两条曲线在 $B^* \approx 148$ 处交叉；越过 $B = 295$ 后，*W8A8* 保持永久性的 2.0× 速度优势。）*

---

## 3. 深入 *W4A16* 寄存器反量化：`Marlin` *Kernel*

用 PyTorch 朴素实现 *W4A16*（`w_fp16 = dequantize(w_int4); y = x @ w_fp16`）会先将 `INT4` 权重解包为 HBM 中的临时 `FP16` 张量，再调用 `cublasGemmEx`。这对性能是灾难性的：把 $2KN$ 字节的解包权重写入 HBM 再立刻读回 $2KN$ 字节，**使总 HBM 流量膨胀到 $4.5\text{ B/param}$**——比原生 `FP16` 的流量还要多出两倍以上！

生产级 *W4A16* 引擎（`vLLM`、`SGLang`、`TensorRT-LLM`）利用**融合寄存器反量化 *kernel***（以 Frantar 等人 2024 年的 **`Marlin`** 为代表）消除了这次 HBM 往返——直接在片上 GPU 寄存器内部解包权重，在小 *batch* 上实现了接近理论极限的 ~3.8×–3.9× 加速（相比 `FP16`）。

### 3.1 `Marlin` 的四大架构支柱

#### 1. 离线权重重排为 *Tensor Core* 片段布局
标准的行主序 `INT4` 权重会迫使 *warp* 中的线程先解包跨步的半字节，再通过共享内存跨 *lane* 洗牌，然后才能发起 `mma.sync.aligned.m16n8k16.row.col.f16`。
* **Marlin 的解法：** 在模型加载时离线将每一个 `16 × 64` 权重 *tile* 置换并交织成 NVIDIA `m16n8k16` `HMMA` 指令所需的**精确寄存器-*lane* 归属顺序**！
* 当一个线程执行向量化的 `128-bit` 全局/共享内存加载（`LDG.E.128` / `ld.shared.v4.u32`）时，它收到的 32 个 `INT4` 权重*已经就位*于它自己的 `HMMA` `B`-矩阵操作数寄存器位置上——**零 *warp* 内洗牌（`shfl.sync`）、零共享内存 *bank conflicts***。

#### 2. 无 `i2f` 的按位寄存器解包（`LOP3` 魔数偏置技巧）
使用标准整数转浮点硬件指令（`I2F.F16.S32`）将 `INT4` 数值 $q \in [0, 15]$ 转换为 `FP16` 会在 GPU 受限的转换流水线上发生停顿。相反，高速 *W4A16* *kernel*（源自 Kim 等人 / FasterTransformer / Marlin）巧妙利用了 **IEEE-754 `FP16` 比特表示**：

回忆 `FP16` 拥有 1 位符号、5 位指数（偏置 = 15）与 10 位尾数。`FP16` 中的数值 `1024.0` 具有指数 $15 + 10 = 25$（`11001_2`）与全零尾数：十六进制 **`0x6400`**。其 ULP（最低有效尾数位代表的数值）恰好等于 **$2^{10 - 10} = 1.0$**！

因此，将任意 4 比特整数 $q \in [0, 15]$ 直接填入 `0x6400` 的最低 4 比特，就会立即得到精确的 `FP16` 数值 $1024.0 + q$：
1. 利用 **`LOP3.B32`**（单条三输入按位查表指令，将掩码与魔数常数 `0x64006400` 按位或合并为一步），把打包在 `uint32` 中的 2 个 `UINT4` 权重提取进 `half2` 寄存器的两个 16 位 *lane* 中：
   ```text
   // 输入 reg_u32 包含 8 个打包的 4-bit 权重: [w7 w6 w5 w4 w3 w2 w1 w0]
   // 使用 LOP3 (a & 0x000F000F) | 0x64006400 产出两个 FP16 值: [1024 + w4, 1024 + w0]
   ```
2. 通过 **`HSUB2`**（`sub.f16x2`）减去 `1024.0`（或减去 `1024.0 + z_w`，免费融合非对称零点消除！），或者直接用一条 **`HFMA2`** 融合缩放因子与零点：
   $$\hat{w} = s_w \cdot (1024 + q) - s_w \cdot (1024 + z_w)$$
3. 仅需 **~6–8 条高速 ALU/FMA 指令**即可将每个 `uint32` 中的全部 8 个 `INT4` 权重解包为 4 个 `half2` 寄存器（`8 × FP16`）——而且尤为关键的是，这些 CUDA 核心的 `LOP3`/`HFMA2` 指令**与 *Tensor Core* 流水线执行上一块 `HMMA` *tile* 完全并发**！

#### 3. 异步 `cp.async` 双缓冲与分组缩放预取
利用 Ampere/Hopper 的异步全局到共享拷贝（`cp.async.ca.shared.global`），`Marlin` 在共享内存（`SMEM`）中维护多级环形缓冲区，使第 $t+2$ 块 *tile* 的 HBM 权重流式传输、第 $t+1$ 块 *tile* 的 `SMEM` $\to$ 寄存器解包以及第 $t$ 块 *tile* 的 `HMMA` *Tensor Core* 计算三者相互重叠。

#### 4. 面向低 *Batch Decode* 的全局 *Split-K* 归约
在 $B = 1 \dots 16$ 时，一个 `4096 × 4096` GEMM 仅有 $4096 / 64 = 64$ 个输出 $N$-*tile*——线程块数量太少，根本填不满 H100 的全部 `132` 个 SM！`Marlin` 沿归约维度 $K$ 将计算切分到多个线程块（***Split-K***），让全部 132 个 SM 并发流式读取权重矩阵的不同 $K$-切片，并在 *epilogue* 阶段于 L2/SMEM 中执行确定性并行归约。

---

## 4. 原生 *W8A8*（`FP8` / `INT8`）*Tensor Core* 执行

当批大小 $B > B^*$ 时，原生 *W8A8* 彻底免除了寄存器反量化，并解锁了 **2× *Tensor Core* 计算吞吐**。

### 4.1 激活量化融合

与离线量化的权重不同，激活值 $X$ 必须在进入 GEMM 之前**在线**量化为 `FP8`/`INT8`：
* **静态 *per-tensor*（`FP8`/`INT8`）：** 使用离线校准好的固定缩放因子 $s_X$；前驱 RMSNorm/SwiGLU *epilogue* 只需乘以 $1/s_X$ 即可直接向 HBM 输出 `FP8`/`INT8`。零额外 *kernel* 启动、零归约同步，但在 *outliers* 上量化误差略高。
* **动态 *per-token*（`FP8`/`INT8`）：** 一个融合的 RMSNorm/SwiGLU *kernel* 在寄存器/*warp*-洗牌（`__shfl_xor_sync`）中计算隐藏行的 $\max_k |x_{m, k}|$，推导出 $s_X[m] = \max_k |x_{m,k}| / M_{\text{fmt}}$，量化整行，并在**单次 HBM 读写遍数**内同时写出 8 位激活张量与 `FP32` 缩放向量 $s_X \in \mathbb{R}^M$。

### 4.2 *Tensor Core* 指令与累加器精度细节

#### `INT8`（`IMMA` / `mma.sync.aligned.m16n8k32.s32.s8.s8.s32`）
* 原生计算 `INT8 × INT8` 并精确累加进 **`INT32`** 寄存器（$K$-归约期间零舍入误差！）。
* 在 *epilogue*（完整 $K$-循环结束后），将 `INT32` $\to$ `FP32`，乘以外积缩放因子 $s_X[m] \cdot s_W[n]$，再转换为 `BF16`/`FP16`。

#### `FP8`（Hopper `wgmma.mma_async.m64nNk32.f32.e4m3.e4m3` + `TMA`）
* Hopper 的 **Tensor Memory Accelerator（TMA）** 异步将 8 位 `FP8` *tile* 从 HBM 直接拷贝进共享内存，不消耗寄存器带宽。
* 线程束组 MMA（`wgmma`）直接从 `SMEM` 读取操作数（大幅减轻寄存器文件压力！），并在 H100 上以 **1979 TFLOPS** 的速率计算 `E4M3 × E4M3`。
* **重要的 Hopper 芯片内部细节（`FP22` 内部累加）：** 尽管 Hopper `FP8 wgmma` 的架构级输出寄存器是 `FP32`，NVIDIA Hopper `FP8` *Tensor Core* 内部的点积累加器在每个 32 元素 MMA 步内实际上会将中间尾数截断为 **14 比特（`FP22`：1 符号、8 指数、13+1 尾数位）**。对于标准的 *per-tensor*/*per-channel* `FP8` 这无伤大雅；但对于敏感的长归约或 MoE 层（如 `DeepSeek-V3`），*kernel* 会每隔 $K_{\text{block}} = 128$ 个元素将部分 `FP8` 累加器周期性地提升到 **CUDA 核心的 `FP32` 寄存器**中执行精确的 `FP32` 块缩放累加。（Blackwell 第五代 *Tensor Cores* 通过全精度 `FP32` 累加与原生 `MXFP8`/`MXFP4` 块缩放彻底修复了这一点。）

---

## 5. 执行流程图与 *Kernel* 时序图

### 5.1 *W4A16* 寄存器反量化 vs. *W8A8* 原生 *Tensor Core MMA*

```mermaid
flowchart LR
    subgraph W4A16["W4A16 路径 (Decode 最优, B < B*)"]
        H1["HBM: 打包 INT4 权重 (0.5B/param) + FP16 缩放 + FP16 X"] --> S1["SMEM: cp.async Tile 缓冲区"]
        S1 --> R1["CUDA 核心寄存器: LOP3 掩码 + 0x6400 魔数偏置 + HFMA2"]
        R1 --> T1["FP16 Tensor Core (HMMA): H100 峰值 989 TFLOPS"]
        T1 --> O1["HBM: FP16/BF16 输出 Y"]
    end

    subgraph W8A8["W8A8 / FP8 路径 (Prefill 与大 Batch 最优, B > B*)"]
        H2["HBM: FP8/INT8 权重 (1.0B/param) + 量化 X + 缩放"] --> S2["SMEM: TMA / cp.async Tile 缓冲区"]
        S2 --> T2["原生 8-bit Tensor Core (wgmma/IMMA): H100 峰值 1979 TFLOPS"]
        T2 --> E2["Epilogue: 用 s_X[m] * s_W[n] 缩放 FP32/INT32 累加器"]
        E2 --> O2["HBM: FP16/BF16 输出 Y"]
    end
```

### 5.2 芯片流水线时序：Marlin *W4A16* vs. Hopper `FP8` *W8A8*

```mermaid
sequenceDiagram
    autonumber
    participant HBM as "GPU HBM3 (3.35 TB/s)"
    participant SMEM as "共享内存 (SMEM)"
    participant CUDA as "CUDA 核心 ALU / 寄存器"
    participant TC as "Tensor Core 流水线"

    Note over HBM,TC: Marlin W4A16 (流式读取 0.52 B/param -> 反量化 -> HMMA)
    HBM->>SMEM: cp.async.128 加载重排 UINT32 (8x INT4) + 第 k+1 块 FP16 缩放 tile
    SMEM->>CUDA: 直接将重排 UINT32 加载至 MMA B-操作数布局
    CUDA->>CUDA: LOP3 魔数偏置 0x6400 + HSUB2/HFMA2 将 8x INT4 解包为 4x half2
    CUDA->>TC: 发射 HMMA (m16n8k16)，与下一块 tile 的反量化 ALU 重叠执行
    TC-->>CUDA: 累加进 FP32 寄存器 (epilogue 处执行 Split-K 归约)

    Note over HBM,TC: Hopper FP8 W8A8 (流式读取 1.0 B/param -> 直接 wgmma)
    HBM->>SMEM: TMA 异步批量加载 FP8 权重 (W) 与 FP8 激活 (X)
    SMEM->>TC: wgmma.mma_async 直接从 SMEM 读取 FP8 tile (2x FLOP/s)
    TC-->>CUDA: 完整 K-循环结束后返回 FP32 累加器 tile
    CUDA->>CUDA: Epilogue 乘以 s_X[m] * s_W[n] 并转换为 BF16
```

---

[← 02 — *Outliers* 与校准](./02-outliers-and-calibration.md) · [关卡 6 索引](./README.md) · **下一篇：** [04 — 稀疏性与 *Pruning* →](./04-sparsity-and-pruning.md)
