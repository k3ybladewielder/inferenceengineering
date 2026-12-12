# 04 — 精确注意力算法（*FlashAttention-1, 2 & 3*）

[上一篇：Operator Fusion 与 CUDA Graphs](./03-operator-fusion-and-cuda-graphs.md) | [关卡 8 目录](./README.md) | [下一篇：Profiling 与 Roofline 分析](./05-profiling-and-roofline-analysis.md)

---

本指南解释 ***FlashAttention*** 如何在不爆显存、不因慢速片外传输而停滞的情况下精确计算 *Transformer* 注意力，并追溯其跨越三代 GPU 硬件的演进历程。下文使用的每一个数学、硬件与精度概念都在首次使用前按依赖顺序加以定义。

## 核心概念与术语

### 1. 注意力数学与推理阶段
* **缩放点积注意力（$Q, K, V, S, P, O$）、*Causal Mask* 与 *Softmax*：** 注意力比较查询矩阵（$Q$）与键矩阵（$K$）以产生相似度分数 $S = Q K^T / \sqrt{d}$。***causal mask*** 将未来 *token* 位置设为 $-\infty$，***Softmax*** 将每一行归一化为概率 $P$，再乘以值矩阵（$V$）得到输出 $O$。
* ***Prefill* vs. 自回归 *Decode*：** ***Prefill*** 并行处理全部提示词 *token*（$N$）。**自回归 *Decode*** 每次生成一个新 *token*（$N_Q = 1$），同时关注所有过去缓存的 *Key*/*Value* *token*（$N_{\text{KV}}$）。
* ***Safe Softmax*、*Online Softmax* 与 *Logsumexp*（$L = m + \ln \ell$）：** ***Safe Softmax*** 在求指数前先减去行最大值 $m(x)$ 以防止数值溢出。***Online Softmax*** 通过利用 $\alpha = \exp(m^{\text{old}} - m^{\text{new}})$ 对先前累加器进行重缩放，在跨越 *tiles* 的单遍流式扫描中精确算出最终行最大值 $m$、指数和 $\ell$ 与输出 $O$。***Logsumexp***（$L = m + \ln \ell$）是紧凑的对数归一化因子。

### 2. GPU 执行、内存与计算单元
* ***HBM*、*SRAM*（共享内存）、寄存器与 *OOM*：** ***HBM*** 是 GPU 大容量的片外主显存（慢，约 400–800 周期）。***SRAM*（共享内存）**是位于每个 ***SM*（流式多处理器）**内部的高速片上内存（约 20–30 周期）。**寄存器**是 0 周期的线程私有存储。***OOM***（*Out-Of-Memory*）是指超出 *HBM* 容量导致的显存溢出错误。
* **线程（*Thread*）、*Warp*、*CTA*（线程块）与 *Warpgroup*：** ***warp*** 是 32 个锁步执行的线程；***CTA*** 是单个 *SM* 上的线程块。在 Hopper GPU 上，一个 ***warpgroup*** 是 4 个 *warps*（128 个线程）协同工作构成的单个矩阵数学单元。
* ***GEMM*、`bmm`、TFLOP/s、PFLOP/s、*Arithmetic Intensity* 与 *Ridge Point*：** ***GEMM*** 是通用矩阵乘法（`bmm` 是批量矩阵乘法）。**TFLOP/s**（$10^{12}$ FLOPs/s）和 **PFLOP/s**（$10^{15}$ FLOPs/s）衡量计算速率。***Arithmetic Intensity***（每搬运 1 字节的 *FLOPs*）和 ***Ridge Point***（H100 *BF16* 约 295 FLOPs/Byte）区分了 ***HBM-bandwidth-bound*** *kernels* 与 ***compute-bound*** *kernels*。
* ***Tensor Cores*（`mma.sync`、`wgmma.mma_async`）vs. *SFU*（`MUFU.EX2`、`exp2f`）：** ***Tensor Cores*** 执行高吞吐矩阵乘累加（Ampere 上为 `mma.sync`；Hopper 上为异步 **`wgmma.mma_async`**）。***SFU*（特殊函数单元）**计算超越函数，如以 2 为底的指数（`exp2f` / `MUFU.EX2`），吞吐量约为 *Tensor Cores* 的 1/16。

### 3. 精度、数据搬运与同步
* **精度格式（`FP32`、`FP16`、`BF16`、`FP8 E4M3`、尾数 *Mantissa*、次正规数 *Subnormals*）：** `FP32`（4 字节，最大值 `FLT_MAX`）、`FP16`（2 字节，最大值 `HALF_MAX` $\approx 65,504$）、`BF16`（2 字节，宽数值范围）以及 `FP8 E4M3`（1 字节，4 个指数位，**3 个尾数位**，最大值 448）。当巨大的**通道级离群值（*channel-wise outliers*）**主导张量缩放因子时，窄 *FP8* 精度会将小数值下溢为零或**次正规数（*subnormals*）**。
* **异步拷贝（`cp.async`、*TMA*、`mbarrier`）与 *XOR Swizzling*：** `cp.async`（Ampere）与 ***TMA*（`cp.async.bulk.tensor`）**（Hopper）在后台将 *tiles* 从 *HBM* 拷贝进 ***XOR-swizzled***（无 *bank conflict*）的 *SRAM*，并通过硬件 **`mbarrier`** 对象通知完成。
* **片段与同步指令（`ldmatrix`、`stmatrix`、`bar.sync`、`shfl.sync.bfly`、`setmaxnreg`）：** `ldmatrix` / `stmatrix` 在 *SRAM* 与寄存器间搬运矩阵片段；`bar.sync` / **命名屏障（*named barriers*）**同步 *warps*；`shfl.sync.bfly` 在 *warp* 内交换寄存器值。Hopper 的 **`setmaxnreg.dec` / `setmaxnreg.inc`** 动态地将寄存器预算从生产者 *warpgroup* 转让给消费者 *warpgroups*。

### 4. 注意力变体与 *FP8* 非相干处理
* ***FlashAttention-1, 2, 3* 与 *FlashDecoding*：** ***FA-1*** 采用外层 $K,V$ 循环与 *Split-K warps* 在 *SRAM* 中分块计算注意力。***FA-2*** 翻转为外层 $Q$ 循环，将归一化推迟到尾声，使用 `exp2f`，并采用 ***Split-Q warps***。***FlashDecoding*** 在 *decode* 期间跨 *CTAs* 切分长 $N_{\text{KV}}$（***Split-KV***）。***FA-3*** 采用 Hopper ***Warp-Specialization***（生产者 *TMA* + 消费者 ***Ping-Pong*** *WGMMA*/*Softmax* 重叠）与 *FP8* 缩放。
* **分块量化（*Block-Wise Quantization*）与 *Hadamard* 非相干处理（*FWHT*、*Rademacher*、*RMSE*）：** ***Block-wise scaling*** 为每个 *SRAM tile* 赋予独立的 *FP32* 缩放因子。通过 $O(d \log d)$ 的**快速 *Walsh-Hadamard* 变换（*FWHT*）**将 $Q, K$ 乘以随机正交 *Hadamard* 矩阵 $H = D \cdot H_d$（$D$ 含随机 $\pm 1$ ***Rademacher*** 符号），可以在不改变 $Q K^T$ 的前提下将离群峰值均匀涂抹开来，显著降低 *FP8* ***RMSE*（均方根误差）**。

---

## 1. 为何标准注意力会在 *HBM* 中实体化 $O(N^2)$ 矩阵

对于序列长度为 $N$、头维度为 $d$（例如 $d = 128$）的单个注意力头，缩放点积注意力计算如下：

$$S = \frac{Q K^T}{\sqrt{d}} \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S_{\text{masked}}) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

其中 $Q, K, V, O \in \mathbb{R}^{N \times d}$。尽管输入和输出严格只有 $O(Nd)$ 大小，**标准未融合的 PyTorch 实现**（`S = Q @ K.T / sqrt(d); P = softmax(S + mask); O = P @ V`）却执行了一系列彼此分离的 *kernels*（`bmm` -> `mask` -> `softmax` -> `bmm`），迫使系统将 $N \times N$ 的分数矩阵 $S$ 与 $P$ 实体化存储在片外 *HBM* 中：

1. ***Kernel* 1（`QK^T` *GEMM*）：** 读取 $Q, K$（$2Nd$ 个元素），**将 $S$（$N^2$ 个元素）写入 *HBM***。
2. ***Kernel* 2（缩放与因果掩码）：** 读取 $S$（$N^2$），乘以 $1/\sqrt{d}$ 并施加 $-\infty$ 上三角因果掩码，**将掩码后的 $S$（$N^2$）写入 *HBM***。
3. ***Kernel* 3（3 遍 *Safe Softmax*）：**
   * 第 3a 遍：读取 $S$（$N^2$），计算行最大值 $m \in \mathbb{R}^N$。
   * 第 3b 遍：读取 $S$（$N^2$）+ $m$，计算 $\exp(S - m)$ 与行和 $\ell \in \mathbb{R}^N$。
   * 第 3c 遍：除以 $\ell$，**将 $P$（$N^2$ 个元素）写入 *HBM***。
4. ***Kernel* 4（`PV` *GEMM*）：** **从 *HBM* 读取 $P$（$N^2$）**与 $V$（$Nd$），写入 $O$（$Nd$）。

### 长上下文 *HBM* 失效的具体账本

考虑一个 32 头的模型（例如 Llama-3-8B）在上下文长度 $N = 65,536$、*BF16*（2 字节/元素）下执行 *prefill*，哪怕仅仅是 `batch_size = 1`：

$$\text{Memory}(S) = B \cdot H \cdot N^2 \cdot 2\text{ B} = 1 \times 32 \times (65,536)^2 \times 2\text{ B} = \mathbf{274.88\text{ GiB}}$$

单单一个注意力矩阵 $S$（加上 $P$）就需要 **>274 GiB**——瞬间让 80 GB 的 H100 因显存溢出（*OOM*）而崩溃！即使在 $N = 8,192$（每矩阵 $4.29\text{ GiB}$）时，在 4–6 遍中反复读写 $S$ 与 $P$ 也会在 *HBM* 上传输 **~25+ GiB** 数据，而实际数学计算仅仅只有 $2 \cdot (2 N^2 d) = 1.1\text{ TFLOPs}$（算术强度仅约 40 FLOPs/Byte，远低于 H100 的 295 FLOPs/Byte *ridge point*）。标准注意力同时陷入了 **VRAM 容量受限** 与 **HBM 带宽受限** 双重困境。

---

## 2. *Online Softmax*：单遍流式精确计算

为了避免在 *HBM* 中实体化 $S$ 和 $P$，我们必须在片上 ***SRAM*（共享内存）**内部对 $Q, K, V$ 进行分块（*tile*），绝不把 $N \times N$ 中间结果写回 *HBM*。核心的数学障碍在于 ***Softmax* 归一化**：

$$\text{softmax}(x_i) = \frac{e^{x_i - m(x)}}{\sum_{k=1}^{N} e^{x_k - m(x)}}, \qquad m(x) = \max_{1 \le k \le N} x_k$$

减去全局行最大值 $m(x)$（“*safe softmax*”）在 *FP16*/*BF16*/*FP32* 下是强制性的，以防 $\exp(x_i)$ 上溢为 `inf`（例如 *FP32* 中 $e^{89} > \text{FLT\_MAX}$，*FP16* 中 $e^{11.1} > \text{HALF\_MAX}$）。朴素地看，计算 $m(x)$ 需要先看遍**全部 $N$ 列**才能算出 $\exp(x_k - m(x))$，而且要先算完所有 $\exp$ 项才能除以 $\ell(x)$——这是一个横跨整条序列的三遍依赖！

***Online Softmax***（Milakov & Gimelshein，2018；由 Dao 等，2022 扩展至 $O = PV$）证明了归一化因子 $\ell(x)$ 与加权输出 $O$ 都可以在遍历列分块 $j = 1, 2, \dots, T_c$ 的**单遍流式扫描中精确算得**。其关键代数洞察在于：如果你起初用局部最大值 $m^{\text{old}}$ 对指数做了平移，而后来在后续分块中遇到了更大的最大值 $m^{\text{new}}$，那么只需将旧的运行求和与输出乘以缩放因子 $\alpha = \exp(m^{\text{old}} - m^{\text{new}})$，就能在一次乘法内把此前见过的所有项追认重新锚定到 $m^{\text{new}}$，而无需从 *HBM* 重读任何过去的分块。

### 精确递推方程

将一行分数 $S_i \in \mathbb{R}^N$ 划分为 $T_c$ 个列块 $[S_i^{(1)}, S_i^{(2)}, \dots, S_i^{(T_c)}]$，每块宽度为 $B_c$，配对相应的值块 $V^{(j)} \in \mathbb{R}^{B_c \times d}$。

在**寄存器**中为查询块 $Q_i \in \mathbb{R}^{B_r \times d}$ 初始化运行状态：
$$m_i^{(0)} = -\infty \in \mathbb{R}^{B_r}, \qquad \ell_i^{(0)} = 0 \in \mathbb{R}^{B_r}, \qquad \tilde{O}_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r \times d}$$

对于每一个到达的 *Key*/*Value* 分块 $j = 1 \dots T_c$：

1. **计算局部分块分数（在 *SRAM*/*Tensor Cores* 中）：**
   $$S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}} \in \mathbb{R}^{B_r \times B_c}$$
   *（对 $S_{ij}$ 内部的上三角无效位置施加因果掩码 $-\infty$）。*

2. **计算局部分块行最大值并更新全局运行最大值：**
   $$\tilde{m}_{ij} = \text{rowmax}(S_{ij}), \qquad m_i^{\text{new}} = \max\left(m_i^{\text{old}}, \; \tilde{m}_{ij}\right)$$

3. **计算针对先前累计统计量的重缩放因子 $\alpha$：**
   $$\alpha = \exp\left(m_i^{\text{old}} - m_i^{\text{new}}\right) \in (0, 1]^{B_r}$$
   由于 $m_i^{\text{new}} \ge m_i^{\text{old}}$，指数始终 $\le 0$，保证 $\alpha \in (0, 1]$，**零上溢风险**！

4. **计算基于*新*最大值平移后的局部未归一化概率：**
   $$\tilde{P}_{ij} = \exp\left(S_{ij} - m_i^{\text{new}}\right) \in \mathbb{R}^{B_r \times B_c}$$

5. **重缩放并更新运行求和 $\ell_i$：**
   $$\ell_i^{\text{new}} = \alpha \cdot \ell_i^{\text{old}} + \text{rowsum}(\tilde{P}_{ij})$$

6. **重缩放并累加未归一化输出 $\tilde{O}_i$（*FlashAttention-2* 延迟归一化）：**
   $$\tilde{O}_i^{\text{new}} = \text{diag}(\alpha) \cdot \tilde{O}_i^{\text{old}} + \tilde{P}_{ij} V_j$$

### 精确性证明

由数学归纳法，在第 $j$ 步结束后，$m_i^{(j)}$ 等于第 $1 \dots j B_c$ 列的精确最大值，$\ell_i^{(j)} = \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j)}}$，且 $\tilde{O}_i^{(j)} = \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j)}} V_c$。当第 $j+1$ 步携新最大值 $m_i^{(j+1)}$ 到来时：
$$\alpha \cdot \tilde{O}_i^{(j)} = e^{m_i^{(j)} - m_i^{(j+1)}} \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j)}} V_c = \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j+1)}} V_c$$
加上 $\tilde{P}_{i,j+1} V_{j+1}$ 即得平移至 $m_i^{(j+1)}$ 下的精确未归一化总和。在最后一个分块 $T_c$ 结束后，**单次除法**即可得出精确的注意力输出：
$$O_i = \text{diag}\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}$$

---

## 3. *FlashAttention-1* vs. *FlashAttention-2*：分块与循环顺序

*FlashAttention-1* 与 *FlashAttention-2* 均实现了 **$O(N)$ *HBM* 显存占用**（仅保存 $Q, K, V, O$，训练时外加 *logsumexp* $L = m + \ln \ell$，而推理时连 $L$ 都为零！）。然而，***FlashAttention-1* 仅达到了 A100 *Tensor Core* 峰值的约 25–40%**，而 ***FlashAttention-2* 通过三项关键架构重设计将吞吐量翻倍至理论峰值的约 70–75%**。

### 循环顺序翻转：外层 $K,V$（*FA-1*）vs. 外层 $Q$（*FA-2*）

* ***FlashAttention-1*（外层循环遍历 $K_j, V_j$；内层循环遍历 $Q_i$）：**
  * 每个 *CTA* 将 $K_j, V_j$ 加载到 *SRAM* 一次，然后遍历所有的 $Q_i$ 块。
  * **致命缺陷：** 每次内层循环迭代都必须从 *HBM* 加载 $Q_i, O_i, m_i, \ell_i$，更新 $O_i, m_i, \ell_i$，然后在前往 $Q_{i+1}$ 之前**把 $O_i, m_i, \ell_i$ 写回 *HBM***！这导致了 $O(N^2 / B_c)$ 次额外的 $O$ 的 *HBM* 读写！
  * 此外，仅在 $(B, H)$ 上并行只产生了 $B \times H$ 个 *CTAs*——每当 $B \cdot H < 108$ 时，就会让 108-*SM* 的 A100 或 132-*SM* 的 H100 陷入饥饿。

* ***FlashAttention-2*（跨 *CTAs* 的外层 $Q_i$ 循环；内层遍历 $K_j, V_j$）：**
  * 每个 *CTA* 被分配一个查询分块 $Q_i \in \mathbb{R}^{B_r \times d}$（跨越 $B \times H \times \lceil N / B_r \rceil$ 个独立 *CTAs* 并行——数千个块，即使在小 *batch size* 下也能让全部 132 个 *SMs* 保持忙碌）。
  * $Q_i$ 从 *HBM* **一次性**加载进 *SRAM*/寄存器，并在整个内层循环期间保持常驻。
  * 累加器 $\tilde{O}_i$ 与 *online softmax* 统计量 $(m_i, \ell_i)$ 在全部 $K_j, V_j$ 迭代过程中 **100% 常驻 *SM* 寄存器**，而 $O_i$ 在最末尾**仅写入 *HBM* 一次**！这彻底消除了曾拖垮 *FlashAttention-1* 的海量中间 *HBM* 流量。

### 削减非矩阵乘 *FLOPs* 与共享内存同步

在现代 GPU（A100/H100）上，*Tensor Core MMA* 吞吐量比 *FP32 CUDA Core* / *SFU* 吞吐量**高 16 倍**（例如 H100 上：989 TFLOP/s *BF16 MMA* vs. 67 TFLOP/s *FP32* vs. 约 16 TFLOP/s *SFU* `MUFU.EX2`）。因此，每一个非矩阵乘操作（`exp`、`max`、`sum`、重缩放 `O`）都有可能成为整个 *kernel* 的瓶颈。*FA-2* 从三方面优化了这一点：
1. **未归一化累加器：** *FA-1* 在每次内层迭代中都将 $\tilde{O}_i$ 除以 $\ell_i$（`O = diag(ell_new)^-1 * (...)`）。*FA-2* 保持 $\tilde{O}_i$ 未归一化，在循环内仅乘以 $\alpha$，并在尾声处执行**唯一一次除以 $\ell_i$ 的除法**。
2. **以 2 为底的指数（`exp2f`）：** 用 $2^{x \cdot \log_2 e}$ 取代自然指数 $\exp(x)$，将 $\frac{\log_2 e}{\sqrt{d}}$ 折叠进单次标量乘法，并执行单指令硬件 `MUFU.EX2`。
3. ***Split-Q Warp* 划分（对比 *FA-1 Split-K*）：** *FA-1* 将 $K_j$ 跨 *CTA* 内的 4 个 *warps* 切分，迫使 *warps* 每轮迭代都把局部 $PV$ 切片写入 *SRAM*、执行 `bar.sync`，再读回求和。***FA-2* 跨 *warps* 切分 $Q_i$**（例如 4 个 *warps* 各自拥有 $Q_i$ 的 $B_r / 4 = 32$ 行，共同读取 *SRAM* 中*同一份*共享的 $K_j, V_j$）。每个 *warp* 拥有互不重叠的 $O_i$ 行，**零跨 *warp* *SRAM* 写入或归约**！

*（推理注记 — ***FlashDecoding***：在自回归 *decode* 期间，$N_Q = 1$，因此外层 $Q$ 并行度坍缩至只有 $B \times H$ 个 *CTAs*。*FlashDecoding* 沿序列轴把漫长的 *KV* 上下文 $N_{\text{KV}}$ 切分到多个 *CTAs* 上——即 *Split-KV*——跨全部 132 个 *SMs* 并行计算局部 $(O_i^{(s)}, m_i^{(s)}, \ell_i^{(s)})$，最后接一个微小的 *logsumexp* 加权归约 *kernel*。）*

```mermaid
flowchart TD
    Q_Load["CTA 分配 Q_i 分块 (Br x d): 从 HBM 一次性加载 Q_i"] --> Init["初始化寄存器: O_tilde = 0, m = -inf, ell = 0"]
    Init --> LoopStart{"还有更多 K_j, V_j 分块? (因果检查: j*Bc <= max_q_row)"}
    LoopStart -->|"是"| LoadKV["异步预取 K_j, V_j (Bc x d) 进 XOR-Swizzled SRAM"]
    LoadKV --> Gemm1["Tensor Core MMA: S_ij = (Q_i @ K_j^T) * (log2_e / sqrt_d)"]
    Gemm1 --> Mask["施加 Causal / Padding 掩码 (-inf)"]
    Mask --> OnlineMax["m_new = max(m_old, rowmax(S_ij)); alpha = exp2(m_old - m_new)"]
    OnlineMax --> OnlineExp["P_tilde = exp2(S_ij - m_new); ell_new = alpha * ell_old + rowsum(P_tilde)"]
    OnlineExp --> RescaleO["O_tilde = alpha * O_tilde + P_tilde @ V_j (将 P_tilde 转为 BF16/FP8)"]
    RescaleO --> LoopStart
    LoopStart -->|"否 (循环结束)"| FinalDiv["尾声单次除法: O_i = O_tilde / ell_new"]
    FinalDiv --> StoreHBM["将 O_i (Br x d) 合并写回 HBM 一次"]
```

---

## 4. *Hopper*（H100/H200）上的 *FlashAttention-3*

尽管 *FA-2* 做出了上述改进，在 **NVIDIA H100 SXM5** 上对 *FA-2* 进行基准测试却显示其 *Tensor Core* 利用率**仅约 35%（989 TFLOP/s *BF16* 峰值中仅跑出约 350 TFLOP/s）**，而在 *FP8* 下扩展性甚至更差。为什么？
1. **同步的 *MMA–Softmax* 串行化：** 在 *FA-2* 中，所有 *warps* 同步交替执行：计算 `QK^T` -> 在 *warps* 执行 *SFU* `exp2f` 时停滞 *Tensor Cores* -> 计算 `PV` -> 在等待 `cp.async` *KV tiles* 时停滞 *Tensor Cores*。
2. **闲置的 *Hopper* 硅片特性：** *FA-2* 使用的是 Ampere 的 `cp.async` + `mma.sync`，而非 Hopper 异步的 ***TMA*（*Tensor Memory Accelerator*）**与 ***WGMMA*（*Warpgroup* 矩阵乘累加，`wgmma.mma_async`）**。

***FlashAttention-3***（Shah 等，2024）围绕三项 Hopper 硬件创新原生重构了 *kernel*，实现了 **75–85% 的利用率（*BF16* 下约 740–840 TFLOP/s，*FP8* 下突破 1.2 PFLOP/s）**。

### 1. *Warp-Specialization*（生产者-消费者架构）

*FA-3* 不再让所有 *warps* 执行相同的工作（同构 *SIMT*/*SPMD*），而是将一个 384 线程的 *CTA* 划分为 **3 个专职 *Warpgroups***（每 *warpgroup* 128 线程 = 4 个 *warps*）。从概念上讲，这对应于 Python 中的生产者-消费者流水线：一名专职 I/O 工作者将即将到来的 *tiles* 预取到共享环形缓冲区中，而两名计算工作者则在 *Tensor Core* 矩阵数学与 *SFU softmax* 之间交替推进，永不因数据搬运而停顿：

* **1 个生产者 *Warpgroup*（128 线程）：**
  * 执行零数学指令！运行轻量级循环，发射 ***TMA* `cp.async.bulk.tensor`** 命令将 $K_j, V_j$ *tiles* 从 *HBM* 拉入环形 *SRAM* 缓冲区，并通过硬件 **`mbarrier`** 对象（`mbarrier.arrive.expect_tx`）同步。
  * 使用 Hopper 的动态寄存器重分配指令 **`setmaxnreg.dec.sync.aligned`** 将自身的寄存器预算削减至仅仅 **~24–40 寄存器/线程**，**把释放出的寄存器捐赠给消费者 *warpgroups***！

* **2 个消费者 *Warpgroups*（256 线程）：**
  * 使用 **`setmaxnreg.inc.sync.aligned`** 认领高达 **232–240 寄存器/线程**，在保存庞大的 $O_i$ *FP32* 累加器的同时彻底杜绝溢出。
  * 等待 *TMA* `mbarrier` 奇偶校验位就绪，然后直接对着 $K_j, V_j$ 的 *SRAM* 描述符发射 **`wgmma.mma_async`**（$B$ 操作数甚至无需 `ldmatrix` 进寄存器！）。

### 2. *WGMMA* 与 *Softmax* 的异步 *Ping-Pong* 重叠

由于 `wgmma.mma_async` 在 *Tensor Core* 流水线上异步运行，此时该 *warpgroup* 的 *CUDA*/*SFU* 核心是空闲的，因此 *FA-3* 让 **2 个消费者 *Warpgroups* 采用交错 *Ping-Pong* 调度**（通过 `bar.sync` / 命名屏障强制同步）：

* **阶段 A：** 消费者 *Warpgroup 1* 占用 *Tensor Cores*（执行 $Q K_j^T$ 与 $P V_j$ 的 `wgmma`），与此同时，消费者 *Warpgroup 2* 在自己的 $Q$ *tile* 上并发运行繁重的 *SFU Online Softmax*（`MUFU.EX2`、`FADD`、`FMUL`）！
* **阶段 B：** 角色互换——*Warpgroup 2* 在 *Tensor Cores* 上跑 `wgmma`，而 *Warpgroup 1* 在 *SFUs* 上跑 *Softmax*！

此外，在单个 *warpgroup* 内部，***intra-warpgroup pipelining*** 将第 $j$ 步 $P_{j} V_{j}$ 的 `wgmma` 与第 $j+1$ 步 $S_{j+1}$ 的 `exp2f` *softmax* 同时重叠执行，把约 15–25% 的非矩阵乘 *SFU* 延迟完全隐藏在 *Tensor Core* 执行背后。

```mermaid
sequenceDiagram
    participant TMA as "Producer Warpgroup (TMA + mbarrier)"
    participant SRAM as "环形 SRAM Ring Buffer"
    participant WG1 as "Consumer Warpgroup 1 (WGMMA + SFU)"
    participant WG2 as "Consumer Warpgroup 2 (WGMMA + SFU)"

    Note over TMA,WG2: "setmaxnreg: Producer 降至 40 寄存器, Consumers 扩增至 232 寄存器"
    TMA->>SRAM: "TMA cp.async.bulk(K_0, V_0 -> Stage 0)"
    TMA-->>WG1: "mbarrier arrive (Stage 0 就绪)"
    TMA->>SRAM: "后台执行 TMA cp.async.bulk(K_1, V_1 -> Stage 1)"

    par "Ping-Pong 执行重叠"
        WG1->>SRAM: "在 Tensor Cores 上执行 wgmma.mma_async(S_0 = Q_1 @ K_0^T)"
    and
        WG2->>WG2: "对上一个 tile 执行 SFU Online Softmax (exp2f + rescale)"
    end

    Note over WG1,WG2: "命名屏障交换: Tensor Cores vs SFUs"
    par "翻转 Ping-Pong 角色"
        WG1->>WG1: "SFU Online Softmax (S_0 -> P_0, 更新 m, ell, alpha)"
    and
        WG2->>SRAM: "在 Tensor Cores 上执行 wgmma.mma_async(Q_2 @ K_0^T)"
    end

    WG1->>SRAM: "执行 wgmma.mma_async(O_1 += P_0 @ V_0)，同时 TMA 预取 K_2, V_2"
```

### 3. 基于 *Hadamard* 变换的分块 *FP8* 非相干处理

Hopper 的 *FP8 Tensor Cores*（`e4m3`）将峰值 *FLOP/s* 从 989 TFLOP/s（*BF16*）翻倍至 **1,979 TFLOP/s**。然而，朴素地在 *FP8* 下运行 *FlashAttention* 会导致严重的 *perplexity* 退化：
* *FP8 E4M3* 仅有 **3 个尾数位**（量化步长约 $12.5\%$）且动态范围狭窄（$\max = 448$）。
* *Transformer* 的 $Q, K, V$ 激活展现出**结构化的通道级离群值（*structured channel-wise outliers*）**（特定头维度的幅值比相邻维度大 10x–50x）。由单个离群值决定的全局或分块缩放因子会把所有正常数值压扁成零或次正规数。
* 此外，*FP8* 下的 `wgmma` 要求 `P @ V` 中的 $V$ 采用 $K$-连续（`[d, B_c]`）布局，这就需要在 *SRAM* 内对 $V$ 进行转置（由 *TMA* 或寄存器置换 / `stmatrix` 无缝完成）。

*FlashAttention-3* 通过两项技术解决 *FP8* 精度损失：
1. **分块量化缩放（*Block-Wise Quantization Scaling*）：** 不再为整个张量使用单个全局缩放因子，每个 *SRAM tile* $(Q_i, K_j, V_j)$ 都携带自己的每块 *FP32* 反缩放因子，并在 $Q K^T$ 与 $P V$ 尾声中干净地应用在寄存器内。
2. **通过随机 *Hadamard* 变换进行非相干处理（*Incoherent Processing*）：** 在将 $Q$ 和 $K$ 量化至 *FP8* 之前，将两者乘以一个随机正交 *Hadamard* 矩阵 $H = D \cdot H_d$（其中 $H_d$ 为元素为 $\pm 1/\sqrt{d}$ 的归一化 *Walsh-Hadamard* 矩阵，$D$ 为随机 *Rademacher* 符号 $\pm 1$ 构成的对角矩阵）：
   $$\tilde{Q} = Q H, \qquad \tilde{K} = K H$$
   因为 $H$ 是正交矩阵（$H H^T = I$），精确点积**在数学上完全不变**：
   $$\tilde{Q} \tilde{K}^T = (Q H)(K H)^T = Q (H H^T) K^T = Q K^T$$
   物理上，乘以 $H$ 将离群尖峰均匀涂抹到全部 $d$ 个坐标上（将离群峰值幅度降低约 $O(\sqrt{d})$，例如 $d=128$ 时降低约 $11\times$）。最关键的是，**快速 *Walsh-Hadamard* 变换（*FWHT*）**利用蝶形 *warp* 洗牌（`shfl.sync.bfly`）在寄存器内部以 $O(d \log d)$ 次加减法直接完成，完全不需要任何 $d \times d$ 矩阵乘法——在将 *FP8* 注意力 *RMSE* 削减 **~2.6x** 的同时，依然在 H100 上保持 **>1.2 PFLOP/s** 的算力！

---

## 页面导航

* **上一篇：** [03 — Operator Fusion 与 CUDA Graphs](./03-operator-fusion-and-cuda-graphs.md)
* **目录：** [关卡 8 概览](./README.md)
* **下一篇：** [05 — Profiling 与 Roofline 分析](./05-profiling-and-roofline-analysis.md)
