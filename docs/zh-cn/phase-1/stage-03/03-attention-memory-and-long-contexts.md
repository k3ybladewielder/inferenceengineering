# 03. 注意力显存与长上下文

[← 02. KV Cache 数学计算](./02-kv-cache-mathematics.md) | [关卡 3 概览](./README.md) | [下一篇：04. Mixture-of-Experts 架构 →](./04-mixture-of-experts-architectures.md)

处理数万甚至数十万 *tokens* 的提示词会撞上两堵截然不同的显存墙：提示词处理阶段在注意力内部生成的临时得分表，以及词元生成阶段不断膨胀的历史缓冲区。本文档阐述这两大瓶颈背后的精确数学原理，以及使长上下文推理成为可能的算法——*tiling*、*online softmax*、位置缩放与滑动窗口。

---

## 核心概念与术语

以下概念按依赖顺序排列，确保后面的定义仅建立在前面的基础之上：

* ***Token*、序列长度（$N$ 或 $S$）与 *Batch Size*（$B$）：** ***token*** 是文本的基本单位；$N$（或 $S$）是序列中的 *token* 数量；$B$ 是同时处理的序列数。
* **自注意力（$Q, K, V$，$d_{\text{head}}$）、因果掩码（$M_{\text{causal}}$）与 *Softmax*：** 每个注意力头将查询（$Q$）与键（$K$）矩阵相乘得到原始得分 $S = QK^T / \sqrt{d_{\text{head}}}$，施加**因果掩码** $M_{\text{causal}}$（将未来位置 $j > i$ 设为 $-\infty$），应用 ***softmax***（将得分转换为总和为 $1$ 的正权重），再乘以值（$V$）生成输出 $O = PV$。
* **渐近记号（$O(\cdot)$、$\Theta(\cdot)$）与二次方（$O(N^2)$）复杂度：** $O(N^2)$ 表示显存或计算量随序列长度 $N$ 的平方增长（$N$ 翻倍则开销变为四倍）；$\Theta(\cdot)$ 表示增长的紧确上下界。
* ***HBM*（高带宽内存，如 *HBM3*）、*VRAM* 与 *OOM*：** ***HBM*** 是 GPU 主片外显存（***VRAM***，例如 H100 上为 80 GB）。超出其容量会引发 ***OOM*（显存溢出）**崩溃。
* ***SRAM*（片上共享内存）与 *SM*（流式多处理器）：** 直接构建在每个 GPU 计算模块（***SM***，例如 H100 上每 *SM* 约 ~228 KB）内部的极小、超高速存储器。
* **GPU *Kernel*、*GEMM* 与 *Kernel Fusion*：** ***kernel*** 是在 GPU 上发射的函数。***GEMM*** 是通用矩阵-矩阵乘法。***Kernel fusion*（算子融合）**将多个连续步骤合并进单个 *kernel*，使中间结果留在 *SRAM* 中而不必反复往返 *HBM*。
* ***Tiling* 与 *FlashAttention*：** ***Tiling*（分块）**将 $Q, K, V$ 切分为能够装入 *SRAM* 的小块（$B_r, B_c$）。***FlashAttention*** 利用分块仅使用 $O(N)$ 的 *HBM* 显存而非 $O(N^2)$ 即可算出精确注意力。
* ***Online Softmax*：** 一种流式方法，通过追踪运行中的行最大值 $m_i$ 并用 $\alpha = \exp(m_i^{(j-1)} - m_i^{(j)})$ 重缩放先前的部分和，在单遍遍历 $K, V$ 分块的过程中算出精确 *softmax*。
* ***RoPE*（旋转位置编码）、频率（$\theta_i$）、波长（$\lambda_i$）与 *Perplexity*：** ***RoPE*** 通过将二维向量分量对旋转角度 $m\theta_i$ 来编码 *token* 位置 $m$，其中 $\theta_i$ 是旋转**频率**，而 $\lambda_i = 2\pi / \theta_i$ 是其**波长**（完成一次完整 $2\pi$ 旋转所需的 *tokens* 数）。***Perplexity*（困惑度）**衡量模型在文本上的预测误差（越低越好；数值骤飙意味着质量崩塌）。
* ***RoPE* 缩放（$L_{\text{train}}$，$s = L_{\text{target}} / L_{\text{train}}$）：*Linear PI*、*NTK-Aware* 与 *YaRN*：** 将模型扩展到超出其训练长度 $L_{\text{train}}$ 达 $s$ 倍的方法：
  * **线性位置插值（*Linear PI*）：** 将位置除以 $s$，强行压缩进 $[0, L_{\text{train}}]$。
  * ***NTK-Aware* 缩放：** 增大 *RoPE* 底数 $\theta_{\text{base}}$，使快速旋转（局部）维度保持原样，而缓慢旋转（长程）维度按比例拉伸。
  * ***YaRN*（*Yet another RoPE extensioN*）：** 按波长分频段混合缩放（“*NTK-by-parts*”），并调整注意力**温度** $t$ 以在更长上下文中保持得分锐度。
* ***Prefill*、*Decode*、*TTFT*、*KV Cache* 与激活值（*Activations*）：** ***Prefill*** 并行处理全部 $N$ 个 *prompt tokens*（决定 ***TTFT***，首字延迟）；***Decode*** 每步生成 1 个 *token* 并读取 ***KV Cache***（保存过去 *tokens* 的 $K, V$ 向量）。**激活值**是每层的临时张量（如 ***SwiGLU MLP*** 的 $d_{\text{ffn}}$ 缓冲区），每层用完即弃。
* **抢占（*Preemption*）、*KV* 逐出（*KV Eviction*）与 CPU 卸载（*CPU Offloading*）：** 当并发 *KV Caches* 超出 *VRAM* 时引擎采取的兜底动作：暂停请求（***preemption***）、丢弃其缓存的 KV 块（***eviction***），或将其拷贝至较慢的 CPU RAM（***offloading***）。
* **滑动窗口注意力（*SWA*, *Sliding Window Attention*）、环形缓冲区（*Ring Buffer*）与感受野（*Receptive Field*）：** ***SWA*** 使用固定大小的循环**环形缓冲区**，限制每个 *token* 仅关注最近的 $W$ 个 *tokens*。跨越 $L$ 个堆叠层，信息依然能在 $L \times W$ 个 *tokens* 的**感受野**内传播。
* **注意力汇（*Attention Sinks*, *StreamingLLM*）与 `<bos>` *Token*：** 由于 *softmax* 权重总和必须为 $1$，注意力头会将未使用的概率质量倾倒在最开始的几个 *tokens*（如 `<bos>` 序列起始符）上，称为 ***attention sinks***。将最初的 $k_{\text{sink}}$ 个 *tokens* 固定保留在滑动窗口旁可防止长流式生成时质量崩塌。

---

## 1. 二次方 $O(N^2)$ 注意力复杂度 vs. 显存线性化

在 *Prefill*（或训练）期间，自注意力对每个头接收矩阵 $Q, K, V \in \mathbb{R}^{N \times d_{\text{head}}}$（序列长度为 $N$）并计算：

$$S = \frac{Q K^T}{\sqrt{d_{\text{head}}}} \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S + M_{\text{causal}}) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d_{\text{head}}}$$

在标准 PyTorch 代码（`scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_h); P = torch.softmax(scores + mask, dim=-1); O = P @ V`）中，每一行都会发射一个独立的 GPU *kernel*，从 ***HBM***（片外 *VRAM*）读取输入并将完整的中间张量写回 *HBM*。随着序列长度 $N$ 增长，这制造了**两个截然不同的二次方瓶颈**：

1. **二次方计算量（$O(N^2 d)$ *FLOPs*）：**
   * $Q K^T$ 每个头需要 $2 N^2 d_{\text{head}}$ *FLOPs*。
   * $P V$ 每个头需要 $2 N^2 d_{\text{head}}$ *FLOPs*。
   * 加上因果掩码（跳过 $j > i$ 的上三角），跨越 $B$ 个序列和 $n_q$ 个头的精确注意力 *FLOPs* 为：
     $$\text{FLOPs}_{\text{causal\_attn}} \approx 2 \cdot B \cdot n_q \cdot N^2 \cdot d_{\text{head}}$$
   * 即使采用 $O(N)$ 显存算法，精确注意力的**计算量依然是 $O(N^2)$**（这就是为何一旦 $N$ 变得极大，如 $128\text{k}\to 1\text{M}$，*Prefill TTFT* 仍呈平方级增长）。

2. **二次方 *HBM* 显存物化（$O(N^2)$ 字节）：**
   * 标准（“朴素”）注意力执行三个分离的 *kernels*，迫使 GPU 在 *HBM* 中分配并写出两个庞大的 `[B, n_q, N, N]` 得分矩阵，尽管最终输出 $O$ 仅仅只有 `[B, n_q, N, d_head]`：
     1. *GEMM* 将 $S \in \mathbb{R}^{B \times n_q \times N \times N}$ 写入 *HBM*。
     2. *Softmax* 从 *HBM* 读取 $S$ 并将 $P \in \mathbb{R}^{B \times n_q \times N \times N}$ 写入 *HBM*。
     3. *GEMM* 从 *HBM* 读取 $P$ 和 $V$ 并将 $O$ 写入 *HBM*。
   * 看看仅为 Llama-3 8B（$n_q = 32$，BF16 = 2 字节，$B = 1$）**单个层**物化 $S$ 和 $P$ 所需的 *HBM* 显存占用：
     $$\text{Bytes}(S) = 1 \times 32 \times N^2 \times 2 = 64 N^2\text{ bytes}$$
     * 在 $N = 8{,}192$ 时：光 $S$ 就要 $64 \times 8192^2 = 4.00\text{ GiB}$（$4.29\text{ GB}$）（加上 $4.00\text{ GiB}$ 的 $P$ = **$8.0\text{ GiB}$**）！
     * 在 $N = 32{,}768$ 时：光 $S$ 就要 $64 \times 32768^2 = 64.00\text{ GiB}$（$68.72\text{ GB}$）（在 80 GB H100 上**瞬间 *OOM***）！
     * 在 $N = 131{,}072$ 时：每层需要 $64 \times 131072^2 = \mathbf{1{,}024\text{ GiB}\ (1.10\text{ TB})}$！

### 1.1 通过 *Tiling* 与 *Online Softmax* 实现显存线性化（$O(N)$）

***FlashAttention***（Dao 等人，2022/2023）彻底消除了 $O(N^2)$ 的 *HBM* 分配，在计算出**完全精确**的数学注意力输出（零近似）的同时，将 *HBM* 注意力显存降至 **$O(N)$**。

它通过将 $QK^T$、掩码、*softmax* 与 $PV$ 融合进**单个 GPU *kernel*** 来实现：在高速片上 ***SRAM*（*Shared Memory*，H100 上每 *SM* 约 ~228 KB）**内部，将 $Q$ 切分为大小为 $B_r$ 的行块，将 $K, V$ 切分为大小为 $B_c$ 的列块——自始至终绝不将 $S$ 或 $P$ 写入 *HBM*。

为什么不能朴素地直接分块计算 `torch.softmax`？因为标准 *softmax* 需要对长度为 $N$ 的整行进行两遍扫描：第一遍找出全局行最大值 $m = \max_j(s_j)$（为了数值稳定性，防止 `exp` 上溢）与全局分母 $\ell = \sum_j e^{s_j - m}$；第二遍用 $\ell$ 去除每一个 $e^{s_j - m}$，然后再乘以 $V_j$。***Online Softmax***（Milakov & Gimelshein，2018）通过将 *softmax* 改写为跨越 $K, V$ 分块 $j = 1, \dots, T_c$ 的流式单遍递推解决了这一问题：每当新分块出现更大的最大值 $m_i^{(j)}$ 时，我们只需将先前累加的和 $\ell_i^{(j-1)}$ 与输出 $O_i^{(j-1)}$ 乘以精确的修正因子 $\alpha = \exp(m_i^{(j-1)} - m_i^{(j)})$，将它们重缩放至新最大值的坐标系中即可。

对于给定的 $Q$ 分块 $Q_i \in \mathbb{R}^{B_r \times d_h}$，在寄存器/*SRAM* 中初始化运行状态：
$$m_i^{(0)} = -\infty, \qquad \ell_i^{(0)} = 0, \qquad O_i^{(0)} = 0$$

对于加载进 *SRAM* 的每一个 $K_j, V_j \in \mathbb{R}^{B_c \times d_h}$ 分块：
1. 在 *SRAM*/*Tensor Cores* 中计算局部分块得分：$S_{i,j} = Q_i K_j^T / \sqrt{d_h}$（施加因果掩码）。
2. 计算分块局部行最大值：$\tilde{m}_{i,j} = \text{rowmax}(S_{i,j})$。
3. 更新全局运行最大值：$m_i^{(j)} = \max\!\left(m_i^{(j-1)},\; \tilde{m}_{i,j}\right)$。
4. 计算未归一化的局部指数：$\tilde{P}_{i,j} = \exp\!\left(S_{i,j} - m_i^{(j)}\right)$ 与局部行和 $\tilde{\ell}_{i,j} = \text{rowsum}(\tilde{P}_{i,j})$。
5. 使用修正因子 $\alpha = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right)$ 重缩放先前的分母与累加器：
   $$\ell_i^{(j)} = \alpha \cdot \ell_i^{(j-1)} + \tilde{\ell}_{i,j}$$
   $$O_i^{(j)} = \text{diag}(\alpha) \cdot O_i^{(j-1)} + \tilde{P}_{i,j} V_j$$

在最后一个 $K_{T_c}, V_{T_c}$ 分块处理完毕后，执行一次归一化并将 $O_i = \text{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}$ 写回 *HBM*。

**最终复杂度：**
* ***HBM* 显存占用：** $Q, K, V, O$ 仅需 $O(N \cdot d_{\text{head}})$，若需 log-sum-exp 统计量则外加 $O(N)$——完全与 $N^2$ 无关！
* ***HBM* I/O 流量：** 从 $\Theta(N d + N^2)$ 次读写骤降至 $\Theta\!\left(\frac{N^2 d^2}{M_{\text{SRAM}}}\right)$ 次读取（因为 $K, V$ 分块流经 *SRAM* 而无需让 $S, P$ 往返 *HBM*），在实现 $O(N)$ 显存的同时带来 $3\times\text{--}9\times$ 的挂钟时间提速。

```mermaid
flowchart LR
    subgraph Naive["朴素注意力: O(N^2) HBM"]
        N1["HBM: 读取 Q, K"] --> N2["计算 S = Q K^T"]
        N2 --> N3["HBM 写入 S (N x N)"]
        N3 --> N4["HBM 读取 S -> Softmax -> HBM 写入 P (N x N)"]
        N4 --> N5["HBM 读取 P, V -> O = P V -> HBM 写入 O"]
    end

    subgraph Tiled["FlashAttention 分块 Online Softmax: O(N) HBM"]
        T1["HBM: 加载 Q_i 块至 SRAM"] --> T2["循环 j: 流式加载 K_j, V_j 块至 SRAM"]
        T2 --> T3["SRAM: S_ij = Q_i K_j^T"]
        T3 --> T4["SRAM: 更新运行最大值 m_i, 求和 l_i, 重缩放 O_i"]
        T4 -->|"下一个 K_j, V_j 分块"| T2
        T4 -->|"所有分块完成"| T5["HBM 写入最终归一化的 O_i (N x d)"]
    end
```

---

## 2. 用于长上下文外推的 *RoPE* 缩放

现代 LLM（Llama、Mistral、Qwen、DeepSeek）通过**旋转位置编码（*RoPE*）**而非可学习的绝对位置表来编码 *token* 位置。对于位于 *token* 位置 $m$ 的二维子空间 $(x_{2i}, x_{2i+1})$，*RoPE* 将向量旋转角度 $m \theta_i$：

$$R_{\Theta, m}^{(i)} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \qquad \theta_i = \theta_{\text{base}}^{-2i / d_{\text{head}}}$$

其中 $i \in \{0, 1, \dots, d_{\text{head}}/2 - 1\}$，且 $\theta_{\text{base}}$ 通常为 $10{,}000$（Llama-2）、$500{,}000$（Llama-3）或 $1{,}000{,}000$（Qwen2.5）。

### 为何超出 $L_{\text{train}}$ 时外推会失效
把 *RoPE* 中的每一对二维分量 $(x_{2i}, x_{2i+1})$ 想象成一根以角速度 $\theta_i$ 旋转的时钟指针。低索引维度（$i = 0, 1, \dots$）像秒针一样飞速旋转，在短短一段提示词内就能转完许多个完整的 $2\pi$ 圆周，使模型得以区分相邻的 *tokens*。
* 高索引维度（$i \approx d_{\text{head}}/2$）具有极小的频率 $\theta_i$（长波长 $\lambda_i = 2\pi / \theta_i \gg L_{\text{train}}$）——它们像时针一样缓慢转动。在最长为 $L_{\text{train}}$（例如 $4{,}096$）的预训练期间，这些维度仅仅转过一段狭窄的弧度 $[0, L_{\text{train}} \theta_i]$——从未经历过完整的 $2\pi$ 周期。
* 在 $m > L_{\text{train}}$ 处进行推理会把这些慢速维度推入模型从未见过的相位角，导致注意力点积发散，*perplexity* 在超过 $L_{\text{train}}$ 后瞬间爆炸。

三种数学缩放方法可将上下文长度扩展 $s = L_{\text{target}} / L_{\text{train}}$ 倍：

| 方法 | 数学变换 | 物理直觉与权衡 |
| :--- | :--- | :--- |
| **线性位置插值（*Linear PI*）** | $m' = \frac{m}{s} \iff \theta'_i = \frac{\theta_i}{s}$ | 将所有位置均匀压缩进 $[0, L_{\text{train}}]$。修复了低频外推，**但**压缩了高频维度（$i \approx 0$）的相位间距，使相邻 *tokens* 挤在一起，除非经过重度微调否则会削弱局部细粒度注意力。 |
| ***NTK-Aware* 缩放** | $\theta'_{\text{base}} = \theta_{\text{base}} \cdot s^{\frac{d}{d - 2}}$ | 增大 *RoPE* 底数而非线性缩放 $m$。高频分量（$i=0, \theta'_0 = 1$）保持**原封不动**，保留了局部 *token* 顺序，而低频分量（$i \approx d/2$）按 $\approx s^{-1}$ 缩小，避免了外推。 |
| ***YaRN*（*Yet another RoPE extensioN*）** | 分频段插值 $\gamma(r_i)$ + 注意力温度 $t$ | 认识到 *NTK* 对中频仍略有过度压缩。按波长比 $r_i = L_{\text{train}} / \lambda_i$ 切分维度（“*NTK-by-parts*”）：高频不缩放（$\gamma=1$），低频线性插值（$\gamma=0$），中频平滑混合。在 *softmax* 前增加 *logit* 温度缩放 $\sqrt{1/t} = 0.1 \ln(s) + 1$，以抵消长上下文中的熵扩散。 |

*（在 Llama-3.1 中，Meta 使用 *YaRN/NTK-by-parts* 变体配合 $\theta_{\text{base}} = 500{,}000, s = 8$，干净地将 $8\text{k} \to 128\text{k}$；DeepSeek-V3 则在其解耦 *RoPE* 键 $k_t^R$ 上应用带 $m_{\text{scale}}$ *logit* 温度调整的 *YaRN*。）*

---

## 3. 为何长上下文 *Decode* 期间 *KV Cache* 主导激活显存

在对 $N$ 个 *tokens* 进行 ***Prefill*** 期间，瞬时激活值（$X$、*MLP* 中间态 $3 \times N \times d_{\text{ffn}}$）非常庞大，因为 $M = N$，不过 *FlashAttention* 将注意力中间态压在了 $O(N)$。

然而在 ***Decode*** 期间，模型每步仅处理 $M = B$ 个 *tokens*（每个序列 $1$ 个 *token*）。对比 **Llama-3 8B（$B = 8, S = 65{,}536$，BF16）**在 *Decode* 期间 *VRAM* 中的两类显存消耗者：
1. **瞬时层激活显存：**
   * 输入/输出隐藏状态：$8 \times 1 \times 4096 \times 2\text{ B} = 64\text{ KiB}$。
   * 最大瞬时张量（*SwiGLU* 中间态 $d_{\text{ffn}} = 14336$）：$8 \times 1 \times 14336 \times 2\text{ B} = 224\text{ KiB}$。
   * 总瞬时 *decode* 激活缓冲：**$< 5\text{ MiB}$**（逐层复用）。
2. **持久化 *KV Cache* 显存：**
   * $8 \times 65{,}536 \times 128\text{ KiB/tok} = \mathbf{64.00\text{ GiB}\ (68.72\text{ GB})}$！

在长上下文 *decode* 期间，*KV Cache* 比瞬时激活张量大出 **13,000 倍以上**，并严格按 **$O(B \cdot S)$** 线性增长。即使只有单个请求（$B=1$），多轮智能体或编程会话的每一轮都会向 *KV Cache* 追加数千 *tokens* 的工具输出和代码文件，直到 *HBM* 耗尽。

```mermaid
sequenceDiagram
    participant User as "多轮 Agent 客户端"
    participant Engine as "推理引擎"
    participant VRAM as "GPU HBM3 显存池 (60 GiB KV 预算)"

    Note over VRAM: Llama-3 8B GQA = 128 KiB/token (8192 tok = 1.0 GiB)
    User->>Engine: 第 1 轮: System Prompt + 代码库 (16k tokens)
    Engine->>VRAM: 分配 16k KV 块 (已用 2.0 GiB / 剩余 58.0 GiB)
    Engine-->>User: 助手第 1 轮回复 (2k tokens -> 总计 18k, 2.25 GiB)

    User->>Engine: 第 2 轮: 工具输出 + 仓库 Diff (46k 新 tokens -> 总计 64k)
    Engine->>VRAM: 分配 46k KV 块 (已用 8.0 GiB / 剩余 52.0 GiB)
    Engine-->>User: 助手第 2 轮回复 (4k tokens -> 总计 68k, 8.5 GiB)

    Note over Engine,VRAM: 并发负载尖峰: 7 个类似的 68k 会话同时抵达
    Engine->>VRAM: 尝试驻留 B = 8 个会话 x 68k tokens
    VRAM-->>Engine: 需分配 68.0 GiB > 60.0 GiB KV 预算 -> VRAM 耗尽!
    Engine->>Engine: 触发 Preemption / KV 逐出 / Offloading 至 CPU RAM
```

---

## 4. 限制长上下文增长：滑动窗口注意力与 *Attention Sinks*

为了在流式或超长上下文负载中阻止 *KV Cache* 无界地按 $O(B \cdot S)$ 增长，常采用两种互补机制：

### 4.1 滑动窗口注意力（*SWA*, *Sliding Window Attention*）
* **机制：** 用于 Mistral 7B（$W = 4096$）、Gemma-2/3（局部 *SWA* 层与全局层交替）以及 Longformer。位置 $t$ 的每个 *token* **仅**关注最近的 $W$ 个 *tokens* $[t - W + 1, t]$。
* **显存上界：** 由于早于 $t - W$ 的 *tokens* 绝不会被后续层或后续步骤再次查询，每个 *SWA* 层的 *KV Cache* 可实现为固定长度 $W$ 的**环形缓冲区（*ring buffer*）**：
  $$\text{KV Cache per SWA Layer} = O(B \cdot W) \quad (\text{当 } S > W \text{ 时关于 } S \text{ 为常数})$$
* **堆叠感受野：** 跨越 $L$ 个堆叠的 *Transformer* 层，信息依然能以每层 $W$ 个 *tokens* 的速率向后传播，产生 **$L \times W$** *tokens* 的理论有效感受野（例如 Mistral 7B 为 $32 \times 4096 = 131{,}072$ *tokens*），不过超过 $W$ 后的逐字精确检索保真度会有所衰减。
* **全局 + *SWA* 混合模式：** Gemma-2/3 和 Command-A 等模型交替排布（例如 5 个 $W = 512\text{--}4096$ 的局部 *SWA* 层配 1 个全局全上下文层），在保留精确大海捞针检索能力的同时将总 *KV Cache* 占用削减 $4\times\text{--}6\times$。

### 4.2 *Attention Sinks*（*StreamingLLM*）
在一个用全因果注意力训练的模型上，朴素的滑动窗口逐出策略会在第 $0$ 个 *token*（通常是 `<bos>` 或最开始的几个 *tokens*）被踢出窗口的瞬间灾难性崩溃：*perplexity* 从 $\sim 5$ 飙升至 $> 1000$。

**为何会出现 *Attention Sinks*（Xiao 等人，2023）：**
*Softmax* 要求在键 $1 \dots t$ 上的注意力权重之和必须严格等于 $1.0$：$\sum_{j=1}^t P_{t,j} = 1$。每当某个注意力头在当前上下文中找不到相关语义匹配（一个“无操作 *no-op*”头）时，它仍然必须把概率质量倾倒到某个地方。由于最初的几个 *tokens*（$j \in \{0, 1, 2, 3\}$）在因果预训练中对**每一个**后续 *token* 都可见，模型便学会了往这些初始 *tokens* 上推高巨大的偏置得分，让它们充当概率垃圾回收站——尽管承载的语义内容微乎其微，却常常吸走超过 $>50\%\text{--}90\%$ 的总 *softmax* 注意力权重。

* **朴素逐出的失效模式：** 一旦 $t > W$ 时 *token* $0$ 被逐出，分母 $\sum e^{s_j}$ 就会骤降，将原本的“*no-op*”质量重新分配给窗口内的随机内容 *tokens*，破坏每一层的残差流。
* ***Attention Sink* 解法：** 将最初的 $k_{\text{sink}}$ 个初始 *tokens*（通常 $k_{\text{sink}} = 4$）永久钉死在 *KV Cache* 中，再加上最近的 $W$ 个 *tokens* 滑动窗口（为缓存条目分配相对 *RoPE* 位置 $[0, 1, \dots, k_{\text{sink}}+W-1]$ 而非其绝对流位置，从而确保 *RoPE* 绝不外推）：
  $$\text{Cached KV Indices at step } t = \{0, 1, \dots, k_{\text{sink}}-1\} \;\cup\; \{t - W + 1, \dots, t\}$$
  这将显存严格限定在 $O(B \cdot (k_{\text{sink}} + W))$ 的常数水平，同时在 $4\text{M}+$ 个流式 *tokens* 上保持稳定的 *perplexity*。

---

**页面导航：** [← 02. KV Cache 数学计算](./02-kv-cache-mathematics.md) | [关卡 3 概览](./README.md) | [下一篇：04. Mixture-of-Experts 架构 →](./04-mixture-of-experts-architectures.md)
