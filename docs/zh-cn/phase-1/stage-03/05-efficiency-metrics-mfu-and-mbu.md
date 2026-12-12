# 05. 效率指标：*MFU* 与 *MBU*

[← 04. Mixture-of-Experts 架构](./04-mixture-of-experts-architectures.md) | [关卡 3 概览](./README.md) | [完整教学大纲](../../syllabus.md)

衡量一个推理引擎究竟有多快，对提示词处理与词元生成需要采用不同的标尺。本文档拆解一个 *Transformer* 层内部的每一个子操作，严格定义 ***MFU*** 与 ***MBU***，并在一张 NVIDIA H100 上完成一次完整的端到端硬件审计演练。

---

## 核心概念与术语

以下概念按依赖顺序排列，确保后面的定义仅建立在前面的基础之上：

* ***Token*、*Batch Size*（$B$）、上下文长度（$S_p, S_{\text{ctx}}$）与激活 *Tokens*（$M$）：** ***token*** 是文本的基本单位。$B$ 是并发请求数；$S_p$ 是 *prompt* 的 *token* 长度；$S_{\text{ctx}}$ 是已缓存的上下文长度；$M$ 是单次前向传播中的总激活 *token* 数（*Prefill* 时 $M = B \cdot S_p$，*Decode* 时 $M = B$）。
* ***Transformer Decoder* 层与维度（$d, n_q, n_{kv}, d_h, d_{\text{ffn}}, V$）：** 隐藏宽度为 $d$（$d_{\text{model}} = n_q \cdot d_h$）的一层，包含 $n_q$ 个 Query 头、$n_{kv}$ 个 Key/Value 头（在 ***GQA*** 或 ***MQA*** 下，分组比为 $G = n_q / n_{kv}$）、头宽度 $d_h$、***SwiGLU FFN***（使用 ***SiLU*** 激活与逐元素乘积 $\odot$ 的门控前馈网络）中间宽度 $d_{\text{ffn}}$，以及最终 **LM Head** 输出投影的词表大小 $V$。
* ***Prefill*、*Decode*、*TTFT* 与 *ITL*：** ***Prefill*** 并行处理所有 *prompt tokens*（决定 ***TTFT***，首字延迟）；***Decode*** 每步为每个请求生成 1 个 *token*（以 ***ITL***，词元间延迟衡量）。
* ***HBM*（高带宽内存，如 *HBM3* / *HBM3e*）与 *SRAM*：** ***HBM*** 是片外 GPU 主显存（H100 上为 $3.35\text{ TB/s}$；H200 上为 $4.8\text{ TB/s}$）；***SRAM*** 是 GPU 计算单元内部的高速片上存储器。
* ***KV Cache* 与 *FlashAttention*：** ***KV Cache*** 在 *HBM* 中保存过去的 Key 与 Value 向量。***FlashAttention*** 利用 *SRAM tiling* 计算精确注意力（$QK^T$、因果掩码、*softmax*、$PV$），而不把 $O(S_p^2)$ 的得分矩阵写入 *HBM*。
* **逐元素与归约算子（*RMSNorm*、*RoPE*、*Residual Adds*、*SiLU*）与算子融合（*Operator Fusion*）：** 轻量级非矩阵步骤——***RMSNorm***（归一化）、***RoPE***（旋转位置编码）、**残差相加（*Residual Adds*）**与 ***SiLU***。**算子融合**将它们并入邻近 *kernels*，使激活值留在 *SRAM*/寄存器中而无需往返 *HBM*。
* **数值精度（$b$ bytes/elem：*BF16*、*FP16*、*FP8*、*FP4*、*W4A16*）与 2:4 稀疏性：** ***BF16/FP16*** 占 2 字节；***FP8*** 占 1 字节；***FP4 / W4A16*** 以 4 比特（$0.5\text{ B}$）存储权重并搭配 16 位激活值。**2:4 结构化稀疏**是一种硬件模式，将每 4 个权重中的 2 个置零，以使名义峰值算力翻倍。
* ***FLOP*、*FLOPs*、*FLOP/s*、*Tensor Cores*（*MMA*）、*GEMM* 与 *Skinny GEMM*：** ***FLOP*** 是单次浮点运算；***FLOPs*** 是总运算数；***FLOP/s*** 是执行速率。***Tensor Cores*** 执行 ***MMA***（矩阵乘加）指令。***GEMM*** 是稠密矩阵-矩阵乘；***skinny GEMM*** 指 $M$ 很小的瘦长矩阵乘。
* **算术强度（$I$）、*Roofline* 模型、脊点（$I^*$）、*Compute-Bound* vs. *Memory-Bound*：** $I = \text{FLOPs}/\text{Bytes}_{\text{HBM}}$。***Roofline* 模型**将速度上限约束在 $\min(F_{\text{peak}}, I \cdot \text{BW}_{\text{peak}})$，二者交汇于**脊点** $I^* = F_{\text{peak}}/\text{BW}_{\text{peak}}$（H100 BF16 上为 $295.3\text{ FLOPs/B}$）。$I < I^*$ 的操作属于 ***memory-bound***；$I \ge I^*$ 属于 ***compute-bound***。
* ***MoE*（混合专家：$N_s, K, E, d_{\text{ffn}}^{\text{exp}}$）：** 带有 $N_s$ 个共享专家以及从 $E$ 个总专家中选出 $K$ 个激活路由专家的稀疏 *FFN* 层，其 *HBM* 权重读取随期望命中不同专家数 $\mathbb{E}[E_{\text{active}}(M)]$ 缩放。
* ***MFU*（模型 *FLOPs* 利用率）vs. *HFU*（硬件 *FLOPs* 利用率）：** ***MFU*** 是实测*有效最小模型 FLOP/s* 除以峰值硬件 *FLOP/s*（$F_{\text{peak}}$）。***HFU*** 还会把浪费掉的硬件 *FLOPs*（例如对不等长 **ragged batches** 做零填充，或计算被掩码遮住的上三角注意力）也算作在内。
* ***MBU*（模型带宽利用率）：** 实测所需最小 *HBM* 字节/秒（权重 + *KV Cache* + 边界激活值）除以峰值 *HBM* 带宽（$\text{BW}_{\text{peak}}$）。
* ***Serving* 优化杠杆：** ***Chunked Prefill***（将长 *prompt* 切分为定长块）、***CUDA Graphs***（重放捕获的 *kernel* 序列以消除 CPU 发射延迟）、***Speculative Decoding***（并行验证多个草稿 *tokens*）、***PagedAttention***（在非连续内存页中存储 *KV Cache*）以及 ***Prefill/Decode Disaggregation***（将 *Prefill* 和 *Decode* 隔离在独立 GPU 资源池上）。

---

## 1. 逐层操作剖析：精确 *FLOPs* 与搬运的 *HBM* 字节数

单个 *Transformer decoder* 层并不是一次均匀的矩阵乘法；它是一条由五个结构迥异的阶段组成的流水线，各阶段的算术强度相差高达**三个数量级**。从 PyTorch 视角来看，尽管 `QKV`、`Attention`、`Out` 和 `FFN` 全都在同一个 `forward()` 方法内部执行，但某些阶段执行的是重型矩阵乘法（将加载的数据复用数百次），而另一些阶段（如 `RMSNorm`、`RoPE` 与 *Decode Attention*）则是为了对每个元素做区区几次算术运算而从 *HBM* 流式搬运巨型张量。记：
* $B$：*Batch size*；$S_p$：每序列的 *Prefill tokens*；$S_{\text{ctx}}$：*Decode* 期间每序列已缓存的 *KV* 上下文长度。
* $M$：单次前向传播中的激活 *tokens*（*Prefill* 中 $M = B \cdot S_p$；*Decode* 中 $M = B$）。
* $d$：模型隐藏维度（$d_{\text{model}} = n_q \cdot d_h$）。
* $n_q, n_{kv}, d_h$：Query 头数、KV 头数（*GQA*/*MQA*）与头维度。
* $d_{\text{ffn}}$：中间 *MLP* 维度（对于 *SwiGLU*，通常为 $\sim 2.67 d$ 至 $3.5 d$）。
* $b$：每元素精度字节数（BF16/FP16 下 $b = 2$）。

### 1.1 逐层组件方程

1. ***QKV* 线性投影（$W_Q \in \mathbb{R}^{d \times n_q d_h}$，$W_K, W_V \in \mathbb{R}^{d \times n_{kv} d_h}$）：**
   * ***FLOPs*：** $2 M d \cdot (n_q + 2 n_{kv}) d_h$
   * **搬运字节数：** $b \cdot \big[d(n_q + 2n_{kv})d_h + M d + M(n_q + 2n_{kv})d_h\big]$ *（假设融合 *QKV* 仅读取一次 $X$；未融合则会读取 $X$ 3 次）*。
   * **物理区间：** *Prefill* 中为 *Compute-bound*（$M \gg M^*$）；*Decode* 中为权重带宽受限（$M \ll M^*$）。

2. **注意力核心（$QK^T$、因果掩码 + *Softmax*、$PV$），配合 *FlashAttention*：**
   * ***Prefill*（$M = B \cdot S_p$）：**
     * **因果 *FLOPs*：** $2 \cdot B \cdot n_q \cdot S_p^2 \cdot d_h$ *（由于下三角因果掩码，为 $4 B n_q S_p^2 d_h$ 的一半）*。
     * ***HBM* 字节数（*FlashAttention*）：** 读取 $Q, K, V$ 并写入 $O$，避免了 $O(S_p^2)$ *HBM* 物化：
       $\text{Bytes} = b \cdot B \cdot S_p \cdot d_h \cdot (2 n_q + 2 n_{kv})$。
     * **算术强度：**
       $$I_{\text{Attn, Prefill}} = \frac{2 B n_q S_p^2 d_h}{b \cdot B S_p d_h (2n_q + 2n_{kv})} = \frac{n_q}{b(n_q + n_{kv})} S_p$$
       因为 $I \propto S_p$，长 *prompt* *Prefill* 注意力会迅速变为 ***compute-bound***（例如对于 $n_q=32, n_{kv}=8, b=2, S_p=2048$ 的 Llama-3 8B：$I = \frac{32}{80} \times 2048 = \mathbf{819.2\text{ FLOPs/B}} > 295.3$）。
   * ***Decode*（$M = B$，每个序列关注 $S_{\text{ctx}}$ 个已缓存 *tokens*）：**
     * ***FLOPs*：** $4 \cdot B \cdot n_q \cdot S_{\text{ctx}} \cdot d_h$ *（无需因果稀疏跳步，因为所有 $S_{\text{ctx}}$ 个 *tokens* 均先于当前 *token*）*。
     * ***HBM* 字节数：** 读取 $Q$（$B n_q d_h$），读取整个 *KV Cache*（$2 B S_{\text{ctx}} n_{kv} d_h$），写入 $O$（$B n_q d_h$）：
       $\text{Bytes} \approx 2 b \cdot B \cdot S_{\text{ctx}} \cdot n_{kv} \cdot d_h$（当 $S_{\text{ctx}} \gg 1$）。
     * **算术强度：**
       $$I_{\text{Attn, Decode}} \approx \frac{4 B n_q S_{\text{ctx}} d_h}{2 b B S_{\text{ctx}} n_{kv} d_h} = \frac{2}{b} \cdot \frac{n_q}{n_{kv}} = \frac{2 G}{b}$$
       **关键不变性：** *Batch size* $B$ 与上下文长度 $S_{\text{ctx}}$ **完全约掉了**！在 BF16（$b=2$）下，*MHA*（$G=1$）被死锁在 $I = \mathbf{1.0\text{ FLOP/B}}$，而 Llama-3 8B *GQA*（$G=4$）被死锁在 $I = \mathbf{4.0\text{ FLOPs/B}}$——这意味着 **无论 *batch size* 多大，*Decode Attention* 在任何 *batch size* 下都永久处于 *memory-bandwidth-bound*！**

3. **输出投影（$W_O \in \mathbb{R}^{n_q d_h \times d}$）：**
   * ***FLOPs*：** $2 M d^2$
   * **搬运字节数：** $b \cdot (d^2 + 2 M d)$
   * **物理区间：** *Prefill* 中为 *Compute-bound*；*Decode* 中为权重带宽受限。

4. ***SwiGLU* 前馈网络（$W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ffn}}}$，$W_{\text{down}} \in \mathbb{R}^{d_{\text{ffn}} \times d}$）：**
   * ***FLOPs*：** $3 \times (2 M d \cdot d_{\text{ffn}}) = 6 M d \cdot d_{\text{ffn}}$ *（外加可忽略的 $O(M d_{\text{ffn}})$ 用于 $\text{SiLU}(\cdot) \odot (\cdot)$）*。
   * **搬运字节数（BF16，未融合 vs. 融合 gate+up）：** $\approx b \cdot (3 d \cdot d_{\text{ffn}} + 2 M d + 2 M d_{\text{ffn}})$。
   * ***MoE* 变体：** *FLOPs* 按激活专家数 $(N_s + K) \cdot 6 M d \cdot d_{\text{ffn}}^{\text{exp}}$ 缩放；搬运字节数则按**命中不同专家的期望数量** $\mathbb{E}[E_{\text{active}}(M)] \cdot 3 b d \cdot d_{\text{ffn}}^{\text{exp}}$ 缩放。

5. **逐元素与归约算子（*RMSNorm*、*RoPE*、*Residual Adds*、*SiLU*）：**
   * ***FLOPs*：** 每个标量元素约 $\sim 4\text{--}8$ 次运算（$O(M d)$）。
   * **搬运字节数：** 读写完整激活张量（每个未融合 *kernel* $2 b M d$）。
   * **算术强度：** **在 *Prefill* 与 *Decode* 两者中均为 $I \approx 0.5\text{ 到 }2.0\text{ FLOPs/B}$！** 即使在大规模 *Prefill* 期间，未融合的 *RMSNorm*/*RoPE*/*Residual* *kernels* 依然会撞上 *HBM* 带宽墙，因为它们从 *HBM* 读取整份激活张量、对每个数做寥寥几次逐元素运算，然后立刻写回——这正是为什么算子融合（关卡 8）会将它们并入相邻 *kernels*，让数据始终不离开高速 *SRAM*。

```mermaid
flowchart LR
    Sub["Transformer 层算子"] --> E1["RMSNorm, RoPE, Residual (AI = 0.5 到 2 FLOP/B)"]
    Sub --> QKV["QKV + O 投影 (Prefill AI > 500, Decode AI ~ B)"]
    Sub --> Attn["Attention 核心 (Prefill AI ~ 0.4*Sp, Decode AI = 2G/b)"]
    Sub --> FFN["SwiGLU FFN / MoE (Prefill AI > 800, Decode AI ~ B 或 B*K/E)"]

    E1 -->|"始终"| MemBound["MEMORY-BOUND 区域: 低于脊点 I* = 295.3 (HBM 带宽 / MBU)"]
    QKV -->|"Decode (小 B)"| MemBound
    Attn -->|"Decode (所有 B)"| MemBound
    FFN -->|"Decode (小 B) 或稀疏 MoE"| MemBound

    QKV -->|"Prefill (大 Sp)"| CompBound["COMPUTE-BOUND 区域: 高于脊点 I* = 295.3 (Tensor Cores / MFU)"]
    Attn -->|"Prefill (Sp >= 740)"| CompBound
    FFN -->|"Prefill (大 Sp)"| CompBound
```

---

## 2. 精确定义：*MFU* vs. *MBU*

### 2.1 模型 *FLOPs* 利用率（*MFU*, *Model FLOPs Utilization*）

***MFU***（Chowdhery 等人，PaLM 2022；适配于推理）衡量硬件理论峰值计算吞吐量中，实际交付给**有效模型 *FLOPs*** 的比例：

$$\text{MFU} = \frac{\text{实测模型 FLOP/s}}{\text{峰值硬件 FLOP/s}} = \frac{\text{FLOPs}_{\text{model\_forward}}}{\Delta t_{\text{measured}} \times F_{\text{peak}}}$$

* **为什么用“模型 *FLOPs*”而不是“硬件 *FLOPs*（*HFU*）”？** 如果你把一组不等长的 *prompts* 填充（pad）成一个规整的矩形张量（`torch.nn.utils.rnn.pad_sequence`），GPU 的 *Tensor Cores* 会老老实实地把所有零填充 *tokens* 也乘一遍。类似地，朴素注意力 *kernel* 会算出整个 $N \times N$ 得分矩阵，之后才把上三角掩码掉。**硬件 *FLOPs* 利用率（*HFU*）**会把所有这些白做的运算也记为“有产出的”，而 ***MFU*** 严格只计入实际未填充 *tokens* 与因果下三角在数学上所需的最小 *FLOPs*。
* **$F_{\text{peak}}$ 精度匹配：** 务必将 $F_{\text{peak}}$ 匹配到当前激活的 *Tensor Core* 数据类型（例如 H100 SXM5 上：BF16/FP16 为 $989.4\text{ TFLOP/s}$；FP8 为 $1{,}978.9\text{ TFLOP/s}$——除非实际开启了 2:4 结构化稀疏，否则不应计入稀疏峰值）。

### 2.2 模型带宽利用率（*MBU*, *Model Bandwidth Utilization*）

***MBU*** 衡量 GPU 理论峰值 *HBM* 带宽中，实际用于传输最小必需模型权重、*KV Cache* 条目与边界激活值的比例：

$$\text{MBU} = \frac{\text{实测 HBM Bytes/s}}{\text{峰值 HBM 带宽}} = \frac{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{KV\_cache}} + \text{Bytes}_{\text{activations}}}{\Delta t_{\text{measured}} \times \text{BW}_{\text{peak}}}$$

* 对于 H100 SXM5，$\text{BW}_{\text{peak}} = 3.35\text{ TB/s}$（对于配备 HBM3e 的 H200，$\text{BW}_{\text{peak}} = 4.8\text{ TB/s}$）。
* 请注意，在单次 *memory-bound* 的 *Decode* 步（$\Delta t_{\text{measured}}$）中，若在 $5.2\text{ ms}$ 内读取了 14 GB 的权重 + KV 占用，则 $\text{Achieved BW} = 14\text{ GB} / 0.0052\text{ s} = 2.69\text{ TB/s} \implies \text{MBU} = 2.69 / 3.35 = \mathbf{80.3\%}$。

### 2.3 为何 *MFU* 主导 *Prefill*，而 *MBU* 主导 *Decode*

根据 *Roofline* 界限，最短可能执行时间 $\Delta t_{\min}$ 由最先碰到的天花板决定：

$$\Delta t_{\min} = \max\!\left(\frac{\text{FLOPs}_{\text{model}}}{F_{\text{peak}}},\;\; \frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{peak}}}\right)$$

* **在 *Prefill* 期间：** $\frac{\text{FLOPs}_{\text{model}}}{F_{\text{peak}}} \gg \frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{peak}}}$。理想 $\text{MFU} \to 100\%$（调优良好的引擎可实现 **55%–75% *MFU***；剩余损失来自非矩阵乘算子、因果分块不均衡以及 *kernel* 发射间隙），而理想 *MBU* 远低于 $25\%$。***MFU* 直接衡量 *Prefill* 效率。**
* **在 *Decode* 期间：** $\frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{peak}}} \gg \frac{\text{FLOPs}_{\text{model}}}{F_{\text{peak}}}$。即使在理论上运行于 $100\%$ *MBU* 的无限快芯片上，*Decode MFU* 在物理上也被硬性封顶于：
  $$\text{MFU}_{\text{ceiling}} = \frac{I_{\text{decode}}}{I^*} = \frac{\text{FLOPs}_{\text{model}} / \text{Bytes}_{\text{HBM}}}{F_{\text{peak}} / \text{BW}_{\text{peak}}}$$
  在 $B = 1$ BF16 下，$I_{\text{decode}} \approx 1.1\text{ FLOP/B}$ vs. $I^* = 295.3\text{ FLOP/B}$，将 *MFU* 死死锁在 **$0.37\%$**！为单用户 *decode kernel* 优化 *MFU* 毫无意义；***MBU*（目标 70%–85%+）才是 *Decode* 真正的工程北极星指标。**

---

## 3. 完整演练审计：H100 SXM5 上的 Llama-3 8B

让我们在一张 **H100 SXM5**（$F_{\text{peak}} = 989.4\text{ TFLOP/s}$，$\text{BW}_{\text{peak}} = 3.35\text{ TB/s}$，$I^* = 295.3\text{ FLOPs/B}$）上对 **Llama-3 8B（BF16，$b=2$）**进行一次精确的端到端解析审计：
* **架构常数：** $L = 32$ 层，$d = 4096$，$n_q = 32$，$n_{kv} = 8$，$d_h = 128$，$d_{\text{ffn}} = 14336$，$V = 128{,}256$ 词表。
* **每层线性权重参数量：**
  * $W_Q + W_O$：$2 \times 4096^2 = 33{,}554{,}432$ 参数（$67.11\text{ MB}$）。
  * $W_K + W_V$：$2 \times 4096 \times 1024 = 8{,}388{,}608$ 参数（$16.78\text{ MB}$）。
  * *SwiGLU*（$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$）：$3 \times 4096 \times 14336 = 176{,}160{,}768$ 参数（$352.32\text{ MB}$）。
  * **单层总计：** $218{,}103{,}808$ 参数 = BF16 下 **$436.21\text{ MB}$**。
* **LM Head：** $4096 \times 128{,}256 = 525{,}336{,}576$ 参数 = BF16 下 **$1{,}050.67\text{ MB}$**（外加 $525.3\text{M}$ 的 embedding 查找表，但每步仅读取 $M$ 行大小为 $d$ 的向量，带宽可忽略不计）。

### 场景 A：*Prefill*（$B = 1, S_p = 2048 \implies M = 2048$）

| 层组件（x32） | *FLOPs* / 层 | 最小 *HBM* 字节数 / 层 | 算术强度 | 物理区间 |
| :--- | :---: | :---: | :---: | :--- |
| ***QKV* 投影** | $103.08\text{ GFLOPs}$ | $125.83\text{ MB}$ | $819.2\text{ FLOP/B}$ | *Compute-Bound* |
| **因果注意力（*Flash*）** | $34.36\text{ GFLOPs}$ | $41.94\text{ MB}$ | $819.2\text{ FLOP/B}$ | *Compute-Bound* |
| **输出投影** | $68.72\text{ GFLOPs}$ | $100.66\text{ MB}$ | $682.7\text{ FLOP/B}$ | *Compute-Bound* |
| ***SwiGLU FFN*** | $721.55\text{ GFLOPs}$ | $486.54\text{ MB}$ | $1{,}483.0\text{ FLOP/B}$ | *Compute-Bound* |
| ***RMSNorm* + *RoPE* + *Res*** | $\sim 0.12\text{ GFLOPs}$ | $\sim 117.44\text{ MB}$ | $\sim 1.0\text{ FLOP/B}$ | *Memory-Bound* |
| **单层总计** | **$927.83\text{ GFLOPs}$** | **$872.41\text{ MB}$** | **$1{,}063.5\text{ FLOP/B}$** | ***Compute-Bound*** |

* **完整 32 层 + LM Head 总计：**
  * $\text{FLOPs}_{\text{total}} = 32 \times 927.83\text{ GFLOPs} + (2 \times 2048 \times 4096 \times 128256) = 29.69 + 2.15 = \mathbf{31.84\text{ TFLOPs}}$。
  * $\text{Bytes}_{\text{total}} = 32 \times 872.41\text{ MB} + 2.12\text{ GB (LM head)} \approx \mathbf{30.0\text{ GB}}$。
  * *Roofline* 下界：$\max\!\left(\frac{31.84\text{ TFLOPs}}{989.4\text{ TFLOP/s}},\; \frac{30.0\text{ GB}}{3.35\text{ TB/s}}\right) = \max(32.18\text{ ms},\; 8.96\text{ ms}) = \mathbf{32.18\text{ ms}}$。
* **若实测 *TTFT* = $46.0\text{ ms}$：**
  * $\text{MFU} = \frac{31.84\text{ TFLOPs}}{0.046\text{ s} \times 989.4\text{ TFLOP/s}} = \mathbf{69.96\%}$ *（首要 KPI：高算力利用率）*。
  * $\text{MBU} = \frac{30.0\text{ GB}}{0.046\text{ s} \times 3.35\text{ TB/s}} = \mathbf{19.47\%}$。

### 场景 B：单请求 *Decode*（$B = 1, M = 1, S_{\text{ctx}} = 4096$）

| 层组件（x32） | *FLOPs* / 层 | 最小 *HBM* 字节数 / 层 | 算术强度 | 物理区间 |
| :--- | :---: | :---: | :---: | :--- |
| ***QKV* 投影** | $50.33\text{ MFLOPs}$ | $50.35\text{ MB}$ | $1.00\text{ FLOP/B}$ | *Memory-Bound* |
| ***Decode* 注意力（$S_{\text{ctx}}=4096$）** | $67.11\text{ MFLOPs}$ | $16.80\text{ MB}$（读取 KV） | $4.00\text{ FLOP/B}$ | *Memory-Bound* |
| **输出投影** | $33.55\text{ MFLOPs}$ | $33.57\text{ MB}$ | $1.00\text{ FLOP/B}$ | *Memory-Bound* |
| ***SwiGLU FFN*** | $352.32\text{ MFLOPs}$ | $352.38\text{ MB}$ | $1.00\text{ FLOP/B}$ | *Memory-Bound* |
| ***RMSNorm* + *RoPE* + *Res*** | $\sim 0.06\text{ MFLOPs}$ | $\sim 0.06\text{ MB}$ | $\sim 1.00\text{ FLOP/B}$ | *Memory-Bound* |
| **单层总计** | **$503.37\text{ MFLOPs}$** | **$453.16\text{ MB}$** | **$1.11\text{ FLOP/B}$** | ***Memory-Bound*** |

* **完整 32 层 + LM Head 总计：**
  * $\text{FLOPs}_{\text{total}} = 32 \times 503.37\text{ MFLOPs} + 1.051\text{ GFLOPs} = \mathbf{17.16\text{ GFLOPs}}$。
  * $\text{Bytes}_{\text{total}} = 32 \times 453.16\text{ MB} + 1.051\text{ GB} = \mathbf{15.55\text{ GB}}$。
  * *Roofline* 下界：$\max\!\left(\frac{17.16\text{ GFLOPs}}{989.4\text{ TFLOP/s}},\; \frac{15.55\text{ GB}}{3.35\text{ TB/s}}\right) = \max(0.017\text{ ms},\; 4.64\text{ ms}) = \mathbf{4.64\text{ ms}}$。
* **若实测 *ITL* = $5.80\text{ ms}$：**
  * $\text{MBU} = \frac{15.55\text{ GB}}{0.0058\text{ s} \times 3.35\text{ TB/s}} = \mathbf{80.0\%}$ *（首要 KPI：接近最优的带宽饱和）*。
  * $\text{MFU} = \frac{17.16\text{ GFLOPs}}{0.0058\text{ s} \times 989.4\text{ TFLOP/s}} = \mathbf{0.30\%}$ *（即使在 100% MBU 下物理上限也仅有 $0.37\%$）*。

### 场景 C：批处理 *Decode*（$B = 64, M = 64, S_{\text{ctx}} = 4096$）

* 线性权重（总计 $15.01\text{ GB}$）**仅读取一次**，而 *KV Cache* 读取量增长 **64 倍**（$32 \times 64 \times 16.78\text{ MB} = \mathbf{34.36\text{ GB}}$）！
* $\text{FLOPs}_{\text{total}} = 64 \times 17.16\text{ GFLOPs} = \mathbf{1.098\text{ TFLOPs}}$；$\text{Bytes}_{\text{total}} \approx \mathbf{50.0\text{ GB}}$（$I = \mathbf{21.96\text{ FLOPs/B}}$）。
* *Roofline* 下界：$\frac{50.0\text{ GB}}{3.35\text{ TB/s}} = \mathbf{14.93\text{ ms}}$（$\implies 64 / 0.01493 = 4{,}287\text{ tok/s}$ 峰值吞吐量）。
* 在 $18.0\text{ ms}$ 实测 *ITL* 下：**$\text{MBU} = 82.9\%$**，**$\text{MFU} = 6.17\%$**。请注意，即使在 $B=64$ 时，***KV Cache* 带宽已经是权重带宽的 2.3 倍**，使这一步牢牢留在 *memory-bound* 区间，*MBU* 依然是首要指标。

---

## 4. 单层内部的 *MFU* 与 *MBU* 动态变化

下面的时序图追踪了硬件利用率为何会在单次前向传播内部、跨越 *Transformer* 层的五个子操作剧烈翻转——对比 ***Prefill*（$M=2048$）**与 ***Decode*（$M=64, S_{\text{ctx}}=4096$）**：

```mermaid
sequenceDiagram
    participant Norm as "RMSNorm & RoPE"
    participant QKV as "QKV 线性投影"
    participant Attn as "Attention 核心"
    participant Out as "输出投影"
    participant FFN as "SwiGLU FFN"

    Note over Norm,FFN: PREFILL 前向传播 (M = 2048 tokens)
    Norm->>QKV: 激活读写 (MBU 高 ~75%, MFU < 1%)
    QKV->>Attn: 稠密 GEMM (MFU ~70%, MBU ~25%, Compute-Bound)
    Attn->>Out: FlashAttention O(N) SRAM (MFU ~65%, MBU ~24%, Compute-Bound)
    Out->>FFN: 稠密 GEMM (MFU ~68%, MBU ~29%, Compute-Bound)
    FFN-->>Norm: SwiGLU 3x GEMM (MFU ~75%, MBU ~15%, Compute-Bound)

    Note over Norm,FFN: DECODE 前向传播 (M = 64 tokens, S_ctx = 4096)
    Norm->>QKV: 微小向量操作 (受发射延迟影响 MBU 较低)
    QKV->>Attn: 瘦长 GEMM (MBU ~80%, MFU ~16%, Weight-Bound)
    Attn->>Out: 流式读取 64 x 4096 KV Cache (MBU ~85%, MFU ~1%, KV-Bound!)
    Out->>FFN: 瘦长 GEMM (MBU ~80%, MFU ~16%, Weight-Bound)
    FFN-->>Norm: SwiGLU 3x 瘦长 GEMM (MBU ~85%, MFU ~17%, Weight-Bound)
```

---

## 5. 面向推理工程师的决策总结矩阵

| 阶段 / 负载 | 首要瓶颈 | 目标指标 | 典型调优良好值 | 主要优化杠杆 |
| :--- | :--- | :---: | :---: | :--- |
| ***Prefill***（长 *prompts*） | *Tensor Core MMA FLOP/s* | ***MFU*** | $55\%\text{--}75\%$ | FP8 *Tensor Cores*、*FlashAttention-3*、*Chunked Prefill* 分块调优、算子融合 |
| ***Decode***（小 *batch* $B \le 16$） | *HBM* 权重读取带宽 | ***MBU*** | $70\%\text{--}85\%$ | 仅权重量化（FP4/W4A16/FP8）、*CUDA Graphs*、*Speculative Decoding* |
| ***Decode***（大 *batch* / 长上下文） | *HBM KV Cache* 读取带宽 | ***MBU*** | $75\%\text{--}88\%$ | *GQA/MLA*、FP8 *KV Cache* 量化、*PagedAttention*、*Prefill/Decode* 分离 |

---

**页面导航：** [← 04. Mixture-of-Experts 架构](./04-mixture-of-experts-architectures.md) | [关卡 3 概览](./README.md) | [完整教学大纲](../../syllabus.md)
