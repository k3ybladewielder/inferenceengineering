# 01. *Speculative Decoding* 基础

[关卡 7 目录](./README.md) | [下一篇：Drafting 架构](./02-drafting-architectures.md) | [完整教学大纲](../../syllabus.md)

每次仅生成一个词片（*word-piece*）会让现代 AI 芯片大部分时间处于等待内存的状态，而不是在进行数学计算。本指南解释如何通过快速的“猜测”步骤与单次并行的“核验”步骤相结合，在不改变输出精确数学行为的前提下显著加速生成。

---

## 核心概念与术语

在深入公式与算法之前，下文按从基础构建块到 *speculative decoding* 专有概念的依赖顺序，介绍本文使用的全部术语、硬件概念与数学原语：

* ***Token* 与词表（$\mathcal{V}$）：** *token* 是语言模型处理的最小文本单元（词、子词或标点符号）。**词表（*vocabulary*）** $\mathcal{V}$ 是模型可识别的所有可能 *token* 构成的固定有限字典。
* **大语言模型（*LLM*）与 *Transformer* 层（$L$）：** 用于预测序列中下一个 *token* 的神经网络，由 $L$ 个顺序处理块堆叠而成，这些块称为 ***Transformer* 层**。
* **参数与模型权重（$W$）：** 神经网络内部学习得到的数值（例如 70B = 700 亿个数值），它们决定了输入 *token* 如何被转换为预测结果。
* **浮点格式（*FP32*、*FP16*、*BF16*）：** 计算机内存中表示小数的标准格式。***FP32***（32 位，每个数 4 字节）提供高数值精度。***FP16***（16 位，2 字节）和 ***BF16***（*Brain Float 16*，2 字节）仅占一半内存且在 AI 芯片上执行更快，但精度较低。
* **GPU、高带宽内存（*HBM* / *HBM3*）与带宽：** **GPU**（图形处理器）是为大规模并行数学运算而设计的芯片（例如 NVIDIA H100 SXM5）。***HBM***（如 *HBM3*）是紧邻 GPU 处理器堆叠的超高速内存；**带宽（*bandwidth*）**（单位为 TB/s，太字节每秒）是数据从 *HBM* 传输到计算核心的最大速率。
* ***FLOPs* 与 *Tensor Cores*（TFLOP/s）：** ***FLOP***（浮点运算，*Floating-Point Operation*）指一次算术计算（例如一次乘法或加法）。***Tensor Cores*** 是现代 GPU 上专门用于同时执行数千次矩阵运算的硬件电路，其算力以 **TFLOP/s**（每秒万亿次浮点运算）衡量。
* ***Batch Size*（$B$）与激活值（*Activations*）：** ***batch size*** $B$ 是在单次 GPU 计算中同时处理的独立用户请求数量。***activations*** 是每个 *token* 流经模型各层时计算出的临时中间向量。
* ***GEMV* vs. *GEMM*：** ***GEMV***（通用矩阵-向量乘法）将二维权重矩阵乘以一维向量（每个请求处理 1 个 *token* 时发生）。***GEMM***（通用矩阵-矩阵乘法）将两个二维矩阵相乘（并行处理多个 *token* 时发生）。
* **算术强度（*Arithmetic Intensity*, $I$）、*Roofline* 模型与 *Ridge Point*（$I_{\text{ridge}}$）：** ***arithmetic intensity*** 是从内存每读取 1 字节数据所执行的数学运算次数（$\text{FLOPs/byte}$）。***Roofline* 模型**是一种分析框架，用于判断操作是处于 ***memory-bandwidth-bound***（计算核心空闲等待 *HBM* 数据）还是 ***compute-bound***（受限于 *Tensor Core* 峰值算力）。***ridge point***（$I_{\text{ridge}}$）是显存带宽与计算能力恰好达到平衡的临界算术强度。
* **自回归解码（*Autoregressive Decoding* / *Decode*）与挂钟延迟（*Wall-Clock Latency*）：** ***autoregressive decoding*** 逐个生成文本 *token*：每个新生成的 *token* 都会追加到输入末尾以预测下一个 *token*。***wall-clock latency*** 是完成一次操作所消耗的实际物理世界时间。
* ***Logits*、*Softmax* 与概率分布（$p(x)$）：** ***logits*** 是模型为词表 $\mathcal{V}$ 中每个 *token* 输出的原始未归一化分数。***softmax*** 函数将 *logits* 转换为合法的**概率分布**（取值在 $0$ 到 $1$ 之间且总和为 $1$）。
* ***KV Cache*、*Causal Attention Mask*、*FlashAttention* 与 *PagedAttention*：** 在 *Transformer* 注意力机制中，每个 *token* 会生成 *Key*（$K$）和 *Value*（$V$）向量。***KV cache*** 将历史 $K$ 和 $V$ 向量保存在 GPU 显存中，避免每步重复计算。***causal attention mask*** 防止 *token* 关注到未来的 *token*。***FlashAttention*** 和 ***PagedAttention*** 是 GPU 注意力算法，分别通过矩阵分块（*tiling*）提速以及以固定大小块（页）管理 *KV cache* 显存，从而支持在丢弃草稿 *token* 时进行干净的回滚。
* ***Greedy Decoding* vs. 随机采样（*Stochastic Sampling*：*Temperature* $T$、*Top-$k$*、*Top-$p$*）：** ***greedy decoding***（$T = 0$）确定性地选择概率最高的单个 *token*（$\arg\max$）。***stochastic sampling*** 从概率分布中随机抽取 *token*，并可结合 **温度（*temperature*）$T$**（控制随机性）、***top-$k$***（仅保留概率最高的 $k$ 个 *token*）、***top-$p$* / *nucleus sampling***（保留概率之和达到 $p$ 的最小头部 *token* 集合）或语法掩码（*grammar masks*）对分布进行重塑。
* ***Speculative Decoding*、草稿模型（*Draft Model*, $M_q$）、目标模型（*Target Model*, $M_p$）与推测长度（*Speculation Length*, $\gamma$）：** ***speculative decoding*** 使用轻量快速的 **草稿模型**（$M_q$）在给定前缀下提出 $\gamma$（**推测长度**）个候选未来 *token*，随后让大型 **目标模型**（$M_p$）一次性并行对全部 $\gamma + 1$ 个位置执行前向计算——在不改变最终输出分布的情况下，将 $\gamma$ 次慢速 *GEMV* 转化为 1 次快速 *GEMM*。
* **修正拒绝采样（*Modified Rejection Sampling*）、接受率（*Acceptance Rate*, $\alpha$）、残差分布（*Residual Distribution*）与奖励 *Token*（*Bonus Token*）：** ***modified rejection sampling*** 以概率 $\min(1, p_i(x_i)/q_i(x_i))$ 接受每个草稿 *token* $x_i$。一旦发生拒绝，将丢弃后续所有草稿 *token* 及其 *KV cache* 条目，并从**残差分布** $\text{norm}(\max(0, p_i - q_i))$ 中重采样一个替代 *token*。如果全部 $\gamma$ 个草稿 *token* 均被接受，目标模型的前向传递还会免费产出一个来自 $p_{\gamma+1}$ 的 ***bonus token***。**接受率**（$\alpha$）是草稿单步被接受的平均概率。
* **总变差距离（*Total Variation Distance*, $\text{TV}(p, q)$）、*Bernoulli* 试验与几何级数：** **总变差距离**（$\frac{1}{2}\sum_y |p(y) - q(y)|$）衡量两个概率分布 $p$ 与 $q$ 之间的差异。将各步接受事件近似视为独立同分布的 **i.i.d. Bernoulli($\alpha$) 试验**（成功概率为 $\alpha$ 的独立抛硬币），即可推导出每轮期望生成 *token* 数的**截断几何级数**。
* **草稿-目标成本比（*Draft-to-Target Cost Ratio*, $c$）与并发度 / 吞吐量（*Concurrency* / *Throughput*）：** $c = T_{\text{draft}}(1) / T_{\text{target}}(1)$ 是单步草稿耗时与单步目标模型耗时的比值。***concurrency*** 是同时处理的请求数量（更高的 *batch size* $B$），***throughput*** 是所有请求每秒生成的总 *token* 数。

---

## 1. *Memory-Bound Decode* 瓶颈与并行验证

### 1.1 为何自回归 *Decode* 无法充分利用芯片算力

在 *batch size* $B = 1$（或小 $B$）的自回归生成过程中，每生成一个 *token* 都需要针对每个序列的 $1$ 个查询向量（*query vector*），完整执行全部 $L$ 个 *Transformer* 层的 *forward pass*。用 PyTorch 的视角来看，每个 `nn.Linear(d_in, d_out)` 层都在将形状为 `[1, d_in]` 的激活张量与形状为 `[d_in, d_out]` 的权重矩阵 $W$ 相乘。无论在数学上还是物理上，这都是一次**矩阵-向量乘法（*GEMV*）**，而非矩阵-矩阵乘法（*GEMM*）。

为什么 *GEMV* 在现代 GPU 上如此缓慢？GPU 的 *Tensor Cores* 每秒可以执行数百万亿次乘加运算，但前提是这些数值已经位于高速片上寄存器中。在任何数学运算发生之前，GPU 必须将整个权重矩阵 $W$ 从 ***HBM***（GPU 的片外主显存）通过显存总线搬运进来。当 $B = 1$ 时，从 *HBM* 读取的每一个权重数值仅参与**一次**乘加运算就会被丢弃。

以一块 H100 SXM5 GPU 服务 *BF16* 精度的 70B 稠密参数模型为例（$2\text{ bytes/param}$，权重总计 $140\text{ GB}$）：
* **H100 峰值 *BF16* *Tensor Core* 算力：** $989\text{ TFLOP/s}$（$9.89 \times 10^{14}\text{ FLOP/s}$）
* **H100 峰值 *HBM3* 带宽：** $3.35\text{ TB/s}$（$3.35 \times 10^{12}\text{ bytes/s}$）
* **硬件 *Ridge Point*：**
  $$I_{\text{ridge}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ bytes/s}} \approx 295.2\text{ FLOPs/byte}$$

对于 *batch size* 为 $B$ 的单个线性层：
* **从 *HBM* 搬运的字节数（假设权重 $W$ 主导激活值）：** $2 \cdot d_{\text{in}} \cdot d_{\text{out}}\text{ bytes}$
* **执行的 *FLOPs*：** $2 \cdot B \cdot d_{\text{in}} \cdot d_{\text{out}}\text{ FLOPs}$
* **算术强度（$I$）：**
  $$I(B) = \frac{2 \cdot B \cdot d_{\text{in}} \cdot d_{\text{out}}}{2 \cdot d_{\text{in}} \cdot d_{\text{out}}} = B\text{ FLOPs/byte}$$

在 $B = 1$ 时，$I(1) = 1\text{ FLOP/byte}$，比 H100 的 *ridge point* **低 295 倍**。超过 **99.6% 的 *Tensor Core* 计算能力完全处于空闲状态**，都在等待 *HBM* 权重读取。即便在 $B = 16$ 时，$I(16) = 16\text{ FLOPs/byte}$，依然深度处于 *memory-bandwidth-bound* 区域。

### 1.2 将 $K$ 次串行 *GEMV* 转化为 1 次并行验证 *Pass*

***Speculative Decoding***（Leviathan 等，2023；Chen 等，2023）的核心洞察在于：只要 $B \cdot (\gamma + 1) \ll I_{\text{ridge}}$，**并行验证** $K = \gamma + 1$ 个 *token* 的挂钟延迟与**生成** $1$ 个 *token* 几乎**完全相同**。

假设一个快速机制（**草稿**模型 $M_q$）根据前缀 $x_{\le 0}$ 提出了 $\gamma$ 个候选未来 *token* $x_1, x_2, \dots, x_\gamma$。我们无需串行调用庞大的**目标**模型 $M_p$ $\gamma$ 次，而是将最后一个已接受的 *token* $x_0$ 与这 $\gamma$ 个草稿 *token* 拼接成长度为 $\gamma + 1$ 的单个输入序列：
$$[x_0, x_1, x_2, \dots, x_\gamma]$$

如果你在 PyTorch 中训练过 *Transformer*，这与 ***teacher-forced training*** 完全一致：不再一次喂入一个 *token*，而是在单次 `model(tokens)` 调用中传入长度为 $\gamma + 1$ 的迷你序列，并施加 ***causal attention mask***（下三角掩码），使位置 $i$ 能够关注 *KV cache* 中的全部历史 *token* $x_{<0}$ 以及候选 *token* $x_0 \dots x_i$，但绝不关注未来的候选 *token* $x_{i+1} \dots x_\gamma$：
1. 目标模型仅从 *HBM* 读取权重 $W$ **一次**（而非 $\gamma + 1$ 次），并在片上寄存器中将这些已加载的权重复用于全部 $\gamma + 1$ 个 *token* 向量。
2. 所有 $\gamma + 1$ 个 *token* 表示作为形状为 `[B * (gamma + 1), d_model]` 的小型二维矩阵共同流经各层，将 *GEMV* 转化为小型 *GEMM*。
3. 在单次 *forward pass* 中，目标模型同时产出 $\gamma + 1$ 个 *logit* 向量及其概率分布：
   $$p_1(\cdot) = P_{M_p}(\cdot \mid x_{\le 0}), \quad p_2(\cdot) = P_{M_p}(\cdot \mid x_{\le 0}, x_1), \quad \dots, \quad p_{\gamma+1}(\cdot) = P_{M_p}(\cdot \mid x_{\le 0}, x_1, \dots, x_\gamma)$$

由于 *HBM* 权重流量保持不变（$W$ 仅加载一次），且额外的激活 *GEMM* 计算被原本空闲的 *Tensor Cores* 吸收，目标验证时间 $T_{\text{verify}}(\gamma + 1)$ 满足：
$$T_{\text{verify}}(\gamma + 1) \approx T_{\text{target}}(1) \quad \text{（当 } B(\gamma + 1) \lesssim 64\text{--}128 \text{ 时）}$$

> [!NOTE]
> **为何验证耗时并非严格恒定：** 有两部分开销随 $\gamma + 1$ 线性增长：(1) 注意力内部的 ***KV cache* 读取**（当上下文长度 $S \gg \gamma$ 且 $\gamma \le 8$ 时影响微乎其微，因为同一段历史 *KV cache* 在每个 *head* 上仅读取一次，并通过 *FlashAttention*/*PagedAttention* *tiling* 复用于全部 $\gamma + 1$ 个 *query*）；(2) ***GEMM* *FLOPs***，当 $B(\gamma + 1)$ 增大到一定程度时最终会触及 *Roofline* 的 *ridge point*。

---

## 2. 修正拒绝采样（*Modified Rejection Sampling*）算法

### 2.1 为何贪心验证在随机采样下会失效

如果解码是严格的**贪心模式（*greedy*，$T = 0$）**，验证非常简单：接受满足 $x_i = \arg\max p_i(\cdot)$ 的最长前缀，并用 $\arg\max p_i(\cdot)$ 替换第一个不匹配的位置。

然而，生产环境中的 LLM 推理经常使用**随机采样（*stochastic sampling*）**（*temperature* $T > 0$、*top-$k$*、*top-$p$* / *nucleus sampling*）。如果要求 *token* 严格相等 $x_i = \text{sample}(p_i)$，会大量拒绝有效的高概率 *token* 导致吞吐暴跌；而如果只要 $q(x) > 0$ 就草率接受草稿 *token*，又会把目标分布 $p(x)$ 扭曲成 $q(x)$。

*Speculative decoding* 通过**修正拒绝采样（*modified rejection sampling*）**（也称 *speculative sampling*）解决了这一矛盾，它在数学上保证对每个 *token* 位置都**精确、无损地保持**目标分布 $p(x)$。

其直觉非常清晰：
* 每当草稿模型对某个 *token* **低估**时（$q(x) < p(x)$），如果草稿提出了它，我们就应当**总是接受**（$\min(1, p(x)/q(x)) = 1$），并在之后其他 *token* 被拒绝时补足缺失的概率质量 $p(x) - q(x)$。
* 每当草稿模型对某个 *token* **高估**时（$q(x) > p(x)$），我们应当**按一定概率拒绝**它——仅以 $p(x)/q(x)$ 的比例接受——从而使输出 $x$ 的总概率恰好等于 $q(x) \cdot (p(x)/q(x)) = p(x)$，绝不会超过 $p(x)$。
* 每当发生拒绝时，我们从**残差分布（*residual distribution*）** $\text{norm}(\max(0, p - q))$ 中重采样一个替代 *token*，该分布将概率质量*完全*放在草稿模型低估了的 *token* 上。直觉很简单：
* 如果目标模型对候选 *token* $x_i$ 的偏好**至少不亚于**草稿模型（$p_i(x_i) \ge q_i(x_i)$），我们始终接受 $x_i$（接受概率为 $1$）。
* 如果草稿模型对 $x_i$ **过度自信**（$q_i(x_i) > p_i(x_i)$），我们仅以概率 $p_i(x_i) / q_i(x_i)$ 接受 $x_i$，以削减草稿的过度采样；而每当拒绝发生时，我们便从**残差分布**中抽取替代 *token*——该分布会将概率质量转移到目标模型被*低估*的 *token*（$p_i(x) > q_i(x)$）上。

### 2.2 分步算法流程

给定当前前缀 $c$、草稿模型以概率分布 $q_1, \dots, q_\gamma$ 自回归生成的草稿序列 $(x_1, \dots, x_\gamma)$，以及目标模型并行计算出的分布 $p_1, \dots, p_{\gamma+1}$：

对于步数 $i = 1, \dots, \gamma$：
1. **计算接受比：** 设 $p_i(x_i)$ 和 $q_i(x_i)$ 分别为目标模型与草稿模型在词表 $\mathcal{V}$ 上赋予候选 *token* $x_i$ 的概率。
2. **均匀采样：** 采样 $r_i \sim \text{Uniform}(0, 1)$。
3. **接受或拒绝：**
   * **若 $r_i \le \min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)$：** **接受** $x_i$。将 $x_i$ 追加到输出序列，继续检查 $i + 1$。
   * **否则（$r_i > \frac{p_i(x_i)}{q_i(x_i)}$）：** **拒绝** $x_i$（并丢弃所有后续草稿 *token* $x_{i+1}, \dots, x_\gamma$ 以及它们未提交的目标 *KV cache* 条目）。
     * 在 $\mathcal{V}$ 上构造**残差分布** $p'_i(x)$：
       $$p'_i(x) = \text{norm}\left(\max\big(0,\, p_i(x) - q_i(x)\big)\right) = \frac{\max\big(0,\, p_i(x) - q_i(x)\big)}{\sum_{y \in \mathcal{V}} \max\big(0,\, p_i(y) - q_i(y)\big)}$$
     * 重采样替代 *token* $x'_i \sim p'_i(\cdot)$，追加 $x'_i$，并**终止**本轮验证。
4. **全部 $\gamma$ 个 *token* 均被接受（*Bonus Token*）：**
   * 如果 $x_1, \dots, x_\gamma$ 全部被接受，目标模型实际上在同一次验证 *pass* 中*已经*算出了 $p_{\gamma+1}(\cdot) = P_{M_p}(\cdot \mid c, x_1, \dots, x_\gamma)$！
   * 直接从 $p_{\gamma+1}(\cdot)$ 采样一个 ***bonus token*** $x_{\gamma+1} \sim p_{\gamma+1}(\cdot)$，从而在单轮内产出 $\gamma + 1$ 个已接受 *token*。

### 2.3 精确参考实现

```python
import torch
import torch.nn.functional as F

def speculative_verify_step(
    draft_tokens: torch.Tensor,   # [gamma], int64
    draft_probs: torch.Tensor,    # [gamma, V], float32 (经过 temp/top-k/top-p 变换后)
    target_probs: torch.Tensor,   # [gamma + 1, V], float32 (经过相同变换后)
) -> tuple[list[int], int]:
    """
    为单个 batch 元素执行无损修正拒绝采样。
    返回 (accepted_tokens, num_draft_accepted)。
    """
    gamma = draft_tokens.shape[0]
    accepted: list[int] = []
    num_draft_accepted = 0

    for i in range(gamma):
        tok = int(draft_tokens[i].item())
        p_x = target_probs[i, tok].item()
        q_x = draft_probs[i, tok].item()

        # 接受概率：min(1, p(x)/q(x))；当 q_x == 0 时安全处理
        accept_prob = 1.0 if q_x == 0.0 else min(1.0, p_x / q_x)
        r = torch.rand((), device=target_probs.device).item()

        if r <= accept_prob:
            accepted.append(tok)
            num_draft_accepted += 1
        else:
            # 残差分布：norm(max(0, p - q))
            residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
            res_sum = residual.sum()
            if res_sum > 0.0:
                residual = residual / res_sum
                resampled = int(torch.multinomial(residual, num_samples=1).item())
            else:
                # 当浮点舍入导致处处 p == q 时的数值回退
                resampled = int(torch.multinomial(target_probs[i], num_samples=1).item())
            accepted.append(resampled)
            return accepted, num_draft_accepted

    # 全部 gamma 个 token 均被接受 -> 免费采样第 (gamma + 1) 个 bonus token
    bonus_tok = int(torch.multinomial(target_probs[gamma], num_samples=1).item())
    accepted.append(bonus_tok)
    return accepted, num_draft_accepted
```

### 2.4 关键细节与边界情况

1. ***Logit* 处理对称性：** 若对 $M_p$ 应用了 *temperature* $T$、`top_k`、`top_p` 或语法掩码，则拒绝采样中必须使用**经过完整变换后的精确目标分布** $p_i(x)$。同时对 $q_i(x)$ 施加 *temperature*/*top-$p$* 可以提升分布对齐度（提高 $\alpha$），且永远不会破坏精确性——因为精确性*仅仅*依赖于 $p_i(x)$ 是否为期望的目标分布。
2. **数值稳定性（$q_i(x) = 0$）：** 如果 $x_i$ 确实是从 $q_i$ 采样出来的，那么 $q_i(x_i) > 0$。但在 *FP16*/*BF16* 算术或 `top_p` 截断漏洞下，$q_i(x_i)$ 可能会下溢为 $0$。务必在 ***FP32*** 精度下计算概率以及 `residual = max(0, p - q)`。
3. **保证前向推进（*Guaranteed Forward Progress*）：** 每轮至少产出 **1 个 *token***（即使 $x_1$ 立刻被拒绝，也会从 $p'_1$ 重采样并输出 $x'_1$），至多产出 **$\gamma + 1$ 个 *token***。
4. ***KV Cache* 回滚（*Rollback*）：** 在验证 $[x_0, x_1, \dots, x_\gamma]$ 期间，目标模型会为位置 $\text{pos}_0, \text{pos}_0 + 1, \dots, \text{pos}_0 + \gamma$ 写入 *KV* 条目。可以把 *KV cache* 想象成一个预分配的 PyTorch 缓冲区 `k_cache[:, :max_len, :]`，配有一个整型游标 `seq_len` 来标记当前有效 *token* 数。回滚并不需要将 GPU 显存清零；只需将 `seq_len` 回调至最后一个已接受的位置，后续步骤便会直接覆盖被拒绝的尾部槽位（而在 *PagedAttention* 中，则减少引用计数并释放仅属于被拒绝后缀的物理内存块）。具体而言，若 $x_k$ 是第一个被拒绝的 *token*（$1 \le k \le \gamma$），则只有 $x_0, \dots, x_{k-1}$ 是有效前缀 *token*；$x_k, \dots, x_\gamma$ 的 *KV* 条目必须丢弃，而重采样出的 $x'_k$ 将作为下一轮的 $x_0$ 送入模型。注意，即便全部 $\gamma$ 个 *token* 都被接受，$x_\gamma$ 的 *KV* 条目在验证过程中*已经*计算过了，但 *bonus token* $x_{\gamma+1}$ 尚未计算 *KV* 条目——因此 $x_{\gamma+1}$ 会成为下一轮的 $x_0$！

---

## 3. 无损分布保持的数学证明

**定理：** 设 $p(x)$ 与 $q(x)$ 为有限词表 $\mathcal{V}$ 上任意离散概率分布。在修正拒绝采样过程下，位置 $i$ 输出 *token* $x \in \mathcal{V}$ 的边缘概率 $P(X = x)$ **恒等于 $p(x)$**。

### 证明

在位置 $i$ 输出 *token* $x \in \mathcal{V}$ 只能通过**两个互斥事件**之一发生：
* **事件 $A_x$：** 草稿模型提出了 $x$（概率为 $q(x)$），并且验证器**接受**了它（概率为 $\min\left(1, \frac{p(x)}{q(x)}\right)$）。
* **事件 $R_x$：** 草稿模型提出了*某个* *token* $y \in \mathcal{V}$，验证器**拒绝**了 $y$，随后从 $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$ 中重采样恰好输出了 $x$。

因此，由全概率公式可得：
$$P(X = x) = P(A_x) + P(R_x) = P(\text{accepted } x) + P(\text{rejected}) \cdot P(\text{resampled } x \mid \text{rejected})$$

#### 第一步：接受事件概率 $P(A_x)$
若 $q(x) = 0$，草稿模型绝不会提出 $x$，故 $P(A_x) = 0 = \min(p(x), q(x))$。
若 $q(x) > 0$：
$$P(A_x) = q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) = \min\big(q(x),\, p(x)\big)$$

#### 第二步：总拒绝概率 $\beta_{\text{rej}}$
草稿提议 $y \sim q$ 在整个词表 $\mathcal{V}$ 上被接受的总概率为：
$$P(\text{accepted}) = \sum_{y \in \mathcal{V}} P(A_y) = \sum_{y \in \mathcal{V}} \min\big(p(y),\, q(y)\big)$$

因此，总拒绝概率为：
$$P(\text{rejected}) = 1 - \sum_{y \in \mathcal{V}} \min\big(p(y),\, q(y)\big)$$

注意对任意实数 $p(y), q(y)$ 均成立的代数恒等式：
$$p(y) - \min\big(p(y),\, q(y)\big) = \max\big(0,\, p(y) - q(y)\big)$$

因为 $\sum_{y \in \mathcal{V}} p(y) = 1$，我们可以将 $1$ 替换为 $\sum_{y \in \mathcal{V}} p(y)$：
$$P(\text{rejected}) = \sum_{y \in \mathcal{V}} p(y) - \sum_{y \in \mathcal{V}} \min\big(p(y),\, q(y)\big) = \sum_{y \in \mathcal{V}} \max\big(0,\, p(y) - q(y)\big)$$

这证明了残差分布 $p'(x)$ 的归一化分母 $Z = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))$ **恒等于 $P(\text{rejected})$**（它也等于总变差距离 $\text{TV}(p, q) = \frac{1}{2}\sum_y |p(y) - q(y)|$）。

#### 第三步：拒绝 + 重采样概率 $P(R_x)$
若 $P(\text{rejected}) = 0$，则处处有 $p(y) = q(y)$，永远不会发生拒绝，此时 $P(X = x) = \min(p(x), q(x)) = p(x)$。

若 $P(\text{rejected}) > 0$：
$$P(R_x) = P(\text{rejected}) \cdot p'(x) = P(\text{rejected}) \cdot \frac{\max\big(0,\, p(x) - q(x)\big)}{P(\text{rejected})} = \max\big(0,\, p(x) - q(x)\big)$$

#### 第四步：合并两种情况
将两个互斥事件的概率相加：
$$P(X = x) = \min\big(p(x),\, q(x)\big) + \max\big(0,\, p(x) - q(x)\big)$$

考察任意 $x \in \mathcal{V}$ 的两种穷尽情况：
* **情况 1（$p(x) \le q(x)$）：**
  $$\min\big(p(x),\, q(x)\big) = p(x), \qquad \max\big(0,\, p(x) - q(x)\big) = 0 \implies P(X = x) = p(x)$$
* **情况 2（$p(x) > q(x)$）：**
  $$\min\big(p(x),\, q(x)\big) = q(x), \qquad \max\big(0,\, p(x) - q(x)\big) = p(x) - q(x) \implies P(X = x) = q(x) + p(x) - q(x) = p(x)$$

在两种情况下，对每个 $x \in \mathcal{V}$ 都有 $P(X = x) = p(x)$。此外，若全部 $\gamma$ 个草稿 *token* 均被接受，*bonus token* 直接从 $p_{\gamma+1}(\cdot)$ 采样，显然也服从分布 $p_{\gamma+1}$。通过对 *token* 位置 $t = 1, 2, \dots, T$ 使用数学归纳法，整条生成序列的联合分布 $P(x_1, \dots, x_T)$ 与自回归目标模型**完全一致**。$\blacksquare$

---

## 4. 期望加速比与最优推测长度 $\gamma^*$

### 4.1 期望接受率 $\alpha$

定义**单步接受概率** $\alpha$（对前缀 $c$ 取期望）：
$$\alpha = \mathbb{E}_{c}\Big[ P(\text{accept at step } i \mid c) \Big] = \mathbb{E}_{c}\left[ \sum_{x \in \mathcal{V}} \min\big(p(x \mid c),\, q(x \mid c)\big) \right] = 1 - \mathbb{E}_c\big[\text{TV}(p, q)\big]$$

注意 $\alpha \in [0, 1]$ 严格由草稿与目标分布之间的总变差距离决定。对于对齐良好的草稿模型（例如用 `Llama-3.2-1B` 为 `Llama-3.1-70B` 起草，或 *EAGLE-2*），$\alpha$ 通常在 $0.65$ 到 $0.88$ 之间，具体取决于任务熵（代码/结构化文本/摘要最高，创意写作较低）。

### 4.2 每轮验证期望生成的 *Token* 数

采用标准简化假设（Leviathan 等，2023）：一轮内的各步接受事件 $A_1, A_2, \dots, A_\gamma$ 是独立同分布（i.i.d.）的 Bernoulli($\alpha$) 试验。设 $N \in \{1, 2, \dots, \gamma + 1\}$ 为单轮推测输出的 *token* 数：
* 当 $x_1$ 被拒绝时，$N = 1$（概率为 $1 - \alpha$）。
* 当 $x_1, \dots, x_{k-1}$ 被接受且 $x_k$ 被拒绝时，$N = k$（$1 \le k \le \gamma$，概率为 $\alpha^{k-1}(1 - \alpha)$）。
* 当全部 $\gamma$ 个草稿 *token* 都被接受时，$N = \gamma + 1$，产出 $\gamma$ 个草稿 *token* 外加 $1$ 个 *bonus token*（概率为 $\alpha^\gamma$）。

每轮期望输出的 *token* 数是一个截断几何级数：
$$\mathbb{E}[N] = \sum_{k=1}^{\gamma} k \cdot \alpha^{k-1}(1 - \alpha) + (\gamma + 1)\alpha^\gamma$$

利用 $P(N \ge k) = \alpha^{k-1}$（对 $k = 1, \dots, \gamma + 1$）展开求和：
$$\mathbb{E}[N] = \sum_{k=1}^{\gamma+1} P(N \ge k) = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \quad (\text{对于 } \alpha < 1)$$
（而当 $\alpha = 1$ 时，$\mathbb{E}[N] = \gamma + 1$。）

**数值验算：**
* 若 $\alpha = 0.8$ 且 $\gamma = 5$：$\mathbb{E}[N] = \frac{1 - 0.8^6}{1 - 0.8} = \frac{1 - 0.262144}{0.2} \approx 3.69\text{ tokens/round}$。
* 当 $\gamma \to \infty$ 时，$\mathbb{E}[N] \to \frac{1}{1 - \alpha}$（例如对于 $\alpha = 0.8$，每轮至多 $5.0$ 个 *token*，因为终究会发生的拒绝会截断链条）。

### 4.3 挂钟时间成本模型与期望加速比

设 $T_{\text{target}}(1)$ 为单次标准自回归目标模型 *forward pass* 的挂钟时间。定义**草稿-目标成本比** $c$：
$$c = \frac{T_{\text{draft}}(1)}{T_{\text{target}}(1)}$$
（例如，1B 草稿模型搭配 70B 目标模型时，理论上 $c \approx \frac{1}{70} \approx 0.014$，考虑 Python/*kernel launch* 开销后实践中通常为 $c \approx 0.03\text{--}0.08$。）

单轮推测执行包含：
1. $\gamma$ 次串行草稿 *forward pass*：$\gamma \cdot c \cdot T_{\text{target}}(1)$。
2. $1$ 次包含 $\gamma + 1$ 个 *token* 的目标并行验证 *pass*：$T_{\text{verify}}(\gamma + 1) = \tau(\gamma) \cdot T_{\text{target}}(1)$，其中在 *memory-bound* 区间内 $\tau(\gamma) \approx 1$。

因此，单轮挂钟时间为：
$$T_{\text{round}} = \big(\gamma c + \tau(\gamma)\big) \cdot T_{\text{target}}(1)$$

在标准 *memory-bound* 解码下（$\tau(\gamma) \approx 1$），相对基线目标解码的**期望挂钟加速比** $S(\alpha, \gamma, c)$ 为：
$$S(\alpha, \gamma, c) = \frac{\mathbb{E}[N] \cdot T_{\text{target}}(1)}{T_{\text{round}}} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

#### 数值示例
设 $\alpha = 0.80$，$c = 0.05$，且 $\gamma = 5$：
$$S = \frac{1 - 0.8^6}{(1 - 0.8)(5 \times 0.05 + 1)} = \frac{3.689}{1.25} \approx \mathbf{2.95\times}$$

如果过度推测，设 $\gamma = 20$（同样的 $\alpha = 0.80, c = 0.05$）：
$$S = \frac{1 - 0.8^{21}}{0.2 \times (20 \times 0.05 + 1)} = \frac{4.954}{2.00} \approx 2.48\times \quad (\text{反而更慢！})$$

### 4.4 推导最优推测长度 $\gamma^*$ 与大 *Batch Size* 下的坍塌

为什么 $\gamma = 20$ 反而不如 $\gamma = 5$？因为分子 $1 - \alpha^{\gamma+1}$ 以指数速度饱和趋向 $1$，而分母 $\gamma c + 1$ 则线性无界增长。

将 $\gamma$ 视为连续变量并对 $\ln S(\gamma)$ 关于 $\gamma$ 求导：
$$\frac{d}{d\gamma} \ln S(\gamma) = \frac{-\alpha^{\gamma+1} \ln \alpha}{1 - \alpha^{\gamma+1}} - \frac{c}{\gamma c + 1} = 0$$

在最优点 $\gamma^*$ 处：
$$\alpha^{\gamma^* + 1} \left( c - (\gamma^* c + 1)\ln \alpha \right) = c$$

在实践中，由于 $\gamma \in \mathbb{Z}^+$ 取值很小（$2 \le \gamma \le 12$），*serving engines* 会直接枚举评估 $S(\alpha, \gamma, c)$，或根据滚动接受率动态调整 $\gamma$（例如当全部 $\gamma$ 个 *token* 都被接受时将 $\gamma$ 加 $1$，当提前被拒绝时减小 $\gamma$）。

#### 为何大 *Batch Size* $B$ 会压缩 *Speculative* 加速比
当以大 *batch size* $B$（例如 $B = 64$ 或 $128$）提供服务时，$\tau(\gamma)$ **不再约等于 $1$**：
* 在 $B = 64$ 且 $\gamma = 5$ 时，目标验证 *pass* 同时处理 $B(\gamma + 1) = 384$ 个 *token*——这把目标模型推过了 GPU *Roofline* 的 *ridge point*（H100 上为 $295\text{ FLOPs/byte}$），直接进入 ***compute-bound* 区间**！
* 一旦进入 *compute-bound*，$\tau(\gamma)$ 随 $\gamma + 1$ 线性放大：$\tau(\gamma) \approx \frac{B(\gamma+1)}{I_{\text{ridge}}}$。
* 更糟的是，每个被拒绝的 *token* 都浪费了原本可用于计算其他请求有效 *token* 的 *FLOPs*。因此，*speculative decoding* 在**中低 *batch size*（$B \le 16\text{--}32$）下能提供最大加速比（$2\times\text{--}3.5\times$）**，而在饱和的 *compute-bound* 大 *batch* 场景下收益会急剧缩小甚至降低总吞吐——除非 $c \ll 1$ 且 $\alpha > 0.85$。

---

## 5. 控制流与执行时序图

### 5.1 *Speculative* 验证与回滚决策循环

```mermaid
flowchart TD
    Start["开始 Decode 步 (前缀长度 L_ctx)"] --> DraftLoop["Draft 阶段: 提出 gamma 个 token x_1..x_gamma 及概率 q_1..q_gamma"]
    DraftLoop --> Verify["Target 并行验证: 对 x_0..x_gamma 执行 1 次 Forward Pass -> p_1..p_gamma+1"]
    Verify --> InitIdx["初始化 i = 1, accepted = empty"]
    InitIdx --> CheckBound{"i <= gamma ?"}
    CheckBound -- "是" --> DrawR["采样 r ~ Uniform(0, 1) 并计算 ratio = min(1, p_i(x_i) / q_i(x_i))"]
    DrawR --> AcceptCond{"r <= ratio ?"}
    AcceptCond -- "是 (Accept)" --> AppendTok["将 x_i 追加到 accepted; i = i + 1"]
    AppendTok --> CheckBound
    AcceptCond -- "否 (在 i 处 Reject)" --> Resample["计算残差分布 p_res = norm(max(0, p_i - q_i)); 采样 x'_i ~ p_res"]
    Resample --> Rollback["KV Cache 回滚: 保留 L_ctx + (i - 1) 槽位; 丢弃 i..gamma 槽位"]
    Rollback --> EmitPartial["输出 accepted + x'_i; 下一轮 x_0 = x'_i"]
    CheckBound -- "否 (全部 gamma 个均接受)" --> Bonus["采样 Bonus Token x_gamma+1 ~ p_gamma+1"]
    Bonus --> KeepKV["保留 Target KV 槽位直至 L_ctx + gamma"]
    KeepKV --> EmitAll["输出 accepted + x_gamma+1; 下一轮 x_0 = x_gamma+1"]
    EmitPartial --> Done["更新前缀长度并检查 EOS / Max Tokens"]
    EmitAll --> Done
```

### 5.2 *Draft-Verify-Rollback* 交互时序

```mermaid
sequenceDiagram
    participant Sched as "Inference Scheduler"
    participant Draft as "Draft Model M_q"
    participant Target as "Target Model M_p"
    participant KV as "Paged KV Cache"

    Sched->>Draft: 从 x_0 出发提出 gamma=4 个 token
    activate Draft
    Note over Draft: 4 步串行轻量前向 (x_1, x_2, x_3, x_4)
    Draft-->>Sched: 返回 tokens [x_1, x_2, x_3, x_4] 与概率 [q_1..q_4]
    deactivate Draft

    Sched->>Target: 并行验证 [x_0, x_1, x_2, x_3, x_4] (1 次 batched forward pass)
    activate Target
    Target->>KV: 读取历史 KV + 写入 pos..pos+4 的候选 KV
    KV-->>Target: 注意力上下文一次性加载
    Target-->>Sched: 返回 logits/概率 [p_1, p_2, p_3, p_4, p_5]
    deactivate Target

    Note over Sched: Rejection Sampling 循环
    Note over Sched: i=1: r_1 <= min(1, p_1/q_1) -> 接受 x_1
    Note over Sched: i=2: r_2 <= min(1, p_2/q_2) -> 接受 x_2
    Note over Sched: i=3: r_3 > min(1, p_3/q_3) -> 拒绝 x_3 (丢弃 x_4)
    Note over Sched: 从 norm(max(0, p_3 - q_3)) 重采样 x'_3

    Sched->>KV: 将 Target 与 Draft KV 指针回滚至 pos + 2 (释放 x_3, x_4 块)
    Sched-->>Sched: 输出 [x_1, x_2, x'_3] 并设置下一轮 x_0 = x'_3
```

---

## 6. 核心要点与常见失效模式

| 失效模式 / 陷阱 | 根本原因 | 缓解措施 |
| :--- | :--- | :--- |
| **静默分布偏移（*Silent distribution shift*）** | 在应用 *temperature*/*top-$p$* 掩码之前计算 $p_i(x)$，或随机状态不匹配 / $p_i - q_i$ 在 *FP16* 下发生下溢 | 在计算 $p_i$ 之前施加完全相同的 *logit processors*；在减法与归一化前将概率转换为 ***FP32*** |
| **高并发下的投机减速** | 当 $B(\gamma + 1) > I_{\text{ridge}}$ 时目标验证进入 *compute-bound* 区间 | 当 *batch* 总 *token* 数超过硬件 *ridge* 阈值时动态关闭或收缩 $\gamma \to 0$ |
| **草稿 *KV cache* 状态分叉** | 草稿模型遗漏重采样出的 $x'_k$，或跳过被拒绝 *token* 却未回退自身 *KV* 状态 | 将草稿 *KV* 回滚同步至 `L_ctx + num_accepted`，并将已接受 + 重采样 *token* 作为草稿追赶（*catch-up*）输入 |
| **词表 / *Tokenizer* 不匹配** | 草稿与目标 *tokenizer* 对字符串的切分不同（例如 *byte fallback* 差异） | 要求严格共享同一词表/*tokenizer*（或使用同家族草稿模型 / *EAGLE* / *Medusa* 头；见专题 2） |

---

[关卡 7 目录](./README.md) | [下一篇：Drafting 架构](./02-drafting-architectures.md) | [完整教学大纲](../../syllabus.md)
