# 05 — *Logit Masking* 与 *Jump-Forward Decoding*

[上一篇：04 — *Constrained Decoding* 与结构化输出](./04-constrained-decoding-structured-outputs.md) | [关卡 4 概览](./README.md)

---

一旦文法识别器确定了当前步骤中哪些 *token* 是合法的，GPU 就必须在不因 CPU-GPU 传输而停顿、也不在可预测语法上浪费 *forward pass* 的前提下强制执行该规则。本模块将阐述 *bitmask* 如何在 GPU 显存中高效应用、采样顺序如何防止崩溃，以及如何通过 *Jump-Forward Decoding* 跳过确定性的 *schema* 模板字符。

## 核心概念与基础术语

本模块中使用的所有数学、GPU *kernel* 与解码概念均按依赖顺序定义如下：

* **词表（$V$，$|V|$）、`LM Head` 与 Logits（$\mathbf{z}$）：** **词表**是模型可生成的全部 $|V|$ 个 *token* 的集合（例如 Llama-3 中为 $128{,}256$）。**`LM Head`** 是输出原始未归一化分数（称为 ***logits***，$\mathbf{z} \in \mathbb{R}^{|V|}$）的最终线性层。
* **文法引擎、解析器状态（$q$）与有效性掩码（$\mathbf{m}$）：** 文法识别器（模块 04 中的 DFA/PDA）追踪当前语法状态 $q$，并输出二值**有效性掩码** $\mathbf{m} \in \{0, 1\}^{|V|}$（`1` = 允许，`0` = 禁止）。
* **Temperature（$T$）、Softmax、贪心 `argmax` 与多项式采样（`torch.multinomial`）：** **Softmax** 将 *logits* 转换为总和为 $1.0$ 的概率。**Temperature（$T > 0$）**在 Softmax 前缩放 *logits* 以控制随机性。**贪心 `argmax`** 选取概率最高的单个 *token*，而**多项式采样**则按概率加权随机抽取 *token*。
* **IEEE-754 `-INFINITY`、FP16/BF16 与 `NaN` 死状态：** **`-INFINITY`** 是标准的 IEEE-754 负无穷（$\exp(-\infty) = 0$）。**FP16/BF16** 是 16 位浮点数（FP16 的有限最小值仅为 $-65{,}504$）。若所有 *token* 都被屏蔽（$\sum m_j = 0$，即**死状态**），Softmax 会产生 **`NaN`**（*Not a Number*），导致 GPU 采样崩溃。
* **按位打包 `uint32` Bitmask vs. 稠密掩码：** ***Bitmask*** 将 32 个 *token* 的有效性标志（每个占 1 比特）打包进单个 32 位无符号整数（`uint32`），体积比稠密 `float32` 掩码小 $32\times$。
* **HBM、PCIe、Pinned Host Memory（`cudaHostAlloc`）、`cudaMemcpyAsync` 与 `cudaStreamSynchronize()`：** **HBM** 是 GPU 显存；**PCIe** 是 CPU-GPU 总线；***pinned memory*** 是页锁定的 CPU RAM，允许通过 **`cudaMemcpyAsync`** 执行非阻塞 **H2D**（*Host-to-Device*）传输。**`cudaStreamSynchronize()`** 会强制 CPU 暂停直至 GPU 完成任务，破坏异步重叠并推高 **ITL**（*Inter-Token Latency*）。
* **CUDA Kernel、Grid、Block、Thread 与 `__restrict__`：** 一个 **CUDA *kernel*** 启动一个线程块（**block**）构成的网格（**grid**）；每个线程（**thread**）直接在 HBM 中处理一个 `uint32` 字（32 个 *token*），`__restrict__` 向编译器保证指针之间不存在内存重叠。
* **采样流水线（Penalties、Top-$k$、Top-$p$ / Nucleus、非交换性）：** **Presence/frequency/repetition 惩罚项**降低已生成 *token* 的权重；**Top-$k$** 仅保留概率最高的 $k$ 个 *token*；**Top-$p$（*nucleus*）**保留累积概率达到 $\ge p$ 的最小头部前缀。由于这些步骤具有**非交换性**（顺序不可互换），文法掩码必须运行在 Top-$k$ / Top-$p$ *之前*。
* **信息熵（$H = 0$）与 Jump-Forward Decoding（单出度转移压缩）：** **信息熵（$H$）**衡量不确定性；$H = 0$ 意味着只存在唯一一个合法的后续字符串（例如 `", "currency": "`）。***Jump-Forward Decoding*** 将由**出度为 1** 的 DFA/CFG 状态构成的链（无分支、无提前 `<EOS>`）压缩为单个无需采样即可直接输出的确定性字符串 $S_{\text{det}}$。
* **KV Cache、`RoPE`、`BlockManager` 与 Mini-Prefill（GEMM）：** 即使跳过采样，后续 *token* 在计算注意力时仍必须能够看到带有准确 **`RoPE`**（*Rotary Position Embedding*）位置的 $S_{\text{det}}$。***Mini-prefill*** 在 **`BlockManager`** 中分配 *KV* 块，并通过**单次并行 GEMM *forward pass***（仅读取 1 次 HBM 权重）处理全部 $k$ 个跳过的 *token*，替代 $k$ 次串行 *decode* 步。
* **BPE 重分词（Retokenization）、Token Healing、`logprobs` 与 Ragged Attention（`FlashInfer`/`FlashAttention varlen`）：** 由于 **BPE**（*Byte-Pair Encoding*）不满足同态性（$\text{encode}(A) + \text{encode}(B) \neq \text{encode}(A+B)$），**后缀重分词 / *token healing*** 会在跳跃边界处重新合并 *token*（必要时回滚 1–2 个 *KV token*），避免出现分布外切分。**`logprobs`** 是逐 *token* 的对数概率，而 ***ragged attention*** 则在同一 *continuous batch* 中混合执行 $k$-*token* 的 *mini-prefill* 与 1-*token* 的 *decode*。

---

## 1. *Softmax* 前 *Logit Masking* 数学原理

一旦文法引擎为当前解析器状态 $q$ 确定了二值有效性掩码 $\mathbf{m} \in \{0, 1\}^{|V|}$，采样器就会直接将约束施加在 `LM Head` 输出的原始未归一化 *logit* 向量 $\mathbf{z} \in \mathbb{R}^{|V|}$ 上：

$$\tilde{z}_i = \begin{cases} z_i & \text{if } m_i = 1 \\ -\infty & \text{if } m_i = 0 \end{cases}$$

将 $\tilde{\mathbf{z}}$ 送入带 *temperature* 缩放的 Softmax（$T > 0$）：

$$p_i = \frac{\exp(\tilde{z}_i / T)}{\sum_{j=1}^{|V|} \exp(\tilde{z}_j / T)} = \frac{m_i \cdot \exp(z_i / T)}{\sum_{j : m_j = 1} \exp(z_j / T)}$$

由于 $\exp(-\infty) = 0$，每一个非法 *token* 获得的**精确概率均为 $0$**，永远不可能被多项式采样或贪心 `argmax` 选中。尤为关键的是，对于任意两个*合法* *token* $a, b$（$m_a = m_b = 1$），它们的相对概率比值被完整保留、毫发无损：

$$\frac{p_a}{p_b} = \exp\left(\frac{z_a - z_b}{T}\right)$$

### 数值边界情况与精度陷阱
1. **为什么使用 $-\infty$ 而不是 `-1e4` 或 `-1e9`？**
   * 在 FP16/BF16 中使用 `-1e4` 并不总能令 $\exp(-10000) = 0$——当合法 *logits* 本身异常偏负或 *temperature* $T$ 很大时（例如 $T = 10 \implies -1000$），非法 *token* 仍可能获得非零概率。更糟糕的是，FP16 中的最大有限负数仅为 $-65{,}504$，因此 `-1e9` 无论如何都会溢出为 `-inf`（或者在某些 *kernel* 中引发溢出警告）。务必始终赋予精确的 IEEE-754 `-INFINITY`（Python 中的 `-math.inf` / CUDA 中的 `-INFINITY`）。
2. **全屏蔽死状态（`NaN` 崩溃）：**
   * 如果 $\sum_{j} m_j = 0$（所有 *token* 都被屏蔽为 $-\infty$，成因可能是错误的正则表达式、不可达的接受状态，或在规则中途触及 `max_tokens`），数值稳定的 Softmax（`logits - logits.max()`）会计算出 $\max_j \tilde{z}_j = -\infty$，继而得到 $\exp(-\infty - (-\infty)) = \exp(\text{NaN}) = \text{NaN}$，导致 `torch.multinomial` 触发 CUDA 设备端断言崩溃！生产级采样器会显式断言 `bitmask.any()`，或在检测到死状态时回退为强制输出 `<EOS>`。

---

## 2. *Bitmask* 表示与施加开销（CPU vs. GPU *Kernel*）

在批大小为 $B$、词表大小 $|V| = 128{,}256$（Llama-3）或 $|V| = 151{,}936$（Qwen-2.5）的 *continuous batch* 上施加词表掩码，如果实现方式天真，会带来不可忽视的内存与 PCIe 带宽开销。

### 2.1 稠密浮点/布尔掩码 vs. 按位打包 `uint32` *Bitmask*

| 表示方式（`B = 64, |V| = 128,256`） | 每条序列字节数 | 每步整个 *Batch* 载荷 | PCIe Gen4 (25 GB/s) 传输耗时 |
| :--- | :--- | :--- | :--- |
| 稠密 `float32` 加法掩码（`0.0` / `-inf`） | $513.0\text{ KB}$ | $32.83\text{ MB}$ | $\sim 1.31\text{ ms}$ + 巨额 CPU 分配 |
| 稠密 `bool` 掩码（`1 byte/token`） | $128.3\text{ KB}$ | $8.21\text{ MB}$ | $\sim 0.33\text{ ms}$ |
| **按位打包 `int32`/`uint32` *bitmask***（`1 bit/token`） | **$16.03\text{ KB}$** | **$1.03\text{ MB}$** | **$\sim 41\,\mu\text{s}$**（缩小 $32\times$！） |

### 2.2 CPU 掩码反模式 vs. GPU *Bitmask Kernel*

**CPU 掩码陷阱：**
如果引擎将 *logits* 从 GPU $\to$ CPU 拷贝回来（例如在 PyTorch 中调用 `logits.cpu()`），在 Python/NumPy 中执行掩码后再拷贝回 CPU $\to$ GPU，这会立即强制触发一次 **`cudaStreamSynchronize()`** 停顿——阻塞 CPU 直到所有已入队 GPU *kernel* 执行完毕——并且需要跨 PCIe 往返传输两遍 $B \times |V| \times 4\text{ bytes}$（$B=64$ 时约 $33\text{ MB}$），彻底阻断异步 CPU-GPU 重叠，往往为每个 *decode* 步增加 $3\text{–}10\text{ ms}$（使 *ITL* 翻倍！）。

**生产级方案——融合 GPU *Bitmask Kernel*（XGrammar / FlashInfer / vLLM）：**
1. CPU 文法引擎不再为每个 *token* 存储 1 个 `bool`（1 字节）或 1 个 `float32`（4 字节），而是将 32 个布尔标志打包进单个 `uint32` 整数的 32 个比特位中——将 128,256 *token* 的掩码从 $513\text{ KB}$（`float32`）压缩到 **$16.03\text{ KB}$**。引擎把这个紧凑的 `[batch_size, ceil(|V| / 32)]` 数组写入 ***pinned host memory***（`cudaHostAlloc`），随后发起单次非阻塞 `cudaMemcpyAsync` H2D 传输（$B=64$ 时约 $1\text{ MB}$）。
2. 启动一个轻量级 CUDA *kernel*，网格配置为 `grid = (batch_size, ceil(|V| / (32 * BLOCK_THREADS)))`，每个 CUDA 线程直接在 HBM 中解包 1 比特（或每线程处理 1 个 `uint32` 字 = 32 个 *token*）：

```cpp
// 融合 GPU Bitmask 施加 Kernel（1 个线程通过 1 个 uint32 字处理 32 个词表 logits）
__global__ void apply_token_bitmask_kernel(
    float* __restrict__ logits,          // [batch_size, vocab_size]
    const uint32_t* __restrict__ bitmask, // [batch_size, ceil_div(vocab_size, 32)]
    const int vocab_size,
    const int bitmask_stride)
{
    const int seq_idx = blockIdx.x;
    const int word_idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int base_token = word_idx * 32;
    if (base_token >= vocab_size) return;

    const uint32_t mask_word = bitmask[seq_idx * bitmask_stride + word_idx];
    // 快速路径：若全部 32 个 token 均合法 (0xFFFFFFFF)，完全跳过 HBM 写入！
    if (mask_word == 0xFFFFFFFFu) return;

    float* row_logits = logits + seq_idx * vocab_size;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        const int tok = base_token + b;
        if (tok < vocab_size && !((mask_word >> b) & 1u)) {
            row_logits[tok] = -INFINITY;
        }
    }
}
```

在 H100（$3.35\text{ TB/s}$ HBM3）上，读写 `[64, 128256]` 个 float32 *logits*（$32.8\text{ MB}$）仅耗时：

$$T_{\text{mask\_kernel}} \approx \frac{32.8\text{ MB}}{3.35\text{ TB/s}} \approx 9.8\,\mu\text{s}$$

并且 GPU-CPU 同步惩罚为 $0\text{ ms}$！（同时 `if (mask_word == 0xFFFFFFFFu) return;` 使同一混合 *batch* 中不受约束的序列能够完全跳过写操作。）

---

## 3. 与采样参数的交互（Temperature、Top-$k$、Top-$p$、惩罚项）

`Sampler` 流水线内部各操作的**执行顺序**在数学上不满足交换律。把文法 *bitmask* 放在 Top-$k$ 或 Top-$p$ 之后，会导致静默的质量退化甚至直接崩溃。

### 3.1 证明为何文法掩码必须先于 Top-$k$ 和 Top-$p$

假设文法当前处于期望 JSON 左花括号 `{` 的状态（即 `m['{'] = 1`，而所有日常对话 *token* 的 `m = 0`），模型未经掩码的前 5 高 *logits* 为：
`[("Sure": 12.1), ("Here": 11.8), ("\n": 10.4), ("```": 9.9), ("The": 9.1), ..., ("{": 4.2)]`。

* **错误顺序（`Top-k=5` $\to$ `Grammar Mask`）：**
  1. `Top-k=5` 仅保留 `{"Sure", "Here", "\n", "```", "The"}`，并将 `"{": 4.2` 置为 $-\infty$。
  2. `Grammar Mask` 接着将剩余 5 个 *token* 也全部置为 $-\infty$。
  3. **结果：** $V$ 中所有 *token* 均变为 $-\infty$ $\implies$ **`NaN` 崩溃！**
* **错误顺序（`Top-p=0.9` $\to$ `Grammar Mask`）：**
  1. 未掩码的概率分布给 `"{": 4.2` 分配了 $0.0003$ 的概率，落在 $0.90$ 累积概率核（*nucleus*）之外。
  2. `Top-p` 将 `"{"` 剪枝为 $-\infty$。
  3. `Grammar Mask` 剪掉其余所有 *token* $\implies$ **`NaN` 崩溃！**

### 3.2 规范且正确的采样流水线顺序

1. **Presence / Frequency / Repetition 惩罚项：** 首先施加在原始 *logits* $z_i$ 上（使重复出现的合法 *token* 在硬约束前按比例受到惩罚）。
2. **文法 / FSM *Bitmasking*：** 对所有 $m_i = 0$ 的位置置 $\tilde{z}_i = -\infty$。
3. **Temperature 缩放：** 对 $T > 0$ 计算 $\tilde{z}_i \leftarrow \tilde{z}_i / T$（在 $-\infty$ 上保持不变，因为 $-\infty / T = -\infty$）。若 $T = 0$，直接对 $\tilde{\mathbf{z}}$ 取 `argmax` 并结束。
4. **Softmax：** 严格在 $m_i = 1$ 的子集上计算归一化的合法概率分布 $\mathbf{p}$。
5. **Top-$k$ 过滤：** 仅保留概率最高的 $k$ 个**合法** *token*（上限自动受 $\min(k, |V_{\text{valid}}|)$ 约束，因此若只有 2 个合法 *token*，则两者都会保留）。
6. **Top-$p$（Nucleus）过滤：** 将剩余合法 *token* 按概率降序排列，保留累积概率 $\ge p$ 的最小前缀（始终至少保留排名第 1 的合法 *token*，确保集合永不为空！），并重新归一化。
7. **多项式抽取：** 按 $\mathbf{p}_{\text{filtered}}$ 采样 $t^* \sim \mathbf{p}_{\text{filtered}}$。

---

## 4. *Jump-Forward Decoding*（确定性快进）

### 4.1 生成可预测模板字符的开销

考虑生成一个匹配固定 *schema* 的 JSON 对象：

```json
{"transaction_id": "tx_98412", "currency": "USD", "status": "approved"}
```

仔细观察该字符/*token* 流：
* `{"transaction_id": "` $\to$ 仅由 *schema* 即可 **100% 确定**（熵 $H = 0$！）。
* `tx_98412` $\to$ 随机载荷（模型必须真正进行计算）。
* `", "currency": "` $\to$ **100% 确定**！
* `USD` $\to$ 随机枚举选择。
* `", "status": "` $\to$ **100% 确定**！
* `approved` $\to$ 随机枚举选择。
* `"}` $\to$ **100% 确定**！

在标准的逐 *token* *constrained decoding* 中，**每一个结构 *token***——`{"`、`transaction`、`_id`、`":`、` "`、`",`、` currency`、`":`、` "`……——都会触发一次**独立的 *memory-bandwidth-bound* GPU *decode forward pass***，从 HBM 完整读取一遍 $W$ GB 的模型权重，仅仅为了采样一个在掩码后概率为 $p = 1.0$ 的 *token*！在结构化 JSON 生成中，通常有 **40% 到 60%** 的 *decode* 步在文法约束下信息熵为零。

### 4.2 压缩 FSM 快进机制

由 SGLang 与 Guidance 率先落地的 ***Jump-Forward Decoding***，将 DFA/CFG 内部的确定性链条折叠为无需采样的跳跃：

1. **单出度转移压缩（离线 / 编译期）：**
   在字节级 DFA $M = (Q, \Sigma, \delta, q_0, F)$ 中，识别任意一条满足如下条件的最大状态链 $q_0 \xrightarrow{c_1} q_1 \xrightarrow{c_2} \dots \xrightarrow{c_k} q_k$：链上每个中间状态 $q_0, \dots, q_{k-1}$ 的**出度恰好为 1**（仅有一个合法的下一字节，且 $q_0 \dots q_{k-1}$ 中没有任何一个是可以提前输出 `<EOS>` 的接受状态）。
   将整条链替换为一条**压缩跳跃边（*compressed jump edge*）**：
   $$q_0 \xrightarrow{S_{\text{det}} = c_1 c_2 \dots c_k} q_k$$
2. **运行时快进：**
   解析器一旦进入 $q_0$：
   * 立即将 $S_{\text{det}}$ 直接写入请求的输出缓冲区，**无需运行 *decode* 步或采样**！
   * 解析器状态直接跳转至 $q_k$（下一个模型真正拥有 $\ge 2$ 个合法选择的分支点）。
3. **加速收益：**
   若一条回复跨 5 个字段共包含 40 个载荷 *token* 与 35 个确定性结构 *token*：
   * 标准 *constrained decoding*：**75 次 GPU *forward pass***（读取模型权重 75 次）。
   * *Jump-forward decoding*：**约 40 次 GPU *forward pass***（*decode* 步数减少约 $\approx 1.88\times$，结构化记录的端到端延迟降低近 $2\times$！）。

---

## 5. 跳跃期间的 *KV Cache* 一致性与重分词陷阱

跳过 $S_{\text{det}}$ 的 *forward pass* 会引入一项严苛的数学要求：**后续注意力层仍然需要在 *KV Cache* 中保有每一个被跳过 *token* $t_1, \dots, t_k$ 的精确 Key 与 Value 向量！**

如果将 $S_{\text{det}}$ 从 *KV Cache* 中省去，模型就会丢失位置感知（`RoPE` 位置错位），在生成 `"USD"` 时也无法关注到前面的字段名 `"currency": "`。

### 5.1 解决 *KV* 一致性：批处理 *Mini-Prefill* vs. 串行 *Decode*

*Jump-Forward Decoding* 并非完全跳过 *Transformer* 计算（那样会漏掉 `", "currency": "` 的 Key/Value 向量并破坏后续注意力），而是将 **$k$ 步串行 *memory-bound decode*** 转化为 **1 次并行 *mini-prefill***：

1. 将 $S_{\text{det}}$ 分词为 $k$ 个 *token* ID $[t_1, t_2, \dots, t_k]$。
2. 在 `BlockManager` 中一次性为全部 $k$ 个 *token* 分配 *KV* 槽位。
3. 将这 $k$ 个 *token* 一并调度到**紧接着的下一轮迭代**中（`num_scheduled_tokens = k`，与 *continuous batch* 中的其他 *decode* / *chunked-prefill* 请求同行！）。
4. GPU 从 HBM 读取**一次**模型权重（通过 GEMM 并行计算全部 $k$ 个跳跃 *token* 的 QKV、RoPE、Attention 与 MLP，在分页 *KV* 池中填充它们精确的 K/V 向量，并仅返回最后一个 *token* $t_k$ 的 *logits* 用来采样 $t_{k+1}$！）。

$$\text{Decode 代价: } k \times T_{\text{weight\_read}} \quad \Longrightarrow \quad \text{Jump-Forward Mini-Prefill: } 1 \times T_{\text{weight\_read}}$$

### 5.2 BPE 重分词（“*Token Healing*”）陷阱

跨 BPE *token* 边界跳跃字符串 $S_{\text{det}}$ 时存在一个微妙的边界情况：**BPE 编码不满足同态性**：

$$\text{encode}(A) + \text{encode}(B) \neq \text{encode}(A + B)$$

**具体失效示例：**
* 假设模型刚刚生成了 `{"user`，紧接着跳过了 `": "`。
* 如果你天真地孤立对 `S_det = '": "'` 分词，BPE 会产出 `[token('":'), token(' "')]`。
* 等一下——如果模型在完整字符串 `'{"user": "Alice'` 上的规范 BPE 合并规则原本是将 `'": "'` 合并成单个 *token* `token('": "')`，或者将 `' "' + 'Alice'` 合并成 `token(' "Alice')` 呢？
* 向 *KV Cache* 塞入 `[token('":'), token(' "')]` 会引入**不自然的、分布外的 BPE 切分 *token***，轻微改变注意力激活值，从而损害下游生成质量！

**生产引擎如何修复这一问题：**
1. **后缀重分词（SGLang）：** 将 $S_{\text{det}}$ 拼接到已累积的字符串末尾，在最近的后缀边界上重新运行 BPE *tokenizer*（若发生跨边界合并，则在 *KV Cache* 中回滚 1–2 个末尾 *token*），并将规范重合并后的 *token* 作为 *mini-prefill* 分块进行调度。
2. **等待合并 / 安全前缀边界：** 仅跳跃到保证不会与下一个未知载荷 *token* 合并的空白/标点边界为止，或者通过 *Token Healing* 掩码让模型自己采样边界 *token*。

### 5.3 注意事项：`logprobs` 与 *Batch* 同步
* 如果调用方为每个输出 *token* 请求了 `logprobs=True`，*mini-prefill* 会依据因果前缀移位一次性算出所有 $k$ 个跳跃 *token* 的精确对数概率——不会丢失任何信息！
* 在异构 *continuous batch* 中，将一条跳跃 $k=8$ 个 *token* 的请求与 63 条各自 *decode* 1 个 *token* 的请求混排，需要支持在同一 *forward pass* 内为请求 A 处理 `q_len = 8`、为请求 B..Z 处理 `q_len = 1` 的 ***Chunked Prefill* / *ragged attention kernel***（`FlashInfer` / `FlashAttention varlen`）。

---

## 6. *Logit Masking* 与 *Jump-Forward* 控制流

### 6.1 决策逻辑流程图

```mermaid
flowchart TD
    StepStart["进入请求 i 的第 t 步\n当前文法状态 q"] --> CheckJump{"状态 q 是否具有\n出度 == 1 的链?"}

    CheckJump -->|"是 (确定性片段 S_det)"| Jump["直接输出 S_det\n推进文法状态 q -> q_k"]
    Jump --> Retok["规范 BPE 重分词\n(若发生合并则回滚边界)"]
    Retok --> MiniPrefill["将 k 个跳跃 Token 调度为\n单步 Mini-Prefill\n(仅 1 次权重读取即填充 KV Cache)"]
    MiniPrefill --> SampleNext

    CheckJump -->|"否 (>= 2 个合法分支)"| FetchMask["获取 16 KB uint32 Bitmask[q]\n(XGrammar / Outlines / llguidance)"]
    FetchMask --> H2D["异步 H2D 拷贝至 Pinned GPU 缓冲区"]
    H2D --> Forward["运行 GPU Forward Pass\n-> 原始 Logits z[|V|]"]
    Forward --> Kernel["GPU Bitmask Kernel:\n将非法 z_i 置为 -INF"]
    Kernel --> SampleNext["Temperature -> Softmax ->\nTop-k -> Top-p -> 采样 t*"]
    SampleNext --> Advance["推进解析器状态 q' = delta(q, t*)"]
```

### 6.2 标准 *Constrained Decoding* vs. *Jump-Forward* 时序图

```mermaid
sequenceDiagram
    autonumber
    participant Sched as 引擎调度器
    participant FSM as 文法 / 跳跃引擎
    participant GPU as GPU Worker

    Note over Sched,GPU: 标准逐 Token Constrained Decoding (JSON 键前缀需 7 轮)
    loop 7 个独立 Decode 步 (读取模型权重 7 次)
        FSM->>GPU: Step s - 拷贝 16 KB bitmask[q_s]
        GPU->>GPU: 读取 W GB 权重 + 掩码 logits + 采样 1 个确定性 token
        GPU-->>FSM: 返回确定性 token (花括号、引号、name、冒号、引号)
    end

    Note over Sched,GPU: Jump-Forward Decoding (JSON 键前缀仅需 1 次 Mini-Prefill)
    Sched->>FSM: 查询状态 q0
    FSM-->>Sched: 检测到单出度链 -> 跳跃 S_det -> 推进至 q_val
    Sched->>Sched: 将 S_det 分词 -> [t1, t2, t3] (k=3 个 token)
    Sched->>GPU: 调度 1 次 Mini-Prefill [t1, t2, t3] + bitmask[q_val]
    GPU->>GPU: 仅读取 W GB 权重一次 -> 填充 KV Cache -> 在 q_val 掩码 logits -> 采样值 token
    GPU-->>FSM: 返回首个载荷 token (例如 Alice)
```

---

## 导航

* **上一篇：** [04 — *Constrained Decoding* 与结构化输出](./04-constrained-decoding-structured-outputs.md)
* [关卡 4 概览](./README.md)
