# 02. *Drafting* 架构

[上一篇：Speculative Decoding 基础](./01-speculative-decoding-foundations.md) | [关卡 7 目录](./README.md) | [下一篇：层内与层间并行](./03-intra-and-inter-layer-parallelism.md)

尽管投机验证（*speculative verification*）在数学上保证了精确的输出质量，其真实加速比却完全取决于候选 *token* 是如何被提出的。本指南对比了推理引擎生成草稿 *token* 的四种主要方式——从独立的轻量级小模型到零参数的文本匹配方法。

---

## 核心概念与术语

下文按依赖顺序定义了本文涉及的全部技术术语、模型组件与 *drafting* 机制：

* ***Token*、词表（$\mathcal{V}$）、*Logits* 与 *Softmax*：** *token* 是文本的基本单元；**词表** $\mathcal{V}$ 是模型所知晓的全部 *token* 构成的有限字典。***logits*** 是每个 *token* 对应的原始未归一化分数，经 ***softmax*** 函数转化为概率分布。
* ***Speculative Decoding*、目标模型（$M_p$）、草稿模型（$M_q$）、$\gamma$、$\alpha$ 与 $c$：** ***speculative decoding*** 使用快速的 **草稿** 机制（$M_q$）提出 $\gamma$ 个候选 *token*，再由大型 **目标模型**（$M_p$）在单次并行 *pass* 中验证。性能由单步**接受率**（$\alpha$）、**每轮平均接受 *token* 数**（$\tau$）以及**草稿-目标成本比**（$c = T_{\text{draft}} / T_{\text{target}}$）共同决定。
* ***Transformer*、隐藏状态（$h_t, f_t$）、嵌入表（$E$）与 *LM Head*（$W_{\text{lm}}$）：** ***Transformer*** 通过顺序网络层处理 *token*，产生内部向量即**隐藏状态（*hidden states*）**（$h_t$ 或 $f_t \in \mathbb{R}^d$，其中 $d$ 为模型隐藏维度）。**嵌入表（*embedding table*）**（$E$）将 *token ID* 映射为向量；***LM head***（$W_{\text{lm}}$）是将顶层隐藏状态映射到词表 *logits* 的最终线性层。
* ***Prefill*、*Decode*、*TTFT*、*KV Cache* 与 *VRAM*：** ***Prefill*** 并行处理提示词以填充 ***KV cache***（保存的 *Key*/*Value* 注意力向量）；***TTFT***（*Time-To-First-Token*）是输出第一个 *token* 的延迟；***Decode*** 顺序生成后续 *token*；***VRAM***（*Video RAM*）即 GPU 显存。
* ***Tokenizer*（*Byte-Level BPE* / *SentencePiece*）与 *BOS*/*EOS*：** ***tokenizer*** 使用 ***Byte-Level BPE***（字节级字节对编码）或 ***SentencePiece*** 等算法将原始文本转换为整数 *token ID*。***BOS*** 和 ***EOS*** 是标记序列开始（*Beginning of Sequence*）和结束（*End of Sequence*）的特殊控制 *token*。
* ***CUDA Stream*、*Tensor Parallelism*（*TP*）、`AllReduce`、*GEMV* 与 *Tensor Cores*：** ***CUDA stream*** 是允许操作重叠执行的独立 GPU 执行队列。***Tensor Parallelism*（*TP*）** 将模型权重切分到多张 GPU 上（需要 `AllReduce` 同步屏障来汇总局部结果）。***GEMV*** 是矩阵-向量乘法；***Tensor Cores*** 是 GPU 专用的矩阵数学电路。
* ***MLP*、残差连接（*Residual Connection*）与 *SiLU*：** ***Multi-Layer Perceptron*（*MLP*）** 是前馈神经网络块。**残差连接**将块的输入直接加到其输出上（$h + f(h)$）。***SiLU***（*Sigmoid Linear Unit*）是一种平滑非线性激活函数。
* **自回归分解（*Autoregressive Factorization*）vs. 条件独立（*Conditional Independence*）：** **自回归分解**根据全部先前 *token* 预测每个 *token*（$p(x_{t+3} \mid x_{\le t+2})$）。**条件独立**则假设多个未来位置仅从同一个共享状态 $h_t$ 出发进行预测，彼此之间看不到对方采样出的 *token*。
* ***Tree Attention* 验证、树掩码（$M_{\text{tree}}$）与 *RoPE* 位置 ID：** ***Tree attention*** 通过将树节点展平为一维序列，在目标模型的单次 *pass* 中同时验证多条分支草稿路径。**树注意力掩码（*tree attention mask*）**（$M_{\text{tree}}$）确保每个节点仅能关注其祖先（绝不能关注兄弟分支），而 ***RoPE***（旋转位置编码，*Rotary Position Embedding*）位置 ID 则与每个节点在树中的深度保持一致。
* ***Medusa*（*Medusa-1* / *Medusa-2*）、交叉熵损失（*Cross-Entropy Loss*）与 *KL Divergence*：** ***Medusa*** 在目标模型最终隐藏状态之上附加 $K$ 个并行的 *MLP* 预测头。***Medusa-1*** 冻结目标模型，仅使用**交叉熵损失**（标准的下一个 *token* 分类损失）训练预测头。***Medusa-2*** 使用 ***KL divergence***（*Kullback-Leibler* 散度，衡量两个概率分布的差异）进行**知识蒸馏**（*knowledge distillation*），联合微调骨干网络与预测头。
* ***EAGLE* / *EAGLE-2* / *EAGLE-3*、$L_2$ 损失与 *Training-Time Test*（*TTT*）：** ***EAGLE***（*Extrapolation Algorithm for Greater Language-model Efficiency*）训练单个轻量级 *Transformer* 层，根据 $[f_t; e_{t+1}]$ 预测目标模型的下一个隐藏特征 $\hat{f}_{t+1}$，并直接复用冻结的目标 *LM head*。***EAGLE-2*** 利用累计路径置信度 $C(v)$ 动态剪枝草稿树。***EAGLE-3*** 融合目标模型低、中、高层的特征，移除 **$L_2$ 回归损失**（$\|\hat{f} - f\|_2^2$），并采用 ***Training-Time Test*（*TTT*）**（在训练期间将自身预测出的特征回馈作为输入）配合多步 *KL* 蒸馏。
* **无模型草稿（*Model-Free Drafting*）、*N-gram*、*Prompt Lookup Decoding*（*PLD*）、后缀自动机（*Suffix Automaton*）、*Trie* 与哈希索引（*Hash Index*）：** ***Model-free*** 方法无需额外神经网络权重即可起草。***Prompt Lookup Decoding*（*PLD*）** 利用快速 CPU 数据结构（**后缀自动机**、***Trie*** 或**哈希索引**）在提示词与历史文本中检索匹配的 ***$n$-grams***（连续 $n$ 个 *token* 构成的序列），从而直接提出原样续写——非常适合 ***RAG***（检索增强生成）与文档问答。
* ***Lookahead Decoding* 与 *Jacobi* 不动点迭代（*Jacobi Fixed-Point Iteration*）：** ***Lookahead Decoding*** 将顺序 *token* 生成视作 ***Jacobi* 不动点迭代**——同时猜测包含 $W$ 个未来 *token* 的窗口，并在单次 *forward pass* 中并行精炼全部 $W$ 个位置，将收敛形成的有效 $n$-grams 收集到池中以供并行验证。

---

## 1. *Drafting* 设计空间

在专题 1 中，我们证明了 *speculative decoding* 的加速比受以下公式支配：
$$S(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

最大化 $S$ 需要同时向两个相互牵制的方向努力：
1. **最小化草稿-目标成本比 $c = T_{\text{draft}} / T_{\text{target}}$：** 草稿生成器必须比目标模型快几个数量级（或者完全零计算）。
2. **最大化单步接受率 $\alpha$（以及树接受深度）：** 草稿必须紧密逼近目标模型的条件分布 $p(x_{t+k} \mid x_{\le t+k-1})$。

现代 LLM 推理系统通过四种截然不同的架构范式来化解这一矛盾：
1. **独立草稿模型（*Draft-Target*）**
2. **辅助多 *Token* 解码头（*Medusa*）**
3. **特征级自回归外推（*EAGLE* / *EAGLE-2* / *EAGLE-3*）**
4. **无模型与 *Jacobi* 草稿（*Prompt Lookup* / *N-gram* / *Lookahead Decoding*）**

---

## 2. 独立草稿模型（*Draft-Target*）

### 2.1 架构与执行机制

经典的 *Draft-Target* 方案将一个小型独立 *Transformer* $M_q$（例如 `Llama-3.2-1B`、`Qwen2.5-0.5B` 或 160M–680M 的蒸馏模型）与**同模型家族**的大型目标 *Transformer* $M_p$（例如 `70B` 或 `405B`）配对。

在每一轮中：
1. $M_q$ 执行 $\gamma$ 步微小的自回归 *decode*，并维护**自己独立的 *KV cache***。由于 $M_q$ 拥有自己学到的 $W_K, W_V$ 投影和更小的隐藏维度，它无法复用 $M_p$ 的 *KV cache*；不过它的缓存极小（通常比 $M_p$ 小 $10\times\text{--}50\times$）。
2. $M_p$ 在单次并行 *pass* 中验证 $[x_0, x_1, \dots, x_\gamma]$。
3. 当位置 $k$ 发生拒绝时，$M_p$ 的 *KV cache* 和 $M_q$ 的 *KV cache* 都必须回滚至 `L_ctx + (k - 1)`，而重采样得到的替代 *token* $x'_k$ 将在下一轮草稿开始时喂给 $M_q$。

### 2.2 *Tokenizer*、词表与对齐约束

修正拒绝采样是在同一个离散词表 $\mathcal{V}$ 上逐 *token* 比较 $p(x)$ 与 $q(x)$（例如直接对比 `target_probs[token_id]` 与 `draft_probs[token_id]`）。因此，**严格的 *tokenizer* 与词表对齐**是硬性前提：
* ***Byte-Level BPE* / *SentencePiece* 等价性：** 两个模型必须共享完全相同的合并规则（*merge rules*）、特殊 *token ID*（`<|eot_id|>`、`<|im_end|>`、*BOS*/*EOS*）以及词表大小 $|\mathcal{V}|$（例如 Llama-3 为 $128{,}256$）。如果 `token ID` `421` 在目标模型中代表 `"ing"` 而在草稿模型中代表 `"the"`，比较 $p(421)$ 和 $q(421)$ 在数学上毫无意义，会引发静默拒绝雪崩或文本损坏。
* **跨 *Tokenizer* 变通方案（罕见）：** 当词表不同时，系统必须在字符/字节边界上对齐，或通过字节串交集翻译 *token ID*，这会引入 CPU 同步开销并降低 $\alpha$。
* ***Embedding*/*LM-Head* 权重开销：** 即便是一个“微小”的 0.5B 草稿模型，在 $|\mathcal{V}| = 151{,}936$ 且 $d = 896$ 时，仅 *embedding* + 未绑定 *LM head* 权重就会消耗 $2 \times 151{,}936 \times 896 \times 2\text{ bytes} \approx 544\text{ MB}$——且每步草稿依然要执行一次 `[1, d] @ [d, |V|]` *GEMV*！

### 2.3 系统权衡（*Systems Tradeoffs*）

* ***Prefill* 同步开销：** 在 $M_q$ 开始起草之前，$M_q$ 还必须对用户的 *prompt* 执行 *prefill* 以填充自身的 *KV cache*。对于长 *prompt*（$32\text{k}$ *token*），除非在独立的 *CUDA stream* 上重叠执行或流水线化，否则草稿 *prefill* 会增加不可忽视的 *TTFT*。
* ***Tensor Parallelism* 失配：** 70B 目标模型通常运行在 $\text{TP}=4$ 或 $\text{TP}=8$ 上，而 1B 草稿模型在 $\text{TP}=1$ 上反而更快。将微小的 1B 模型切分到 8 张 GPU 上，会把它的权重矩阵切成极细的碎片，以至于矩阵计算飞快结束，而 GPU 之间的 `AllReduce` 同步延迟反而比矩阵数学运算本身更长。因此生产级引擎（vLLM、TensorRT-LLM）会将 1B 草稿模型完整复制到 *rank 0* 或所有 *ranks* 上，而不对其进行张量切分。

---

## 3. 辅助多 *Token* 解码头（*Medusa*）

### 3.1 位于最后隐藏状态之上的并行 *MLP* 头

***Medusa***（Cai 等，2024）通过在目标模型的最终隐藏状态 $h_t \in \mathbb{R}^d$ 上（紧接原始 *LM head* $W_{\text{lm}}$ 之前）直接附加 $K$ 个轻量级**预测头（*prediction heads*）**，彻底消除了独立的草稿模型——及其单独的 *KV cache*、*tokenizer* 对齐问题和串行 $\gamma$ 步草稿循环。

每个 *Medusa* 头 $k \in \{1, \dots, K\}$ 使用单个残差 *MLP* 块后接词表投影，**并行**预测未来偏移 $t + 1 + k$ 处的 *token*：
$$\tilde{h}_t^{(k)} = h_t + \text{SiLU}\!\left(W_1^{(k)} h_t + b_1^{(k)}\right), \qquad q_{t+1+k}(\cdot) = \text{softmax}\!\left(W_2^{(k)} \tilde{h}_t^{(k)}\right)$$
其中头 $0$ 是预测 $x_{t+1}$ 的原始目标 *LM head*，头 $1$ 预测 $x_{t+2}$，头 $K$ 预测 $x_{t+1+K}$（通常 $K = 4$ 或 $5$）。

由于全部 $K$ 个头从 $h_t$ 出发在**单次 *batched kernel* 中同时执行**，草稿成本接近于零（$c \approx 0.01\text{--}0.03$），且**不存在草稿 *KV cache***。

### 3.2 为何条件独立会损害单路径准确率——以及 *Tree Attention* 如何修复它

*Medusa* 头存在一个根本的统计局限：头 $2$ 仅以 $h_t$ 为条件预测 $x_{t+3}$，**完全看不到头 $1$ 究竟选择了哪个 *token* $x_{t+2}$**！这就像只知道一句话的第一个词，就要猜测第三个词是什么，却不知道第二个词究竟是 `"is"` 还是 `"was"`。形式化地，*Medusa* 建模的是：
$$q(x_{t+2}, x_{t+3} \mid x_{\le t}) = q^{(1)}(x_{t+2} \mid h_t) \cdot q^{(2)}(x_{t+3} \mid h_t)$$
而非真实的自回归分解 $p(x_{t+2} \mid x_{\le t}) \cdot p(x_{t+3} \mid x_{\le t}, x_{t+2})$。

如果位置 $t+2$ 有两个高概率候选（例如 `"the"` 占 $45\%$，`"a"` 占 $40\%$），单条贪心链大约有一半时间会猜错。*Medusa* 通过 **基于树的注意力验证（*Tree-Based Attention Verification*）**克服这一缺陷，将一棵充满分支猜测的树转化为单次 *batched* PyTorch 风格的注意力调用：
1. 从每个头 $k$ 取出前 $s_k$ 个候选 *token*（例如头 1 取 *top-2*，头 2 取 *top-3* 等），构造一棵由候选路径组成的**稀疏候选树**（通常根据各头的经验准确率剪枝至总节点数 $N_{\text{tree}} \approx 32\text{--}64$）。
2. 将全部 $N_{\text{tree}}$ 个树节点展平为长度为 $N_{\text{tree}}$ 的单个一维 *token* 序列（形状 `[1, N_tree]`），并构造定制的**树注意力掩码** $M_{\text{tree}} \in \{0, -\infty\}^{N_{\text{tree}} \times N_{\text{tree}}}$（同时配合等于每个节点在树中深度的 *RoPE* 位置 ID，使位置编码反映树深度而非展平后的数组下标）。
3. 在 $M_{\text{tree}}$ 中，节点 $u$ **只能关注其祖先节点**（即从根到 $u$ 路径上的节点以及全部前缀 *KV token*），**绝不能关注兄弟分支**——从而允许几十个相互竞争的假设共存于同一个张量中而互不泄露。
4. 目标模型在**单次 *forward pass* 中**验证整棵包含 $64$ 个节点的树！尽管验证了 $64$ 个节点，处于 *memory-bound* 的目标模型仍只加载一次权重，并将最长被接受的根到叶路径提交到 *KV cache*。

### 3.3 *Medusa-1* vs. *Medusa-2* 训练

* ***Medusa-1*：** 目标骨干网络权重**冻结**；仅通过未来 *token* 的交叉熵损失训练这 $K$ 个 *Medusa* 头（100% 保留原模型行为，可作为即插即用适配器）。单节点仅需数小时训练，即可获得约 2.2 倍加速。
* ***Medusa-2*：** 使用差分学习率以及知识蒸馏损失（与原始冻结目标模型 *logits* 的 *KL divergence*），联合微调**整个目标骨干网络 + *Medusa* 头**，使骨干网络学会将未来 *token* 的信息压缩进 $h_t$ 中。这将接受率与加速比提升至约 2.3x–2.8x，但会修改目标模型权重。

---

## 4. 特征级自回归外推（*EAGLE* / *EAGLE-2* / *EAGLE-3*）

### 4.1 为何 *EAGLE* 同时超越了 *Draft-Target* 与 *Medusa*

*Medusa* 无法将头 $k$ 锚定在已采样出的 *token* $x_{t+k}$ 上，而独立 *Draft-Target* 模型则丢弃了 70B 目标模型辛辛苦苦计算出的丰富上下文表示，仅从原始 *token ID* 重新开始起草。

***EAGLE***（*Extrapolation Algorithm for Greater Language-model Efficiency*，Li 等，2024）集两者之长：
1. **特征级自回归（*Autoregressive at the Feature Level*）：** *EAGLE* 不再独立并行地预测 *token*，而是使用单个轻量级自回归 *Transformer* 层（1 个解码器层，对于 70B 目标模型仅约 0.2B–0.3B 参数）来预测**目标模型的下一个顶层隐藏特征向量** $\hat{f}_{t+1} \in \mathbb{R}^d$。用 PyTorch 术语来说，这只是一个作用于 `lm_head` 之前最后隐藏状态的单个 `nn.TransformerDecoderLayer`，而非完整的 80 层模型。
2. **通过 *Token Embedding* 注入消除采样不确定性：** 仅靠隐藏特征 $f_t$ 具有很高的方差，因为下一个 *token* $x_{t+1}$ 尚未选定（例如选择 `"I"` 还是 `"We"` 会导致截然不同的后续隐藏状态）。通过将前一步的特征向量 $f_t$ 与**实际采样出的 *token* 的嵌入向量** $e_{t+1} = E(x_{t+1})$ 进行拼接（`torch.cat([f_t, e_next], dim=-1)`），*EAGLE* 在预测 $\hat{f}_{t+1}$ 之前就告诉了单层 *Transformer* 刚刚走入了哪条分支：
   $$\hat{f}_{t+1} = \text{EAGLE\_Layer}\Big(\text{Linear}\big([f_t \,;\, e_{t+1}]\big)\Big)$$
3. **复用目标 *LM Head*（零额外词表参数）：** 为了获得草稿 *logits* $q_{t+2}$，*EAGLE* 直接将 $\hat{f}_{t+1}$ 送入**目标模型冻结的 *LM head*** $W_{\text{lm}}$！由于大词表下的 `lm_head`（`[d_model, vocab_size]`）动辄占用 0.5–1 GB 显存，共享它可以避免重复存储嵌入表或输出投影层。

因为 $\hat{f}_{t+1}$ 融合了实际采样出的精确 *token* $x_{t+1}$，条件不确定性大幅坍缩，在仅有独立草稿模型极小一部分参数量的前提下，取得了远高于 *Medusa* 的接受率（$\alpha \approx 0.75\text{--}0.88$）。

### 4.2 *EAGLE-2*：上下文感知动态草稿树

初代 *EAGLE*（以及 *Medusa*）无论当前上下文是高度确定的（例如 Python 样板语法）还是高熵的（创意发散），都使用**静态、固定拓扑的草稿树**。

***EAGLE-2*** 利用了“*EAGLE* 草稿层输出概率是目标接受概率的**良好校准代理（*well-calibrated proxy*）**”这一经验规律：
1. 在每个树扩展深度 $d$，为每个活跃节点保留 *top-$k$* 个子节点，并计算**累计路径置信度**：
   $$C(v) = \prod_{u \in \text{path}(\text{root} \to v)} q(u \mid \text{ancestors}(u))$$
2. 在候选节点间维护一个全局优先队列；在每一层深度，仅扩展**置信度最高的路径**（例如 *top-$m$* 条束 *beams*）。
3. 达到深度 $D$ 后，按累计分数 $C(v)$ 跨越所有深度全局选出 ***top-$N_{\text{tree}}$* 个节点**组成验证批次。
   * 面对简单/可预测的 *token* 时，动态树会自动伸展成**又深又窄**的形态（单次验证即可接受 6–10 个 *token*）。
   * 面对不确定的 *token* 时，动态树会自动铺展成**又浅又宽**的形态（覆盖多个高概率备选分支）。

### 4.3 *EAGLE-3*：多层特征融合与 *Training-Time Test*

*EAGLE-1/2* 使用**特征级回归损失**（$\mathcal{L}_{\text{reg}} = \| \hat{f}_{t+1} - f_{t+1} \|_2^2$）加 *logit* 蒸馏来训练其单层草稿网络，强迫草稿层去模仿目标模型的*顶层*特征 $f_t$。这留下了两个瓶颈：
1. 精确预测连续特征向量 $f_{t+1}$ 会将模型容量浪费在并不影响下一个 *token* *logits* 的隐藏维度上。
2. 顶层特征 $f_t$ 已经丢弃了浅层和中层那些对预测未来多步 *token* 极有价值的句法与词汇线索。

***EAGLE-3***（2025）引入了两项关键架构升级：
1. **多层特征融合（低层 + 中层 + 高层）：** 不再仅输入目标模型最后一层的隐藏状态 $f_t^{(L)}$，*EAGLE-3* 将来自早期、中期和末期目标层的隐藏状态（例如第 $\{2, L/2, L-3\}$ 层）拼接起来，并通过线性融合层投影回维度 $d$。
2. **移除特征回归损失 + *Training-Time Test*（*TTT*）：** *EAGLE-3* 完全抛弃了 $L_2$ 特征预测约束，仅在多步展开预测上针对目标 *logits* 使用**下一个 *token* *KL* 蒸馏**进行训练（***Training-Time Test***：在训练期间将自己预测出的隐藏特征 $\hat{f}_{t+k}$ 回馈作为输入，使草稿器适应多步展开带来的误差累积漂移）。这在推理与编程负载上实现了 **4x–6x** 的加速（每次验证平均常可接受 3.5–4.5 个 *token*）。

---

## 5. 无模型草稿（零额外参数）

当修改模型权重、训练草稿头或托管第二个模型在工程上不可行时，***model-free*** 技术可以纯靠上下文匹配或并行 *Jacobi* 解码来生成草稿 *token*。

### 5.1 *N-gram* / *Prompt Lookup Decoding*（*PLD*）

在 *RAG*、摘要、代码编辑、多轮对话与文档问答中，输出的很大一部分片段都是从提示词或先前对话中**原样复制（*copied verbatim*）**过来的。

***Prompt Lookup Decoding***（Saxena，2023）的工作流程如下：
1. 取最后生成的 $n$ 个 *token*（例如 $n$-gram 窗口 $n \in \{1, 2, 3, 4\}$）作为查询后缀。
2. 扫描提示词 + 已生成历史（或维护一个 $O(1)$ 查找的**后缀自动机 / *Trie* / 哈希索引**），寻找最近一次匹配的 $n$-gram 出现位置。
3. 若匹配结束于索引 $j$，立即提出紧随其后的 $\gamma$ 个 *token* $[x_{j+1}, \dots, x_{j+\gamma}]$ 作为草稿候选！
4. 在 1 次目标 *pass* 中验证（精确贪心，或者以 $q(x) = \mathbb{1}[x = x_{\text{match}}]$ 执行拒绝采样；注意：对于确定性的 $q(x) = 1$，拒绝采样在 $r \le p(x)$ 时接受——并且*只有*在允许从 $\max(0, p(x) - \mathbb{1}[x = x_{\text{match}}])$ 重采样时，才严格匹配目标概率 $p(x)$！）。

* **开销：** **0 字节**额外 GPU *VRAM*，起草阶段 **0 GPU *FLOPs***（$c \approx 0.001$），**0 训练成本**。
* **局限：** 在几乎没有词面重叠的开放式推理或创意写作任务上，接受率会崩溃（$\alpha \to 0.1$）；但在代码编辑、文档抽取和工具调用 JSON 重复生成上可实现 **2x–4x 加速**。

### 5.2 *Lookahead Decoding*（*Jacobi* 迭代 + *N-gram* 池）

***Lookahead Decoding***（Fu 等，2024）无需草稿模型也无需训练，将自回归解码转化为单次 *forward pass* 内的并行 ***Jacobi* 不动点迭代**：

1. ***Jacobi* 迭代原理：** 自回归生成 $W$ 个未来 *token* $(x_{t+1}, \dots, x_{t+W})$ 等价于求解一个由 $W$ 个耦合非线性方程组成的方程组 $x_{t+k} = \arg\max P(\cdot \mid x_{\le t}, x_{t+1}, \dots, x_{t+k-1})$。*Jacobi* 迭代不再逐个求解，而是同时猜测全部 $W$ 个 *token*（就像同时填满一排拼图）并将所有 $W$ 个位置并行送入模型；每次 *pass* 利用上一轮的猜测同时精炼每个位置，在 $\le W$ 步内收敛到完全相同的不动点（每当 *token* 对紧邻前驱的依赖不强时，收敛速度会快得多）。
2. **二维 *Lookahead* 窗口 + 验证分支：** *Lookahead Decoding* 将目标模型的单次 *forward pass* 划分为两个并行的注意力掩码区域：
   * ***Lookahead* 分支（尺寸 $(N-1) \times W$）：** 维护一个涵盖过去 $N-1$ 步 *Jacobi* 迭代、长度为 $W$ 的滑动二维轨迹缓冲区，将新形成的候选 $N$-gram 收集到一个以首 *token* 为键的局部 ***n-gram* 池**中。
   * **验证分支（尺寸 $G \times N$）：** 从池中查找最多 $G$ 个匹配当前最后一个 *token* $x_t$ 的候选 $N$-gram，并在**完全同一次 *forward pass*** 中并行验证它们！
3. **权衡：** 与 *Draft-Target* 不同，*Lookahead Decoding* 会显著增加每次目标 *forward pass* 的 *query token* 数（例如 $W=5, N=4, G=15 \implies$ 每步多出约 $60$ 个 *query token*），会激进地消耗富余的 *Tensor Core* *FLOPs*——使其仅在**极小的 *batch size*（$B \le 4$）**、GPU 拥有充沛闲置算力余量时才有效。

---

## 6. 架构对比分析与流程图

### 6.1 定量对比表

| 维度 | *Draft-Target*（独立模型） | *Medusa*（1 / 2） | *EAGLE* / *EAGLE-2* / *EAGLE-3* | *Prompt Lookup* / 后缀自动机 | *Lookahead Decoding* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **额外 *VRAM*（70B 目标）** | 1–4 GB（权重 + 草稿 *KV cache*） | 0.5–1.5 GB（*MLP* 头 + *LM* 投影） | ~0.5–1.0 GB（1 层 + 微小草稿 *KV*；复用 *LM head*） | **0 GB**（CPU 哈希 / 后缀自动机） | **0 GB**（微小 *token* 缓冲区） |
| **是否需要训练？** | 可选（可直接用同家族现成 0.5B–1B 模型） | **需要**（训练 $K$ 个头；*Medusa-2* 微调骨干） | **需要**（在目标输出上蒸馏 1 层特征预测器） | **不需要** | **不需要** |
| **草稿成本比 $c$** | 中等（$0.03\text{--}0.10$，$\gamma$ 步串行） | 极低（$0.01\text{--}0.03$，1 次并行头计算） | 低（$0.02\text{--}0.05$，$\gamma$ 步单层前向） | 近乎为零（$<0.002$，CPU 查找） | 摊销在目标验证 *pass* 中（增加约 $40\text{--}80$ 个 *query token*） |
| **典型平均接受 *Token* 数（$\tau$）** | $2.5\text{--}3.5$ | $2.2\text{--}3.0$ | **$3.0\text{--}4.5$**（*EAGLE-3*） | $1.2\text{--}4.0$（高度依赖负载） | $1.5\text{--}2.3$ |
| **是否支持无损采样？** | 是（精确修正拒绝采样） | 主要为贪心 / 典型接受（精确树拒绝可行但复杂） | 是（*EAGLE-2/3* 支持精确树拒绝采样） | 是（当 $q$ 为 *one-hot*/平滑分布时精确） | 仅限贪心（精确 *Jacobi* 不动点） |
| **最佳适用场景** | 通用场景、零训练、中低 *batch* | 固定模型家族且可接受微调预测头 | 单请求与低 *batch* 峰值加速（$B \le 16$） | 代码编辑、*RAG*、摘要、智能体工具调用 | 无草稿/无训练可用时的 $B=1$ 贪心解码 |

### 6.2 四种 *Drafting* 架构对比

```mermaid
flowchart TD
    Prefix["当前上下文前缀 x_1..x_t 与目标隐藏状态 f_t"]

    Prefix --> DT["1. 独立 Draft-Target"]
    Prefix --> Med["2. Medusa 并行预测头"]
    Prefix --> Eag["3. EAGLE / EAGLE-2 / EAGLE-3"]
    Prefix --> MF["4. 无模型 (PLD / Lookahead)"]

    DT --> DT1["小型 Transformer M_q 运行 gamma 步串行前向"]
    DT1 --> DT2["使用独立的 Draft KV Cache 与自有 LM Head"]
    DT2 --> Verify["Target 模型 M_p: 1 次并行验证 Pass"]

    Med --> Med1["K 个并行 MLP 头同时读取 f_t"]
    Med1 --> Med2["构建静态稀疏 token 树 (每头 top-s_k)"]
    Med2 --> Verify

    Eag --> Eag1["将目标特征 f_t 与已采样 token embedding e_t+1 融合"]
    Eag1 --> Eag2["1 个轻量级解码器层预测下一特征 f_hat"]
    Eag2 --> Eag3["复用 Target LM Head + 构建动态置信度树"]
    Eag3 --> Verify

    MF --> MF1["PLD: 在 prompt/历史中做后缀匹配 | Lookahead: 2D Jacobi n-gram 池"]
    MF1 --> Verify

    Verify --> Mask["Causal 或 Tree Attention Mask + 拒绝时 KV 回滚"]
```

### 6.3 树结构验证时序（*Medusa* / *EAGLE-2*）

```mermaid
sequenceDiagram
    participant Engine as "Serving Engine"
    participant Draft as "EAGLE Layer / Medusa Heads"
    participant Target as "Target Model M_p"
    participant KVCache as "Target KV Cache"

    Engine->>Draft: 输入最后隐藏特征 f_t 与 token x_t
    activate Draft
    Note over Draft: 使用累计置信度 C(v) 展开深度 1..D
    Draft-->>Engine: 剪枝后的候选树 (N=32 节点, 树掩码 M_tree, RoPE 深度)
    deactivate Draft

    Engine->>Target: 对展平后的 32 个树 token 执行 1 次 Forward Pass (带掩码 M_tree)
    activate Target
    Target->>KVCache: 读取前缀 KV (0..t) 并写入临时树 KV (t+1..t+32)
    KVCache-->>Target: 通过 M_tree 实现仅关注祖先的注意力
    Target-->>Engine: 返回全部 32 个树节点的目标概率 p_v
    deactivate Target

    Note over Engine: 从根节点出发通过 rejection sampling 或贪心匹配遍历树
    Note over Engine: 接受路径: root -> n_1 -> n_4 -> n_12 (+ bonus token n_bonus)
    Engine->>KVCache: 将 KV 槽位 [n_1, n_4, n_12] 聚集/压缩到位置 t+1..t+3
    Engine->>KVCache: 释放其余 29 个被拒绝分支的 KV 槽位
    Engine-->>Engine: 携带已接受 token 与特征 f(n_12) 推进下一步
```

---

[上一篇：Speculative Decoding 基础](./01-speculative-decoding-foundations.md) | [关卡 7 目录](./README.md) | [下一篇：层内与层间并行](./03-intra-and-inter-layer-parallelism.md)
