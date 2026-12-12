# 01 — 上下文复用：*Automatic Prefix Caching* 与 *RadixAttention*

[← 关卡 5 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md) · [下一篇：*Chunked Prefill* →](./02-hybrid-scheduling-chunked-prefill.md)

---

在提供大语言模型（LLM）服务时，不同用户与多轮对话发送的请求往往以完全相同的起始文本开头——例如系统指令或共享文档。本节将阐明推理引擎如何保存并复用这些共享开头部分产生的中间 Key 与 Value 张量，使 GPU 无需在每次请求时从头重新计算。

## 核心概念与基础术语

* **Token 与 Token ID：** LLM 处理文本的基本单元（词、子词或标点符号），映射为一个称为 ***token* ID** 的整数。
* **自回归生成（Autoregressive Generation）与 Logits：** LLM 每次只生成一个 *token*，并将每个新生成的 *token* 重新送回输入端以供下一步使用。在每一步末尾，模型输出 ***logits***——即词表中所有可能下一个 *token* 的原始分数——用以挑选下一个 *token*。
* **Transformer 层（$L$）、隐藏状态（Hidden State）、权重与模型维度（$d_{\text{model}}$）：** LLM 是由 $L$ 个重复处理模块（称为**层**）堆叠而成的网络。每个 *token* 在模型内部被表示为一个长度为 $d_{\text{model}}$ 的数值列表（向量），称为**隐藏状态**，由模型学习到的数值参数（**权重**）对其进行变换。
* **自注意力（Self-Attention）、Query ($Q$)、Key ($K$)、Value ($V$) 与因果注意力（Causal Attention）：** 在每一层内部，**自注意力**借助三个投影向量让每个 *token* 从更早的 *token* 中汇集上下文：**Query ($Q$)**（当前 *token* 在寻找什么）、**Key ($K$)**（描述该 *token* 包含什么内容的标签）以及 **Value ($V$)**（一旦匹配成功所传递的实际信息）。Query 与 Key 之间的点积相似度构成**注意力分数矩阵（$QK^\top$）**。**因果注意力**强制规定 *token* $t$ 只能看到位置 $0 \dots t$ 的 *token*，绝不能看到未来的 *token*。
* **线性投影（Linear Projections）与 MLP：** **线性投影**将 *token* 向量乘以权重矩阵，生成 $Q$、$K$、$V$ 或注意力输出（$O$）。**MLP（多层感知机）**是每层中独立处理每个 *token* 的前馈神经网络子模块（包含 up、gate 与 down 投影）。
* **KV Cache（Key-Value Cache）：** 将先前计算出的 $K$ 与 $V$ 向量保存在 GPU 显存中，从而在生成后续 *token* 或处理后续对话轮次时无需重新计算。
* **VRAM / HBM（High Bandwidth Memory）：** 直接紧邻 GPU 处理器封装的超高速显存芯片（常称为 **VRAM** 或 **HBM**）。
* **GEMM（通用矩阵乘法）与 Tensor Cores：** **GEMM** 是稠密的二维矩阵乘以矩阵运算——线性投影与 MLP 背后的核心算子。**Tensor Cores** 是现代 GPU（如 NVIDIA H100 SXM5）上专为高速执行 GEMM 而打造的专用硬件单元。
* **FLOPs、TFLOPS、BF16 与 MFU：** 一个 **FLOP** 指单次浮点算术运算（如一次乘法或加法）；**TFLOPS** 表示每秒万亿次 FLOP。**BF16（Brain Float 16）**是一种广泛用于存储 LLM 权重与激活值的 16 位数值格式。**MFU（Model FLOPs Utilization）**是 GPU 理论峰值 TFLOPS 中被有效模型数学计算实际利用的百分比。
* **Compute-Bound vs. Memory-Bandwidth-Bound：** 当速度受限于 *Tensor Cores* 的运算速率时，负载称为 ***compute-bound***；当速度受限于从 HBM 获取权重与 *KV Cache* 字节的速率时，则称为 ***memory-bandwidth-bound***。
* **Prefill、Decode 与 TTFT（Time-to-First-Token）：** ***Prefill*** 是并行处理全部输入提示词 *token* 的初始阶段（*compute-bound*）。***Decode*** 是每步为每条请求生成一个新 *token* 的生成阶段，需要从 HBM 读取全部权重与缓存的 *KV* 数据（*memory-bandwidth-bound*）。**TTFT** 是从用户发送提示词到首个输出 *token* 到达之间的延迟。
* **LoRA（Low-Rank Adaptation）适配器：** 叠加在基础模型之上的一小组可热插拔微调权重，用于针对特定任务或用户定制模型行为。
* **Prefix Caching 与 APC（Automatic Prefix Caching）：** 跨请求保存并复用相同起始 *token* 序列（**前缀 / *prefixes***）的 *KV Cache*，使引擎只需计算新增的末尾 *token*（**增量后缀 / *delta suffix***）。
* **PagedAttention、块（$B$）、`block_table`、Zero-Copy 与 `ref_count`：** ***PagedAttention*** 将 *KV Cache* 显存划分为固定大小的**块**（每块容纳 $B$ 个 *token*，如 $16$ 或 $32$），非连续地存储在 VRAM 中，并由每条请求维护一张 **`block_table`** 列表进行映射。共享同一前缀的多条请求直接指向相同的物理 VRAM 块而无需拷贝字节（***zero-copy***），并由引用计数器（**`ref_count`**）追踪有多少活跃请求正在依赖该块，确保在使用期间不会被覆盖。
* **哈希函数、链式（Merkle 风格）哈希、XXH3、SHA-256 与 SipHash：** **哈希函数**将变长数据（如一块 *token* ID）映射为紧凑的定长指纹。**链式哈希**将第 $i-1$ 块的哈希值输入第 $i$ 块的哈希计算中，确保仅当整个前置前缀完全一致时才发生匹配。**XXH3** 是由 CPU 向量指令（x86 上的 **AVX2**、ARM 上的 **NEON**）加速的超高速非加密哈希；**SHA-256** 是较慢但具备密码学抗碰撞性的哈希；**SipHash** 是 Python 内置的 `hash()`。
* **命名空间盐（Namespace Salt / Cache Salt：`extra_keys` / `cache_salt`）：** 混入块哈希中的额外元数据（例如 LoRA 适配器 ID、多模态图像内容哈希或每租户秘密 `cache_salt`），防止不同上下文或租户之间错误共享缓存块或泄露时序信息。
* **LRU（Least Recently Used）Eviction：** 一种内存回收规则，移除距离上次被访问时间最久且未固定的缓存块。
* **Trie、Radix Tree（Patricia Trie）、路径压缩、RadixAttention 与 LPM：** **Trie（字典树）**中从根节点出发的路径代表前缀。**Radix Tree（基数树）**通过将单子节点链合并为标有多 *token* 跨度的单条边来实施**路径压缩**。***RadixAttention***（由 SGLang 使用）将 *KV Cache* 页存放在动态 Radix 树中，而 **LPM（Longest-Prefix-Match，最长前缀匹配）调度**优先调度与已缓存前缀共享长度最长的等待请求，确保它们在前缀被淘汰前执行。
* **FlashAttention / FlashInfer、SWA、SSM 与 Cache Thrashing：** **FlashAttention** 与 **FlashInfer** 是无需将巨大的 $QK^\top$ 矩阵写入 HBM 即可计算注意力的高速 GPU *kernel*。**SWA（Sliding Window Attention，滑动窗口注意力）**限制每个 *token* 仅关注最近的 $W$ 个 *token*。**SSM（State Space Models，状态空间模型，如 Mamba）**将历史压缩为固定大小的循环状态矩阵 $S_t$ 并就地更新，而非采用只追加的 *KV Cache*。**Cache *thrashing***（缓存抖动）发生在请求到达顺序导致工作集超出缓存容量、致使缓存数据反复被淘汰并重算时。

---

## 1. 多轮与智能体负载中冗余 *Prefill* 的物理本质

在自回归 LLM *serving* 期间，请求执行分裂为两个硬件瓶颈完全相反的阶段：

1. **Prefill：** 并行处理全部 $N_{\text{prompt}}$ 个输入 *token*。在 PyTorch 视角下，所有 *token* 嵌入被堆叠为形状 `[N_prompt, d_model]` 的单个矩阵，因此线性投影（$Q, K, V, O$ 以及 MLP up/gate/down）以大型稠密矩阵乘法（`[N_prompt, d_model] @ [d_model, d_out]`）的形式执行。由于 GPU 每从显存加载一字节权重都要执行大量数学运算，*prefill* 在 *Tensor Cores* 上是 ***compute-bound*** 的；其延迟大致随 $N_{\text{prompt}}$ 线性扩展（在超长上下文下注意力分数矩阵 $QK^\top$ 则呈二次方 $O(N_{\text{prompt}}^2)$ 扩展）。
2. **Decode：** 每条序列每次 *forward pass* 仅生成 1 个 *token*。当有 $B$ 条活跃请求时，输入矩阵形状为 `[B, d_model]`（通常很瘦长），但 GPU 每一步仍须从 HBM 流式读取全部模型权重与全部缓存的 *KV* 块。由于数据搬运主导了计算耗时，*decode* 是 ***memory-bandwidth-bound*** 的。

在真实生产流量中，请求极少从空白、唯一的上下文开始：

* **系统提示词与工具 *Schema*：** 企业级智能体会在*每一次* API 调用前拼接 $2\text{K}$–$16\text{K}$ 个 *token* 的指令、JSON *schema* 与安全策略。
* **少样本 / 上下文学习（In-Context Learning）：** 静态示例（$1\text{K}$–$8\text{K}$ *token*）位于变动的用户提问之前。
* **多轮对话与工具调用循环：** 一条 10 轮智能体轨迹会发送 $[P_0, U_1, A_1, T_1, U_2, A_2, \dots, U_{10}]$。若没有 *prefix caching*，第 10 轮会把第 $1\dots 9$ 轮的 *KV* 张量全部重新算一遍。
* **思维树（Tree-of-Thoughts）/ Best-of-$N$ / *Beam Search*：** 多条候选续写路径从同一个根提示词分叉而出。

由于 *Transformer* 注意力是**因果的（*causal*）**（每个 *token* $t$ 都被掩码屏蔽，无法看到任何 $> t$ 的 *token*，因此注意力输出的第 $t$ 行*仅*取决于第 $0 \dots t$ 行），长度为 $P$ 的前缀在每一层 $l \in [0, L-1]$ 的 Key 与 Value 张量 $K_l[0:P], V_l[0:P]$ **纯粹是前缀 *token* $[t_0, t_1, \dots, t_{P-1}]$**（加上模型权重与活跃 LoRA 适配器 ID）的**确定性函数**。修改或追加位置 $P-1$ 之后的 *token*，绝不可能回溯性地改变 $K_l[0:P]$ 或 $V_l[0:P]$。因此，只要将这些 *KV* 张量保留在显存中并以精确的前缀标识为键，任何后续共享前 $P$ 个 *token* 的请求都可以完全跳过 $[0, P)$ 的 *prefill* 计算，仅需计算**增量后缀（*delta suffix*）** $[P, N_{\text{prompt}})$。

### 定量 *TTFT* 坍缩效应

设 $\text{FLOP}_{\text{prefill}}(N) \approx 2 \cdot P_{\text{active}} \cdot N + 4 \cdot L \cdot d_{\text{model}} \cdot N^2$（针对具有 $P_{\text{active}}$ 参数、$L$ 层的稠密模型，当 $N$ 较大时计入注意力二次项）。在运行 70B 稠密模型的 NVIDIA H100 SXM5（BF16 峰值 $989\text{ TFLOPS}$，*prefill* 期间约 70% *MFU* $\approx 692\text{ TFLOPS}$ 有效算力）上：

* **无 *Prefix Caching*（$N = 16{,}384$ *tokens*）：**
  $$\text{Compute} \approx 2 \times 70 \times 10^9 \times 16{,}384 \approx 2.29 \times 10^{15}\text{ FLOPs} \implies \text{TTFT} \approx \frac{2.29 \times 10^{15}}{6.92 \times 10^{14}} \approx 3.31\text{ s}$$
* **开启 *Prefix Caching*（$P = 16{,}000$ 已缓存，$\Delta = 384$ 新 *token*）：**
  $$\text{Compute} \approx 2 \times 70 \times 10^9 \times 384 + \text{attention}(\Delta \times 16{,}384) \approx 5.4 \times 10^{13}\text{ FLOPs} \implies \text{TTFT} \approx 78\text{ ms}$$

前缀复用带来了 **$\sim 42\times$ 的 *TTFT* 降幅**，并为其他请求腾出了 $3.23\text{ s}$ 的 *Tensor Core* 占用时间。

---

## 2. 范式 A：基于块哈希的 *Automatic Prefix Caching*（vLLM APC）

vLLM 将前缀复用直接构建在 ***PagedAttention*** 之上：*KV* 显存被切分为固定大小的物理块，每块包含 $B$ 个 *token*（通常 $B = 16$ 或 $B = 32$）。引擎不再为每条请求分配一块巨大的连续 `torch.empty(S, H_kv, d_head)` 张量（这会造成碎片并阻止共享），而是为每层预分配一个形状为 `[num_blocks, B, H_kv, d_head]` 的全局 *KV* 池张量。每条序列的逻辑 *KV Cache* 仅仅是指向该全局池的整数索引列表（`block_table`，例如 `[42, 87, 103]`）。因为 `block_table` 只是一张指针列表，两条请求可以在各自的 `block_table` 中包含同一个物理块 ID `42`，而无需拷贝哪怕一个字节的张量数据（**零拷贝共享**）。

### 2.1 为何朴素块哈希会失效（误匹配风险）

假设块大小 $B = 16$，两条请求在块索引 1（*token* $16\dots 31$）处包含完全相同的 16 个 *token* `"def solve(x): ..."`，但在块索引 0（*token* $0\dots 15$）处的 *token* **不同**：

* **请求 A：** `[System_Prompt_Math (0..15)] [def solve(x): ... (16..31)]`
* **请求 B：** `[System_Prompt_SQL  (0..15)] [def solve(x): ... (16..31)]`

由于自注意力具有上下文相关性，位置 $16\dots 31$ 的隐藏状态——进而其 Key/Value 投影——重度依赖于位置 $0\dots 15$。如果块 1 仅根据其局部 16 个 *token* ID 做哈希 `H(tokens[16:32])`，请求 B 就会错误命中请求 A 的块 1，并关注到在 `[System_Prompt_Math]` 条件下生成的被污染 *KV* 状态！

### 2.2 链式（Merkle 风格）块哈希

为强制确保**精确的因果前缀等价性**，vLLM APC 将每个块的缓存键计算为包含前一块哈希值的**密码学或高熵链式哈希**：

$$\text{hash}_0 = H\big(\text{NONE},\ \text{tokens}[0:B],\ \text{extra\_keys}\big)$$
$$\text{hash}_i = H\big(\text{hash}_{i-1},\ \text{tokens}[iB : (i+1)B],\ \text{extra\_keys}\big)$$

其中 `extra_keys`（**命名空间盐**）用于防止非等价执行上下文之间的交叉污染：
* **LoRA 适配器 ID / 哈希：** 不同的 LoRA 权重会对相同的 *token* 产生不同的 $K/V$ 投影。
* **多模态图像/音频内容哈希：** 占位图像 *token*（例如 `<image>`）在不同图像间共享相同的 *token* ID；落入块 $i$ 内的多模态嵌入 *patch* 的感知/内容摘要必须混入 `extra_keys` 进行哈希。
* **缓存盐 / 租户隔离：** 可选的每租户密码学盐（`cache_salt`），用于防范跨租户时序侧信道攻击（攻击者通过探测 *TTFT* 推断其他用户是否查询过敏感前缀）。
* **提示词嵌入 / 软提示词哈希：** 与该块重叠的任何非 *token* 输入嵌入。

> [!IMPORTANT]
> **整块粒度要求：** 在 vLLM APC 中，一个块只有当其被 $B$ 个 *token* **完全填满**时，才能插入前缀哈希表（`cached_blocks: Dict[BlockHash, PhysicalBlock]`）。仅填充 $r \in [1, B-1]$ 个 *token* 的残缺尾部块长度可变，且在 *decode* 期间还会持续修改；对部分块做哈希要么产生无界且不对齐的碎片，要么导致键值就地变更。因此，若提示词长度为 $100$ 个 *token* 且 $B = 16$，块 $0\dots 5$（$96$ 个 *token*）会被缓存与匹配，而余下的 $4$ 个 *token* 留在未缓存的尾部块中，在下一轮被重新计算（直到累积足够 *token* 将块 $6$ 封存）。

### 2.3 哈希函数选择：SHA-256 vs. XXH3

早期 vLLM 版本使用 `hash()`（Python 的 SipHash，跨进程不稳定且对大块较慢）或 `SHA-256`。在每秒 100K+ *token* 的吞吐下，用 SHA-256 对每个 16-*token* 块计算哈希会带来可观的 CPU 调度开销。现代 vLLM 使用 **XXH3（64 位或 128 位）**或 **SHA-256**（可通过 `--prefix-caching-hash-algo` 配置）：

* **XXH3-128：** 向量化实现（AVX2/NEON），单 CPU 核心吞吐 $>30\text{ GB/s}$（每个 16-*token* 块约 $\sim 5\text{ ns}$），碰撞概率 $\approx 2^{-128}$（可忽略）。
* **SHA-256：** 在不可信租户理论上可能构造哈希碰撞输入以投毒共享缓存的场景下提供密码学抗碰撞性（$2^{-256}$），但速度较慢（每块约 $\sim 100$–$300\text{ ns}$）。

### 2.4 vLLM 中的查找与分配机制

1. **顺序前缀遍历：** 当带有 *token* 序列 $T[0:N]$ 的请求到达时，调度器在启动任何 GPU *kernel* 之前，先在 Python/C++ 中将 $T$ 切分为 $\lfloor N/B \rfloor$ 个整块并顺序计算 `hash_0, hash_1, ...`。
2. **连续前缀命中规则：** 查找过程从 $i = 0$ 向上检查 `cached_blocks`，并在块索引 $k$ 处**首次未命中时停止**。由于每个哈希都链自前一块（`hash_{i} = H(hash_{i-1}, ...)`），在块 $k$ 处未命中意味着后续所有链式哈希 `hash_{k+1}` 也必然与任意无关前缀不同，而叶节点优先淘汰机制保证了只要 `[0..k+1]` 仍在缓存中，更早的前缀 `[0..k]` 就绝不会被淘汰。因此，从 $i = 0$ 出发的单次顺序遍历即可安全地确定精确的最长已缓存前缀 `[0 : kB)`，并仅将 `[kB : N)` 标记为需要 GPU *prefill* 计算。
3. **写时复制 / 引用计数固定（Refcount Pinning）：** 命中的块 $[0 \dots k-1]$ 会递增其 `ref_count`（类似于 Python 引用计数保活共享的 `torch.Tensor` 底层存储），并直接追加到请求的 `block_table` 中。它们的物理 VRAM 帧在所有使用该前缀的并发请求间零拷贝共享，且只要 `ref_count > 0`，内存分配器就无法覆盖它们。
4. **边界情况——末尾 *Token* 的 *Logit* 需求：** 如果提示词 **100%** 命中缓存（$N = kB$，所有块全部命中），若完全跳过 *forward pass*，引擎将没有 *token* $N-1$ 对应的 `logits[:, -1, :]` 张量来采样*第一个*生成 *token*！因此，每当整个提示词完全命中缓存时，vLLM（以及 SGLang）都会有意重算至少**最后 1 个 *token***（或最后一个部分块），确保模型执行一次 *forward pass* 以输出 `logits[N-1]`。

---

## 3. 范式 B：动态前缀树（SGLang *RadixAttention*）

不同于 vLLM 将 *KV Cache* 视为定长 $B$-*token* 块的无序哈希映射，**SGLang 的 *RadixAttention*** 直接在 *token* 序列上维护一棵显式的**压缩前缀字典树（Radix Tree）**。

### 3.1 压缩字典树结构（路径压缩）

在标准 Trie 中，每条边仅代表 1 个 *token*，一条长度为 $N$ 的提示词需要 $N$ 次指针追踪跳转。**Radix Tree（Patricia Trie）**将任何无分叉的单子节点链压缩为一条边，其上标注变长的 ***token* 跨度** $T[a:b]$ 及对应的 *KV Cache* 槽位/页索引数组：

* **节点（`TreeNode`）：**
  * `children: Dict[TokenID, TreeNode]`（以子节点边跨度的*第一个* *token* 或子块元组为键）
  * `parent: TreeNode`
  * `edge_tokens: List[int]`（来自 `parent` 的入边上的 *token* 序列）
  * `kv_indices: Tensor[int32]`（对应 `edge_tokens` 的物理 *KV* 池槽位/页 ID）
  * `lock_ref: int`（当前正在固定该子树的运行中请求的引用计数）
  * `last_access_time: float`（用于 *LRU eviction* 的单调时间戳）

### 3.2 动态操作：匹配、分裂、插入与淘汰

与定长块 APC 不同，*RadixTree* 以 ***token* 级（或页对齐子跨度）粒度**运行，消除了残缺尾部块上的内部碎片：

1. **最长前缀匹配（`match_prefix(tokens)`）：**
   从 `root` 开始，查找 `children[tokens[pos]]`。将 `edge_tokens` 与 `tokens[pos:]` 比对，求出最长公共前缀长度 $m$：
   * 若 $m == \text{len}(\text{edge\_tokens})$：消耗整条边，收集 `node.kv_indices`，推进 `pos += m`，并下潜至 `node`。
   * 若 $0 < m < \text{len}(\text{edge\_tokens})$：**边分裂（Edge Split）！** 新请求在边中途分叉（例如两个智能体共享某条 600-*token* 边的前 513 个 *token*，并在第 514 个 *token* 处分道扬镳）。树将 `node` 分裂为：
     * `new_mid_node`，持有 `edge_tokens[:m]` 与 `kv_indices[:m]`
     * `node` 更新为 `edge_tokens[m:]` 与 `kv_indices[m:]`，挂在 `new_mid_node` 之下作为子节点。
     请求无需等待 $B$-*token* 块对齐即可命中全部 $m$ 个 *token*！
2. **插入（`insert(tokens, kv_indices)`）：**
   当请求完成增量后缀的 *prefill*/*decode* 后，新计算出的 `(tokens[pos:], kv_indices[pos:])` 会作为新的叶节点挂载到最后匹配或分裂出的节点之下。
3. **树结构化 LRU 淘汰：**
   由于 *RadixTree* 显式编码了父子依赖关系，淘汰**仅针对未加锁的叶节点（`len(children) == 0` 且 `lock_ref == 0`）**，按最早的 `last_access_time` 依次进行。淘汰一个叶节点会干净地将其 `kv_indices` 归还给空闲内存池；如果其父节点此时也变为 0 个子节点且 `lock_ref == 0`，则该父节点随之成为可淘汰的叶节点。这从结构上保证了父前缀绝不会在其后代之前被淘汰。

### 3.3 缓存感知请求调度（最长前缀优先）

在扁平的 FIFO 队列中，如果请求 1（前缀 `A`）和请求 3（前缀 `A`）之间夹杂了请求 2（前缀 `B`），按 `[1, 2, 3]` 顺序执行可能会迫使 `A` 在执行 `2` 期间被淘汰，到 `3` 时又不得不重算。

由于 SGLang 在调度器中维护了全局 *RadixTree*，它得以实现**缓存感知调度（最长共享前缀 / *LPM* 调度）**：
1. 对队列中每条等待请求，计算 `matched_len = radix_tree.match_prefix(req.tokens)`（只读遍历，不修改树）。
2. 按 `matched_len` 降序排序或优先调度等待请求（同时受防饥饿老化上限约束，确保短请求或未命中缓存的请求不会被无限期饿死）。
3. **效果：** 共享公共前缀的请求（例如批量评测提示词、多智能体树、同系统提示词群组）自然汇聚到同一执行波次中，*趁着它们的共享前缀在 VRAM 中尚处于热状态时完成复用*，最大化缓存命中率并最小化 *thrashing*。

---

## 4. 架构对比：vLLM APC vs. SGLang *RadixTree*

| 维度 | vLLM *Automatic Prefix Caching* (APC) | SGLang *RadixAttention* (*RadixTree*) |
| :--- | :--- | :--- |
| **索引结构** | 扁平哈希表（`Dict[ChainedBlockHash, PhysicalBlock]`） | 压缩前缀字典树（变长跨度的 `RadixTree`） |
| **粒度** | 固定块大小 $B$（如 16 或 32 *tokens*）；残缺尾部块不缓存 | 通过动态边分裂实现 *token* 级（或子块页）粒度 |
| **前缀唯一性保证** | 链式 Merkle 风格哈希 `H(prev_hash, tokens, salt)` | 从 `root` 到 `node` 的显式树路径 |
| **内存碎片** | 每个分叉点最多有 $B - 1$ 个未缓存前缀 *token* | 零前缀边界浪费（精确到 1 *token* 或 FlashInfer 页大小） |
| **查找复杂度** | $O(\lceil N / B \rceil)$ 次哈希计算 + $O(1)$ 哈希查找 | $O(\text{树深度} + \text{匹配 token 数})$ 跨度比较 |
| **淘汰顺序** | 引用计数 = 0 + LRU 堆（需额外追踪叶优先或块时间戳） | 结构化仅淘汰叶节点的 LRU（`children == 0 && lock_ref == 0`） |
| **调度协同性** | 常规为 FCFS / 优先级；哈希查找在块分配时发生 | 在等待队列中原生支持最长前缀匹配（*LPM*）调度 |
| **最适工作负载** | 固定/对齐的系统提示词、大型多轮对话块、简洁的 *PagedAttention* 集成 | *Tree-of-Thoughts*、分支智能体、结构化 SGLang 程序、任意分叉点 |

### 结构对比图

```mermaid
flowchart TD
    subgraph VLLM["vLLM APC: 链式块哈希表 (块大小 B = 16)"]
        direction TB
        VT0["Tokens 0..15 + Salt"] --> VH0["H0 = XXH3(NONE, T0..15, Salt)"]
        VH0 --> VT1["Tokens 16..31"] --> VH1["H1 = XXH3(H0, T16..31, Salt)"]
        VH1 --> VT2["Tokens 32..37 (部分块: 6 tokens)"] --> VSkip["未缓存尾部 (重新计算)"]
        VH0 --> VMap["哈希表: H0 -> PhysBlock 42"]
        VH1 --> VMap2["哈希表: H1 -> PhysBlock 87"]
    end

    subgraph SGLANG["SGLang RadixAttention: 压缩前缀字典树"]
        direction TB
        Root["根节点 (ref=0)"] -->|"边: 系统提示词 (0..500), KV 槽位 0..500"| Mid["分裂节点 (ref=2, LRU=t2)"]
        Mid -->|"边: 智能体工具 A (501..612), KV 槽位 501..612"| LeafA["叶节点 A (ref=0, 可淘汰)"]
        Mid -->|"边: 智能体工具 B (501..589), KV 槽位 700..788"| LeafB["叶节点 B (ref=1, 已固定)"]
    end
```

---

## 5. 端到端执行时序：多轮智能体前缀命中

考虑一个多轮编程智能体执行到第 4 轮：
* **第 1–3 轮已缓存前缀：** $12{,}000$ *tokens*（`System + Tools + Repo Context + Turns 1-3`）。
* **第 4 轮增量后缀：** $256$ *tokens*（`Tool Output + User Follow-up`）。
* 设块大小 $B = 16$：VRAM 中命中 $12{,}000 / 16 = 750$ 个整块；为增量后缀新分配 $256 / 16 = 16$ 个块。

```mermaid
sequenceDiagram
    participant Client as "智能体客户端"
    participant Sched as "引擎调度器"
    participant Index as "前缀索引 (APC / RadixTree)"
    participant Alloc as "KV 块分配器"
    participant GPU as "GPU 计算 (Prefill / Attn)"

    Client->>Sched: 提交第 4 轮 (12,256 tokens)
    Sched->>Index: 匹配最长已缓存前缀 (哈希 0..765 或字典树遍历)
    Index-->>Sched: 命中 750 块 (12,000 tokens), 未命中 256 后缀 tokens
    Sched->>Alloc: 固定 750 个命中块 (ref_count++) 并分配 16 个新块
    Alloc-->>Sched: 块表 [B0..B749 (共享), B750..B765 (新分配)]
    Note over Sched,GPU: 仅计算增量后缀 (Q 长度 = 256, KV 长度 = 12,256)
    Sched->>GPU: 启动 Prefill Kernel (q_tokens=256, block_table=B0..B765)
    GPU->>GPU: 仅对 tokens 12,000..12,255 投影 Q,K,V
    GPU->>GPU: 将新 K,V 写入 B750..B765
    GPU->>GPU: 通过 Paged/FlashAttn 计算因果注意力 Q[12000..12255] x KV[0..12255]
    GPU-->>Sched: 采样 Token 12,256 (TTFT ~65ms 而非 ~2.4s)
    Sched->>Index: 将新封存的块 B750..B765 插入前缀索引
    Sched-->>Client: 流式返回 Token 12,256 并开启 Decode 循环
```

### 关键边界情况与失效模式

1. **命中 vs. 重算之间的非确定性数值偏差：**
   浮点加法不严格满足结合律。在某个批大小下一次性计算 `[0..12000]` 的 *KV* 张量，与复用先前在不同批大小（或不同 *Tensor Core tile* 切分）中算好的 *KV* 张量，可能会产生 $10^{-3}$ 量级的 BF16 舍入差异，偶尔会在贪心采样或近乎平局时翻转选出的 *token*。要求比特级可复现性的系统必须使用批不变（*batch-invariant*）*kernel*，或关闭跨 *batch* 前缀复用。
2. **滑动窗口注意力（SWA）与混合状态（Mamba/SSM/线性注意力）：**
   * 对于 **SWA**（如 Mistral），超出窗口 $W$ 的 *token* 虽不直接与较老 *token* 做注意力计算，但第 $l$ 层仍通过 $L \cdot W$ 的有效感受野依赖第 $l-1$ 层；链式哈希依然成立，不过若序列仅向前 *decode*，窗口之外被淘汰的较老块可能不再需要。
   * 对于**混合 SSM/Transformer 模型**（如 Jamba、Qwen3-Next / Linear Attention），循环 SSM 状态 $S_t$ 是一个固定大小的矩阵，每步就地覆写更新，而非只追加的 *KV* 序列。除非在块边界周期性地拍摄**状态快照检查点（*state checkpoints*）**，否则前缀复用无法将就地修改的 SSM 状态回滚到更早的分叉点！
3. **一次性长提示词造成的缓存污染：**
   除非受到**准入策略与成本感知淘汰**的约束（详见[05 — 管理策略与 *Eviction*](./05-management-policies-eviction.md)），否则将每篇一次性 100K-*token* 文档立即塞入缓存会迅速冲刷掉高频复用的 4K 系统提示词。

---

## 导航

* [← 关卡 5 概览](./README.md)
* **下一篇：** [02 — 混合调度：*Chunked Prefill* →](./02-hybrid-scheduling-chunked-prefill.md)
