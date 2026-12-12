# 02. *KV Cache* 数学计算

[← 01. 推理阶段解剖](./01-inference-phase-anatomy-prefill-vs-decode.md) | [关卡 3 概览](./README.md) | [下一篇：03. 注意力显存与长上下文 →](./03-attention-memory-and-long-contexts.md)

随着语言模型生成长篇回复，它必须在每一步都记住先前的每一个词，而又不能每步都从头重读整段对话。本文档推导出该显存缓冲区背后的精确内存公式，并对比现代模型用来防止其耗尽 GPU 显存的各种注意力设计。

---

## 核心概念与术语

以下概念按依赖顺序排列，确保后面的定义仅建立在前面的基础之上：

* ***Token* 与上下文长度（$S$）：** ***token*** 是模型处理的文本基本单位（词或子词）；**上下文长度（$S$）**是序列中的总 *token* 数（$S_{\text{prompt}} + S_{\text{generated}}$）。
* ***Transformer* 与层数（$n_{\text{layers}}$）：** 由 $n_{\text{layers}}$ 个堆叠模块构成的神经网络，每个模块包含一个**自注意力（*Self-Attention*）**子层和一个前馈网络。
* **隐藏状态（$x_t$）与模型维度（$d_{\text{model}}$）：** 长度为 $d_{\text{model}}$ 的向量，表示 *token* $t$ 在层与层之间流动的状态。
* **查询（*Query*, $Q$）、键（*Key*, $K$）、值（*Value*, $V$）与头维度（$d_{\text{head}}$）：** 在自注意力内部，$x_t$ 与学得的权重矩阵（$W_Q, W_K, W_V$）相乘，生成 **Query**（*token* $t$ 要寻找什么）、**Key**（每个 *token* 标榜自己有什么）和 **Value**（每个 *token* 传递什么内容）向量，并切分到宽度为 $d_{\text{head}}$ 的并行注意力**头（*heads*）**中。
* **因果自注意力（*Causal Self-Attention*）与 *Softmax*：** 注意力将查询 $q_t$ 与所有过去及当前键 $K_{1:t}$ 进行比对，除以 $\sqrt{d_{\text{head}}}$，应用 ***softmax***（将原始得分转换为总和为 $1$ 的正权重），然后对值 $V_{1:t}$ 取加权和。**因果掩码**阻止 *token* $i$ 关注 $> i$ 的未来 *tokens*。
* ***Prefill* vs. *Decode*：** ***Prefill*** 在单趟中并行处理所有 *prompt tokens*；***Decode*** 每步生成 1 个新 *token*，并将每个新 *token* 喂回作为下一步输入。
* ***HBM*（高带宽内存，如 *HBM3*）与 *VRAM*：** GPU 主片外显存（常称 *VRAM*；例如 NVIDIA H100 上为 80 GB），存放模型权重、激活值与缓存张量。
* ***KV*（*Key-Value*）*Cache*：** 保存在 GPU *HBM* 中的所有先前已处理 *tokens* 的 Key 与 Value 向量 $(k_i, v_i)$，使 *Decode* 只需投影最新的单个 *token*，而不必从头重算 $K_{1:t}, V_{1:t}$（重算会把 $O(S^2)$ 的总工作量变成 $O(S^3)$）。
* **数值精度（$b$ bytes/param：*FP32*、*BF16*、*FP16*、*FP8*、*INT8*）：** 每个数值的存储大小：***FP32***（4 字节）、***BF16 / FP16***（2 字节）、***FP8***（1 字节；E4M3 与 E5M2 是 8 位浮点比特布局）以及 ***INT8***（1 字节整数）。
* **二进制单位 vs. 十进制单位（*KiB/MiB/GiB* vs. *KB/MB/GB*）与 *ECC*：** 二进制单位采用 $2$ 的幂次（$1\text{ KiB} = 1{,}024\text{ B}$，$1\text{ MiB} = 2^{20}\text{ B}$，$1\text{ GiB} = 2^{30}\text{ B}$）；十进制单位采用 $10$ 的幂次（$1\text{ GB} = 10^9\text{ B}$）。***ECC*（纠错码）**会预留一小部分 *VRAM* 用于检测并修复硬件显存比特错误。
* ***MHA*、*MQA* 与 *GQA*（注意力头共享变体）：**
  * ***MHA*（多头注意力，*Multi-Head Attention*）：** 每个 Query 头拥有自己专属的 Key 与 Value 头（$n_{\text{kv\_heads}} = n_{\text{q\_heads}}$）。
  * ***MQA*（多查询注意力，*Multi-Query Attention*）：** 所有 Query 头共享单个 Key 头与单个 Value 头（$n_{\text{kv\_heads}} = 1$）。
  * ***GQA*（分组查询注意力，*Grouped-Query Attention*）：** Query 头被划分为 $n_{\text{kv\_heads}}$ 组，其中每组 $G = n_{\text{q\_heads}} / n_{\text{kv\_heads}}$ 个 Query 头共享一个 Key 与 Value 头。
* **张量并行（*TP*）与 *TP Ranks*：** 将模型层切分到多张 GPU（称为 *ranks*）上；若 $\text{TP} > n_{\text{kv\_heads}}$，KV 头就必须在 *ranks* 间复制而无法干净切分。
* **低秩投影（*Low-Rank Projection*）与潜向量（*Latent Vector*, $c_t^{KV}$）：** 通过下投影矩阵将高维向量压缩进大小为 $d_c \ll n_h d_h$ 的紧凑中间（“潜”）向量，需要时再向上投影展开。
* ***RoPE*（旋转位置编码，*Rotary Position Embedding*）：** 一种通过将 Query 和 Key 向量乘以与位置相关的二维旋转矩阵 $R_t$ 来注入 *token* 位置 $t$ 的编码方式。
* ***MLA*（多头潜注意力，*Multi-Head Latent Attention*）与矩阵吸收（*Matrix Absorption*）：** DeepSeek 的注意力机制，将 $K$ 和 $V$ 联合压缩进单个潜向量 $c_t^{KV}$ 外加一个小型**解耦 *RoPE* 键（*decoupled RoPE key*）** $k_t^R$。在 *Decode* 期间，**矩阵吸收**利用矩阵乘法结合律将上投影矩阵（$W^{UK}, W^{UV}$）折叠进 $W_Q$ 和 $W_O$ 中，从而根本无需在 *HBM* 中物化完整的 $K^C, V^C$ 张量。
* ***CUDA Context* 与激活工作区（*Activation Workspace*）：** NVIDIA CUDA 驱动/运行时预留的基础 GPU 显存以及层执行期间使用的临时暂存缓冲区。

---

## 1. *KV Cache* 为何存在：以显存换取避免二次方级重算

在因果自注意力中，长度为 $t$ 的序列要求每个查询向量 $q_t$ 关注所有过去和当前的键 $k_1, \dots, k_t$ 与值 $v_1, \dots, v_t$：

$$\text{Attention}(q_t, K_{1:t}, V_{1:t}) = \text{softmax}\!\left(\frac{q_t K_{1:t}^T}{\sqrt{d_{\text{head}}}}\right) V_{1:t}$$

设想一个没有缓存的朴素 PyTorch 生成循环：在每一步 $t$，你把新 *token* 拼接到序列上 `tokens = torch.cat([tokens, next_token], dim=1)` 并对整个历史 `1..t` 调用 `model(tokens)`。这迫使模型在每一步都对所有前序 $t$ 个 *tokens* 重新运行线性投影 $K_{1:t} = X_{1:t} W_K$ 与 $V_{1:t} = X_{1:t} W_V$——将原本 $O(S^2)$ 的生成过程变成了 $O(S^3)$ 的计算量。

由于因果掩码保证隐藏状态 $x_i$（$i < t$）绝不依赖于未来的 *tokens* $x_{i+1}, \dots, x_t$，一旦在 *Prefill* 或早期的 *Decode* 步中算出，其投影出的 Key 向量 $k_i$ 与 Value 向量 $v_i$ 在**数学上便是不可变的**。通过将 $(k_i, v_i)$ 保存在一个持久化的 GPU *HBM* 张量——***KV Cache***——中，并在每一步仅追加新 *token* 的切片 `(k_t, v_t)`，*Decode* 每步只需投影 1 个 *token*（`[B, 1, d_model] @ [d_model, d_kv]`）而非 $t$ 个 *tokens*。这将每步投影工作量从 $O(t)$ 降至 $O(1)$，以 ***VRAM* 容量和 *HBM* 读取带宽**换取了巨大的 *FLOP* 节省。

---

## 2. 精确 *KV Cache* 显存方程

在 PyTorch 中，单个 *Transformer* 层的 *KV Cache* 是一对张量 `(K_cache, V_cache)`，每个形状为 `[B, n_kv_heads, S, d_head]`。对于一个拥有 $n_{\text{layers}}$ 个模块、每层 $n_{\text{kv\_heads}}$ 个 Key-Value 注意力头、头维度 $d_{\text{head}}$ 以及每参数 $b$ 字节（$\text{bytes\_per\_param}$）数值精度的标准 decoder-only *Transformer*，每 *token* 所需的精确 *KV Cache* 显存为：

$$\text{Bytes per Token} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_param}$$

每一个因子都有精确的物理含义：
* **$2$**：每层每个 *token* 存储两个独立张量——一个 **Key（$K$）**张量与一个 **Value（$V$）**张量。
* **$n_{\text{layers}}$**：每个 *Transformer* 层维护自己独立的注意力投影矩阵（$W_K^{(l)}, W_V^{(l)}$），因此拥有各自独立的 KV 状态。
* **$n_{\text{kv\_heads}} \times d_{\text{head}}$**：每层每 *token* 的 $K$（或 $V$）投影总隐藏宽度。关键在于，这取决于 $n_{\text{kv\_heads}}$，**而非** $n_{\text{q\_heads}}$ 或 $d_{\text{model}}$。
* **$\text{bytes\_per\_param}$ ($b$)**：BF16/FP16 为 $2$ 字节，FP8（E4M3/E5M2）或 INT8 为 $1$ 字节（忽略微小的 per-head/per-token 缩放因子），FP32 为 $4$ 字节。

对于一个包含 $B$ 个活跃序列、每个总上下文长度为 $S = S_{\text{prompt}} + S_{\text{generated}}$ 的 *batch*，总 *KV Cache* 分配量为：

$$\text{Total KV Cache Bytes} = B \times S \times 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_param}$$

*（关于单位的工程注记：硬件显存容量如“80 GB H100”常以十进制 GB（$10^9$ B）宣传，而在 SXM5 上实际等于 $80\text{ GiB}$（$80 \times 2^{30} \approx 85.9\text{ GB}$，扣除 ECC/驱动预留后可用约 ~79.1–79.6 GiB）。由于 *token* 长度习惯取 2 的幂次（$8\text{k} = 8{,}192$，$32\text{k} = 32{,}768$，$128\text{k} = 131{,}072$），我们在后文算例中同时给出精确二进制 **GiB**（$2^{30}$ B）和十进制 **GB**（$10^9$ B）。）*

---

## 3. 架构演进：*MHA*、*MQA*、*GQA* 与 *MLA*

由于 *KV Cache* 大小随 $n_{\text{kv\_heads}} \times d_{\text{head}}$ 线性缩放，现代 LLM 架构在保持 Query 维度丰富的同时，激进地压缩 KV 维度。

### 3.1 多头注意力（*MHA*, *Multi-Head Attention*）
* **设计：** 用于 GPT-3、Llama-1 与 Llama-2 7B/13B。每个 Query 头都拥有自己专属的 Key 头与 Value 头：
  $$n_{\text{kv\_heads}} = n_{\text{q\_heads}}, \quad d_{\text{kv}} = n_{\text{q\_heads}} \cdot d_{\text{head}} = d_{\text{model}}$$
* **影响：** 表达灵活性最高，但每 *token* 的 *KV Cache* 体积灾难性地庞大。对于 70B 级模型（$n_{\text{layers}}=80, n_h=64, d_h=128$），*MHA* 每 *token* 消耗 **$2.5\text{ MiB}$**，将单张 GPU 的并发度限制在区区几个请求以内。

### 3.2 多查询注意力（*MQA*, *Multi-Query Attention*）
* **设计：** 由 Shazeer（2019）提出，用于 Falcon-40B/180B 与 PaLM。所有 $n_{\text{q\_heads}}$ 个 Query 头共享**单个** Key 头与**单个** Value 头：
  $$n_{\text{kv\_heads}} = 1$$
* **影响：** 将 *KV Cache* 体积与 *decode* 注意力 *HBM* 带宽缩减 $n_{\text{q\_heads}}$ 倍（例如 **32x 至 64x 缩减**）。
* **权衡：** 在前沿模型规模下相比 *MHA* 可能出现轻微质量退化或训练不稳定，且限制了张量并行（若 $\text{TP} > n_{\text{kv\_heads}}$，那唯一一个 KV 头必须跨 *TP ranks* 复制而无法切分）。

### 3.3 分组查询注意力（*GQA*, *Grouped-Query Attention*）
* **设计：** 由 Ainslie 等人（2023）提出，被 Llama-2 70B、Llama-3（8B/70B/405B）、Mistral 与 Qwen2.5 广泛采用。Query 头被划分为 $n_{\text{kv\_heads}}$ 组，每个 KV 头服务一组 $G = n_{\text{q\_heads}} / n_{\text{kv\_heads}}$ 个 Query 头：
  $$1 < n_{\text{kv\_heads}} < n_{\text{q\_heads}}, \quad \text{压缩因子} = G = \frac{n_{\text{q\_heads}}}{n_{\text{kv\_heads}}}$$
  在 PyTorch 语义下，*KV Cache* 在 *HBM* 中仅存储 `n_kv_heads` 个切片，而注意力 *kernel* 在高速片上 *SRAM* 中实时将每个 Key/Value 头广播给其配对的 $G$ 个 Query 头——绝不在 *HBM* 中物化复制的 `n_q_heads` 张量。
* **影响：** 在取得接近 *MHA* 模型质量的同时，将 *KV Cache* 缩小 $4\times$ 到 $8\times$（例如 $n_{\text{kv\_heads}} = 8$ 允许在最高 $\text{TP}=8$ 的**张量并行**下干净切分，每张 GPU 拥有 $1$ 个 KV 头与 $n_q/8$ 个 Query 头，无需跨 GPU 复制 *KV caches*）。

### 3.4 多头潜注意力（*MLA*, *Multi-Head Latent Attention* — DeepSeek-V2 / V3 / R1）
* **设计：** 在 DeepSeek-V2 中引入并在 DeepSeek-V3/R1（671B *MoE*）中大规模应用。*MLA* 不再为每个头投影独立的 $K$ 和 $V$ 张量并缓存它们，而是执行**联合低秩 KV 压缩**，将其压入单个紧凑的潜向量 $c_t^{KV} \in \mathbb{R}^{d_c}$（其中 $d_c \ll n_h d_h$，例如 $d_c = 512$ vs. $128 \times 128 = 16{,}384$）：
  $$c_t^{KV} = x_t W^{DKV}, \quad K_t^C = c_t^{KV} W^{UK}, \quad V_t^C = c_t^{KV} W^{UV}$$
  此处 $W^{DKV}$ 是将 $x_t$ 压缩为 $512$ 维潜向量的下投影矩阵，而 $W^{UK}, W^{UV}$ 是将其重新展开为完整每头 Keys 和 Values 的上投影矩阵。
* **解耦 *RoPE*（*Decoupled RoPE*）：** 旋转位置编码（*RoPE*）会在 $q_t$ 和 $k_t$ 之间注入与位置相关的旋转矩阵 $R_t$（$q_t R_t K_j^T$）。如果将 *RoPE* 直接施加在 $K_t^C = c_t^{KV} W^{UK}$ 上，位置相关的旋转 $R_t$ 就会横亘在 $W^{UK}$ 与 $W_Q$ *之间*，使我们无法提前把 $W^{UK}$ 合并进 $W_Q$。*MLA* 的解法是将 Query 与 Key 均拆分为位置无关的**内容部分**（$C$）与一个小型共享的**解耦 *RoPE* 键** $k_t^R = \text{RoPE}(x_t W^{KR}) \in \mathbb{R}^{d_h^R}$（例如 $d_h^R = 64$，跨所有查询头广播），然后将两者拼接：
  $$q_t = [q_t^C;\; q_t^R], \quad k_t = [K_t^C;\; k_t^R]$$
* **精确 *MLA KV Cache* 每 *Token* 字节数：** 推理期间，我们**仅**缓存压缩后的潜向量 $c_t^{KV}$ 与解耦 *RoPE* 键 $k_t^R$（绝不缓存解压后的 $K_t^C, V_t^C$！）：
  $$\text{Bytes per Token}_{\text{MLA}} = n_{\text{layers}} \times (d_c + d_h^R) \times \text{bytes\_per\_param}$$
  *（注意这里**没有因子 2**，因为 $c_t^{KV}$ 联合生成了 $K^C$ 和 $V^C$ 两者！）*
* **推理矩阵吸收技巧（*Matrix Absorption*）：** 在 *Decode* 期间，*MLA* 利用矩阵乘法结合律 $(AB)C = A(BC)$，避免在 *HBM* 中物化 $K^C = c^{KV} W^{UK}$ 与 $V^C = c^{KV} W^{UV}$：
  $$(q_t^C) (c_j^{KV} W^{UK})^T = \underbrace{(q_t^C (W^{UK})^T)}_{\text{吸收进 Query}} (c_j^{KV})^T$$
  由于 $q_t^C$ 是单个 *decode* 向量，在进入注意力循环前将其乘以 $(W^{UK})^T$ 一次，即可让 *kernel* 直接对 *HBM* 中压缩的 $c_j^{KV}$ 条目做点积。同理，$W^{UV}$ 被吸收进输出投影 $W^O$。于是，*decode* 注意力 *kernel* 每层每 *token* **仅从 *HBM* 读取 $d_c + d_h^R = 576$ 个标量**——在实现比 *GQA* 更小 *KV Cache* 占用的同时，达到甚至超越完整 128 头 *MHA* 的质量。

```mermaid
flowchart LR
    X["输入隐藏状态 x_t (1 x d_model)"] --> MHA["MHA: K, V 各为 (n_q x d_head) -> 缓存 2 * n_q * d_head"]
    X --> GQA["GQA: K, V 各为 (n_kv x d_head), G = n_q/n_kv -> 缓存 2 * n_kv * d_head"]
    X --> MQA["MQA: K, V 各为 (1 x d_head) -> 缓存 2 * d_head"]
    X --> MLA["MLA: 联合潜向量 c_KV (d_c) + RoPE Key k_R (d_h_R) -> 缓存 d_c + d_h_R"]
```

---

## 4. 自回归 *KV Cache* 读/追加机制

在 *Decode* 第 $t$ 步（此时序列已经缓存了 $S = S_p + t - 1$ 个 *tokens*），每个 *Transformer* 层都在其 *KV Cache* 缓冲区上执行严格的**先追加、后读取（*append-then-read*）**生命周期：

```mermaid
sequenceDiagram
    participant Tok as "Decode Token x_t"
    participant Proj as "QKV 线性层"
    participant HBM as "HBM3 中的 KV Cache"
    participant Attn as "Attention Kernel"

    Tok->>Proj: 投影单个 token (1 x d_model)
    Proj-->>Attn: 输出 q_t (n_q x d_head)
    Proj->>HBM: 将 k_t, v_t 写入槽位索引 S (追加 1 个 token)
    HBM->>Attn: 从 HBM 流式读取所有 K_0..S 与 V_0..S (读取 S + 1 个 tokens)
    Attn->>Attn: 计算得分 q_t * K_0..S^T / sqrt(d_h) 与 softmax
    Attn->>Attn: 对 V_0..S 累加加权和
    Attn-->>Tok: 输出上下文向量 (n_q x d_head) -> O_proj
```

注意其中的不对称性：在第 $t$ 步，仅仅向 *KV Cache* 写入 **1 个 *token***，却必须跨越每一层从 *HBM* 读取 **$S + 1$ 个 *tokens***。当 $S$ 达到 $32\text{k}\text{--}128\text{k}$ 时，流式读取 *KV Cache* 便会主导 *HBM* 带宽。

---

## 5. 数值算例对比（8k、32k、128k 上下文）

让我们计算四种参考配置下精确的 BF16（$b = 2$ 字节）*KV Cache* 占用：

1. **Llama-3 8B（*GQA*）：** $n_{\text{layers}}=32,\; n_{\text{q}}=32,\; n_{\text{kv}}=8,\; d_{\text{head}}=128$，静态 BF16 权重 $\approx 16.06\text{ GB}$（$14.96\text{ GiB}$）。
2. **Llama-3 8B（假设的 *MHA*）：** 同架构但 $n_{\text{kv}}=32$（用于对比）。
3. **Llama-3 70B（*GQA*）：** $n_{\text{layers}}=80,\; n_{\text{q}}=64,\; n_{\text{kv}}=8,\; d_{\text{head}}=128$，静态 BF16 权重 $\approx 141.1\text{ GB}$（$131.4\text{ GiB}$）。
4. **Llama-3 70B（假设的 *MHA*）：** 同架构但 $n_{\text{kv}}=64$（用于对比）。
5. **DeepSeek-V3 / R1（*MLA*）：** $n_{\text{layers}}=61,\; n_{\text{q}}=128,\; d_c=512,\; d_h^R=64$，总权重 $671\text{B}$（BF16 约 $\sim 1{,}342\text{ GB}$ / FP8 约 $671\text{ GB}$）。

### 5.1 精确每 *Token* 字节数（BF16，$b = 2$）

* **Llama-3 8B（假设的 *MHA*）：**
  $$2 \times 32 \times 32 \times 128 \times 2 = 524{,}288\text{ B/tok} = 512.0\text{ KiB/tok} = 0.524\text{ MB/tok}$$
* **Llama-3 8B（实际 *GQA*, $G=4$）：**
  $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ B/tok} = 128.0\text{ KiB/tok} = 0.131\text{ MB/tok}$$
* **Llama-3 70B（假设的 *MHA*）：**
  $$2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440\text{ B/tok} = 2{,}560.0\text{ KiB/tok} = 2.50\text{ MiB/tok}\; (2.621\text{ MB/tok})$$
* **Llama-3 70B（实际 *GQA*, $G=8$）：**
  $$2 \times 80 \times 8 \times 128 \times 2 = 327{,}680\text{ B/tok} = 320.0\text{ KiB/tok} = 0.328\text{ MB/tok}$$
* **DeepSeek-V3（*MLA*）：**
  $$61 \times (512 + 64) \times 2 = 70{,}272\text{ B/tok} = 68.625\text{ KiB/tok} = 0.0703\text{ MB/tok}$$

*（将 DeepSeek-V3 *MLA* 与同等 61 层、128 头、$d_h=128$ 的 *MHA* 模型对比：$2 \times 61 \times 128 \times 128 \times 2 = 3{,}997{,}696\text{ B/tok} \approx 3.81\text{ MiB/tok}$。相比 128 头 *MHA*，*MLA* 将 *KV Cache* 缩减了 **56.9 倍**——即削减了 **98.2%**！）*

### 5.2 跨上下文长度的占用（$B = 1$）

| 模型与注意力类型 | 每 *Token* 字节数（BF16） | 8k（$8{,}192$） | 32k（$32{,}768$） | 128k（$131{,}072$） |
| :--- | :---: | :---: | :---: | :---: |
| **Llama-3 8B（*MHA*）** | $512.0\text{ KiB}$ | $4.00\text{ GiB}$（$4.29\text{ GB}$） | $16.00\text{ GiB}$（$17.18\text{ GB}$） | $64.00\text{ GiB}$（$68.72\text{ GB}$） |
| **Llama-3 8B（*GQA-8*）** | $128.0\text{ KiB}$ | $1.00\text{ GiB}$（$1.07\text{ GB}$） | $4.00\text{ GiB}$（$4.29\text{ GB}$） | $16.00\text{ GiB}$（$17.18\text{ GB}$） |
| **Llama-3 70B（*MHA*）** | $2{,}560.0\text{ KiB}$ | $20.00\text{ GiB}$（$21.47\text{ GB}$） | $80.00\text{ GiB}$（$85.90\text{ GB}$） | $320.00\text{ GiB}$（$343.60\text{ GB}$） |
| **Llama-3 70B（*GQA-8*）** | $320.0\text{ KiB}$ | $2.50\text{ GiB}$（$2.68\text{ GB}$） | $10.00\text{ GiB}$（$10.74\text{ GB}$） | $40.00\text{ GiB}$（$42.95\text{ GB}$） |
| **DeepSeek-V3（*MLA*）** | $68.625\text{ KiB}$ | $0.536\text{ GiB}$（$0.58\text{ GB}$） | $2.145\text{ GiB}$（$2.30\text{ GB}$） | $8.578\text{ GiB}$（$9.21\text{ GB}$） |

### 5.3 多 *Batch* 缩放（$B = 1, 8, 32, 64$）

乘以 *batch size* $B$ 后，就能直观看到为什么对于长上下文负载，**是 *KV Cache* 容量——而非模型权重——决定了集群规模**：

| 模型（BF16 KV） | 上下文 $S$ | $B = 1$ | $B = 8$ | $B = 32$ | $B = 64$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3 8B（*GQA*）** | **8k** | $1.00\text{ GiB}$（$1.07\text{ GB}$） | $8.00\text{ GiB}$（$8.59\text{ GB}$） | $32.00\text{ GiB}$（$34.36\text{ GB}$） | $64.00\text{ GiB}$（$68.72\text{ GB}$） |
| **Llama-3 8B（*GQA*）** | **32k** | $4.00\text{ GiB}$（$4.29\text{ GB}$） | $32.00\text{ GiB}$（$34.36\text{ GB}$） | $128.00\text{ GiB}$（$137.44\text{ GB}$） | $256.00\text{ GiB}$（$274.88\text{ GB}$） |
| **Llama-3 8B（*GQA*）** | **128k** | $16.00\text{ GiB}$（$17.18\text{ GB}$） | $128.00\text{ GiB}$（$137.44\text{ GB}$） | $512.00\text{ GiB}$（$549.76\text{ GB}$） | $1{,}024.0\text{ GiB}$（$1.10\text{ TB}$） |
| **Llama-3 70B（*GQA*）** | **8k** | $2.50\text{ GiB}$（$2.68\text{ GB}$） | $20.00\text{ GiB}$（$21.47\text{ GB}$） | $80.00\text{ GiB}$（$85.90\text{ GB}$） | $160.00\text{ GiB}$（$171.80\text{ GB}$） |
| **Llama-3 70B（*GQA*）** | **32k** | $10.00\text{ GiB}$（$10.74\text{ GB}$） | $80.00\text{ GiB}$（$85.90\text{ GB}$） | $320.00\text{ GiB}$（$343.60\text{ GB}$） | $640.00\text{ GiB}$（$687.19\text{ GB}$） |
| **Llama-3 70B（*GQA*）** | **128k** | $40.00\text{ GiB}$（$42.95\text{ GB}$） | $320.00\text{ GiB}$（$343.60\text{ GB}$） | $1{,}280.0\text{ GiB}$（$1.37\text{ TB}$） | $2{,}560.0\text{ GiB}$（$2.75\text{ TB}$） |
| **DeepSeek-V3（*MLA*）** | **32k** | $2.15\text{ GiB}$（$2.30\text{ GB}$） | $17.16\text{ GiB}$（$18.42\text{ GB}$） | $68.63\text{ GiB}$（$73.69\text{ GB}$） | $137.25\text{ GiB}$（$147.37\text{ GB}$） |
| **DeepSeek-V3（*MLA*）** | **128k** | $8.58\text{ GiB}$（$9.21\text{ GB}$） | $68.63\text{ GiB}$（$73.69\text{ GB}$） | $274.50\text{ GiB}$（$294.74\text{ GB}$） | $549.00\text{ GiB}$（$589.48\text{ GB}$） |

### 5.4 在单张 80 GB H100 上的实际容量推论

假设我们在单张 **H100 80 GB** GPU（约 $\approx 79.2\text{ GiB}$ 可用）上部署 **Llama-3 8B（BF16）**：
* 静态模型权重占用 $\approx 14.96\text{ GiB}$，CUDA 上下文 + 激活工作区占用 $\approx 4.24\text{ GiB}$，剩余 **$\mathbf{60.0\text{ GiB}}$** 分配给 *KV Cache* 池。
* **最大并发请求数（$B_{\max}$）：**
  * 在 $S = 8\text{k}$（$1.0\text{ GiB/req}$）：$B_{\max} = \mathbf{60\text{ 个请求}}$。
  * 在 $S = 32\text{k}$（$4.0\text{ GiB/req}$）：$B_{\max} = \mathbf{15\text{ 个请求}}$。
  * 在 $S = 128\text{k}$（$16.0\text{ GiB/req}$）：$B_{\max} = \mathbf{3\text{ 个请求}}$！
* 如果没有 *GQA*（假设 Llama-3 8B 使用 *MHA*，每 $32\text{k}$ 请求占用 $16.0\text{ GiB}$），单张 80 GB H100 在 32k 下只能容纳 **3 个请求**，而在 128k 下更是 **0 个请求**（$64\text{ GiB} > 60\text{ GiB}$）。

---

**页面导航：** [← 01. 推理阶段解剖](./01-inference-phase-anatomy-prefill-vs-decode.md) | [关卡 3 概览](./README.md) | [下一篇：03. 注意力显存与长上下文 →](./03-attention-memory-and-long-contexts.md)
