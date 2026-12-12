# 04. *Mixture-of-Experts*（*MoE*）架构

[← 03. 注意力显存与长上下文](./03-attention-memory-and-long-contexts.md) | [关卡 3 概览](./README.md) | [下一篇：05. 效率指标：MFU 与 MBU →](./05-efficiency-metrics-mfu-and-mbu.md)

混合专家（*Mixture-of-Experts*）模型在显存中装入数千亿个参数，但在处理每个词时却只运行其中极小的一部分。本文档解释稀疏路由如何工作、为什么它在提示词处理期间大幅削减计算量，以及为什么它在逐词元生成期间却意外撞上显存带宽墙。

---

## 核心概念与术语

以下概念按依赖顺序排列，确保后面的定义仅建立在前面的基础之上：

* ***Token*、隐藏状态（$x_t$）与 *Transformer* 模块：** ***token*** 是文本的基本单元，在层内部表示为长度为 $d_{\text{model}}$ 的向量 $x_t$。每个 *Transformer* 模块依次应用**注意力（*Attention*）**、***RMSNorm***（均方根归一化）、**残差连接（*residual connection*）**（将输入 $x_t$ 加回子层输出）以及**前馈网络（*FFN*）**。
* **稠密 *Transformer* vs. 混合专家（*MoE*）：** 在**稠密** *Transformer* 中，每个 *token* 都会穿过每一层 100% 的权重。***MoE*** 将每个模块中单一的大型 *FFN* 替换为 $E$ 个更小的并行 *FFN* 子网络（称为**专家 *experts***），每个 *token* 仅激活其中 $K \ll E$ 个专家。
* **总参数量（$P_{\text{total}}$）vs. 激活参数量（$P_{\text{active}}$）：** $P_{\text{total}}$ 是存储在 GPU 显存中的全部权重（embeddings、最终词表 **LM head**、注意力层、归一化层、路由器以及所有 $E$ 个专家）。$P_{\text{active}}$ 是处理单个 *token* 时实际执行的那部分权重子集。
* **门控（路由）网络、*Logits*（$h_t$）与 *Top-$K$* 路由：** 一个小型线性层（$W_g$），为 *token* $x_t$ 对每个专家打分（产生名为 ***logits*** $h_t$ 的原始得分）并选出得分最高的 ***Top-$K$*** 个专家。
* ***Softmax* vs. *Sigmoid* 门控：** ***Softmax*** 将 *logits* 转换为总和为 $1$ 的概率（迫使专家之间互相竞争）；***Sigmoid***（$\sigma(h) = 1 / (1 + e^{-h})$）在 *Top-$K$* 选择与归一化之前，独立地将每个专家评分在 $0$ 到 $1$ 之间。
* **路由坍塌（*Routing Collapse*）、负载均衡与 *Perplexity*：** 当少数专家在训练期间吸走了几乎所有 *tokens* 而其他专家无人问津时，就会发生**路由坍塌**，从而制造出**掉队节点（*stragglers*）**（过载的 GPU）。**辅助损失（*Auxiliary loss*, $\mathcal{L}_{\text{aux}}$）**与 **router z-loss** 对不均衡路由施加惩罚，而**无辅助损失的偏置均衡（*auxiliary-loss-free bias balancing*）**通过调整每专家选择偏置 $b_i$ 来均衡负载，且不损害 ***perplexity***（文本预测误差）。
* **共享专家（*Shared Experts*, $N_s$）vs. 路由专家（*Routed Experts*, $N_r$ / $E$）：** **共享专家**在每个 *token* 上无条件执行，用于捕捉通用语言模式；**路由专家**是由路由器条件性选中的细粒度专家。
* **专家容量（*Expert Capacity*, $C$）、容量因子（*Capacity Factor*, $\text{CF}$）与 *Token* 丢弃（*Token Dropping*）：** 早期的 *MoE* 系统为每个专家分配固定容量 $C$ 个 *tokens* 的缓冲区；若选择某专家的 *tokens* 超过 $C$ 个，多余的 *tokens* 就会被**丢弃（*dropped*）**（跳过），而未填满的专家则在零填充上浪费算力。
* ***Grouped GEMM*（无丢弃 *Dropless MoE*）：** 一种 GPU 矩阵乘法，按专家 ID 对 *tokens* 分组，并在单次发射中运行变长矩阵乘（$M_i \times K \times N$），无需零填充也不丢弃任何 *token*。
* ***HBM*、*SRAM*、数值精度（*FP32*、*BF16*、*FP8*、*FP4*）与 *FLOPs*：** ***HBM*** 是片外 GPU 显存（*VRAM*）；***SRAM*** 是高速片上内存。***FP32***（4 B）、***BF16***（2 B）、***FP8***（1 B）与 ***FP4***（0.5 B）是数值格式。***FLOPs*** 统计浮点运算次数。
* ***GEMV*、算术强度（$I$）、脊点（$I^*$）与 *Memory-Bound* vs. *Compute-Bound*：** ***GEMM*** 乘两个矩阵（$M > 1$）；***GEMV*** 将单个向量乘以矩阵（$M = 1$）。**算术强度**（$I = \text{FLOPs} / \text{Bytes}_{\text{HBM}}$）低于 GPU **脊点**（$I^*$）时处于 ***memory-bound***（计算单元停顿等待 *HBM* 读取）；达到或高于 $I^*$ 时处于 ***compute-bound***。
* ***Prefill*、*Decode*、*ITL* 与 *Prefill/Decode Disaggregation*：** ***Prefill*** 并行处理 *prompt tokens*；***Decode*** 每步为每个请求生成 1 个 *token*（以 ***ITL*** 词元间延迟衡量）。**分离（*Disaggregation*）**将 *Prefill* 和 *Decode* 隔离到独立的 GPU 资源池上。
* **数据并行（*DP*）、专家并行（*EP*）与 *All-to-All* 分发：** ***DP*** 在不同 GPU 上运行不同的请求 *batches*；***EP*** 将不同的专家放置在不同的 GPU（*ranks*）上。***All-to-All*** 是一种集合网络通信，每张 GPU 将 *tokens* 路由到持有其选中专家的对应 GPU。

---

## 1. 稀疏缩放：总参数量 vs. 每 *Token* 激活参数量

在稠密 *Transformer* 中，每个 *token* 都穿过完全相同的 `nn.Linear` *FFN* 层，将模型容量（存储在权重中的知识）与每 *token* 计算量 *FLOPs* 刚性绑定在一起（每 *token* $\text{FLOPs} \approx 2 \cdot P_{\text{total}}$）。**混合专家（*MoE*）**打破了这种绑定：它将每个 *Transformer* 模块中单一的大型前馈网络（*FFN*）替换为包含 $E$ 个更小并行 *FFN* **专家**的 `nn.ModuleList`，外加一个轻量级**门控（路由）网络**（`nn.Linear(d_model, E)`），每个 *token* 仅激活其中 $K \ll E$ 个专家。

尽管每个 *token* 只运行 $K$ 个专家，**全部 $E$ 个专家都必须常驻在 GPU *VRAM* 中**，因为一个 *batch* 内的不同 *tokens*——或者单个序列中前后相邻的 *tokens*——会路由到不同的专家。这就造成了两个参数计数之间的鲜明分化：
* **总参数量（$P_{\text{total}}$）：** 驻留在 *HBM* 中的全部权重（embeddings、注意力投影、归一化、路由器、共享专家以及全部 $E$ 个路由专家）。它决定了**静态 *VRAM* 容量**与所需的最少 GPU 数量。
* **每 *Token* 激活参数量（$P_{\text{active}}$）：** 为单个 *token* 的前向传播实际执行的权重参数（注意力投影、共享专家以及每层选中的 $K$ 个路由专家）。它决定了**每 *token* 的 *FLOPs***。

$$P_{\text{total}} = P_{\text{shared\_backbone}} + L_{\text{moe}} \cdot E \cdot P_{\text{expert}}, \qquad P_{\text{active}} = P_{\text{shared\_backbone}} + L_{\text{moe}} \cdot K \cdot P_{\text{expert}}$$

*（注：注意力投影与 embeddings 对每个 *token* 始终激活，因此 $P_{\text{shared\_backbone}}$ 包含所有注意力层、共享专家（若有）、归一化层、路由器以及未共享的 embeddings/LM head。）*

### 代表性前沿 *MoE* 架构

| 模型 | 总参数（$P_{\text{total}}$） | 每 *Token* 激活参数（$P_{\text{active}}$） | 路由专家数（$E$） | *Top-$K$* | 共享专家数（$N_s$） | BF16 权重 *VRAM* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mixtral 8x7B** | $46.7\text{B}$ | $12.9\text{B}$ | $8$ | $2$ | $0$ | $\sim 93.4\text{ GB}$ |
| **Mixtral 8x22B** | $141\text{B}$ | $39\text{B}$ | $8$ | $2$ | $0$ | $\sim 282\text{ GB}$ |
| **Qwen2.5 / Qwen3-235B-A22B** | $235\text{B}$ | $22\text{B}$ | $128$ | $8$ | $0$ | $\sim 470\text{ GB}$ |
| **DeepSeek-V3 / R1** | $671\text{B}$ | $37\text{B}$ | $256$ | $8$ | $1$ | $\sim 1{,}342\text{ GB}$（FP8 为 $671\text{ GB}$） |

注意这里的缩放杠杆：DeepSeek-V3 拥有 **671B 参数**的模型知识，而每个 *token* 仅执行 **37B 激活参数**（仅占总权重的 ~5.5%），使其在 *compute-bound* 的训练与 *Prefill* 期间拥有类似 ~37B 稠密模型的 *FLOP* 开销。

---

## 2. 门控网络、路由函数与负载均衡

给定从 *Attention* + *Post-Attention RMSNorm* 子层流出的输入 *token* 隐藏状态 $x_t \in \mathbb{R}^{d_{\text{model}}}$，路由器通过一个小型线性投影 $W_g \in \mathbb{R}^{d_{\text{model}} \times E}$（为保证数值稳定性几乎总是保持在 FP32）计算标量亲和度 *logits* $h_t \in \mathbb{R}^E$：

$$h_t = x_t W_g$$

### 2.1 *Top-$K$* *Softmax* vs. *Sigmoid* 门控

有两种主流归一化方案将原始 *logits* $h_{t,i}$ 转换为专家混合权重 $g_{t,i}$：

1. ***Top-$K$* *Softmax* 门控（Switch Transformer、Mixtral）：**
   * *Pre-TopK Softmax* 先在所有 $E$ 个专家上计算 $p_t = \text{softmax}(h_t)$，然后选出 *Top-$K$*（并可选地重归一化）。
   * *Top-$K$-then-Softmax*（Mixtral 8x7B）先选出 $K$ 个最高 *logits*，然后严格仅在这 $K$ 个胜出者上应用 *softmax*：
     $$g_{t,i} = \begin{cases} \dfrac{\exp(h_{t,i})}{\sum_{j \in \text{TopK}(h_t)} \exp(h_{t,j})} & \text{若 } i \in \text{TopK}(h_t) \\ 0 & \text{否则} \end{cases}$$
   * **行为：** *Softmax* 迫使专家之间互相竞争（$\sum g_{t,i} = 1$）。当 $E$ 极其庞大（如 $E = 256$）时，跨全 $E$ 个专家的竞争性 *softmax* 可能遭受梯度消失与概率稀释。

2. **带 *Top-$K$* 归一化的 *Sigmoid* 门控（DeepSeek-V3）：**
   * 每个专家的亲和度通过逻辑 *sigmoid* 独立计算：
     $$s_{t,i} = \sigma(h_{t,i}) = \frac{1}{1 + e^{-h_{t,i}}}$$
   * 选出 $\mathcal{T}_t = \text{TopK}(s_t, K)$，然后仅在选中的这 $K$ 个权重间归一化：
     $$g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad \text{对 } i \in \mathcal{T}_t$$

路由 *FFN* 的输出即为所选专家输出的加权和：

$$y_{\text{routed}}(x_t) = \sum_{i \in \mathcal{T}_t} g_{t,i} \cdot \text{FFN}_i(x_t)$$

### 2.2 负载均衡：辅助损失 vs. 无辅助损失的偏置均衡

若没有显式正则化，路由器会陷入**路由坍塌（*routing collapse*）**：一个正反馈循环，训练初期少数专家多收到了一点 *tokens*、因而学得更快、获得更高的路由器 *logits*，并迅速垄断全部 *tokens* 的 99%——让其余专家变成死权重，并在专家并行下制造严重的 GPU 掉队节点。

1. **经典辅助负载均衡损失（Switch / GShard / Mixtral）：**
   在包含 $T$ 个 *tokens* 的 *batch* 上向训练损失添加一个可微惩罚项：
   $$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$$
   其中 $f_i = \frac{1}{T K} \sum_{t=1}^{T} \mathbb{I}(i \in \mathcal{T}_t)$ 是实际路由给专家 $i$ 的选择比例，而 $P_i = \frac{1}{T} \sum_{t=1}^{T} p_{t,i}$ 是分配给专家 $i$ 的平均路由概率（常搭配一个小型 ***router z-loss*** $\mathcal{L}_z = \frac{1}{T} \sum_t (\log \sum_i e^{h_{t,i}})^2$ 以防 *logit* 爆炸）。
   * **缺陷：** 调节 $\alpha$ 会产生对抗性权衡：太小会导致路由坍塌；太大则强迫路由器纯粹为了凑均匀负载而把 *tokens* 塞给次优专家，直接拉低 *perplexity*。

2. **无辅助损失的偏置均衡（*Auxiliary-Loss-Free Bias Balancing*，DeepSeek-V3）：**
   彻底从梯度目标中移除 $\mathcal{L}_{\text{aux}}$（$\alpha = 0$），转而引入一个**仅在 *Top-$K$* 索引选择期间使用**的不可微每专家动态偏置项 $b_i$：
   $$\mathcal{T}_t = \text{TopK}\!\left(\{s_{t,i} + b_i\}_{i=1}^E,\; K\right), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}}$$
   注意偏置 $b_i$ 仅改变*哪个*专家赢得 *Top-$K$* 席位，而输出缩放权重 $g_{t,i}$ 依然使用**纯净、无偏的**亲和度 $s_{t,i}$。每一步训练结束后，如果专家 $i$ 收到的 *tokens* 多于平均值，则 $b_i \leftarrow b_i - \gamma$；如果负载不足，则 $b_i \leftarrow b_i + \gamma$（更新速率 $\gamma \approx 10^{-3}$）。在推理阶段，$b_i$ 被冻结为一个静态的路由器偏置向量，从而在不牺牲语言建模质量的前提下实现近乎完美的负载均衡。

---

## 3. 共享专家 vs. 路由专家（*DeepSeekMoE*）

传统的粗粒度 *MoE*（如 Mixtral $E=8, K=2$）存在**知识冗余**：通用句法与基础能力（如标点符号、基础语法、常见实体）必须在多个路由专家之间各自重复学习一份，因为没有任何单个专家能看到所有 *tokens*。

***DeepSeekMoE*** 通过两项架构机制解决这一问题：
1. **共享专家（$N_s$）：** 一组专用的 $N_s$ 个专家（例如 $N_s = 1$ 或 $2$），**每个 *token* 都会以权重 $1.0$ 无条件执行它们**，绕过路由器。它们专门捕捉通用的跨领域表征。
2. **细粒度专家切分（$N_r$）：** 不再设置 8 个巨大的专家，而是将剩余的 *FFN* 中间宽度切分为 $N_r$ 个窄专家（例如 DeepSeek-V3 中 $N_r = 64$ 或 $256$，每个专家 $d_{\text{ffn}}^{\text{expert}} = 2048$，对比 Mixtral 的 $14336$），并激活其中 $K = 8$ 个。
   * 组合数量从 $\binom{8}{2} = 28$ 暴涨至 $\binom{256}{8} \approx 4.2 \times 10^{14}$，极大地提升了专业化分工能力。

$$y_{\text{MoE}}(x_t) = x_t + \sum_{s=1}^{N_s} \text{FFN}_s^{\text{shared}}(x_t) + \sum_{i \in \mathcal{T}_t} g_{t,i} \cdot \text{FFN}_i^{\text{routed}}(x_t)$$

```mermaid
flowchart TD
    In["Attention + RMSNorm 之后的隐藏状态 x_t"] --> Shared["共享专家 (N_s 始终激活, 绕过路由器)"]
    In --> Router["路由器线性投影: h = x_t * W_g"]
    Router --> Gate["门控: Sigmoid/Softmax + 偏置 + Top-K 选择"]
    Gate -->|"分发 token 至 K 个激活专家"| Exp0["专家 0 (对 x_t 未激活)"]
    Gate -->|"权重 g_1"| Exp1["专家 1 (已选中)"]
    Gate -->|"权重 g_k"| ExpK["专家 i (已选中)"]
    Gate --> ExpN["专家 E-1 (未激活)"]
    Shared --> Sum["残差求和: x_t + y_shared + Sum(g_i * y_i)"]
    Exp1 --> Sum
    ExpK --> Sum
    Exp0 -.->|"跳过"| Sum
    ExpN -.->|"跳过"| Sum
```

---

## 4. 专家容量、*Token* 丢弃与 *Grouped GEMM* 执行

由于 GPU 在规整张量形状上效率最高，早期的 *MoE* 框架（GShard、Switch Transformer）为包含 $T$ 个 *tokens* 的 *batch* 规定了每专家固定容量 **Expert Capacity（$C$）**缓冲区：

$$C = \left\lceil \frac{T \cdot K}{E} \cdot \text{CF} \right\rceil$$

其中 $\text{CF} \ge 1.0$ 为**容量因子（*Capacity Factor*）**（通常为 $1.0\text{--}1.5$）。
* **缓冲区分配：** 每个专家获得形状为 `[C, d_model]` 的静态输入张量，从而允许跨越全部 `E` 个专家执行单次统一的批处理矩阵乘（`torch.bmm`）：`[E, C, d_model] @ [E, d_model, d_ffn]`。
* ***Token* 丢弃：** 如果超过 $C$ 个 *tokens* 路由到了某个热门（“*hot*”）专家，超出容量 $C$ 的多余 *tokens* 就会被**丢弃**——完全跳过专家 *FFN*，仅通过残差连接向后传播（$x_t + 0$）。反之，负载不足的专家则会在零填充槽位上白白浪费算力与 *HBM* 带宽。
* **无丢弃 *MoE* 推理（*MegaBlocks* / *Grouped GEMM*）：** 现代推理引擎（vLLM、SGLang、TensorRT-LLM）在 *serving* 期间完全避免丢弃 *tokens*（$\text{CF} = \infty$）。引擎既不将每个专家填充到固定长度 $C$，也不用缓慢的 Python `for` 循环发射 $E$ 次独立 *kernel*，而是在内存中对 *tokens* 进行排序/重排，使分配给同一专家的 *tokens* 紧挨在一起，然后发射单次 ***Grouped GEMM*** *kernel*。这在单次 GPU 发射中跨越所有激活专家执行变长 $M_i$ 矩阵乘（$M_i \times K \times N$），既无零填充也不丢弃任何 *token*。

---

## 5. *Decode* 期间的 *HBM* 权重读取瓶颈

一个普遍的误解是：拥有 $37\text{B}$ 激活参数的 *MoE* 模型在 *Decode* 期间跑得和 $37\text{B}$ 稠密模型一样快。现实恰恰相反：**在中小 *batch size* 下，*MoE* 会因 *HBM* 权重读取带宽而丧失其激活参数带来的加速。**

原因很简单：在稠密模型中，包含 $B$ 个请求的 *batch* 里的每一个 *token* 使用的是**同一份**权重，因此 GPU 只需从 *HBM* 读取一次这些权重并复用 $B$ 次。而在 *MoE* 模型中，*batch* 中的不同请求会路由到**不同的**专家——因此尽管每个单独的 *token* 只触碰 $K$ 个专家，整个 *batch* 所需专家的*并集*却迅速逼近全部 $E$ 个专家，迫使 GPU 从 *HBM* 流式读取几乎全部 $P_{\text{total}}$ 权重，而每个专家却只分到区区几个 *tokens*。

### 5.1 数学证明：期望激活专家数 vs. *Batch Size* $B$

在 *Decode* 期间，包含 $B$ 个独立请求的 *batch* 每步提供 $M = B$ 个 *tokens*（每个序列 1 个 *token*）。假设路由器将 *tokens* 近似均匀地分布到 $E$ 个专家，且每个 *token* 选中 $K$ 个不同的专家。任意**单个**专家 $i$ **没有**被给定 *token* 选中的概率是 $1 - \frac{K}{E}$。跨越 $B$ 个独立 *tokens*，专家 $i$ 被 *batch* 中**至少一个** *token* 选中的概率为：

$$P(\text{expert } i \text{ hit}) = 1 - \left(1 - \frac{K}{E}\right)^B$$

由期望的线性性质，单步 *Decode* 中必须从 *HBM* 加载并执行的期望不同专家数为：

$$\mathbb{E}[E_{\text{active}}(B)] = E \cdot \left[1 - \left(1 - \frac{K}{E}\right)^B\right]$$

与此同时，**每个激活专家**平均处理的 *token* 数仅仅只有：

$$\bar{M}_{\text{expert}}(B) = \frac{B \cdot K}{\mathbb{E}[E_{\text{active}}(B)]} \xrightarrow{\text{大 } B} \frac{B \cdot K}{E}$$

### 5.2 具体数值塌缩：Mixtral 8x7B vs. DeepSeek-V3

在一张 H100（BF16 脊点 $I^* = 295.3\text{ FLOPs/B}$，或 FP8 $I^* = 591\text{ FLOPs/B}$）上评估两款模型：

| *Batch Size* $B$ | Mixtral 8x7B（$E=8, K=2$）：$\mathbb{E}[E_{\text{active}}]$ | Mixtral：平均 *Tokens* / 专家 | DeepSeek-V3（$E=256, K=8$）：$\mathbb{E}[E_{\text{active}}]$ | DeepSeek-V3：平均 *Tokens* / 专家 | 算术强度区间 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$B = 1$** | $2.0$（$25\%$） | $1.00$ | $8.0$（$3.1\%$） | $1.00$ | **极度 *GEMV***（$I \approx 1$ FLOP/B） |
| **$B = 4$** | $5.47$（$68.4\%$） | $1.46$ | $30.5$（$11.9\%$） | $1.05$ | ***GEMV***（$I \approx 1\text{--}1.5$ FLOP/B） |
| **$B = 16$** | $7.92$（$99.0\%$） | $4.04$ | $102.0$（$39.8\%$） | $1.25$ | ***Memory-Bound***（$I \approx 1.3\text{--}4$ FLOP/B） |
| **$B = 64$** | $8.00$（$100\%$） | $16.0$ | $222.5$（$86.9\%$） | $2.30$ | ***Memory-Bound***（$I \approx 2.3\text{--}16$ FLOP/B） |
| **$B = 256$** | $8.00$（$100\%$） | $64.0$ | $255.9$（$99.97\%$） | $8.00$ | **依然 *Memory-Bound*！**（$I \approx 8\text{--}63$ FLOP/B） |

仔细看 **$B = 64$** 时的 DeepSeek-V3（$671\text{B}$ 总参数 / $37\text{B}$ 激活）：
* 一款 **稠密 37B** 模型在 $B = 64$ 时仅从 *HBM* **读取一次 $37\text{B}$ 权重**（$M = 64 \implies I_{\text{BF16}} \approx 62\text{ FLOPs/B}$）。
* **DeepSeek-V3** 在 $B = 64$ 时每层会命中 **$256$ 个专家中的 $222.5$ 个**，迫使 GPU 集群在每一步 *decode* 都从 *HBM* 流式读取 **$\sim 585\text{B}$ 参数**——**是 37B 稠密模型 *HBM* 权重流量的 15.8 倍**——而每个专家仅仅执行一次平均**只有 $2.3$ 个 *tokens*** 的超瘦长 *GEMM*（$I_{\text{BF16}} \approx 2.3\text{ FLOPs/B}$）！

为了把 DeepSeek-V3（$E=256, K=8$）上的每个路由专家推到 H100 BF16 的脊点（每个专家 $M^*_{\text{expert}} \approx 326$ 个 *tokens*），总的 *decode batch size* 必须达到：

$$B^*_{\text{MoE}} \approx \frac{E}{K} \cdot M^* = \frac{256}{8} \times 326 = \mathbf{10{,}432\text{ 个并发 tokens}}$$

即便在 $B = 1$（单用户 *decode*）时，虽然 *MoE* 只读取 $P_{\text{active}}$（$37\text{B}$）而非 $P_{\text{total}}$（$671\text{B}$），***Prefill* 与 *Decode* 依然剧烈分化**：

```mermaid
sequenceDiagram
    participant Batch as "输入 Token Batch"
    participant Router as "Top-K 路由器"
    participant HBM as "HBM3 专家权重"
    participant TC as "Tensor Cores"

    Note over Batch,TC: PREFILL (M = 4096 tokens, E = 256, K = 8 -> ~128 tokens/专家)
    Batch->>Router: 为 4096 个 tokens 计算 logits
    Router-->>Batch: 按专家 ID 分组 tokens (M_i ~ 128)
    HBM->>TC: 每组流式读取一次专家权重
    TC->>TC: 稠密 Grouped GEMM (M_i = 128, 高复用率)

    Note over Batch,TC: DECODE (M = 64 tokens, E = 256, K = 8 -> ~2.3 tokens/专家)
    Batch->>Router: 为 64 个 tokens 计算 logits
    Router-->>Batch: 256 个专家中有 222 个各自收到 1 到 3 个 tokens
    HBM->>TC: 从 HBM 流式读取全部 671B 专家权重的 87%
    TC->>TC: 瘦长 GEMV (M_i ~ 2.3, 停顿于 HBM 带宽)
```

### 对 *MoE Serving* 的工程推论
1. **通过数据并行注意力 + 专家并行（*EP*）放大 *Batch-Size*：** 由于单张 GPU *rank* 既装不下 671B 权重也装不下 10,432 个 *KV caches*，前沿 *MoE* 模型跨例如 32–64 张 GPU 运行**数据并行注意力**（每张卡持有一个较小的本地 *decode batch* $B_{\text{local}}$），并通过 ***All-to-All* 分发**将全部 *tokens* 送入共享的**专家并行（*Expert Parallel*）**池，使得 $B_{\text{global}} = 64 \times B_{\text{local}}$ 为每个专家汇聚足够多的 *tokens*，从而摊销 *HBM* 权重读取。
2. **权重量化（*FP8* / *FP4*）对 *MoE Decode* 具有双倍价值：** 将专家权重从 BF16 减半至 FP8 或 FP4，直接按比例将 *HBM* 权主流式读取墙砍半，直接降低 *ITL*。
3. ***Prefill/Decode* 分离：** 将 *Prefill*（$M_{\text{expert}} \gg 100$）与 *Decode* 隔离开，既能防止大 *Prefill batches* 阻塞延迟敏感的 *Decode* 步，又允许 *Decode* 资源池独立地扩展批大小与 *EP*。

---

**页面导航：** [← 03. 注意力显存与长上下文](./03-attention-memory-and-long-contexts.md) | [关卡 3 概览](./README.md) | [下一篇：05. 效率指标：MFU 与 MBU →](./05-efficiency-metrics-mfu-and-mbu.md)
