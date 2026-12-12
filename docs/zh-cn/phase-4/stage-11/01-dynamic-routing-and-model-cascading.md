# 01 — 动态路由与 *Model Cascading*

[← 关卡 11 概览](./README.md) | [下一篇：02 — *Semantic Caching* →](./02-semantic-caching.md)

---

多层级推理集群会将简单请求路由至小型低成本模型，同时将大型前沿模型保留给复杂推理任务。本文讲解构建生产级 *AI gateways* 所需的硬件经济学、前置路由分类器、生成后验证级联以及评估指标。

## 核心概念与基础术语

* ***LLM*（大语言模型）与 *Token*：** 经训练用于理解和生成文本或代码的神经网络。文本会被切分为 ***tokens***——大约 3–4 个字符（约 0.75 个英文单词）的子词单元，作为模型输入与输出的原子单位。
* ***Prefill* 与自回归 *Decode*：** LLM 推理分为两个阶段。***Prefill*** 并行处理全部输入 *prompt tokens* 以构建初始内部表征。**自回归 *Decode*（*Autoregressive Decode*）**随后在顺序循环中每次生成一个输出 *token*，并将每个新产生的 *token* 反馈作为下一步的输入。
* ***HBM*（高带宽显存）与 *SRAM*（静态随机存取存储器）：** ***HBM*** 是 GPU 封装上用于存放模型权重与对话状态的大容量堆叠显存；***SRAM*** 是 GPU 计算核心内部执行活跃算术运算的极小、超高速片上内存。
* ***FLOP*、*GEMV* 与算术强度（*Arithmetic Intensity*）：** 一个 ***FLOP*** 指一次浮点算术运算。***GEMV*（通用矩阵-向量乘法）**在 *decode* 期间将一个大权重矩阵乘以单个 *token* 向量。**算术强度**指每从显存读取一字节所执行的数学运算次数（$\text{FLOP/byte}$）；低算术强度使得单请求 *decode* 成为 ***memory-bandwidth-bound***（受限于 *HBM* 传输速度而非算力速度）。
* ***KV Cache*（*Key-Value Cache*）：** 存储先前已处理 *tokens* 的中间注意力向量（Keys 与 Values），使引擎无需在每个 *decode* 步重新计算它们。
* **精度（*Precision*）与量化（*FP8*、*INT4*）：** **精度**指用于存储数值的位宽。**量化**将权重从 16 位/32 位格式压缩为 ***FP8***（8 位浮点）或 ***INT4***（4 位整数），以缩减 *HBM* 占用与显存流量。
* ***Tensor Parallelism*（*TP*）与 *NVLink*：** ***Tensor Parallelism*** 将单个模型层切分到通过 ***NVLink***（高速 GPU 直连总线）互联的多颗 GPU 上（例如 `TP=8`），共同计算每个 *token*。
* ***TTFT* 与 *E2E* 延迟：** ***TTFT*（*Time to First Token*）**是从请求到达至发出第一个输出 *token* 的等待时间。***E2E*（端到端）延迟**是从请求到达至最后一个输出 *token* 完成的总耗时。
* ***AI Gateway*：** 位于客户端应用与 LLM 后端之间的集中式代理，负责路由、缓存、*rate limiting*、*failover* 与遥测。
* **动态路由（*Dynamic Routing*）vs. *Model Cascading*：** **动态路由**在调用任何 LLM *之前*检查 *prompt*，并一次性将其分发至预期能够胜任的最小模型层级。***Model Cascading*** 则乐观地先运行一个小型快速模型，用验证器检查其输出，仅当验证失败时才**升级（*escalate*）**至前沿大模型。
* ***AST*（抽象语法树）与圈复杂度（*Cyclomatic Complexity*）：** ***AST*** 是由解析器（如 `tree-sitter`）生成的源代码句法结构树。**圈复杂度**统计代码中独立分支路径（`if`、`match`、`try`）的数量。
* ***RoPE* 与注意力稀释（*Attention Dilution*）：** ***RoPE*（旋转位置编码）**通过旋转注意力向量来编码 *token* 位置，若外推超过训练上下文长度则可能退化。**注意力稀释**指关键约束被淹没在极长 *prompt* 内部的现象。
* ***Logits*、*Softmax* 与对数概率（`logprobs`）：** ***Logits*** 是模型最后一层输出的未经归一化的原始分数。***Softmax*** 将 *logits* 转换为和为 $1$ 的概率分布。**对数概率**（$\log P$）在对数尺度上表达 *token* 的置信度。
* **困惑度（*Perplexity / PPL*）与香农熵（*Shannon Entropy*，$H$）：** **困惑度**衡量参考语言模型对某段 *prompt* 的“惊讶”程度（高 *PPL* 意味着生僻术语或异常句法）。**香农熵**以比特为单位衡量下一个可能 *token* 上的不确定性；高熵表明模型在如何起笔作答上存在较高的**认知不确定性（*epistemic uncertainty*）**。
* **双向编码器分类器（*DeBERTa*、*ModernBERT*）：** 与自回归 LLM 不同，双向编码器一次性读取整段 *prompt* 进行分类。***DeBERTa*** 使用解耦的内容-位置注意力，而 ***ModernBERT*** 结合 ***RoPE***、***FlashAttention***（内存高效的精确注意力）与**序列去填充（*sequence unpadding*）**（打包变长 *prompts* 而不浪费 `[PAD]` 计算），从而在毫秒级支持 8,192 *token* 上下文。
* ***ONNX Runtime*、*AVX-512 VNNI* 与 *TensorRT*：** ***ONNX Runtime*** 是运行导出为 ONNX 格式模型的跨平台推理引擎，在 CPU 上通过用于 *INT8* 数学运算的 ***AVX-512 VNNI*** 向量指令加速。***TensorRT*** 则是 NVIDIA 的高吞吐 GPU 推理编译器与运行时。
* **温度缩放（*Temperature Scaling*）：** 一种校准步骤，在送入 *softmax*/*sigmoid* 前将原始分类器 *logits* 除以调优后的标量 $T$，使预测概率与实际经验通过率相匹配。
* ***RouteLLM*、矩阵分解（*MF*）、*Bradley-Terry*、*SW Ranking* 与 *LoRA*：** ***RouteLLM*** 在成对人类偏好数据（如 Chatbot Arena / LMSYS-1M）上训练路由器。**矩阵分解（*MF*）**将每个模型表示为潜向量，并将 *prompt embeddings* 投影到同一空间以计算 ***Bradley-Terry*** 一对一胜率。**相似性加权（*SW*）排序**在历史 *prompts* 上使用 $k$-近邻余弦相似度，而 ***LoRA*（低秩自适应）**则能高效微调小型因果 LLM 路由器。
* **验证器信号（符号验证、自洽性、*PRM*）：** **符号验证器**运行确定性检查（JSON Schema、Pydantic、SQL `EXPLAIN`、Python *AST*/单元测试）。**自洽性（*Self-consistency*）**采样 $K$ 个答案并检查多数一致率。**奖励模型 / 过程奖励模型（*PRM*）**是经过训练的神经网络评分器，用于评估 `(prompt, draft_response)` 的质量。
* ***SSE*（*Server-Sent Events*）与 `RST_STREAM`：** ***SSE*** 是一种 HTTP 流式格式，将生成的 *tokens* 作为 `data:` 事件增量推送。**`RST_STREAM`** 是一个 HTTP/2 帧，用于立即取消正在进行中的后端流。
* **质量–成本 *Pareto* 前沿、*CPT*、*PGR* 与 *APGR*：** ***Pareto* 前沿**刻画了在不增加成本的情况下无法提升质量的最优权衡边界。***CPT*（*Cost-Performance Threshold*）**是达到目标质量（如前沿模型 90% 水平）所需的最低成本/前沿模型调用比例。***PGR*（*Performance Gap Recovered*）**衡量路由器在弱模型与强模型之间追回了多少质量差距，而 ***APGR*（*Average Performance Gain Ratio*）**则汇总了 *PGR* 曲线相对于随机路由的归一化面积。
* **分布偏移（*Distribution Shift*）与影子流量（*Shadow Traffic*）：** 当线上流量偏离分类器训练数据时即发生**分布偏移**。**影子流量**异步将一小部分线上请求镜像至前沿模型（或离线裁判），在不增加用户延迟的前提下监测质量漂移。

---

## 1. 多模型路由的第一性原理经济学与物理学

在生产级 LLM 集群中，*prompt* 难度呈重尾分布：**60%–80%** 的入站请求（分类、抽取、摘要、样板代码补全、简单 FAQ 检索）并不需要前沿大模型的推理能力，但将全部流量都路由至前沿端点会同时浪费金钱与芯片带宽。

根据第 3 关可知，自回归 ***decode*** 是 ***memory-bandwidth-bound*** 的（`GEMV`，每条 *batch* 项的算术强度 $\approx 1\text{–}2\text{ FLOP/byte}$）。每生成一个 *token* 都需要将几乎所有激活模型权重从 *HBM* 流式读取到 *SRAM*：

$$t_{\text{decode\_step}} \approx \frac{\text{Bytes}_{\text{active\_weights}} + \text{Bytes}_{\text{KV\_cache}}}{\text{BW}_{\text{HBM\_effective}}}$$

考察两个层级在 *batch size* $B=1$ 下的具体物理差距：

| 层级 | 模型示例 | 精度 | 每 *Token* 读取激活权重 | 每 *Token* 计算量（*Decode*） | 硬件占用 | 相对成本 / 1M *Tokens* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **小型本地层级** | Llama-3.1-8B | *INT4* / *FP8* | $\sim 4.5\text{ GB}$（*INT4*）/ $8.5\text{ GB}$（*FP8*） | $1.6 \times 10^{10}$ *FLOPs* | $1\times$ L4 / L40S / 消费级 GPU | **$\$0.03\text{–}\$0.08$** ($1\times$) |
| **前沿稠密层级** | Llama-3.1-405B | *FP8* | $\sim 405\text{ GB}$ | $8.1 \times 10^{11}$ *FLOPs* | $8\times$ H100 (*TP*=8, *NVLink*) | **$\$1.50\text{–}\$5.00$** ($50\times\text{–}100\times$) |

即便配合 *Tensor Parallelism*（$TP=8$）与高带宽 *HBM3e*（每颗 H200 为 $4.8\text{ TB/s}$），服务 405B 层级每 *token* 消耗的 ***HBM* 搬运字节数与 GPU 秒数仍比 8B 量化模型高出 $50\times\text{–}90\times$**。因此，**动态路由**与 ***Model Cascading*** 的核心目标，就是通过将每个查询的本质难度匹配至能够满足准确率阈值的最小模型，来最大化每美元的质量调整后吞吐量。

---

## 2. 前置动态路由 vs. 投机式 *Model Cascading*

多层级分发存在两种截然不同的架构范式。用 PyTorch 的术语来类比，前置路由器就像一个在决定调用哪个模型 *checkpoint* 前先跑一个极小的 20M 参数 CPU 分类器的快速 `if/else` 门控；而投机式级联则先运行 8B 小模型，检查其输出的 `logprobs` 或奖励验证器后，再决定是否丢弃草稿并转而调用 405B 模型：

1. **前置动态路由（推理前分类）：** 在调用任何 LLM *之前*，使用低成本启发式规则、熵估计器或已训练分类器（$<5\text{ ms}$）检查 *prompt*，并一次性分发至小模型 $M_s$ 或前沿模型 $M_f$。
2. **投机式 *Model Cascading*（推理后验证）：** 乐观地先将 *prompt* 发送至便宜/快速的模型 $M_s$，在 $M_s$ 的输出上评估置信度或验证器信号，仅当 $M_s$ 表现出低置信度或未通过验证时才**升级**至 $M_f$。

```mermaid
flowchart TD
    Req["入站 Prompt P"] --> Mode{"Gateway 策略"}

    Mode -->|"前置路由器"| Cls["轻量级分类器 / 熵 / AST (<5 ms)"]
    Cls -->|"难度分数 < Tau"| SmallR["小型 8B 模型 (快速 / 便宜)"]
    Cls -->|"难度分数 >= Tau"| FrontierR["前沿模型 (405B / 推理)"]
    SmallR --> OutR["返回流式响应"]
    FrontierR --> OutR

    Mode -->|"投机式级联"| SmallC["1. 先运行小型 8B 模型"]
    SmallC --> Ver{"2. 输出验证器 (Logprobs / Reward / Schema)"}
    Ver -->|"高置信度 / 校验通过"| OutC["返回小模型响应"]
    Ver -->|"低置信度 / 校验失败"| Esc["3. 丢弃草稿并升级至前沿模型"]
    Esc --> OutC
```

### 成本与延迟解析对比

令 $c_s, c_f$ 分别表示小模型与前沿模型的单次请求成本（$c_f \gg c_s$），$T_s, T_f$ 表示它们的端到端延迟，$c_{\text{cls}}, T_{\text{cls}}$ 表示前置分类器的成本与延迟（$c_{\text{cls}} \approx 0$，$T_{\text{cls}} \approx 2\text{–}8\text{ ms}$）。

* **前置路由器：** 设路由至 $M_f$ 的请求比例为 $r_f$：
  $$E[C]_{\text{router}} = c_{\text{cls}} + (1 - r_f)\,c_s + r_f\,c_f$$
  $$E[T]_{\text{router}} = T_{\text{cls}} + (1 - r_f)\,T_s + r_f\,T_f$$
  零浪费 LLM 调用：一次请求绝不会同时支付 $M_s$ 与 $M_f$。客户端流式输出可在 $T_{\text{cls}} + \text{TTFT}_s$ 或 $T_{\text{cls}} + \text{TTFT}_f$ 后立即开始。

* **投机式级联：** 设升级率（被验证器拒绝的请求比例）为 $r_{\text{esc}}$，验证器开销为 $c_{\text{ver}}, T_{\text{ver}}$：
  $$E[C]_{\text{cascade}} = c_s + c_{\text{ver}} + r_{\text{esc}}\,c_f$$
  $$E[T]_{\text{cascade}} = T_s + T_{\text{ver}} + r_{\text{esc}}\,T_f$$
  注意被升级查询上的**双重执行惩罚**：一次升级请求需要支付 **$c_s + c_f$** 的成本与 **$T_s + T_f$** 的延迟。此外，除非验证器仅作用于极短前缀，否则**级联会破坏即时 *token* 流式传输**（必须先缓冲小模型的完整响应才能向用户释放 *tokens*）。

---

## 3. *Prompt* 复杂度分类技术

前置路由器必须在严格延迟预算（$<5\text{–}10\text{ ms}$）内*仅凭 prompt* $p$ 预测 $M_s$ 能否匹敌 $M_f$ 的质量。生产级 *gateways* 按从最快到语义保真度最高的顺序叠加四层互补机制。

### 3.1 结构与 *AST* 启发式规则（亚毫秒级预过滤器）

用 Rust 或 C++ 编写的确定性解析器可在 $50\text{–}500\text{ }\mu\text{s}$ 内运行，在触及神经编码器之前就隔离出明显的结构性复杂度：
* **上下文与约束密度：** 超过长度阈值的 *prompts*（例如用于多文档大海捞针综合的 $L_{\text{in}} > 16\text{k}$ *tokens*）或包含 $>3$ 个嵌套工具/函数 JSON schemas 的请求，由于注意力稀释与 *RoPE* 外推敏感性，在重度量化的 8B 模型上经常严重退化。
* **代码 *AST* 与圈复杂度：** 使用 `tree-sitter` 解析围栏代码块，统计 *AST* 节点深度、分支（`if`/`match`/`try`）、并发原语或跨文件 diff。5 行的 docstring 请求交给 8B；包含 4 个 CTE 和窗口函数的 SQL 或 300 行 Rust 生命周期报错则升级至前沿模型。
* **领域与安全触发器：** 正则/关键词匹配形式化数学证明、医疗/法律合规指令，或显式的多步约束关键词（`"prove"`、`"step-by-step"`、`"strictly conform to"`）。

### 3.2 *Token* 级熵与困惑度评分

信息论评分衡量一段 *prompt* 在微型参考语言模型（例如 125M–1B 因果 LM，甚至小模型自身的 *prefill* 步）下的**可预测性**或**分布内程度**：

1. ***Prompt* 困惑度（$\text{PPL}$）：** 给定微型评分 LM $\theta$（例如在 $<3\text{ ms}$ 内完成 *prefill* 的 Qwen2.5-0.5B 或 GPT-2 small），计算 $N$ 个 *prompt tokens* 上的负对数似然：
   $$\text{PPL}(p) = \exp\left( -\frac{1}{N} \sum_{t=1}^{N} \log P_\theta(x_t \mid x_{<t}) \right)$$
   高困惑度指示罕见领域术语、混淆句法、对抗性措辞或小模型缺乏参数化知识的非常规逻辑。
2. **下一个 *Token* 香农熵（$H$）：** 在最后一个 *prompt* 位置（或对前 $k$ 个探测 *tokens* 取平均），计算 *softmax* 词表分布 $\mathcal{V}$ 的香农熵：
   $$H(x_{N+1} \mid p) = -\sum_{v \in \mathcal{V}} P_\theta(v \mid p)\,\log_2 P_\theta(v \mid p)$$
   当 $P_\theta$ 在众多候选续写上趋于平坦时（高熵，如 $H > 4.5\text{ bits}$），表明模型在如何开始作答上存在高度的**认知不确定性**。

> **失效模式 —— 原始字符/字节熵 vs. 语义难度：** 切勿将原始字符串的香农熵与推理难度混为一谈。一个 base64 编码字符串或 UUID（`"9f8a1c4e-..."`）拥有接近极限的字符熵（$\sim 5.8\text{ bits/char}$），但需要零推理；相反，一个带有陷阱的逻辑谜题（`"A bat and a ball cost $1.10..."`）词汇极其简单、*token* 困惑度极低，却能轻易难倒小模型。因此，LM 困惑度/熵必须与语义编码器搭配使用。

### 3.3 已训练轻量级编码器分类器（BERT / ModernBERT / DeBERTa）

生产级 *AI gateways* 的主力是经过微调的双向编码器，用于预测 $P(M_{\text{small}} \text{ succeeds} \mid p)$ 或多类别层级标签（`tier_0_8b`、`tier_1_70b`、`tier_2_frontier`）。

* **模型选择与架构机制：**
  * **DeBERTa-v3-small / base（44M–86M 参数）：** 采用解耦的内容-位置注意力，在不超过 512 *tokens* 的微妙推理线索上具有极高准确率。
  * **ModernBERT-base / large（149M–395M 参数）：** 用 ***RoPE*** 取代绝对位置编码，采用交替局部/全局注意力、***FlashAttention*** 以及序列 ***unpadding***（将变长 *prompts* 拼接进单个 1D *batch*，不浪费 `[PAD]` *token* 计算，类似于不规则张量 ragged tensors），在个位数毫秒内原生支持 **8,192-*token* 上下文**。
* **部署延迟优化：** 导出为 ***INT8 ONNX Runtime***（带 *AVX-512 VNNI* 的 CPU）或 ***FP16 TensorRT***（混布在轻量级 T4/L4 或 *sidecar* GPU 上），可在 **$2\text{–}6\text{ ms}$** 内完成 512 *token* 的前向传播。
* **概率校准：** 原始分类器 *logits* 未经校准。*Gateways* 在留出验证集上拟合**温度缩放（*Temperature Scaling*）**（$p = \sigma(z / T)$），使得设定路由阈值 $\tau = 0.85$ 能够可靠保证小模型达到 $\ge 85\%$ 的预期通过率。

```python
# 概念示例：带温度校准的 INT8 ONNX 路由分类器
import numpy as np
import onnxruntime as ort

class ComplexityRouter:
    def __init__(self, onnx_path: str, tokenizer, temperature: float = 1.35, threshold: float = 0.62):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.threshold = threshold  # 在成本-质量 Pareto 曲线上调优得出

    def route(self, prompt: str) -> tuple[str, float]:
        enc = self.tokenizer(prompt, truncation=True, max_length=2048, return_tensors="np")
        # Logits 形状: [1, 2] -> [logit_small_ok, logit_needs_frontier]
        logits = self.session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0][0]
        scaled = logits / self.temperature
        exp_s = np.exp(scaled - np.max(scaled))
        prob_frontier = float(exp_s[1] / np.sum(exp_s))
        tier = "frontier-405b" if prob_frontier >= self.threshold else "local-8b-fp8"
        return tier, prob_frontier
```

### 3.4 *RouteLLM*：矩阵分解与基于偏好的路由

传统二元分类器假定固定的 `(small_model, large_model)` 组合，每当有新模型发布就必须重新标注。***RouteLLM***（Ong et al., 2024）将路由建模为**潜在偏好预测（*latent preference prediction*）**，直接在成对人类评估数据集（如 Chatbot Arena / LMSYS-1M）上训练。

给定 *prompt* $p$、强模型 $M_s$（如 GPT-4 / 405B）与弱模型 $M_w$（如 Llama-3-8B），路由器建模 ***Bradley-Terry* 胜率** $P(\text{win}_{M_s \succ M_w} \mid p)$：

1. **矩阵分解（*MF*）路由器：**
   每个模型 $m$ 由一个低秩潜能力向量 $v_m \in \mathbb{R}^{d_m}$ 表示，而 *prompt embedding* $e_p = \text{Embed}(p) \in \mathbb{R}^{d_p}$ 通过学得的线性映射 $W_p e_p + b_p$ 投影至同一潜空间：
   $$\delta(m, p) = v_m^\top \tanh(W_p e_p + b_p)$$
   强模型与弱模型之间的成对偏好概率为：
   $$P(\text{win}_{M_s \succ M_w} \mid p) = \sigma\big(\delta(M_s, p) - \delta(M_w, p)\big) = \frac{1}{1 + \exp\big(-(\delta(M_s, p) - \delta(M_w, p))\big)}$$
   **关键系统优势：** 由于每个模型仅由单个向量 $v_m$ 参数化，向模型池添加新发布的模型只需学习其 $d_m$ 维向量（几百组偏好对），而无需重新训练深度分类器。此外，在 $P(\text{win}_{M_s \succ M_w} \mid p) > \alpha$ 上调整单个标量阈值 $\alpha \in [0, 1]$，即可在不重训的情况下动态调节前沿模型的准确流量比例（$0\% \to 100\%$）。

2. **相似性加权（*SW*）排序：**
   一种非参数 k-NN 替代方案，计算 $e_p$ 与历史 Arena *prompts* $e_i$ 之间的余弦相似度，并以 $\exp(-\beta (1 - \cos(e_p, e_i)))$ 对历史成对胜负结果加权，从而即时拟合局部 *Bradley-Terry* 分数。

3. **因果 LLM 路由器：**
   微调一个小型指令模型（如 Llama-3-8B *LoRA*）在路由前先输出难度 *token*（`1`–`5`）；在微妙的指令遵循陷阱上准确率更高，但路由延迟成本（$\sim 15\text{–}30\text{ ms}$）高于 *MF*（$\sim 3\text{–}5\text{ ms}$）。

---

## 4. *Model Cascading* 机制与验证器信号

当错误代价高昂或 *prompts* 难以*事先*分类时（例如多跳 QA、代码生成、工具调用），***Model Cascading*** 将决策从*前置 prompt 预测*转移至*生成后验证*。

### 4.1 验证器信号分类

| 验证器类型 | 机制 | 延迟开销 | 最适用工作负载 | 失效模式 |
| :--- | :--- | :--- | :--- | :--- |
| ***Token* 概率 / 熵** | 若平均对数概率 $< \tau_1$、最小 $k\%$ *token* 对数概率 $< \tau_2$ 或归一化序列熵 $> \tau_3$ 则拒绝。 | $\sim 0\text{ ms}$（由 *serving engine* 内联输出） | 通用 QA、事实回忆、翻译 | **过度自信的幻觉：** 量化 8B 模型经常以 $p > 0.95$ 输出错误事实。 |
| **确定性 / 符号验证器** | JSON Schema / Pydantic 解析器、SQL `EXPLAIN` 语法检查、Python *AST*/单元测试运行器或正则不变量。 | $0.5\text{–}20\text{ ms}$ | 结构化抽取、SQL/代码生成、智能体工具调用 | 无法捕获语法合法但语义错误的逻辑。 |
| **自洽性（一致性投票）** | 在 $T=0.7$ 下从 $M_s$ 采样 $K$ 个输出；若多数一致率 $< K/2 + 1$ 则升级。 | 若批处理（$K=3\text{–}5$）则额外挂钟时间 $\sim 0\text{ ms}$，但消耗 $K\times$ *tokens* | 数学、推理、分类 | $K\times$ 小模型算力成本；一致错误的答案仍会放行。 |
| **已训练标量验证器 / *PRM*** | 轻量级奖励模型或过程奖励模型联合对 `(prompt, draft_response)` 打分。 | $8\text{–}25\text{ ms}$ | 开放式指令遵循、*RAG* 忠实度 | 会为*每一次*未升级请求增加尾部延迟。 |

### 4.2 级联中的流式传输张力

在交互式对话应用中，用户期望 **$\text{TTFT} < 500\text{ ms}$**。如果朴素级联等待 $M_s$ 生成完 400 个 *tokens* 后才运行验证器，即便在未升级路径上也会彻底毁掉 *TTFT*（$T_s \approx 2\text{–}4\text{ s}$！）。生产级 *gateways* 通过三种模式解决这一矛盾：
1. **非流式 / 批处理后台流水线：** 异步智能体、ETL 抽取、评测与分类作业没有 *TTFT* 约束——完整响应验证最为理想。
2. **前缀窗口验证（早退级联）：** 仅缓冲前 $W$ 个 *tokens*（例如 $W=16\text{–}32$ *tokens*，在 8B 上约 $\sim 150\text{ ms}$），检查开篇推理步骤的平均熵/*logprobs*，然后要么刷新缓冲区继续流式输出 $M_s$ 剩余部分，要么立即中止 $M_s$（`RST_STREAM` / 请求取消）并升级至 $M_f$。
3. **路由器 + 级联混合：** 使用前置分类器分流明显的 `easy`（跳过验证器，立即流式输出）与明显的 `hard`（直达前沿模型）区间，仅对不确定的中间地带（如分类器概率 $0.40 \le p \le 0.65$）应用完整响应级联。

### 4.3 端到端执行时序（前置分类 + 置信度升级）

```mermaid
sequenceDiagram
    participant Client as "客户端应用"
    participant GW as "AI Gateway"
    participant Cls as "ModernBERT 分类器"
    participant Small as "8B 量化副本"
    participant Big as "前沿 405B 副本"

    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>Cls: "分类 prompt (超时 10ms)"
    Cls-->>GW: "p_frontier=0.48 (边界区间, 4.2 ms)"

    GW->>Small: "分发 prompt (logprobs=true)"
    Note over GW,Small: "缓冲初始窗口或完整草稿以供验证"
    Small-->>GW: "草稿 tokens + token logprobs (320 ms)"

    alt "高置信度 (min_k_logprob >= -1.2 且 schema 合法)"
        GW-->>Client: "流式返回小模型 SSE 响应"
        Note over Client,GW: "成本 = 1x 小模型, 延迟 = 325 ms"
    else "低置信度 (熵飙升或验证器失败)"
        GW->>Small: "若仍在流式生成则取消剩余部分"
        GW->>Big: "将原始 prompt 升级至前沿 405B"
        Big-->>GW: "流式返回前沿模型 SSE 分块"
        GW-->>Client: "转发前沿模型 SSE 响应"
        Note over Client,GW: "成本 = 小模型 + 前沿模型, 升级保住准确率"
    end
```

---

## 5. 延迟 vs. 成本 vs. 质量权衡分析

孤立地仅用准确率或仅用成本来评估路由器具有误导性。系统工程师使用标准化指标沿**质量–成本 *Pareto* 前沿**评估路由策略：

1. **成本-性能阈值（*CPT* / *CPT-90*）：** 达到前沿模型基准分数 **90%**（或 95%/99%）所需的最低平均推理成本（或前沿模型调用占比 $r_f$），例如 MT-Bench、MMLU-Pro、HumanEval 或生产环境裁判胜率。
2. **性能差距追回率（*PGR*）：** 相对于弱基线与强基线对质量进行归一化：
   $$\text{PGR}(r_f) = \frac{Q_{\text{router}}(r_f) - Q_{\text{weak}}}{Q_{\text{strong}} - Q_{\text{weak}}} \in [0, 1]$$
   随机路由器达成 $\text{PGR}(r_f) = r_f$（对角线）。经过良好校准的 ModernBERT 或 RouteLLM *MF* 路由器通常可在 $r_f = 0.25\text{–}0.35$ 时实现 **$\text{PGR} \ge 0.85\text{–}0.92$**，即在削减 **65%–75%** 前沿 GPU 消耗的同时追回约 90% 的前沿质量。
3. **平均性能增益比（*APGR*）：** 路由器 *PGR* 曲线与随机路由基线之间的面积，按理想上限（*oracle ceiling*）归一化。

### 示意 *Pareto* 权衡曲线（成本 vs. 质量追回率）

```mermaid
xychart-beta
    title "质量追回率 (PGR %) vs. 前沿模型流量占比 (%)"
    x-axis "路由至前沿模型的流量 (%)" [0, 10, 20, 30, 50, 70, 100]
    y-axis "追回的前沿质量 (%)" 0 --> 100
    line "随机路由器" [0, 10, 20, 30, 50, 70, 100]
    line "熵启发式" [0, 28, 48, 63, 81, 91, 100]
    line "已训练 ModernBERT / MF 路由器" [0, 46, 74, 88, 95, 98, 100]
```

### 生产路由中的常见运行失效模式

* **分布偏移与静默退化：** 如果分类器是在干净的 ChatGPT 风格查询上训练的，而生产流量偏移至嘈杂的 OCR 转录文本或多轮智能体工具输出，分类器校准就会崩溃——将困难的智能体状态路由至 8B。**缓解措施：** 持续采样 1%–2% 路由至 `small` 的流量作为**影子流量**发送给前沿模型（或离线 *LLM-as-a-judge*），以追踪实时 *PGR* 漂移。
* **系统 *Prompt* 稀释：** 许多应用会在前置拼接一段包含规则与 *few-shot* 示例的 4,000 *token* 系统 *prompt*。如果路由器对*整个*字符串做嵌入，所有查询在向量空间中看起来都会有 98% 相似！**缓解措施：** 剥离或单独哈希静态 `system` *prompt*，仅将动态 `user` 查询（外加压缩后的工具数量/上下文长度特征向量）送入语义路由分类器。
* **级联中的尾部延迟放大：** 在高负载下，若 8B 层级发生排队，级联会将 `queue_8B + decode_8B` 直接叠加到前沿层级的 *TTFT* 上，将 *P99 E2E* 延迟推高至超越客户端超时。**缓解措施：** 每当小模型层级的队列深度超过 *SLA* 阈值时，动态绕过级联并直连目标层级（或执行主动卸荷 *load shedding*）。

---

[← 关卡 11 概览](./README.md) | [下一篇：02 — *Semantic Caching* →](./02-semantic-caching.md)
