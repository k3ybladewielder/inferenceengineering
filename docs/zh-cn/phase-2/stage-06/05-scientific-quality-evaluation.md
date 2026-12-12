# 05 — 科学质量评估

[← 04 — 稀疏性与 *Pruning*](./04-sparsity-and-pruning.md) · [关卡 6 索引](./README.md)

---

一个经过压缩的语言模型依然可以写出流利的英文，却在数学计算、代码生成、工具调用或长上下文检索上静默失效。以科学方法评估压缩效果，要求针对未压缩基线同时测量细微的概率分布偏移与具体的任务准确率。

## 核心概念与基础术语

本文中使用的所有技术术语、评估指标、基准测试套件与模型机制均按依赖顺序定义如下：

1. **模型格式、架构与推理机制：**
   * **`FP16`、`BF16`、`FP32`、`FP8`、`FP4`、`INT4`、`W4A16`、`W8A8` 与 `2:4`：** 数值精度格式（16 位、8 位、4 位、32 位）、权重/激活位宽方案（*W4A16*、*W8A8*）以及 `2:4` 结构化稀疏（50% 符合硬件模式的零值）。
   * **KV Cache、`Q`/`K`/`V` 投影、`RoPE` 与 Attention Sink：** *KV Cache* 存储过去的 Key 与 Value 向量；`Q`/`K`/`V` 是 Query、Key 与 Value 线性投影；`RoPE`（旋转位置编码）通过向量旋转编码 *token* 位置；*attention sinks* 是吸引大量注意力质量的前导/锚点 *token*。
   * **`GPTQ`、`AWQ`、`SmoothQuant`、组大小（Group Size）、$\alpha$ 与 Hessian（$H$）：** 训练后校准算法、其超参数（组大小、平滑系数 $\alpha$）与校准统计量（$s_X, H$）。
   * **`SFT`、`RLHF`、`DPO` 与对话模板 *Tokens*（`<|start_header_id|>`、`<|eot_id|>`）：** 训练后对齐方法——监督微调（`SFT`）、基于人类反馈的强化学习（`RLHF`）与直接偏好优化（`DPO`）——它们依赖特殊的对话分隔 *token*。
   * **文法受限解码（`FSM` / `XGrammar`）：** 有限状态机（`FSM`）解码引擎（如 `XGrammar`），在每一步屏蔽非法 *token* 使输出严格匹配 JSON 或 API *schema*。
   * **Speculative Decoding：** 一种加速技术，由小草稿模型提议多个 *token*，再由较大的目标模型并行验证。
   * **Pareto 基准测试（`TTFT`、`ITL`）：** 描绘模型质量与 *serving* 速度之间权衡前沿的测试——特别是首字延迟（*TTFT*）与 *token* 间延迟（*ITL*）。

2. **概率、损失与分布指标：**
   * **Logits、`softmax`、`argmax`、`temperature`、`top_p` 与 Beam Search：** *Logits* 是词表 $V$ 上的原始未归一化分数；`softmax` 将 *logits* 转为概率。贪心 `argmax` 选出最高分 *token*，而 `temperature > 0` / `top_p`（*nucleus*）采样与 *beam search* 则依赖于完整的概率分布。
   * **负对数似然（`NLL`）、`CrossEntropyLoss`（`-100` 掩码）与 Perplexity（`PPL`）：** NLL 为 $-\log P(x_t \mid x_{<t})$；PyTorch 的 `CrossEntropyLoss` 在忽略设为 `-100` 的掩码标签的同时对 NLL 求平均。***Perplexity***（`PPL`）等于 $\exp(\text{mean NLL})$（越低越好）。
   * **滑动窗口协议（`max_length` $L$、`stride` $S$、Teacher Forcing）：** 以步长 $S$ 推进长度为 $L$ 的重叠窗口来评估长文本，并屏蔽前缀上下文使每个 *token* 仅被评分一次。*Teacher forcing* 喂入真实前缀 $x_{<t}$，而非模型自己生成的 *token*。
   * **`WikiText-2`、`C4`、`PG-19` 与 `The Stack`：** 标准评估语料——维基百科散文（`WikiText-2`）、网页文本（`C4`）、长篇书籍（`PG-19`）与源代码（`The Stack`）。
   * **KL 散度（$D_{\text{KL}}$）、`nats`、`P99` $D_{\text{KL}}$ 与 Top-1 翻转率：** Kullback–Leibler 散度（$D_{\text{KL}}$）衡量量化后的概率分布 $Q$ 偏离 `FP16` 基线 $P$ 的程度（使用自然对数时单位为 `nats`）。`P99` 是跨 *token* 的第 99 百分位尖峰；Top-1 翻转率是 $\arg\max P \neq \arg\max Q$ 出现的频率。
   * **总变差距离（`TVD`）与 Pinsker 不等式：** $\text{TVD}(P, Q) = \frac{1}{2}\sum_v |P(v)-Q(v)|$ 主导着 *speculative decoding* 接受率，并由 Pinsker 不等式界定为 $\sqrt{\frac{1}{2} D_{\text{KL}}(P \| Q)}$。

3. **下游与长上下文基准测试：**
   * **`lm-evaluation-harness` 与 `evalplus`：** 标准开源 LLM 评估套件。
   * **`MMLU`（5-shot）：** 大规模多任务语言理解——涵盖 57 个学科的多选题，在给出 5 个示例（“5-shot”）的条件下依据 `{A, B, C, D}` 的对数似然打分。
   * **`GSM8K`（CoT）：** 小学数学 8K——多步数学题，通过生成式思维链（`CoT`）推理与精确数值匹配评分。
   * **`HumanEval` / `MBPP`（`pass@1`）：** Python 编程基准，通过在沙盒中针对单元测试运行生成的函数评分（`pass@1` = 首次尝试即通过）。
   * **`IFEval`：** 可验证指令遵循评估——检查可程序化验证的格式规则（字数限制、合法 JSON、禁用字符）。
   * **Needle-in-a-Haystack（`NIAH`）与 `RULER`：** 长上下文检索测试，将目标事实（“针”）隐藏在 32K–128K *token* 的干扰文本（“干草堆”）中。

---

## 1. 为何压缩评估必须是科学的，而非凭感觉

随便找三条提示词和量化后的模型聊几句（“写一首关于 GPU 的俳句”）**不是**质量验证。压缩伪影极其隐蔽：一个损坏的 `INT4` 或 `FP8` *checkpoint* 完全可以写出流畅的散文，却在多步数学上静默算错、输出畸形的工具调用参数、无视否定约束，或在超过 16K *token* 后彻底丢失大海捞针检索能力。

严谨的推理工程将量化视为一场受控科学实验，跨越四个正交信号层级对比**量化处理组（$Q$）**与**未量化对照组（$P_{\text{fp16/bf16}}$）**：
1. **内在语言建模密度：** WikiText-2 / C4 上的滑动窗口 ***Perplexity*（PPL）**。
2. **分布保真度：** 输出 *logit* 分布上的全词表 ***KL Divergence***（$D_{\text{KL}}$）。
3. **下游能力套件（`lm-evaluation-harness`）：** 知识（`MMLU`）、算术推理（`GSM8K`）、语法严格编程（`HumanEval`）与约束遵循（`IFEval`）。
4. **长上下文与智能体压力测试：** Needle-in-a-Haystack（`NIAH`）、`RULER` 与结构化工具调用准确率。

---

## 2. *Perplexity*（PPL）：精确数学与滑动窗口协议

### 2.1 定义

给定长度为 $N$ 的分词序列 $X = (x_1, x_2, \dots, x_N)$，自回归语言模型将序列概率分解为 $\prod_{t=1}^N P_\theta(x_t \mid x_{<t})$。***Perplexity*** 是每 *token* 平均负对数似然（交叉熵）的指数：

$$\text{PPL}(X) = \exp\!\left( -\frac{1}{N} \sum_{t=1}^{N} \log P_\theta(x_t \mid x_{<t}) \right)$$

直观而言，$\text{PPL} = 5.60$ 意味着模型平均而言的不确定性相当于在 $5.60$ 个等概率候选 *token* 中均匀挑选下一个 *token*。越低越好。

### 2.2 为何非重叠分块会破坏 *Perplexity*（以及滑动窗口如何修复）

诸如 **WikiText-2 测试集**（拼接后约 280K–340K *token*）或 **C4 验证切片** 等标准语料远长于模型的评估窗口 $L$（如 $L = 2048$ 或 $4096$）。两类常见实现错误会让对比失去意义：

* **错误 1——非重叠分块（`stride = L`）：** 将文本硬切成互不相交的块 $[0, L), [L, 2L), \dots$，迫使每个块最开头的几个 *token*（块内 `t = 0, 1, 2, ...`）在几乎没有任何前文上下文的情况下被预测！这会人为虚高 *perplexity* 并引入任意的边界噪声。
* **错误 2——未掩码的重叠滑动窗口：** 如果你以步长 `stride` $S < L$（例如 $L = 2048, S = 512$）推进长度为 $L$ 的窗口，却对窗口内*全部* $L$ 个 *token* 求平均损失，内部 *token* 就会被重复评分高达 $L/S = 4\times$ 次，而边缘 *token* 只评分一次——违背了 $\frac{1}{N}\sum_{t=1}^N$ 的数学定义。

#### 精确滑动窗口协议（`stride = S`，标签掩码）

对于每个起始于 `begin_loc` 的窗口，在单次 *teacher-forced forward pass* 中喂入 `input_ids[:, begin_loc : end_loc]`（长度至多为 $L$），**将前缀上下文 *token* 掩码（`target_ids[:, :-trg_len] = -100`）**，使 PyTorch 的 `nn.CrossEntropyLoss(ignore_index=-100)` 从分子与分母中同时排除它们，并**仅在末尾 `trg_len` 个新揭露的 *token* 上**累积精确负对数似然（保证语料中的每个 *token* 在至少拥有 $L - S$ 个前驱上下文 *token* 的前提下恰好被评分一次）：

```python
import math, torch

def compute_sliding_window_ppl(model, encodings, max_length=2048, stride=512):
    input_ids = encodings.input_ids  # 形状: [1, seq_len]
    seq_len = input_ids.size(1)
    nlls = []
    total_eval_tokens = 0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # 需要评分的未见过 token 精确数量
        window_ids = input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = window_ids.clone()
        target_ids[:, :-trg_len] = -100  # 从 NLL 损失中屏蔽上下文前缀

        with torch.no_grad():
            outputs = model(window_ids, labels=target_ids)
            # outputs.loss 为非 -100 token 的平均 NLL；注意 HF 内部会将 logits 平移 1 位
            num_valid = (target_ids[:, 1:] != -100).sum().item()
            nlls.append(outputs.loss.float() * num_valid)
            total_eval_tokens += num_valid

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return math.exp(torch.stack(nlls).sum().item() / total_eval_tokens)
```

**关键实验卫生准则：**
* 务必同时报告 `(dataset, split, max_length, stride, tokenizer)`——拿 `WikiText-2 (L=2048, S=512)` 去对比 `L=4096, S=4096` 完全是关公战秦琼！
* **警惕校准泄露：** 如果你在 `WikiText-2 train` 或 `C4` 上校准了 *GPTQ*/*AWQ*，请*同时*在 `WikiText-2 test` 与一个未参与校准的留出领域（例如 `PG-19` 或 `The Stack` 代码）上评估 PPL，以检测校准过拟合！

---

## 3. 输出 *Logit* 分布上的 *KL Divergence*

即便 WikiText-2 PPL 仅上升 `+0.04`（例如 `5.62` $\to$ `5.66`）且贪心 `argmax` 在 97% 的 *token* 上一致，量化仍可能严重扭曲整个词表 $V$（例如 Llama-3 中 $|V| = 128{,}256$）上的**概率质量分布**。

### 3.1 精确公式

在每个 *token* 位置 $t$，分别从 `FP16` 基线模型与量化模型捕获 *softmax* 前的完整 *logits* $z^{(P)}_t, z^{(Q)}_t \in \mathbb{R}^{|V|}$（使用完全相同的 `FP16` *teacher-forced* 输入前缀 $x_{<t}$，以免分布对比期间误差跨步累积）：

$$P(v \mid x_{<t}) = \text{softmax}(z^{(P)}_t)_v, \qquad Q(v \mid x_{<t}) = \text{softmax}(z^{(Q)}_t)_v$$

从基线 $P$ 到量化 $Q$ 的**前向 Kullback–Leibler（KL）散度**衡量用 $Q$ 近似 $P$ 时期望损失的额外信息量（单位为 `nats`）：

$$D_{\text{KL}}\!\left(P_{\text{fp16}} \,\|\, Q_{\text{quant}}\right) = \sum_{v \in V} P_{\text{fp16}}(v \mid x_{<t}) \log \frac{P_{\text{fp16}}(v \mid x_{<t})}{Q_{\text{quant}}(v \mid x_{<t})}$$

在 PyTorch 中，这通过 `FP32` 下的 `F.kl_div(log_probs_Q, log_probs_P, log_target=True, reduction="batchmean")` 数值稳定地计算，其中两个张量均为 `F.log_softmax(logits.float(), dim=-1)`，使极小的尾部概率在取对数前绝不会下溢为 `0.0`。

### 3.2 `argmax` 与汇总 PPL 漏掉而 *KL Divergence* 能抓出的问题

1. **次优反转与采样坍塌：** 假设 `FP16` 为 *token* `(A, B, C)` 分配的概率为 `[0.51, 0.45, 0.04]`，而量化将其偏移为 `[0.52, 0.10, 0.38]`。贪心 `argmax` 依然选出 `A`（`0%` Top-1 翻转！），且真实 *token* `A` 的概率几乎没动（`PPL` 看起来完全一样！）。但 `D_KL` 会立即飙升，因为概率质量灾难性地从 `B` 转移到了 `C`，直接毁掉 `temperature > 0` / `top_p` 采样、*beam search* 与基于对数概率的校准。
2. ***Speculative Decoding* 接受率退化：** 在第 7 关（*Speculative Decoding*）中，草稿 *token* $x$ 的接受概率受总变差距离 $\text{TVD}(P, Q) = \frac{1}{2}\sum_v |P(v) - Q(v)|$ 支配（通过 Pinsker 不等式界定：$\text{TVD}(P, Q) \le \sqrt{\frac{1}{2} D_{\text{KL}}(P \| Q)}$）。只要量化后的草稿或目标模型分布发生哪怕轻微偏移，`D_KL` 就能在跑完完整 *serving* 基准前提前预警 *token* 接受率 $\alpha$ 的下滑。
3. **Top-1 翻转率与 *Softmax* 温度敏感性：** 将 `mean D_KL` 与跨 *token* 的 **Top-1 翻转率**（$\mathbb{P}[\arg\max P \neq \arg\max Q]$）及 **第 99 百分位（P99）$D_{\text{KL}}$** 搭配监测。通常均值 $D_{\text{KL}}$ 很小（`0.015 nats`），但 P99 $D_{\text{KL}}$ 会专门在数字、JSON 语法 *token* 或 *attention-sink* 位置飙升至 `1.8 nats`！

---

## 4. 下游推理、编程与指令套件（`lm-evaluation-harness`）

开源评估标准（主要是 EleutherAI 的 `lm-evaluation-harness` 与 `evalplus`）跨 *Transformer* 不同的认知模式测量具体任务准确率：

| 基准测试 | 任务类别 | 评分机制 | 为何量化会破坏它 |
| :--- | :--- | :--- | :--- |
| **`MMLU`**（5-shot） | 广泛事实与 STEM 知识（57 学科） | 选项 `{A, B, C, D}` 上的**对数似然**（或生成式 CoT） | 对前两名多选字母间的概率差缩窄（`log P(A) - log P(B)`）敏感。 |
| **`GSM8K`**（5-shot / 8-shot CoT） | 小学多步数学推理 | **生成式**贪心 *decode* + 正则精确数值匹配 | **自回归误差累积：** 思维链第 2 步中哪怕单个量化数字翻转，即便 PPL 持平也会导致最终答案全错！ |
| **`HumanEval` / `MBPP`** | Python 函数合成 | **生成式** + 沙盒单元测试执行（`pass@1`） | **零语法容错：** 1 个缩进空格错误、漏掉冒号或变量名翻转，直接令该题通过率为 `0%`。 |
| **`IFEval`** | 可验证指令遵循 | **生成式** + 确定性程序化约束检查器 | 考察僵硬的结构约束（“用合法 JSON 回复”、“使用 <= 300 词”、“禁用字母 'e'”）——极易被激进的 `<4-bit` 或校准不良的 *W8A8* 摧毁。 |

### 关键评估陷阱：对数似然评分 vs. 生成式评分

在 `lm-evaluation-harness` 中，标准 `MMLU` 仅评估 **1 次 *forward pass*** 来比较 *token* `A, B, C, D` 的对数概率——它从不生成多 *token* 链条！因此，一个带有损坏的自回归 *KV Cache* 量化或深层漂移的量化模型，完全可能在基于对数似然的 `MMLU` 上保持在 `FP16` 的 `0.5%` 以内，却在生成式的 `GSM8K`、`HumanEval` 与 `IFEval` 上暴跌 **`-8%` 到 `-20%`**！务必在你的准出闸门中包含**生成式**基准测试。

---

## 5. 为何仅靠 *Perplexity* 会掩盖灾难性失效

回顾部署 *W4A16*、`FP8` 或 `2:4` 模型时反复出现的一个工业界现实：**WikiText-2 PPL 涨幅不到 1%（例如 `5.12 -> 5.17`），但生产环境错误率却直冲云霄。** 四种具体机制解释了为何 PPL 对灾难性失效视而不见：

### 5.1 指令遵循与格式坍塌
WikiText-2 由维基百科散文构成，其自然续写语法宽容且高度冗余。而指令微调（`SFT` / `RLHF` / `DPO`）将对齐行为高度集中在跨对话模板特殊 *token*（`<|start_header_id|>`、`<|eot_id|>`）与约束追踪注意力头的精细、高精度决策边界上。激进的量化（尤其是 `2:4 + INT4` 或未校准的 `FP4`）会模糊这些窄边际边界，导致模型无视系统提示词、泄露拒答模板或破坏 JSON/Markdown 分隔符（`IFEval` 大跌而维基百科 PPL 纹丝不动）。

### 5.2 工具调用与结构化输出语义漂移
即便搭配了**第 4 关的文法受限解码（FSM/XGrammar）**——它能保证 JSON 语法 100% 合法——量化仍会损害工具 *schema* 内部的**语义参数选择**（选错枚举项、编造参数 ID、截断 SQL/API 载荷中的数字精度）。`tool_call` JSON 载荷中只要错 1 个 *token*，生产环境就会直接 API 调用失败，而在 100K-*token* 的 PPL 均值里，100,000 个 *token* 中错 1 个仅让 NLL 偏移 $0.00001$——彻底隐形！

### 5.3 长上下文检索失效（`Needle-in-a-Haystack` 与 `RULER`）
在 `L = 2048` 或 `4096` 上评估的标准 PPL 仅测试了**局部**短程流利度。当服务 32K–128K 上下文时：
* 量化 `Q`/`K`/`V` 投影（和/或 *KV Cache*）会在 **旋转位置编码（RoPE）** 与 **attention sink** 幅值上引入微小角度扰动。
* 跨越 64K 个 *token* 时，64,000 个 Key 上的 *softmax* 分数变得异常尖锐和激烈：干扰项 Key 上区区 `0.05` 的 *logit* 误差就可能让注意力权重彻底错过真正藏有答案的“针”分块！
* 结果：`WikiText-2 PPL` 仅变化 `+0.03`，而 64K–128K 上下文下的 `NIAH` / `RULER` 检索准确率却从 `98%` 断崖跌至 `<60%`。

### 5.4 校准数据集失配（领域盲区）
如果 *GPTQ* 或 *SmoothQuant* 仅在**英文维基百科/C4** 上校准，激活 *outlier* 统计量（$s_X, H$）就只反映英文散文句法。当该量化 *checkpoint* 随后在生产中遇到 **Python/Rust 代码**、**中日韩/葡萄牙语文本**或 **LaTeX 数学**时，未曾见过的特征通道会在没有校准保护的情况下剧烈激活——在代码/非英语 *token* 上引发严重的局部 *perplexity* 尖峰，而这在英文 WikiText-2 测试中永远不会暴露！

---

## 6. 多层级量化评估流水线与执行流

### 6.1 生产准入闸门流水线

```mermaid
flowchart TD
    CKPT["量化模型候选 (例如 AWQ INT4 / FP8 / 2:4)"] --> T1["第一层健全性闸门: NaN/Inf 检查、对话模板 Token、Logit 范围"]
    T1 --> T2["第二层内在信号: 滑动窗口 PPL (WikiText-2 + 代码) 与 Logit D_KL"]
    T2 --> GATE1{"Delta PPL <= 1.5% 且均值 D_KL <= 0.03 nats?"}
    GATE1 -- 否 --> REJECT["拒绝配置: 调整组大小、Alpha，或将敏感层保留 FP16"]
    GATE1 -- 是 --> T3["第三层 Harness 基准: MMLU、GSM8K、HumanEval、IFEval"]
    T3 --> T4["第四层生产压测: 工具调用准确率 + 64K/128K NIAH 检索"]
    T4 --> GATE2{"所有任务跌幅 <= 1-2% 且 NIAH >= 95%?"}
    GATE2 -- 否 --> REJECT
    GATE2 -- 是 --> DEPLOY["批准进入 Pareto 基准测试 (TTFT, ITL, 每百万 Token 成本)"]
```

### 6.2 基线 vs. 量化模型评估时序

```mermaid
sequenceDiagram
    autonumber
    participant Runner as "评估编排器"
    participant FP16 as "基线模型 (FP16/BF16)"
    participant Quant as "量化模型 (W4A16 / FP8)"
    participant Judge as "指标与 Harness 汇总器"

    Note over Runner,Judge: 阶段 1 - 滑动窗口 Perplexity 与 Logit KL 散度
    Runner->>FP16: Teacher-forced 滑动窗口 (L=2048, S=512, 屏蔽前缀=-100)
    FP16-->>Judge: 返回基线 NLL + 全词表 log_probs_P
    Runner->>Quant: 完全相同的滑动窗口 (L=2048, S=512, 屏蔽前缀=-100)
    Quant-->>Judge: 返回量化 NLL + 全词表 log_probs_Q
    Judge->>Judge: 计算 Delta PPL、均值/P99 KL 散度与 Top-1 翻转率

    Note over Runner,Judge: 阶段 2 - 生成式与推理 Harness (lm-evaluation-harness)
    Runner->>FP16: 运行 MMLU (5-shot), GSM8K (CoT), HumanEval (pass@1), IFEval
    FP16-->>Judge: 记录基线任务得分
    Runner->>Quant: 通过 serving engine kernel 运行相同提示词与随机种子
    Quant-->>Judge: 记录量化任务得分 + 工具调用与 NIAH 通过率
    Judge-->>Runner: 输出通过/失败报告与质量-吞吐 Pareto 点
```

---

[← 04 — 稀疏性与 *Pruning*](./04-sparsity-and-pruning.md) · [关卡 6 索引](./README.md)
