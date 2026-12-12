# 04 — *Pareto* 前沿分析

[← 科学 *Benchmarking* 方法论](./03-scientific-benchmarking-methodology.md) · [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md) · [下一篇：工程技术传播 →](./05-engineering-technical-communication.md)

---

在生产级 LLM *serving* 中，片面优化单一数字——例如原始每秒 *tokens* 数或最低延迟——总会破坏另一项关键要求，如成本或用户响应速度。本指南展示如何利用服务等级协议（*SLA*）约束与多目标 *Pareto* 分析来联合评估相互竞争的软硬件配置。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个技术术语、优化概念与硬件缩写：

* **延迟指标（`TTFT`、`ITL`、`TPOT`）与吞吐量（$\Theta_{\text{GPU}}$）：** ***TTFT*（首 *Token* 时间）**是第一个输出 *token* 出现前的等待时间；***ITL*（*Token* 间延迟）**是每对相邻 *tokens* 之间的间隔；***TPOT*（每输出 *Token* 时间）**是每个 *token* 的平均 *decode* 时间；而**单 GPU 吞吐量（$\Theta_{\text{GPU}}$）**是每秒生成的总输出 *tokens* 数除以 GPU 数量。***P99*** 指 99% 的请求快于该阈值。
* ***Batch Size*（$B$）、到达率（$\lambda$）与 *MFU*：** ***Batch size*（$B$）**是每步一起处理的请求数；**到达率（$\lambda$）**是开环 *Poisson* 工作负载中每秒平均到达的请求数。***Model FLOPs Utilization*（*MFU*）**是 GPU 理论峰值数学算力实际达到的比例。
* ***SLA*、可行性掩码（$\Omega_{\text{SLA}}$）与 *Goodput*（$\Theta_{\text{good}}$）：** **服务等级协议（*SLA*）**设定了可接受尾部延迟与错误率的硬上限（例如 $\text{P99 TTFT} \le 500\text{ ms}$、$\text{P99 TPOT} \le 50\text{ ms}$、$0\%$ 错误）。***SLA* 掩码（$\Omega_{\text{SLA}}$）**将任何违反这些界限的配置视为不可行并剔除。***Goodput*（$\Theta_{\text{good}}$）**是*严格在 *SLA* 掩码之内*所能达到的最大可持续吞吐量。
* **利用率（$\rho$）、Little 定律（$L = \lambda W$）与 *M/G/1* 排队：** **利用率（$\rho = \lambda / \mu$）**是入站请求速率 $\lambda$ 与服务器最大处理容量 $\mu$ 之比。**Little 定律**指出系统中的平均请求数（$L$）等于到达率（$\lambda$）乘以平均等待时间（$W$）。在 ***M/G/1*** 排队（*Poisson* 到达、一般分布服务时间）下，当 $\rho \rightarrow 1$ 时，延迟呈双曲爆炸增长（$\propto \frac{1}{1-\rho}$）。
* **多目标优化、*Pareto* 支配（$A \succ B$）与 *Pareto* 前沿（$\mathcal{P}^*$）：** 在同时优化多个相互冲突的目标（成本、*TTFT*、*TPOT*、*goodput*）时，如果配置 $A$ 在每个指标上都不劣于 $B$ 且至少在一个指标上严格更优，则称 $A$ **严格支配** $B$（$A \succ B$）。***Pareto* 前沿（$\mathcal{P}^*$）**是所有非支配配置的集合——在这些点上，不恶化另一个指标就无法继续改善任一指标。
* ***Pareto* 拐点（*Pareto Knee*）、Min-Max 缩放与乌托邦点（*Utopia Point*）：** ***Pareto* 拐点**是前沿上的“甜蜜点”，在此处略微继续压榨吞吐或成本就会导致尾部延迟急剧飙升。它通过 **min-max 缩放**（将每个指标归一化到 $[0, 1]$）并选取距离不可企及的**乌托邦点** $\mathbf{0} = (0, \dots, 0)$（零成本、零延迟、最大 *goodput*）最近的点来定位。
* **并行拓扑（$TP$、$DP$、分离式 $P/D$）与 *NVLink* `AllReduce`：** ***Tensor Parallelism*（$TP$）**将每个模型层切分至多颗 GPU 上，借助合并的 *HBM* 带宽加速单请求延迟，但每层需要两次跨 GPU 的高速 ***NVLink* `AllReduce`** 同步。***Data Parallelism*（$DP$）**运行模型的多个独立完整副本。**分离式 *Prefill*/*Decode*（$P/D$）**将 *prompt prefill* 与 *token decode* 隔离至专用 GPU 池，使 *prefill* 突发永不阻塞 *decode* 延迟。
* **调度器旋钮（`max_num_seqs`、`max_num_batched_tokens`）、前缀缓存（`Radix/APC`）与注意力 *Kernels*（`FlashInfer`、`FlashAttention-3`、`CUDA Graph`）：** **`max_num_seqs`** 限制最大并发活跃序列数；**`max_num_batched_tokens`** 限制每个调度步处理的总 *tokens* 数（调节 *prefill-decode* 干扰）。**`Radix/APC`** 复用共享 *prompt* 前缀的 *KV Cache*，***FlashInfer* / *FlashAttention-3*** 是经优化的 GPU 注意力 *kernels*，而 ***CUDA Graphs*** 重放预记录的 GPU *kernel* 序列以消除 CPU 启动开销。
* **量化精度（`BF16`、`FP8 (E4M3)`、`W4A16`、`NVFP4`）与准确率门禁（`MMLU`、`HumanEval`）：** ***BF16*** 是 16 位脑浮点；***FP8 (E4M3)*** 是 8 位浮点；***W4A16*（AWQ/GPTQ）**存储 4 位权重并在计算时解包为 16 位激活；***NVFP4*** 是 NVIDIA 的 4 位浮点格式。***MMLU***（通用知识）与 ***HumanEval***（编程）是充当质量门禁的标准准确率基准，确保量化不会破坏模型智能水平。
* ***GPU SKUs*（`L40S`、`A100`、`H100-SXM`、`B200`）、*TCO* 与昼夜利用率（$U_{\text{prod}}$）：** 具有不同显存类型（L40S 上的 ***GDDR6*** vs. A100/H100 上的 ***HBM2e/HBM3***）及不同代际 *Tensor Cores* 的特定 NVIDIA GPU 型号。***TCO*（总拥有成本）**结合了硬件采购（***CapEx***）与电力/机房运营成本（***OpEx***）。**昼夜利用率（$U_{\text{prod}}$）**计入了真实世界昼夜流量波谷（通常为 $0.65\text{–}0.80$）。
* **规范 *I:O* 比例、*SUT* 与 *JSONL*：** **规范输入:输出（*I:O*）比例**（如对话 `3:1` 或 *RAG* `10:1`）用于标准化重 *prompt* 与重生成负载间的成本对比。***SUT*** 指**被测系统（*System Under Test*）**（接受压测的 *serving engine*），***JSONL***（JSON Lines）是原始逐请求遥测日志格式。

---

## 1. LLM 推理中的多目标优化

在生产推理工程中，**不存在任何单一标量指标**能够定义“最佳” *serving* 配置。每一次架构决策都同时在至少四个相互竞争的目标之间做权衡（当量化策略变化时还需加上模型质量）：

1. **每百万 *Tokens* 成本（$\text{USD} / 10^6\text{ tok}$）：** 最小化单位算力成本。
2. **首 *Token* 时间（$\text{TTFT}_{\text{P99}}$）：** 最小化初始响应延迟。
3. ***Token* 间延迟 / *Decode* 节奏（$\text{ITL}_{\text{P99}}, \text{TPOT}_{\text{P99}}$）：** 最小化生成卡顿并最大化单用户阅读速度。
4. **单 GPU 总吞吐量（$\Theta_{\text{GPU}}$，tok/s/GPU）：** 最大化硬件密度与资本效率。

**为何单指标优化必然失败：**
* 单独最小化 ***TTFT* / *TPOT*** 会将 *batch size* 压向 $B \rightarrow 1$ 且将 *Tensor Parallelism* 推向 $TP \rightarrow 8$：单个请求能拿到 $3\text{ ms}$ *TPOT*，但 GPU *MFU* 跌至 $1\%$，每百万 *tokens* 成本暴涨 $10\text{–}30\times$。
* 单独最大化**原始吞吐量**会将 *batch size* 推向 $B \rightarrow B_{\max}$ 且将到达率推向 $\lambda \rightarrow \lambda_{\text{sat}}$：GPU 在 $95\%$ 带宽/算力处饱和，**但排队延迟会把 *P99 TTFT* 推高至 $8\text{–}30\text{ 秒}$，且 *decode* 争用会把 *TPOT* 推过 $120\text{ ms}$**，彻底毁掉交互式用户体验。

---

## 2. *Goodput* vs. 原始吞吐量与硬 *SLA* 掩码

为杜绝虚幻的吞吐量数字，生产评估用 **受 *SLA* 约束的 *Goodput*** 取代原始吞吐量。

### 2.1 定义可行性掩码（$\Omega_{\text{SLA}}$）

在对比引擎或硬件 *SKUs* 之前，先定义一个与业务层级相匹配的显式**服务等级协议（*SLA*）约束向量**：

| 工作负载层级 | $\text{P99 TTFT}$ 上界 | $\text{P99 TPOT}$ 上界 | $\text{P99 ITL}$ 上界 | 错误 / 超时率 |
| :--- | :--- | :--- | :--- | :--- |
| **交互式对话 / IDE Copilot** | $\le 500\text{ ms}$ | $\le 50\text{ ms}$（$\ge 20\text{ tok/s}$） | $\le 100\text{ ms}$ | $= 0.0\%$ |
| **语音 / 实时智能体** | $\le 250\text{ ms}$ | $\le 30\text{ ms}$（$\ge 33\text{ tok/s}$） | $\le 60\text{ ms}$ | $= 0.0\%$ |
| **异步批处理 / 离线评测** | $\le 30{,}000\text{ ms}$ | $\le 200\text{ ms}$（$\ge 5\text{ tok/s}$） | $\le 500\text{ ms}$ | $< 0.1\%$ |

***Goodput*（$\Theta_{\text{good}}$）**定义为**严格在 $\Omega_{\text{SLA}}$ 内部所能维持的每 GPU 最大持续输出（或总）*token* 速率**：
$$\Theta_{\text{good}}(c) = \begin{cases} \Theta_{\text{total}}(c) / N_{\text{GPU}}(c) & \text{若 } \text{P99\_TTFT}(c) \le \tau_{\text{TTFT}} \;\land\; \text{P99\_TPOT}(c) \le \tau_{\text{TPOT}} \;\land\; \text{Err}(c) = 0 \\ \text{不可行（剪除）} & \text{否则} \end{cases}$$

任何延迟百分位数越过 *SLA* 阈值的配置 $c$ 都会被**掩码剔除为不可行**，无论其原始 tok/s 看起来多高。从排队论来看，Little 定律（$L = \lambda W$）与 *M/G/1* 响应时间曲线决定了当利用率 $\rho = \lambda / \mu \rightarrow 1$ 时延迟会呈双曲爆炸（$\propto \frac{1}{1 - \rho}$）。*Goodput* 通常在拐点壁垒前夕（$\rho \approx 0.70\text{–}0.85$）达到峰值。

---

## 3. *Pareto* 前沿与拐点的数学形式化

考察通过 $\Omega_{\text{SLA}}$ 的可行配置空间 $\mathcal{C}_{\text{feas}} \subseteq \mathcal{C}$。在多目标优化（类似于 scikit-learn 或 Optuna 中的超参数扫描）中，我们不能只顾最大化 tokens/sec 而不检查延迟；每个配置都映射为一个待最小化的目标向量：
$$\mathbf{f}(c) = \big(\text{Cost\_per\_1M}(c),\; \text{P99\_TTFT}(c),\; \text{P99\_TPOT}(c),\; -\Theta_{\text{good}}(c)\big)$$
*（等价地，在最小化成本、*TTFT* 与 *TPOT* 的同时最大化 $\Theta_{\text{good}}$；注意对于固定的 *GPU SKU* 与固定的 $N_{\text{GPU}}$，$\text{Cost\_per\_1M}$ 与 $\Theta_{\text{good}}$ 成反比，4 维退化为 3 维——但在跨异构 *SKUs* 如 L40S vs. H100 vs. B200 时，成本与 $\Theta_{\text{good}}$ 仍保持为两个独立坐标轴！）*

### 3.1 *Pareto* 支配与非支配过滤

配置 $A$ **严格支配** $B$（$A \succ B$），当且仅当：
$$\forall m \in \{1 \dots M\},\quad f_m(A) \le f_m(B) \quad \text{且} \quad \exists k \in \{1 \dots M\},\quad f_k(A) < f_k(B)$$

***Pareto* 前沿** $\mathcal{P}^*$ 是所有不被任何其他可行点支配的可行配置子集：
$$\mathcal{P}^* = \{ c \in \mathcal{C}_{\text{feas}} \mid \nexists\, c' \in \mathcal{C}_{\text{feas}} \text{ 使得 } c' \succ c \}$$

```python
import numpy as np

def extract_pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    points: 形状为 (N, M)，其中全部 M 个目标均已转换为【最小化】方向
            例如 [cost_per_1m, p99_ttft_ms, p99_tpot_ms, -goodput_tok_s]
    返回非支配 Pareto 最优点的布尔掩码。
    """
    n = points.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # 若点 j 在所有目标上 <= 点 i 且至少在一个目标上严格 < 点 i，则 j 支配 i
        dominates_i = np.all(points <= points[i], axis=1) & np.any(points < points[i], axis=1)
        if np.any(dominates_i):
            is_pareto[i] = False
    return is_pareto
```

### 3.2 识别 *Pareto* 最优拐点（*Pareto Knee*）

沿着 $\mathcal{P}^*$，工程师会寻找 ***Pareto* 拐点**——即边际权衡曲率最大的点，越过该点后再略微压榨吞吐量或成本就会招致尾部延迟不成比例的剧烈飙升：
* **归一化乌托邦点法：** 通过 min-max 缩放将 $\mathcal{P}^*$ 上的每个目标 $m$ 归一化至 $[0, 1]$：
  $$\tilde{f}_m(c) = \frac{f_m(c) - f_m^{\min}}{f_m^{\max} - f_m^{\min}}$$
  拐点即为到不可企及的**乌托邦点** $\mathbf{0} = (0, 0, \dots, 0)$ 欧几里得距离最小的点：
  $$c_{\text{knee}} = \arg\min_{c \in \mathcal{P}^*} \sqrt{\sum_{m=1}^{M} w_m \, \tilde{f}_m(c)^2}$$
* **离散曲率 / 夹角法（2D）：** 沿成本（或 *Goodput*）对 $\mathcal{P}^*$ 排序，挑选使锐角折角最大（或到连接 $\mathcal{P}^*$ 两端极值点的割线垂直距离最大）的内点。

---

## 4. 扫描推理设计空间

构建一条真实的前沿需要使用[主题 03](./03-scientific-benchmarking-methodology.md)中的**开环 *Poisson* 框架**系统性地扫描五个正交控制旋钮：

| 控制维度 | 典型扫描网格 | 主要物理影响 |
| :--- | :--- | :--- |
| **到达率（$\lambda$）** | $\lambda \in [2, 4, 8, 12, 16, 20, \dots]\text{ req/s}$ | 描绘利用率拐点（$\rho \rightarrow 1$）并找出 $\Omega_{\text{SLA}}$ 内的精确 $\lambda_{\max}$。 |
| **调度器 / 批处理** | `max_num_seqs` $\in \{32, 64, 128, 256\}$，`max_num_batched_tokens` $\in \{512, 2048, 8192\}$ | 调节 *prefill-decode* 干扰：更小的 `max_num_batched_tokens` 以 *prefill TTFT* 为代价保护 *P99 ITL*。 |
| **并行拓扑** | $TP \in \{1, 2, 4, 8\}$，$DP \in \{1, 2, 4\}$，分离式 $P/D$ | 更高的 $TP$ 借助聚合 *HBM* 带宽削减单请求 *TTFT* 与 *TPOT*，但引入 *NVLink* `AllReduce` 开销并降低 tok/s/GPU 效率。 |
| **量化精度** | `BF16`、`FP8 (E4M3)`、`W4A16 (AWQ/GPTQ)`、`NVFP4` | 权重字节数减半使整条前沿向左下方/右下方移动（$2\times$ 带宽效率 + $2\times$ *KV Cache* 容量），需受准确率门禁约束（如 *MMLU*/*HumanEval* 下降 $\le 1\%$）。 |
| ***Serving Engine*** | `vLLM`、`SGLang`、`TensorRT-LLM` | 暴露调度器开销、*Radix*/*APC* 效率、*FlashInfer* vs. *FlashAttention-3 kernels* 以及 *CUDA Graph* 覆盖率差异。 |

### 具体算例：为何 $TP=2$ 在成本上击败 $TP=4$，而 $TP=4$ 赢得严苛延迟

考察 **Llama-3.1-70B *FP8***（$70\text{ GB}$ 权重）运行在 $8 \times \text{H100-SXM}$（每卡 $80\text{ GB}$，$\$3.00/\text{GPU-hr}$）上：
* **$TP = 1$：** 不可行（$70\text{ GB}$ 权重仅剩 $10\text{ GB}$ 给 *KV* + 激活值，并发即崩溃）。
* **$TP = 2$（$2 \times \text{H100}$）：** 每卡 $35\text{ GB}$ 权重 $\rightarrow$ 每卡 $45\text{ GB}$ *KV Cache*！极低的 `AllReduce` 开销（$1$ 跳 *NVLink*）。在 $\lambda_{\max}$ 处达成**每 GPU $1{,}850\text{ tok/s}$**（总计 $3{,}700\text{ tok/s}$），$\text{P99 TTFT} = 440\text{ ms}$，$\text{P99 TPOT} = 38\text{ ms}$。**成本 = $\$0.45 / 1\text{M tokens}$**（成本维度 *Pareto* 最优！）。
* **$TP = 4$（$4 \times \text{H100}$）：** 每卡 $17.5\text{ GB}$ 权重。聚合带宽翻倍（$13.4\text{ TB/s}$），将 ***P99 TTFT* 削减至 $210\text{ ms}$ 且 *P99 TPOT* 削减至 $21\text{ ms}$**，但每层需在 4 颗 GPU 间执行两次 *NVLink AllReduce*，产出降至**每 GPU $1{,}420\text{ tok/s}$**（总计 $5{,}680\text{ tok/s}$）。**成本 = $\$0.59 / 1\text{M tokens}$**（严格低延迟 *SLA* 维度 *Pareto* 最优！）。
* **$TP = 8$（$8 \times \text{H100}$）：** `AllReduce` 延迟 + 更小的每 GPU *GEMM* 分块将单卡吞吐拉低至**每 GPU $980\text{ tok/s}$**（$\text{成本} = \$0.85/1\text{M}$），而 *TPOT* 仅微弱改善至 $18\text{ ms}$。若 *SLA* 要求 $\text{TPOT} \le 25\text{ ms}$，$TP=8$ 虽可行但**昂贵**；若某配置延迟更差*且*成本高于 $TP=4$，则被**严格支配**并被排除出 $\mathcal{P}^*$。

---

## 5. 跨 *GPU SKUs* 归一化每百万 *Tokens* 成本

如果不按每小时 GPU 价格与实际生产利用率进行归一化，在 L40S、A100、H100 与 B200 之间直接对比原始 tok/s 毫无意义。

### 5.1 *Unit Economics* 归一化公式

设 $N_{\text{GPU}}$ 为每个副本的张量/流水线并行 GPU 数量，$C_{\text{hourly}}$ 为每颗 GPU 的标准化小时成本（采用透明定价来源：例如按需云牌价或 3 年 *TCO CapEx+OpEx* 摊销），$\Theta_{\text{good}}$ 为符合 *SLA* 的**单副本聚合 *goodput***（tokens/sec），$U_{\text{prod}} \in (0, 1]$ 为真实持续昼夜利用率系数（计入自动扩缩容余量与夜间低谷后通常为 $0.65\text{–}0.80$；峰值容量基准归一化时取 $U_{\text{prod}} = 1.0$）：

$$\text{每 1M Tokens 成本} = \frac{N_{\text{GPU}} \cdot C_{\text{hourly}}}{3{,}600 \cdot U_{\text{prod}} \cdot \Theta_{\text{good}}} \times 10^6$$

**跨 *SKU* 归一化示例（Llama-3.1-8B，交互式 *SLA* `P99 TTFT <= 500ms, P99 TPOT <= 50ms`，$U_{\text{prod}} = 1.0$）：**

| *GPU SKU* | 小时单价（$C_{\text{hourly}}$） | 精度 | 合规 *Goodput*（$\Theta_{\text{good}}$） | 每 1M 输出 *Tokens* 成本 | *Pareto* 状态 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1× L40S (48 GB GDDR6)** | $\$1.14 / \text{hr}$ | *FP8* | $1{,}350\text{ tok/s}$ | $\$0.235 / 1\text{M}$ | 在延迟与成本上均被 H100 *FP8* 支配 |
| **1× A100-80GB SXM** | $\$1.80 / \text{hr}$ | *BF16*（无 *FP8 TC*） | $1{,}600\text{ tok/s}$ | $\$0.313 / 1\text{M}$ | **被严格支配**（更慢且更贵） |
| **1× H100-80GB SXM** | $\$3.00 / \text{hr}$ | *FP8* | $5{,}400\text{ tok/s}$ | **$\$0.154 / 1\text{M}$** | ***Pareto* 最优**（最便宜且最快！） |

尽管一张 H100 的每小时租金是 L40S 的 **$2.63\times$**，但其 $3.35\text{ TB/s}$ *HBM3*（对比 $864\text{ GB/s}$ *GDDR6*）与 $1{,}979\text{ TFLOPS FP8 Tensor Cores}$ 提供了 **$4.0\times$ 更高的合规 *goodput***，使 H100 的每百万 *tokens* 成本反而**便宜了 $34\%$**！

### 5.2 输入 vs. 输出 *Token* 成本归属

在提示词长度 $N_{\text{in}}$ 与输出长度 $N_{\text{out}}$ 的共享副本基准测试上，纯粹按总 *tokens*（$\Theta_{\text{in}} + \Theta_{\text{out}}$）计费会掩盖 *prefill* 与 *decode* 之间巨大的计算不对称性：
* ***Prefill*** 运行在 *compute-bound* 高 *MFU*（$\sim 60\text{–}75\%$）；***Decode*** 运行在 *bandwidth-bound* 低有效 *MFU*（取决于 *batch size*，仅 $\sim 5\text{–}20\%$）。
* 为进行严谨的跨工作负载对比，应当采取以下两种做法之一：
  1. 在显式的**规范 *I:O* 比例**（例如对话 `3:1` 或 *RAG* `10:1`）下报告成本，或者
  2. 将 GPU 秒数分别归属至 *prefill* 与 *decode*（在**分离式 *Prefill*/*Decode*** 集群中天然精确：由 $N_{\text{prefill\_GPUs}}$ 独立为输入 *tokens* 定价，由 $N_{\text{decode\_GPUs}}$ 独立为输出 *tokens* 定价——通常得出输入 *tokens* 的单位成本比输出 *tokens* 低 $3\times\text{–}8\times$）。

---

## 6. 参数扫描与 *Pareto* 过滤流水线

```mermaid
flowchart TD
    Grid["设计矩阵 (Engine x Precision x TP x Batch Budget x Lambda)"] --> Bench["开环 Poisson Benchmark 框架"]
    Bench --> Raw["原始 JSONL 遥测 (TTFT, ITL, TPOT, Tok/s)"]
    Raw --> Mask{"检查 SLA 门禁 (P99 TTFT <= 500ms, P99 TPOT <= 50ms, Err = 0)"}
    Mask -->|"违反 SLA"| Prune["作为不可行点丢弃 (非 Goodput)"]
    Mask -->|"通过 SLA"| Norm["跨 GPU SKUs 与利用率归一化 $/1M Tokens"]
    Norm --> Pareto["非支配排序 (提取 Pareto 前沿 P*)"]
    Pareto --> Knee["计算归一化乌托邦距离 -> 识别 Pareto Knee"]
```

---

## 7. 并发度扫描与 *Pareto* 曲线可视化

```mermaid
sequenceDiagram
    participant Sweep as "扫描控制器"
    participant Harness as "开环 Poisson 驱动器"
    participant Engine as "SUT (vLLM / SGLang / TRT-LLM)"
    participant Filter as "SLA 与 Pareto 分析器"

    loop 对每组 (Engine, TP, Precision) 配置
        loop 扫描 Lambda = 4, 8, 12, 16, 20... req/s
            Sweep->>Harness: "在 Lambda 下运行 1000 条 ShareGPT 请求"
            Harness->>Engine: "流式发送开环请求"
            Engine-->>Harness: "返回 SSE 分块 + 时间戳"
            Harness-->>Filter: "输出 JSONL 指标 (P99 TTFT, P99 TPOT, Tok/s)"
            alt P99 TTFT <= 500ms 且 P99 TPOT <= 50ms
                Filter->>Filter: "记录可行 Goodput + $/1M"
            else 违反 SLA
                Filter->>Sweep: "停止为该配置继续增大 Lambda (已达饱和)"
            end
        end
    end
    Filter->>Filter: "运行非支配过滤 -> 输出 P* 与 Pareto Knee"
```

下方展示了在 `4x H100 FP8` 上跨扫描到达率对两款 *serving engines* 进行对比的示意**每百万输出 *Tokens* 成本 vs. *Goodput*** 曲线（上方曲线为 `vLLM`，下方曲线为 `TensorRT-LLM`）：

```mermaid
xychart-beta
    title "每百万输出 Tokens 成本 vs. 合规 Goodput (4x H100 FP8)"
    x-axis "单 GPU Goodput (tok/s)" [400, 800, 1200, 1600, 2000, 2400]
    y-axis "成本 ($ / 1M 输出 Tokens)" 0.2 --> 2.2
    line [2.08, 1.04, 0.69, 0.52, 0.58, 1.45]
    line [1.85, 0.92, 0.61, 0.46, 0.39, 0.44]
```

*曲线解读：* 随着 *goodput* 从 $400 \rightarrow 1{,}600\text{ tok/s/GPU}$ 上升，*batch* 摊销效应呈双曲线（$1/x$）拉低单位成本。越过上方引擎（`vLLM`）的 **$1{,}600\text{ tok/s/GPU}$** 与下方引擎（`TensorRT-LLM`）的 **$2{,}000\text{ tok/s/GPU}$** 之后，排队与 *prefill* 干扰会将延迟推破 *SLA* 门禁——迫使系统增加副本或限流——导致成本急剧向上弯曲（*Pareto Knee* 分别位于 $1{,}600$ 与 $2{,}000\text{ tok/s/GPU}$）。位于拐点右侧的点均**被严格支配**（延迟更高*且*有效成本更高）。

---

## 导航

* **上一篇：** [← 03 — 科学 *Benchmarking* 方法论](./03-scientific-benchmarking-methodology.md)
* **上级：** [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md)
* **下一篇：** [05 — 工程技术传播 →](./05-engineering-technical-communication.md)
