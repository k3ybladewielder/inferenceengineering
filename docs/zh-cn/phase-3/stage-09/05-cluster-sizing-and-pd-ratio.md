# 05 — 集群规模测算与 *Prefill-to-Decode* 比例

> **页面导航：** [上一篇：04 — 分布式 MoE 系统工程](./04-distributed-moe-systems-engineering.md) | [关卡 9 目录](./README.md)

当提示词处理与 *token* 生成运行在独立的 GPU 资源池上时，集群运维者必须决定随着流量变化为每个池分配多少张 GPU。本文档推导用于将硬件容量精准匹配到不断变化的工作负载的规模测算公式、排队论规则以及动态重平衡协议。

---

## 核心概念与术语

下文按依赖顺序定义了本文使用的全部工作负载指标、排队公式与集群编排术语：

### 1. 分离式资源池与延迟 *SLOs*
* ***Prefill Pool*（$N_P$）、*Decode Pool*（$N_D$）与 $N_P : N_D$ 比例：** 在分离式集群中，$N_P$ 张 GPU 负责提示词处理（***Prefill***），$N_D$ 张 GPU 负责逐 *token* 生成（***Decode***）。
* ***SLO*、*TTFT*、*ITL* 与 *P95*/*P99*：** **服务等级目标（*SLO*）**是严格的延迟上限目标，通常在第 95 或第 99 百分位（***P95*/*P99***）上强制执行。***TTFT***（首字延迟）衡量提示词到第一个 *token* 的延迟；***ITL***（*token* 间延迟）衡量相邻输出 *token* 之间的间隔。
* **暴露的 *KV* 传输延迟（$T_{\text{exposed\_kv}}$）：** 将 *KV Cache* 从 *Prefill* 传输到 *Decode* 时未能被计算隐藏掉、直接叠加到 *TTFT* 上的任何网络耗时。

### 2. 工作负载与硬件容量指标
* **到达率（$\lambda$）、$L_{\text{in}}$、$L_{\text{out}}$ 与前缀缓存命中率（$\rho$）：** $\lambda$ 是每秒到达的请求数。$L_{\text{in}}$ 与 $L_{\text{out}}$ 分别是提示词输入长度与生成输出长度（均值分别为 $\bar{L}_{\text{in}}, \bar{L}_{\text{out}}$）。$\rho \in [0, 1)$ 是已经保存在热 **前缀缓存（*Prefix Cache*）**中、从而跳过 *Prefill* 计算的提示词 *token* 比例。
* **工作负载区态（*Chat*、*RAG*、*Agentic Coding*）：** *交互式对话（Interactive chat）* 提示词短而回复长；***RAG*（检索增强生成）** 与 *智能体编程（agentic coding）* 会把海量文档或代码库注入提示词（$L_{\text{in}} \gg L_{\text{out}}$）。
* ***Prefill* 与 *Decode Goodput*（$R_P$, $R_D(B^*)$）及最优 *Batch Size*（$B^*$）：** ***Goodput*** 是在满足 *SLOs* 前提下每张 GPU 的持续 *token* 吞吐量。$R_P$ 是满足 $\text{SLO}_{\text{TTFT}}$ 时的每 GPU *prefill tokens/s*。$R_D(B^*)$ 是步长耗时 $T_{\text{step}}(B^*)$ 仍满足 $\text{SLO}_{\text{ITL}}$ 的最大 *batch size* $B^*$ 下每 GPU 的 *decode output tokens/s*。
* ***HBM*、$\text{VRAM}_{\text{KV\_per\_GPU}}$、*PagedAttention*、*GQA* 与 *FP8*：** ***HBM*** 是高速 GPU 显存。$\text{VRAM}_{\text{KV\_per\_GPU}}$ 是扣除模型权重、激活工作区以及 ***CUDA context*** 开销后留给 ***PagedAttention*** *KV Cache* 块的 *HBM* 容量。***GQA***（分组查询注意力）与 ***FP8***（1 字节浮点）可压缩每 *token* 的 *KV* 字节数。
* **并行度倍数（$TP_P, PP_P, TP_D, PP_D$）：** 每个 *Prefill* 或 *Decode* 实例跨越 $TP \cdot PP$ 张 GPU（张量并行 $\times$ 流水线并行），因此 $N_P$ 与 $N_D$ 必须向上取整到各自实例尺寸的整数倍。

### 3. 排队论与显存并发
* **利用率余量（*Utilization Headroom*, $\eta_P, \eta_D$）与随机到达：** 真实流量随机到达（**泊松/突发到达**）。任何排队系统在 100% 利用率（$\eta = 1$）下运行都会使等待时间趋于无穷大，因此集群必须预留目标余量 $\eta < 1$。
* ***Little's Law*：** 一条基本排队定律，指出平均并发活跃请求数等于到达率乘以平均驻留时间：$N_{\text{conc}} = \lambda \cdot \bar{T}_{\text{decode}}$。
* ***Kingman* M/G/1 排队近似（$W_q, C_a^2, C_s^2$）：** 根据利用率 $\eta$、到达方差 $C_a^2$ 以及服务时间方差 $C_s^2 = \sigma^2 / \mu^2$（平方变异系数）估算平均排队等待时间 $W_q$。高方差的 *Prefill*（$C_s^2 \gg 1$）需要比平滑的 *Continuous-Batching Decode*（$C_s^2 \ll 1$）更保守的利用率（$\eta_P$）。

### 4. 弹性角色切换与重平衡
* **冷启动（*Cold Start*）vs. 零冷启动角色切换（*Zero-Cold-Start Role-Switching*）：** 从 S3/NVMe 将 70B–671B 模型加载进 *HBM* 需要 30–180 秒（***cold start***）。由于 *Prefill* 与 *Decode* 持有完全相同的模型权重，规划器（***NVIDIA Dynamo Planner***、***Splitwise***、***SGLang Router***）无需重新加载权重即可在约 50–500 ms 内切换节点角色。
* ***CUDA Graphs*、`max_num_batched_tokens` 与 *Chunked Prefill*：** ***CUDA Graphs*** 为高速 *Decode* 捕获固定的 GPU *kernel* 序列；切换至 *Prefill* 模式时需重新配置调度器，允许更大的 *token* 批次（`max_num_batched_tokens`）与 ***Chunked Prefill***。
* **滞回控制（*Hysteresis* / 防抖 *Flapping*）、`DRAINING`、`EOS`、*GPUDirect RDMA*、*NIXL* 与 *SSE*：** ***Hysteresis*** 会等待持续的不均衡信号再切换角色，以免集群在两种状态间震荡（*flap*）。将节点置为 **`DRAINING`** 状态会停止准入新请求，直到活跃请求抵达 **`EOS`**（序列结束）或经由 ***GPUDirect RDMA / NIXL*** 迁移至其他节点，同时不断开客户端的 ***SSE***（*Server-Sent Events*）*token* 流。

---

## 1. 解析基础与输入变量

将 *serving* 集群分离为独立的 *Prefill* 与 *Decode* 池解锁了各自独立的扩展能力——但也立刻引出了核心的容量规划问题：**给定目标工作负载与严格 *SLOs*，应当配置多少张 *Prefill* GPU（$N_P$）和多少张 *Decode* GPU（$N_D$），以及最优的 $N_P : N_D$ 比例是多少？** 过度配置 $N_P$ 会让昂贵的 *Tensor Cores* 空闲等待提示词，同时 *Decode* 队列却溢出了 *KV VRAM*；配置不足的 $N_P$ 会造成排队积压从而炸掉 *TTFT*；而真实业务从对话转向 *RAG* 或智能体编程时，最优 $N_P : N_D$ 比例更是可以翻转**接近两个数量级**。

为了严谨地测算分离式集群规模，需将**工作负载需求参数**、**实证基准测试的硬件能力**与 ***SLO* 约束**清晰拆分：

### A. 工作负载参数
* $\lambda$：目标峰值请求到达率（$\text{requests/s}$）。
* $L_{\text{in}}, L_{\text{out}}$：提示词输入长度与生成输出长度的随机变量（均值为 $\bar{L}_{\text{in}}, \bar{L}_{\text{out}}$，平方变异系数为 $C_{\text{in}}^2 = \sigma_{\text{in}}^2 / \bar{L}_{\text{in}}^2$）。
* $\rho \in [0, 1)$：有效的**前缀缓存命中率**（输入 *token* 中 *KV* 状态已在缓存中预热并跳过 *Prefill* 计算的比例）。
  * 有效未缓存 *prefill* 长度：$\bar{L}_{\text{eff}} = (1 - \rho)\,\bar{L}_{\text{in}}$。

### B. 实证基准测试的硬件能力（在 *SLOs* 约束下）
* $R_P$：在配置的 *Prefill* 并行度 $(TP_P, PP_P)$ 下测得的每 *Prefill* GPU 持续 ***Prefill goodput***（$\text{prefill tokens/s/GPU}$），使得中位数/*P95* 提示词能在 $\text{SLO}_{\text{TTFT}}$（扣除暴露的 *KV* 传输延迟 $T_{\text{exposed\_kv}}$ 后）的计算预算内完成。
* $R_D(B^*)$：在**步长耗时满足 $\text{SLO}_{\text{ITL}}$ 的最大 *batch size* $B^*$** 下，每 *Decode* GPU 的持续 ***Decode goodput***（$\text{output tokens/s/GPU}$）：
  $$T_{\text{step}}(B^*) \le \text{SLO}_{\text{ITL}} \implies R_D(B^*) = \frac{B^*}{T_{\text{step}}(B^*)}$$
  *关键物理约束：* 随着 *batch size* $B$ 增大，单请求 *ITL* 起初缓慢上升（权重读取被 $B$ 摊销），一旦 *KV cache* 读取开始主导 *HBM* 带宽便呈线性攀升。$B^*$ 正是 $T_{\text{step}}(B^*)$ 触及 $\text{SLO}_{\text{ITL}}$（例如 25–30 ms）的拐点/边界。
* $\text{VRAM}_{\text{KV\_per\_GPU}}$：每张 *Decode* GPU 专用于 *PagedAttention KV* 块的可用 *HBM*（总 *HBM* 减去模型权重、激活工作区与 *CUDA context* 开销）。

### C. 目标利用率余量（$\eta_P, \eta_D$）
在随机到达（泊松/突发流量）下，让任何排队系统在 $\eta = 100\%$ 利用率下运行都会令排队等待时间 $W_q \to \infty$。因此必须预留余量因子 $\eta_P, \eta_D \in (0, 1)$。

---

## 2. 推导 *Prefill-to-Decode* 比例（$N_P : N_D$）

### 第一步：稳态 *Token* 守恒

每个到达的请求都会产生两条必须以 $\ge \lambda$ 速率排空的独立 *token* 流：

$$\text{Prefill 需求速率：} \quad \Lambda_P = \lambda \cdot (1 - \rho) \cdot \bar{L}_{\text{in}} \quad [\text{tokens/s}]$$

$$\text{Decode 需求速率：} \quad \Lambda_D = \lambda \cdot \bar{L}_{\text{out}} \quad [\text{tokens/s}]$$

### 第二步：$N_P$ 与 $N_D$ 的算力 / 带宽下界

为了在目标利用率 $\eta_P$ 与 $\eta_D$ 内持续消化 $\Lambda_P$ 与 $\Lambda_D$：

$$N_P = \left\lceil \frac{\lambda \cdot (1 - \rho) \cdot \bar{L}_{\text{in}}}{\eta_P \cdot R_P} \right\rceil$$

$$N_D^{\text{bw}} = \left\lceil \frac{\lambda \cdot \bar{L}_{\text{out}}}{\eta_D \cdot R_D(B^*)} \right\rceil$$

*（注：$N_P$ 与 $N_D$ 随后必须向上取整为各自实例并行度 $TP_P \cdot PP_P$ 与 $TP_D \cdot PP_D$ 的整数倍。）*

### 第三步：*Decode KV* 显存容量下界（$N_D^{\text{mem}}$）

*Decode* GPUs 往往**先撞上 *HBM* 容量瓶颈，再撞上 *HBM* 带宽瓶颈**——尤其是在长上下文工作负载（$L_{\text{in}} = 32\text{k}$）下，每条活跃 *decode* 序列都要在数秒内霸占数吉字节的 *KV cache*！

根据 ***Little's Law***，*Decode Pool* 中的平均并发活跃请求数等于到达率乘以每个请求在 *Decode* 中的平均驻留时间（$\bar{T}_{\text{decode}}$）：

$$N_{\text{conc}} = \lambda \cdot \bar{T}_{\text{decode}} = \lambda \cdot \left(\bar{L}_{\text{out}} \cdot \text{ITL}_{\text{avg}}\right)$$

例如，若 $\lambda = 20\text{ req/s}$ 且每个请求以 $\text{ITL}_{\text{avg}} = 25\text{ ms}$ 生成 $\bar{L}_{\text{out}} = 800$ 个 *token*，则每个请求占用 *Decode HBM* 长达 $20\text{ s}$，意味着必须有 $N_{\text{conc}} = 20 \times 20 = 400$ 个活跃 *KV caches* 同时常驻 *HBM*。在 *Decode* 的生命周期内，一个平均请求占用的 *KV* 显存涵盖全部提示词 *token* 外加一半的生成 *token*（$\bar{L}_{\text{in}} + \frac{1}{2}\bar{L}_{\text{out}}$），再乘以前缀缓存保留缓冲因子 $\gamma_{\text{cache}} \ge 1$（例如 $\gamma_{\text{cache}} = 1.25$ 以留存热前缀）：

$$N_D^{\text{mem}} = \left\lceil \frac{\gamma_{\text{cache}} \cdot \lambda \cdot \bar{L}_{\text{out}} \cdot \text{ITL}_{\text{avg}} \cdot \left(\bar{L}_{\text{in}} + \frac{1}{2}\bar{L}_{\text{out}}\right) \cdot \text{KV}_{\text{bytes/tok}}}{\text{VRAM}_{\text{KV\_per\_GPU}}} \right\rceil$$

因此，真实所需的 *Decode* GPU 数量是带宽下界与显存容量下界两者的最大值：

$$N_D = \max\!\Big(N_D^{\text{bw}},\; N_D^{\text{mem}}\Big)$$

### 第四步：最优 *Prefill-to-Decode* 比例

当 *Decode* 处于带宽受限时（$N_D = N_D^{\text{bw}}$），$\lambda$ 干净地消去，揭示出核心的 ***P/D* 比例方程**：

$$\frac{N_P}{N_D} = \underbrace{\frac{(1 - \rho) \cdot \bar{L}_{\text{in}}}{\bar{L}_{\text{out}}}}_{\text{工作负载比例}} \times \underbrace{\frac{\eta_D \cdot R_D(B^*)}{\eta_P \cdot R_P}}_{\text{硬件效率比例}}$$

而当 *Decode* 处于显存容量受限时（$N_D = N_D^{\text{mem}}$），$\lambda$ 同样消去，表明长上下文 *KV* 留存会推高 $N_D$ 并将 $N_P / N_D$ 比例向下拉回！

### 第五步：排队论与尾延迟修正（$\eta_P$ vs. $\eta_D$）

为什么不能简单地将 $\eta_P = \eta_D = 0.95$？根据 ***Kingman* M/G/1 排队近似**，期望排队等待时间 $W_q$ 按如下规律缩放：

$$W_q \approx \left(\frac{\eta}{1 - \eta}\right) \cdot \left(\frac{C_a^2 + C_s^2}{2}\right) \cdot \bar{S}_{\text{service}}$$

注意此方程中的两个乘法陷阱：首先，$\frac{\eta}{1 - \eta}$ 随着利用率 $\eta \to 1$ 呈双曲线爆炸（将 $\eta$ 从 $0.70$ 推到 $0.95$ 会使排队等待暴涨 **8.1 倍**）；其次，每当流量突发到达（$C_a^2$）或请求执行时间差异巨大（$C_s^2$）时，$C_a^2 + C_s^2$ 会大幅放大等待时间：

* ***Prefill* 具有极端的服务时间方差（$C_s^2 \gg 1$）：** 提示词长度从 100 个 *token*（约 8 ms）跨度到 64,000 个 *token*（约 5,000 ms）。单个 64k 提示词就像一辆慢速卡车堵在单车道公路上，把后面所有小提示词卡住数秒——除非将 $\eta_P$ 保持保守（**$\eta_P \approx 0.60\text{–}0.75$**），或者将长提示词分流到专用的长上下文 *prefill* 车道。
* ***Decode* 具有极低的单步方差（$C_s^2 \ll 1$）：** *Continuous Batching* 将每次迭代步平滑在约 20–30 ms 左右，从而允许更高的可持续利用率（**$\eta_D \approx 0.80\text{–}0.85$**）而不会击穿 *P99 ITL*。

---

## 3. 工作负载区态对比：流量如何翻转 *P/D* 比例

让我们将推导出的方程应用到一个具体的生产基准上：在同构或匹配的 **H100-SXM（80 GB）** / **H200（141 GB）** 参考配置上运行 **Llama-3.1-70B（*FP8*）**：
* 模型权重（*FP8*）：总计约 70 GB $\implies$ 在 H100 上以 $TP=4$（总 *HBM* 320 GB）运行时，每 GPU 约 17.5 GB 权重 + 约 5 GB 工作区 $\implies \text{VRAM}_{\text{KV\_per\_GPU}} \approx 57.5\text{ GB/GPU}$。
* *KV Cache* 大小（*GQA* $n_{\text{kv}}=8$，*FP8 KV*）：$160\text{ KB/token}$（`0.00016 GB/token`）。
* 实测 *Prefill* 容量：$R_P = 12,000\text{ prefill tok/s/GPU}$（典型提示词满足 $\text{TTFT} \le 500\text{ ms}$）。
* 实测 *Decode* 容量（在 $B^* = 48$/GPU、$\text{ITL}_{\text{avg}} = 25\text{ ms} \le 30\text{ ms SLO}$ 下）：$R_D = \frac{48}{0.025} = 1,920\text{ output tok/s/GPU}$。
* 目标余量：$\eta_P = 0.70$，$\eta_D = 0.80$。
* 硬件效率比例：$\frac{\eta_D \cdot R_D}{\eta_P \cdot R_P} = \frac{0.80 \times 1920}{0.70 \times 12000} = \frac{1536}{8400} \approx \mathbf{0.183}$。
* 目标流量：$\lambda = 20\text{ req/s}$。

| 工作负载区态 | $\bar{L}_{\text{in}}$ | $\bar{L}_{\text{out}}$ | 前缀命中 ($\rho$) | 有效 $\bar{L}_{\text{eff}}$ | $\Lambda_P$ (tok/s) | $\Lambda_D$ (tok/s) | $N_P$ (GPUs) | $N_D^{\text{bw}}$ / $N_D^{\text{mem}}$ | 最优 $N_P : N_D$ | 主导瓶颈 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. 交互式对话（*Chat*）** | 400 | 800 | 0.10 | 360 | 7,200 | 16,000 | **1** *（最少 1 实例）* | **11** / 1 | **~1 : 12** *（0.08 : 1）* | ***Decode* 带宽**（$L_{\text{in}} \ll L_{\text{out}}$） |
| **B. *RAG* / 文档摘要** | 16,000 | 300 | 0.25 | 12,000 | 240,000 | 6,000 | **29** | **4** / 1 | **~7 : 1** | ***Prefill* 算力**（$L_{\text{in}} \gg L_{\text{out}}$） |
| **C1. 智能体编程（无前缀缓存）** | 24,000 | 400 | 0.00 | 24,000 | 480,000 | 8,000 | **58** | **6** / 2 | **~10 : 1** | **极端 *Prefill* 算力** |
| **C2. 智能体编程（启用前缀缓存）** | 24,000 | 400 | **0.80** | **4,800** | **96,000** | 8,000 | **12** | **6** / 2 | **~2 : 1** | **均衡**（前缀缓存将 $N_P$ 削减了 $5\times$！） |
| **D. 长上下文多轮推理** | 64,000 | 4,000 | 0.75 | 16,000 | 320,000 | 80,000 | **39** | 53 / **63** | **~1 : 1.6** | ***Decode KV VRAM***（$N_D^{\text{mem}} > N_D^{\text{bw}}$！） |

### 从表格中提炼的关键工程洞察

1. **80 倍的比例剧烈摆动（*Chat* vs. *RAG*）：** 从交互式对话（$1:12$）切换到 *RAG*（$7:1$），所需的 $N_P : N_D$ 比例变动了 **约 84 倍**。静态共置或僵化固定比例的集群根本无法在不造成灾难性利用率低下的情况下同时服务这两种负载。
2. **前缀缓存是集群规模测算的乘数杠杆：** 在智能体编程（C1 vs. C2）中，将前缀缓存命中率 $\rho$ 从 $0\%$ 提高到 $80\%$，在完全相同的吞吐下将所需的 *Prefill* GPUs 从 **58 张骤降至 12 张**，直接省下 46 张 H100 GPU！
3. **长上下文推理撞上显存墙（区态 D）：** 在 $\bar{L}_{\text{in}} = 64\text{k}, \bar{L}_{\text{out}} = 4\text{k}$ 时，*Decode* 仅按带宽需要 $N_D^{\text{bw}} = 53$ 张 GPU，*然而*同时容纳 $20 \times (4000 \times 0.025) = 2,000$ 个并发请求（每个约占 $10.5\text{ GB}$ *KV*）需要约 $21\text{ TB}$ 的 *KV VRAM*——迫使配置 **$N_D^{\text{mem}} = 63$ 张 H100 GPUs**（或者将 *Decode Pool* 切换为 **H200 141 GB** GPU，它将 $\text{VRAM}_{\text{KV\_per\_GPU}}$ 从 $57.5\text{ GB}$ 翻倍至 $118.5\text{ GB}$，直接将 $N_D^{\text{mem}}$ 砍半至 **31 张 H200 GPUs**！）。

---

## 4. 解析容量规划流水线

```mermaid
flowchart TD
    Workload["工作负载遥测 (lambda, L_in 分布, L_out 分布, 前缀命中 rho)"] --> Demand["计算 Token 需求速率 (Lambda_P, Lambda_D, N_conc)"]
    Bench["硅片基准测试 (R_P, B* 下的 R_D, VRAM_KV, T_exposed_kv)"] --> Caps["确定 TTFT 与 ITL SLOs 下的单 GPU 容量"]
    SLOs["SLO 目标 + Kingman 排队余量 (eta_P, eta_D)"] --> Caps

    Demand --> PrefillEq["Prefill 测算: N_P = ceil(Lambda_P / (eta_P * R_P))"]
    Caps --> PrefillEq

    Demand --> DecodeBW["Decode 带宽测算: N_D_bw = ceil(Lambda_D / (eta_D * R_D))"]
    Caps --> DecodeBW

    Demand --> DecodeMem["Decode KV 容量测算: N_D_mem (Little's Law * KV_bytes)"]
    Caps --> DecodeMem

    DecodeBW --> MaxD["N_D = max(N_D_bw, N_D_mem)"]
    DecodeMem --> MaxD

    PrefillEq --> Ratio["向上取整为 TP*PP 倍数 -> 最优比例 N_P : N_D 与 SKU 选型"]
    MaxD --> Ratio
```

---

## 5. 动态角色切换与弹性资源池重平衡

真实生产集群面临**昼夜交替与突发性的区态漂移**：夜间以批量 *RAG* 流水线为主，而工作时间则由交互式对话与智能体编程激增。同时为 $N_P$ 与 $N_D$ 各自按峰值预留容量会浪费 30–50% 的集群开支。

现代分离式控制平面（*NVIDIA Dynamo Planner*、*Splitwise Mixed/Elastic Pools*、*SGLang Router*）通过 **零冷启动动态角色切换（*Zero-Cold-Start Dynamic Role-Switching*）** 解决这一难题：

### 为何角色切换如此之快（毫秒级 vs. 分钟级）

从 S3/NVMe 将 70B–671B 模型 *checkpoint*（`safetensors`）加载进 GPU *HBM* 需要 **30–180 秒**（冷启动）。然而，*Prefill* 与 *Decode* 实例在 GPU *HBM* 中持有**完全相同的模型权重**（`state_dict`）！将一个 *Decode* 工作节点转化为 *Prefill* 工作节点（或反之）需要**零权重重新加载**——仅仅需要在内存中重新配置调度器模式、*CUDA Graph batch* 形状以及 *KV* 块分配器预留空间。

### 分步弹性重平衡协议

1. **持续遥测采集（1–5 秒窗口）：**
   规划器监控：
   * *Prefill* 压力：待处理未缓存 *prefill tokens*（$Q_P$）、*P95*/*P99 TTFT* 对比 $\text{SLO}_{\text{TTFT}}$。
   * *Decode* 压力：活跃 *KV* 块利用率（$U_{\text{KV}}$）、活跃 *batch size* $B / B^*$、*P95*/*P99 ITL* 对比 $\text{SLO}_{\text{ITL}}$。
2. **不均衡检测与滞回控制（*Hysteresis*）：**
   假设早间 *RAG* 流量推高了 *Prefill* 队列 $Q_P$，且 $\text{TTFT}_{P99} > 0.85 \cdot \text{SLO}_{\text{TTFT}}$，而 *Decode Pool* 报告 $U_{\text{KV}} = 35\%$ 且 $\text{ITL}_{P99} = 14\text{ ms} \ll 30\text{ ms}$。为防止震荡（*flapping*），滞回控制要求不均衡持续例如 $30\text{ s}$，并校验移除 $k$ 台 *Decode* 实例后剩余 *Decode* 的 $U_{\text{KV}} < 75\%$。
3. **目标 *Decode* 实例（$D_k$）的优雅排空（*Graceful Drain*）：**
   * 控制平面将 $D_k$ 置为 `DRAINING` 状态；*Smart Router* 立即停止向 $D_k$ 分配新的 *KV* 预留。
   * $D_k$ 完成当前活跃的 *decode* 请求直到遇到 `EOS`（通常耗时 2–10 秒）。
   * **长尾序列迁移（可选）：** 如果仍有 1–2 条超长序列在排空超时（例如 10 s）后滞留在 $D_k$ 上，$D_k$ 可通过 *GPUDirect RDMA* 将它们的活跃 *KV* 块迁移至对等 *Decode* 节点 $D_j$，在不中断客户端连接的情况下无缝迁移实时 *SSE* 流！
4. **原地角色重配置（$D_k \to P_{\text{new}}$）：**
   * $D_k$ 清空其 *Decode KV arena*，将本地调度器策略更新为 `PREFILL_MODE`（高 `max_num_batched_tokens`、启用 *chunked prefill*、瞬时 *KV* 环形缓冲区），并注册其 *NIXL*/*RDMA* 发送端节点。
   * **切换延迟：** 约 50–500 ms（无模型重载！）。
5. **异构注意事项与溢出池模式：**
   如果 *Decode Pool* 使用低算力 GPU（如 `L40S`）而 *Prefill* 使用 `H100`，`L40S` 在 32k 提示词上无法匹配 `H100` 的 *TTFT*。在异构集群中，运维者通常采取以下两种做法之一：
   * 保留一小部分 **弹性同构池**（例如 15–20% 的 `H100`/`H200` 节点）在 *P* 与 *D* 间自由切换角色，而专职基线容量保持固定；或者
   * 在 *prefill* 峰值期间仅将**短提示词**（$L_{\text{in}} \le 1024$）路由给溢出的 `L40S` 工作节点，同时把 `H100` 留给长提示词。

```mermaid
sequenceDiagram
    autonumber
    participant Tel as "遥测聚合器"
    participant Plan as "动态池规划器"
    participant Router as "Smart Router"
    participant DecK as "Decode 节点 D_k (目标)"
    participant DecJ as "对等 Decode 节点 D_j"
    participant PrePool as "Prefill Pool"

    Note over Tel,PrePool: 工作负载从 Chat (L_out 为主) 漂移至 RAG (L_in 为主)
    Tel->>Plan: 上报: Prefill TTFT_P99 = 460ms (逼近 500ms SLO), Decode U_KV = 32%
    Plan->>Plan: 评估规模方程 + 滞回控制 (持续 30s) -> 将 1 台节点从 D 切为 P
    Plan->>Router: 将 Decode 节点 D_k 标记为 DRAINING (停止新的 KV 准入)
    
    loop 活跃序列排空 (0 至 10s)
        DecK->>Router: 完成正在进行的 decode tokens -> 流式发往客户端
    end

    alt 长尾请求超过排空超时 (10s)
        Plan->>DecK: 通过 RDMA 将剩余 2 个请求迁移至对等节点 D_j
        DecK->>DecJ: GPUDirect RDMA_WRITE (活跃 KV 块 + token 位置)
        Router->>DecJ: 将 SSE 流路由重新绑定至 D_j
    end

    DecK-->>Plan: 活跃请求数 = 0 (排空完成)
    Plan->>DecK: 重配置角色: DECODE -> PREFILL (权重保留在 HBM, 重置调度器)
    DecK->>DecK: 切换为 Prefill 块预算 + NIXL TX 模式 (~200 ms)
    DecK-->>Router: 将端点注册为健康的 PREFILL 工作节点
    Router->>PrePool: 跨扩容后的 Prefill Pool 重均衡提示词分发 -> TTFT 降至 210ms
```

---

> **页面导航：** [上一篇：04 — 分布式 MoE 系统工程](./04-distributed-moe-systems-engineering.md) | [关卡 9 目录](./README.md) | [文档根目录](../../README.md)
