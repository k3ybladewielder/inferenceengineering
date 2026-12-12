# 04. 推理 *Unit Economics*

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：*Spot* 编排与高可用韧性](./03-spot-orchestration-and-resilience.md) | **主题 04 / 05** | [下一篇：多租户治理 →](./05-multi-tenant-governance.md)

---

在生产环境中运行 AI 模型成本高昂，准确为 *tokens* 定价需要理解每颗 GPU 的物理硬件极限。本章从第一性原理出发，推导出每百万输入与输出 *tokens* 的精确成本，解释为何输出 *tokens* 的成本比输入 *tokens* 高出 3×–10×，以及 *batch size* 与 GPU 硬件选型如何决定盈利能力。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个金融、硬件与数学术语：

### A. 财务与利用率指标（*FinOps*）
* ***FinOps* 与 *Unit Economics*（`$/1M tokens`）：** 云财务运营——度量并优化生产 1,000,000 个输入或输出 *tokens* 所需精确美元成本的实践。
* **$C_{\text{gpu}}$ 与 $C_{\text{sec}}$（GPU 成本与 *CapEx* 折旧）：** $C_{\text{gpu}}$ 是每颗 GPU 的全口径小时成本（`$/hr`），既可以是云厂商租用价格，也可以是将硬件采购成本（***CapEx* 折旧**）、电力、散热与网络按 3 年生命周期摊销的结果。$C_{\text{sec}} = C_{\text{gpu}} / 3600$ 为每秒成本。
* **$U_{\text{avg}}$（平均集群占用率 / 昼夜负载系数）：** 在所租用的 GPU 小时中，真正用于服务用户请求的时间比例（0 到 1 之间），扣除了夜间低谷（**昼夜波谷，*diurnal troughs***）、*cold-start* 预热或安全余量所造成的闲置时间。

### B. 模型架构、数值精度与芯片物理特性
* **参数量（$P_{\text{active}}$ vs. $P_{\text{total}}$）与稀疏 *MoE*：** 模型学得的权重。在**稠密（*dense*）**模型中，每个 *token* 都会执行全部参数（$P_{\text{active}} = P_{\text{total}}$）。在**稀疏 *Mixture-of-Experts*（*MoE*）**模型中，每个 *token* 仅运行一部分“专家”权重（$P_{\text{active}} \ll P_{\text{total}}$），但全部 $P_{\text{total}}$ 权重依然必须装入 *VRAM*。
* **精度与每参数字节数（$b_w$）：** 在精度、速度与显存节省之间权衡的数值格式：***FP16*/*BF16***（$b_w = 2\text{ bytes}$）、***FP8*/*INT8***（$b_w = 1\text{ byte}$）以及 ***FP4*/*INT4*/*NVFP4***（$b_w = 0.5\text{ bytes}$）。**稀疏性（*Sparsity*）**（2:4 结构化稀疏）跳过零权重以使理论 *TFLOPS* 翻倍。
* ***Transformer* 维度（$L, d_{\text{model}}, n_q, n_{\text{kv}}, d_h$）：** $L$ 为层数；$d_{\text{model}}$ 为隐藏向量宽度；$n_q$ 与 $n_{\text{kv}}$ 分别为查询（Query）与 Key/Value 注意力头数（***GQA***，*Grouped-Query Attention*，通过设置 $n_{\text{kv}} < n_q$ 来压缩 *KV Cache*）；$d_h$ 为每个注意力头的维度宽度。
* **$\Phi_{\text{peak}}$（峰值算力）与 $\beta_{\text{HBM}}$（峰值显存带宽）：** $\Phi_{\text{peak}}$ 是 GPU *Tensor Core* 的最高数学运算速度（*TFLOPS* = 每秒万亿次浮点运算）。$\beta_{\text{HBM}}$ 是数据从高带宽显存（*HBM*）搬运至计算核心的速率（TB/s）。
* **算术强度（*Arithmetic Intensity*）与脊点（*Ridge Point*）：** **算术强度**是每读取一字节内存所执行的数学运算次数（`FLOPs/byte`）。**脊点**（$\Phi_{\text{peak}} / \beta_{\text{HBM}}$，在现代 GPU 的 *FP8* 下约为 300–600 FLOPs/byte）是工作负载从 ***memory-bandwidth-bound***（受限于 $\beta_{\text{HBM}}$）过渡到 ***compute-bound***（受限于 $\Phi_{\text{peak}}$）的临界阈值。
* ***MFU*（$\eta_{\text{MFU}}$）与 *MBU*（$\eta_{\text{MBU}}$）：** ***Model FLOPs Utilization*** 是实际达到的 $\Phi_{\text{peak}}$ 比例；***Model Bandwidth Utilization*** 是实际达到的 $\beta_{\text{HBM}}$ 比例。

### C. 推理阶段、批处理与多 GPU 扩展
* ***Prefill* vs. *Decode*：** ***Prefill*** 通过大型矩阵-矩阵乘法（***GEMMs***）与**因果注意力（*causal attention*）**（包含 $QK^T$ 与 $PV$ 矩阵，并使用**因果掩码 *causal masking*** 使 *tokens* 仅关注先前 *tokens*，由 ***FlashAttention-3*** 加速）并行处理全部输入 *prompt tokens*。***Decode*** 逐个生成输出 *tokens*，每一步都必须从 *HBM* 读取全部模型权重与 ***KV Cache***（每条长度为 $S$ 的序列占用 $K_{\text{seq}}(S)$ 字节）。
* **混布（*Colocated*）vs. 分离式（*Disaggregated*）*Serving* 与 *Chunked Prefill*：** ***Colocated*** 引擎在同一颗 GPU 上同时运行 *prefill* 与 *decode*；***chunked prefill*** 将长 *prompt* 切分为较小片段并与 *decode* 步交错执行，以限制延迟干扰。***Disaggregated*** *serving* 则将 *prefill* 与 *decode* 物理分离到专用的 GPU 资源池。
* ***Continuous Batching*、$B_{\max}$ 与 *KV* 驻留（“*VRAM* 租金”）：** ***Continuous batching*** 将 $B$ 个活跃 *decode* 请求编组在一起，使昂贵的模型权重读取在单步内由 $B$ 个用户分摊。由于每条活跃流都会将其 *KV Cache* 锁定在 *HBM* 中长达数秒（***KV residency***），总 *VRAM* 容量限制了最大 *batch size* $B_{\max}$。
* ***Tensor Parallelism*（$N_{\text{TP}}$）与 `AllReduce`（$t_{\text{comm}}$）：** 将模型切分至 $N_{\text{TP}}$ 颗 GPU 上。每经过一层，GPU 都必须通过 **`AllReduce`** 集合通信操作同步部分和（通过 ***NVLink*** 耗时微秒级，通过 ***PCIe*** 则耗时毫秒级）。

### D. 延迟 *SLA* 与数据中心 GPU *SKUs*
* ***TTFT*、*ITL*、*P99*、*SLA* 与 *Pareto* 前沿：** ***TTFT*** 是首 *Token* 时间；***ITL*** 是 *Token* 间延迟（相邻输出 *tokens* 之间的 $t_{\text{step}}$）；***P99*** 是第 99 百分位延迟；***SLA*** 是可靠性契约。***Pareto frontier*** 是这样一组最优配置：在不恶化 *ITL* 的前提下，无法进一步降低单位成本。
* ***LoRA Adapters*：** 服务于共享基座模型之上的轻量级微调权重补丁。
* ***GPU SKUs*：**
  * **NVIDIA L40S：** 48 GB 较慢的 ***GDDR6*** 显存（0.864 TB/s），仅支持 *PCIe Gen4*（无 *NVLink*）。
  * **NVIDIA H100 SXM：** 80 GB *HBM3*（3.35 TB/s），900 GB/s *NVLink 4*。
  * **NVIDIA H200 SXM：** 141 GB *HBM3e*（4.80 TB/s），900 GB/s *NVLink 4*。
  * **NVIDIA B200 SXM：** 192 GB *HBM3e*（8.00 TB/s），1,800 GB/s *NVLink 5*，原生支持 ***NVFP4***。

---

## 1. 每百万 *Tokens* 成本的第一性原理数学推导

每一个 LLM *serving* 平台本质上都是在将**租用的 GPU 秒数（$C_{\text{gpu}} / 3600$）**转化为**交付的 *tokens***。由于 LLM 推理包含两个物理特性正交的阶段——**算力受限的 *Prefill***（处理输入 *tokens*）与**显存带宽受限的 *Decode***（生成输出 *tokens*）——单一的混合 *token* 成本会掩盖巨大的利润漏洞。严谨的 *FinOps* 模型必须从芯片物理特性出发，分别推导输入与输出的单位成本。

### 1.1 核心变量与硬件参数

设：
* $C_{\text{gpu}}$：每颗 GPU 的全口径小时价格（$/hr），包含实例租金（或按 3 年生命周期摊销的 *CapEx* 折旧 + 电力/散热/网络成本）除以每节点 GPU 数量。
* $C_{\text{sec}} = \frac{C_{\text{gpu}}}{3600}$：每颗 GPU 的每秒成本（$/s）。
* $\Phi_{\text{peak}}$：目标服务精度（例如 *FP8* 或 *FP16*）下的峰值稠密 *Tensor Core* 计算吞吐量（FLOP/s）。
* $\beta_{\text{HBM}}$：峰值 *HBM* 显存带宽（bytes/s）。
* $P_{\text{active}}$：每 *token* 实际执行的激活参数量（对于稠密模型，$P_{\text{active}} = P_{\text{total}}$；对于稀疏 *MoE*，$P_{\text{active}} \ll P_{\text{total}}$，但 ***VRAM* 容量需求**仍取决于 $P_{\text{total}}$）。
* $b_w$：每个参数的字节数（例如 *BF16*/*FP16* 为 $2\text{ B}$，*FP8*/*INT8* 为 $1\text{ B}$，*FP4*/*INT4* 为 $0.5\text{ B}$）。
* $U_{\text{avg}} \in (0, 1]$：**平均集群占用率 / 昼夜负载系数**——在所租用的 GPU 小时中，真正用于执行客户工作负载、而非处于夜间低谷、*cold-start* 预热或余量缓冲闲置的时间比例。

### 1.2 第一阶段：每百万输入 *Tokens* 成本（*Compute-Bound Prefill*）

在长度为 $S_{\text{in}}$ *tokens* 的 *prompt prefill* 期间，全部 $S_{\text{in}}$ 个 *tokens* 通过大型矩阵-矩阵乘法（`GEMM`）并行执行。在短/中等上下文（$S_{\text{in}} \le 8\text{K}$）下忽略注意力项时，每个 *token* 执行约 $\approx 2 P_{\text{active}}$ 次线性投影 *FLOPs*；而在长上下文下，跨 $L$ 层的因果注意力会额外增加 $4 L d_{\text{model}} S_{\text{in}}$ 次 *FLOPs*（具体而言，$QK^T$ 为 $2 L n_q d_{\text{head}} S_{\text{in}}$，$PV$ 为 $2 L n_q d_{\text{head}} S_{\text{in}}$，受因果掩码影响均摊 $1/2$ $\implies 2 L d_{\text{model}} S_{\text{in}}$）：

$$F_{\text{tok}}(S_{\text{in}}) \approx 2 P_{\text{active}} + 2 L d_{\text{model}} S_{\text{in}}$$

给定实证 **Model FLOPs Utilization（*MFU*）** $\eta_{\text{MFU}} \in (0, 1)$（在 *FlashAttention-3* + *FP8 GEMMs* 上通常为 $0.35\text{–}0.60$），单颗 GPU（或由 $N_{\text{TP}}$ 颗 GPU 组成的 *TP* 组）的可持续 *prefill* 吞吐量为：

$$T_{\text{prefill}} = \frac{N_{\text{TP}} \cdot \Phi_{\text{peak}} \cdot \eta_{\text{MFU}}}{F_{\text{tok}}(S_{\text{in}})} \quad [\text{tokens/s}]$$

计入平均集群占用率 $U_{\text{avg}}$ 后，精确的**每 1,000,000 输入 *tokens* 成本**为：

$$\text{Cost}_{1\text{M, input}} = \frac{10^6 \cdot (N_{\text{TP}} \cdot C_{\text{gpu}})}{3600 \cdot T_{\text{prefill}} \cdot U_{\text{avg}}} = \frac{10^6 \cdot C_{\text{gpu}} \cdot F_{\text{tok}}(S_{\text{in}})}{3600 \cdot \Phi_{\text{peak}} \cdot \eta_{\text{MFU}} \cdot U_{\text{avg}}}$$

*（注：若 $N_{\text{TP}}$ 按完美效率线性扩展，$N_{\text{TP}}$ 会在原始计算成本中相互抵消——不过随着 $N_{\text{TP}}$ 增大，*Tensor Parallel* `AllReduce` 开销会略微拉低 $\eta_{\text{MFU}}$）。*

### 1.3 第二阶段：每百万输出 *Tokens* 成本（*Bandwidth-Bound Decode*）

在活跃 *batch size* 为 $B$、平均上下文长度为 $S = S_{\text{in}} + \frac{S_{\text{out}}}{2}$ 的自回归 *decode* 期间，每一个前向步生成 **$B$ 个 *tokens***，同时需要读取：
1. 激活模型权重：$W_{\text{bytes}} = P_{\text{active}} \cdot b_w$（对于 *MoE*，若 $B$ 较大，会有多个专家同时被激活，因此每步实际读取的有效权重字节数趋近于 $\min(P_{\text{total}}, B \cdot P_{\text{active\_routed}}) \cdot b_w$）。
2. 全部 $B$ 条序列跨 $L$ 层的 *KV Cache*（设 *GQA* 头数为 $n_{\text{kv}}$，头维度为 $d_h$）：
   $$K_{\text{seq}}(S) = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} \cdot S \quad [\text{bytes/sequence}]$$

给定实证 **Model Bandwidth Utilization（*MBU*）** $\eta_{\text{MBU}} \in (0, 1)$（对于合并访存的 *CUDA*/*Triton* *kernels* 通常为 $0.65\text{–}0.85$）以及总 *HBM* 带宽 $N_{\text{TP}} \cdot \beta_{\text{HBM}}$（为简洁忽略微小的 *TP* `AllReduce` 延迟 $t_{\text{comm}}$，或显式加上 $+ t_{\text{comm}}$）：

$$t_{\text{step}}(B, S) = \frac{W_{\text{bytes}} + B \cdot K_{\text{seq}}(S)}{N_{\text{TP}} \cdot \beta_{\text{HBM}} \cdot \eta_{\text{MBU}}} + t_{\text{comm}}(N_{\text{TP}})$$

*（一旦 $B$ 超过硬件算术强度脊点，该耗时将受到算力下界 $\frac{2 B P_{\text{active}}}{N_{\text{TP}} \cdot \Phi_{\text{peak}} \cdot \eta_{\text{MFU}}}$ 的约束）。*

总 *decode* 吞吐量为 $T_{\text{decode}}(B, S) = \frac{B}{t_{\text{step}}(B, S)}$ tokens/s，由此得出精确的**每 1,000,000 输出 *tokens* 成本**：

$$\text{Cost}_{1\text{M, output}}(B, S) = \frac{10^6 \cdot (N_{\text{TP}} \cdot C_{\text{gpu}})}{3600 \cdot T_{\text{decode}}(B, S) \cdot U_{\text{avg}}} = \frac{10^6 \cdot C_{\text{gpu}} \cdot \left(W_{\text{bytes}} + B \cdot K_{\text{seq}}(S)\right)}{3600 \cdot B \cdot \beta_{\text{HBM}} \cdot \eta_{\text{MBU}} \cdot U_{\text{avg}}}$$

*（在单 GPU 或高速 *NVLink* 上满足 $t_{\text{comm}} \approx 0$ 时）。*

### 1.4 完整实战演算：Llama-3.1-70B *FP8* 在 1× H100 SXM vs. 1× H200 SXM

让我们代入 **Llama-3.1-70B** 的真实芯片参数（$P = 70.6\text{B}$，$L = 80$，$n_{\text{kv}} = 8$ *GQA*，$d_h = 128$，*FP8* 权重 $W_{\text{bytes}} = 70.6\text{ GB}$，*FP8 KV Cache* $b_{\text{kv}} = 1\text{ B} \implies$ 每条 4K-*token* 序列占用 $K_{\text{seq}}(4096) = 2 \cdot 80 \cdot 8 \cdot 128 \cdot 1 \cdot 4096 = 671\text{ MB}$）：

假设我们在 **1× NVIDIA H200 SXM** 上运行（141 GB *HBM3e*，$\beta_{\text{HBM}} = 4.8\text{ TB/s}$，$\Phi_{\text{peak}} = 1,979\text{ TFLOPS FP8}$，$C_{\text{gpu}} = \$3.50/\text{hr}$，$U_{\text{avg}} = 0.65$，$\eta_{\text{MFU}} = 0.48$，$\eta_{\text{MBU}} = 0.75$）：

1. **输入成本（$S_{\text{in}} = 4,096$）：**
   * $F_{\text{tok}} = 2(70.6 \times 10^9) + 2(80)(8192)(4096) = 141.2\text{ GFLOP} + 5.37\text{ GFLOP} = 146.6\text{ GFLOP/tok}$。
   * $T_{\text{prefill}} = \frac{1,979,000 \times 0.48}{146.6} = 6,480\text{ tokens/s}$。
   * **$\text{Cost}_{1\text{M, input}}$：**
     $$\frac{10^6 \times \$3.50}{3600 \times 6,480 \times 0.65} = \mathbf{\$0.231\text{ per 1M input tokens}}$$

2. **输出成本（$B = 32$，$S = 4,096$）：**
   * $B=32$ 时的 *KV Cache* 占用：$32 \times 0.671\text{ GB} = 21.47\text{ GB}$（总 *VRAM* 占用 = $70.6 + 21.5 + 3\text{ GB 开销} \approx 95\text{ GB} < 141\text{ GB}$ —— 轻松装入单张 H200！）。
   * 单步耗时：
     $$t_{\text{step}} = \frac{70.6\text{ GB} + 21.47\text{ GB}}{4.8\text{ TB/s} \times 0.75} = \frac{92.07\text{ GB}}{3,600\text{ GB/s}} = 25.58\text{ ms} \quad (\text{每用户} \sim 39\text{ tok/s})$$
   * 总 *decode* 吞吐量：$T_{\text{decode}} = \frac{32}{0.02558} = 1,251\text{ tokens/s}$。
   * **$\text{Cost}_{1\text{M, output}}$：**
     $$\frac{10^6 \times \$3.50}{3600 \times 1,251 \times 0.65} = \mathbf{\$1.196\text{ per 1M output tokens}}$$

在这个具体的单节点计算中，**1M 输出 *tokens* 的成本比 1M 输入 *tokens* 高出 $5.18\times$**（\$1.196 vs. \$0.231）——几乎与商业 API 的定价比例完全一致！

---

## 2. 为何输出 *Tokens* 比输入 *Tokens* 贵 3x–10x

补全 *tokens* 上 3x–10x 的价格倍率并非随意的市场营销策略；它反映了三重叠加的硬件约束。用 PyTorch 的语言来说，处理一条 4,000 *token* 的输入 *prompt* 相当于一次并行的 `[4000, d_model] @ [d_model, d_ffn]` 矩阵乘法，而生成 1,000 个输出 *tokens* 则需要运行 1,000 次顺序的 `[B, d_model] @ [d_model, d_ffn]` 步骤——每一步都要从 *HBM* 重新读取整块数十 GB 的权重矩阵，同时在 *VRAM* 中长期钉住不断增长的 *KV Cache*：

1. **算力 vs. 显存带宽吞吐差距（4x–15x）：**
   在现代数据中心 GPU（H100/H200/B200）上，*FP8* 下的**脊点**（$\Phi_{\text{peak}} / \beta_{\text{HBM}}$）大约为 **300–600 FLOPs/byte**。*Prefill* 运行在脊点之上（跨数千个 *prompt tokens* 同时并行），在 70B 模型上可达 **6,000+ tok/s**。而 *Decode* 在实际交互式 *batch sizes*（$B = 16\text{–}64$，算术强度 $\approx 32\text{–}128$ FLOPs/byte）下运行在脊点远下方，仅产出 **400–1,500 tok/s**。由于成本与交付的 tokens/sec 成反比，*decode* 直接导致每 *token* 消耗 4x–15x 的 GPU 时间。

2. ***KV Cache* 驻留与 *VRAM* 机会成本（“*VRAM* 租金”）：**
   一个输入 *token* 在 ~100–300 ms 内即可完成 *prefill*。相比之下，一条以 40 tok/s 速率生成 $N_{\text{out}} = 1,000$ 个 *tokens* 的输出序列会将自己的 *KV Cache* 页**锁定在稀缺的 *HBM* 中整整 25 秒**。因为总 *HBM* 容量限制了最大 *batch size* $B_{\max}$：
   $$\text{Cost}_{\text{residency}} \propto \text{GB}_{\text{KV}} \times \text{seconds}_{\text{occupied}}$$
   每一条长周期 *decode* 流都在挤占原本可以分摊那 $70\text{ GB}$ 权重读取开销的其他并发租户——降低了可达到的 $B$，从而推高了单位输出成本！

3. **尾部延迟与混布干扰惩罚：**
   在混布式 *serving engines* 中（未启用 *Prefill*/*Decode* 分离），较长的 *decode* *batch* 会挤压新入站 *prefill* 的余量空间，迫使系统要么忍受 *chunked-prefill* 停顿，要么为了守住 *P99 TTFT* 和 *ITL SLO* 而保留额外的闲置副本容量（$U_{\text{avg}} \downarrow$）。

---

## 3. 成本 vs. *Batch Size* vs. 延迟曲线（*Pareto* 前沿）

观察输出成本公式可以揭示一个根本性的张力：

$$\text{Cost}_{1\text{M, output}}(B) \propto \frac{W_{\text{bytes}}}{B} + K_{\text{seq}}(S) \qquad \text{同时} \qquad \text{ITL}(B) = t_{\text{step}}(B) \propto W_{\text{bytes}} + B \cdot K_{\text{seq}}(S)$$

* **低 *Batch*（$B = 1\text{–}4$）：** 极低的 *ITL*（H200 上约 19–22 ms = 每用户 ~45–52 tok/s），但***unit economics* 惨不忍睹**（每 1M 输出 *tokens* 高达 \$7–\$25，因为仅 1–4 个用户承担了每步整整 70.6 GB 的权重读取）。
* **甜蜜点交互式 *Batch*（$B = 16\text{–}64$）：** 权重读取成本骤降 $16\times\text{–}64\times$，而 *KV* 读取开销（$B \cdot 0.67\text{ GB}$）仅使单步耗时增加约 20–40%。*ITL* 仅温和上升（从 20 ms 升至 ~26–35 ms，依然快于人类阅读速度！），而成本却暴跌 **>85%**。
* **高吞吐 *Batch*（$B = 128\text{–}256+$）：** 此时权重读取已被充分摊销，*KV* 读取开始主导 *HBM* 流量（且注意力计算变得显著），将 *ITL* 推高至 **60–150+ ms**（每用户 <15 tok/s），且除非上下文长度 $S$ 很短，否则极易触发 *KV OOM*。单位成本渐近趋平（边际收益递减）。

这形成了几类截然不同的 ***Pareto* 运行区间**：
* **交互式 / 语音智能体 *SLA*（$\text{ITL} \le 25\text{ ms}$）：** 将 $B$ 限制在 $\le 24$，对应高端溢价定价。
* **标准对话 / 编程助手（$\text{ITL} \le 45\text{ ms}$）：** 通过 *continuous batching* 瞄准 $B \approx 32\text{–}64$。
* **离线批处理 / 合成数据 API（$\text{ITL} \le 250\text{ ms}$）：** 将 $B$ 推至 $256+$（通常提供 50% 的 API 批处理折扣）。

---

## 4. 硬件 *SKU* 选型经济学（H100 vs. H200 vs. B200 vs. L40S）

选择按小时租金最低的 GPU（`$/hr`）几乎从未带来最低的**每百万 *tokens* 成本（`$/1M`）**。*SKU* 选型必须匹配模型体积（$W_{\text{bytes}}$）、所需的 *KV* 并发度（$B_{\max}$）以及阶段瓶颈（*FLOPs* vs. *HBM* 带宽）。

| *GPU SKU* | *VRAM* 与显存类型 | 显存带宽（$\beta$） | 峰值 *FP8* 稠密算力 | *NVLink* / 互联 | 典型云价格（$C_{\text{gpu}}$） | 最优 LLM 推理生态位 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S** | 48 GB *GDDR6* | **0.864 TB/s** | 733 TFLOPS（带稀疏 *FP8*: 1,466） | 仅 *PCIe Gen4*（**无 *NVLink***） | **~$1.00 – $1.80 / hr** | 小模型（7B–14B *FP8*）、*LoRA* 多租户、*embeddings*、低并发 *prefill*/批处理。极不适合 70B 高 *batch decode*（需 4× 跨 *PCIe TP* 且带宽极低）。 |
| **NVIDIA H100 SXM** | 80 GB *HBM3* | **3.35 TB/s** | 1,979 TFLOPS | **900 GB/s *NVLink 4*** | **~$2.50 – $3.80 / hr** | ***Prefill* 主力**与 8B–32B *serving*。在合理上下文/*batch* 下跑 70B *FP8* 需要 **TP=2**（单卡 80 GB 在 TP=1 下仅余约 9 GB *KV*）。 |
| **NVIDIA H200 SXM** | **141 GB *HBM3e*** | **4.80 TB/s** (+43%) | 1,979 TFLOPS | **900 GB/s *NVLink 4*** | **~$3.20 – $4.50 / hr** | **70B–120B *Decode* 冠军。** 为 70B *FP8* 省去 TP=2（单卡即留出 ~70 GB *KV*！），仅高出 ~20% 时薪却带来 +43% *decode* 速度 -> 相比 H100 **每百万输出 *tokens* 成本降低约 30–40%**。 |
| **NVIDIA B200 SXM** | **192 GB *HBM3e*** | **8.00 TB/s** (+139%) | **~4,500 TFLOPS *FP8***（~9,000 TFLOPS *FP4*） | **1,800 GB/s *NVLink 5*** | **~$5.50 – $8.50 / hr** | **前沿 *MoE*（400B–671B）与 *FP4 Decode*。** 2.4× *HBM* 带宽 + 原生 *NVFP4* 将权重字节数（$W_{\text{bytes}}$）减半，提供比 H100 高约 2.5–4× 的 tokens/sec -> 在高 *batch* 下每百万 *tokens* 成本击败 H100。 |

### 4.1 为何 L40S 尽管时薪便宜却在 70B *Decode* 上惨败

假设有人试图通过跨 **2× L40S**（$2 \times \$1.40 = \$2.80/\text{hr}$，共 96 GB *VRAM*，聚合 1.73 TB/s *GDDR6*，无 *NVLink*）运行 70B *FP8* 来省钱，对比 **1× H200**（\$3.50/hr，141 GB *HBM3e*，4.8 TB/s）：
* **2× L40S** 的显存带宽比 H200 **低 2.77×**，仅剩下约 25 GB 总 *KV Cache*（H200 上为 70 GB），*而且*还要承受 *PCIe* `AllReduce` 同步惩罚（每层 ~15–25 µs × 160 次 `AllReduce` = 每个 *token* 凭空浪费 2.4–4.0 ms！）。
* 结果：1× H200 产出的输出 tokens/sec 是 2× L40S 的 **~3×**，而小时成本仅高出 25%——这意味着**H200 的每百万 *tokens* 成本比 L40S 便宜 2 倍以上**！

反过来，对于 **Llama-3-8B *FP8*** 模型（8 GB 权重，极低的 *KV* 占用），1× L40S 以 \$1.40/hr 的价格即可提供 H100 约 45% 的算力（而价格仅为约 40%），并能容纳 40 GB 的 *KV Cache*/*LoRA adapters*——这使得 L40S 在小模型与 *embeddings* 场景极具竞争力。

---

## 5. *Unit Economics* 模型与 *Batch* 摊销图示

### 5.1 *Unit Economics* 成本拆解模型

```mermaid
flowchart TD
    GPU["GPU 小时成本 (C_gpu / 3600)"] --> OCC["除以集群占用率 (U_avg: 0.40 - 0.75)"]
    OCC --> EFF["有效 $/GPU-sec"]

    EFF --> PRE["Prefill 成本路径 (算力受限)"]
    EFF --> DEC["Decode 成本路径 (HBM 带宽 + KV 驻留)"]

    PRE --> P_MATH["T_prefill = (Peak_FLOPS * MFU) / (2 * P_active + Attn_FLOPS)"]
    P_MATH --> IN_COST["$/1M 输入 Tokens (70B FP8 约 $0.15 - $0.30)"]

    DEC --> D_MATH["t_step = (Weight_Bytes + B * KV_seq) / (HBM_BW * MBU)"]
    D_MATH --> KV_CAP["VRAM 上限约束最大 Batch B_max"]
    KV_CAP --> D_TPUT["T_decode = B / t_step"]
    D_TPUT --> OUT_COST["$/1M 输出 Tokens (约 $0.80 - $2.50，为输入的 3x-10x)"]
```

### 5.2 每百万输出 *Tokens* 成本 vs. *Batch Size*（1× H200 上的 Llama-3.1-70B *FP8*，$S=4096$）

```mermaid
xychart-beta
    title "输出成本 ($ / 1M Tokens) vs. 活跃 Batch Size (1x H200, S=4096, U_avg=0.65)"
    x-axis "活跃 Batch Size (B)" [1, 4, 8, 16, 32, 64, 96]
    y-axis "成本 ($ / 1M 输出 Tokens)" 0 --> 32
    bar [29.4, 7.6, 3.9, 2.1, 1.2, 0.75, 0.61]
    line [29.4, 7.6, 3.9, 2.1, 1.2, 0.75, 0.61]
```

*（在这些 batch sizes 下对应的单用户 ITL 从 $B=1$ 时的 **19.8 ms** 增长至 $B=8$ 时的 **21.1 ms**、$B=32$ 时的 **25.6 ms**、$B=64$ 时的 **31.5 ms** 以及 $B=96$ 时的 **37.5 ms**，直观说明了为何 $B=32\text{–}64$ 能在保持流畅流式输出的同时捕获 95% 的成本降幅）。*

### 5.3 跨并发租户的 *Continuous Batching* 摊销机制

```mermaid
sequenceDiagram
    participant T1 as "租户 1 流 (KV=0.67GB)"
    participant T2 as "租户 2..31 流"
    participant T32 as "租户 32 流 (KV=0.67GB)"
    participant Sched as "Continuous Batch 调度器"
    participant HBM as "GPU HBM3e (4.8 TB/s)"
    participant TC as "Tensor Cores"

    Note over T1,T32: "KV 池中有 32 个并发 Decode 请求处于活跃状态"
    Sched->>HBM: "单次 Decode 步: 仅加载一次 70.6 GB 权重 + 21.5 GB KV"
    HBM-->>TC: "在 25.6 ms 内流式传输 92.1 GB (MBU=75%)"
    TC-->>Sched: "同时产出 32 个输出 Tokens (1,251 tok/s)"

    par 在同一步内向每个租户交付 1 个 Token
        Sched-->>T1: "输出 token (ITL = 25.6ms, 权重成本由 32 方分摊)"
        Sched-->>T2: "输出 tokens 2..31 (权重成本由 32 方分摊)"
        Sched-->>T32: "输出 token (ITL = 25.6ms, 权重成本由 32 方分摊)"
    end

    Note over Sched: "若 1 个租户占用 64K 上下文 (10.7GB KV)，B_max 萎缩 -> 其余租户单 token 成本上升"
```

---

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：*Spot* 编排与高可用韧性](./03-spot-orchestration-and-resilience.md) | **主题 04 / 05** | [下一篇：多租户治理 →](./05-multi-tenant-governance.md)
