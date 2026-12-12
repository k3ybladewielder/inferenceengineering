# 05. 多租户治理（*Multi-Tenant Governance*）

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：推理 *Unit Economics*](./04-inference-unit-economics.md) | **主题 05 / 05**

---

当多个团队或付费客户共享同一个 AI 集群时，平台必须防止任何单一用户霸占 GPU 显存、拖慢他人速度、窥探其他用户的缓存数据，或者产生未被计费的算力开销。本章涵盖如何精确统计每一类 *token*、实施公平的 *rate limiting* 与 GPU 调度隔离，以及构建一条绝不会拖慢实时推理的可靠计费流水线。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个治理、调度、安全与计费术语：

### A. 多租户、认证与 *Token* 计量分类法
* **多租户平台（*Multi-Tenant Platform*）与租户（*Tenant*）：** 同时服务多个独立团队、产品或外部客户（**租户**）的共享推理集群。
* ***AuthN*（身份认证）、*API Key*、*JWT* 与 *ACL*：** ***AuthN*** 使用 ***API Key*** 或 ***JWT*（*JSON Web Token*）**验证调用者身份；***ACL*（访问控制列表）**强制约束该租户被允许调用哪些模型或 *adapters*。
* ***Token* 成本类别：** 由于不同 *tokens* 消耗的 GPU 资源差异悬殊，治理体系将其分开归类：
  * **未缓存 *Prompt Tokens*（$N_{\text{in, miss}}$）：** 需要执行完整并行 *prefill* 矩阵运算（***GEMMs***）并向 *HBM* 写入 *KV Cache* 的新输入 *tokens*。
  * **已缓存前缀 *Tokens*（$N_{\text{in, hit}}$）：** 在 ***Automatic Prefix Caching*（*APC*）**或 ***RadixAttention*** 中命中的重复 *prompt* 前缀，可跳过 *prefill* 计算，仅产生 *KV* 读取开销。
  * **可见补全 *Tokens*（$N_{\text{out, vis}}$）：** 流式返回给用户的生成输出 *tokens*。
  * **推理 / 隐藏 *Tokens*（$N_{\text{out, reason}}$）：** 推理模型（例如 DeepSeek-R1、QwQ）在给出最终答案前于 `<think>...</think>` 块内部生成的思维链 *tokens*；它们消耗完整的 *decode* 带宽与 *VRAM*。
  * **工具调用与语法 *FSM* 掩码：** 由**有限状态机（*FSM*）**语法掩码在每一步限制允许的下一个 *token* 而强制生成的结构化 JSON 输出。
  * **投机采样被拒草稿 *Tokens*（*EAGLE* 头）：** 由快速草稿模型/头猜测、但在验证阶段未通过而被丢弃的候选 *tokens*。
* ***Tokenizer* 差异与 `stream_options: {"include_usage": true}`：** 不同模型将文本拆分为不同数量的 *tokens*（例如 OpenAI 的 `cl100k_base` vs. Llama-3 的 *tokenizer*）。在 ***SSE*（*Server-Sent Events*）**流上传递 `include_usage: true` 会指示 *serving engine* 在流结束时上报权威的 *token* 计数。

### B. 限流与两阶段配额控制
* ***RPM*、*TPM*（*ITPM* / *OTPM* / *Weighted TPM*）与最大并发度：** ***RPM*** 限制每分钟请求数（*Requests Per Minute*）；***TPM*** 限制每分钟 *Tokens* 数（*Tokens Per Minute*，可拆分为输入 ***ITPM*** 与输出 ***OTPM***，或合并为加权 ***Weighted TPM***，其中输出 *tokens* 乘以系数 $\alpha \in [3, 5]$）；***Max Concurrency*** 限制同时处于活跃状态的请求数/*KV tokens*。
* ***Redis*、*Lua*（`EVALSHA`）、令牌桶 / 滑动窗口与 *TTL*：** ***Redis*** 是一个内存键值存储。执行一段 ***Lua* 脚本（`EVALSHA`）**会将配额检查与更新作为单次**原子（*atomic*）**（不可分割的）操作运行，从而消除竞态条件。***TTL*（*Time-To-Live*）**会在 *gateway* 崩溃时自动过期清理泄漏的并发锁。
* **两阶段配额记账与 HTTP `429`：** **第一阶段（预检 *Pre-Flight*）**在将请求转发给 GPU 前先按最坏情况预留 *tokens*（超限调用方直接被 **`429 Too Many Requests`** 与 `Retry-After` 响应头拒绝）；**第二阶段（后检 *Post-Flight*）**根据引擎返回的实际 `usage` 进行对账并退还多余预留额度。
* **保障级（*Guaranteed Tier*）vs. 机会性突发级（*Opportunistic Burst Tier*）：** 付费的基线保障容量（***Guaranteed***）与仅当集群 *KV* 及队列压力较低时才授予的临时额外吞吐（***Burst***）。

### C. 公平调度、*VRAM* 隔离与 *Multi-LoRA*
* ***FCFS* 与队头阻塞（*Head-of-Line / HoL Blocking*）：** **先来先服务（*First-Come, First-Served*）**排队会让单个租户的庞大 *batch* 阻塞排在其后的所有交互式用户（***HoL blocking***）。
* ***Deficit Round Robin*（*DRR*）与虚拟 *Token* 计数器（*VTC*）：** 公平排队调度器，为每个租户维护独立的虚拟子队列，并依据消耗的加权 *token* 工作量（`virtual_work[i] / w_i`）交错准入，使突发流量租户无法饿死交互式租户。
* ***Chunked Prefill*（`max_num_batched_tokens`）：** 将长 *prompt prefill* 切分为有界切片并与 *decode* 步交错执行，以保护其他租户的 *ITL*。
* **每租户 *KV* 块上限与前缀缓存侧信道（`namespace_isolation`）：** 限制单个租户可占用的 *PagedAttention KV* 块数，并用 `(tenant_id, prefix_hash)` 为 *KV* 前缀哈希加盐（*salting*），防止某租户通过测量 *TTFT* 缓存命中加速来探测另一租户是否查询过机密文本或 ***PII*（个人身份信息）**。
* ***S-LoRA* / *Punica* 与 *SGMV Kernels*：** 在单个共享基座模型上托管 50–500 个微调 ***LoRA* *adapters***（$W = W_{\text{base}} + B_i A_i$）的技术。***SGMV*（*Segmented Gather Matrix-Vector/Matrix-Multiply*）** *kernels* 在单次批处理遍历中执行异构租户 *adapters*，由分层 ***LRU*（最近最少使用）**缓存支撑（*VRAM* 中为 `--max-loras`，宿主机 RAM 中为 `--max-cpu-loras`）。

### D. 成本分摊（*Chargeback*）、成本展示（*Showback*）与异步计量
* ***Showback* vs. *Chargeback*、*GL Codes* 与 *ERP*：** ***Showback*** 展示各团队的 *token*/美元消耗以提升透明度；***chargeback*** 则从团队预算、会计总账（***GL***）科目或 ***ERP***/*Stripe* 账单中扣减真实费用。
* **热路径（*Hot Path*）与幂等异步计量：** **热路径**是对延迟敏感的请求主循环；计费写入必须**异步**脱离热路径，且具备**幂等性（*idempotent*）**（重试不会重复扣费）。
* ***Kafka* / *Redpanda* / *NATS JetStream*、*Protobuf* 与 *UUIDv7*：** 持久化消息队列，用于缓冲带时间有序唯一 **`UUIDv7`** ID 的不可变 `UsageEvent` 记录（以 JSON 或二进制 ***Protobuf*** 序列化），确保下游实现**精确一次（*exactly-once*）去重**。
* ***ClickHouse*（`ReplacingMergeTree`）、*Apache Flink*、物化视图与费率表（*Rate Card*）：** 高速流处理器（***Flink***）与分析型数据库（***ClickHouse***），对事件去重、将 *token* 数乘以版本化的 **Rate Card**（`$/1M tokens`），并维护预聚合汇总视图。
* **云账单对账（*AWS CUR*、*GCP BigQuery*、*Kubecost*）与集群回收率（*Fleet Recovery Ratio*）：** 将归属到各租户的账单与实际云厂商账单（***AWS Cost & Usage Report***、***GCP BigQuery***、***Kubecost***）核对，衡量已付出的 GPU 容量中有多少被有效计费回收，又有多少损耗在闲置时间（$1 - U_{\text{avg}}$）中。

---

## 1. 细粒度 *Token* 计量分类法

在多租户推理平台（无论是企业内部 *AI Gateway* 还是商业 API）中，朴素的 *token* 计数（`len(prompt) + len(completion)`）会造成严重的计费失真、套利漏洞与利润流失。现代治理流水线会将每个 *token* 划分至与其真实芯片开销相匹配的成本类别：

| *Token* 类别 | 实际执行的物理工作负载 | 计费 / 计量规则 |
| :--- | :--- | :--- |
| **1. 未缓存 *Prompt Tokens*（$N_{\text{in, miss}}$）** | 完整的 *prefill GEMMs* + 注意力计算 + 向 *HBM* 写入 *KV*。 | 标准输入费率（**1.0× 输入**）。 |
| **2. 已缓存前缀 *Tokens*（$N_{\text{in, hit}}$）** | 在 vLLM *APC* 或 SGLang *RadixAttention* 中命中；**跳过 *prefill GEMMs*** 与 *KV* 写入，仅在后缀注意力计算时产生 *KV* 读取。 | 折扣输入费率（**0.1× – 0.5× 输入**，即 50%–90% 折扣）。必须精确追踪至块粒度（如 16-*token* 块）。 |
| **3. 可见补全 *Tokens*（$N_{\text{out, vis}}$）** | 跨 $N_{\text{out}}$ 步的自回归 *decode* 步 + *KV Cache* 驻留。 | 全额输出费率（**1.0× 输出**，为输入费率的 3×–10×）。 |
| **4. 推理 / 隐藏 *Tokens*（$N_{\text{out, reason}}$）** | 推理模型（DeepSeek-R1、QwQ）在输出用户可见答案之前于 `<think>...</think>` 块内生成的 *tokens*。 | **必须按 1.0× 全额输出费率计量**，即使客户端 UI 将其剥离或折叠！它们消耗完全相同的 *HBM* 带宽与 *KV VRAM*。 |
| **5. 工具调用与结构化语法 *Tokens*** | 注入 *prompt* 的 JSON schema（$N_{\text{in}}$）+ 生成的工具参数/JSON（$N_{\text{out}}$）。语法 *FSM* 掩码增加极少 CPU 开销。 | Schema *tokens* 按 *prompt* 计费（多轮间常命中前缀缓存！）；输出的 JSON 按输出计费。 |
| **6. 投机采样被拒草稿 *Tokens*** | 由草稿模型/*EAGLE* 头提出但在目标验证时被拒绝的候选 *tokens*。 | **绝不直接向租户计费**（因计费会随 *prompt* 熵值不可预测地波动）；在内部摊入有效每输出 *token* 费率中。 |

### 1.1 精确 *Tokenization* 与流中途断连计量

* ***Gateway* vs. 引擎 *Tokenizer* 偏差：** 切勿使用 HTTP 字符启发式估算或不同的 *tokenizer*（例如对 Llama-3 使用 `cl100k_base`）来计算最终账单。**权威的 *token* 计数**必须直接来自推理引擎响应中的 `usage` 字段（通过在 *SSE* 流上设置 `stream_options: {"include_usage": true}` 捕获）：
  ```json
  {
    "usage": {
      "prompt_tokens": 8192,
      "completion_tokens": 1420,
      "prompt_tokens_details": { "cached_tokens": 6144 },
      "completion_tokens_details": { "reasoning_tokens": 980 }
    }
  }
  ```
* **客户端中止 / 超时边界情况：** 如果客户端在收到 2,000-*token* 流中的前 400 个 *tokens* 后关闭了 *TCP socket*，引擎会在大约第 405 个 *token* 处中止生成。*AI Gateway* **必须持续追踪已发送的 *SSE* *token* 分块**（或消费引擎的中止收尾钩子），从而精确向租户收取 GPU 实际已生成的这 405 个 *tokens* 的费用，而不是在客户端断连时丢失计费遥测。

---

## 2. 动态 *TPM*、*RPM* 与并发配额（准入控制）

*Rate limiting* 从三个正交维度同时保护集群稳定性与财务预算：

1. ***RPM*（每分钟请求数）：** 限制 HTTP 解析、路由分发、*tokenizer* CPU 以及调度器入队开销。
2. ***TPM*（每分钟 *Tokens* 数）：** 限制 GPU 计算与 *HBM* 带宽消耗。由于输出 *tokens* 消耗的 GPU 时间是输入 *tokens* 的 3×–10×，平台通常采用以下两者之一：
   * 分离的 ***ITPM***（输入 *TPM*）与 ***OTPM***（输出 *TPM*）令牌桶，**或者**
   * **加权等效 *TPM*** 预算：
     $$\text{TPM}_{\text{weighted}} = N_{\text{in, miss}} + (0.25 \cdot N_{\text{in, hit}}) + (\alpha \cdot N_{\text{out}}) \quad \text{其中 } \alpha \in [3, 5]$$
3. **最大并发度与活跃 *KV Token* 上限：** 至关重要，因为仅靠 *TPM* 无法防御瞬时突发攻击！一个拥有 `1,000,000 TPM` 配额的租户完全可以在 50 ms 内同时并发发出 **10 个 100K-*token* 的请求**，在没有超出每分钟 *token* 配额的情况下瞬间钉死集群 100% 的 *KV Cache* 块并饿死所有其他租户长达 30 秒。

### 2.1 两阶段配额预留与对账（原子 *Redis Lua*）

单阶段请求后更新计数器存在竞态条件：500 个并发请求在 `t=0` 尚未完成前同时通过检查，瞬间透支配额达 50×。生产级 *gateways* 均实现**两阶段配额记账**：

1. **第一阶段 —— 预检原子预留（转发给 GPU 之前）：**
   * 快速估算输入 *tokens*（`ceil(utf8_bytes / 3.5)` 或基于高速 Rust `tokenizers` 绑定）并计算最坏情况输出预留 $R_{\text{out}} = \min(\text{max\_tokens}, \text{default\_reserve})$（例如未指定 `max_tokens` 时设为 `2048`）。
   * 执行原子 ***Redis Lua*（`EVALSHA`）**脚本，跨 *RPM*、*Weighted TPM* 与 `active_concurrency` 执行滑动窗口或令牌桶检查：
     * 若预算充足：原子扣减 `reserved_cost = est_in + alpha * R_out`，并将 `active_concurrency[tenant] += 1`（附带安全 *TTL*，如 `180s`，确保 *gateway* 崩溃绝不会永久泄漏并发槽位！）。
     * 若额度耗尽：立即返回 HTTP **`429 Too Many Requests`** 拒绝，并携带标准的 `Retry-After`、`x-ratelimit-remaining-tokens` 与 `x-ratelimit-reset-tokens` 响应头。
2. **第二阶段 —— 后检对账（流结束或中止时）：**
   * 根据权威引擎 `usage` 计算 `actual_cost`（计入前缀缓存折扣与真实输出/推理 *tokens*）。
   * 原子地将差值 `delta = actual_cost - reserved_cost` 结算回租户的 *Redis* 桶中（通常退还多余预留的 `max_tokens` 余量）并将 `active_concurrency[tenant] -= 1`。

### 2.2 动态 / 弹性突发配额

静态硬上限会在非高峰时段浪费已付费的 GPU 容量（损害 $U_{\text{avg}}$）。**双层动态配额**可最大化利用率：
* **保障级（*Guaranteed Tier*，*SLA* 背书）：** 租户 A 付费购买 200K *TPM* 的保障容量。
* **机会性突发级（*Opportunistic Burst Tier*）：** 若集群 `gpu_cache_usage_perc < 0.50` 且 `num_requests_waiting == 0`，*gateway* 临时提高租户 A 的有效倍率（例如提升至 3× *TPM*），并标记为 `priority: "burst"`。一旦保障级需求回升，突发限流会在数秒内收紧回 1.0×。

---

## 3. 引擎与集群内部的 *Noisy-Neighbor* 隔离

*Gateway* 的 *rate limits* 能阻止总量超标，但**无法防止 GPU *continuous batching* 调度器内部的微观干扰**。即便两个租户都守在各自每分钟 *token* 预算内，如果调度器不按租户隔离队列、显存块与 *LoRA* 权重，单个租户同时提交 200 个长上下文请求依然能垄断 FIFO 队列并占满共享的 *VRAM KV* 池。

### 3.1 基于 *Deficit Round Robin*（*DRR*）的公平排队

标准 *serving engines* 默认采用 ***FCFS*（先来先服务）**调度。如果租户 A 在 `t=0` 向等待队列倾倒 200 个长 *prompt* 请求，租户 B 在 `t=10ms` 到达的交互式 100-*token* 请求就会遭遇**队头阻塞（*HoL blocking*）**，排在租户 A 全部积压之后，导致 *TTFT* 从 150 ms 飙升至 15 秒。

***Deficit Round Robin*（*DRR*） / 虚拟时间公平排队（如 *VTC* —— 虚拟 *Token* 计数器）：**
* 为每个租户 $i$ 维护一条独立的等待子队列 $Q_i$，各自配置优先级权重 $w_i$（默认 $w_i = 1$）。
* 追踪每租户的累计服务计数器 `virtual_work[i]`（按已服务的加权 *tokens* 递增：$\Delta = N_{\text{in}} + \alpha N_{\text{out}}$，并按指数衰减或相对最低活跃租户的计数器归一化，避免空闲租户积攒无限突发信用！）。
* 在每一个调度步中，引擎从 **`virtual_work[i] / w_i` 最低**的活跃租户队列中准入下一个请求（或在 *DRR* 中向 `deficit[i]` 增加 `quantum * w_i` 并在 `deficit[i] >= req_cost` 时不断弹出请求）。
* **效果：** 租户 A 的 200 请求洪峰仅能消耗其公平份额的调度槽位；租户 B 新到达的请求直接跃居准入队首并获得亚 200 ms 的 *TTFT*！
* **配合 *Chunked Prefill*（`max_num_batched_tokens=512..2048`）：** 即使租户 A 的一个 64K-*token prompt* 已获准入，将其 *prefill* 切分为 512-*token* 切片并与租户 B 的 *decode* 步交错执行，也可防止租户 A 拖慢租户 B 的 *ITL*。

### 3.2 每租户 *VRAM KV Cache* 配额上限与前缀缓存安全性

* ***KV* 块上限（`max_kv_blocks[tenant]`）：** 在调度器或 *gateway* 并发/上下文 *token* 闸门内部强制设置上限（例如共享池中每个租户最多占用 *PagedAttention* 总块数的 30%）。如果租户 A 打开五十个 64K 上下文会话，只有租户 A 自身超额的请求会排队或被抢占——从而避免全局 *KV* 耗尽并连带驱逐租户 B 的活跃 *decode* 会话。
* **前缀缓存计时侧信道隔离：** *Automatic Prefix Caching*（*APC* / *RadixAttention*）对 *token* 分块计算哈希（`hash(block_tokens)`）以在请求间共享 *KV* 块。**安全隐患：** 若 *KV* 哈希在租户间全局共享，租户 A 可以通过测量 *TTFT* 延迟（50 ms 缓存命中 vs. 500 ms 缓存未命中！）来探测租户 B 最近是否查询过某份机密文档或 *PII* 字符串。
  * **修复方案：** 用 `(tenant_id, prefix_block_hash)` 为每一个 *KV* 块哈希加盐（`namespace_isolation`），仅对显式公开且不可变的系统 *prompts* 开放跨租户共享。

### 3.3 多租户 *LoRA Adapter* 隔离（*S-LoRA* / *Punica*）

企业级平台经常在单个共享冻结基座模型（$W_{\text{base}}$）之上为各租户托管 **50–500 个微调 *LoRA adapters***（$W = W_{\text{base}} + B_i A_i$，秩 $r \in [8, 64]$）。从概念上讲，每个请求计算 `y = W_base @ x + B_i @ (A_i @ x)`：
* **批处理异构执行（*Punica* / *SGMV Kernels*）：** 与其为每个租户 *adapter* 分配专用 GPU（这会摧毁 $U_{\text{avg}}$），不如利用 *Segmented Gather Matrix-Vector/Matrix-Multiply*（`SGMV`）*kernels* 将指向*不同* *LoRA adapters* 的请求打包进同一轮基座 *GEMM*（`W_base @ X`），随后并行应用每个请求各自的低秩 $(A_i, B_i)$ 切片。
* **有界 *Adapter* 缓存与淘汰：** 将最热门的 top-$K$ *LoRA* 权重钉在预留的 GPU *VRAM* 池中（`--max-loras 16`），将温热 *adapters* 溢写至锁页 CPU RAM *LRU* 缓存（`--max-cpu-loras 128`），并按需从 *NVMe*/*S3* 流式加载冷 *adapters*——从而将最坏情况下的 *LoRA VRAM* 开销限制在 < 2–4 GB。
* **严格加密 *ACLs*：** *Gateway* 在向引擎传递 `model="lora-tenant-A"` 之前强制校验 `tenant_id` 归属权，确保任何租户都无法调用其他租户的专有权重。

---

## 4. *Chargeback* 与 *Showback* 遥测流水线

*FinOps* 治理需要将原始推理用量转化为可审计的财务归属：
* ***Showback*：** 展示按团队/产品维度的 *token* 与 GPU 美元消耗看板，驱动工程侧的成本意识，但不触发自动预算锁死。
* ***Chargeback*：** 直接从租户预算、成本中心 *GL* 科目或客户预付额度/发票中扣减真实云/API 开支。

### 4.1 异步、幂等计量流水线

**核心铁律：** *绝不在推理热路径上写入同步计费账本事务。* 数据库锁或 *ClickHouse* 抖动绝不能给 *TTFT* 增加哪怕 1 ms 延迟。

1. **发射不可变 `UsageEvent`：** 请求完成（或中止）后，*AI Gateway* 向持久化消息总线（***Kafka* / *Redpanda* / *NATS JetStream***）发布一条紧凑的 JSON/*Protobuf* 事件：
   * `event_id`（*UUIDv7* —— 保证下游重试时的**精确一次去重**）。
   * `timestamp_utc`、`tenant_id`、`cost_center`、`api_key_id`、`model_id`、`sku_tier`（`h200-spot`、`h100-od`）。
   * `prompt_tokens_uncached`、`prompt_tokens_cached`、`completion_tokens_visible`、`completion_tokens_reasoning`。
   * `ttft_ms`、`e2e_latency_ms`、`cache_hit_ratio`、`status`（`ok`、`client_abort`、`preempted`）。
2. **流式丰富与聚合（*Flink* / *ClickHouse* 物化视图）：**
   * 按 `event_id` 去重（*ClickHouse* 中的 `ReplacingMergeTree` 或 *Flink* 有状态去重）。
   * 与版本化的 **Rate Card / *Unit Economics* 表**关联（将 `(model_id, sku_tier, effective_date)` 映射为每百万未缓存输入、缓存输入与输出成本）。
   * 按 `(tenant_id, model_id, cost_center)` 物化 1 分钟与 1 小时汇总视图，支持亚秒级看板查询与 *Stripe*/*ERP* 账单导出。
3. **集群成本对账（闲置 / 未分摊成本）：**
   * 将向租户计费的总美元金额与真实云端 GPU 账单（*AWS CUR* / *GCP BigQuery* / *Kubecost*）进行核对。
   * 计算 **集群回收率（*Fleet Recovery Ratio*）** $= \frac{\sum \text{已归属租户成本}}{\text{实际云端 GPU 账单}}$；任何缺口都会直接暴露出闲置容量（$1 - U_{\text{avg}}$）、*cold-start* 浪费或定价校准偏差。

---

## 5. 多租户治理架构图

### 5.1 多租户准入、公平排队与 *Chargeback* 架构

```mermaid
flowchart TD
    REQ["租户请求 (API Key + Prompt + LoRA ID)"] --> AUTH["AI Gateway: AuthN + LoRA ACL 检查"]
    AUTH --> EST["快速 Token 估算 + 预算预留"]
    EST --> REDIS["Redis Lua 原子检查 (RPM, Weighted TPM, 最大并发)"]

    REDIS -->|"配额超限"| R429["HTTP 429 Too Many Requests + Retry-After"]
    REDIS -->|"预留成功"| DRR["调度器: Deficit Round Robin / 虚拟 Token 公平队列"]

    DRR --> KVCAP{"每租户 KV 块上限与前缀加盐检查"}
    KVCAP -->|"达到上限"| WAIT["保留在租户虚拟队列 (无全局 HoL 阻塞)"]
    KVCAP -->|"准入执行"| EXEC["Continuous Batch 引擎 + Chunked Prefill + S-LoRA"]

    EXEC -->|"SSE 分块 + 最终 Usage"| RECON["Gateway: 后检 Redis 配额对账"]
    RECON -->|"异步 Fire-and-Forget"| KAFKA["Kafka / Redpanda (不可变 UsageEvent UUIDv7)"]
    KAFKA --> CH["ClickHouse / Flink 去重 + 成本汇总"]
    CH --> BILL["FinOps Chargeback / Showback 与云账单对账"]
```

### 5.2 端到端多租户请求生命周期

```mermaid
sequenceDiagram
    participant Client as "租户 A 客户端"
    participant GW as "AI Gateway"
    participant Redis as "Redis 配额引擎"
    participant Eng as "vLLM / SGLang 引擎"
    participant Kafka as "Kafka + ClickHouse 账本"

    Client->>GW: "POST /v1/chat/completions (max_tokens=2000, lora=A)"
    GW->>GW: "验证 JWT/API Key + 授权 lora=A 属于租户 A"
    GW->>Redis: "EVALSHA Reserve(est_in=4000, reserve_out=2000, alpha=4)"
    Redis-->>GW: "OK (预留 12,000 加权 tokens，并发 5/20)"

    GW->>Eng: "携带元数据分发 (tenant=A, prefix_salt=A)"
    Note over Eng: "DRR 调度器将租户 A 交错排在租户 B 交互轮次之后"
    Eng->>Eng: "前缀缓存命中: 3,000 tokens (按租户 A 加盐隔离)"
    Eng->>Eng: "Prefill 1,000 未命中 tokens + Decode 600 推理 + 250 可见 tokens"
    Eng-->>GW: "SSE 流 + 最终 Usage (in=4000, cached=3000, out=850, reason=600)"
    GW-->>Client: "转发 SSE 流并干净关闭"

    par 异步对账与计费
        GW->>Redis: "EVALSHA Reconcile(actual = 1000 + 0.25*3000 + 4*850 = 5150, 退还 6850)"
        GW->>Kafka: "发布 UsageEvent(uuidv7, tenant=A, cached=3000, reason=600, vis=250)"
        Kafka->>Kafka: "去重 + 乘以 Rate Card -> 借记/贷记租户账本"
    end
```

---

## 6. 治理反模式与加固总结

| 反模式 | 失效模式 | 必备工程控制措施 |
| :--- | :--- | :--- |
| **未加权 *TPM*（将 `in + out` 按 1:1 对待）** | 租户运行 0 输入 / 4,000 输出循环，在未超出 *TPM* 预算的情况下打满 *HBM* 带宽。 | 强制执行分离的 ***OTPM*** 或加权 *TPM*（$\alpha \cdot N_{\text{out}}$）。 |
| **将 `<think>` 推理 *tokens* 排除在用量之外** | 推理模型上产生 10× 未计费的 GPU *decode* 消耗；瞬间陷入负毛利。 | 从引擎 `usage` 中按包含 `reasoning_tokens` 的完整 `completion_tokens` 计量。 |
| **无 *KV* 上限的全局 *FCFS* 队列** | 单个租户的 100K-*token batch* 阻塞所有交互式租户的 *TTFT* 并触发 *KV* 抢占。 | ***DRR* / 虚拟 *Token* 公平排队** + ***Chunked Prefill*** + **每租户 *KV* 块上限**。 |
| **未加盐的全局前缀缓存** | 跨租户计时侧信道泄露 *prompt* 存在性；引发安全合规事故。 | 使用 `(tenant_id, prefix_hash)` 为 *APC* / *Radix* 树键加盐隔离。 |
| **每次请求同步写入 Postgres 计费库** | 计费数据库锁争用推高 *P99 TTFT* 并引发级联超时。 | 通过 ***UUIDv7* 幂等事件日志**异步写入 *Kafka*/*ClickHouse*。 |

---

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：推理 *Unit Economics*](./04-inference-unit-economics.md) | **主题 05 / 05**
