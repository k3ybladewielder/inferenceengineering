# 04 — 流量控制与可靠性

[← 上一篇：03 — *Session-Aware* 与前缀路由](./03-session-aware-and-prefix-routing.md) | [关卡 11 概览](./README.md) | [下一篇：05 — 可观测性与 *Chaos Engineering* →](./05-observability-and-chaos-engineering.md)

---

LLM 请求在 GPU 成本与执行时间上跨越多个数量级，且流式响应一旦开始输出 *tokens*，便无法像普通 Web 请求那样直接重试。本文讲解面向高韧性 *AI gateways* 的 *token* 感知 *rate limiting*、*SLO* 感知 *circuit breakers*、对冲请求（*hedged requests*）以及流中途续传 *failover*。

## 核心概念与基础术语

* ***RPM* vs. *TPM*（*ITPM* 与 *OTPM*）：** ***RPM*（每分钟请求数）**不区分大小直接统计 HTTP 调用次数。***TPM*（每分钟 *Tokens* 数）**按 *token* 体量控制准入，拆分为用于 *compute-bound prefill tokens* 的 ***ITPM*（输入 *TPM*）**与用于 *memory-bandwidth-bound decode tokens* 的 ***OTPM*（输出 *TPM*）**。
* ***KV Cache*、*HBM*、*FP8*、`EOS` 与 `max_tokens`：** ***KV Cache*** 在 GPU ***HBM***（高带宽显存）中存储中间注意力状态。***FP8*** 是 8 位浮点精度。当模型发出 **`EOS`（*End-of-Sequence*）** *token* 或达到客户端的 **`max_tokens`** 限制时，生成停止。
* **令牌桶（*Token-Bucket*）vs. 滑动窗口（*Sliding-Window*）限流：** **令牌桶**追踪剩余配额，并以速率 $R = \text{TPM}/60$ 持续补充至突发容量上限 $B$，通常通过 ***Redis Lua* 脚本**原子执行。**滑动窗口**（使用 *Redis* 有序集合 `ZSET` 或子窗口计数器）追踪滚动 60 秒历史，防止跨分钟边界的双倍突发透支。
* **两阶段预留与对账（`RESERVE` / `REFUND`）：** 由于准入时未知输出长度，第一阶段（`RESERVE`）统计输入 *tokens*（通过 `tiktoken` 等快速分词器）并扣除保守的 `max_tokens` 预估值（额度耗尽则返回带 `Retry-After` 的 **HTTP `429 Too Many Requests`**）。第二阶段（`REFUND`）在流结束（`[DONE]`、***EOF*** / 文件结束或报错）后退还未使用 *tokens*，同时**孤儿租约保护**防止 *Pod* 崩溃（`SIGKILL`）时配额永久泄漏。
* ***TTFT*、*ITL* 与 *SLO*：** ***TTFT*（*Time to First Token*）**是直到第 1 个 *token* 到达的等待时间；***ITL*（*Inter-Token Latency*）**是相邻输出 *tokens* 之间的间隔。***SLO*（服务等级目标）**定义了可接受的延迟/错误阈值。
* **灰故障（*Gray Failure*）与 *KV* 块换出（*KV-Block Swapping*）：** 当后端继续返回 **`HTTP 200 OK`** 但性能严重退化（例如温控降频或 CPU *KV* 块换出抖动），导致 *TTFT* 与 *ITL* 停滞时，即发生**灰故障**。
* ***Circuit Breaker*（`Closed`、`Open`、`Half-Open`）与探测信号量：** 按 `(provider, region, model)` 维护的滚动健康状态机，用于隔离失败或违反 *SLO* 的后端。**`Closed`** 允许正常流量；**`Open`** 在冷却期内快速失败并切向 *fallback*；**`Half-Open`** 放行少数受**原子探测信号量**保护的测试探针，防止并发重试引发**惊群效应（*thundering herd*）**。
* ***SSE*（*Server-Sent Events*）：** 将增量 `data:` *token* 帧推送给客户端的 HTTP 流式协议（`Content-Type: text/event-stream`）。
* **全抖动指数退避（*Exponential Backoff with Full Jitter*）与重试预算：** 在 $[0, \min(T_{\max}, T_{\text{base}} \cdot 2^a)]$ 内均匀随机化重试延迟，可消除同步的**重试风暴**。**重试预算**限制总重试放大比例（例如 $\le$ 活跃 ***RPS*** 的 $15\%$），并受 `x-request-deadline-ms` 约束。
* **对冲请求（*Hedged Requests*）与 HTTP/2 `RST_STREAM`：** 若主副本未能在 *P95 TTFT* 定时器内输出第 1 个 *token*，则向备用副本派发一份备份请求，随后通过 **HTTP/2 `RST_STREAM` / `CANCEL`** 取消较慢的副本。
* **流中途故障与续传拼接（*Continuation Stitching*）：** 一旦 `HTTP 200 OK` *SSE* 响应头与部分 *tokens* 已经发出，*gateway* 就无法从第 0 个 *token* 重放。**续传拼接**缓冲 `partial_assistant_text`，并通过助手预填充（`continue_final_message: true`）在 *fallback* 模型上无缝续写。

---

## 1. 为何基于 HTTP 请求数的限流（*RPM*）对 LLM 失效

在传统 REST API 中，每个请求消耗的 CPU/数据库工作量大致相当，因此**每分钟请求数（*RPM*）**是一个有效的准入单位。而在 LLM 推理中，请求成本跨越 **4 到 5 个数量级**：

* **请求 A（意图分类器）：** $50$ 输入 *tokens*，$5$ 输出 *tokens*（$0.5\text{ ms}$ *prefill*，$40\text{ ms}$ *decode*，$\sim 8\text{ MB}$ *KV Cache*）。
* **请求 B（长上下文代码库合成）：** $100,000$ 输入 *tokens*，$4,000$ 输出 *tokens*（70B *FP8* 上约 $\sim 12\text{ s}$ *prefill*，$\sim 60\text{ s}$ *decode*，**$16.6\text{ GB}$ *KV Cache***）。

一个限额 `1,000 RPM` 的租户只要发送请求 B，就能消耗 **$104,000,000\text{ TPM}$** 并在数秒内耗尽整个 GPU 集群的 *HBM* 与算力预算；而如果把限额压低到 `100 RPM`，又会饿死轻量级自动补全应用。因此，生产级 *AI Gateways* 必须以**每分钟 *Tokens* 数（*TPM*）**控制准入——并且明确将**输入 *TPM*（*ITPM*）**与**输出 *TPM*（*OTPM*）**分开——因为算力受限的 *prefill tokens* 与显存带宽受限的 *decode tokens* 拥有截然不同的 GPU 成本特征（$1\text{ 输出 token} \approx 1\text{ 输入 token}$ 的 $3\times\text{–}10\times$ GPU 时间/成本）。

---

## 2. 带完成后对账的令牌桶与滑动窗口准入控制

由于准入时刻无法得知输出长度 $N_{\text{out}}$（生成会在 `EOS` 或 `max_tokens` 处不可预测地终止），基于 *token* 的 *rate limiting* 需要**两阶段预留与对账协议**——预先按最坏情况的 `max_tokens` 扣减预算，并在生成结束后退还未使用 *tokens*：

### 2.1 令牌桶 vs. 滑动窗口算法

| 算法 | 数学状态 | 突发行为 | 精度 | 实现开销 |
| :--- | :--- | :--- | :--- | :--- |
| **令牌桶（连续补充）** | `(tokens_remaining, last_refill_ts)`，容量为 $B$，补充速率 $R = \text{TPM}/60$ tok/s。 | 允许不超过容量 $B$ 的受控短时突发，同时强制长期平均速率 $R$。 | 精确连续时间；每租户 $O(1)$ RAM（2 个浮点数）。 | 1 个原子 *Redis Lua* 脚本（`HMGET` + `HMSET`）。 |
| **滑动窗口日志 / 计数器** | 借助 `ZREMRANGEBYSCORE` 清理的带时间戳 *token* 预留有序集合（`ZSET`），或加权双桶子窗口。 | 防止**跨边界突发双倍透支**（例如在固定窗口的 `:59s` 花掉 100k，紧接着在 `:01s` 再花 100k）。 | 精确滚动 60s 窗口（`ZSET`），或子窗口计数器约 ~1% 误差。 | 若 *RPM* 极大则 `ZSET` 占用较高 *Redis* RAM；$O(\log K)$ 清理。 |

### 2.2 两阶段记账：预检预留 + 完成后对账

1. **第一阶段 —— 预检估算（`RESERVE`）：**
   * 使用快速 Rust 分词器（`tiktoken` / HuggingFace `tokenizers`，耗时 $<0.5\text{ ms}$）精确统计输入 *tokens* $N_{\text{in}}$，或针对超大 *prompts* 采用保守的快速字节启发式（`ceil(bytes / 3.0)`）。
   * 估算输出 *tokens* 为 $N_{\text{out\_est}} = \min(\text{request.max\_tokens} \text{ 或 } \text{default\_max}, \text{cap})$。
   * 计算加权准入扣款：
     $$W_{\text{est}} = N_{\text{in}} + w_{\text{out}} \cdot N_{\text{out\_est}}$$
     （统一 *TPM* 取 $w_{\text{out}} = 1$，算力归一化 *TPM* 取 $w_{\text{out}} = 4$；也可独立强制执行 `ITPM` 与 `OTPM` 两个桶）。
   * 在 *Redis* 中原子检查并扣减 $W_{\text{est}}$。若 `tokens_remaining < W_est`，立即返回 **HTTP `429 Too Many Requests`** 与 `Retry-After: ceil((W_est - tokens_remaining) / refill_rate)` 拒绝。
2. **第二阶段 —— 完成后对账（`REFUND`）：**
   * 假设用户设置了 `max_tokens=4096`（默认 SDK 参数），但模型在输出 $N_{\text{out\_actual}} = 120$ 个 *tokens* 后停止（或客户端在第 $50$ 个 *token* 时提前断开）。
   * 流终止时（`[DONE]`、客户端 *EOF* 或上游错误），计算过度预留的差额：
     $$\Delta_{\text{refund}} = w_{\text{out}} \cdot (N_{\text{out\_est}} - N_{\text{out\_actual}})$$
   * 将 $\min(B, \text{tokens\_remaining} + \Delta_{\text{refund}})$ 退回租户的桶中！
   * **孤儿租约保护：** 若某 *gateway Pod* 在流中途被 `SIGKILL` 杀掉，第二阶段永远不会运行。通过设置有限的 `max_tokens` 上限（如将未验证预留封顶在 `4096`）并配合连续令牌桶补充，可确保泄漏的预留额度在数秒内自愈，绝不会永久锁死租户配额。

```lua
-- 原子 Redis Lua 脚本：第一阶段令牌桶预检预留
-- KEYS[1] = "ratelimit:tpm:{tenant_id}"
-- ARGV[1] = capacity (最大突发 tokens)
-- ARGV[2] = refill_rate_per_sec (TPM / 60.0)
-- ARGV[3] = now_ms
-- ARGV[4] = estimated_cost (N_in + w_out * N_out_est)
local bucket = redis.call("HMGET", KEYS[1], "tokens", "last_ts")
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])

local tokens = tonumber(bucket[1]) or cap
local last_ts = tonumber(bucket[2]) or now

local elapsed_sec = math.max(0, (now - last_ts) / 1000.0)
tokens = math.min(cap, tokens + elapsed_sec * rate)

if tokens < cost then
    local wait_sec = math.ceil((cost - tokens) / rate)
    redis.call("HMSET", KEYS[1], "tokens", tokens, "last_ts", now)
    redis.call("PEXPIRE", KEYS[1], 120000)
    return {0, math.floor(tokens), wait_sec}  -- 拒绝并返回 429
end

tokens = tokens - cost
redis.call("HMSET", KEYS[1], "tokens", tokens, "last_ts", now)
redis.call("PEXPIRE", KEYS[1], 120000)
return {1, math.floor(tokens), 0}  -- 准入放行
```

---

## 3. *Circuit Breakers*：处理硬故障与 *SLO* 灰故障

当上游推理副本池或外部 LLM API 发生故障或陷入严重拥塞时，盲目重试会把局部故障放大成**全 *gateway* 范围的线程/连接耗尽级联雪崩**。***Circuit Breaker*** 监控每个 `(provider, region, model)` 端点的滚动健康遥测，并立即熔断故障后端。

### 3.1 为何 LLM *Circuit Breakers* 必须针对 *SLO* 违约触发，而不仅是 `5xx`

GPU *serving* 集群频繁遭遇**灰故障（*gray failures*）**：
* 某颗 GPU 触发温控降频或陷入重度 *KV* 块换出（`vllm` CPU *offload* 震荡），但依然继续返回 **`HTTP 200 OK`**——只是 ***TTFT* 从 $250\text{ ms}$ 恶化到 $18\text{ s}$**，且 ***ITL* 停滞到 $400\text{ ms/token}$**。
* 只看 HTTP `5xx` 的朴素 *circuit breaker* 会让损坏的端点一直保持 **`Closed`** 状态，将数千条流式 *SSE* 连接死死挂住，直到客户端超时雪崩！

因此，生产级 LLM *circuit breakers* 在一个滚动窗口（例如过去 $W = 30\text{ s}$ 或至少 $N_{\min} = 20$ 个请求）上评估复合健康谓词：
* **硬故障率：** `5xx_rate + connect_timeout_rate + mid_stream_reset_rate > 15%`
* ***SLO* 违约率：** `fraction(TTFT > ttft_slo_ms OR P95_ITL > itl_slo_ms) > 25%`

### 3.2 *Circuit Breaker* 状态机与令牌桶准入流

```mermaid
stateDiagram-v2
    [*] --> AdmissionCheck

    state AdmissionCheck {
        [*] --> RateLimit
        RateLimit: "令牌桶预留 (N_in + N_out_est)"
        RateLimit --> Reject429 : "tokens < cost"
        RateLimit --> CircuitEval : "tokens 已预留"
    }

    state CircuitEval {
        [*] --> Closed
        Closed --> Open : "5xx/超时 > 15% OR SLO 违约 > 25% (至少 20 次请求)"
        Open --> HalfOpen : "冷却定时器到期 (如 15-30 s)"
        Open --> FallbackRoute : "快速失败 (<0.1 ms) 至备用区域 / 供应商"
        HalfOpen --> Closed : "K 个探测请求均在 TTFT/ITL SLO 内成功"
        HalfOpen --> Open : "任意探测失败或违约 SLO (重置冷却)"
    }

    Reject429 --> [*]
    FallbackRoute --> Reconcile : "完成后退还 Token"
    Closed --> Reconcile : "主路径流式完成"
    Reconcile --> [*]
```

* **`Half-Open` 中的惊群防护：** 当冷却期结束时，绝不能让所有并发请求同时涌入 `Half-Open`。应使用**原子探测信号量**（`max_probes = 3`）保护 `Half-Open` 状态。在 3 个探测请求测试正在恢复的端点期间，所有其他并发请求继续快速失败切往 *fallback* 池，直到探针确认 *TTFT* 健康且零错误完成。

---

## 4. 对冲请求与全抖动指数退避

### 4.1 全抖动指数退避与重试预算

当上游在流式输出开始前返回瞬态 `429` 或 `503` 时，确定性重试（`1s, 2s, 4s`）会把所有失败客户端同步成**周期性重试风暴**，反复击垮正在恢复中的 GPU 集群。

使用**全抖动指数退避（*Exponential Backoff with Full Jitter*）**（Brooker, AWS Architecture）：
$$t_{\text{cap}}(a) = \min\big(T_{\max},\; T_{\text{base}} \cdot 2^{a}\big)$$
$$\text{sleep}(a) = \text{Uniform}\big(0,\; t_{\text{cap}}(a)\big)$$
对于 $T_{\text{base}} = 100\text{ ms}$，$T_{\max} = 5\text{ s}$，第 $a \in \{0, 1, 2\}$ 次尝试会将重试均匀打散在 `[0, 100ms]`、`[0, 200ms]`、`[0, 400ms]` 区间内，彻底消除同步尖峰。

* **重试预算上限：** 重试会在部分降级（*brownouts*）期间放大负载。应强制设置 *gateway* 级**重试预算**（例如最多允许活跃上游 *RPS* 的 $15\%$ 为重试流量，同时每请求设置 `max_attempts = 2–3` 并受总请求截止头 `x-request-deadline-ms` 限制）。如果集群已 $100\%$ 饱和，则抑制重试，转而立即执行 *fallback* 或 `503` 主动卸荷。

### 4.2 对冲请求（削减尾部延迟）

对于延迟敏感且无副作用的交互式流量，**对冲请求（*Hedged Requests*）**可以消除因副本突发垃圾回收、*prefill* 队头阻塞或网络微突发造成的 *P99* 尾部延迟：
1. 向主副本 $A$ 派发请求 #1。
2. 启动一个设定为该层级预期 ***P95 TTFT*** 的对冲定时器（例如 $t_{\text{hedge}} = 350\text{ ms}$）。
3. 若副本 $A$ 在 $350\text{ ms}$ 前输出了第一个非空 *token*（$95\%$ 的请求），取消对冲定时器——**零额外 GPU 开销**。
4. 若经过 $350\text{ ms}$ 仍未从 $A$ 收到首个 *token*，立即向备用副本 $B$（或备用区域）派发请求 #2（对冲请求）。
5. 先输出第 1 个 *token* 的副本赢得竞速！立即向落败副本发送 **HTTP/2 `RST_STREAM` / `CANCEL`**，使该引擎立即中止剩余的 *prefill*/*decode* 计算。
* **成本护栏：** **仅在收到第 1 个 *token* 之前**执行对冲，并强制设置**对冲 *token* 预算**（例如每当集群 *KV* 利用率 $> 75\%$ 时禁用对冲，绝不让对冲加速集群饱和！）。

---

## 5. 多供应商 / 多区域 *Fallback* 链路与流中途恢复

高韧性 *AI Gateway* 按优先级串联异构后端：
`主链路 (自建 H100 us-east) -> 次级链路 (自建 us-west) -> 兜底链路 (外部托管 API / 更小量化模型)`。

### 5.1 首 *Token* 前失败 vs. 流中途失败

* **首 *Token* 前失败：** 若主链路在向客户端刷新任何 *SSE* 数据分块*之前*返回 `503`、`429`、TCP 复位或超过 *TTFT* 超时，则 *fallback* 是 **100% 透明**的：客户端仅感知到略高的 *TTFT*，并从次级链路收到干净的 `200 OK` *SSE* 流。
* **流中途失败（流式传输困境）：** 一旦 *gateway* 向用户刷新了 `HTTP/1.1 200 OK` + `Content-Type: text/event-stream` 并已流式输出 180 个 *tokens*，**在 HTTP 语义下绝无可能撤回 `200` 状态码并从第 0 个 *token* 重新播放而不导致已渲染文本重复！**

#### 生产级流中途恢复协议（续传拼接）
1. **增量累积缓冲区：** 当 *gateway* 向客户端转发 *SSE* 分块时，同步缓冲已输出的 `partial_assistant_text`（并统计已输出补全 *tokens* $N_{\text{emitted}}$）。
2. **流中途故障检测：** 假设在第 180 个 *token* 时，主链路遭遇 GPU *OOM* / `SIGKILL` 或超过***token* 间停滞超时**（例如 `itl_stall_timeout = 5.0 s` 且零 *SSE* 字节到达）。
3. **无缝续传改写：** *gateway* 不会直接断开 *TCP socket* 或输出损坏的 JSON，而是将精确的部分生成内容作为预填充的助手轮次追加进去，向次级链路构造一条**续传请求**：
   ```json
   {
     "model": "secondary-70b",
     "messages": [
       {"role": "system", "content": "..."},
       {"role": "user", "content": "Explain Raft consensus."},
       {"role": "assistant", "content": "<精确的 180-token partial_assistant_text>"}
     ],
     "continue_final_message": true
   }
   ```
   *（注：vLLM/SGLang 等引擎原生支持 `continue_final_message: true` / `add_generation_prompt: false`，强制次级模型将缓冲文本视为自身前缀而不插入人工轮次分隔符！对于不支持助手预填充的外部 API，则注入一段轻量续传系统指令：`"Continue seamlessly from the exact character where your previous response stopped, without repeating anything."`）*
4. **终结错误帧（最后防线）：** 若所有 *fallback* 层级均在流中途耗尽，则发送一条格式规范的 *SSE* 事件（`event: error`, `data: {"error": "upstream_interrupted", "tokens_emitted": 180, "recoverable": true}`），随后紧跟 `data: [DONE]\n\n`，使客户端 SDK 能够确定性地解析部分截断，而不是在畸形分块编码上崩溃。

### 5.2 端到端故障、熔断开启与 *Fallback* 时序

```mermaid
sequenceDiagram
    participant Client as "客户端应用"
    participant GW as "AI Gateway"
    participant Redis as "Redis TPM 限流器"
    participant P1 as "主区域 (us-east)"
    participant P2 as "备用区域 (us-west)"

    Client->>GW: "POST /v1/chat/completions (max_tokens=2048, stream=true)"
    GW->>Redis: "RESERVE 1500 + 2048 = 3548 tokens"
    Redis-->>GW: "准入放行 (剩余=46,452)"

    GW->>GW: "检查 Circuit(us-east) == CLOSED"
    GW->>P1: "转发请求 (TTFT 超时 = 2.0 s)"
    P1-->>GW: "HTTP 503 Service Unavailable (或 2.0 s TTFT 超时)"
    GW->>GW: "记录失败 -> 滚动错误率 = 18% > 15%"
    GW->>GW: "状态转换 Circuit(us-east): CLOSED -> OPEN (冷却 20 s)"

    Note over GW,P2: "自动首 token 前 fallback (客户端零感知)"
    GW->>P2: "将请求 fallback 至备用区域 (us-west)"
    P2-->>GW: "流式返回 SSE 分块 (实际补全 310 tokens)"
    GW-->>Client: "无缝转发 SSE 分块 (HTTP 200 OK)"

    GW->>Redis: "RECONCILE 退还 (2048 - 310 = +1738 tokens)"
    Redis-->>GW: "配额桶已退还 (剩余=48,190)"
```

---

[← 上一篇：03 — *Session-Aware* 与前缀路由](./03-session-aware-and-prefix-routing.md) | [关卡 11 概览](./README.md) | [下一篇：05 — 可观测性与 *Chaos Engineering* →](./05-observability-and-chaos-engineering.md)
