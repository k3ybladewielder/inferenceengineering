# 02 — 云边协同架构

[← *Edge Runtimes* 与统一内存架构](./01-edge-runtimes-and-unified-architecture.md) · [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md) · [下一篇：科学 *Benchmarking* 方法论 →](./03-scientific-benchmarking-methodology.md)

---

生产级 AI 应用常常将大型云端模型与直接运行在用户笔记本、手机或浏览器上的小型模型结合起来，以便即使在远程服务器变慢或离线时依然保持快速、私密且可用。本指南涵盖使云边协同系统高度可靠的故障检测、隐私保护、状态交接与协同执行模式。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个技术术语、网络机制与推理概念：

* **前沿模型（*Frontier Model*）vs. 边缘模型（*Edge Model*）：** **前沿模型**是托管在云端数据中心的大型 LLM（$70\text{B–}405\text{B+}$ 参数）。**边缘模型**是紧凑、量化的 LLM（$1\text{B–}4\text{B}$ 参数），通过 ***NPU*（神经网络处理单元**，专用低功耗 AI 芯片）、Apple Silicon ***MLX***、**`llama.cpp`** 或 ***WebGPU***（浏览器 GPU 计算 API）直接在用户设备上本地运行。
* ***WAN*、*RTT* 与 *TCP*/*TLS* 握手：** ***WAN*（广域网）**指连接客户端设备与远程云服务器的公共互联网。***RTT*（往返时间，$T_{\text{RTT}}$）**是一个网络数据包从客户端到服务器再返回所需的时间。***TCP***（传输协议）与 ***TLS***（加密协议）在数据流动前执行多数据包**握手**以建立安全的 HTTPS 连接。
* **HTTP 错误码（`408`、`429`、`500`、`502`、`503`、`504`）与令牌桶限流：** 指示故障的标准 Web 状态码：`408`（请求超时）、`429`（请求过多）以及 `500/502/503/504`（服务器崩溃、网关错误、服务不可用或网关超时）。云 API 使用**令牌桶限流**强制执行配额，当租户预算耗尽时返回 `Retry-After` 与 `x-ratelimit-reset-tokens` 等响应头。
* ***SSE*（*Server-Sent Events*）与 `AsyncIterable<StreamChunk>`：** ***SSE*** 是一种轻量级 HTTP 流式协议，服务器通过保持打开的连接逐个推送生成的文本分块（“deltas”）。在 TypeScript/JavaScript 中，**`AsyncIterable` / `AsyncGenerator`** 提供了统一的编程接口，无论分块来自云端还是本地运行时，都能以异步方式消费流式数据。
* ***TTFT* 与 *ITL*：** ***Time to First Token*（*TTFT*）**是从发送 *prompt* 到第一个输出 *token* 到达的耗时。***Inter-Token Latency*（*ITL*）**是连续流式 *tokens* 之间的时间间隔。
* **灰故障（*Gray Failure*）、看门狗（*Watchdog*）与 `AbortController`：** **灰故障**指静默停滞——HTTP 连接保持打开且无任何错误码，却停止发送 *tokens*。**看门狗**是一个客户端定时器（`TTFT Watchdog`、`ITL Stall Watchdog`），负责检测此类停滞并调用 **`AbortController.abort()`**——一种立即取消在途 `fetch()` 请求的标准浏览器/Node.js 信号。
* ***Circuit Breaker*（`CLOSED`、`OPEN`、`HALF-OPEN`）、环形缓冲区、指数退避 + 抖动与惊群效应：** ***Circuit Breaker*** 是一种容错状态机，防止客户端在已损坏的云端端点上反复空等：
  * **`CLOSED`：** 正常运行；近期请求结果记录在固定大小的**环形缓冲区**（循环数组）中。
  * **`OPEN`：** 当失败率超过阈值时触发；所有请求立即跳过云端（$0\text{ ms}$ 等待），在冷却期内全部在本地执行。
  * **`HALF-OPEN`：** 冷却期结束后，放行一个测试（“金丝雀”）请求或 `/health` 探针检查云端是否已恢复。
  * **指数退避 + 抖动：** 每次探测失败后将冷却时间翻倍，并叠加小幅随机时间扰动（**抖动 *jitter***），防止数千个客户端同时重连造成**惊群（*thundering herd*）**过载。
* **分词器（*Tokenizer*）、词表（*Vocabulary*）、*BPE*、*UTF-8*、`\uFFFD` 与 `<|eot_id|>`：** **分词器**使用模型专属**词表**与 ***BPE*（字节对编码）**合并规则将文本切分为数字 *token IDs*。由于云端与边缘模型使用不兼容的词表，交接时必须传递纯 ***UTF-8*** 文本（剔除尾部任何残缺的多字节替换字符 **`\uFFFD`**），而非 *token IDs*。**`<|eot_id|>`** 是轮次结束标记；在**助手预填充续写（*assistant prefill continuation*）**期间省略它，可指示本地模型无缝接续部分响应。
* **上下文窗口（$N_{\text{ctx}}$）、*RAG*、*KV Cache*、*GQA*、*FLOPs* 与 *TFLOPS*：** **上下文窗口**是模型一次能处理的最大 *token* 数。***RAG*（检索增强生成）**在查询时向 *prompt* 注入检索到的外部文档。***KV Cache*** 存储所有上下文 *tokens* 的注意力 Key/Value 张量；***GQA*（分组查询注意力）**在多个 Query 头间共享 Key/Value 头以缩减 *KV* 内存。***FLOPs*** 衡量总数学运算次数，***TFLOPS*** 衡量每秒万亿次 *FLOPs*。
* **上下文压缩（*Context Compaction*）、*IndexedDB* 与 *SQLite*：** **上下文压缩**通过裁剪工具 schemas 并摘要早期轮次，将冗长的云端历史压缩以适配较小的本地 *token* 预算，并将摘要本地存储在 ***IndexedDB***（浏览器数据库）或 ***SQLite***（本地文件数据库）中。
* ***PII*、数据主权（*Data Sovereignty*）、零出域（*Zero-Egress*）与合规（`HIPAA`、`GDPR`、`SOC2`）：** ***PII*（个人身份信息）**包括姓名、社保号、病历与凭证。**数据主权**与**零出域**策略确保受限数据绝不离开本地设备，满足医疗（***HIPAA***）、欧盟隐私（***GDPR***）与企业安全（***SOC2***）规范。
* **预检 *PII* 卫士、正则、Luhn 校验和、香农熵、*NER*、*ONNX*/*WASM* 与假名化（*Pseudonymization*）：** 一种快速本地扫描器，结合**正则表达式**（模式匹配）、**Luhn 校验和**（信用卡号校验）、**香农熵**（衡量字符随机性以发现 API 密钥）以及通过 ***ONNX*** 与 ***WASM*（*WebAssembly*）**运行的微型 ***NER*（命名实体识别）**分类器（如 BERT/DeBERTa）。**假名化（脱敏-突发云调用-还原 *Redact-Burst-Rehydrate*）**在云端推理前临时将 *PII* 替换为占位符（`[PERSON_1]`），并在响应返回时在本地恢复真实文本。
* **投机解码（端侧草稿 / 云端验证）、拒绝采样、*PoP* 与 *gRPC*：** **投机解码**将提出 $\gamma$ 个候选 *tokens* 的快速本地**草稿模型**与在单次并行前向传播中校验全部 $\gamma + 1$ 个位置的大型云端**目标验证器**配对。标准**拒绝采样**从数学上严格保证输出分布与单独运行云端模型完全一致。***PoP*（接入点）**是靠近用户的区域性边缘服务器，可降低 $T_{\text{RTT}}$，而 ***gRPC*** 是一种高性能二进制远程过程调用协议。

---

## 1. 动机：韧性、隐私与延迟经济学

完全依赖远程前沿 API 会造成三种生产级脆弱性：

1. **可用性与尾部延迟故障：** 云端推理集群会遭遇 GPU 抢占、区域性中断（`HTTP 502/503/504`）、租户令牌桶耗尽（`HTTP 429`）以及 *TTFT* 从 $200\text{ ms}$ 飙升至 $>10\text{ s}$ 的排队停顿。在离线或弱网/间歇性连接环境（飞机、野外工程、断网移动端）中，云 API 会以 $100\%$ 错误率失败。
2. **数据主权与 *PII* 泄露：** 将未脱敏的病历、凭证、源代码或财务标识符发送过外部 *WAN* 链路会违反严格的合规边界（*HIPAA*、*GDPR*、*SOC2*）或企业零出域策略。
3. **成本与带宽不对称性：** 当用户自己的 *NPU*、Apple Silicon GPU 或 *WebGPU* 设备上已经闲置着一个本地 $1\text{B–}4\text{B}$ 量化模型时，将琐碎的分类、格式化和短上下文任务送往云端会白白支付网络 *RTT* 与按 *token* 计费的溢价。

**云边协同架构**将云端前沿模型（$70\text{B–}405\text{B+}$）与端侧紧凑模型（$1\text{B–}4\text{B}$，如 Llama-3.2-3B-Instruct、Qwen2.5-3B、Phi-3.5-mini）统一在单一客户端侧**推理策略引擎**之下，把边缘运行时从玩具转变为自动化的生存与隐私防线。

---

## 2. 故障检测、看门狗与 *Circuit Breakers*

朴素的 *failover* 只能在数秒的 *TCP*/*TLS* 超时后捕获显式的 `HTTP 500/503` 响应。生产级混合客户端必须使用分层定时器与状态机来检测**软退化（*soft degradation*）**（静默流停顿与 *SLA* 违约）——就像在 Python 的 `async for chunk in stream` 循环周围套上一层逐 *token* 超时看门狗一样：

### 2.1 四类具体故障信号

| 故障模式 | 检测机制 | 典型阈值 | 动作 |
| :--- | :--- | :--- | :--- |
| **硬离线 / 断网** | `navigator.onLine === false`、`ENETUNREACH`、DNS/TLS 握手失败 | 立即（$< 200\text{ ms}$） | 立即绕过云端；直接路由至本地运行时。 |
| **限流额度耗尽** | `HTTP 429 Too Many Requests` + `Retry-After` / `x-ratelimit-reset-tokens` | 收到响应头时立即 | 触发短周期限流冷却；切往本地模型而非阻塞用户体验。 |
| **上游过载 / 宕机** | `HTTP 500, 502, 503, 504` 或 `HTTP 408` | 收到状态码时立即 | 递增 *circuit-breaker* 失败计数器；将当前请求本地 *failover*。 |
| **流式 *SLA* 停顿（灰故障）** | ***TTFT* 看门狗**（$T_{\text{first\_delta}} > T_{\text{TTFT\_max}}$）与 ***ITL* 停滞看门狗**（*SSE* 分块间隔 $> T_{\text{stall\_max}}$） | `TTFT_max = 1500–2500 ms`，`ITL_stall = 3000 ms` | 调用 `AbortController.abort()` 挂起中的云端 `fetch()` 流；将状态交接至本地运行时。 |

### 2.2 客户端侧 *Circuit Breaker* 状态机

在长达 10 分钟的云端部分降级期间，若让*每一个*用户请求都先等 2 秒 *TTFT* 超时再失败，会给每轮对话强加 $2\text{ s}$ 的无效等待。**滑动窗口 *Circuit Breaker*** 可以消除重复的超时惩罚：

* **`CLOSED`（正常）：** 请求尝试云端执行。环形缓冲区追踪最近 $W = 20$ 个请求（或 $60\text{ s}$ 窗口）。若失败率（5xx + 429 + *TTFT* 看门狗中止）超过阈值 $p_{\text{fail}} \ge 0.30$（或连续 $3$ 次失败），转换至 `OPEN`。
* **`OPEN`（边缘生存模式）：** 所有非关键请求立即绕过云端（$0\text{ ms}$ 网络等待），直接在本地 *WebGPU*/*MLX* 运行时上执行，持续一个冷却期 $T_{\text{cooldown}}$（例如 $30\text{ s}$，带指数退避 + $\pm 20\%$ 抖动）。
* **`HALF-OPEN`（探测）：** $T_{\text{cooldown}}$ 到期后，允许**一个**金丝雀请求（或轻量级非阻塞后台 `/health` 探针）访问云端。若在 *TTFT SLA* 内成功，则转回 `CLOSED`；若失败，则重置为 `OPEN` 并将冷却时间翻倍（封顶 $5\text{ min}$）。抖动可防止同步化的客户端集群在云端恢复瞬间制造惊群过载。

---

## 3. 透明 *Failover* 与状态保留

对于 UI 和下游智能体逻辑而言，云端与边缘后端必须实现完全一致的异步流式契约（发射标准化 OpenAI 风格增量的 `AsyncIterable<StreamChunk>`）。

### 3.1 首 *Token* 前 *Failover* vs. 流中途 *Failover*

*Failover* 分为两种截然不同的状态交接情形：

1. **首 *Token* 前 *Failover*（零 *Tokens* 已输出）：**
   * 云端在向用户输出任何内容 *token* 之前返回 `503`/`429` 或触发 *TTFT* 看门狗。
   * **交接方式：** 客户端取消 `AbortController`，按本地上下文预算压缩对话历史，并将完整 *prompt* 干净地派发给本地 *WebGPU*/*MLX* 模型。用户仅感知到略高的 *TTFT*（$\sim 1.8\text{ s}$ 而非 $0.4\text{ s}$），且 UI 零报错。

2. **流中途 *Failover*（部分前缀已渲染）：**
   * 假设云端已经流式输出了 $k = 42$ 个 *tokens*（`"To configure the TLS listener in NGINX, first..."`），随后卡死超过 $3\text{ s}$（GPU 节点被抢占或上游代理重置）。此时你**不能**清空用户屏幕或从头重来，否则会造成极其割裂的 UI 破坏。
   * **续写前缀交接：** 客户端捕获已展示给用户的累积部分助手字符串 $Y_{\text{partial}}$，将其作为**助手预填充续写**（或在对话模板中作为不带结束符 `<|eot_id|>` 的原始补全后缀）追加上去，并在 `[Compacted_Messages + Y_partial]` 上运行本地 *prefill*。
   * **分词器边界陷阱：** 由于云端模型（如 GPT-4o `o200k_base` 或 DeepSeek-V3）与本地 3B 模型（如 Llama-3 `tiktoken` 128K 或 Qwen2.5 151K）使用**不同的词表与 *BPE* 合并规则**，交接时必须传递 ***UTF-8* 文本**，绝不能传原始 *token IDs*！此外，如果云端连接恰好在 *UTF-8* 多字节字符或空白符中间断开，在送入本地 *WASM*/*MLX* 分词器重新分词前，必须剔除尾部残缺的 Unicode 替换字节（`\uFFFD`）。如果 $Y_{\text{partial}}$ 恰好停在半个单词处（例如 `"configur"`），将 `"configur"` 作为前缀文本喂给本地模型，会促使本地分词器对 `"configur"` 分词并无缝接续（`"ation"`），保持语法连贯性。

```typescript
// 概念示例：带 TTFT/ITL 看门狗与续写交接的统一流包装器
async function* streamWithEdgeFailover(
  messages: ChatMessage[],
  localRuntime: EdgeRuntime,
  policy: HybridPolicy
): AsyncGenerator<string> {
  let emittedText = "";
  const abortCtrl = new AbortController();

  if (circuitBreaker.allowCloud() && navigator.onLine) {
    try {
      const cloudStream = fetchCloudSSE(messages, abortCtrl.signal, {
        ttftTimeoutMs: policy.ttftBudgetMs,   // 例如 1500 ms
        itlStallTimeoutMs: policy.itlMaxMs,   // 例如 3000 ms
      });
      for await (const delta of cloudStream) {
        emittedText += delta;
        yield delta;
      }
      circuitBreaker.recordSuccess();
      return;
    } catch (err) {
      abortCtrl.abort();
      circuitBreaker.recordFailure(err);
      // 干净地回落到本地边缘生存引擎
    }
  }

  // 针对更小的本地 VRAM/上下文窗口进行上下文适配
  const adapted = await compactContextForEdge(messages, emittedText, localRuntime);
  for await (const delta of localRuntime.generateStream(adapted)) {
    yield delta;
  }
}
```

### 3.2 上下文窗口截断与滚动摘要

前沿云端 API 动辄容纳 $64\text{K–}200\text{K}$ *tokens* 的对话历史、检索到的 *RAG* 片段与工具 schemas。在运行 3B Q4 模型的消费级笔记本或浏览器标签页上，试图 *prefill* $64\text{K}$ *tokens* 会引发两次灾难性故障：
* ***KV Cache OOM*：** 即便使用 *GQA*（$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$，$L = 28$ 层，*FP16*），*KV* 占用也高达：
  $$M_{\text{KV}} = 2 \times 28 \times 8 \times 128 \times 2\text{ B} \times N_{\text{ctx}} = 114{,}688\text{ B/token} \approx 112\text{ KB/token}$$
  在 $N_{\text{ctx}} = 64{,}000$ 时，仅 *KV* 一项就消耗 **$7.17\text{ GB}$**，直接击穿浏览器 `maxBufferSize`（$1\text{–}4\text{ GB}$）与 8 GB 笔记本 RAM！而在 $N_{\text{ctx}} = 4{,}096$ 时，*KV* 仅消耗 **$448\text{ MB}$**。
* ***Prefill* 延迟墙：** 在没有硬件 *Tensor Cores* 的 *WebGPU* 上（有效 *FP16* 约 $\sim 3\text{–}8\text{ TFLOPS}$），在 3B 模型上 *prefill* $64\text{K}$ *tokens* 需要约 $\sim 3.84 \times 10^{14}\text{ FLOPs} \implies 48\text{–}128\text{ 秒}$ 的 *TTFT*！

因此，在交接给边缘模型之前，**上下文压缩器（*Context Compactor*）**必须使用**本地模型的精确分词器**（因为不同分词器的 *token* 计数会相差 $5\text{–}15\%$）强制执行严格的本地 *token* 预算 $B_{\text{local}}$（例如 $4{,}096$ 或 $8{,}192$ *tokens* 减去 `max_new_tokens`）：

1. **系统与工具 *Schema* 裁剪：** 将冗长的云端工具调用 JSON schemas 与数页长的系统 *prompts* 替换为紧凑的端侧调优系统指令（$<300$ *tokens*）以及仅当前活跃的工具子集。
2. **固定头部 + 滚动尾部窗口：** 始终保留 `System_Prompt`（第 0 轮）+ `Most_Recent_Turns`（$T_{n-2}, T_{n-1}, T_n$）+ `Y_partial`。
3. **后台滚动摘要：** 在云端健康时，或在轮次间隙通过本地 1B/3B 模型异步地将较早被淘汰的轮次 $[T_1 \dots T_{n-3}]$ 压缩为一个致密的 $250$-*token* `<conversation_summary>` 块，保存在客户端 *IndexedDB*/*SQLite* 中。发生 *failover* 时，边缘模型看到的是 `[Compact_System, Summary, Recent_Turns, Y_partial]` —— 在 $2\text{K–}4\text{K}$ 预算内保留了完整的语义连贯性。

---

## 4. 隐私保护本地路由

*Failover* 是被动响应；**隐私路由**则是主动预防。在任何 *prompt* 跨越网络接口之前，设备端的**预检 *PII* 与敏感度卫士**会在 $<10\text{ ms}$ 内检查载荷：

1. **第一层 —— 确定性模式与熵扫描（$<1\text{ ms}$）：** 正则 + Luhn/校验和验证器（检测信用卡号、SSN、JWT、AWS/OpenAI/GitHub 密钥前缀 `sk-`、`AKIA`、`ghp_`）、针对 base64 密钥的香农熵检查（$H > 4.5\text{ bits/char}$），以及显式的用户/工作区策略标签（`sensitivity: "restricted"`）。
2. **第二层 —— 紧凑设备端 *NER* 分类器（$5\text{–}15\text{ ms}$）：** 一个量化的 $20\text{–}60\text{ MB}$ BERT/DeBERTa-v3-xsmall *ONNX*/*WASM* *token* 分类器，用于识别 `PERSON`、`ORG`、`LOC`、`MEDICAL_CONDITION` 与 `ACCOUNT_ID`。

依据企业策略，检测到敏感内容后触发以下两条路径之一：
* **严格本地钉死（零出域）：** 任何包含 *PII*/凭证的轮次（或一旦被污染的整个会话）被排他性地固定在本地 *MLX* / `llama.cpp` / *WebGPU* 运行时执行，同时抑制云端遥测，使原始 *prompts* 绝不触及远程日志。
* **本地脱敏-突发云调用-还原（假名化）：** 当包含孤立 *PII* 实体的文档确实需要前沿模型推理能力时，客户端在本地将实体替换为可逆占位符（`"Draft a termination notice for [PERSON_1] at [EMAIL_1]"`），将脱敏后的 *prompt* 发往云端前沿模型，并在 *SSE* 分块到达时于本地确定性地将 `[PERSON_1]` $\rightarrow$ `"Alice Vance"` 还原。*（边界警示：间接准标识符——如唯一职称 + 日期——无法被简单实体替换捕获；高安全等级工作负载必须使用严格本地钉死。）*

---

## 5. 端侧草稿 / 云端验证的投机协同

除了 *fallback* 与隐私保护之外，端侧与云端模型还可以在**单次生成内部**通过**分布式投机解码（*Distributed Speculative Decoding*）**协同工作：

* **机制：** 客户端在本地运行一个快速的 $0.5\text{B–}1.5\text{B}$ 草稿模型（例如在 Apple Silicon *MLX* 上以 $>120\text{ tok/s}$ 运行的 Qwen2.5-0.5B），生成 $\gamma$ 个候选 *tokens* $(x_1, \dots, x_\gamma)$ 及其草稿概率 $q(x_i \mid x_{<i})$。客户端将 `[prompt_delta, x_1 ... x_gamma, q_1 ... q_gamma]` 发送给运行 $70\text{B–}405\text{B}$ 目标验证器的云服务器。
* **云端验证：** 云服务器在**单次并行前向传播**（验证 *prefill*）中评估全部 $\gamma + 1$ 个位置，计算目标概率 $p(x_i \mid x_{<i})$，执行标准的无损投机拒绝采样（以概率 $\min(1, p_i / q_i)$ 接受 $x_i$，并在首次拒绝处从 $\text{norm}(\max(0, p_i - q_i))$ 采样），然后在一次 HTTP/*gRPC* 响应中返回被接受的前缀长度 $\alpha \in [0, \gamma]$ 及奖励/修正 *token* $x_{\alpha+1}$。

### 5.1 广域网延迟不等式（协同何时胜出 vs. 败北）

与节点内投机解码（草稿与验证间通过 *NVLink*/*HBM* 通信耗时 $<10\ \mu\text{s}$）不同，端云投机在每个验证周期都要支付一次**网络往返时间（$T_{\text{RTT}}$）**：

$$T_{\text{spec\_cycle}} = \gamma \cdot T_{\text{edge\_tok}} + T_{\text{RTT}} + T_{\text{cloud\_verify}}(\gamma + 1)$$

将其与以云端 *decode* 单步时间 $T_{\text{cloud\_tok}}$ 生成 $(\alpha + 1)$ 个 *tokens* 的标准自回归云端流式输出对比：

$$\text{加速成立} \iff \gamma \cdot T_{\text{edge\_tok}} + T_{\text{RTT}} + T_{\text{cloud\_verify}}(\gamma + 1) < (\alpha + 1) \cdot T_{\text{cloud\_tok}}$$

**具体数值演算：**
* **劣势区间（高 *RTT*，快云端）：** 若 $T_{\text{RTT}} = 80\text{ ms}$，$\gamma = 4$，$\alpha = 3$（净产出 $4$ *tokens*），$T_{\text{edge\_tok}} = 8\text{ ms}$，$T_{\text{cloud\_verify}} = 35\text{ ms}$，且 $T_{\text{cloud\_tok}} = 20\text{ ms}$（$50\text{ tok/s}$）：
  $$T_{\text{spec\_cycle}} = 32 + 80 + 35 = 147\text{ ms}\ \text{vs.}\ 4 \times 20 = 80\text{ ms}\quad (\mathbf{慢了\ 1.84\times!})$$
* **获胜区间（低 *RTT* 区域边缘 *PoP* + 重型 405B 云端 + 更大 $\gamma$ / 树状草稿）：** 若 $T_{\text{RTT}} = 12\text{ ms}$，$\gamma = 10$（或树状草稿产出 $\alpha = 7$，净产出 $8$ *tokens*），$T_{\text{edge\_tok}} = 5\text{ ms}$，$T_{\text{cloud\_verify}} = 55\text{ ms}$，且 $T_{\text{cloud\_tok}} = 45\text{ ms}$（405B 上约 $22\text{ tok/s}$）：
  $$T_{\text{spec\_cycle}} = 50 + 12 + 55 = 117\text{ ms}\ \text{vs.}\ 8 \times 45 = 360\text{ ms}\quad (\mathbf{快了\ 3.08\times!})$$

即便原始挂钟加速比有限，**云端 GPU *decode* 占用时间仍会下降 $(\alpha + 1)\times$**（将 8 次串行 *memory-bound decode* 步合并为 1 次计算高效的验证步），大幅削减云服务器算力成本，同时允许端侧 UI 乐观地先投机渲染草稿 *tokens*，仅在罕见拒绝时视觉回滚。

---

## 6. 混合决策引擎流程图

```mermaid
flowchart TD
    Req["入站用户轮次 + 对话历史"] --> PII{"本地预检 PII / 策略扫描"}
    PII -->|"检测到受限 PII (零出域)"| Compact["上下文压缩器 (本地分词器预算)"]
    PII -->|"PII 可脱敏"| Redact["本地掩码实体 (Token 映射表)"]
    PII -->|"公开 / 非敏感"| NetCheck{"在线且 Circuit Breaker 为 Closed 或 Half-Open?"}
    Redact --> NetCheck

    NetCheck -->|"否 (离线 / Circuit OPEN)"| Compact
    NetCheck -->|"是"| Mode{"启用端侧草稿投机且低 RTT?"}

    Mode -->|"是"| Draft["端侧 0.5B-1.5B 生成 Gamma 个草稿 Tokens"]
    Draft --> CloudVerify["云端目标并行验证 RPC"]
    CloudVerify -->|"接受前缀 + 奖励 Token"| StreamOut["还原 PII (如需要) + 输出流"]
    CloudVerify -->|"503 / 429 / 超时"| Trip["更新 Circuit Breaker + 取消请求"]

    Mode -->|"否"| CloudStream["云端 SSE 流 (挂载 TTFT 与 ITL 看门狗)"]
    CloudStream -->|"健康分块"| StreamOut
    CloudStream -->|"429 / 503 / TTFT > 1.5s / ITL 停滞 > 3s"| Trip

    Trip --> Compact
    Compact -->|"保留系统指令 + 摘要 + 最近轮次 + 部分输出"| LocalRun["Edge 运行时 (WebGPU / MLX / llama.cpp)"]
    LocalRun --> StreamOut
```

---

## 7. *Failover* 执行时序：云端停滞切换至本地边缘生存

```mermaid
sequenceDiagram
    participant UI as "客户端 UI"
    participant Engine as "混合策略引擎"
    participant Cloud as "云端 API (前沿 70B+)"
    participant Edge as "本地运行时 (WebGPU / MLX 3B)"

    Note over UI,Edge: 第一阶段 - 正常云端流式输出
    UI->>Engine: "提交第 1 轮 (公开 Prompt)"
    Engine->>Cloud: "POST /v1/chat/completions (TTFT 定时器 = 1500ms)"
    Cloud-->>Engine: "HTTP 200 SSE 增量 (TTFT = 320ms)"
    Engine-->>UI: "流畅输出 tokens"

    Note over UI,Edge: 第二阶段 - 流中途停滞与透明 Failover
    UI->>Engine: "提交第 8 轮 (18K 云端上下文)"
    Engine->>Cloud: "POST /v1/chat/completions (TTFT 定时器 = 1500ms)"
    Cloud-->>Engine: "HTTP 200 + 已输出 14 个 tokens (Y_partial)"
    Note over Cloud: "云端 GPU 挂起或上游返回 503 / 连接重置"
    Engine->>Engine: "ITL 看门狗触发 (>3000ms) -> abort() + 熔断 Circuit Breaker"
    Engine->>Engine: "压缩 18K 历史 -> 3.5K 摘要 + 最近轮次 + Y_partial"
    Engine->>Edge: "Prefill 压缩上下文 + Y_partial 续写"
    Edge-->>Engine: "生成剩余 tokens (端侧 25-70 tok/s)"
    Engine-->>UI: "从第 15 个 token 起无缝续接 (UI 零报错)"
```

---

## 导航

* **上一篇：** [← 01 — *Edge Runtimes* 与统一内存架构](./01-edge-runtimes-and-unified-architecture.md)
* **上级：** [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md)
* **下一篇：** [03 — 科学 *Benchmarking* 方法论 →](./03-scientific-benchmarking-methodology.md)
