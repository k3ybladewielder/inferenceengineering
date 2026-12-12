# 03 — *Session-Aware* 与前缀路由

[← 上一篇：02 — *Semantic Caching*](./02-semantic-caching.md) | [关卡 11 概览](./README.md) | [下一篇：04 — 流量控制与可靠性 →](./04-traffic-control-and-reliability.md)

---

传统 Web 负载均衡器会将请求均匀分散到各台服务器，这会无意中摧毁 GPU 前缀缓存，迫使每个副本重复计算完全相同的 *prompt* 前缀。本文讲解推理感知路由器如何在跨副本间保留 *Key-Value* 缓存局部性，同时防止热门前缀过载。

## 核心概念与基础术语

* ***KV Cache*（*Key-Value Cache*）：** 为 *prompt tokens* 计算出的中间注意力 Key 与 Value 张量，存储在 GPU ***HBM***（高带宽显存）或 CPU ***DRAM*** 中，使后续步或后续轮次无需重新计算。
* ***Prefill*、*Decode* 与 *FLOPs*：** ***Prefill*** 并行处理全部输入 *prompt tokens*（对于 $P$ 参数模型与 $L$-*token prompt*，约需 $2 \cdot P \cdot L$ 次浮点运算，即 ***FLOPs***）。***Decode*** 按顺序每次生成一个输出 *token*。
* ***Tensor Parallelism*（*TP*）、*FP8* 与 *Tensor Cores*：** ***Tensor Parallelism*** 将模型层切分至多颗 GPU（例如 `TP=4`）。***FP8*** 是一种在专用 GPU 矩阵单元（***Tensor Cores***）上执行的 8 位浮点格式，算力以 ***TFLOP/s***（$10^{12}$ FLOP/s）或 ***PFLOPs***（$10^{15}$ FLOPs）衡量。
* ***GQA*（*Grouped-Query Attention*）：** 一种让多个查询头共享更少 Key/Value 头（例如 8 个 *KV* 头）的注意力设计，可大幅缩减每 *token* 的 *KV Cache* 显存。
* ***Prefix Caching*（`RadixAttention` / `APC` / `KV Cache Reuse`）：** 引擎级能力，在共享前导 *token* 前缀的请求间复用已存储的 *KV* 块。**SGLang `RadixAttention`** 在**基数树（*radix tree*）**（压缩前缀树）中索引前缀，而 **vLLM `APC`（*Automatic Prefix Caching*）**则按哈希索引固定大小的 *token* 块。
* ***TTFT* 与 *ITL*：** ***TTFT*（*Time to First Token*）**是直到输出第 1 个 *token* 的等待时间；***ITL*（*Inter-Token Latency*）**是相邻输出 *tokens* 之间的时间间隔。
* **轮询（*Round-Robin*）、最少连接（*Least-Connections*）与 *LRU* 淘汰：** 标准代理（`kube-proxy`、NGINX、Envoy）按顺序轮流分发请求（***Round-Robin***）或选择打开套接字最少的节点（***Least-Connections***）。***LRU*（最近最少使用）淘汰**在 *HBM* 填满时丢弃最久未用的 *KV* 块。
* **一致性哈希（`xxHash64`、`BLAKE3`、`Jump`、`HRW`、`Maglev`）：** 从路由键（`session_id` 或经 `xxHash64`/`BLAKE3` 计算的快速前缀哈希）到副本的确定性映射，使增减 1 个节点仅迁移约 $\sim 1/N$ 的键。***Jump Consistent Hash*** 是一种零内存 $O(\ln N)$ 桶映射器（仅支持尾部扩缩），而 **会合哈希（*Rendezvous Hashing / HRW*）**与**虚拟节点哈希环 / *Maglev*** 则能干净处理任意宕机节点。
* **热门前缀过载（*Hot-Prefix Overload*）与有界负载一致性哈希（*Bounded-Load Consistent Hashing*）：** 当某一个热门 *prompt*（Zipf 偏斜）压垮其唯一指派的 GPU 时，即发生**热门前缀过载**。**有界负载一致性哈希**利用不均衡因子 $\epsilon$ 强制实施每副本负载上限（`Cap`），沿着确定性探测序列将多余流量溢写至温热的备用副本。
* ***KV* 抢占与队头阻塞（*Head-of-Line Blocking*）：** 当过载 GPU 驱逐或暂停活跃 *decode* 请求以腾出 *HBM* 时发生 ***KV preemption***。当请求排队在繁重 *prefill* 任务之后导致尾部延迟（***P95*/*P99***）飙升时，即发生 **队头阻塞**。
* **推理原生路由器（*SGLang Router*、*vLLM Production Stack / LMCache*、*NVIDIA Dynamo*）：** 通过 ***Prometheus***、***ZMQ***（ZeroMQ）或 ***NATS*** 消息追踪实时前缀分布与副本队列深度的路由器，在缓存亲和度与队列等待时间之间动态权衡。
* **分离式 *Serving*、*RDMA*、*NIXL* 与 *NVMe*：** 将 ***Prefill*** GPU 与 ***Decode*** GPU 分离，并通过 ***RDMA***（远程直接内存访问）/ ***NIXL*** 零拷贝网络传输计算好的 *KV* 块，或将冷 *KV* 块卸载至 CPU *DRAM* / ***NVMe*** SSD。

---

## 1. 为何朴素负载均衡会摧毁 *Prefix Caching* 与 *RadixAttention*

现代 LLM *serving engines*——如 **SGLang**（`RadixAttention`）、**vLLM**（`Automatic Prefix Caching / APC`）和 **TensorRT-LLM**（`KV Cache Reuse`）——会在 GPU *HBM*（及 CPU *DRAM* 层）中跨请求保留计算好的 *Key-Value*（*KV*）张量，并按前缀 *token* 块或基数树建索引。当入站请求与常驻 *KV Cache* 条目共享长度为 $L_{\text{hit}}$ *tokens* 的前缀时，引擎可完全跳过这 $L_{\text{hit}}$ 个 *tokens* 的 *prefill* 计算。

### 1.1 前缀复用的物理收益

考虑一个多轮编程智能体或企业 *RAG* 流水线，在 **Llama-3-70B *FP8*** 部署（4× H100 上 $TP=4$）上发送一段 **$16,384$-*token* 共享前缀**（系统指令 + 工具定义 + 代码库上下文），后接一条 $256$-*token* 的新用户消息：
* ***Prefill* 计算成本：** 稠密 *Transformer prefill* 需要约 $\approx 2 \cdot P \cdot L$ *FLOPs*：
  $$2 \times 70 \times 10^9 \times 16,384 \approx 2.29 \times 10^{15}\text{ FLOPs (2.29 PFLOPs)}$$
  在 4× H100 上以约 $\sim 1,200\text{ TFLOP/s}$ 的实际聚合 *FP8 Tensor Core* 吞吐量（计入注意力显存流量与集合同步开销），一次**冷缓存未命中**仅纯 *prefill* 计算就会产生 **$\approx 1,900\text{ ms}$** 的延迟，之后才能输出第 1 个 *token*！
* **温热前缀缓存命中：** 仅对 $256$ 个新后缀 *tokens* 执行 *prefill* 需要 $2 \times 70 \times 10^9 \times 256 \approx 35.8\text{ TFLOPs}$（外加在注意力计算时读取缓存的 *KV* 块），将 ***TTFT* 从 $\sim 1,900\text{ ms}$ 骤降至 $\sim 35\text{–}60\text{ ms}$** —— 实现 **$30\times\text{–}50\times$ *TTFT* 缩减**与 **$98.4\%$ 的 *prefill* GPU *FLOPs* 节省**！

### 1.2 *Round-Robin* / *Least-Connections* 的灾难

传统 Kubernetes Services（`kube-proxy`）、NGINX 与 Envoy 默认在一组 $N$ 个相同 GPU 副本之间采用 ***Round-Robin*** 或 ***Least-Connections*** 负载均衡。由于每个 GPU 副本各自维护独立的 *HBM KV Cache*（就像拥有各自独立内存字典的单独 Python 进程），将连续对话轮次随机撒向不同副本会迫使每个副本从零重算共享系统 *prompt*：

1. **单会话命中率崩塌：** 如果一个智能体在 $N=16$ 个副本的 *Round-Robin* 集群上运行 8 轮循环，第 1 轮落到副本 0，第 2 轮落到副本 1，第 3 轮落到副本 2……**每一轮都砸在冷副本上，前缀缓存命中率为 $0\%$！** 哪怕转完 16 轮绕回副本 0，第 1 轮的 *KV* 块也很可能早已被其他租户流量的 *LRU* 压力淘汰。
2. **全集群 *KV HBM* 冗余复制（$N\times$ 浪费）：** 对于热门共享系统 *prompts*（例如 500 个并发用户共享同一个 10k-*token* 编程助手 *prompt*），*Round-Robin* 将请求撒遍全部 $N=16$ 个副本。每个副本都必须在 *HBM* 中实例化并保留一份该 10k-*token KV Cache* 的冗余副本！
   * 对于 Llama-3-70B（*GQA* 8 个 *KV* 头，80 层，$d_{\text{head}}=128$，*FP8* = $1\text{ byte}$）：
     $$\text{KV/token} = 2 \times 80 \times 8 \times 128 \times 1\text{ B} = 163,840\text{ bytes} \approx 160\text{ KB/token}$$
     一个 16k-*token* 前缀占用 **$2.56\text{ GB}$ 的 *HBM***。将其冗余复制到 $16$ 个副本上会白白浪费 **$40.96\text{ GB}$ 宝贵的 *HBM***，而不是仅将其固定在 $1\text{–}2$ 个副本上，把集群其余 *HBM* 留给不同的用户上下文！

---

## 2. 基于前缀哈希与 *Session ID* 的一致性哈希

为了恢复 *KV Cache* 局部性，*gateway* 必须将共享前缀或同一对话的请求确定性地路由至**同一个副本**，同时在副本扩缩容或崩溃时将键迁移抖动（*key churn*）降至最低。

### 2.1 选择路由键：`session_id` vs. `prefix_hash`

| 路由键策略 | 构造方式 | 优势 | 盲区 |
| :--- | :--- | :--- | :--- |
| **`session_id` / `conversation_id`** | 显式 HTTP 请求头（`x-session-id`）或线程 ID。 | 极简 $O(1)$ 字符串哈希；干净隔离多轮用户状态。 | 错失**跨用户**前缀复用（1,000 个用户共享同一份 12k-*token* 系统 *prompt* + *RAG* 文档仍会分散到 $N$ 个副本上！）。 |
| **规范化前缀分块哈希** | 对前 $K$ 个字符/*tokens*（如 `system` *prompt* + `tools` + 初始 `documents`，或按块对齐的 512-*token* 分块）做分词或字节切片，并通过 `xxHash64` / `BLAKE3` 哈希。 | 无需任何客户端请求头，即可自动同时捕获**单用户多轮复用***与***跨用户共享前缀复用**。 | 若 *prompts* 在第 $K$ 个 *token* 之后分叉（例如第 2 轮在系统 *prompt* 之后追加了 500 个 *tokens*），则需要层级最长前缀匹配。 |
| **层级前缀哈希** | 在固定 $B$-*token* 分块（如 $B=64$ *tokens*）上计算滚动块哈希 `[h_0, h_1, ..., h_m]`。 | 精确镜像 vLLM 的 *APC* 块哈希表；匹配任意深度前缀（`system` + `doc` + `turn_1` + `turn_2`）。 | 路由器状态/CPU 开销略高于单一 `session_id` 哈希。 |

### 2.2 哈希环 vs. *Jump Consistent Hash* vs. 有界负载哈希

标准 `hash(key) % N` 在自动扩缩容时会失效（从 $N=8 \to 9$ 增加 1 个副本会重映射 $\sim 89\%$ 的键，引发**全集群缓存风暴**）。生产级 *gateways* 采用专用的一致性哈希算法：

1. ***Jump Consistent Hash*（Lamping & Veach, 2014）：**
   一种无状态、**零内存**算法，在 **$O(\ln N)$ 时间**内将 64 位键映射到 `[0, num_buckets - 1]` 桶中，具备精确均匀均衡性与最小键迁移（增加一个桶仅移动 $1/N$ 的键）：
   ```python
   def jump_consistent_hash(key: int, num_buckets: int) -> int:
       b = -1
       j = 0
       while j < num_buckets:
           b = j
           key = ((key * 2862933555777941757) + 1) & 0xFFFFFFFFFFFFFFFF
           j = int((b + 1) * (1 << 31) / ((key >> 33) + 1))
       return b
   ```
   *局限性：* 仅支持从尾部（`bucket N-1`）收缩或扩张。若 `[0..15]` 中的 3 号副本崩溃，则更适合使用 **Rendezvous Hashing (HRW)** 或 **虚拟节点哈希环 / Maglev 表**，以便在不移动其余 ID 的前提下移除任意宕机副本。

2. **有界负载一致性哈希（Mirrokni et al., Google）：**
   纯一致性哈希存在**热门前缀过载问题**：若某一个爆款智能体系统 *prompt* 产生了集群 $40\%$ 的流量，分配给它的那颗孤立 GPU 会被 200 个排队请求压垮，而其余 $15$ 颗 GPU 利用率却只有 $5\%$！
   **有界负载哈希**利用不均衡参数 $\epsilon \in [0.1, 0.5]$（例如 $c = 1 + \epsilon = 1.25$）为每个副本强制设定严格的负载上限：
   $$\text{Cap} = \left\lceil (1 + \epsilon) \cdot \frac{\sum_{i=1}^{N} L_i + 1}{N} \right\rceil$$
   其中 $L_i$ 是副本 $i$ 当前的活跃负载（在途请求数或待处理 *prefill tokens*）。若首选一致性哈希副本 $r_0$ 满足 $L_{r_0} < \text{Cap}$，则路由至 $r_0$（保留温热 *KV Cache*）。若 $L_{r_0} \ge \text{Cap}$，则确定性地遍历哈希探测序列 $(r_1, r_2, \dots)$ 直至找到第一个低于 $\text{Cap}$ 的副本——从而打造一个**温热的次级副本**，而非随机打散负载！

---

## 3. 前缀感知 + 负载感知复合路由

有界负载一致性哈希使用的是二值容量阈值（`< Cap`）。现代推理原生路由器——***SGLang Router***、***vLLM Production Stack*（*LMCache Router*）**与 ***NVIDIA Dynamo***——用 **KV 感知 + 负载感知复合路由**取代了盲目哈希，实时追踪前缀究竟驻留在*哪里*。

### 3.1 朴素 *Round-Robin* vs. 前缀感知有界负载路由对比

```mermaid
flowchart TD
    Req["入站请求 (16k 共享前缀 + 256 新 Tokens)"] --> Strat{"路由架构"}

    Strat -->|"朴素 Round-Robin"| RR["轮询: R0 -> R1 -> R2 -> R3"]
    RR --> RR0["R0: 冷未命中 (16k Prefill)"]
    RR --> RR1["R1: 冷未命中 (16k Prefill)"]
    RR --> RR2["R2: 冷未命中 (16k Prefill)"]
    RR0 --> ResRR["结果: ~0% 命中率, HBM 中 4x 冗余 KV, ~1900 ms TTFT"]
    RR1 --> ResRR
    RR2 --> ResRR

    Strat -->|"前缀感知有界负载"| Trie["1. 在路由器 RadixTree / 块映射表中查找前缀"]
    Trie --> Match["2. 按匹配前缀长度 (L_hit) 排序副本"]
    Match --> LoadCheck{"3. 主副本负载 < 有界 Cap / 成本阈值?"}
    LoadCheck -->|"是 (队列健康且 KV 空闲)"| Primary["路由至粘性副本 (温热 KV 命中)"]
    Primary --> ResWarm["结果: 跳过 98% Prefill, ~45 ms TTFT"]
    LoadCheck -->|"否 (热门前缀过载)"| Spill["路由至下一个最低成本空闲副本 (重建并追踪)"]
    Spill --> ResSpill["结果: 防止尾部延迟爆炸, 将热门前缀扩展至 2 个副本"]
```

### 3.2 生产级架构方案

#### A. *SGLang Router*（近似 *RadixTree* + 缓存阈值切换）
*SGLang Cache-Aware Router* 在 *gateway* 内存中维护一棵**轻量级近似 *RadixTree***（定期执行与 *worker HBM* 容量相匹配的 *LRU* 剪枝），而非在每次请求时跨网络轮询完整 *KV* 表：
1. 对于 *prompt* $p$，将 $p$ 的 *token*/字符前缀与每个 *worker* 的近似树匹配，得到 `matched_len[w]`。
2. 检查集群负载均衡度：计算 $\text{imbalance} = \max_w(\text{queue}_w) - \min_w(\text{queue}_w)$（或比值 $\max/\min$）。
3. **缓存亲和模式（集群均衡）：** 选择 $w^* = \arg\max_w \text{matched\_len}[w]$ 的 *worker*，以最大化 *RadixAttention* 复用。
4. **负载均衡模式（不均衡 / 热门前缀）：** 当 `imbalance > balance_abs_threshold` 且 `max / min > balance_rel_threshold` 时，切换至**最短队列 *worker*** $w_{\min}$ 以保护尾部延迟，并将 $p$ 插入 $w_{\min}$ 的近似树中，使后续突发流量自然地在 $w^*$ 与 $w_{\min}$ 之间均衡分布。

#### B. *vLLM Production Stack* / *LMCache Controller*
副本通过 Prometheus/*ZMQ* 暴露实时引擎指标（`vllm:num_requests_running`、`vllm:num_requests_waiting`、`vllm:gpu_cache_usage_perc` 以及前缀缓存块事件）。路由器结合：
* **前缀哈希亲和度：** 在 `block_size=16` *token* 分块上执行最长前缀块匹配。
* ***KV* 压力惩罚：** 避免将长 *prompt* 路由至 `gpu_cache_usage_perc > 90%` 的副本，因为落到那里会立即触发活跃 *decode* 请求的 ***KV* 块抢占或淘汰**！

#### C. *NVIDIA Dynamo KV-Aware Planner*（显式时间-成本模型）
Dynamo 不依赖启发式阈值，而是利用 *workers* 通过 *NATS*/*ZMQ* 发布的实时***KV* 块创建/淘汰事件**，精确建模将 *prompt* $p$（总长度 $L_{\text{total}}$）路由至副本 $r$ 的**首 *token* 时间成本**：

$$\text{Score}(r, p) = w_{\text{overlap}} \cdot \underbrace{\big(L_{\text{total}} - L_{\text{matched}}(r, p)\big)}_{\text{需要 Prefill 的 Tokens}} + w_{\text{load}} \cdot \underbrace{\text{PendingPrefillTokens}(r)}_{\text{队列等待工作量}} + w_{\text{decode}} \cdot \underbrace{\text{ActiveDecodeLoad}(r)}_{\text{KV 与带宽压力}}$$

注意这一公式背后的物理美感：**如果副本 $r_0$ 持有 16,000 个已缓存前缀 *tokens*（$L_{\text{matched}} = 16,000$），但其前方已排队了 40,000 个 *tokens***，那么只要满足以下条件，空闲副本 $r_1$（$L_{\text{matched}} = 0$，$\text{PendingPrefillTokens} = 0$）就会胜出：
$$t_{\text{prefill}}(16,000) < t_{\text{queue\_wait}}(40,000)$$
也就是说，路由器**精确地在物理交叉点处溢出**：当在空闲 GPU 上从头重算 *KV Cache* 比在温热 GPU 后面排队等待更快时，立即切走！

---

## 4. 多轮粘性路由与有界负载溢出时序

```mermaid
sequenceDiagram
    participant Agent as "编程智能体"
    participant LB as "前缀感知路由器"
    participant R0 as "副本 0 (主)"
    participant R1 as "副本 1 (备)"

    Note over Agent,R1: "第 1 轮: 冷启动 -> 粘性指派"
    Agent->>LB: "第 1 轮 (16k 系统 Prompt + 查询 1)"
    LB->>LB: "前缀哈希 -> R0 (load=2 < Cap=8)"
    LB->>R0: "分发第 1 轮"
    R0-->>LB: "Prefill 16k + Decode (TTFT 1.9 s) -> KV 缓存在 R0 HBM"
    LB-->>Agent: "流式返回第 1 轮响应"

    Note over Agent,R1: "第 2 轮: 命中温热 KV Cache"
    Agent->>LB: "第 2 轮 (16k + 第 1 轮 + 查询 2)"
    LB->>LB: "前缀匹配 -> R0 (L_hit=16.5k, load=3 < Cap=8)"
    LB->>R0: "分发第 2 轮"
    R0-->>LB: "RadixAttention 命中! 仅 Prefill 120 tokens (TTFT 42 ms)"
    LB-->>Agent: "流式返回第 2 轮响应"

    Note over Agent,R1: "第 3 轮: 热门前缀突发超出 R0 的有界负载"
    Agent->>LB: "第 3 轮 (16k + 第 1-2 轮 + 查询 3)"
    LB->>LB: "前缀匹配 -> R0, 但 R0 load=12 >= Cap=8 (队列激增!)"
    LB->>LB: "遍历探测 / 评分 -> 选择空闲 R1 (load=1 < Cap=8)"
    LB->>R1: "将第 3 轮溢出至 R1"
    R1-->>LB: "在 R1 重建 KV (TTFT 1.95 s vs 在 R0 排队 >5 s)"
    LB->>LB: "更新路由器 RadixTree: 前缀现同时在 R0 与 R1 上预热"
    LB-->>Agent: "流式返回第 3 轮响应 (尾部延迟受保护)"
```

---

## 5. 缓存命中率 vs. 尾部延迟权衡

调节亲和度与负载均衡之间的旋钮（有界负载 $\epsilon$、SGLang 的 `balance_rel_threshold` 或 Dynamo 的 $w_{\text{overlap}}/w_{\text{load}}$ 比值），决定了一条经典的 U 形尾部延迟曲线：

| 区间 | 策略配置 | 前缀命中率 | 集群 *Prefill* 容量 | *P99 TTFT* 与 *ITL* 表现 |
| :--- | :--- | :---: | :---: | :--- |
| **纯负载均衡** ($\epsilon \to 0$) | 最少队列 / *Round-Robin* | $\sim \frac{1}{N} \approx 5\text{–}10\%$ | **严重退化**（每颗 GPU 都在浪费算力重算相同 *tokens*） | 极低 *RPS* 下方差低，但在中等 *RPS* 下随着 *prefill* 队列爆炸出现**灾难性饱和悬崖**。 |
| **纯粘性 / 无界** ($\epsilon \to \infty$) | 严格一致性哈希 | $\sim 90\text{–}98\%$ | 均匀流量下 *FLOP* 复用最大化 | Zipf/热门前缀流量下出现**严重队头阻塞与 *P99* 尖峰**；一颗 GPU 发生 *OOM*/抢占而同伴却在闲置。 |
| **有界负载 / 成本感知甜蜜点** ($\epsilon \approx 0.2\text{–}0.35$) | 负载上限内走亲和；超限按成本溢出 | $\sim 75\text{–}90\%$ | 接近最优（热门前缀按需求比例自然复制到 $2\text{–}k$ 颗 GPU 上！） | 在均匀与偏斜工作负载下均实现**最低 *P95*/*P99 TTFT* 与 *ITL***。 |

### 关键细节：自扩展的热门前缀
在有界负载或成本感知路由中，热门前缀会**按其请求速率成比例地自动复制**，无需人工配置：
* 冷门/罕见前缀始终固定在 **1 个副本**上（零 *HBM* 浪费）。
* 超过单 GPU $\text{Cap}$ 的中等热门前缀会确定性地溢出到**探测位 #2**，预热第二个副本使其有效吞吐量翻倍，同时在这 2 个副本间仍维持约 90% 的缓存命中率。
* 庞大的全局系统 *prompt* 会自然地预热**恰好与其 *RPS* 需求相匹配的副本数**，将集群其余资源留给长尾 *prompts*。

### 与分离式 *Prefill*/*Decode* 的交互（衔接第 9 关）
在 ***Prefill*** 池与 ***Decode*** 池物理分离的集群中：
* **前缀感知路由主要作用于 *Prefill* 池**（通过温热 *Radix*/*APC* 块或 CPU/*NVMe KV* 存储如 *Mooncake*/*LMCache* 跳过冗余 *prefill FLOPs*）。
* 一旦 *Prefill* 节点完成计算，仅新生成的 *KV* 增量（或完整 *KV* 块）通过 ***RDMA*/*NIXL*** 传输至一台纯粹根据**空闲 *KV HBM* 容量与活跃 *batch decode* 利用率**选出的 ***Decode* 节点**——将前缀亲和度与 *decode* 显存压力彻底解耦！

---

[← 上一篇：02 — *Semantic Caching*](./02-semantic-caching.md) | [关卡 11 概览](./README.md) | [下一篇：04 — 流量控制与可靠性 →](./04-traffic-control-and-reliability.md)
