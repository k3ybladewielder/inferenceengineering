# 05 — 管理策略：*Pinning*、准入、*Eviction* 与防抖动

[← 上一篇：*Offloading* 层级](./04-offloading-hierarchy.md) · [关卡 5 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md)

---

当 GPU 显存、系统 RAM 与固态硬盘都塞满缓存的对话历史时，服务器必须决定保留哪些块、降级哪些块以及丢弃哪些块。本节将阐明保护活跃请求免遭数据损坏、防止一次性批任务冲刷共享提示词，以及阻止内存层级陷入 *thrashing* 的核心规则。

## 核心概念与基础术语

* **KV Cache 与内存层级（Tier 1 VRAM、Tier 2 Pinned RAM、Tier 3 NVMe）：** 跨三个层级保存的 Key-Value 注意力块：**Tier 1**（高速 GPU **VRAM / HBM**）、**Tier 2**（经 **PCIe** 连接的锁页 **Pinned Host RAM**）以及 **Tier 3**（**NVMe SSD** 闪存）。
* **Prefill、Decode、TTFT、ITL、QPS 与 SLA：** ***Prefill*** 处理输入提示词；***Decode*** 逐个生成输出 *token*。**TTFT** 是首字延迟；**ITL** 是 *token* 间延迟；**QPS** 是每秒查询数；**SLA（Service Level Agreement）**是向用户承诺的延迟目标。
* **异步 DMA（`d2h_stream`、`h2d_stream`）、`cudaEvent_t`、`io_uring` 与 `cuFile`：** 在后台于 VRAM 与 RAM 之间（**D2H** = Device-to-Host 溢出；**H2D** = Host-to-Device 预取）或在 RAM/GPU 与 NVMe 之间（**`io_uring`**、**`cuFile`**）搬运块的硬件传输。**`cudaEvent_t`（`dma_fence`）**是一个 GPU 完成标记，通过 `cudaEventQuery(...) == cudaSuccess` 检查传输是否已完成。
* **链式哈希 APC、RadixTree 与叶节点优先不变量（Leaf-First Invariant）：** 后续块依赖于先前块的前缀缓存索引。在**叶节点优先不变量**下，更深的（序列末尾）块必须先于更早的（共享根）块被淘汰，从而使父前缀永不变成孤儿。
* **引用计数固定（`ref_count`、`dma_pin`）与序列抢占（Sequence Preemption）：** 每个物理块都追踪一个 **`ref_count`**（正在使用它的活跃请求数加上活跃 DMA 传输数）。任何 `ref_count > 0` 的块都处于 **pinned（固定）**状态，绝不能被淘汰。如果 100% 的 VRAM 都被运行中的请求固定（`free_blocks == 0`），调度器必须执行**序列抢占**——暂停并换出或重计算一个较低优先级的运行中请求以释放其块。
* **`dirty_in_vram` 与 Clean-First Eviction：** `dirty_in_vram` 是一个布尔标志，指示某个 VRAM 块尚未备份到 Tier 2 RAM 或 Tier 3 NVMe。**Clean-first 淘汰**优先丢弃 `dirty_in_vram == false` 的块，因为它们可以零 PCIe 写入流量地立即释放。
* **LRU、LFU、W-TinyLFU 与抗扫描性（Scan Resistance）：** **LRU（Least Recently Used）**淘汰最久未被访问的块（借助双向链表 + 哈希表可实现 $O(1)$，但当大型一次性提示词冲走热共享提示词时会出现**抗扫描失效**）。**LFU（Least Frequently Used）**淘汰访问频率最低的块；**W-TinyLFU（Windowed TinyLFU）**使用衰减的频率计数，使陈旧的热度尖峰随时间消退。
* **GDSF、HiCache、LMCache、MoE 与会话 TTL 租约：** **GDSF（Greedy-Dual-Size-Frequency）**、**SGLang HiCache** 与 **LMCache** 是成本感知策略，综合权衡命中频率、字节大小与重计算代价（对于大型稠密模型或 **MoE，Mixture-of-Experts** 混合专家模型尤为高昂）。**会话 TTL（Time-To-Live）租约**在**双峰轮间间隔**（短暂的工具调用暂停 vs. 较长的人类阅读停顿）期间保护活跃用户的块。
* **准入控制（Admission Control）、幽灵缓存（Ghost Cache）、写放大（Write Amplification）、DWPD 与 IOPS：** **准入控制**决定新生成的块是否根本值得进入更低层级，防止 **NVMe 写放大**（磨损 SSD 寿命的过度闪存写入，寿命以 **DWPD，Drive Writes Per Day** 衡量）以及 **IOPS**（每秒输入/输出操作数）浪费。**幽灵缓存（*Ghost Cache*）**（或紧凑型**布隆过滤器 / *Bloom filter***）仅保存最近见过块的极小 64 位哈希，使得前缀仅在第二次出现时才写入 NVMe（**第二次命中写入 / *Write-on-Second-Hit***）。
* **缓存抖动（Cache Thrashing）、工作集（$W_{\text{active}}$）与水位线滞回（Watermark Hysteresis）：** 当活跃数据（**工作集 $W_{\text{active}}$**）超出某层容量时就会发生**缓存抖动**，导致块在各层间无休止地乒乓搬运。**高/低水位线滞回**在达到高阈值（如 90% 满）时启动后台溢出，并在降至低阈值（如 80% 满）时停止，以批量化传输并预留突发余量。
* **防震荡（`pin_boost`）、背压（$B_{\max}$）与一致性哈希：** **防震荡**检测在冷却窗口 $\Delta t_{\text{osc}}$ 内被重新加载的块并提升其优先级（`pin_boost`），或施加**调度器背压**（降低最大并发批大小 $B_{\max}$）。**一致性哈希**将同一会话的后续轮次路由到同一 GPU 副本（**粘性会话 / *sticky sessions***），使已缓存的前缀保持热状态。

---

## 1. 为何朴素缓存替换会在分层 LLM *Serving* 中失效

在传统 CPU/Web 缓存（如 Redis、Linux Page Cache）中，每次缓存未命中的惩罚相对均匀，对象彼此独立，且一旦插入即不可变。***KV Cache* 管理违背了全部三条假设**：

1. **运行期可变性与固定（*Pinning*）：** 属于当前运行中请求或正在进行的异步 DMA 传输（`d2h_stream` / `h2d_stream`）的块无论存在多久都**绝不能**被淘汰。
2. **结构化前缀依赖：** 在链式哈希 APC 或 *RadixTree* 中，淘汰较早的块（`[0..15]`）会导致所有后代块（`[16..16000]`）在数学上不可达或沦为孤儿，除非严格遵守叶节点优先不变量。
3. **高度异构的未命中代价：** 重算一段深达 $32\text{K}$ *token* 的前缀消耗约 $\sim 3\text{–}6\text{ s}$ 的 *Tensor Core* 算力，而重算一段 $64$ *token* 的后缀仅需 $<2\text{ ms}$。同样地，从 *Pinned RAM* 重载一个块只需 $\sim 3\ \mu\text{s/token}$，而重算则需 $\sim 120\ \mu\text{s/token}$。
4. **剧烈 *Thrashing* 与 SSD 磨损：** 在超售的多租户负载下，朴素 LRU 会把每一个一次性提示词晋升到所有层级中，将热共享系统提示词逐出，并白白消耗 NVMe 写入寿命。

---

## 2. 运行中块的引用计数固定（*Pinning*）

每一个物理 *KV* 块描述符（`BlockMeta`）在有资格被淘汰或跨层迁移之前，都必须维护显式的引用计数器（`ref_count`）与状态标志：

```text
struct BlockMeta {
    uint32_t phys_id;
    uint64_t prefix_hash;
    uint32_t ref_count;       // 正在固定该块的活跃序列数 + 活跃 DMA 操作数
    uint32_t prefix_depth;    // 序列中的 token 偏移 / 块索引 (代价代理指标)
    uint64_t last_access_ns;  // 上次命中或创建的单调时间戳
    uint32_t hit_frequency;   // 衰减访问计数 (用于 LFU / TinyLFU)
    Tier     tier;            // VRAM | PINNED_RAM | NVME | FREED
    bool     dirty_in_vram;   // 若尚未备份至 RAM/NVMe 则为 true
    cudaEvent_t dma_fence;    // 异步 H2D/D2H 拷贝进行期间非空
};
```

### *Pinning* 不变量

可以把 `ref_count` 想象成 Python 内部的对象引用计数：只要至少还有一个活跃请求或后台 DMA 拷贝持有某个物理 *KV* 块的引用，内存管理器就被禁止回收或覆写那片 GPU 显存。

* **序列执行固定（`ref_count >= 1`）：**
  当一条请求命中了 500 个已缓存前缀块并新分配了 10 个块时，这 510 个块的 `ref_count += 1`。即便该序列需要花 15 秒流式输出 500 个 *token*，它的块也会被**严格固定**（`ref_count > 0`），被排除在淘汰队列之外。
* **异步 DMA 固定（`dma_fence` / `dma_pin`）：**
  当 `d2h_stream` 正在将块从 VRAM 拷贝至 *Pinned RAM*——或者 `h2d_stream` 正在将其预取进某个 VRAM 槽位时——该块的 `ref_count` 保持 $\ge 1$（或 `dma_in_flight = true`）。只有当 `cudaEventQuery(dma_fence) == cudaSuccess` 确认硬件拷贝已完成后，后台管理器才递减固定计数并将块转换至 `Evictable`（或 `Offloaded`）状态。
* **抢占例外：**
  如果 VRAM 100% 被活跃运行序列固定（例如所有活跃请求都在 *decode* 中变长并触及 `free_blocks == 0`），***eviction* 无法释放任何 `ref_count == 0` 的块**。此时调度器必须触发**序列抢占**（暂停并换出或丢弃重算最低优先级的*运行中*请求，释放其 `ref_count`，并将其块归还空闲池）。

---

## 3. 块生命周期状态机

物理 *KV* 块在 `ref_count`、缓存驻留状态与 DMA 完成栅栏的共同控制下，沿清晰定义的状态机流转：

```mermaid
stateDiagram-v2
    [*] --> Freed: 池初始化

    Freed --> Active: 为 Prefill / Decode 分配 (ref_count = 1)
    Active --> Active: 并发请求共享命中 (ref_count += 1)
    Active --> Cached: 最后一个活跃请求完成或释放 (ref_count == 0)

    Cached --> Active: 新请求缓存命中 (ref_count += 1)
    Cached --> Evictable: 触发降级 (超出 VRAM 水位线)

    Evictable --> Active: 回收前夕晚期命中 (抢救成功, ref_count = 1)
    Evictable --> Offloading: 选中溢出 (固定 DMA Fence, 启动 D2H / io_uring)
    Evictable --> Freed: 直接丢弃不溢出 (低价值 / Tier 2 或 3 已有备份)

    Offloading --> Offloaded: cudaEvent / io_uring 完成 (驻留于 RAM 或 NVMe)
    Offloaded --> Prefetching: 在 Tier 2 或 Tier 3 命中 (分配 VRAM, 启动 H2D / cuFile)
    Prefetching --> Active: 预取 Fence 完成 (驻留于 VRAM, ref_count = 1)
    Offloaded --> Freed: 从最低层级淘汰 (TTL 过期或该层已满)
```

---

## 4. *Eviction* 策略：从经典 LRU/LFU 到成本感知策略

当某一层的空闲块数量跌破其低水位线阈值时，淘汰引擎从 `ref_count == 0` 的池中挑选牺牲块（在前缀树/链中强制执行**叶节点优先顺序**，确保父块比子块存活更久）。

### 4.1 最近最少使用（LRU）
* **规则：** 淘汰 `last_access_ns` 最小的未固定叶节点块。
* **优势：** 借助双向链表 + 哈希表达到 $O(1)$ 复杂度；能自然适应多轮对话中的局部近期热度迁移。
* **缺陷：** 对访问频次与重计算代价完全盲目。一个一次性的 $64\text{K}$-*token* 批量摘要任务会向 VRAM 冲刷 $4{,}000$ 个块，直接**淘汰掉被 500 QPS 交互式流量共用的 $4\text{K}$ 系统提示词**（“抗扫描性失效”）。

### 4.2 最不经常使用（LFU）与窗口化 TinyLFU（W-TinyLFU）
* **规则：** 淘汰访问频率 `hit_frequency` 最低的块（配合指数衰减或周期性减半，避免陈旧的历史热度尖峰永久霸占缓存）。
* **优势：** 对一次性长提示词扫描免疫；将共享系统提示词与热门 RAG 文档牢牢钉在 Tier 1 VRAM 中。
* **缺陷：** 当热点负载迁移时反应较慢，且纯 LFU 忽略了重新生成某个块的*昂贵程度*。

### 4.3 优先级感知 / 成本感知淘汰（GDSF / 深度与层级感知评分）

现代 LLM *serving* 缓存（受 **Greedy-Dual-Size-Frequency**、**SGLang HiCache** 与 **LMCache** 启发）按**每字节期望净效用**为每个候选牺牲块 $b$ 打分——综合平衡命中概率、重计算/重载节省的成本以及会话存活度：

$$\text{Score}(b) = \text{TierPriority}(b) \times \frac{f_{\text{decay}}(b) \cdot \big(C_{\text{recompute}}(b) - C_{\text{reload}}(b)\big)}{\text{Size}(b)} + \alpha \cdot \text{SessionTTL}(b)$$

$\text{Score}(b)$ 中的关键领域特定因子：

1. **前缀深度与叶节点优先惩罚：**
   在因果 *Transformer* 中，前缀块 $0$ 拥有比块 $500$ **高得多的扇出价值**（成千上万分支共享 `[0..15]`，而 `[8000..8015]` 可能只属于单条分支）。更实际地说，一旦块 $i$ 缺失，所有 $> i$ 的块都无法作为前缀被复用！因此，淘汰**严格优先移除更深的叶节点块**，天然让浅层的共享根节点保持热驻留。
2. **重计算代价 vs. 重载延迟：**
   * 属于算力密集型 MoE/超大稠密模型（$C_{\text{recompute}}$ 极高）或已在 *Pinned RAM* 中存有备份（$C_{\text{reload}}$ 极小，即 `dirty_in_vram == false`）的块，从 VRAM 降级到 RAM 的边际损失远低于没有任何 RAM/NVMe 备份的直接丢弃。
   * ***Clean-First Eviction*：** 优先淘汰**在 Tier 2 RAM 中已有完全相同副本**的 VRAM 块（`dirty_in_vram == false`），因为释放它们需要 **0 PCIe 写入带宽**！
3. **活跃会话 TTL / 多轮租约：**
   交互式聊天/智能体用户呈现出**双峰轮间间隔**（人类阅读耗时 $5\text{–}60\text{ s}$，或工具执行耗时 $0.5\text{–}10\text{ s}$）。赋予显式的**会话 TTL 租约**（或租户 SLA 等级：如 `realtime-agent` vs. `batch-eval`）可在 Tier 2 RAM 中保护活跃用户的近期对话状态，同时激进降级过期或纯批处理会话至 Tier 3 / Freed。

---

## 5. 准入策略：将缓存污染拦截在门外

*Eviction* 决定*什么离开*；**准入控制（*admission control*）**决定*新计算的块是否配进入某一级缓存*。无条件的“全写入全层级”会导致 **PCIe 饱和与 NVMe 写放大**。

1. **二次命中 / 试用期准入（布隆过滤器 / 幽灵缓存 *Ghost Cache*）：**
   * **不要**在首次见到新计算的单轮块时就立即将其溢出写入 NVMe（甚至 Tier 2 RAM）。
   * 维护一个极小的内存**幽灵缓存（*Ghost Cache*）**（本质上是一个轻量级 Python `dict` 或环形缓冲区，仅存储 64 位 `prefix_hash` + 时间戳——每块仅占 $\sim 8\text{ B}$ 而非 $32\text{ KiB}$–$2.5\text{ MiB}$ 的实际 *KV* 张量，元数据足迹缩小 $4{,}000\times$–$300{,}000\times$！）。
   * 只有当某个前缀哈希**第二次**出现时（即一次“幽灵命中”，证明存在真实复用价值！），才将其准入持久化 NVMe SSD 层（**二次命中写入 / *Write-on-Second-Hit***）。这能将 NVMe 写入流量削减 **$50\%\text{–}80\%$**，保护 SSD 寿命（DWPD）并将 PCIe 带宽留给热点预取。
2. ***Decode* 尾部过滤：**
   * 在 *decode* 阶段生成的输出 *token* 极少跨不同用户共享，除非它是延续同一对话记录的多轮会话。批处理/无状态补全（`n_turns == 1`、`stream_complete`）可将生成的输出块标记为**不可缓存（`no_admit`）**，或除非声明了多轮 `session_id`，否则跳过 Tier 3 持久化。
3. **最小前缀长度 / 计算比闸门：**
   * 避免将区区 $16$-*token* 的零碎尾部卸载到 NVMe，因为 SSD 随机 IOPS 与元数据开销已超过重算 $16$ 个 *token* 的 $<1\text{ ms}$ 成本。仅对长度 $\ge N_{\min}$（例如 $\ge 256$ *tokens* / $\ge 4\text{ MB}$）的连续大块执行卸载。

---

## 6. 跨内存层级防止缓存 *Thrashing*

当活跃工作集 $W_{\text{active}}$ 超出某一层的容量 $C_{\text{tier}}$ 时，就会发生**缓存 *thrashing***，导致块不停地在层级间乒乓来回（`VRAM → RAM → VRAM` 或 `RAM → NVMe → RAM`），使系统耗费在搬运块上的 PCIe/I/O 带宽超过了用于有效推理的计算工作。

### 抵御多层 *Thrashing* 的四道工程防线

1. **高/低水位线滞回（High/Low Watermark Hysteresis）：**
   绝不在 100% 利用率时同步逐块淘汰。为每层配置两个阈值——例如：
   * `VRAM_HIGH_WATERMARK = 90%`（后台异步溢出开始降级最冷的未固定块）
   * `VRAM_LOW_WATERMARK = 80%`（后台溢出停止，为突发的入站 *prefill* 保留 $10\%$ 的余量缓冲）。
   滞回机制将 DMA 溢出批量合并为大块连续清扫，并在不阻塞调度器的情况下吸收突发分配尖峰。
2. **带宽预算限流的 *Offloading*（PCIe 准入节流）：**
   限制后台 D2H 溢出吞吐量上限（例如 $\le 30\%$ 可用 PCIe 带宽），并赋予 **H2D 预取绝对高于 D2H 溢出的优先级**。如果 PCIe 已被预取流量跑满，直接干净地丢弃最低价值的未固定 VRAM 块（`Evictable -> Freed`），而非堆积无界的 D2H 溢出队列去抢占活跃请求的 PCIe 带宽！
3. **基于冷却期内重载检测的防抖动（防震荡 / Anti-Oscillation）：**
   如果一个块刚从 VRAM 降级到 RAM，又在极短的冷却窗口 $\Delta t_{\text{osc}}$（如 $< 500\text{ ms}$）内立即被预取回 VRAM，就将其标记为 **抖动热点（*thrashing-hot*，`pin_boost`）**并暂停该批块的 *offloading*，或者通过调度器背压收缩允许并发的批大小（$B_{\max}$），使活跃工作集得以装入 Tier 1 VRAM。
4. **缓存感知请求路由 / 粘性会话：**
   在多 GPU 副本集群中，基于 `(prefix_hash[:k], session_id)` 的一致性哈希将第 $t+1$ 轮请求路由回**其 Tier 1/Tier 2 已持有该前缀的同一 GPU 节点**——防止 $N$ 个副本各自独立地重复缓存并抖动同一份 $W_{\text{active}}$。

---

## 7. 超售多租户负载：*Thrashing* vs. 优先级感知管理

考虑一张超售的 GPU（$30\text{ GB}$ *KV* VRAM）同时服务两类并发负载：
* **租户 A（交互式智能体群组）：** $10\text{ GB}$ 共享系统/工具前缀 + 活跃多轮会话（`高频率`、`严格 ITL/TTFT SLA`）。
* **租户 B（一次性批量摘要任务）：** 流式读取各自独立的 $25\text{ GB}$ 文档一次（`零复用`、`低优先级`）。

```mermaid
sequenceDiagram
    participant TenantA as "租户 A (热门智能体前缀, 10 GB)"
    participant TenantB as "租户 B (一次性 25 GB 批任务)"
    participant Naive as "朴素 LRU + 无条件溢出"
    participant Smart as "优先级准入 + 幽灵缓存 + 水位滞回"

    Note over TenantA,Naive: 场景 1: 缓存 Thrashing (朴素 LRU)
    TenantA->>Naive: 请求 A1 (命中 VRAM 中 10 GB 热门前缀)
    TenantB->>Naive: 流式处理唯一 25 GB 文档 (超出 30 GB VRAM)
    Naive->>Naive: 淘汰租户 A 的 10 GB 热门前缀 -> 溢出到 RAM/NVMe!
    TenantA->>Naive: 请求 A2 到达 -> VRAM 未命中!
    Naive->>Naive: 通过 PCIe 重载 10 GB (中途反过来淘汰租户 B!)
    Note over Naive: 乒乓效应打满 PCIe 并让所有人的 TTFT/ITL 飙升!

    Note over TenantA,Smart: 场景 2: 优先级感知准入与防抖动
    TenantA->>Smart: 请求 A1 (10 GB 前缀: 高频 -> 在 VRAM 中固定/高分保留)
    TenantB->>Smart: 流式处理唯一 25 GB 文档
    Smart->>Smart: 幽灵缓存检查: 租户 B 前缀首次出现 -> 绕过 Tier 3 NVMe!
    Smart->>Smart: 水位淘汰将租户 A 的高分块保留在 VRAM 中
    Smart->>Smart: 随着滑动窗口推进，淘汰租户 B 较早的未固定分块
    TenantA->>Smart: 请求 A2 到达 -> 100% VRAM 命中 (零 PCIe 流量, TTFT ~40ms)
```

---

## 导航

* [← 上一篇：*Offloading* 层级](./04-offloading-hierarchy.md)
* [关卡 5 概览](./README.md)
* [主文档索引](../../README.md) · [完整教学大纲](../../syllabus.md)
