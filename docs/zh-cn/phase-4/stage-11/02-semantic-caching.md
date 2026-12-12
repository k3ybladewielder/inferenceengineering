# 02 — *Semantic Caching*

[← 上一篇：01 — 动态路由与 *Model Cascading*](./01-dynamic-routing-and-model-cascading.md) | [关卡 11 概览](./README.md) | [下一篇：03 — *Session-Aware* 与前缀路由 →](./03-session-aware-and-prefix-routing.md)

---

精确匹配 Web 缓存很少命中自然语言 *prompts*，因为用户会以略微不同的措辞表达同一个问题。本文讲解 *AI gateways* 如何利用稠密向量嵌入、内存相似度索引、严格校验护栏（*guardrails*）以及租户级失效机制，在毫秒级以零 GPU 算力服务重复意图。

## 核心概念与基础术语

* **精确字节缓存与 `SHA-256`：** 传统缓存以原始输入字符串的精确加密哈希（`SHA-256`）为键，无法命中同义改写的请求。
* **稠密向量嵌入与 *Semantic Caching*：** **嵌入（*embedding*）**将文本映射到 $\mathbb{R}^d$ 中表示其语义的定长数值向量。***Semantic Caching*** 为这些向量建立索引，使同义改写的 *prompts* 无需运行 GPU *prefill* 或 *decode* 即可匹配先前的已回答请求。
* ***TTFT* 与 *E2E* 延迟：** ***TTFT*（*Time to First Token*）**是直到第一个输出 *token* 到达的延迟；***E2E*（端到端）延迟**是直到响应结束的总耗时。
* ***ANN*（近似最近邻，*Approximate Nearest Neighbor*）：** 在亚线性时间内于数据集中找到最接近向量的搜索算法，以极小的精度损失换取免于穷举 $O(N)$ 扫描。
* ***RAG*（检索增强生成）与 *PII*：** ***RAG*** 在查询时将检索到的外部文档注入 *prompt*。***PII*（个人身份信息）**是绝不能跨组织边界泄露的敏感用户或租户数据。
* **双编码器（*Bi-Encoder*）vs. 交叉编码器（*Cross-Encoder*）与 *NLI*：** **双编码器**将单个 *prompt* 独立编码为向量，以便缓存条目可以预先建索引。**交叉编码器**通过全注意力联合处理 `(query, candidate)` 对——非常适合边缘区域的 ***NLI*（自然语言推理）**蕴含校验，但复杂度为 $O(N)$，对于主检索过慢。
* **套娃表征学习（*Matryoshka Representation Learning / MRL*）：** 一种训练方法，将最具信息量的特征打包进嵌入向量的前导维度中，使向量可以被截断（例如 $d=768 \to 256$）以节省 RAM 与算力。
* ***ONNX Runtime*、*TensorRT*、*INT8* 量化与 *AVX-512 VNNI*：** ***ONNX Runtime*** 执行导出为开放 ONNX 格式的模型，在 CPU 上常使用由 ***AVX-512 VNNI*** 向量指令加速的 ***INT8* 静态量化**（8 位整数）。***TensorRT*** 在 GPU ***Tensor Cores*** 上编译并运行量化模型。**序列去填充（*Sequence unpadding*）**与**微批处理（*micro-batching*）**可避免在填充 *tokens* 上浪费算力，并在并发请求间摊销权重读取开销。
* **L2 归一化、余弦相似度、*SIMD* 与 *FMA*：** **L2 归一化**用向量的欧几里得长度（$\|u\|_2$）对其进行缩放，使其成为长度为 $1$ 的单位向量。**余弦相似度**衡量两个向量间的夹角；在单位向量上，它退化为通过 ***SIMD***（单指令多数据）***FMA***（融合乘加）CPU 指令执行的点积。
* ***HNSW*（分层可导航小世界图）与 *SQ8*：** ***HNSW*** 是一种内存多层邻近图（类似于跳表），支持 $O(\log N)$ *ANN* 搜索，受 `M`（每节点边数）、`efConstruction`（建图束宽）与 `efSearch`（查询束宽）控制。***SQ8*（标量量化）**将 `float32` 坐标（4 字节）压缩为 `int8`（1 字节），节省 $4\times$ RAM。**过滤 *HNSW*（*Filtered HNSW*）**可避免将向量检索与租户过滤结合时出现图遍历死胡同或空 top-$k$ 结果。
* ***IVF-PQ*（倒排文件 + 乘积量化）与 *ADC*：** ***IVF*** 通过 $k$-means 将 $\mathbb{R}^d$ 划分为 $K$ 个 Voronoi 单元（`nlist`），仅探测最近的 `nprobe` 个单元。***PQ*** 将每个向量切分为 $m$ 个子向量，并将每段编码为 1 字节的质心 ID。***ADC*（非对称距离计算）**预先计算一张小型查询-质心距离表，使候选打分仅需 $m$ 次查表。
* **各向异性（*Anisotropy* / 窄锥现象）：** *Transformer* 嵌入空间的一种特性，同一领域内毫无关联的句子已经共享 $0.55\text{–}0.75$ 的余弦相似度，迫使语义缓存必须运行在严格的 $0.98+$ 阈值之上。
* **词法、字面量与极性护栏（*Guardrails*）：** 确定性的检索后校验，在返回缓存命中前验证数字、日期、代码标识符以及否定词（`not`、`never`、`disable` vs. `enable`）完全一致。
* ***SSE*（*Server-Sent Events*）：** 当客户端请求 `stream=true` 时，缓存命中必须重放的 HTTP 流式格式（`data: {...}\n\n` + `data: [DONE]\n\n`）。
* ***TTL* 与语料库快照版本控制：** ***TTL*（*Time-To-Live*）**限定缓存条目的有效存活期。**语料库快照版本控制**（`corpus_version` / `doc_id:etag`）在源文档更新时以 $O(1)$ 使过期 *RAG* 答案失效。
* **回指 / 共指（*Anaphora / Coreference*）与上下文查询改写：** **回指**指代依赖前序对话轮次的代词或指代语（`"Why did it crash?"`），在语义缓存前必须完成消解（或直接绕过缓存）。

---

## 1. 动机：最快、最省钱的 *Token* 是根本无需生成的 *Token*

传统 Web 缓存以精确字节相等（`SHA-256(URL + query_params)`）作为键。对于自然语言 LLM 工作负载，由于用户表达相同意图时存在轻微的词法变化，精确字节缓存的命中率通常低于 $<5\%$：
* `"How do I reset my Kubernetes kubeconfig context?"`
* `"how to reset kubeconfig context in k8s?"`

***Semantic Caching*** 用 *prompt* 嵌入上的稠密向量相似度取代了精确字符串相等，将端到端延迟从 **$800\text{–}4,000\text{ ms}$**（GPU *prefill* + *decode*）削减至 **$3\text{–}10\text{ ms}$**（CPU/GPU 嵌入 + 内存 *ANN* 查找），并为缓存命中消除 **$100\%$ 的 GPU 计算成本**。

然而，朴素的语义缓存是静默生产缺陷的臭名昭著之源：返回过期 *RAG* 事实、跨租户泄露 *PII*，或在单词否定（`"not"`、`"without"`、`"$100"` vs `"$1000"`）上给出完全相反的答案。因此，生产级语义缓存需要**亚 5 ms 嵌入推理**、**缓存友好的 *ANN* 索引**、**严格阈值校准**、**确定性词法/实体护栏**以及**上下文感知失效机制**。

---

## 2. 亚 5 ms 低延迟嵌入模型

为了让语义缓存真正降低 *TTFT*，嵌入 + 向量检索 + 护栏的组合流水线必须在远低于 **$10\text{ ms}$**（理想为 **$3\text{–}7\text{ ms}$**）内完成，从而在典型 GPU *TTFT*（$100\text{–}500\text{ ms}$）之下留出充裕余量。正如 `F.cosine_similarity` 比较两个 PyTorch 嵌入向量一样，内存近似最近邻索引在亚毫秒内将入站 *prompt* 向量与数百万条缓存向量进行比较——前提是必须由确定性护栏校验否定词或数字未曾翻转语义：

### 2.1 双编码器架构与量化执行

语义缓存采用**双编码器（*bi-encoders*）**（将 *prompt* $p$ 独立嵌入 $\mathbb{R}^d$）而非交叉编码器（交叉编码器需对缓存中的每一对 $(p, c_i)$ 运行全自注意力，每次查询复杂度为 $O(N)$）。

* **模型选择：** 紧凑型 *Transformer* 编码器（$22\text{M–}110\text{M}$ 参数，$6\text{–}12$ 层），如 `all-MiniLM-L6-v2`（22M，$d=384$）、`bge-small-en-v1.5`（33M，$d=384$），或支持**套娃表征学习（*MRL*）**的 `nomic-embed-text-v1.5`——它将方差最大的语义信息集中在前导维度，使嵌入可以从 $d=768 \to 256$ 截断而召回率几乎不降，同时将 RAM 与点积延迟削减 **$3\times$**。
* ***ONNX Runtime* / *TensorRT* 加速：**
  * **静态量化（*INT8*）：** 在 ***AVX-512 VNNI*** CPU（或 *sidecar* GPU 上通过 *TensorRT* 的 *FP16*/*INT8 Tensor Cores*）上将线性投影与注意力矩阵乘量化至 *INT8*，可减少模型权重访存，在 C++/Rust（`ort` / `onnxruntime`）中对短 *prompt*（$32\text{–}128$ *tokens*）仅需 **$1.8\text{–}3.5\text{ ms}$**。
  * **序列去填充与动态批处理：** 哪怕一个仅 $2\text{ ms}$ 的微批窗口（`max_batch_size=16`）也能在并发 *gateway* 请求间摊销权重加载开销。
* **写入/查询时的 L2 归一化：**
  预先将向量归一化为单位长度（$\hat{u} = \frac{u}{\|u\|_2}$）可将余弦相似度化简为单次 *SIMD* 内积（点积）：
  $$\cos(u, v) = \frac{\langle u, v \rangle}{\|u\|_2 \|v\|_2} = \langle \hat{u}, \hat{v} \rangle = \sum_{i=1}^{d} \hat{u}_i \hat{v}_i$$
  在 *AVX-512* 上，一次 384 维 `float32` 点积仅需 $384 / 16 = 24$ 条 *FMA* 指令（$\sim 10\text{–}15\text{ ns}$）。

---

## 3. 内存向量存储与索引内部机制

一旦算出查询向量 $\hat{q} \in \mathbb{R}^d$，*gateway* 便在 $N$ 条缓存条目（$N = 10^5\text{–}10^8$）中展开检索。

### 3.1 *HNSW*（分层可导航小世界图）

***HNSW*** 是低延迟语义缓存的主导内存 *ANN* 结构。它构建了一张类似于概率跳表的多层邻近图：
* **层级结构：** 第 $L_{\max}$ 层极其稀疏（长程“高速公路”边）；第 $0$ 层包含全部缓存向量及稠密的局部边。
* **搜索机制（$O(\log N)$）：** 查询从顶层入口点进入，贪心地跳向距离 $\hat{q}$ 更近的邻居直到到达局部极小值，再以该节点为新入口点下降至第 $l-1$ 层，最后在第 $0$ 层执行维持大小为 `efSearch` 的动态候选优先队列的最佳优先束搜索。
* **关键调优参数：**
  * `M`（$16\text{–}48$）：上层每个节点的最大双向连接数（第 $0$ 层为 $2M$）。更高的 `M` 以线性 RAM 成本换取高维数据上更高的召回率。
  * `efConstruction`（$100\text{–}400$）：索引插入期间的束宽（越高 = 图连通性越好，写入越慢）。
  * `efSearch`（$32\text{–}128$）：查询时的束宽——直接在延迟（$0.3\text{–}2\text{ ms}$）与召回率之间做权衡。
* **精确 RAM 占用：**
  $$\text{Bytes}_{\text{HNSW}} \approx N \times \Big( 4 \cdot d_{\text{fp32}} + 8 \cdot M_{\text{avg}} \Big) + \text{payload\_metadata}$$
  对于 $N = 10^6$ 个 $d=384$（`float32`）向量且 $M=16$（含第 0 层在内 $M_{\text{avg}} \approx 32$ 条双向 `uint32`/`uint64` 边）：
  $$10^6 \times (1,536 + 256) \approx 1.79\text{ GB RAM}$$
  使用**标量量化（*SQ8* / *INT8*）**可将向量存储压缩 $4\times$ 至 $384\text{ bytes/vec}$，而在高相似度阈值下召回率损失不到 $0.5\%$。
* **过滤 *HNSW* 陷阱：** 若某个租户过滤条件仅匹配 $0.5\%$ 的节点（`tenant_id = "acme"`），朴素**后过滤**会取回全局 top-$k$ 并丢弃 $99.5\%$（导致返回零结果！），而朴素**预过滤**会破坏 *HNSW* 图连通性，因为被跳过的节点会变成死胡同。现代引擎（Qdrant、Redis、Milvus）通过**可过滤 *HNSW***（在匹配子图上动态遍历 / *ACORN* / 在选择度 $< 1\%$ 时回退至暴力 *SIMD* 扫描）来解决该问题。

### 3.2 *IVF-PQ*（倒排文件 + 乘积量化）

当缓存规模扩展到 $10^7\text{–}10^9$ 条目、未压缩 *HNSW* 的 RAM 成本高得令人望而却步时：
1. ***IVF*（粗量化器）：** 通过 $k$-means 将 $\mathbb{R}^d$ 划分为 $K$ 个 Voronoi 单元（`nlist`，例如 $4,096\text{–}65,536$ 个质心）。查询时仅探测最近的 `nprobe` 个单元（$8\text{–}64$）。
2. ***PQ*（细压缩）：** 将每个 $d$ 维向量切分为 $m$ 个维度为 $d/m$ 的连续子向量（例如 $d=384, m=48 \implies 8$ 维分块）。将每个子向量量化到 $256$ 个子质心中最近的一个，仅存储单个 **1 字节编码**（$48\text{ bytes/vector}$ 代替 $1,536\text{ bytes}$ —— **$32\times$ 压缩**！）。
3. **非对称距离计算（*ADC*）：** 每次查询预计算一张查询子向量与全部质心之间的微小 $[m \times 256]$ 距离表，将候选打分简化为 $m$ 次查表与加法。
* **语义缓存的权衡：** *PQ* 会引入量化噪声（$\pm 0.02\text{–}0.04$ 余弦误差）。由于语义缓存要求 **$\ge 0.98$ 余弦精度**，*IVF-PQ* 必须始终包含一步**重排（*re-ranking*）**（使用来自 RAM/SSD 的精确 *INT8*/*FP16* 向量对 top-50 *PQ* 候选执行 `refine`）以防误命中。

### 3.3 生产级向量存储对比

| 引擎 | 核心索引 / 架构 | 延迟（$1\text{M}$ 向量） | 过滤与多租户能力 | 最适用的 *AI Gateway* 场景 |
| :--- | :--- | :--- | :--- | :--- |
| **Redis Stack (RediSearch)** | 内存 *HNSW* + *FLAT*；单分片事件循环或集群模式 | $0.5\text{–}2.5\text{ ms}$ | 混合预过滤 / *HNSW*；每键原生 Redis *TTL*（`EXPIRE`） | 与限流器状态混布的超低延迟 L2 缓存 |
| **Qdrant** | Rust 原生 *HNSW* + `mmap` + *SQ8*/二值量化 | $1.0\text{–}4.0\text{ ms}$ | 自定义**租户感知 *HNSW*** 子图（零跨租户泄露） | 带丰富元数据过滤的大规模多租户 SaaS *gateways* |
| **Milvus / Zilliz** | 分布式 Knowhere C++ 引擎（*HNSW*、*IVF-PQ*、*DiskANN*） | $2.0\text{–}8.0\text{ ms}$ | 分区键 + 位图预过滤；存算分离对象存储 | 跨区域共享的超大规模企业级缓存（$10^8+$ 条目） |

---

## 4. 余弦相似度阈值校准与护栏

### 4.1 为何 `0.85` 会失败而必须使用 `0.98+`

一个常见错误是将缓存阈值设为 `0.80` 或 `0.85`（标准 *RAG* 检索阈值）。在 ***RAG*** 中，检索到相似度为 `0.82` 的相邻片段是有益上下文；而在 ***Semantic Caching*** 中，返回缓存的最终答案会直接替代 LLM 推理——哪怕一次误命中都会向用户交付完全错误的答案。

此外，*Transformer* 嵌入空间呈现出**各向异性（*anisotropy*）**（即*窄锥现象*）：同一领域内任意英文句子的嵌入并不会均匀分布在整个单位超球面上，而是聚集在一个狭窄的圆锥内，天生就共享 **$0.55\text{–}0.75$** 的基线余弦相似度。因此，细微的对抗性或事实性微调扰动在余弦尺度上会处于危险的高位：

| 查询 A | 查询 B（扰动后） | 典型余弦值（`bge-small` / `MiniLM`） | 是否可安全返回缓存？ |
| :--- | :--- | :---: | :---: |
| `"How do I enable TLS 1.3 in Nginx?"` | `"Configure TLS 1.3 on Nginx"` | **`0.978`** | 是（真阳性） |
| `"How do I delete my billing account?"` | `"How do I NOT delete my billing account?"` | **`0.956`** | **否（否定词翻转）** |
| `"What is the API rate limit on Pro tier?"` | `"What is the API rate limit on Enterprise tier?"` | **`0.964`** | **否（实体替换）** |
| `"Convert 100 USD to EUR"` | `"Convert 1000 USD to EUR"` | **`0.987`** | **否（数字字面量替换）** |
| `"Explain Python GIL in 2 sentences"` | `"Explain Python GIL in 2000 words"` | **`0.961`** | **否（约束条件变化）** |

注意最后两行：即便是 **`0.987`** 的余弦相似度，在数字字面量（`100` vs `1000`）、单位、日期、代码标识符或否定词不同时，**单独使用依然不够安全**！

### 4.2 多阶段验证与混合护栏流水线

为了实现接近零的误报率（$<0.01\%$），同时最大化真实同义改写的召回率，生产级语义缓存会强制执行一条**分层流水线**：

```mermaid
flowchart TD
    Req["入站请求 (租户 + 参数 + Messages)"] --> MultiTurn{"1. 可缓存意图与 Turn-0 检查?"}
    MultiTurn -->|"时效敏感 / 工具输出 / 未消解回指"| Miss["绕过缓存 -> 路由至 LLM"]
    MultiTurn -->|"可缓存"| L1["2. 精确 L1 哈希查找 (SHA-256 规范化 Prompt + Model + Temp)"]
    L1 -->|"L1 命中 (<0.2 ms)"| Hit["返回缓存响应"]
    L1 -->|"L1 未命中"| Embed["3. ONNX INT8 双编码器 (<4 ms) -> 单位向量 q"]
    Embed --> HNSW["4. 租户隔离 HNSW 查找 (top_k=5, 过滤: tenant_id + doc_ver)"]
    HNSW --> Sim{"5. 余弦相似度 >= 0.98?"}
    Sim -->|"< 0.98"| Miss
    Sim -->|">= 0.98"| Guard1["6a. 数字 / 日期 / 代码 ID 精确匹配护栏"]
    Guard1 -->|"不匹配 (例如 100 vs 1000)"| Miss
    Guard1 -->|"全部字面量一致"| Guard2["6b. 否定词与极性 Token 差异 (not, no, never, disable vs enable)"]
    Guard2 -->|"检测到极性翻转"| Miss
    Guard2 -->|"通过"| Guard3["6c. 实体 / 关键词重叠或微型 NLI 校验"]
    Guard3 -->|"矛盾 / 实体替换"| Miss
    Guard3 -->|"验证安全命中"| Hit
```

#### 具体护栏实现规则
1. **L1 规范化精确哈希（`<0.2 ms`）：** 规范化空白符、对引号/代码块外内容转小写，并计算 `SHA-256(tenant_id | model_id | temperature_bucket | system_prompt_hash | doc_version | canonical_user_prompt)`。以零嵌入算力处理完全一致的自动重试与轮询循环。
2. **数字、时间与标识符不变性：** 通过正则从查询 $Q$ 与候选 $C$ 中提取所有数字、货币、版本号（`v1.2`、`TLS 1.3`）、UUID、URL 与反引号标识符。要求 `extract_literals(Q) == extract_literals(C)`。若 `100` $\ne$ `1000`，即便余弦达到 `0.992` 也立即拒绝命中。
3. **否定词与情态极性闸门：** 提取否定词与反义词对（`not`、`n't`、`never`、`without`、`except`、`disable`、`enable`、`allow`、`deny`、`increase`、`decrease`）。$Q$ 与 $C$ 之间的任何非对称出现都会强制判为未命中。
4. **边界 *NLI* 交叉编码器（`0.94–0.98` 可选层级）：** 对于落入灰色区间（`0.94 <= cos < 0.98`）的 *prompts*，由超微型 DeBERTa *NLI* 分类器（在 top-1 对上约需 $3\text{ ms}$）验证双向蕴含（$Q \iff C$），而非仅仅话题相关。

---

## 5. 缓存命中 vs. 未命中执行时序

缓存**未命中**时的一项关键系统细节，是将缓存回写**严格移出关键响应路径**（异步后台写入），使缓存建索引绝不给 *TTFT* 或 *E2E* 生成增加延迟。相反，在流式客户端（`stream=true`）发生缓存**命中**时，*gateway* 必须将缓存响应重放为合法的 ***Server-Sent Events*（*SSE*）**帧（`data: {"choices": [{"delta": ...}]}\n\n` + `data: [DONE]\n\n`），以保持传输协议兼容性。

```mermaid
sequenceDiagram
    participant Client as "客户端应用"
    participant GW as "AI Gateway"
    participant Emb as "ONNX Embedder"
    participant Vec as "Qdrant / Redis HNSW"
    participant LLM as "推理副本"

    Note over Client,Vec: "场景 A: 验证通过的 Semantic Cache 命中 (<10 ms)"
    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>Emb: "编码规范化查询 (INT8 ONNX)"
    Emb-->>GW: "384 维单位向量 (3.1 ms)"
    GW->>Vec: "HNSW 搜索 (tenant=acme, doc_ver=v42, top_k=3)"
    Vec-->>GW: "候选 C (cosine=0.986, 1.4 ms)"
    GW->>GW: "运行字面量 + 否定词护栏 (0.2 ms) -> PASS"
    GW-->>Client: "将缓存答案重放为 SSE 分块 (TTFT ~5 ms, $0 GPU)"

    Note over Client,LLM: "场景 B: Semantic Cache 未命中 + 异步回写"
    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>Emb: "编码查询 (3.1 ms)"
    GW->>Vec: "HNSW 搜索 -> 最高 cosine=0.961 (护栏失败: 2024 vs 2025)"
    GW->>LLM: "将 prompt 转发至推理引擎"
    LLM-->>GW: "流式返回 SSE tokens (TTFT 240 ms, E2E 1.8 s)"
    GW-->>Client: "转发实时 SSE tokens"
    GW-)Vec: "异步后台 upsert (向量 + 规范化文本 + TTL + doc_ver)"
```

---

## 6. *TTL*、上下文失效策略与命名空间隔离

### 6.1 *TTL* 与时效可缓存性过滤
并非所有 *prompts* 都应被缓存，且缓存条目也不应永生：
* **易变意图拒绝：** 引用可变世界状态的查询（`"today"`、`"latest"`、`"current price"`、`"status of pod X"`）或设置 `temperature > 0.3` / 显式携带 `cache_control: no-store` 的请求必须完全绕过缓存。
* **分级 *TTLs*：** 静态知识/文档查询赋予长 *TTLs*（$24\text{ h–}7\text{ d}$），而运维摘要则赋予短 *TTLs*（$5\text{–}60\text{ min}$）。注意 Redis 通过 `EXPIRE` 原生使 *HNSW* 键过期，而独立向量数据库要么需要周期性清扫任务，要么需在 *HNSW* 遍历期间配合 `expires_at` 整数载荷过滤条件（`expires_at > now_ts`）。

### 6.2 *RAG* 文档版本失效
在检索增强生成（*RAG*）中，缓存答案不仅取决于用户问题 $Q$，还取决于精确的检索知识状态 $\mathcal{D}_t$：
* **语料库快照版本控制：** 在向量元数据过滤中包含 `corpus_version` 或 `index_generation_id`（`filter: corpus_version == current_v`）。更新单份 HR 制度或 API 规范只需递增 `corpus_version`（或按文档的 `doc_id:etag` 标签），**在 $O(1)$ 内瞬时使过期答案失效**，无需同步扫描或删除数百万向量！
* **细粒度文档标签：** 在缓存的 *RAG* 答案上存储 `source_doc_hashes: ["doc_12:a9f1", "doc_88:3c02"]`。当 `doc_12` 被重新建索引时，通过反向二级索引（`doc_id -> set[cache_key]`）仅使引用了 `doc_12` 的缓存条目失效。

### 6.3 租户与用户 ID 命名空间隔离（安全边界）
**跨租户语义缓存投毒是一种严重的数据泄露攻击面。** 如果租户 A 询问 `"Summarize our Q3 revenue risks"`（该请求注入了租户 A 专有的 *RAG* 上下文或系统 *prompt*），而缓存命中了租户 B 询问的 `"Summarize our Q3 revenue risks"`，租户 B 就会收到租户 A 的机密财务数据！
* **强制分区键：** 每次向量查找与 L1 精确哈希**必须**严格按 `(tenant_id, user_role_acl, system_prompt_hash, model_id)` 划分作用域。
* **物理 vs. 逻辑隔离：** 在 Qdrant/Milvus 中使用原生 `tenant_id` 分片/载荷分区；在 Redis 中为键加前缀并按租户命名空间建索引（或强制 `TAG` 预过滤 `@tenant_id:{acme}`）。除非 *prompt* 被显式标记为 `public_knowledge=true` 且零租户专属上下文，否则绝不允许回落到未分区的全局索引。

---

## 7. 多轮对话陷阱

缓存单轮 FAQ *prompts* 非常直接；但如果用朴素方式缓存多轮对话，则会遭遇灾难性失败：

1. **回指 / 共指陷阱：**
   对话第 2 轮往往依赖上下文：`"Why did it crash?"`、`"Rewrite that in Rust"` 或 `"Summarize the third point"`。仅嵌入最后一条用户消息会把 `"Why did it crash?"` 映射到一段毫不相干对话的解释上！
   * **规则 1（Turn-0 快速路径）：** 仅当 `len(messages) == 1`（不含静态系统 *prompt*）时才直接嵌入独立的用户消息。
2. **历史稀释与命中率指数级崩塌：**
   如果将所有历史轮次 `[u1, a1, u2, a2, u3]` 拼接成一个长字符串用于嵌入，会出现两个问题：
   * 嵌入模型会在 512 *tokens* 处截断，静默丢弃位于长历史末尾的 `u3`（真正的问题！）。
   * `a1` 或 `a2` 中的细微差异会引起组合爆炸式的发散，导致命中率跌向 $0\%$。
3. **多轮缓存的生产级缓解模式：**
   * **上下文查询改写（去上下文化）：** 对于高价值客服机器人，先用轻量快速小模型或启发式规则消解代词（`"Why did it crash?"` $\to$ `"Why did the PostgreSQL WAL writer crash?"`）再查缓存——不过这会增加 $30\text{–}80\text{ ms}$，主要适用于下游目标是昂贵的 405B/推理模型时。
   * **精确前缀 + 轮次窗口哈希：** 对于确定性的自动化多步智能体循环（如遵循相同工具输出状态转移的 CI 排障工作流），将规范化状态前缀 + 当前轮次（`SHA-256(system + tool_history)`）哈希作为元数据分区过滤条件，仅嵌入最后一轮 `user` 消息。

---

[← 上一篇：01 — 动态路由与 *Model Cascading*](./01-dynamic-routing-and-model-cascading.md) | [关卡 11 概览](./README.md) | [下一篇：03 — *Session-Aware* 与前缀路由 →](./03-session-aware-and-prefix-routing.md)
