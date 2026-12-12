# 02 — 分离式架构（*Prefill/Decode Disaggregation*）

> **页面导航：** [上一篇：01 — 高速网络互联](./01-high-speed-network-fabrics.md) | [关卡 9 目录](./README.md) | **下一篇：** [03 — KV 状态传输](./03-kv-state-transport.md)

高效地服务大语言模型之所以困难，是因为处理用户提示词与生成回复对 GPU 硬件提出了截然相反的需求。本文档解释为何在同一批 GPU 上同时运行这两个步骤会引发延迟毛刺与硬件浪费，以及如何通过将它们分离到专职资源池中来彻底解决这一问题。

---

## 核心概念与术语

下文按依赖顺序定义了本文使用的全部推理概念、硬件指标与分布式系统术语：

### 1. LLM *Serving* 与请求生命周期
* ***Token*、提示词（$L_{\text{in}}$）、输出（$L_{\text{out}}$）、`EOS` 与 `max_tokens`：** *token* 是文本的小片段。用户发送长度为 $L_{\text{in}}$ 个 *token* 的提示词，模型生成 $L_{\text{out}}$ 个输出 *token*，直到输出特殊停止 *token*（**`EOS`**，*End of Sequence*）或触及 **`max_tokens`** 上限。
* ***Prefill* vs. *Decode*（自回归）与共置（*Co-Location*）：** *Prefill* 并行处理全部 $L_{\text{in}}$ 个提示词 *token* 以产出第一个输出 *token*（$t_1$）。*Decode* 随后每步生成一个输出 *token*，并将每个新 *token* 喂回作为下一步输入（*autoregressive*）。**共置（*Co-location*）**指在完全相同的 GPU 上同时运行 *Prefill* 与 *Decode*。
* ***KV Cache*（键值缓存）：** 为每个已处理 *token* 计算出的中间注意力向量（*Keys* 与 *Values*），保存在 GPU 显存中，使 *Decode* 无需每步重算提示词。
* ***LM Head* 与 *Logits*：** 在前向传播末尾，***LM Head*** 将最终隐藏向量投影为词表分数即 ***logits***，随后从中采样出下一个 *token*。
* ***Continuous Batching* 与队头阻塞（*Head-of-Line Blocking*）：** 早期的 *serving engines*（**vLLM**、**TensorRT-LLM**、**TGI**）采用静态批处理，短请求必须等待长请求结束（*head-of-line blocking*）。***Continuous Batching***（迭代级调度）在每一个 *token* 步都会加入新到达的请求并移除已完成的请求。
* ***Chunked Prefill*（`max_num_batched_tokens`）：** 一种调度技术（例如 *Sarathi-Serve*），将长提示词切分为上限为 `max_num_batched_tokens` 的小块，并在每个 *Decode* 步中混入一小块，以限制单步停顿时间。

### 2. 计算 *Roofline*、硬件 *SKU* 与延迟 *SLOs*
* ***GEMM*、*GEMV*、*Arithmetic Intensity* 与 *Roofline* 特征：** ***GEMM***（通用矩阵-矩阵乘法，用于 *Prefill*）每从内存读取 1 字节都会执行大量数学运算（**高算术强度**，$\text{FLOPs}/\text{Byte}$），受限于 ***Tensor Core*** 计算速度（`TFLOP/s`）。***GEMV***（矩阵-向量 / 瘦长 *GEMM*，用于 *Decode*）每加载 1 字节只执行极少运算（**低算术强度**），受限于 ***HBM*（高带宽内存）**传输速度（`TB/s`）与容量（`GB`）。***Roofline* 剖面**刻画了 *memory-bound* 与 *compute-bound* 执行之间的这种过渡。
* ***FP8* / *FP4*、*HBM3* / *HBM3e*、*GDDR6*、*VRAM* 与 *KV OOM*：** ***FP8*** 与 ***FP4*** 是紧凑的 8 位和 4 位浮点格式，可缩减显存占用并成倍提升 *Tensor Core* 吞吐。***VRAM***（*Video RAM*）即 GPU 显存——在 `H100`/`H200`/`B200`/`MI300X` GPU 上实现为超高速堆叠的 ***HBM3/HBM3e***，在 `L40S` GPU 上则为更便宜的 ***GDDR6***。当活跃 *KV caches* 耗尽可用 *VRAM* 时发生 ***KV OOM***（显存溢出）。
* ***TTFT*、*ITL*、*TPOT*、*SLO*、*Goodput* 与 *MFU*：** ***TTFT*（*Time to First Token*）**是从提示词到第一个 *token* 的延迟；***ITL*（*Inter-Token Latency*）**与 ***TPOT*（*Time Per Output Token*）**衡量相邻输出 *token* 间的间隔。***SLO*（服务等级目标）**是目标延迟上限（例如 *P99 ITL* $\le 30\text{ ms}$）。***Goodput*** 是同时满足 *TTFT* 与 *ITL SLOs* 的最大每秒请求数（***RPS***）。***MFU*（*Model FLOPs Utilization*）**是实际达到的 GPU 理论峰值 *FLOP/s* 比例。
* **并行策略：*TP*、*PP*、*DP* 与 `AllReduce`：** **张量并行（*TP*）**将每层的权重矩阵跨 GPU 切分，每层都需要 `AllReduce` 同步屏障。**流水线并行（*PP*）**将不同层放置在不同 GPU 上。**数据并行（*DP*）**在独立 GPU 上运行独立的模型副本。
* ***RAG*（检索增强生成）：** 一种将长篇检索文档注入提示词的工作负载模式，造成相对于 $L_{\text{out}}$ 极高的 $L_{\text{in}}$。

### 3. 分离架构、*KV* 存储与分布式控制
* ***Prefill/Decode*（*P/D*）分离：** 将推理集群拆分为面向算力优化的 ***Prefill Pool*** 与面向显存带宽/容量优化的 ***Decode Pool***，两者通过高速网络结构相连。里程碑系统包括 ***DistServe***、***Splitwise***、***Mooncake*** 以及 ***NVIDIA Dynamo + NIXL***。
* ***NIXL*、*UCX*、*GPUDirect RDMA*、*GPUDirect Storage*（*GDS*）、*POSIX*、`rkey` 与 `remote_va`：** ***NIXL*（*NVIDIA Inference Transfer Library*）**是一个异步数据搬运 API，统一封装了 ***UCX***（HPC 传输框架）、***GPUDirect RDMA***（绕过宿主机内存的直连 GPU 间网络传输）、***NVLink***（高速节点内 GPU 互联）、***GPUDirect Storage***（NVMe SSD 直通 GPU 传输）以及 ***POSIX*** 文件 I/O。*RDMA* 的 **`rkey`**（远端键）与 **`remote_va`**（远端虚拟地址）授权远端 GPU/*NIC* 直接写入预分配的内存。
* ***PagedAttention*、*Prefix Cache*、*Radix Tree* 与 *LRU*：** ***PagedAttention*** 将 *KV cache* 划分为固定大小的非连续块（如 16 或 64 个 *token*）。***Prefix Cache*** 为重复提示词前缀（如系统提示词）保存并复用 *KV* 块，通过 ***Radix Tree***（前缀基数树）索引，并按 ***LRU*（最近最少使用）**策略淘汰。
* ***HTTP/gRPC*、*SSE*、*RPC*、准入控制（*Admission Control*）、*TTL Lease* 与 *XID*：** 客户端通过 ***HTTP/gRPC*** 连接，并经由 ***SSE*（*Server-Sent Events*）**接收流式 *token*。内部节点通过轻量级 ***RPCs***（远程过程调用）协调。**准入控制**在 *Prefill* 开始前预留目标 *KV* 块；***TTL*（生存时间）租约**在 *Prefill* 工作节点崩溃时（例如遭遇致命的 NVIDIA ***XID*** GPU 硬件错误）自动回收孤立块。

---

## 1. 共置病理学：*TTFT* 与 *ITL* 互相干扰的物理根源

在传统的 LLM *serving engines*（早期 vLLM、TensorRT-LLM、TGI）中，***Prefill*** 与 ***Decode*** 在完全相同的 GPU 实例上**共置（*co-located*）**执行。尽管 *Continuous Batching* 消除了 *batch* 级别的队头请求阻塞——允许新到达的请求在每个 *token* 步加入，而无需等待整批完成——但在共享硅片上共置两个物理特性完全相反的计算区态，会导致严重的 *SLO* 违约、糟糕的硬件利用率以及僵化的并行妥协。***Prefill/Decode*（*P/D*）分离**在物理上将推理集群拆分为两个专职资源池——一个 ***Prefill Pool*** 与一个 ***Decode Pool***——并通过高速 *KV Cache* 传输互联相连。

用 PyTorch 的语言来说，每个 LLM 请求都由两个具有相反 *Roofline* 特征的顺序计算阶段组成：

| 阶段 | 主导运算 | 算术强度（$\text{FLOPs}/\text{Byte}$） | 硬件瓶颈 | 首要 *SLO* 指标 |
| :--- | :--- | :--- | :--- | :--- |
| ***Prefill*** | 跨越 $L_{\text{in}}$ 个 *token* 的大型矩阵-矩阵乘（*GEMM*） | 高（$\propto L_{\text{in}}$，常 $> 200\text{ FLOP/B}$） | ***Tensor Core* 算力（`TFLOP/s`）** | ***TTFT***（首字延迟） |
| ***Decode*** | 矩阵-向量 / 瘦长 *GEMM*（*GEMV*）+ *KV Cache* 流式读取 | 低（权重约 $\approx B$，*KV cache* 约 $\approx 1$） | ***HBM* 带宽（`TB/s`）与容量（`GB`）** | ***ITL / TPOT***（*token* 间延迟） |

在 ***Prefill*** 期间，你将一个形状为 `[L_in, H]`（对于 4,096 *token* 的提示词）的输入激活矩阵乘以权重矩阵 `[H, D]`。GPU 一旦将权重 *tile* 从 *HBM* 加载进片上 *SRAM*，就会在全部 4,096 个 *token* 上复用这些权重——产生极高的算术强度（每加载 1 字节执行数百次 *FLOPs*）并打满 *Tensor Cores*。而在 ***Decode*** 期间，每条活跃序列每次只处理 1 个新 *token*：`[B, H] @ [H, D]`。即使在 *batch size* $B=64$ 时，GPU 也必须从 *HBM* 加载整套模型权重，每个权重却只做区区 64 次乘加，并且还要从 *HBM* 流式读取全部 64 条序列的整个 *KV cache* 才能算出单步注意力。这使得 *Decode* 严格处于 ***HBM-bandwidth-bound*** 状态。

### 为何共置会在生产流量下崩溃

#### 1. *Prefill* 突发会卡死正在进行的 *Decodes*（*ITL* 毛刺）
在未分离的迭代级调度器中，每当一个长度为 $L_{\text{in}} = 4,096$ 的新提示词到达时，引擎不得不在以下两种糟糕方案中二选一：
* ***Prefill* 优先调度（vLLM 默认）：** 暂停全部 64 个正在进行的 *decode* 请求一个迭代周期，去运行那次 4,096-*token* 的 *prefill forward pass*。在运行 Llama-3.1-70B *FP8* 的 8x H100 节点上，$B=64$ 的纯 *decode* 步仅需 **~22 ms**，而一次 4,096-*token* 的 *prefill forward pass* 需要 **~140 ms**。那 64 个正在流式接收回复的用户中的每一个人都会经历一次 **140 ms 的生成冻结**——彻底击穿 30 ms 的 *P99 ITL SLO*。
* ***Chunked Prefill*（*Sarathi-Serve*）：** 将 4,096-*token* 提示词切分为更小的块（例如 `max_num_batched_tokens = 512`），搭便车混入 *decode* 步中。虽然这限制了最坏单步停顿，但将 512-*token* 的 *prefill* 块塞进 64-*token* 的 *decode batch* 中，*依然*会在连续 8 步内把该迭代从 *memory-bound GEMV*（~22 ms）推向偏算力的 *GEMM*（~45–55 ms）！因此，***chunked prefill* 只是用慢性 *ITL* 膨胀与恶化的 *TTFT*（因为提示词现在要等待跨 8 个 *decode* 周期）换取了不出现灾难性 *ITL* 尖峰**。

#### 2. 非对称并行度与硅片错配
共置强迫两个阶段共享同一套静态并行策略 $(TP, PP)$ 和同一款 GPU *SKU*，尽管它们需要截然相反的配置：
* **张量并行（*TP*）失配：** *Prefill* 渴望**高 *TP***（例如 *NVLink* 域内 $TP = 8$），将提示词 *GEMMs* 铺满最多的 *Tensor Cores* 以压低单请求 *TTFT*。反之，在中等 *batch size* 下，*Decode* 从高 *TP* 中获得的收益迅速递减，因为每 *token* 160 次 `AllReduce` 屏障增加了互联延迟并重复产生 *kernel* 启动开销——*Decode* 往往在更低的 *TP*（$TP = 2$ 或 $TP = 4$）+ 更高的 *Data Parallelism* 或 *Pipeline Parallelism* 下能获得更高的**每美元 tokens/s**。
* **硬件 *SKU* 错配：**
  * ***Prefill Pool*：** 需要极致的 *FP8*/*FP4* *Tensor Core* 算力密度（`H100 SXM` 达 1,979 *FP8* TFLOP/s，`B200` 达 9,000 *FP8* TFLOP/s），且只需要极少的 *KV VRAM*，因为提示词 *KV* 状态是瞬时的——仅需保留到传输给 *Decode* 为止！
  * ***Decode Pool*：** 需要海量的 ***HBM* 容量**与**高性价比 *HBM* 带宽**，以容纳庞大的并发 *KV caches*（$B \in [64, 512]$）而不触发 *KV OOM*（例如拥有 141 GB *HBM3e* @ 4.8 TB/s 的 `H200`，对于较小或量化模型按小时单价仅约 H100 三分之一的 48 GB *GDDR6* `L40S`，或者拥有 192 GB *HBM3* @ 5.3 TB/s 的 `MI300X`）。

#### 3. 耦合扩展失效
当提示词长度突然翻倍（例如 *RAG* 文档上传高峰）时，共置集群无法独立扩展 *Prefill FLOP/s*，必须连带为闲置的 *Decode* 显存与实例买单；反之，当出现长输出生成高峰时也是如此。

---

## 2. 物理分离与里程碑架构

分离 *Prefill* 与 *Decode* 将 *serving* 计算图解耦为两个专职资源池，由轻量级控制平面（负责路由与内存预留）以及高吞吐 *RDMA KV* 传输平面（负责直接在 GPU *HBMs* 之间搬运算好的 *KV* 张量）协调运作。

| 架构 | 核心创新 | *KV* 传输与存储分层 | 调度与并行策略 |
| :--- | :--- | :--- | :--- |
| ***DistServe*** *(OSDI '24)* | 首次形式化提出 *P/D* 分离，直接优化 ***Goodput***（同时满足 *TTFT* 与 *ITL SLOs* 的最大 *RPS*）。 | 经 *NVLink*（节点内）或 *InfiniBand RDMA*（跨节点）直接进行 GPU 到 GPU 的 *KV* 传输。 | 独立搜索 *Prefill* 最优 $(TP_P, PP_P)$ 与 *Decode* 最优 $(TP_D, PP_D)$；布局 *P* 与 *D* 以避免跨节点 *KV* 拥塞。 |
| ***Splitwise*** *(ISCA '24)* | 混合 **Prompt（H100）**、**Token（A100/L40S）** 与 **Mixed** 溢出池的异构集群编排。 | **逐层流水线化 *KV* 传输**，将 *prefill MLP*/下一层计算与 *RDMA* 传输重叠。 | 当 *P/D* 需求剧烈波动时，动态将溢出流量路由至小型混合池。 |
| ***Mooncake*** *(Kimi / FAST '25)* | **以 *KVCache* 为中心的架构**：将全集群分布式 *KV cache* 池作为首要调度基底。 | 跨越 *multi-NIC RDMA*、CPU DRAM 与 NVMe SSD（`Mooncake Store`）的 ***Mooncake Transfer Engine (TE)***。 | ***Conductor*** 调度器优先检查全局 *KV* 前缀复用，仅对缓存未命中部分调度 *prefill*，并在 *Decode SLO* 无法满足时于 *prefill* 前执行**提前拒绝（*early rejection*）**。 |
| ***NVIDIA Dynamo + NIXL*** | 生产级模块化推理操作系统，结合 ***Smart Router***、***Planner*** 与 ***NIXL*** 传输库。 | ***NIXL*** 在单一异步 API 下抽象 *UCX*、*GPUDirect RDMA*、*NVLink*、*GPUDirect Storage* 与 *POSIX*。 | **感知 *KV* 的 *Radix Router*** 将请求导向拥有最热前缀重叠的 *Prefill*/*Decode* 节点；*Planner* 动态在 *P* 与 *D* 间切换节点角色。 |

### 异构硬件分配模式

在面向 70B–405B *FP8* 模型的生产级分离部署中：
* ***Prefill Pool*：** 配置为 `TP=8` 的 `8x H100 SXM` 或 `8x B200` 节点，仅预留极小的 *KV cache*（仅需约 15–20% *VRAM* 用于在途 *prefill* 块 + 热门系统提示词前缀），实现极致的 *Tensor Core MFU*（约 55–70%）。
* ***Decode Pool*：** 配置为 `TP=4` 的 `8x H200 SXM`（每 GPU 141 GB *HBM3e*，每台节点运行两个独立 *Decode* 实例），或者针对量化 8B–70B 模型使用 `L40S` 节点，将约 70–75% 的 *VRAM* 分配给 *PagedAttention KV Cache* 块，以支撑超大 *batch sizes*（$B = 128\text{–}512$）与高前缀留存率。

---

## 3. 分离式集群拓扑与请求生命周期

```mermaid
flowchart TD
    Client["客户端应用 (HTTP / gRPC SSE)"] --> Gateway["API Gateway 与 Smart Router"]
    
    subgraph ControlPlane["控制平面与全局前缀索引"]
        Gateway <-->|"查询块哈希 (Radix Tree)"| PrefixIdx["全局 KV 前缀缓存索引"]
        Planner["动态池规划器 (遥测与自动扩缩容)"] -.->|"指标与角色控制"| Gateway
    end

    Gateway -->|"1. 分发 Prompt + 前缀未命中范围"| PPool
    Gateway -->|"2. 预留 KV 块 (准入控制)"| DPool

    subgraph PPool["Prefill Pool (算力优化: H100 / B200, 高 TP)"]
        P1["Prefill 实例 1 (TP=8, 高 TFLOP/s)"]
        P2["Prefill 实例 2 (TP=8, 高 TFLOP/s)"]
    end

    subgraph Fabric["KV 状态传输平面 (InfiniBand NDR/XDR 或 RoCEv2 + NIXL)"]
        RDMA["GPUDirect RDMA / 逐层 KV 流式传输"]
        MKStore["分布式 KV 卸载层 (CPU DRAM / NVMe Mooncake Store)"]
    end

    PPool -->|"3. 流式发送算好的 KV 块 + 首 Token t1"| RDMA
    RDMA -->|"4. 零拷贝写入预分配 HBM"| DPool
    PPool <-->|"可选前缀读取 / 异步卸载"| MKStore
    MKStore <-->|"拉取缓存前缀块"| DPool

    subgraph DPool["Decode Pool (显存带宽/容量优化: H200 / L40S)"]
        D1["Decode 实例 1 (高 HBM 容量, Batch B)"]
        D2["Decode 实例 2 (高 HBM 容量, Batch B)"]
    end

    DPool -->|"5. 通过 SSE 流式返回 Tokens t2...tK"| Gateway
    Gateway -->|"6. 流式响应"| Client
```

### 端到端分步请求生命周期

厘清 *Prefill* 与 *Decode* 之间**精确的 *token* 索引边界**，能够杜绝隐蔽的差一错误（*off-by-one bugs*）以及重复计算：

1. **准入与前缀缓存查找（*Smart Router*）：**
   * 客户端发送提示词 *token* $X = [x_1, x_2, \dots, x_{L_{\text{in}}}]$。
   * *Router* 对提示词分块（例如 16-*token* 或 64-*token* 块）计算哈希，并查询 **全局 *KV* 前缀索引**（*Radix Tree*）。假设 *token* $[x_1 \dots x_k]$ 已经存在于 *Decode* 实例 $D_2$ 的 *VRAM*（或 *Mooncake Store*）中。
   * *Router* 选择：
     * ***Decode* 实例（$D_2$）：** 基于前缀命中亲和度、空闲 *KV* 块数 $\ge \lceil (L_{\text{in}} + L_{\text{max\_out}}) / \text{block\_size} \rceil$，以及在 *ITL SLO* 下的当前 *batch* 余量。
     * ***Prefill* 实例（$P_1$）：** 基于最短的待处理 *prefill token* 队列（$Q_P$）与本地前缀命中情况。
2. **预分配 / *KV* 预留：**
   * *Router*（或 $P_1$）向 $D_2$ 发送轻量级元数据 *RPC*，为未命中 *token* $[x_{k+1} \dots x_{L_{\text{in}}}]$（外加初始 *decode* 槽位）预留精确的目标 *KV* 块槽位，并取回 $D_2$ 的 *RDMA* 目标描述符（`remote_va`、`rkey`）。
   * *为何要在 prefill 前预留？* 如果 $D_2$ 的 *KV* 显存已满，在 $P_1$ 燃烧 *Tensor Core FLOPs* **之前**就拒绝或重新路由请求，可防止算力白白浪费（即 *Mooncake* 的提前拒绝原则）。
3. ***Prefill* 执行与首 *Token* 生成（$t_1$）：**
   * $P_1$ 在未缓存的后缀 *token* $[x_{k+1} \dots x_{L_{\text{in}}}]$ 上运行前向传播，为每一层 $l \in [0, L-1]$ 生成 *KV* 张量 $K_l, V_l$。
   * 在位置 $L_{\text{in}}$ 的最后一层，$P_1$ 通过 *LM Head*（`[d_model, vocab_size]`）投影出 *logits* 并采样出**第一个输出 *token* $t_1$**。
   * *关键注意：* $t_1$ 自己的 *KV* 向量此时**尚未**计算（因为 $t_1$ 刚刚从位置 $L_{\text{in}}$ 的*输出*采样得到，尚未作为*输入* *token* 喂入模型）！$P_1$ 立即将 $t_1$ 发回客户端/*Router*（完成 ***TTFT***），并确保 $[x_1 \dots x_{L_{\text{in}}}]$ 的 *KV* 已传输至 $D_2$。
4. ***KV* 状态传输（`P1 -> D2`）：**
   * 通过 *GPUDirect RDMA*（通常在步骤 3 期间逐层流水线化执行），$P_1$ 将 $[x_{k+1} \dots x_{L_{\text{in}}}]$ 的 *KV* 块直接写入 $D_2$ 预留的 GPU *HBM* 页中，随后发送一条包含 `request_id` 与采样 *token ID* $t_1$ 的 *RDMA* 完成信号 / 立即数通知。
5. ***Decode* 准入与自回归循环：**
   * $D_2$ 在下一个迭代边界处唤醒其 *Continuous Batching* 调度器中的该请求。
   * 在 $D_2$ 的**第一个 *decode* 步**，$D_2$ 将 *token* $t_1$ 作为位置 $L_{\text{in}} + 1$ 的输入喂入，关注传输过来的 *KV cache* $[x_1 \dots x_{L_{\text{in}}}]$，保存 $t_1$ 新算出的 *KV* 对，并采样出 *token* **$t_2$**。
   * 后续步骤以稳定的 *ITL* 节奏产出 $t_3, \dots, t_K$，直到遇到 `EOS` 或达到 `max_tokens`。
6. **完成与 *KV* 留存：**
   * 完成后，$D_2$ 将提示词的 *KV* 块保留在其本地 ***LRU* 前缀缓存**中（并可选地异步卸载到 *Mooncake CPU/NVMe Store*），之后才回收这些块供未来请求复用。

```mermaid
sequenceDiagram
    autonumber
    participant Client as "Client"
    participant Router as "Smart Router"
    participant Prefill as "Prefill 实例 (P1)"
    participant RDMA as "NIXL / RDMA 传输层"
    participant Decode as "Decode 实例 (D2)"

    Client->>Router: POST /v1/chat/completions (Prompt X[1..L_in])
    Router->>Router: 对提示词分块哈希并查询全局前缀索引
    Router->>Decode: 为后缀 + 输出预留 KV 块 (返回 rkey, 块 VAs)
    Decode-->>Router: 预留确认 ACK (lease_id, 目标描述符)
    Router->>Prefill: 调度 Prefill(X[k+1..L_in], request_id, 目标描述符)
    
    loop 遍历各层 l = 0 到 L-1 (流水线重叠)
        Prefill->>Prefill: 计算第 l 层的 Attention K_l, V_l 与 MLP
        Prefill->>RDMA: 异步 GPUDirect RDMA_WRITE(第 l 层 KV -> Decode HBM)
    end

    Prefill->>Prefill: LM Head + 在位置 L_in 采样首 token t1
    Prefill-->>Router: 立即输出 t1 (TTFT 边界)
    Router-->>Client: SSE 数据块: token t1
    RDMA->>Decode: RDMA_WRITE_WITH_IMM (最后一层完成 + t1 元数据)
    
    Decode->>Decode: 将请求准入 Continuous Batching Decode 循环
    loop Decode 步 i = 2 到 K (目标 ITL <= 30 ms)
        Decode->>Decode: 对 t_(i-1) 执行前向传播并关注 KV[1..L_in+i-2] -> 采样 t_i
        Decode-->>Router: 流式返回 token t_i
        Router-->>Client: SSE 数据块: token t_i
    end
    Decode->>Decode: 请求触发 EOS -> 将 KV 块移入前缀 LRU / 空闲列表
```

---

## 4. 失效模式与生产级边界情况

将状态分离到两个节点池会引入单节点 *serving* 中不存在的分布式系统失效模式：

### 1. *Decode KV OOM* 与背压死锁
* **症状：** *Prefill* 计算完 *KV* 张量并阻塞等待某个 *Decode* 实例接收传输；与此同时，*Decode* 实例 100% 塞满了正在等待结束生成的活跃序列，导致 *Prefill* GPU *VRAM* 被滞留的 *KV caches* 填满。
* **缓解措施：**
  * **带超时租约的预分配：** 在 *Decode* 确认块预留之前绝不启动 *Prefill*。
  * ***KV* 抢占 / CPU 卸载兜底：** 若由于意外超长的输出生成导致 *Decode* 触及 98% *KV* 容量，*Decode* 应淘汰最低优先级的前缀缓存块，或经由 *PCIe* 将低优先级 *decode* 请求暂停/换出至 CPU DRAM，绝不能卡死传入的 *RDMA* 传输。
  * **提前拒绝：** 当预测 *Decode* 显存饱和度超过安全阈值（如 90%）时，在 *Router* 处直接以 HTTP `429 / 503` 拒绝多余到达请求。

### 2. 孤立预留（预留后 *Prefill* 崩溃）
* **症状：** *Decode* 为一个 32k-*token* 请求预留了 2,000 个 *KV* 块，随后 *Prefill* 工作节点在完成 *RDMA* 传输前发生 *OOM* 或遭遇 *XID* GPU 复位。这 2,000 个块在 *Decode* 上永久泄漏。
* **缓解措施：** 每一份 *KV* 预留都附带严格的 ***TTL* 租约**（例如 `max(5s, 2 * estimated_prefill_time)`）。如果在租约到期前未收到 *RDMA* 完成通知，*Decode* 的块管理器会自动回收预留块。

### 3. 流传输中 *RDMA* 超时 / *QP* 错误
* **症状：** 链路闪断、*PFC* 暂停超时或 *Decode* 节点被抢占，在 80 层中第 42 层正在传输时打断了活跃的 *RDMA Queue Pair*。
* **缓解措施：**
  * ***Prefill* 侧向备用 *Decode* 重试：** 若 *Prefill* 仍在一块短生命周期的本地暂存环中保留着算好的 *KV* 块，*Router* 挑选一个健康的备用 *Decode* 实例 $D_3$ 并重新执行 *KV* 传输，无需重算 *Prefill*。
  * **无状态 *Prefill* 重算：** 若 *Prefill* 已经淘汰了这些块，*Router* 在向客户端发出 $t_1$ 之前，透明地在另一对 `(Prefill, Decode)` 上重试该请求。

### 4. 前缀缓存一致性与非对称缓存
* **症状：** *Decode* $D_2$ 的 *VRAM* 中存有热前缀 `[x_1 .. x_k]`，但 *Prefill* $P_1$ **没有**。为了计算 `[x_{k+1} .. x_{L_in}]` 的注意力，$P_1$ 需要 `[x_1 .. x_k]` 的 *KV cache*！
* **缓解措施（三种架构模式）：**
  1. **从 *Decode*/*Mooncake* 拉取前缀至 *Prefill*：** $P_1$ 在对后缀运行注意力之前，通过 `RDMA_READ` 从 $D_2$（或 *Mooncake Store*）拉取已缓存的前缀 *KV* 块（仅当 $k \gg L_{\text{in}} - k$ 且网络带宽充裕时划算）。
  2. **共享分布式 *KV* 存储：** *P* 与 *D* 均向同一个中央 DRAM/NVMe *RDMA* 存储（*Mooncake*）推/拉前缀块。
  3. **仅前缀 *Prefill* 重算 vs. 选择性路由：** 如果相对于网络传输开销 $k$ 较小，在 $P_1$ 上以 1,979 TFLOP/s 直接重算 $k$ 可能比跨网拉取更快；对于海量前缀（$k > 8,192$），*Router* 采用 **感知前缀的粘性路由（*Prefix-Aware Sticky Routing*）** 或从 *Mooncake Store* 拉取。

---

> **页面导航：** [上一篇：01 — 高速网络互联](./01-high-speed-network-fabrics.md) | [关卡 9 目录](./README.md) | **下一篇：** [03 — KV 状态传输](./03-kv-state-transport.md)
