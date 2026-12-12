# 02 — 分页内存管理与 *PagedAttention*

[上一篇：01 — 动态调度与 *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md) | [关卡 4 概览](./README.md) | [下一篇：03 — Engine 架构解析](./03-engine-architectures.md)

---

*Continuous batching* 让 GPU 计算单元保持繁忙，但如果将每条请求的注意力历史存放在一整块连续内存缓冲区中，仍会浪费掉 GPU 的绝大部分显存。本模块将阐述 *serving engine* 如何借鉴操作系统的虚拟内存分页技术，彻底消除内存碎片，并以零拷贝的方式共享提示词前缀。

## 核心概念与基础术语

本模块中使用的所有硬件、操作系统与 GPU *kernel* 概念均按依赖顺序定义如下：

* **Continuous Batching 与 KV Cache：** ***Continuous batching*** 在每一个 *token* 生成步重新调度请求。***KV Cache*** 存储注意力层为序列中所有先前 *token* 计算出的中间 Key 与 Value 向量。
* **HBM / VRAM 与 OOM：** **HBM**（*High Bandwidth Memory*，亦称 **VRAM**）是片上高速 GPU 显存，用于保存权重与 *KV Cache*。**OOM**（*Out-of-Memory*）指分配请求超出可用 VRAM 时触发的致命崩溃。
* **连续缓冲区（Contiguous Buffer）、`cudaMalloc` 与 Caching Allocator：** **连续缓冲区**指一段不间断、地址相邻的内存区间。**`cudaMalloc`** 是 CUDA 底层的 GPU 显存分配器，而 PyTorch 的 ***caching allocator*** 则维护着一个连续 GPU 显存分配池。
* **`max_model_len`、`max_tokens` 与 `<EOS>`：** **`max_model_len`** 是模型支持的最大上下文长度；**`max_tokens`** 是单条请求的输出长度上限；**`<EOS>`**（*End-of-Sequence*）是终止生成的停止 *token*。
* **预留浪费（Reservation Waste）、内部碎片（Internal Fragmentation）与外部碎片（External Fragmentation）：** **预留浪费**指为提前结束的请求预先分配了完整的 `max_model_len` 槽位。**内部碎片**指被困在已分配内存块*内部*的未使用空间。**外部碎片**指空闲显存被活跃分配切割成互不相邻的空洞，导致即便总空闲显存充足，大尺寸新请求仍会分配失败。
* **操作系统虚拟内存分页（Virtual Address Space、Page、Frame、Page Table、Page Fault）：** 操作系统为每个进程提供连续的**虚拟地址空间**，并将其划分为固定大小的**虚拟页（*virtual pages*）**（如 4 KB），再通过**页表（*page table*，`VPN -> PFN`）**映射到 CPU **DRAM**（主存）中互不相邻的**物理页帧（*physical page frames*）**。**缺页异常 / 延迟分配（*page fault / lazy allocation*）**仅在程序首次写入某虚拟页时才分配物理页帧。
* **PagedAttention（逻辑 KV 块、物理 KV 块、块表）：** ***PagedAttention*** 将操作系统分页机制应用于 *KV Cache*：一条序列的 *token* 被切分为固定大小的**逻辑 *KV* 块**（每块 $B$ 个 *token*），并由每条请求专属的**块表（*block table*）**映射到预先分配的 HBM 大池中互不相邻的**物理 *KV* 块**。
* **模型与数据类型参数（`n_layers`、`n_kv_heads`、`d_head`、GQA、FP16/BF16/FP8/INT8）：** *Transformer* 层数（**`n_layers`**）、Key/Value 头数（**`n_kv_heads`**，可通过 **GQA** / *Grouped-Query Attention* 缩减）、单头向量维度（**`d_head`**）以及数值格式（**FP16/BF16** = 2 字节；**FP8/INT8** = 1 字节）。
* **GPU 执行层级（CUDA Kernel、SM、Thread Block、Warp、Registers、Shared Memory、Global/L2）：** **CUDA *kernel*** 是并行运行的 GPU 函数。**SM**（*Streaming Multiprocessor*，流式多处理器）是独立的 GPU 核心簇（如 H100 拥有 132 个 SM）。**Thread block**（线程块）在单个 SM 上运行，共享片上高速 **Shared Memory（`__shared__`）** 与私有**寄存器（*registers*）**，而 ***warps***（32 个锁步执行的线程）则穿过 **L2 缓存**从**全局显存（HBM）**读取数据。
* **合并加载（`LDG.E.128`、`int4`/`uint4`）与 Tensor Core MMA Tile（`NHD`/`HND`）：** **合并加载（*Coalesced loads*）**将 *warp* 内相邻线程的读取合并为宽 128 位（16 字节）的 HBM 突发传输（`LDG.E.128`）。**`NHD`/`HND`** 是与 **Tensor Core MMA**（*Matrix Multiply-Accumulate*）硬件 *tile* 对齐的张量维度排列方式（`[num_blocks, block_size, heads, dim]` vs. `[..., heads, block_size, dim]`）。
* **Parallel Sampling（`n > 1`）、Beam Search（`beam_width > 1`）、引用计数与 Copy-on-Write（CoW）：** ***Parallel sampling*** 从同一提示词生成 $n$ 条独立补全；***beam search*** 追踪前 $k$ 条候选路径。**引用计数（`ref_count`）**追踪有多少条序列共享同一物理块；***Copy-on-Write*（`fork()`，*CoW*）**以零拷贝方式共享只读块（`ref_count > 1`），直到某条序列写入该块时才按需复制该块。
* **Online Softmax、Split-KV（PagedAttention v2）、`reshape_and_cache`、`slot_mapping` 与 32 位溢出：** ***Online Softmax*** 在寄存器中增量计算精确的注意力概率（`max_logit`、`exp_sum`），无需物化 $O(L)$ 的分数矩阵。***Split-KV*** 将长上下文切分到多个线程块上，并通过 *log-sum-exp* 重缩放合并部分输出。**`reshape_and_cache`** 使用 **`slot_mapping`** 将新的 K/V 向量写入 HBM。**32 位索引溢出**指在大显存 GPU 上字节/元素偏移量超过 $2^{31}$ 时发生的整数回绕错误。

---

## 1. 连续 *KV Cache* 碎片化问题

*Continuous batching* 消除了计算气泡，但若缺乏虚拟化内存管理，系统很快就会撞上 **VRAM 容量墙**。

在 *PagedAttention* 出现之前的 *serving engine*（如 FasterTransformer、Orca、早期 HuggingFace TGI）中，每条序列的 Key 和 Value 张量都作为**一整块连续缓冲区**存放在 GPU HBM 中：

```text
Key Cache Tensor:   [batch_slot, num_kv_heads, max_model_len, head_dim]
Value Cache Tensor: [batch_slot, num_kv_heads, max_model_len, head_dim]
```

由于 GPU 分配器（`cudaMalloc` / PyTorch *caching allocator*）要求固定步长（*fixed-stride*）张量索引必须对应连续的虚拟/物理地址范围——正如 `torch.empty((B, n_kv_heads, max_model_len, head_dim))` 假设每个元素都位于 `base + b * stride_b + h * stride_h + t * stride_t`——你无法在原地动态扩展序列的缓冲区，只能要么预先分配 `max_model_len`，要么分配更大的张量并拷贝全部历史数据（`torch.cat`）。因为序列的真实输出长度 $L_{\text{out}}$ 在接纳时尚未可知，连续式引擎会遭受**三种不同形式的显存浪费**：

1. **预留浪费（未来槽位过度分配）：** 分配器必须为每条活跃请求预先保留 `max_model_len`（例如 $4{,}096$ 或 $32{,}768$ 个 *token*），哪怕该请求实际上在 $120$ 个 *token* 后就终止了。对于一条位于 4,096 槽位缓冲区中的 120-*token* 序列，**其预留 VRAM 中有 97.1% 处于空置状态**。
2. **内部碎片：** 即使请求指定了更紧凑的 `max_tokens` 上限（比如 512），实际 `<EOS>` 位置与 `max_tokens` 之间的所有空闲槽位在请求完成前仍被死死锁在该序列的连续分配区间内。
3. **外部碎片：** 随着不同 `max_tokens` 尺寸的请求不断进出，空闲 VRAM 被切割成互不连续的空洞（`[free 256] [used 1024] [free 512] [used 512]`）。即便总共还有 $768$ 个空闲 *token* 槽位，一条请求分配 $600$ *token* 连续缓冲区的新请求仍会因 `OOM` 而失败，或触发代价高昂的碎片整理拷贝。

vLLM 论文（Kwon 等人，SOSP 2023）中的实证测量表明，在连续内存系统中，**已分配的 *KV Cache* 显存中仅有 20.4% 到 38.2% 真正存放着活跃 *token***——这意味着昂贵的 HBM 有 $60\%\text{–}80\%$ 被白白浪费，直接限制了最大批大小 $B_{\max}$ 与 *decode* *throughput*。

---

## 2. *PagedAttention*：面向 *KV Cache* 的虚拟内存

***PagedAttention*** 将经典的操作系统**虚拟内存分页**机制引入了 *Transformer* 的 *KV Cache* 管理。

### 2.1 操作系统虚拟内存 $\leftrightarrow$ *PagedAttention* 映射关系

| 操作系统虚拟内存概念 | *PagedAttention* 等价概念 |
| :--- | :--- |
| **进程虚拟地址空间** | 单条请求的逻辑 *token* 序列（$0, 1, \dots, L-1$） |
| **虚拟页（Virtual Page）**（例如 4 KB） | **逻辑 *KV* 块**，固定容纳 $B$ 个 *token*（例如 $B = 16$ 或 $32$） |
| **DRAM 中的物理页帧（Physical Page Frame）** | 在连续 GPU HBM 大池中预先分配的**物理 *KV* 块** |
| **页表（Page Table）**（`VPN -> PFN`） | **块表（Block Table）**（`block_table[seq_id][logical_idx] -> physical_block_id`） |
| **缺页异常 / 延迟分配（Page Fault / Lazy Allocation）** | 当 `seq_len % B == 0` 时按需分配物理块 |
| **写时复制（Copy-on-Write / `fork()`）** | 面向 `n > 1` 采样、*beam search* 与共享前缀的引用计数共享 *KV* 块 |

### 2.2 预分配物理 *KV* 大池布局

在引擎启动时（加载完模型权重并运行一次最坏情况的虚拟 *forward pass* 以测量中间层所需的峰值临时激活显存后），引擎将剩余的 GPU HBM（例如 `gpu_memory_utilization = 0.90`）分配为**一整块预先划定的 *KV* 池**，并将其切分为 $N_{\text{blocks}}$ 个尺寸完全相同的固定物理块：

$$\text{Bytes per Physical Block} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times B \times d_{\text{head}} \times \text{sizeof(dtype)}$$

#### 显存容量计算示例（Llama-3-8B，BF16，H100 80 GB）
* 参数：$n_{\text{layers}} = 32$，$n_{\text{kv\_heads}} = 8$（GQA），$d_{\text{head}} = 128$，$\text{dtype} = \text{BF16}$（$2\text{ bytes}$），$B = 16\text{ tokens/block}$。
* 每 *token* *KV* 字节数 $= 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = 128\text{ KB/token}$。
* 每块 *KV* 字节数（$B=16$）$= 16 \times 128\text{ KB} = 2\text{ MB/block}$。
* 若 $16\text{ GB}$ 用于存放权重与激活值，将 $56\text{ GB}$ 专用于 *KV* 池：
  $$N_{\text{blocks}} = \frac{56\text{ GB}}{2\text{ MB/block}} = 28{,}672\text{ 个物理块} \implies \text{共可缓存 } 458{,}752\text{ 个 *token*。}$$

在 HBM 内部，Key 和 Value 缓存通常按 **128 位合并 CUDA 加载**（`LDG.E.128`，每线程 16 字节）进行排布。当一个 GPU *warp*（32 个锁步执行的线程）中的相邻线程在单次宽 16 字节突发读取中访问相邻地址（每线程读取 `x = 8` 个 BF16 值），而非分散的小粒度读取时，即可达到峰值 HBM 带宽：

```text
Key Cache Pool:   [num_layers, num_physical_blocks, num_kv_heads, head_dim // x, block_size, x]
                  其中 x = 16 / sizeof(dtype)   (FP16/BF16 时 x = 8，FP8/INT8 时 x = 16)
Value Cache Pool: [num_layers, num_physical_blocks, num_kv_heads, head_dim, block_size]
```

*（注：FlashAttention / FlashInfer 的分页布局常使用 `[num_physical_blocks, block_size, num_kv_heads, head_dim]`（`NHD` 或 `HND`），以便单个张量切片直接与 *Tensor Core MMA tile* 片段对齐。）*

---

## 3. 消除碎片化与块大小 $B$ 的权衡

### 3.1 精确碎片边界

由于物理块随着序列增长**每次按需分配一个**——且单条逻辑序列对应的物理块**在 HBM 中无需彼此相邻**：

* **外部碎片 $= 0$：** 池中任意位置的任何空闲物理块都可以服务于任何请求在任意逻辑块偏移上的需求。一个简单的空闲块 ID 栈/队列（`free_blocks: deque[int]`）即可在 $O(1)$ 时间内完成所有分配，完全无需内存整理（*compaction*）。
* **预留浪费 $= 0$：** 长度为 $L$ 的序列仅持有 $\lceil L / B \rceil$ 个物理块——绝不会预先占用 `max_model_len`。
* **内部碎片 $\le B - 1$ 个 *token*：** 浪费严格局限在**最后一个**逻辑块尚未填满的尾部槽位：
  $$\text{Wasted Slots} = \left(B - (L \bmod B)\right) \bmod B \in [0, B - 1]$$
  在均匀分布的序列长度与 $B = 16$ 下，期望内部浪费仅为 $\frac{15}{2} = 7.5\text{ tokens/sequence}$。当平均上下文长度达到 $L = 1{,}000$ 时，内部碎片率仅为 **$\mathbf{0.75\%}$**。

### 3.2 选择块大小 $B$ 的工程权衡

| 块大小 $B$ | 内部浪费（均值） | `block_table` 查找与 *Kernel* 开销 | *CoW* / 前缀共享粒度 | HBM 合并访问与 *Tensor Core* 对齐 |
| :--- | :--- | :--- | :--- | :--- |
| **$B = 1$**（*Token* 级，如 SGLang `TokenToKVPool`） | **0 tokens** (0%) | 高：`block_table` 长度为 $L$；除非成段批处理，否则每个 *token* 都需要间接寻址 | 精确的 1-*token* 共享 | 跨 *token* 的突发合并性较差，除非聚集为 FlashInfer `page_size=1` 或连续大块 |
| **$B = 16$**（vLLM 默认） | $7.5$ tokens | 低：`block_table` 缩小 $16\times$ | 16-*token* 分块 | 良好：16 *tokens* $\times 128\text{ dims} \times 2\text{B}$ 与 *warp* 级访存事务对齐良好 |
| **$B = 32$ / $64$** | $15.5$ / $31.5$ tokens | 极低 | 更粗粒度的 32/64-*token* 边界 | 最适合 FlashAttention-2/3 的 `BlockN = 64` 或 `128` *tile* 尺寸（内层循环中块表间接寻址更少） |

**经验法则：** $B = 16$ 或 $B = 32$ 是通用 *PagedAttention kernel* 的甜点区间；TensorRT-LLM 与 FlashAttention-3 分页 *kernel* 常偏向 $B = 32$ 或 $B = 64$，以匹配 Hopper *Tensor Core MMA tile* 宽度（`64x128`）并最小化每个注意力 *tile* 内的指针追踪（*pointer-chasing*）指令。

---

## 4. 引用计数与 *Copy-on-Write*（*CoW*）

许多 LLM 工作负载会在多条活跃输出轨迹之间共享完全相同的前缀：
1. ***Parallel Sampling*（`n > 1`）：** 从单条 2,000 *token* 的提示词并行生成 $n=4$ 个候选补全。
2. ***Beam Search*（`beam_width > 1`）：** 维护前 $k$ 条候选路径，它们从共同前缀分叉并在每一步剪除劣势分支。
3. **共享系统提示词 / 少样本模板：** 多个请求共享同一段系统指令前缀。

### 4.1 物理块引用计数

与其为 $n$ 个并行采样对共享提示词的 *KV Cache* 调用 `.clone()`（这会瞬间复制数 GB 的 HBM），不如让所有 $n$ 条序列直接指向完全相同的物理块 ID。每个物理块 $P_k$ 维护一个整数引用计数 `ref_count[P_k]`：
* `ref_count == 0`：该块处于空闲状态，位于 `free_block_queue` 中。
* `ref_count == 1`：该块由单条逻辑序列槽位独占；**允许就地追加写入（*in-place append*）**。
* `ref_count > 1`：该块被多条序列**共享**（只读不变量！）。对该块的任何写入**都必须触发 *Copy-on-Write*（*CoW*）**。

### 4.2 精确的 *Copy-on-Write*（*CoW*）分叉与分支机制

考虑一条长度为 $L = 37$ 个 *token* 的提示词，块大小 $B = 16$，分叉成 $n = 2$ 条并行采样序列（`Seq A` 与 `Seq B`）：

1. **Prefill（提示词 = 37 个 *token*）：**
   * 需要 $\lceil 37 / 16 \rceil = 3$ 个逻辑块：
     * 逻辑块 0（*token* $0\dots 15$，满：16/16）$\to P_{10}$
     * 逻辑块 1（*token* $16\dots 31$，满：16/16）$\to P_{24}$
     * 逻辑块 2（*token* $32\dots 36$，未满：5/16）$\to P_{7}$
2. **Fork（`n = 2`）：**
   * `Seq A` 与 `Seq B` 初始化出相同的块表 `[P10, P24, P7]`。
   * 引用计数变为：`ref[P10] = 2`，`ref[P24] = 2`，`ref[P7] = 2`。
   * **分叉过程中实现了零额外 *KV* 显存拷贝！**
3. **首个 *Decode* 步（位置 37 $\to$ 逻辑块 2，偏移量 5）：**
   * **`Seq A` 追加 *token* $y_{A,0}$：** 目标为逻辑块 2，当前映射到 $P_7$。
     * 检查 `ref[P7]`：结果为 $2 > 1$（共享中！）。若直接写入 $P_7[5]$，将会破坏 `Seq B` 后续的注意力计算！
     * **触发 *CoW*：**
       1. 弹出空闲块 $P_{31}$（`ref[P31] = 1`）。
       2. 发起 GPU 设备内拷贝，将已有 5 个 *token* 从 $P_7[0..4] \to P_{31}[0..4]$（通过 `copy_blocks` *kernel* 批量完成）。
       3. 递减 `ref[P7]`（$2 \to 1$）。
       4. 更新 `Seq A` 的块表：`block_table[SeqA][2] = P31`。
       5. 将 $y_{A,0}$ 的 K/V 写入 $P_{31}[5]$。
   * **`Seq B` 追加 *token* $y_{B,0}$：** 目标同样为逻辑块 2，仍映射到 $P_7$。
     * 检查 `ref[P7]`：现在为 **$1$**（独占！）。
     * **无需拷贝！** `Seq B` 直接就地将 $y_{B,0}$ 写入 $P_7[5]$！
4. **后续 *Decode* 步（位置 $38\dots 47$）：**
   * `Seq A`（`P31`，`ref=1`）与 `Seq B`（`P7`，`ref=1`）均就地追加，直至位置 $48$ 时各自申请全新的块（`P42`、`P45`）。
   * 在整个生成过程中，`P10` 和 `P24`（前 32 个前缀 *token*）始终保持**只读共享且 `ref=2`**，将前缀 *KV* VRAM 占用降低 50%（一般情形下降低 $\frac{n-1}{n}$）。
5. **完成 / *Beam* 剪枝：**
   * 当 `Seq A` 命中 `<EOS>` 时，引擎递减 `Seq A` 块表中每个块的 `ref_count`：
     * `ref[P10]: 2 -> 1`（为 `Seq B` 保留！）
     * `ref[P24]: 2 -> 1`（为 `Seq B` 保留！）
     * `ref[P31]: 1 -> 0` $\implies$ 立即放回 `free_block_queue`。
     * `ref[P42]: 1 -> 0` $\implies$ 立即放回 `free_block_queue`。

### 4.3 逻辑-物理块表与 *CoW* 结构图

```mermaid
flowchart LR
    subgraph SeqA["Sequence A 块表 (Sample 0)"]
        A0["逻辑块 0 (tok 0-15)"]
        A1["逻辑块 1 (tok 16-31)"]
        A2["逻辑块 2 (tok 32-37)"]
    end

    subgraph SeqB["Sequence B 块表 (Sample 1)"]
        B0["逻辑块 0 (tok 0-15)"]
        B1["逻辑块 1 (tok 16-31)"]
        B2["逻辑块 2 (tok 32-37)"]
    end

    subgraph Pool["物理 KV 块池 (GPU HBM)"]
        P10["物理块 10\nref_count = 2 (共享前缀)"]
        P24["物理块 24\nref_count = 2 (共享前缀)"]
        P7["物理块 7\nref_count = 1 (Seq B 独占)"]
        P31["物理块 31\nref_count = 1 (Seq A 的 CoW 副本)"]
        PFree["物理块 99\nref_count = 0 (空闲栈)"]
    end

    A0 --> P10
    B0 --> P10
    A1 --> P24
    B1 --> P24
    A2 -->|"CoW 分配并拷贝 tok 32-36"| P31
    B2 -->|"就地写入 tok 37"| P7
```

### 4.4 块生命周期时序图（*Prefill*、*CoW Fork*、*EOS* 释放）

```mermaid
sequenceDiagram
    autonumber
    participant Sched as 调度器 (Scheduler)
    participant BM as 块管理器 (BlockManager)
    participant GPU as GPU KV 池

    Note over Sched,GPU: 1. 37-token 提示词 Prefill (Block Size = 16)
    Sched->>BM: allocate_prefill(Prompt, len=37)
    BM->>BM: 弹出 P10, P24, P7 (各 ref=1)
    BM-->>Sched: block_table = [P10, P24, P7]
    Sched->>GPU: 执行 Prefill 并将 KV 写入 P10, P24, P7[0..4]

    Note over Sched,GPU: 2. Fork n=2 并行采样 (SeqA, SeqB)
    Sched->>BM: fork(parent, children=[SeqA, SeqB])
    BM->>BM: 拷贝块表引用 -> ref[P10]=2, ref[P24]=2, ref[P7]=2
    Note right of BM: fork 期间零 HBM 字节拷贝

    Note over Sched,GPU: 3. Decode 第 1 步 (在偏移 5 处写入 token 37)
    Sched->>BM: append_slot(SeqA)
    BM->>BM: ref[P7] == 2 (>1) -> 触发 CoW!
    BM->>BM: 弹出 P31 (ref=1), ref[P7] 减一 (2->1), 映射 SeqA[2]=P31
    BM->>GPU: copy_blocks(src=P7, dst=P31, len=5)
    Sched->>BM: append_slot(SeqB)
    BM->>BM: ref[P7] == 1 (独占) -> 在 P7[5] 就地写入
    Sched->>GPU: Decode 第 1 步写入 SeqA->P31[5] 与 SeqB->P7[5]

    Note over Sched,GPU: 4. SeqA 命中 EOS -> 释放块
    Sched->>BM: free(SeqA)
    BM->>BM: ref[P10] 减为 1, ref[P24] 减为 1 (为 SeqB 保留)
    BM->>BM: ref[P31] 减为 0 -> 将 P31 归还空闲栈
```

---

## 5. 注意力 *Kernel* 内部的虚拟到物理块映射

GPU 如何在不把非连续物理块拷贝成连续临时缓冲区的前提下，直接对它们计算注意力？

**注意力 *kernel* 直接在寄存器中完成虚拟地址到物理地址的转换。**

### 5.1 *CUDA Kernel* 内的地址转换公式

在 *decode* 期间，每个 CUDA **Thread Block**（或 *Warp Group*）负责计算单个 `(seq_idx, query_head_idx)` 组合（或共享 `kv_head_idx = query_head_idx / group_size` 的一个 GQA 分组）的注意力输出。

给定：
* `seq_idx`：当前 *batch* 中的序列索引
* `seq_len`：`seq_idx` 当前的总序列长度（$L$）
* `block_size`：固定常数 $B$（编译期模板参数，例如 `16`）
* `block_tables`：位于 GPU 上的二维 `int32` 张量，形状为 `[num_seqs, max_num_blocks_per_seq]`

要读取历史 *token* 位置 $t \in [0, L - 1]$ 的 Key 与 Value 向量（例如当 `BLOCK_SIZE = 16` 时，*token* $t = 37$ 映射到 `logical_block_idx = 37 // 16 = 2` 和 `block_offset = 37 % 16 = 5`）：

```cpp
// 1. 虚拟地址分解（当 B 为 2 的幂时，编译期可优化为位移操作）
const int logical_block_idx = t / BLOCK_SIZE;   // B=16 时等价于 t >> 4
const int block_offset      = t % BLOCK_SIZE;   // B=16 时等价于 t & 15

// 2. 在 Global/Shared Memory 中查询页表
const int physical_block_id = block_tables[seq_idx * max_num_blocks_per_seq + logical_block_idx];

// 3. K 与 V 的物理 HBM 指针算术
// K 布局: [num_blocks, num_kv_heads, head_dim / x, block_size, x]
// V 布局: [num_blocks, num_kv_heads, head_dim, block_size]
const int64_t k_offset = (int64_t)physical_block_id * k_block_stride
                       + (int64_t)kv_head_idx * k_head_stride
                       + (int64_t)block_offset * x;

const int64_t v_offset = (int64_t)physical_block_id * v_block_stride
                       + (int64_t)kv_head_idx * v_head_stride
                       + (int64_t)block_offset;
```

### 5.2 *Kernel* 执行流程（*PagedAttention* v1 vs. v2）

在 *kernel* 遍历 `logical_block_idx` 的内层循环中：
1. **预取 `block_table`：** 在 *kernel* 启动时，由一个 *warp* 一次性将 `block_tables[seq_idx, 0 ... num_blocks - 1]` 加载到 **Shared Memory（`__shared__`）**——这是由线程块内所有线程共享的极小（每 SM 约 228 KB）超高速片上暂存区——从而避免内层循环每次迭代都支付缓慢的 HBM 页表访存延迟。
2. **合并向量化加载：** 对于给定的 `block_offset` 与 `physical_block_id`，*warp* 内的每个线程沿 `head_dim` 读取连续的 `x` 个元素（通过 `int4` / `uint4` 一次读取 `16 bytes`）。由于单个块内的 *token* 在 HBM 中*是*连续存放的，因此**每个块内部的内存事务保持 100% 合并访问**。
3. **点积 $q \cdot K_j^T$ 与 *Online Softmax*：** 线程计算 $\frac{q \cdot K_j}{\sqrt{d}}$，维护运行时的 `max_logit` 与 `exp_sum`（*Online Softmax*），并在寄存器中立即累加 $p_j \cdot V_j$，全程无需在 HBM 中物化 $O(L)$ 的注意力矩阵。
4. ***PagedAttention v2*（*Split-KV* / *FlashDecoding* 分区）：**
   当 $B_{\text{batch}}$ 较小（例如 4）而上下文长度 $L$ 极大（例如 32,768）时，仅启动 `batch_size * num_heads` 个线程块会让 H100 的 132 个 SM 处于未饱和状态！
   *PagedAttention v2* 将序列的逻辑块划分为大小为 `PARTITION_SIZE`（例如 512 个 *token*）的片段：
   * **Kernel 1（并行分区注意力）：** 启动 `batch_size * num_heads * num_partitions` 个线程块，写出局部结果 `tmp_out[seq, head, part]`、`max_logits[seq, head, part]` 以及 `exp_sums[seq, head, part]`。
   * **Kernel 2（跨分区归约）：** 通过精确的 *log-sum-exp* 重缩放将 `num_partitions` 份局部结果合并为最终的 `[batch_size, num_heads, head_dim]` 输出。

### 5.3 隐蔽的边界情况与失效模式

1. **KV Cache 写入 *Kernel*（`reshape_and_cache`）：** 每步运行 Attention 之前，一个极小的融合 *kernel* 会依据 `slot_mapping[total_tokens]` 向量（`slot_id = physical_block_id * block_size + block_offset`）将新算出的 `key[tok]` 与 `value[tok]` 向量写入指定物理槽位。`slot_mapping` 中哪怕一个差一错误（*off-by-one bug*），都会静默覆盖相邻 *token* 或相邻请求的 *KV Cache*！
2. **极小块引发的指针追踪延迟：** 若 $B$ 过小（例如 $B=1$），在 128k 上下文下仅 `block_table` 本身每条序列就会膨胀到 $128\text{K} \times 4\text{B} = 512\text{ KB}$——超出单 SM 的 Shared Memory 容量（H100 为 $228\text{ KB}$）——迫使系统反复从全局显存 / L2 读取块 ID。采用 $B=16$ 或 $32$ 可将 128k 页表压缩至区区 $16\text{–}32\text{ KB}$，轻松驻留在 L1 / Shared Memory 中。
3. **32 位索引溢出：** 注意上面 C++ 片段中的 `(int64_t)physical_block_id * k_block_stride`！在 80 GB、141 GB（H200）或 192 GB（B200）GPU 上，*KV Cache* 池的元素总数超过 $2^{31}$（即超过 $8\text{ GB}$ 的 FP16/BF16 元素）。若使用 32 位 `int` 进行偏移量乘法，在高 VRAM 利用率下会引发静默的整数回绕与非法内存访问崩溃。

---

## 导航

* **上一篇：** [01 — 动态调度与 *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md)
* [关卡 4 概览](./README.md)
* **下一篇：** [03 — Engine 架构解析](./03-engine-architectures.md)
