# 03 — *KV* 状态传输

> **页面导航：** [上一篇：02 — 分离式 Prefill/Decode 架构](./02-disaggregated-prefill-decode-architecture.md) | [关卡 9 目录](./README.md) | **下一篇：** [04 — 分布式 MoE 系统工程](./04-distributed-moe-systems-engineering.md)

当提示词处理（*Prefill*）与 *token* 生成（*Decode*）运行在不同的服务器上时，*Prefill* 期间算出的中间注意力状态必须在 *Decode* 生成第二个 *token* 之前跨网络搬运过去。本文档详述在数毫秒内搬运吉字节级状态所需的数学计算、传输软件栈、流水线技术以及 GPU 显存布局。

---

## 核心概念与术语

下文按依赖顺序定义了本文使用的全部模型参数、网络原语与 GPU 显存机制：

### 1. 模型与注意力状态基础
* ***Prefill*、*Decode*、*TTFT* 与 *KV Cache*：** *Prefill* 并行处理全部提示词 *token* 并输出第一个 *token*（完成 ***TTFT***，首字延迟）。*Decode* 逐个生成后续 *token*。***KV*（键值）*Cache*** 保存所有已处理 *token* 的 *Key* 与 *Value* 注意力向量，使 *Decode* 无需重复计算。
* ***Transformer* 层组件（$L_{\text{layers}}$、*QKV Proj*、*RoPE*、*FlashAttention*、*FFN/MLP*）：** LLM 堆叠 $L_{\text{layers}}$ 个 *Transformer* 层。每一层计算 *Query*、*Key* 与 *Value* 向量（***QKV Projection***），对 $Q$ 与 $K$ 施加位置旋转（***RoPE***，旋转位置编码），计算注意力（***FlashAttention***），最后以一个前馈网络收尾（***FFN/MLP***：`Gate + Up + Down` 投影，消耗了该层约 65–75% 的数学运算即 ***FLOPs***）。
* ***GQA*（分组查询注意力）与 *MLA*（多头潜在注意力）：** ***GQA*** 通过在多个 *Query* 头间共享 $n_{\text{kv\_heads}}$ 个 *Key*/*Value* 头（每个头维度为 $d_{\text{head}}$）来缩减 *KV cache* 体积。***MLA***（用于 DeepSeek-V3）将每个 *token* 的 *Keys* 与 *Values* 压缩进单个长度为 $d_c + d_R$ 的紧凑潜在向量。
* ***BF16* / *FP16* vs. *FP8*：** ***BF16*/*FP16*** 每个数占 2 字节；***FP8*** 使用 1 字节，直接将 *KV cache* 显存与网络传输字节数减半。

### 2. 硬件总线、互联与 *RDMA* 原语
* ***NIC*、400G *NDR*、100GbE 与多轨条带化（*Multi-Rail Striping*）：** ***NIC*** 是服务器的网络适配器（例如有效速度约 48 GB/s 的 400 Gbps *InfiniBand NDR*，或 100 Gbps 以太网 *100GbE*）。***Multi-rail striping*** 将一次大传输并行切分到 8-GPU 服务器的全部 8 块 *NIC* 上（聚合约 384 GB/s）。
* ***PCIe*、*BAR1*、`MaxReadReqSize`、*QPI*/*UPI*、*NVMe-oF*、*CXL* 与 *SRAM*：** ***PCIe*** 是连接 CPU、GPU 与 *NIC* 的主板总线；***BAR1*** 是向 *NIC* 暴露 GPU *HBM* 的 *PCIe* 地址窗口；**`MaxReadReqSize`** 是 *PCIe* 对单次读事务大小的硬件限制。***QPI*/*UPI*** 是插槽间 CPU 链路（跨越它们会拖慢 *PCIe* 传输）。***NVMe-oF***（基于网络的 NVMe）与 ***CXL*** 连接远端 SSD/DRAM；***SRAM*** 是高速片上内存（在 *NIC* 内部用于缓存地址翻译）。
* ***RDMA*、`libibverbs`、`ibv_reg_mr`、`ibv_reg_dmabuf_mr`、`nvidia-peermem`、`dma-buf` 与 *MTT*：** ***RDMA*** 允许 *NIC* 绕过操作系统内核直接读写远端内存。`libibverbs` 是 Linux *RDMA* 库。**内存注册**（`ibv_reg_mr` 或通过 `nvidia-peermem`/`dma-buf` 的现代 `ibv_reg_dmabuf_mr`）锁定 GPU 页面并将其物理 *BAR1* 地址写入 *NIC* 的 ***MTT*（内存翻译表）**，返回 **`lkey`**（本地访问键）与 **`rkey`**（远端访问键）。
* ***WQE*、*SQ*、`ibv_post_send`、门铃批处理（*Doorbell Batching*）、`ibv_sge` 与 `max_sge`：** 软件通过 `ibv_post_send` 向 **发送队列（*SQ*）**提交 ***WQEs*（工作队列元素）**并敲响 *NIC* 的 ***Doorbell***。**门铃批处理**将多个 *WQEs* 串成链后只敲响一次门铃。一个 **`ibv_sge`（散射-聚集元素）**允许单个 *WQE* 描述最多 `max_sge` 个非连续内存块。
* **单边 *Verbs*（`RDMA_WRITE`、`RDMA_WRITE_WITH_IMM`、`RDMA_READ`）：** `RDMA_WRITE` 利用 `rkey` 将数据推送到远端虚拟地址（`remote_va`），零远端 CPU 参与（`WITH_IMM` 额外附带一个 32 位通知标志）。`RDMA_READ` 从远端对等体拉取数据。

### 3. 传输中间件与 GPU 流水线化
* ***NCCL* / `PyNccl`：** NVIDIA 的集合通信库；它假设一个固定的 GPU 组，其中任何单个节点失效都会导致整个通信器崩溃重建。
* ***NIXL*、*UCX*（`UCT`、`UCP`、`rc_mlx5`、`dc_mlx5`、`cuda_ipc`、`gdr_copy`、`RNDV`）与 *Mooncake TE*：** ***NIXL*（*NVIDIA Inference Transfer Library*）**在可插拔后端（***UCX***、***GPUDirect RDMA***、***GPUDirect Storage (GDS)*** 以及 GPU 发起 *RDMA* 的 ***NVSHMEM***）之上提供动态点对点代理（`nixlAgent`）与异步传输列表（`nixlXferDescList`）。***UCX*** 分为 **`UCT`**（硬件传输层：可靠连接 `rc_mlx5`、避免 $O(N^2)$ 队列对的动态连接 `dc_mlx5`、*NVLink* `cuda_ipc`、低延迟 BAR 映射 `gdr_copy`）与 **`UCP`**（协议层：针对 $<8\text{ KB}$ 选择内联拷贝 ***Eager***，针对大张量选择零拷贝会合 ***Rendezvous `RNDV`***）。***Mooncake TE*** 是一个具备拓扑感知多轨路由能力的 C++ *RDMA*/NVMe-oF 传输引擎。
* ***CUDA Streams* 与事件（`ComputeStream`、`TransferStream`、`cudaEventRecord`、`cudaStreamWaitEvent`）：** ***CUDA Streams*** 是相互独立的 GPU 操作队列。在 `ComputeStream` 上记录 `cudaEventRecord` 并在 `TransferStream` 上通过 `cudaStreamWaitEvent` 等待它，可完全在 GPU 上完成数据传输与计算的同步，而不阻塞宿主机 CPU。

### 4. *PagedAttention* 布局、*TP* 重分片与 *CUDA VMM*
* ***PagedAttention*、*NHD* vs. *HND* 布局与 *Triton*/CUDA 暂存 *Kernel*：** ***PagedAttention*** 将 *KV cache* 存放在固定大小的虚拟页块（`block_size` 个 *token*）中。***NHD*** 布局（`[num_blocks, 2, num_layers, ...]`）将每层的数据分散在数千个块中；***HND*** 布局（`[num_layers, 2, num_blocks, ...]`）先按层对块分组。轻量级 ***Triton*/CUDA *kernel*** 能在约 15–20 µs 内将分散的块打包进连续的 GPU **暂存缓冲区（*staging buffer*）**，使 *RDMA* 只需发出单次批量写操作。
* **非对称张量并行（$TP_P \neq TP_D$）与 *GQA* 头去重：** *Prefill* 常比 *Decode* 使用更多 GPU（如 $TP_P = 8$ vs. $TP_D = 4$）。传输层必须将每张 *Prefill* GPU 的 *KV* 头映射到 *Decode* 上正确的头切片位置——且当 $TP_P > n_{\text{kv\_heads}}$ 时，跳过发送奇数 *rank* 上重复保存的 *KV* 头副本。
* ***CUDA VMM*（`cudaMalloc`、`cuMemCreate`、`cuMemMap`、2 MB 粒度）与静态 *KV Arena*：** 引擎不再逐请求注册内存，而是在启动时利用 CUDA 虚拟内存管理（2 MB 物理页粒度的 `cuMemCreate` + `cuMemMap`）分配一块 **静态 *KV Arena*** 并一次性完成注册，实现 **0 µs** 的逐请求注册开销并杜绝 *NIC MTT* 缓存未命中。

---

## 1. *KV Cache* 数据量数学与网络带宽预算

*Prefill* 与 *Decode* 的物理分离在计算提示词表征与生成第二个 *token* 之间引入了一个强制性的数据搬运步骤：**KV 状态传输**。如果采用朴素实现（宿主机中转 *TCP*、无流水线的全上下文传输、逐请求动态 `ibv_reg_mr`，或成千上万次微小的非连续 *RDMA* 写），*KV* 传输会为 *TTFT* 凭空增加数百毫秒，彻底毁掉分离架构的收益。

对于标准的分组查询注意力（*GQA*）*Transformer*，长度为 $S$ 个 *token* 的提示词的 *KV cache* 对应一个形状为 `[L_layers, 2, S, n_kv_heads, d_head]` 的 PyTorch 张量。其总字节数为：

$$\text{Bytes}_{\text{KV}}(S) = 2 \times L_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times S \times b_{\text{dtype}}$$

其中因子 $2$ 对应 $K$ 与 $V$，$b_{\text{dtype}}$ 在 *FP16*/*BF16* 下为 $2\text{ bytes}$，在 *FP8* 下为 $1\text{ byte}$。例如，在 *BF16* 下的 Llama-3.1-70B（$L_{\text{layers}} = 80$，$n_{\text{kv\_heads}} = 8$，$d_{\text{head}} = 128$）上，每个 *token* 消耗 $2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ bytes} = 320\text{ KB}$，因此一个 32k-*token* 提示词会产生 **10.0 GB** 必须跨越网络的 *KV* 状态。

### 具体规模示例（*BF16* vs. *FP8*）

| 模型 | $L_{\text{layers}}$ | $n_{\text{kv\_heads}}$ | $d_{\text{head}}$ | 每 *Token KV* 字节（*BF16*） | $S=8\text{k}$ 时 *KV* | $S=32\text{k}$ 时 *KV* | 非流水线 @ 400G（单 *NIC*, 48 GB/s） | 流水线化多轨 @ 8x 400G（384 GB/s） |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3.1-8B** | 32 | 8 | 128 | 128 KB | 1.0 GB | 4.0 GB | 83 ms（$32\text{k}$） | ~10.4 ms（$32\text{k}$） |
| **Llama-3.1-70B** | 80 | 8 | 128 | **320 KB** | **2.5 GB** | **10.0 GB** | **208 ms**（$32\text{k}$） | **~26.0 ms**（$32\text{k}$） |
| **Llama-3.1-405B** | 126 | 8 | 128 | 504 KB | 3.94 GB | 15.75 GB | 328 ms（$32\text{k}$） | ~41.0 ms（$32\text{k}$） |
| **DeepSeek-V3 (*MLA*)** | 61 | $d_c + d_R = 576$ *（潜在向量）* | — | **~70 KB** *（BF16）* | **547 MB** | **2.19 GB** | **45.6 ms**（$32\text{k}$） | **~5.7 ms**（$32\text{k}$） |

*工程洞察：* 即使拥有 8x 400G *InfiniBand NDR* 轨道（总计 384 GB/s），在 32k 上下文下为 Llama-3.1-70B 非流水线传输 10 GB *KV* 也要耗时 **26 ms**（单 400G *NIC* 上为 **208 ms**——在 *100GbE* 上更是高达 **833 ms**！）。这使得 **多轨条带化（*multi-rail striping*）**、***FP8 KV* 量化**以及 **逐层计算/通信重叠**成为必选项。

---

## 2. 传输中间件栈：*NIXL*、*UCX* 与 *Mooncake TE*

标准的 PyTorch 分布式训练依赖以 ***NCCL*** 为后端的 `torch.distributed`，它是专为跨固定 GPU 世界组的对称集合操作（`AllReduce`、`AllGather`）而设计的。然而，在分离式 *serving* 集群中，*Prefill* 与 *Decode* 池独立扩缩容，节点还会动态失效或弹性伸缩——只要有一个节点从 *NCCL* 通信器中掉线，整个通信器就会中止并必须重建。因此，生产级推理引擎既避开了冗长的原始 `libibverbs` 样板代码，也避开了僵硬的 *NCCL* 世界组，转而采用专用的点对点传输抽象：

### 1. NVIDIA *NIXL*（*NVIDIA Inference Transfer Library*）
专为分离式推理（NVIDIA Dynamo、vLLM、TensorRT-LLM）打造的统一数据平面：
* **统一的点对点抽象：** 不同于 *NCCL*（需要全局世界组初始化，单节点故障即拖垮通信器），*NIXL* 采用 **非对称、动态的点对点代理**（`nixlAgent`）。节点可动态加入/退出，无需全局屏障。
* **异构后端插件：** 在单一非阻塞描述符 API（`nixlXferDescList`）之下封装可插拔后端：
  * ***UCX* / *Libfabric***：用于 *InfiniBand* 与 *RoCEv2 GPUDirect RDMA*。
  * ***NVLink* / *NVSHMEM***：用于节点内或 *GB200 NVL72* 内存语义拷贝。
  * ***GPUDirect Storage (GDS)* / *POSIX* / *S3***：用于向 NVMe SSD 或对象存储的分层 *KV* 卸载。
* **异步句柄模型：** `createXferReq` -> `postXferReq` -> 非阻塞轮询 `getXferStatus`，实现与 *CUDA streams* 的无缝重叠。

### 2. *UCX*（*Unified Communication X*）
成熟的 HPC 传输框架，被 *NIXL*、vLLM（`PyNccl`/*UCX* 连接器）与 SGLang 作为底层引擎使用：
* **分层架构：**
  * `UCT`（传输层）：直接驱动硬件（`rc_mlx5` 可靠连接 *IB*、在大规模集群中避免 $O(N^2)$ *QPs* 的 `dc_mlx5` 动态连接 *IB*、`cuda_ipc` *NVLink*、`gdr_copy` 低延迟 *PCIe BAR* 映射）。
  * `UCP`（协议层）：自动为微小元数据（$< 8\text{ KB}$）选择 ***Eager* 协议**（内联拷贝），为大块 *KV* 张量选择 **会合（*Rendezvous*, `RNDV`）协议**（零拷贝 `RDMA_WRITE`/`RDMA_READ`），并负责跨多块 *NIC* 的多轨条带化。

### 3. *Mooncake Transfer Engine*（*TE*）
专为 Kimi 的 *Mooncake* 架构在 `libibverbs`、*NVMe-oF* 与 *CXL*/DRAM 之上直接构建的开源 C++ 引擎：
* **批量非连续散射-聚集：** 通过硬件 **门铃批处理（*doorbell batching*）**（在 *SQ* 中链接多个 *WQEs* 并仅敲响一次 *NIC* 门铃）优化，在单次调用中传输数百个不连续的 *PagedAttention* 块。
* **拓扑感知多轨路由：** 自动将 GPU 显存缓冲区绑定到其 *PCIe* 本地 *NIC*（避免跨插槽 *QPI*/*UPI* 惩罚），并在健康 *NICs* 之间均衡 *KV* 流量，当某条轨道降级时自动故障转移。

---

## 3. *Push* vs. *Pull* 传输模式

分离式引擎在两种基本的 *RDMA* 传输方向间做出选择：***Push***（每当一层算完，*Prefill* 立即直接写入 *Decode* 预分配的 *HBM*）与 ***Pull***（*Prefill* 将 *KV* 块暂存在本地或共享缓冲区，*Decode* 仅在准备准入该请求时再去拉取）：

### *Push* 模式（*Prefill* 发起 `IBV_WR_RDMA_WRITE`）
1. *Decode* 预分配目标 *KV* 块并将 `(rkey, dest_VAs[])` 发给 *Prefill*。
2. 随着 *Prefill* 计算出 *KV* 张量，*Prefill* 通过 `RDMA_WRITE` 将其直接推送进 *Decode* 的 *HBM*（完成后附带 `IMM` 通知）。

* **优势：**
  * **支持逐层流式传输：** *Prefill* 在第 $l$ 层注意力一算完就能立即传输第 $l$ 层的 *KV* 块——将网络传输重叠在第 $l+1 \dots L-1$ 层的 *prefill* 计算之下。
  * **零 *Decode* 计算停顿：** *Decode* GPU 无需消耗 *SM*/CPU 周期发起读请求；*token* 状态通过 *NIC DMA* 直接物化在 *Decode HBM* 中。
* **劣势：**
  * **准入耦合：** *Prefill* 必须在开始 *prefill* *之前*就知道要写入*哪台* *Decode* 实例以及*哪些*物理块 *VAs*（或者在本地缓存直到分配完成）。
  * ***Prefill* 队头风险：** 若目标 *Decode* 节点在 *prefill* 中途停顿或掉线，*Prefill* 的发送队列会堆积阻塞。

### *Pull* 模式（*Decode* 发起 `IBV_WR_RDMA_READ`）
1. *Prefill* 将算好的 *KV* 块写入本地已注册缓冲区（或卸载到分布式 CPU/NVMe *Mooncake Store*），并向 *Router*/索引发布 `(rkey, src_VAs[])` 元数据。
2. 当 *Decode* 节点准备好将该请求准入其 *batch* 时，*Decode* 发起 `RDMA_READ` 将 *KV* 块拉入本地 *HBM*。

* **优势：**
  * **严格的时间解耦：** *Prefill* 算完后（可选地将 *KV* 暂存到廉价的宿主机 DRAM/*Mooncake Store*），立即释放 GPU *HBM* 服务下一个提示词——即使此时所有 *Decode* GPU 暂时都处于饱和状态。
  * **原生多消费者前缀复用：** 多个 *Decode* 副本可以直接从中央 DRAM 缓存 `RDMA_READ` 共享的系统提示词 *KV* 块，无需协调推送目标。
* **劣势：**
  * **难以做逐层重叠：** 除非 *Prefill* 通过共享内存/原子标志显式通知每一层的就绪状态，否则 *Decode* 很难提前开始拉取第 $l$ 层。
  * **更高的协议延迟：** `RDMA_READ` 需要一次完整的网络往返（`Read Request` $\to$ `Read Response`），且消耗远端 *PCIe* 读完成信用（通常比单向投递的 `RDMA_WRITE` 更慢，也对 *PCIe* `MaxReadReqSize` 更敏感）。

---

## 4. 逐层流水线化 *KV* 流式传输

在标准的 *Transformer* 第 $l$ 层中，注意力投影在 *FlashAttention* 结束**之前**、更是在该层繁重的 *FFN/MLP*（`Gate + Up + Down` 投影，消耗了该层约 65–75% 的 *FLOPs*！）开始**很久之前**，就已经算出了 $K_l$ 和 $V_l$。

**逐层流水线化（*Layer-wise pipelining*）** 利用这一层内结构，将约 95–99% 的 *KV* 传输延迟隐藏在 *Prefill* 计算背后。默认情况下，PyTorch 在单条 *CUDA stream* 上顺序执行所有操作；通过将计算与网络传输拆到两条由 GPU 端事件同步的独立 *CUDA streams* 上，*NIC* 在 GPU 的 *Tensor Cores* 立即转向第 $l$ 层繁重的 *MLP* 的同时，就开始传输第 $l$ 层的 *KV* 张量：

1. **双流架构：** *Prefill* 在 `ComputeStream` 上运行层计算，并在 `TransferStream`（或专用的 CPU *RDMA* 轮询线程 / GPU 发起的 *NVSHMEM* *kernel*）上执行传输。
2. **逐层信号通知：** 在 `ComputeStream` 上的 $K_l, V_l$ 写回 *kernel*（以及 $K_l$ 上的 *RoPE*）完成之后，引擎立即记录一个轻量级的 `cudaEventRecord(kv_ready[l], ComputeStream)`。
3. **并发执行：** `TransferStream` 等待 `kv_ready[l]`（通过 `cudaStreamWaitEvent`，零 CPU 阻塞！）并触发第 $l$ 层 *KV* 块的非阻塞 *NIXL* / `RDMA_WRITE`，与此同时 `ComputeStream` 毫不停歇地继续执行注意力输出投影、第 $l$ 层 *MLP* 以及第 $l+1 \dots L-1$ 层。
4. **暴露的关键路径延迟：**
   设 $T_{\text{comp}}(l)$ 为单层的计算时间（*MLP* + 下一层注意力），$T_{\text{comm}}(l) = \frac{\text{Bytes}_{\text{KV}}(l)}{\text{BW}_{\text{eff}}}$ 为单层 *KV* 切片的 *RDMA* 传输时间。叠加到 *TTFT* 上的暴露网络延迟为：

   $$T_{\text{exposed\_kv}} = \sum_{l=0}^{L-2} \max\!\Big(0,\; T_{\text{comm}}(l) - T_{\text{comp}}(l)\Big) + T_{\text{comm}}(L-1)$$

   *数值验算（Llama-3.1-70B，$S=16,384$，H100 上 TP=8 + 8x 400G IB）：*
   * 总 *prefill* 计算时间 $\approx 450\text{ ms} \implies T_{\text{comp}}(l) \approx 5.6\text{ ms/layer}$。
   * 总 *KV* 大小 $= 5.0\text{ GB} \implies 64\text{ MB/layer}$。在 8x 400G *NICs*（384 GB/s）上，$T_{\text{comm}}(l) \approx 0.17\text{ ms/layer} \ll 5.6\text{ ms/layer}$！
   * 甚至在*单块* 400G *NIC*（48 GB/s）上，$T_{\text{comm}}(l) \approx 1.33\text{ ms/layer} < 5.6\text{ ms/layer}$！
   * **结果：** 第 $0 \dots 78$ 层被 **100% 隐藏**（$T_{\text{exposed}} = 0$），只有最后一层 $L-1$（$0.17\text{ ms}$ 至 $1.33\text{ ms}$）落在 *TTFT* 关键路径上——将暴露的传输开销从 **104 ms 暴降至 1.3 ms**！

```mermaid
sequenceDiagram
    autonumber
    participant Comp as "Prefill ComputeStream (GPU)"
    participant Evt as "CUDA Event / 轮询器"
    participant Trans as "TransferStream / ConnectX NIC"
    participant Dec as "Decode GPU HBM"

    Note over Comp,Dec: 第 0 层执行
    Comp->>Comp: 第 0 层 QKV Proj + RoPE -> 将 K_0, V_0 写入 HBM
    Comp->>Evt: cudaEventRecord(kv_ready[0])
    par 第 0 层计算尾部 + 第 1 层
        Comp->>Comp: 第 0 层 Attention + O_Proj + MLP (5.6 ms)
        Comp->>Comp: 第 1 层 QKV Proj + RoPE -> 写入 K_1, V_1
    and 第 0 层网络传输 (0.2 - 1.3 ms)
        Evt-->>Trans: 触发 RDMA_WRITE(K_0, V_0)
        Trans->>Dec: 零拷贝 PCIe P2P DMA -> IB 网络 -> Decode HBM[第 0 层]
    end

    Note over Comp,Dec: 流水线稳态 (第 1 到 L-2 层完全隐藏)
    Comp->>Evt: cudaEventRecord(kv_ready[1])
    Evt-->>Trans: 在第 1 层 MLP + 第 2 层执行期间异步 RDMA_WRITE(K_1, V_1)

    Note over Comp,Dec: 最终层 L-1
    Comp->>Comp: 第 L-1 层 QKV + Attn + MLP + LM Head -> 输出 t1 (TTFT!)
    Comp->>Evt: cudaEventRecord(kv_ready[L-1])
    Evt-->>Trans: RDMA_WRITE_WITH_IMM(K_(L-1), V_(L-1), imm=req_done)
    Trans->>Dec: 投递最后一层 + 完成标志 (仅暴露约 1.3 ms)
```

---

## 5. 分页块散射-聚集 vs. 连续布局与 *TP* 重分片

生产环境中的 *KV cache* 传输很少是一次简单的连续 `memcpy`。这里存在两大结构性复杂问题：***PagedAttention* 碎片化** 与 **非对称张量并行（$TP_P \neq TP_D$）**。

### 问题 A：*PagedAttention* 显存布局与散射-聚集爆炸

推理引擎以固定大小的虚拟页（例如 `block_size = 16` 个 *token*）分配 *KV cache*。存在两种常见的物理张量布局：

1. ***NHD*（块优先 / 交错布局）：** `[num_blocks, 2, num_layers, num_kv_heads_local, block_size, head_dim]`
   * 在 *NHD* 中，一个 32k-*token* 提示词（`2,048` 个块）的单层 *KV* 切片被**打散在 2,048 个非连续显存孤岛上**，甚至在单个块内部，第 $l$ 层与第 $l+1$ 层也被微小的步长隔开。
   * 为每个请求发出 `80 层 * 2 (K,V) * 2,048 块 = 327,680` 次独立的 *RDMA* 工作请求（`ibv_post_send`），会直接撑爆硬件发送队列深度（通常 1K–16K *WQEs*），并卡死在 *NIC WQE* 处理极限上（约 10–50M *WQEs/s* -> 单纯 *WQE* 瓶颈就高达约 6–30 ms！）。
2. ***HND* / 层优先布局：** `[num_layers, 2, num_blocks, num_kv_heads_local, block_size, head_dim]`
   * 按 `[layer, K/V]` 分组使第 $l$ 层的所有块都留在同一片连续块池中，从而允许将连续块（在单提示词 *prefill* 中很常见！）合并成每层 **1–16 个大型 *SGE*（`ibv_sge`）段**。

#### 硬件散射-聚集（`ibv_sge`）vs. GPU 连续暂存缓冲区
当块处于非连续状态时（例如碎片化的前缀分配或 *NHD* 布局）：
* **硬件散射-聚集（`ibv_sge`）：** 单个 *WQE* 接受一个 `sge_list[]` 指针数组（ConnectX-7 上每个 *WQE* 至多 `max_sge` $\approx 16\text{–}30$ 个条目）。当碎片化程度低（连续块 ID 居多）时效果很好，可省去额外的 GPU 拷贝。
* **GPU 聚集/打包暂存 *Kernel*（高碎片化或布局转置时的首选）：** 一个轻量级 *Triton*/CUDA *kernel* 将第 $l$ 层零散的 *PagedAttention* 块聚集到一个预分配的 **连续 GPU 暂存缓冲区**（`64 MB` 乒乓环）中。由于 *HBM3*/*HBM3e* 带宽高达 **3.35–4.8 TB/s**，在 GPU *HBM* 内打包 64 MB 仅需 **~15–20 µs**——却能把 2,048 次零散的 *RDMA* 写折叠成 **1 次全速 48 GB/s 线速的批量 `RDMA_WRITE`**！*Decode* 端到达后运行逆向散射 *kernel*（若已预先转置则直接就地写入）。

### 问题 B：非对称张量并行（$TP_P \neq TP_D$）与 *GQA* 重分片

在分离式集群中，*Prefill* 常以 $TP_P = 8$ 运行，而 *Decode* 则以 $TP_D = 4$ 或 $TP_D = 2$ 运行（甚至同为 $TP_D = 8$ 但头/页布局不同）。考虑一个拥有 **$n_{\text{kv\_heads}} = 8$** 的模型（如 Llama-3.1-70B）：

* **情形 1：头聚合（$TP_P = 8 \to TP_D = 4$）**
  * 在 *Prefill*（$TP_P=8$）上，每张 GPU 持有 $8 / 8 = 1$ 个 *KV* 头（`P_GPU0` 持 `head_0`，`P_GPU1` 持 `head_1`，依此类推）。
  * 在 *Decode*（$TP_D=4$）上，每张 GPU 持有 $8 / 4 = 2$ 个 *KV* 头（`D_GPU0` 持 `head_0, head_1`；`D_GPU1` 持 `head_2, head_3`，依此类推）。
  * **传输映射：** `P_GPU0` 与 `P_GPU1` 两者各自将自己的单个头传输到 `D_GPU0` 目标缓冲区内**互不重叠的头切片偏移处**！
  * **关键布局要求：** 为了让 `P_GPU0` 与 `P_GPU1` 无需中间拷贝就能直接写入 `D_GPU0` 的块，`num_kv_heads_local` 必须是相对于 `(block_size, head_dim)` 更外层的维度——即 `[layer, 2, head_local, block_id, block_size, head_dim]` 或 `[layer, 2, block_id, head_local, block_size, head_dim]`，其中 `P_GPU0` 写入步长偏移 `head=0` 处，`P_GPU1` 写入步长偏移 `head=1` 处。如果 `block_id` 在外层且 `head_local` 在内层，`P_GPU0` 与 `P_GPU1` 会在每个块内部交错，使得不做 *Decode* 端散射/转置的直接 *RDMA* 每块需要 1 个 *WQE*——此时采用 GPU 暂存转置会快得多。

* **情形 2：*GQA* 头去重（$TP_P > n_{\text{kv\_heads}}$，例如 $TP_P = 8, n_{\text{kv\_heads}} = 4 \to TP_D = 4$）**
  * 当 $TP_P = 8$ 且 $n_{\text{kv\_heads}} = 4$ 时，*Prefill* GPU `(0,1)`、`(2,3)`、`(4,5)`、`(6,7)` 分别持有 `head 0, 1, 2, 3` **完全相同的冗余副本**。
  * 朴素的传输层会把全部 8 份分片都传过去——白白浪费 **50% 的 *RDMA* 带宽**！
  * 拓扑感知传输层（*NIXL* / *Mooncake*）仅指定**偶数 *ranks***（`P_GPU0, P_GPU2, P_GPU4, P_GPU6`）作为发送方——以零额外计算把 *KV* 传输字节数直接砍半！

```mermaid
flowchart TD
    subgraph PrefillPool["Prefill 节点 (TP_P = 8, 每 GPU 1 个 KV 头, NHD 分页布局)"]
        P0["P_GPU 0: KV Head 0 (分散页)"] --> Pack0["GPU 打包/转置 Kernel -> 连续层缓冲区"]
        P1["P_GPU 1: KV Head 1 (分散页)"] --> Pack1["GPU 打包/转置 Kernel -> 连续层缓冲区"]
        P2["P_GPU 2..7: KV Heads 2..7"] --> PackN["GPU 打包/转置 Kernels"]
    end

    subgraph Transport["NIXL / Mooncake 多轨 GPUDirect RDMA"]
        Pack0 -->|"RDMA Write (Rail 0 -> D_GPU0 Head 0 切片)"| Rail0["IB 交换机 Rail 0"]
        Pack1 -->|"RDMA Write (Rail 1 -> D_GPU0 Head 1 切片)"| Rail1["IB 交换机 Rail 1"]
        PackN -->|"RDMA Writes -> D_GPU1..3"| RailN["IB 交换机 Rails 2..7"]
    end

    subgraph DecodePool["Decode 节点 (TP_D = 4, 每 GPU 2 个 KV 头)"]
        Rail0 -->|"BAR1 直写暂存区 / Head 0"| D0["D_GPU 0: 将 Heads 0 与 1 组装进 PagedAttention 块"]
        Rail1 -->|"BAR1 直写暂存区 / Head 1"| D0
        RailN -->|"BAR1 直写"| D1["D_GPU 1..3: 将 Heads 2..7 组装进 PagedAttention 块"]
    end
```

---

## 6. 内存注册（`ibv_reg_mr`）开销与缓解

在 PyTorch 中，调用 `torch.empty(...)` 通常能从 PyTorch 内部缓存分配器中飞快地拿到显存。然而对于 *RDMA*，除非一个新分配张量的虚拟页已被锁定在物理内存中并通过 `ibv_reg_mr()` 映射进 *NIC* 的硬件翻译表，否则 *NIC* 无法安全地从它执行 *DMA*。在推理热路径上对 GPU 显存调用 `ibv_reg_mr()` **代价极其高昂**：

1. **内核陷入与页面锁定：** 陷入 Linux 内核，锁定虚拟地址范围，跨全部 2 MB / 64 KB GPU 页向 `nvidia-peermem` / `dma-buf` 查询物理 *BAR1* 映射。
2. ***NIC MTT* 编程：** 发送 *PCIe* 命令将数千条内存翻译表条目写入 ConnectX *NIC* 的板载 *SRAM*/缓存。
3. **延迟代价：** 注册单个 100 MB 缓冲区耗时 **约 500 µs 到 5 ms**（而注册 100 个独立的 1 MB 张量可超过 **50 ms**），彻底串行化请求执行。

### 生产级缓解措施

1. **静态 *KV Arena* 预注册（强制要求）：**
   * 在引擎启动时，将整个 *KV Cache* 池分配为**单个连续的虚拟内存区域（*arena*）**（例如通过 `cudaMalloc` 或 `cuMemCreate` + `cuMemMap` 分配 60 GB），外加一小池**连续对齐的暂存缓冲区（*Staging Buffers*）**（例如 $4 \times 128\text{ MB}$）。
   * 在**启动时仅调用一次** `ibv_reg_dmabuf_mr()`（或通过 *NIXL* `registerMem` 调用 `ibv_reg_mr()`），并在整个进程生命周期内缓存得到的 `(lkey, rkey)` 对。
   * **逐请求注册开销：** **0 µs**。每一个 *PagedAttention* 块 ID `b` 只需使用同一个预注册的 `rkey`/`lkey` 映射到 `base_va + b * block_bytes`。
2. **大页 / 2 MB 连续物理分配：**
   * 使用具备 2 MB 物理粒度的 *CUDA VMM*（`cuMemCreate`）可将 ConnectX *NIC* 上缓存的 *MTT* 条目数降至最低——防止在跨越 100 GB *KV arena* 随机散射写入时于 *NIC* 硬件内部发生 ***MTT* 缓存未命中**。
3. **对等端内存句柄缓存（`rkey` 仅交换一次）：**
   * *Prefill* 与 *Decode* 代理不再逐请求交换 `rkey` 元数据，而是在集群握手期间交换一次各自静态 *arena* 的 `(base_va, rkey, block_stride)` 描述符。逐请求控制消息仅携带紧凑的整型 **块 ID（*Block IDs*）**数组（例如 `[104, 105, 819, ...]`），使控制 *RPCs* 体积始终控制在 1–2 KB 以内。

---

> **页面导航：** [上一篇：02 — 分离式 Prefill/Decode 架构](./02-disaggregated-prefill-decode-architecture.md) | [关卡 9 目录](./README.md) | **下一篇：** [04 — 分布式 MoE 系统工程](./04-distributed-moe-systems-engineering.md)
