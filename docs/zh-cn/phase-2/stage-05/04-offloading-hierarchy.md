# 04 — *Offloading* 层级：跨 VRAM、*Pinned RAM* 与 NVMe 的异步数据搬运

[← 上一篇：*KV* 量化](./03-state-compression-kv-quantization.md) · [关卡 5 概览](./README.md) · [下一篇：管理策略与 *Eviction* →](./05-management-policies-eviction.md)

---

即便结合了压缩与分页技术，当数百名用户在长对话的轮次之间暂停思考时，GPU 的片上显存仍会迅速填满。本节将阐明推理服务器如何在后台跨系统 RAM 与固态硬盘搬运非活跃的 *KV Cache* 数据，同时不暂停任何正在进行的 *token* 生成。

## 核心概念与基础术语

* **Tier 1（GPU HBM3 / VRAM）、Tier 2（Host DDR5 DRAM）与 Tier 3（NVMe SSD / RAID-0）：** 三级存储层级：**Tier 1** 是 GPU 的超高速片上显存（**HBM3 / HBM3e / VRAM**）；**Tier 2** 是服务器 CPU 的主内存（**Host DDR5 DRAM**）；**Tier 3** 是非易失性 **NVMe SSD** 闪存（常跨多块硬盘条带化为 **RAID-0** 以获得更高速度）。
* **PagedAttention、GQA、FP8、TP=2、Decode 与 ITL：** ***PagedAttention*** 将 *KV Cache* 存于固定大小块中；**GQA** 在多个 Query 头之间共享 *KV* 头；**FP8** 以 1 字节存储数值；**TP=2** 将模型切分至 2 张 GPU。***Decode*** 每步生成一个 *token*，**ITL（Inter-Token Latency）**是连续输出 *token* 之间的延迟。
* **PCIe（Gen4/Gen5 x16）、PCIe TLP 与 NVLink-C2C：** **PCIe** 是连接 CPU、RAM、NVMe 硬盘与 GPU 的扩展总线（数据以带有 **TLP，Transaction Layer Packet** 事务层包头的数据包传输）。**NVLink-C2C** 是 NVIDIA Grace-Hopper 系统上速度高得多的芯片间直连互连。
* **DMA（Direct Memory Access）与拷贝引擎（Copy Engines，H2D / D2H）：** **DMA** 允许硬件控制器直接在内存池间传输数据，无需 CPU 逐字节搬运。GPU 拥有专用的**拷贝引擎（CE）**，能够以**全双工**方式同时执行 **H2D（Host-to-Device，CPU RAM $\to$ GPU VRAM）**与 **D2H（Device-to-Host，GPU VRAM $\to$ CPU RAM）**传输，完全不占用 GPU 计算核心（**SMs**）。
* **Pageable Memory vs. Pinned (Page-Locked) Memory（`malloc`、`cudaHostAlloc`、`cudaHostRegister`）：** 普通 CPU 分配（`malloc` / `new`）使用**可分页虚拟内存（*pageable memory*）**，Linux 内核随时可能移动或将物理 RAM 页**换出（*swap*）**。由于 GPU DMA 无法安全寻址移动中的内存页，对 *pageable memory* 调用 `cudaMemcpyAsync` 会迫使驱动阻塞并通过临时**中转（*staging* / *bounce*）缓冲区**拷贝。***Pinned*（锁页）内存**——通过 **`cudaHostAlloc`** 分配或通过 **`cudaHostRegister`** 注册（例如针对 `mmap` 缓冲区）——将物理页锁定在 RAM 中，使 DMA 能以全速 PCIe 速率异步运行。
* **NUMA、PCIe 根复合体（Root Complex）与跨路互联（UPI / Infinity Fabric）：** 在多路 CPU 服务器上，每个 CPU 插槽拥有自己的本地 RAM（**NUMA 节点**）与 **PCIe 根复合体**（连接邻近 GPU 的集线器）。若将 *pinned RAM* 分配在错误的 CPU 插槽上，每次 DMA 传输都必须跨越较慢的跨路互联链路（Intel 的 **UPI**、AMD 的 **Infinity Fabric**）；使用 `nvidia-smi topo -m` 与 `numa_alloc_onnode` / `mbind` 等工具可确保 GPU 与 RAM 位于同一 NUMA 节点。
* **CUDA Streams、`cudaEvent_t` 与 RAW 冒险（Hazard）：** **CUDA stream** 是独立的 GPU 工作队列（用于数学计算的 `compute_stream`、用于溢出卸出的 `d2h_stream`、用于预取的 `h2d_stream`；`cudaStreamNonBlocking` 可防止意外的全局同步）。不同于会阻塞 CPU 的 `cudaDeviceSynchronize()` 或 `cudaStreamSynchronize()`，通过 **`cudaEventRecord`**、**`cudaStreamWaitEvent`** 与 **`cudaEventQuery`** 实现的 **`cudaEvent_t`** 栅栏直接在 GPU 侧强制依赖顺序，从而绝不会发生 **RAW（Read-After-Write，写后读）冒险**（在传输中途覆写或读取数据块）。
* **分散-聚集（Scatter-Gather）、`cudaMemcpyBatchAsync` 与层主序分组（Layer-Major Grouping）：** 为每层区区 $32\text{ KiB}$ 的小块单独发起拷贝会在驱动启动与 PCIe 包头上浪费大量时间。先在 GPU 上将分散的块打包进连续缓冲区（或将同一个块的所有 $L$ 层合并在一起，即 **layer-major**），即可把成百上千次微小拷贝合并为单次数兆字节的大传输。
* **POSIX I/O、OS Page Cache、系统调用（Syscall）与 `O_DIRECT`：** 标准文件调用（`read`/`write`/`pread`/`pwrite`）属于**系统调用**（CPU 陷入操作系统内核），数据会经过 **OS Page Cache**（浪费 RAM 与 CPU）。以 **`O_DIRECT`** 打开文件可绕过 OS Page Cache 实现 NVMe 到用户态 RAM 的直接 DMA，前提是缓冲区与偏移量必须对齐到 SSD 块大小（$512\text{ B}$ 或 $4\text{ KiB}$）。
* **Linux `io_uring`（SQ、CQ、`IORING_SETUP_SQPOLL`）：** 一种高速 Linux 异步 I/O 接口，在用户态与内核间共享两个无锁环形缓冲区——请求**提交队列（SQ）**（存放 **SQE**）与**完成队列（CQ）**——配合预注册的锁页缓冲区（`IORING_REGISTER_BUFFERS`）以及可选的内核轮询（`IORING_SETUP_SQPOLL`），以极少的系统调用（`io_uring_enter()`）跑满 NVMe 硬盘。
* **GPUDirect Storage（GDS / `cuFile`）、BAR1 P2P 与 ACS/IOMMU：** **GDS**（`libcufile`：`cuFileRead`/`cuFileWrite`/`cuFileReadAsync`）允许 NVMe 驱动器经由 **PCIe 交换机**直接向 GPU 显存（**BAR1 P2P**）执行 DMA，彻底跳过 CPU RAM——除非主板 **ACS（Access Control Services）**或 **IOMMU** 地址转换迫使流量绕回 CPU 根复合体。
* **预测性预取（Predictive Prefetching）与双缓冲（Double-Buffering / Ping-Pong）：** **请求级预取**在返回会话的请求仍在队列等待时就开始从 RAM/NVMe 加载其 *KV Cache*。**逐层流水线预取**则使用两个交替的 VRAM 槽位（**双缓冲 / *ping-pong***），在计算第 $l$ 层的同时加载第 $l+1$ 层的 *KV*。

---

## 1. 带宽与容量墙：为何需要三级内存架构？

即便启用了 *PagedAttention*、GQA 与 FP8 量化，GPU HBM 容量相对于多租户智能体长会话而言依然极其稀缺：

* 一张 NVIDIA H100 80 GB 为 FP8 权重分配约 $70\text{ GB}$（对于 70B 模型），或在 TP=2 下每张 GPU 分配约 $40\text{ GB}$，仅留下 $30\text{–}40\text{ GB}$ 给 *KV* 块。
* Llama-3.1-70B（FP8）下单条 128K-*token* 的会话消耗 $160\text{ KiB/token} \times 131{,}072 \approx \mathbf{20.0\text{ GiB}}$。仅仅**两个**正在等待下一轮对话的空闲用户会话，就会耗尽整张 GPU 的 *KV* 池！
* 下一轮来临时重算 $128\text{K}$ 个 *token* 会烧掉约 $\sim 18\text{ 秒}$ 的 *Tensor Core* 时间；一直把它们留在 VRAM 中又会让系统并发度破产。

解决方案是构建跨越 **GPU HBM（Tier 1）**、**Pinned Host DRAM（Tier 2）**与 **NVMe SSD 存储（Tier 3）**的**三级分层 *KV* 内存架构**。

### 硬件物理特性对比

| 层级 | 介质 | 典型容量（每节点） | 峰值带宽 | 随机访问延迟 | 相对 HBM3 带宽 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | GPU HBM3 / HBM3e | $80\text{–}192\text{ GB/GPU}$ | **$3.35\text{–}8.0\text{ TB/s}$** | $\sim 100\text{ ns}$ | $1\times$ |
| **Tier 2** | Host DDR5 DRAM（经 PCIe Gen4/5 x16） | $512\text{ GB–}4\text{ TB}$ | PCIe 4.0 x16：有效 **$\sim 25\text{–}28\text{ GB/s}$**<br>PCIe 5.0 x16：有效 **$\sim 52\text{–}58\text{ GB/s}$**<br>（Grace-Hopper NVLink-C2C：$\sim 450\text{ GB/s}$） | $\sim 1\text{–}3\ \mu\text{s}$（DMA 建立） | **慢 $\sim 60\times\text{–}250\times$** |
| **Tier 3** | 企业级 NVMe SSD 阵列（RAID-0 / Gen5） | $4\text{–}64\text{ TB}$ | 单块 Gen4 NVMe：$\sim 7\text{ GB/s}$<br>4× Gen5 RAID-0：**$\sim 28\text{–}50\text{ GB/s}$** | $\sim 10\text{–}80\ \mu\text{s}$ | **慢 $\sim 100\times\text{–}500\times$** |

### 核心数学推论：计算–传输重叠势在必行

假设我们通过 PCIe Gen4 x16（有效约 $\sim 25\text{ GB/s}$）同步换入一个 $20\text{ GiB}$ 的 *KV Cache*：
$$t_{\text{sync\_swap}} = \frac{20\text{ GiB}}{25\text{ GB/s}} \approx 859\text{ ms}$$
如果 GPU 的计算流在 `cudaMemcpy` 传输 *KV* 块期间阻塞 $859\text{ ms}$，*decode ITL* 将瞬间飙升 $30\times$！

更关键的是，观察***KV* 重载（Reloading）**与 ***KV* 重计算（Recomputation）**之间的**交叉临界点**：
* **每 *token* 重载时间**（Llama-3.1-70B FP8：$160\text{ KiB/token}$），经 PCIe Gen5 x16（$55\text{ GB/s}$）：
  $$t_{\text{reload/tok}} = \frac{160\text{ KiB}}{55\text{ GB/s}} \approx 2.9\ \mu\text{s/token} \implies 32\text{K tokens 耗时约 } \sim 95\text{ ms}$$
* **每 *token* 重计算时间**（H100 FP8 *Tensor Cores* 在 $1{,}200\text{ TFLOPS}$ 有效算力下）：
  $$t_{\text{recomp/tok}} \approx \frac{2 \times 70\times 10^9}{1.2\times 10^{15}} \approx 117\ \mu\text{s/token} \implies 32\text{K tokens 耗时约 } \sim 3{,}830\text{ ms}$$

对于 70B 模型，经 PCIe 卸载/重载比重新计算**快约 $\sim 40\times$**——**前提是**传输必须在后台**异步发生**，绝不阻塞活跃的计算流！（注：对于无 GQA 压缩的 1B–3B 极小稠密模型，重计算速度可接近 PCIe 重载速度；成本感知策略会权衡这一精确比值。）

---

## 2. Tier 1 $\leftrightarrow$ Tier 2：VRAM 与 *Pinned Host RAM* 机制

### 2.1 为何 *Pageable* 主机内存会扼杀异步重叠（`malloc` vs. `cudaHostAlloc`）

标准的主机内存分配（`malloc` / `new` / 普通 PyTorch CPU 张量如 `torch.empty(...)`）位于**可分页虚拟内存（*pageable virtual memory*）**中。Linux 内核随时可能将它们换出到磁盘 *swap* 或迁移其物理 RAM 页帧，且它们的物理 RAM 页是分散的。

如果你调用 `cudaMemcpyAsync(dst_gpu, src_pageable_cpu, ..., stream)`（或在未设 `pin_memory=True` 时调用 `cpu_tensor.to('cuda', non_blocking=True)`）：
1. GPU 的**拷贝引擎（CE）DMA 控制器**无法安全地直接读写可分页虚拟地址，因为物理页可能在 DMA 进行到一半时被内核移走。
2. 因此，CUDA 驱动会悄悄**阻塞 CPU 线程**，分配一个临时的 ***pinned* 中转缓冲区**，执行一次 CPU `memcpy` 将数据拷入中转区，再从该中转区发起 DMA 到 GPU，然后才返回——既毁掉了 PCIe *throughput*（多出一次 CPU 内存拷贝），又破坏了流的异步性！

要在全 PCIe 线速下实现真正的零 CPU 拷贝、非阻塞 DMA（就像 PyTorch DataLoader 的 `pin_memory=True`），Tier 2 主机 *KV* 池**必须**分配为**锁页（*pinned*）内存**：
```cpp
// 分配 64 GiB 锁页主机 KV 池（锁定在物理 DRAM 中，可直接进行 DMA）
cudaHostAlloc(&host_kv_pool, 64ULL << 30, cudaHostAllocDefault);
// 或者注册已有的 mmap / 对齐缓冲区:
cudaHostRegister(ptr, size, cudaHostRegisterDefault);
```

> [!WARNING]
> **NUMA 与 PCIe 根复合体拓扑陷阱：** 在双路服务器（例如 2× AMD EPYC / Intel Xeon CPU）上，GPU 0–3 挂载在 NUMA Node 0 上，而 GPU 4–7 挂载在 NUMA Node 1 上。如果为 GPU 0 服务的主机 Tier 2 *pinned KV* 池被分配在了 NUMA Node 1 上，每一次 DMA 传输都要横穿跨路 UPI / Infinity Fabric 链路——导致带宽腰斩且延迟增加。务必将 *pinned* 池的分配（`numa_alloc_onnode` / `mbind` + `cudaHostRegister`）绑定到**与该 GPU 的 PCIe 根复合体完全匹配的 NUMA 节点**（通过 `nvidia-smi topo -m` 查看）。

### 2.2 双流执行与 `cudaEvent` 同步

GPU 硬件内部拥有**相互独立的执行引擎**：
* **SM 计算引擎：** 执行 GEMM、RoPE、Softmax、Attention。
* **拷贝引擎（CE —— A100/H100 上通常包含 1 个 H2D 与 1 个 D2H DMA 引擎）：** 以全双工（同时执行 Host-to-Device 与 Device-to-Host！）独立完成 PCIe 传输，完全不消耗 SM *warp*。

为了将 *KV* 溢出（D2H）和预取（H2D）与活跃的 *forward pass* 重叠，引擎会创建**专用的非阻塞 CUDA 流**（`cudaStreamNonBlocking`，类似于 PyTorch 中独立于默认流运行的 `torch.cuda.Stream()` 队列）：
* `compute_stream`：运行 *Transformer* 第 $0 \dots L-1$ 层与采样。
* `d2h_stream`（溢出流 / Spill stream）：将非活跃/可淘汰的 VRAM 块拷贝 $\to$ Pinned Host RAM。
* `h2d_stream`（预取流 / Prefetch stream）：将预测/调度的 Host RAM 块拷贝 $\to$ VRAM。

#### 精确同步规则（`cudaEvent_t`）

绝不要在热路径上使用 `cudaDeviceSynchronize()` 或 `cudaStreamSynchronize()`（C++ 中等价于 `torch.cuda.synchronize()`）——这会卡死宿主 Python/C++ 调度器并排空 GPU 流水线。相反，应当利用 **`cudaEventRecord`** 与 **`cudaStreamWaitEvent`**（就像 PyTorch 中的 `event.record(stream)` 与 `other_stream.wait_event(event)`）在 GPU 侧建立细粒度的依赖边：

1. **溢出安全（RAW 冒险——拷贝未完成前绝不覆写）：**
   * 假设块 `B_phys` 刚在 `compute_stream` 上完成写入。在 `compute_stream` 上记录 `ev_compute_done`。
   * `d2h_stream` 执行 `cudaStreamWaitEvent(d2h_stream, ev_compute_done, 0)`，随后发起 `cudaMemcpyAsync(host_dst, vram_src, block_bytes, cudaMemcpyDeviceToHost, d2h_stream)`，再记录 `ev_spill_done`。
   * **关键不变量：** VRAM 分配器在 `cudaEventQuery(ev_spill_done) == cudaSuccess` 之前，**绝不能将 `B_phys` 重新分配给其他请求**！否则新的 *prefill* 会在 DMA 中途覆写 `B_phys`，损坏正在溢出的块。
2. **预取就绪（加载未完成前绝不读取）：**
   * `h2d_stream` 发起 `cudaMemcpyAsync(vram_dst, host_src, block_bytes, cudaMemcpyHostToDevice, h2d_stream)` 并记录 `ev_prefetch_done`。
   * 在启动注意力计算前（无论是整请求级还是**逐层级**），`compute_stream` 调用 `cudaStreamWaitEvent(compute_stream, ev_prefetch_done, 0)`。

### 2.3 传输粒度：连续布局 vs. 分散-聚集开销

单个 *PagedAttention* 块在 1 层上的大小（例如 $B=16$ *tokens*，$H_{\text{kv}}=8$，$d_{\text{head}}=128$，FP8，K+V）为：
$$16 \times 8 \times 128 \times 2 \times 1\text{ B} = 32\text{ KiB}$$
若跨越 $80$ 层为每块单独发起 $80$ 次 $32\text{ KiB}$ 的 `cudaMemcpyAsync` 调用，会产生巨大的 **CUDA 驱动启动 + PCIe TLP 包头开销**（每次调用约 $\sim 5\text{–}10\ \mu\text{s} \implies$ 每块高达 $400\text{–}800\ \mu\text{s}$ 的 CPU 开销，PCIe 带宽利用率不足 $10\%$！）。

生产级 *offload* 引擎（如 **LMCache**、**Mooncake**、**vLLM CPU Offload / KVCache-Connector**）通过两种技术消除微小传输：
1. **批处理 / `cudaMemcpyBatchAsync` / 分散-聚集拷贝 *Kernel*：** 先通过极快的 HBM-to-HBM GPU 聚集 *kernel*（$3.35\text{ TB/s}$，仅耗时数微秒）把 GPU 上不连续的分页块打包进一个连续的 **VRAM 中转缓冲区（*staging buffer*）**，然后跨 PCIe 执行**单次数兆字节的 `cudaMemcpyAsync`**！
2. **层主序块分组（Layer-Major Block Grouping）：** 在 *offloading* 时，将跨全部 $L$ 层的 $B$ 个 *token* 的逻辑块连续存储在一起（例如 $80 \times 32\text{ KiB} = 2.56\text{ MiB}$ 作为一个传输块），以 $>90\%$ 的效率打满 PCIe Gen5 x16。

---

## 3. Tier 2 $\leftrightarrow$ Tier 3 与 Tier 1 $\leftrightarrow$ Tier 3：NVMe SSD 存储机制

当 *Pinned Host RAM* 填满——或者需要跨服务器重启持久化长期的多天会话/语料库 *KV Cache* 时——*KV* 块会进一步下沉至 **NVMe SSD**。传统的带缓冲 POSIX `read()` / `write()` 对 LLM *KV Cache* 来说慢得灾难性，因为它必须穿过操作系统的 **Page Cache**（双倍占用 RAM、触发内核锁并引发 CPU `memcpy` 停顿）。推理引擎改用三条零 Page Cache 的 I/O 路径：

### 3.1 POSIX `O_DIRECT` + 对齐缓冲区
* 使用 `O_DIRECT` 打开 NVMe 块设备或文件可彻底绕过 Linux OS Page Cache，允许 NVMe 控制器与用户态内存之间直接进行 DMA。
* **对齐约束：** 缓冲区指针、文件偏移量与传输长度必须对齐到 SSD 物理块大小（通常为 $512\text{ B}$ 或 $4\text{ KiB}$）。由于 *KV* 块大小均为 2 的幂（$32\text{ KiB}$–$4\text{ MiB}$），对齐天然得到满足。

### 3.2 Linux `io_uring`（异步环形缓冲区无系统调用 I/O）
标准的 `pread`/`pwrite` 每个分块都需要 1 次阻塞式系统调用。**`io_uring`** 在用户空间与 Linux 内核之间建立了两个无锁环形缓冲区：
* **提交队列（SQ）：** *KV offload* 工作线程只需通过单次 `io_uring_enter()` 系统调用即可推入数百个 `IORING_OP_READ` / `IORING_OP_WRITE` SQE（配合 `O_DIRECT` + `IORING_REGISTER_BUFFERS` 固定预锁页缓冲区！）——开启 `IORING_SETUP_SQPOLL` 时甚至可以做到零系统调用。
* **完成队列（CQ）：** 工作线程异步轮询已完成的 NVMe DMA 操作。
* **重要意义：** 单个 CPU 核心驱动 `io_uring` 即可在低于 $15\%$ CPU 利用率下打满 $4$–$8\times$ NVMe Gen5 硬盘（$>50\text{ GB/s}$），使 Tier 2 $\leftrightarrow$ Tier 3 的溢出与 Python/C++ 推理调度器彻底解耦。

### 3.3 NVIDIA GPUDirect Storage（GDS / `cuFile`）—— NVMe $\leftrightarrow$ VRAM 直传
通常情况下，把 *KV* 块从 NVMe SSD 搬运到 GPU VRAM 需要经过 CPU 中转缓冲区进行**两次 PCIe 穿越**：
$$\text{NVMe} \xrightarrow{\text{PCIe DMA}} \text{Host RAM 中转缓冲区} \xrightarrow{\text{PCIe DMA}} \text{GPU VRAM}$$
通过 `libcufile`（`cuFileRead` / `cuFileWrite` / `cuFileReadAsync`）使用的 **GPUDirect Storage（GDS）**配置 NVMe 控制器的 DMA 引擎，使其直接瞄准 **GPU BAR1 P2P 内存地址**，从而彻底免除 Host DRAM 与 CPU 的参与：
$$\text{NVMe} \xrightarrow{\text{直连 P2P PCIe DMA (或 PCIe 交换机)}} \text{GPU VRAM}$$

* **GDS 的黄金场景：** 在具备直连 NVMe 硬盘与同一根复合体下 GPU 的 PCIe 交换机的 DGX/HGX 系统上，GDS 将主机内存带宽压力减半，并将重载延迟降低 $30\text{–}50\%$。
* **主机中转 `io_uring` + *Pinned RAM* 胜出的场景：** 如果该 *KV* 块还将在 Tier 2 RAM 中跨多个请求共享，或者主板拓扑缺少直连 P2P PCIe 交换机路径（无论如何都得经过 CPU 根复合体，而 P2P 在该路径上还可能遭受 ACS/IOMMU 性能惩罚），那么通过 `io_uring` + `cudaMemcpyAsync` 经由 *pinned* Tier 2 RAM 缓存中转通常能打平甚至超越 GDS，同时免费送你一层 Tier 2 命中缓存！

---

## 4. 预取与重叠策略：隐藏 PCIe 开销

为了避免用户在交互式生成期间等待 PCIe/NVMe 重载延迟，引擎采用**两级预测性预取**：

1. **请求级轮次预取（入队 / 会话唤醒前瞻）：**
   当带有 `session_id` 或匹配驻留在 Tier 2 RAM / Tier 3 NVMe 中的前缀哈希的 HTTP 请求到达（或进入 API 网关 / 调度器等待队列）时，调度器会在该请求仍处于 *tokenization* 或在当前 *batch* 后方排队期间，**立即向 `h2d_stream` 入队 H2D 预取**！等到 $20$–$100\text{ ms}$ 后该请求真正进入活跃 *batch* 时，其 *KV* 前缀早已驻留在 VRAM 中。
2. **逐层流水线预取（步内流式传输）：**
   对于无法一次性全部装入 VRAM 的超长上下文（$128\text{K}$+），第 $l$ 层的计算耗时为 $t_{\text{layer}}$，在此期间 H2D 拷贝将第 $l+1$ 层的 *KV* 块加载到**双缓冲（*ping-pong*）VRAM 中转槽位**：
   * 当 `compute_stream` 在第 $l$ 层（缓冲区 A）上运行注意力时，`h2d_stream` 将第 $l+1$ 层的 *KV* 传输至缓冲区 B。
   * `compute_stream` 等待 `ev_layer_l_plus_1`，切换缓冲区，然后零停顿继续推进！

---

## 5. 架构与执行图解

### 5.1 三级 *Offloading* 架构图

```mermaid
flowchart LR
    subgraph GPU["Tier 1: GPU HBM3 (3.35 - 8 TB/s, 80 - 192 GB)"]
        ActiveKV["活跃 Paged KV 池 (VRAM)"]
        StagingGPU["连续聚集/散布缓冲区"]
        CE["拷贝引擎 (H2D / D2H DMA)"]
        SM["SM 计算引擎 (compute_stream)"]
        ActiveKV <-->|"HBM 带宽"| StagingGPU
        StagingGPU <--> CE
        ActiveKV <--> SM
    end

    subgraph Host["Tier 2: Pinned Host DDR5 RAM (PCIe Gen4/5: 25 - 58 GB/s)"]
        PinnedPool["锁页主机 KV 池 (cudaHostAlloc, NUMA 本地)"]
        RingBuf["io_uring 固定 I/O 缓冲区"]
        PinnedPool <--> RingBuf
    end

    subgraph Storage["Tier 3: 企业级 NVMe SSD 阵列 (7 - 50 GB/s)"]
        NVMe["NVMe 命名空间 (O_DIRECT / cuFile)"]
    end

    CE <-->|"cudaMemcpyAsync (d2h_stream / h2d_stream + cudaEvent)"| PinnedPool
    RingBuf <-->|"Linux io_uring + O_DIRECT (零 Page Cache)"| NVMe
    GPU <-->|"GPUDirect Storage (cuFileReadAsync P2P DMA)"| NVMe
```

### 5.2 异步双流溢出与预取重叠 *Decode* 时序图

```mermaid
sequenceDiagram
    participant Sched as "引擎调度器"
    participant Comp as "GPU compute_stream (Decode)"
    participant D2H as "GPU d2h_stream (Spill)"
    participant H2D as "GPU h2d_stream (Prefetch)"
    participant Host as "Pinned Host RAM / NVMe"

    Note over Sched,Host: 迭代 t: 活跃 Decode 与 Spill + 下一轮 Prefetch 并发运行
    Sched->>Comp: 启动活跃 Batch 的 Decode Step t (B=64)
    Sched->>D2H: 溢出空闲会话 X 的块 (VRAM -> Host)
    D2H->>Comp: cudaStreamWaitEvent(ev_X_last_write_done)
    D2H->>Host: cudaMemcpyAsync(D2H, 会话 X 块)
    D2H->>D2H: cudaEventRecord(ev_spill_X_done)

    Note over Sched,H2D: 会话 Y 迎来新一轮 (块驻留在 Host RAM 中)
    Sched->>H2D: 在 Step t 执行期间启动会话 Y 的 Prefetch
    H2D->>Host: cudaMemcpyAsync(H2D, 会话 Y -> 空闲 VRAM 槽位)
    H2D->>H2D: cudaEventRecord(ev_prefetch_Y_done)

    Comp-->>Sched: Step t 完成 (~30ms) - 来自 Spill 与 Prefetch 的停顿为零!
    D2H-->>Sched: cudaEventQuery(ev_spill_X_done) == Success -> 标记会话 X 的 VRAM 块为可淘汰/空闲

    Note over Sched,Comp: 迭代 t+1: 会话 Y 加入活跃 Batch
    Sched->>Comp: cudaStreamWaitEvent(comp, ev_prefetch_Y_done)
    Sched->>Comp: 启动混合 Batch (B=64 Decode + 会话 Y 增量 Prefill)
```

---

## 导航

* [← 上一篇：*KV Cache* 量化](./03-state-compression-kv-quantization.md)
* [关卡 5 概览](./README.md)
* [下一篇：管理策略与 *Eviction* →](./05-management-policies-eviction.md)
