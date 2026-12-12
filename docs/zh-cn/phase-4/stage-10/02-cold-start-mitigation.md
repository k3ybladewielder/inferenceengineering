# 02. *Cold Start* 缓解

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：基于推理指标的 *Autoscaling*](./01-inference-metric-driven-autoscaling.md) | **主题 02 / 05** | [下一篇：*Spot* 编排与高可用韧性 →](./03-spot-orchestration-and-resilience.md)

---

当流量激增时，自动扩缩器会创建新的 AI 服务器容器，但这些服务器在完成软件环境、数 GB 级模型文件以及 GPU 优化的加载之前，无法处理任何用户请求。这一启动延迟被称为 ***cold start***，默认情况下可能耗时 3 到 8 分钟，对实时应用来说实在太慢；本章讲解如何将 *cold start* 压缩至 10–25 秒。

## 核心概念与基础术语

下文按依赖顺序定义了本文中引用的每一个技术术语、硬件机制与软件工具：

### A. *Cold Start*、硬件与 GPU 运行时基础
* ***Cold Start* / *Time-to-Ready*：** 从请求新建一个推理 *Pod* 到其通过 `/health/ready` 检查并能服务第一个 *token* 的总耗时。
* ***BF16*（*Brain Float 16*）：** 一种 16 位（2 字节）浮点数格式，因保留了较宽的数值范围而广泛用于 LLM 权重。一个 70B 参数的模型在 *BF16* 下大约占用 140 GB。
* ***VM*（虚拟机）、*BIOS* 与 *PCIe BAR1*：** 云服务器实例（***VM***）、其底层启动固件（***BIOS***），以及 ***PCIe BAR1*（*Base Address Register 1*）**——CPU 与其他 *PCIe* 设备借以寻址 GPU *VRAM* 的内存映射地址窗口。
* ***NVMe*（*Non-Volatile Memory Express*）与 *RAID-0*（`mdadm`）：** 直接通过 *PCIe* 连接的高速 SSD 存储。***RAID-0***（通过 Linux `mdadm` 配置）将数据并行条带化分布在多块 *NVMe* 硬盘上，使读取速度叠加（例如 8 块盘可提供 >40 GB/s）。
* ***NIC*（*Network Interface Card*）：** 将服务器接入网络的硬件网卡（在 GPU 节点上通常为 100–400 Gbps）。
* ***DaemonSet* 与 `nvidia-device-plugin`：** Kubernetes ***DaemonSet*** 会自动在每个集群节点上运行一个 *Pod* 副本。**`nvidia-device-plugin`** *DaemonSet* 负责发现物理 GPU 并向 `kubelet` 注册为可分配的 `nvidia.com/gpu` 资源。
* ***CUDA Runtime*（`cuInit()`、`cudaMalloc`、`cudaMemcpyAsync`）、*cuDNN* 与 *NCCL*：** 底层 NVIDIA 库：`cuInit()` 初始化 GPU 驱动，`cudaMalloc` 分配 GPU *VRAM*，`cudaMemcpyAsync` 异步拷贝数据，***cuDNN*** 加速神经网络原语，而 ***NCCL*** 协调多 GPU 通信（例如通过 ***NVLink*** 进行 ***all-gather*** 握手），用于跨 GPU 的 ***Tensor Parallel*（*TP*）**切分。

### B. 容器镜像、延迟拉取与 Linux 文件系统
* ***OCI* 容器镜像（`.tar.gz`）、`containerd`、`runc` 与 `execve()`：** 标准容器镜像（***OCI***）将文件打包为 **gzip 压缩的 tarball（`.tar.gz`）**。`containerd` 负责拉取并解包，`runc` 启动容器，而 `execve()` 则是启动 Python 进程的 Linux 系统调用。
* ***Gzip* / *Zlib* / *LZ77* 滑动窗口与 HTTP `Range` 请求：** 标准 `gzip`/`zlib` 压缩从第 0 字节到末尾使用连续的 ***LZ77* 滑动字典**，迫使程序在读取任何靠后字节前必须从头顺序解压。**HTTP `Range` 请求**允许仅下载远程文件的特定字节片段，而无需下载整个文件。
* ***SHA-256* 摘要与 *Cosign* / *Notary*：** 唯一标识容器层的加密哈希（***SHA-256***），供签名工具（***Cosign***、***Notary***）验证镜像真实性。
* **`dlopen()`、`site-packages`、`stat` 系统调用与 *IOPS*：** `dlopen()` 将已编译的 C/CUDA 共享库（如 `libtorch_cuda.so` 等 `.so` 文件）加载进 Python；`site-packages` 存放 Python 库；`stat` 系统调用检查文件元数据；***IOPS*** 衡量磁盘每秒输入/输出操作次数。
* ***FUSE*、`overlayfs`、*VFS* 与缺页中断（*Page Fault*）：** ***VFS*** 是 Linux 内核的虚拟文件系统层。***FUSE*（*Filesystem in Userspace*）**将文件读取（`/dev/fuse`）路由到用户态守护进程而非内核代码。**`overlayfs`** 将只读镜像层堆叠在可写容器层之下。当程序访问尚未加载到 RAM 中的内存/文件页时就会触发 ***page fault***，促使操作系统前去抓取该页。
* ***eStargz*（`stargz-snapshotter`、`stargzify`、`ctr-remote image optimize`）：** 扩展可寻址 Tar.gz——在构建时重建容器层，使每个文件或 4 MB 分块成为独立的 gzip 流，并在末尾附带 **TOC（*Table of Contents*）JSON 索引**，从而通过 *FUSE* 实现基于 HTTP `Range` 的延迟拉取（代价是会改变该镜像层的 *SHA-256* 摘要）。
* ***AWS SOCI*（`soci-snapshotter`、*OCI Referrers*、`inflate()`）：** *Seekable OCI*——创建一个外部 ***SOCI Index***（作为 *OCI Referrers* 制品存储），每隔 1–4 MB 记录一次 ***zlib checkpoints***，使 `inflate()` 能在不修改原始 `.tar.gz`、不破坏 *SHA-256* 签名的情况下从流中间恢复解压。
* ***Nydus*（*RAFS v6*）、*OverlayBD*、*EROFS*、`fscache` / `cachefilesd` 与 *SquashFS*（`.sqsh`）：** 先进镜像格式（***Nydus***、***OverlayBD***）与 Linux 内核只读文件系统（***EROFS***、***SquashFS***）。配合内核缓存（`fscache`/`cachefilesd`），*EROFS* 与 *SquashFS* 能够以原生内核速度提供镜像块读取，实现**零 *FUSE* 用户态上下文切换**。

### C. 宿主机内存、模型权重流式加载与 *GPUDirect Storage*
* **`.safetensors`、`torch.load`、`pickle` 与 `mmap`：** `.safetensors` 是一种快速、安全的张量文件格式，带有映射张量字节偏移量的 JSON 文件头；`torch.load` 依赖较慢的 Python `pickle` 序列化；`mmap` 将磁盘文件直接映射到进程的虚拟地址空间中。
* ***POSIX* 文件系统、*BIO* 缓冲区、*OS Page Cache*、`kswapd` 与 *cgroup OOM-Kill*：** 标准 Linux 文件 I/O 会将数据拷贝经过内核块（***BIO***）缓冲区与 ***OS Page Cache***（Linux 用于缓存磁盘文件的 RAM）。如果一个 140 GB 模型填满宿主机 RAM，内核的 **`kswapd`** 守护进程会陷入疯狂回收页面的震荡，或者 Linux ***cgroup OOM-Kill*** 会直接终结该 *Pod*，因为 `ContainerMemoryUsage` 会将 *Page Cache* 计入容器内存用量。
* **临时存储（*Ephemeral Storage*）、`hostPath` 与 *LRU* 缓存：** **临时存储**是 *Pod* 消亡即被擦除的临时本地磁盘空间。**`hostPath`** 卷可将持久化的节点目录（例如由 **LRU —— 最近最少使用**淘汰策略管理的本地 *NVMe* 缓存）直接挂载到 *Pod* 中。
* ***Pinned Host Memory*（`cudaHostAlloc`）、*DMA*、*H2D* 与 `O_DIRECT`：** ***Pinned memory***（锁页内存）是操作系统不能换出到磁盘的 CPU RAM，它是执行 ***DMA*（*Direct Memory Access*）**——即无需 CPU 拷贝直接将数据从 RAM/设备传输至 GPU *VRAM*（***H2D***，*Host-to-Device*）——的先决条件。**`O_DIRECT`** 是一种完全绕过 *OS Page Cache* 的文件打开标志。
* ***GPUDirect Storage*（*GDS* / `cuFile`、`nvidia-fs`、`libcufile`）：** 一条从 *NVMe* 存储直达 GPU *VRAM*、完全绕过 CPU 与宿主机 RAM 的直接 *DMA* 通路，由 `nvidia-fs` 内核驱动与 `cuFileRead()` / `cuFileBufRegister()` 启用。它同样支持通过 ***NVMe-oF/RDMA***（*NVMe over Fabrics*）工作。
  * ***PRP/SGL* 与 *TLP*：** *NVMe* 分散-聚集内存列表（***PRP/SGL***）以及在总线上承载数据的 *PCIe* **事务层数据包（*TLPs*）**。
  * ***PCIe Switch*、*Root Complex*、*ACS* 与 *IOMMU*（`iommu=pt`）：** ***PCIe switch*** 在主板上本地互联 GPU 与 *NVMe* 硬盘；***Root Complex*** 是 CPU 的 *PCIe* 桥接器。***ACS*（*Access Control Services*）**会迫使点对点流量绕行 *Root Complex*；禁用 *ACS* 并将 ***IOMMU***（I/O 内存管理单元）设为直通模式（`iommu=pt`），可使 *NVMe* 到 GPU 的 *DMA* 保持本地交换机的全速带宽。
* **对象存储（*S3* / *GCS* / *MinIO*）、*AWS CRT*、*Run:ai Model Streamer* 与 *CoreWeave Tensorizer*：** 云端对象存储（***S3*/*GCS*/*MinIO***）。***Run:ai Model Streamer*** 使用多线程 ***AWS CRT*** C++ *workers* 将 *S3* 字节范围流式拉取至一个极小的固定锁页内存环形缓冲区，并直接送入 GPU *VRAM*。***CoreWeave Tensorizer*** 则将权重预先转换为对齐的 **`.tensors`** 二进制格式，直接流式写入 GPU 缓冲区（可选配合 ***LZ4/Zstd*** 压缩并通过 **`nvCOMP`** 在 GPU 上解压）。

### D. 预热缓存与备用池
* ***JIT* 编译、*Triton*、`torch.compile` / `torch_inductor`、*PTX*、`sm_90` 与 TensorRT-LLM `.engine`：** ***JIT*（即时）**编译器（`Triton`、`torch.compile`/`torch_inductor`）会在首次运行时将 Python/计算图代码翻译为针对目标 GPU 架构（例如 H100 为 `sm_90`）的 NVIDIA ***PTX*** GPU 汇编。**TensorRT-LLM `.engine`** 文件则是提前编译好的计划文件。限制 **`--cuda-graph-sizes`** 可控制启动时捕获多少种 *batch size* 的 *CUDA Graph*。
* **气球 / 占位 *Pods*（*Balloon / Pause Pods*，`PriorityClass`、`/pause`）：** 超低优先级的占位 *Pod*，用于在已预热并缓存好权重的节点上占住空闲 GPU（`0%` 计算）；当真正的高优先级推理 *Pod* 到达时，`kube-scheduler` 会在 <1 秒内驱逐该气球 *Pod*。
* **`cuda-checkpoint`、*CRIU* 与 vLLM `sleep(level=1/2)`：** 用于挂起或快照活跃 GPU 推理进程的工具——将 *CUDA* 状态/权重卸载到宿主机 RAM 或释放 *VRAM*——并在 2–4 秒内恢复运行，而无需重新初始化 Python 或 *CUDA*。

---

## 1. 拆解 LLM *Pod* 的 *Cold-Start* 时间线

如果一个新调度的 GPU 副本需要 5 分钟才能吐出第一个 *token*，那么 10 秒响应周期的 *autoscaling* 策略就形同虚设。与无状态 Go/Rust 二进制服务（50 MB 容器、< 500 ms 启动）不同，LLM 推理 *Pod* 携带了两个庞大制品——**10–25 GB 的 *CUDA*/PyTorch 容器镜像**与 **15–400 GB 的模型权重**——外加有状态的 GPU 运行时编译。

对于运行在 2× H100 *PCIe*/*SXM* 节点上、未经优化的 **Llama-3.1-70B-Instruct（*BF16*，约 140 GB 权重）**，其顺序 *cold-start* 拆解如下：

| 阶段 | 执行的操作 | 未优化耗时 | 主要瓶颈 |
| :--- | :--- | :--- | :--- |
| **1. 节点供应** | 云 *VM* API 启动、*PCIe* GPU 枚举、Linux 启动、`nvidia-device-plugin` 与 `kubelet` 注册 | **45 – 120 s** | 云控制面、*BIOS*/*PCIe BAR* 映射、*DaemonSet* 启动 |
| **2. 容器镜像拉取** | 拉取 15–20 GB *OCI* `.tar.gz` 镜像层（`cuda`、`cudnn`、`nccl`、`torch`、`vllm`）+ 单线程 gzip 解压与磁盘解包 | **40 – 120 s** | 顺序 gzip 格式迫使在 `execve()` 前完整下载；磁盘 *IOPS* |
| **3. Python / *CUDA* 初始化** | Python 解释器启动、`dlopen()` 加载 `libtorch_cuda.so` / `libcudnn.so`（数千个符号）、`cuInit()`、*NCCL* 环/*NVLink* 引导 | **5 – 15 s** | `site-packages` 上的元数据/`stat` 系统调用、*NCCL* *all-gather* 握手 |
| **4. 模型权重下载** | 从 *S3* / Hugging Face Hub 下载 140 GB `.safetensors` 文件到 *Pod* 临时存储 / *Page Cache* | **70 – 140 s** | 单/低并发 HTTP 流、NAT 网关 / *S3* 限流、磁盘写放大 |
| **5. CPU 到 GPU 加载** | 打开 `safetensors` -> 读取 *OS Page Cache* -> CPU RAM 张量分片切片 -> 锁页内存拷贝 -> *PCIe H2D DMA*（`cudaMemcpy`） | **15 – 45 s** | *Page Cache* 震荡（140 GB 权重可能直接 *OOM* 掉一台 128 GB 宿主机！）、冗余内存拷贝、*PCIe H2D* 争用 |
| **6. 预热与图捕获** | 分配 *PagedAttention KV* 内存池、*Triton* / `torch.compile` *JIT kernel* 编译、跨 *batch sizes* `[1..512]` 捕获 *CUDA Graphs* | **15 – 45 s** | *JIT* 编译器 CPU 延迟 + 同步 *CUDA Graph* 重放校验 |
| **总 *Cold Start*** | **端到端 *Time-to-Ready*** | **190 – 485 s (3.2 – 8.1 分钟)** | **纯顺序 I/O + 冗余拷贝** |

为了让 *KEDA autoscaling* 与 *Spot* 恢复在实时 *SLO* 下切实可行，必须同时向每一个阶段开刀，将 *cold start* 从 **~300 秒压缩至 10–25 秒**。

---

## 2. 优化容器镜像：延迟拉取与只读文件系统

在常规的 PyTorch *notebook* 中，`import torch` 和 `AutoModelForCausalLM.from_pretrained(...)` 看起来只是简单的函数调用；但在一台刚供应出来的 Kubernetes GPU 节点内部，每一个容器层和每一 GB 模型权重都必须真实地穿过网络、磁盘和 *PCIe* 总线，之后才能服务出第一个 *token*。

### 2.1 标准 *OCI* `.tar.gz` 镜像为何阻塞容器启动

标准 *OCI* 容器镜像将文件系统层存储为 **gzip 压缩的 tarball（`.tar.gz`）**。由于标准 `gzip` 在整个字节流上使用连续的 *LZ77* 滑动压缩窗口，**随机访问是不可能的**：为了读取字节偏移量 `5,000,000,000` 处的数据（例如 `vllm/_C.abi3.so`），`containerd` 必须从偏移量 `0` 开始下载并顺序解压之前的所有字节。

然而对一个典型的 16 GB vLLM 容器（`nvidia/cuda:12.4-devel` + PyTorch + vLLM）进行的实证剖析显示，**在容器启动和 *serving* 期间实际被读取的文件仅约 1.5 至 2.5 GB（~10–15%）**（其余都是静态头文件、`.a` 静态库、未使用的 *CUDA* 示例、文档与本地化文件）。为了用 2 GB 而下载并解包 16 GB，白白浪费了 85% 的网络与磁盘时间。

### 2.2 *eStargz*（*Extended Seekable Tar.gz*）

***eStargz***（由 `containerd` `stargz-snapshotter` 使用）在构建期重构镜像层 tarball：
1. 每个文件（或大文件内部的分块，通常为 **4 MB 分块**）都被压缩为一个首尾拼接的**独立 gzip 流**（同时保持与标准 `gunzip` 和传统 *OCI* 运行时 100% 向后兼容！）。
2. 在末尾追加一个 **TOC（*Table of Contents*）JSON 索引**作为最后条目，将每个文件路径和分块偏移量映射到其在压缩 blob 中的精确字节范围。
3. 在 *Pod* 启动时，`stargz-snapshotter` *仅*通过一次 HTTP `Range` 请求下载微小的 *TOC* 尾部，通过 *FUSE* 挂载该层（*FUSE* 之上的 `overlayfs`），并立即调用 `runc` / `execve()`。
4. 每当 Python `import torch` 对 `.so` 文件发起 `open()`/`read()` 时，*FUSE* 拦截该缺页中断，通过 HTTP `Range` 拉取对应的精确 4 MB 分块，在内存中解压，并可选择性地利用预先记录的工作负载访问轨迹执行后台预取（`ctr-remote image optimize`）。

**权衡：** *eStargz* 需要重新构建/转换镜像（`stargzify`），这会改变 *OCI* 层的 *SHA-256* 摘要并破坏原有签名链，除非重新签名。

### 2.3 *AWS SOCI*（*Seekable OCI*）

***SOCI*** 通过**将寻址索引与容器镜像解耦**解决了 *eStargz* 修改摘要的问题：
1. 原始 `.tar.gz` 镜像保持完全原封不动（保留原始 *SHA-256* 摘要与 *Cosign*/*Notary* 签名）。
2. 独立构建器（`soci create`）扫描 `.tar.gz` 层并生成一个 ***SOCI Index*（*OCI Referrers* 制品）**，其中按固定跨度间隔（例如每 1–4 MB）记录 ***zlib checkpoints***。每个检查点保存了从流中间恢复 `inflate()` 所需的精确 32 KB *LZ77* 滑动字典状态，无需从第 0 字节读起。
3. `soci-snapshotter` 下载极小的 *SOCI* 索引（约数 MB），通过 *FUSE* 挂载远程层，并仅解码 `python3 -m vllm.entrypoints.openai.api_server` 实际触及的跨度。
* **实测效果：** 一个 15 GB PyTorch/vLLM 镜像的容器启动时间从 **60–110 秒**降至 **4–9 秒**。

### 2.4 *SquashFS*、*EROFS* 与 *Nydus*（消除 *FUSE* 开销）

基于 *FUSE* 的延迟拉取在未缓存的 4 KB 页读取上会引入一次用户态上下文切换（`内核 VFS -> /dev/fuse -> 用户态守护进程 -> 内核`）。对于需要 `dlopen()` 加载数百个 `.so` 文件的场景，这会增加细微的 CPU 抖动：
* ***Nydus*（*RAFS v6*） / *OverlayBD*：** 将镜像 blob 存储为分块、内容寻址的数据块（支持跨版本 `libtorch` 的跨镜像去重），并通过基于 `fscache` / `cachefilesd` 的 **Linux 内核 *EROFS***（增强只读文件系统，Linux 5.19+）挂载。一旦某个块被换入，读取即以**原生内核 *Page Cache* 速度执行，零 *FUSE* 上下文切换**。
* **节点启动时的 *SquashFS* 叠加层：** 将运行时环境预先打包为单个 `.sqsh` 文件并缓存在本地 *NVMe* 上，通过环回挂载（`mount -t squashfs`），可将运行时解压时间降至 **< 100 ms** 且零网络依赖。

---

## 3. 绕过宿主机 *Page Cache*：直达 *VRAM* 的并行流式加载

优化完容器镜像，房间里的大象依然存在：**加载 70–140 GB 的模型权重**。

### 3.1 传统的 4 次拷贝宿主机 *Page Cache* 瓶颈

当一个 *Pod* 在标准 *POSIX* 文件系统上运行 `huggingface-cli download` 或 `safetensors.safe_open()` 时：
1. **拷贝 1（网络/磁盘 -> 内核 Socket/BIO 缓冲区）：** 字节从 *NIC* 或 *NVMe* 进入内核空间。
2. **拷贝 2（内核 -> 用户态 -> 内核 *Page Cache*）：** `python` 将权重写入磁盘（`/tmp` 或 EBS），同时在 Linux ***OS Page Cache*** 中复制一份。在一台拥有 128 GB 宿主机 RAM 的节点上加载 140 GB 模型时，*Page Cache* 会填满 100% 的宿主机 RAM，触发激进的 `kswapd` 页面回收，甚至触发 ***cgroup OOM-Kills***（`ContainerMemoryUsage` 会将归属于该 *Pod cgroup* 的 *Page Cache* 计入其中，即使你的 Python 进程本身只持有一个很小引用！）。
3. **拷贝 3（*Page Cache* -> 锁页中转缓冲区）：** PyTorch `safetensors` 将张量读入 CPU 内存，切分 *Tensor Parallel*（*TP*）分片，并拷贝进 *CUDA* 锁页宿主机内存（`cudaHostAlloc`）。
4. **拷贝 4（锁页宿主机 RAM -> GPU *HBM*）：** *PCIe DMA* 引擎执行 `cudaMemcpyAsync` 写入 GPU *VRAM*。

这种顺序执行且污染宿主机 RAM 的流水线，即便在配备 100–400 Gbps *NIC* 与 Gen4/Gen5 *NVMe* 阵列的节点上，有效加载速度也被死死限制在 **0.5–2.0 GB/s**。

### 3.2 NVIDIA *GPUDirect Storage*（*GDS* / `cuFile`）

***GPUDirect Storage*（*GDS*）** 在 ***NVMe* 存储（本地 *PCIe* SSD 或 *NVMe-oF*/*RDMA* 存储）**与 **GPU *VRAM*** 之间建立一条直接 *DMA* 通路，彻底绕过 CPU 与宿主机 DRAM *Page Cache*。

**硬件与内核机制：**
* 需要 `nvidia-fs` Linux 内核模块与 `libcufile`（`cuFileRead()`）。
* 目标 GPU 分配空间（`cudaMalloc`）通过 `cuFileBufRegister()` 注册，锁定其物理页并通过 GPU 的 *PCIe* ***BAR1* 孔径**（或点对点 *DMA* 地址）暴露出来。
* 当对以 `O_DIRECT` 打开的文件调用 `cuFileRead()` 时（要求 4 KB 对齐的文件偏移与传输大小）：
  1. *NVMe* 驱动直接用 GPU 的物理 *BAR1* 总线地址编程 *NVMe* 控制器的 ***PRP/SGL* 分散-聚集列表**。
  2. *NVMe* 硬盘通过 *PCIe switch*（点对点 P2P）或 CPU *PCIe Root Complex* 直接将 *TLP*（事务层数据包）推入 GPU *HBM*。
  3. **零宿主机 DRAM 消耗**，在 30 GB/s 加载期间 CPU 利用率维持在 5% 以下。
* **拓扑注意事项（*ACS* 与 *Root Complex*）：** 如果 *NVMe* 硬盘与 GPU 位于**同一颗 *PCIe switch*** 下（常见于配备 *PCIe switch* 的 8× H100 HGX 主板），且 *PCIe* ***ACS*（*Access Control Services*）**被禁用（通过 `setpci` 或 *BIOS* 设置），流量将严格留在本地 *PCIe switch* 内，以完整 **P2P Gen5 速率（每 x16 链路约 50–64 GB/s）**传输。如果被迫穿过启用了严格 *IOMMU* 的 CPU *Root Complex*，吞吐量可能下降 30–50%（建议设置 `iommu=pt`）。

### 3.3 *Run:ai Model Streamer* 与 *CoreWeave Tensorizer*

当权重存放在**对象存储（*S3* / *GCS* / *MinIO*）**而非本地 *NVMe* 时，*GDS* 无法直接通过 HTTP/TLS 与 *S3* 通信。***Run:ai Model Streamer*** 与 ***Tensorizer*** 通过从 *S3* 直接流式写入 GPU *VRAM*（零磁盘写入）解决了该问题：

#### *Run:ai Model Streamer*
* 使用高性能 C++ 编写，内置多线程 *AWS CRT* / *S3* Range-GET *workers*（例如每节点 16–64 条并行 HTTP 连接）。
* 分配一个**固定大小的 *CUDA* 锁页宿主机环形缓冲区**（例如总共仅 2 GB —— 绝非 140 GB！）或 *GDS* 中转缓冲区。
* 当 `.safetensors` 文件的 *S3* 字节范围乱序到达锁页环形槽位时，*worker* 线程一次性解析 safetensors JSON 头，实时抽取精确的 *TP* 分片张量切片，并在专用非阻塞 *CUDA* 拷贝流上入队 `cudaMemcpyAsync`，同时立即释放环形槽位供下一个 *S3* 分块使用。
* **效果：** 跑满 100–200 Gbps 云端 *NIC* 带宽（**持续 10–22 GB/s**），实现**零本地磁盘写入**与 **< 2 GB 宿主机 RAM 占用**。

#### *CoreWeave Tensorizer*
* 预先离线将 Hugging Face `.safetensors`/PyTorch *checkpoints* 转换为自定义的 **`.tensors` 扁平二进制格式**，与 GPU 内存页边界对齐，并将张量元数据（dtype、shape、字节偏移）保存在极紧凑的文件头中。
* **核心优势：** 无 Python `pickle`，无逐张量 JSON 解析开销，并支持**直接将字节流反序列化到预分配的 `torch.empty(..., device='cuda')` 缓冲区中**（或使用 *LZ4/Zstd* 压缩分块并通过 `nvCOMP` 直接在 GPU 上解压）。
* **吞吐量：** 从高吞吐 *S3*/*NVMe* 端点跑出 **25+ GB/s** —— 在**约 3 秒**内加载一个 70 GB *FP8* 模型。

| 加载机制 | 是否需要写入磁盘？ | 宿主机 *Page Cache* 影响 | 实际最高吞吐量（100GbE / Gen4 NVMe） | 70 GB 模型加载时间 |
| :--- | :--- | :--- | :--- | :--- |
| **朴素 HF 下载 + `torch.load`** | 是（70+ GB） | 严重（70–140 GB RAM） | ~0.8 – 1.5 GB/s | **45 – 90 s** |
| **本地 `safetensors` `mmap`** | 是（预下载） | 高（缺页常驻 RAM） | ~3 – 6 GB/s（受限于 H2D） | **12 – 23 s** |
| ***Run:ai Model Streamer*（S3 -> GPU）** | **否** | **零**（~2 GB 固定锁页环） | **10 – 20 GB/s**（受限于 NIC） | **3.5 – 7 s** |
| ***Tensorizer*（NVMe/HTTP -> GPU）** | 可选 | **零**（直写缓冲区流） | **12 – 25 GB/s** | **2.8 – 6 s** |
| ***GPUDirect Storage*（`cuFile` + RAID-0 NVMe）** | 预缓存在 NVMe | **零**（DMA 绕过 CPU/RAM） | **25 – 50 GB/s** | **1.5 – 3 s** |

---

## 4. 本地 *NVMe DaemonSet* 缓存、*JIT* 缓存与备用池

### 4.1 本地临时 *NVMe DaemonSet* 缓存

高端 GPU 实例通常标配海量本地 *NVMe* 临时盘（例如 AWS `p5.48xlarge` 配备 **8 × 3.84 TB NVMe SSD**；通过 `mdadm` 组成 *RAID-0* 后，可提供 **30+ TB 容量与 > 40 GB/s 读取吞吐**）。每次 *Pod* 重启或扩容都从 *S3* 拉取 140 GB，会浪费 *S3* GET 费用、跨 *AZ*/NAT 带宽以及每次启动 10 秒以上的时间。

**架构设计：**
1. 在每个 GPU 节点上部署一个特权**节点级缓存 *DaemonSet***（`model-cache-sync`）。
2. 节点启动时，该 *DaemonSet* 将本地 *NVMe RAID-0* 阵列格式化并挂载至 `/mnt/nvme-models`，并维护一个 **LRU 内容寻址缓存**（基于 `sha256` 或 `model_id@revision`）。
3. 推理 *Pod* 通过 `hostPath`（`readOnly: true`）挂载 `/mnt/nvme-models`。
4. 当 *KEDA* 将新 *Pod* 调度到已有节点（或预热节点）时，权重已驻留在本地 *NVMe* 中，可通过 `cuFile`/*GDS* 或 `O_DIRECT` 在 **1.5–4 秒**内流式加载入 *VRAM*。若发生缓存未命中，*Pod* 通过 *Run:ai Model Streamer* 从 *S3* 流式加载，同时可选地异步回写至 *NVMe* 供后续 *Pod* 使用。

### 4.2 消除预热与 *JIT* 停顿（*CUDA Graphs* + *Triton* 缓存）

即便权重已进入 *VRAM*，未缓存的引擎预热仍会额外增加 **15–45 秒**：
* ***Triton* / `torch.compile` 缓存持久化：** 将 `~/.triton/cache` 与 `/root/.cache/torch_inductor`（以 GPU 架构如 H100 的 `sm_90` 及 *CUDA*/*Triton* 版本为键）挂载或烘培进容器镜像或 *NVMe* 缓存中，可消除首次推理时 10–30 秒的 *PTX* 编译耗时。
* **TensorRT-LLM 计划缓存：** 提前编译好的 `.engine` 文件已包含针对特定 *TP*/*PP* 拓扑与 GPU SKU 调优的融合 *kernels*——完全跳过 *JIT*。
* **限制 *CUDA Graph* 捕获数量：** 默认情况下，vLLM 会为约 35–50 个离散 *batch size*（`[1, 2, 4, 8, 16, ..., 512]`）捕获 *CUDA graphs*，耗时 10–20 秒并占用约 1–2 GB *VRAM*。将 `--cuda-graph-sizes`（或 `compilation_config.cudagraph_capture_sizes`）限制为实际运行增量（例如 `[1, 2, 4, 8, 16, 32, 64, 128]`）可将捕获时间削减 >60%，且填充开销微乎其微。

### 4.3 预热备用池（气球 *Pods* 与内存检查点）

当哪怕 25 秒的节点供应延迟都无法接受时（例如在突发 10x 流量下仍要求严格的 500 ms *P99 TTFT SLA*）：

1. **Kubernetes 气球 / 占位 *Pods*（`PriorityClass` 抢占）：**
   * 运行超低优先级（`priorityClassName: gpu-standby-balloon`，优先级 `-10`）的占位 *Pod*，持有 `nvidia.com/gpu: 1`（运行 `/pause`，消耗 0% GPU 算力），同时配合 *NVMe DaemonSet* 让模型权重在磁盘上保持预热缓存。
   * 当流量激增且 *KEDA* 创建高优先级推理 *Pod*（`priority: 1000`）时，`kube-scheduler` 会**瞬间驱逐**气球 *Pod*（< 1 s），并将推理 *Pod* 绑定到一台**已启动、驱动就绪、*NVMe* 已预热的节点**上！与此同时，*Karpenter* 异步为被驱逐的气球 *Pod* 供应替补节点。
   * *成本权衡：* 你需要为备用 GPU 容量付费，因此气球池的规模通常严格控制在仅够吸收**一波扩容浪潮**（例如 1–2 个备用节点），而非覆盖峰值流量。

2. **GPU 内存休眠 / 检查点恢复（`cuda-checkpoint` + *CRIU*）：**
   * 新近引擎（vLLM `sleep(level=1/2)`）与 NVIDIA 的 `cuda-checkpoint` 工具允许挂起一个已完全初始化的推理 *Pod*——将 *CUDA* 驱动状态与权重从 *VRAM* 卸载到宿主机 DRAM（Level 1），或丢弃权重但保留 Python/*CUDA*/*NCCL*/*CUDA-Graphs* 存活（Level 2）——从而释放 GPU 给批处理/训练任务，随后在 **2–4 秒内恢复活体 GPU 进程**，无需重新初始化 Python/*CUDA*/*NCCL*。

---

## 5. *Cold-Start* 优化对比与流式加载时序

### 5.1 传统顺序 *Cold Start* vs. 优化流式 *Cold Start*

```mermaid
flowchart LR
    subgraph TRAD["传统 Cold Start (190 - 485s)"]
        T1["1. 云 VM 启动 + 驱动 (60s)"] --> T2["2. 拉取并解包 16GB 镜像 (80s)"]
        T2 --> T3["3. Python + CUDA 初始化 (10s)"]
        T3 --> T4["4. 从 S3 下载 140GB 到磁盘 (90s)"]
        T4 --> T5["5. Page Cache -> Pinned -> GPU (30s)"]
        T5 --> T6["6. JIT + CUDA Graph 捕获 (30s)"]
    end

    subgraph OPT["优化流式 Cold Start (12 - 22s)"]
        O1["0. Balloon 节点就绪 + NVMe 预热 (0s)"] --> O2["1. SOCI / EROFS 延迟拉取 (4s)"]
        O2 --> O3["2. Python + 预热 NCCL (5s)"]
        O3 --> O4["3. GDS / Tensorizer 直写 VRAM (3s)"]
        O4 --> O5["4. 缓存 Triton + 调优 CUDA Graphs (4s)"]
    end
```

### 5.2 并行 *S3* / *NVMe* -> GPU *VRAM* *Checkpoint* 流式加载时序

```mermaid
sequenceDiagram
    participant Kube as "Kubelet + SOCI"
    participant Pod as "vLLM 引擎进程"
    participant NVMe as "本地 NVMe / S3 Range Workers"
    participant Ring as "Pinned Ring Buffer 或 GDS"
    participant GPU as "GPU HBM (TP Rank 0 与 1)"

    Kube->>Pod: "通过 EROFS/FUSE 挂载 SOCI 层 + 启动 python (<4s)"
    Pod->>Pod: "cuInit() + NCCL 初始化 + 预留 PagedAttention 内存池"
    Pod->>NVMe: "打开 safetensors/tensors 索引 (解析 TP 分片字节偏移)"

    par 并行分块拉取 (32 线程 / O_DIRECT)
        NVMe->>Ring: "拉取分块 N (TP0/TP1 权重切片，零磁盘写入)"
        Ring->>GPU: "cudaMemcpyAsync / cuFileRead DMA 直写 GPU VRAM"
        NVMe->>Ring: "并发拉取分块 N+1 至下一个环形槽位"
    end

    Note over Pod,GPU: "网络/NVMe I/O 与 PCIe H2D DMA 100% 重叠 (15-40 GB/s)"
    Pod->>GPU: "加载缓存的 Triton PTX + 捕获调优后的 CUDA Graphs (4s)"
    Pod-->>Kube: "HTTP /health/ready -> 200 OK (Pod 总启动耗时 ~12-18s)"
```

---

## 6. 关键工程要点

* **切勿构建不带延迟拉取的臃肿镜像：** 使用 ***AWS SOCI***（保留摘要）或 ***Nydus*/*EROFS*** 转换推理容器，使 `kubelet` 仅拉取启动 Python 与 *CUDA* 所需的约 15% 文件。
* **切勿将模型权重写入容器临时存储：** 通过 Linux *OS Page Cache* 写入 140 GB 数据会引发 *cgroup OOM*、磁盘 *IOPS* 瓶颈以及翻倍的延迟。从 *S3* 加载应使用 ***Run:ai Model Streamer*** 或 ***Tensorizer***，从本地 *RAID-0 NVMe* 加载应使用 ***GPUDirect Storage*（`cuFile`）**。
* **同时缓存权重与已编译 *kernels*：** 将**节点级 *NVMe DaemonSet*** 与持久化 ***Triton*/*Inductor* 缓存**及受控的 `--cuda-graph-sizes` 结合使用。
* **让 *cold-start* 时间匹配 *SLO* 容忍度：** 当强制要求 15 秒以内扩容时使用 ***Balloon Pods***；对于弹性 *Spot* 突发容量池，则依托优化流式加载（~15–25 秒）。

---

**导航：** [← 关卡 10 概览](./README.md) | [← 上一篇：基于推理指标的 *Autoscaling*](./01-inference-metric-driven-autoscaling.md) | **主题 02 / 05** | [下一篇：*Spot* 编排与高可用韧性 →](./03-spot-orchestration-and-resilience.md)
