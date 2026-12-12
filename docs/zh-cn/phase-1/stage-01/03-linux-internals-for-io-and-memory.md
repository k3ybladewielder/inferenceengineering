# 03 — 面向 I/O 与内存的 Linux 内部机制

[上一篇：02 — 硬件执行模型](./02-hardware-execution-models.md) | [关卡 1 目录](./README.md) | [下一篇：04 — 热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md)

---

本文档解释 Linux 操作系统如何将程序内存地址映射到物理 RAM、如何将大型模型文件从固态硬盘搬运进 GPU 显存，以及如何管理多 *socket* 服务器的物理布局。下文先以平实的语言界定涉及的每一项操作系统、硬件与 AI *serving* 术语。

## 核心概念与术语

### 1. 操作系统基础与虚拟内存
* **用户态（*User Space*）、内核态（*Kernel Space*）与系统调用（*Syscalls*）：** Python 或 PyTorch 等程序运行在隔离的**用户态**中，无法直接触碰硬件。**Linux 内核**运行在特权的**内核态**中，统一管理 RAM、存储与设备。每当程序需要申请内存或进行磁盘 I/O 时，就必须发起一次**系统调用（*Syscall*）**——即受控地移交控制权给内核。
* **虚拟地址（*VA*）vs. 物理地址（*PA*）与页帧（*Page Frames*）：** 每个运行中的进程都会看到属于自己的私有、连续的**虚拟地址（*VA*）**空间，尽管它的实际数据散布在物理 **DDR5 RAM** 芯片的**物理地址（*PAs*）**上。内存被划分为固定大小的块，称为**页（*pages*）**（标准大小为 **4 KB**）；RAM 中对应的物理槽位称为**物理页帧（*physical page frames*）**（在内核中由 `struct page` 追踪）。
* **页表（*Page Tables*：*PGD*、*PUD*、*PMD*、*PTE*、`CR3`）与页表遍历器（*PTW*, *Page Table Walker*）：** 为了将 48 位（或 57 位）*VA* 翻译为 *PA*，Linux 在 RAM 中维护一棵由 4 级（或 5 级）查找表构成的树：**PGD**（页全局目录 *Page Global Directory*，其基址保存在 CPU 寄存器 **`CR3`** 中）$\rightarrow$ **PUD**（页上级目录 *Page Upper Directory*）$\rightarrow$ **PMD**（页中间目录 *Page Middle Directory*）$\rightarrow$ **PTE**（页表项 *Page Table Entry*）。*VA* 的最低 12 位是**页内偏移（*Page Offset*）**（4 KB 页内的位置）。每个 PTE 包含一个**存在位（*Present Bit*）**（在 RAM 中为 `1`，不在为 `0`）。每当需要翻译地址时，CPU 的硬件 **Page Table Walker（*PTW*）**就会遍历这棵树。
* ***TLB*（转译后备缓冲器）、*TLB Reach* 与 *TLB Thrashing*：** 在 DDR5 中遍历 4 级页表非常缓慢，因此每个 CPU 核心都在一个名为 ***TLB*** 的微型硬件缓存中缓存近期的 VA$\rightarrow$PA 翻译结果（包括与 ***VIPT*** L1 缓存并行快速查找的 ***L1 dTLB***，以及更大的共享 ***L2 STLB***）。***TLB Reach*** 是所有 TLB 条目所能覆盖的 RAM 总量（$\text{entries} \times \text{page size}$）。当程序的活跃内存超出 *TLB Reach* 时，就会遭受 ***TLB thrashing***（持续触发缓慢的页表遍历）。
* **大页（*Huge Pages*：*THP* 与 `hugetlbfs`）：** 使用 **2 MB** 或 **1 GB** 大页代替 4 KB 页可以提前终止页表遍历，使 *TLB Reach* 暴增 512 倍至 262,144 倍。***THP*（透明大页，*Transparent Huge Pages*）**让内核自动将 4 KB 页合并升级为 2 MB，但 **`always`** 模式可能引发**内存规整（*memory compaction*）**停顿（重排碎片化 RAM），而 **`madvise`**（`MADV_HUGEPAGE`）则可按需选择性启用。**`hugetlbfs`**（`vm.nr_hugepages` / `MAP_HUGETLB`）在开机时预先保留永久大页（常见于 ***DPDK*** 等高速网络框架）。
* **按需分页（*Demand Paging*）、*VMA* 与缺页异常（*Page Faults*：*Minor* vs. *Major*）：** 当程序申请内存（`malloc()`）或映射文件时，Linux 采用**按需分页**：它仅记录一个**虚拟内存区域（*VMA* / `vm_area_struct`）**，直到第一次读写触碰某个地址时才分配物理 RAM，并触发**缺页异常（*Page Fault*）**：
  * **次缺页（*Minor / Soft Page Fault*）：** 目标页*已经*在 RAM 中（例如全新的**零页 *zero page***、**写时复制 *Copy-on-Write*** 共享页，或已驻留在 *Page Cache* 中的文件页）；内核只需将 PTE 链接上去（~1–3 $\mu$s）。
  * **主缺页（*Major / Hard Page Fault*）：** 目标页*不在* RAM 中（它位于 **NVMe SSD** 或磁盘 ***swap*** 上）。内核必须发起磁盘 I/O，将线程置入**不可中断睡眠（`D` 状态）**，**上下文切换**至其他线程，并在读取完成后再唤醒它（~50–200+ $\mu$s）。

### 2. Linux 存储 I/O、*Page Cache* 与 *Zero-Copy* 路径
* ***Linux Page Cache* 与带缓冲的 `read()`：** 空闲的 DDR5 RAM 会被 Linux 自动用作近期读取过的磁盘文件的 ***Page Cache***。标准的 **`read()`** 系统调用先通过 DMA 将数据从 NVMe SSD 搬入内核 *Page Cache*，然后 CPU 执行 **`copy_to_user()`**（`memcpy`）再次将其拷贝到程序的用户态缓冲区——使 RAM 占用翻倍。
* **`mmap()`（内存映射文件）与 `madvise()`：** **`mmap()`**（例如配合 `PROT_READ`、`MAP_SHARED`）将内核 *Page Cache* 页帧*直接*映射到进程的虚拟地址空间，消除了 `copy_to_user()`，并允许多个工作进程在 RAM 中共享同一份物理副本。程序可使用 **`madvise()`** 提示访问模式：`MADV_SEQUENTIAL`（将**预读 *readahead*** 窗口加倍至 `read_ahead_kb`）、`MADV_WILLNEED`（提前触发异步预读）以及 `MADV_DONTNEED`（释放映射/缓存）。
* **`O_DIRECT`、`io_uring` 与 *GPUDirect Storage*（*GDS*）：** **`O_DIRECT`** 完全绕过 *Linux Page Cache*，直接在 NVMe 与对齐的用户缓冲区之间传输数据。**`io_uring`** 是一种现代 Linux 异步 I/O 接口，使用无锁共享的提交/完成**环形缓冲区（*ring buffers*）**（以及可选的内核轮询 **`IORING_SETUP_SQPOLL`**）来消除每次 I/O 的系统调用开销。***GPUDirect Storage*（*GDS* / `cuFileRead`）**利用 PCIe ***DMA*** 直接将数据从 NVMe SSD 搬入 GPU ***HBM/VRAM***，完全不经过 CPU 或主机 DDR5 RAM。

### 3. *DMA*、*Pinned Memory* 与 *OOM* 风险
* ***DMA*（直接内存访问）、*IOMMU* 与 *IOVA*：** ***DMA*** 允许硬件设备（如 NVMe SSD 或 ***GPU Copy Engine***）在无需 CPU 介入的情况下直接读写主机 RAM。由于 DMA 硬件使用的是物理总线地址（或由硬件 ***IOMMU*** 翻译的 ***IOVAs***，即 I/O 虚拟地址），它无法处理 Linux 缺页异常。
* ***Pageable* vs. *Pinned Memory*（`mlock`、`cudaHostAlloc`、`cudaHostRegister`）：** 普通用户 RAM 是**可换页的（*pageable*）**——内核的 **`kswapd`** 或 NUMA 均衡器随时可能移动或换出它。**锁页内存（*Pinned / page-locked memory*）**（通过 Linux **`mlock()`**、`cudaHostAlloc`、`cudaHostRegister` 或 PyTorch `pin_memory=True` 锁定，受限于 `ulimit -l`）强制物理页帧固定在 RAM 中不动，使 GPU 能够以全速 *PCIe* 带宽直接 DMA（***H2D*** = *Host-to-Device*，***D2H*** = *Device-to-Host*）。非锁页的 `cudaMemcpy` 会迫使 **CUDA Driver** 先通过内部**锁页暂存缓冲区（*pinned staging buffer*）**中转拷贝，从而阻塞 ***CUDA stream*** 上的异步 **`cudaMemcpyAsync`** 调用。
* **`Unevictable` RAM、*Slab Allocator* 与 *OOM Killer*：** 锁页内存在 `/proc/meminfo` 中被标记为 **`Unevictable`**。锁定过多 RAM 会让 Linux 的 **slab 分配器**（内核对象缓存）和 *Page Cache* 陷入饥饿，触发 **Linux OOM（*Out-Of-Memory*）Killer** 强行终止进程。

### 4. 多 *Socket* 服务器与 *NUMA* 拓扑
* ***NUMA*（非统一内存访问）、*Socket* 与 *NPS4*：** 在双路服务器（两颗物理 CPU）或切分后的 CPU（如 ***NPS4***，即每 *Socket* 4 个 NUMA 节点）中，每个节点都拥有自己本地的 DDR5 内存和 PCIe *Root Complex*。访问位于*另一*节点上的内存必须跨越处理器间互联总线（Intel 上的 ***UPI***，AMD 上的 ***xGMI / Infinity Fabric***），导致延迟翻倍且带宽锐减。
* **`numactl`、`nvidia-smi topo -m` 与首次接触策略（*First-Touch Policy*）：** `numactl` 和 `nvidia-smi topo -m` 等工具可展示哪些 CPU 与 GPU 共享同一个 NUMA 节点。Linux 的**首次接触策略（*first-touch policy*）**会将物理页分配给*首次写入*（`memset`）该页的线程所在的 NUMA 节点——除非通过 `numactl`、`mbind()` 或 `numa_alloc_onnode()` 显式覆盖。（`numabalancing` 是一个在节点间迁移可换页页面的内核守护进程。）

### 5. LLM 推理与 *Checkpoint* 术语
* **模型权重文件（`.bin`/`.pt` `pickle` vs. `safetensors`）：** 传统 PyTorch `.bin`/`.pt` 文件使用 Python **`pickle`**（顺序对象反序列化）。**`safetensors`** 在文件头部存储一个紧凑的 **UTF-8 JSON 头**（映射张量名称、数据类型如 ***BF16***、形状与字节偏移量），紧随其后的是原始对齐的**小端序（*little-endian*）**张量字节流，从而实现 `<1 ms` 的瞬间 `mmap()` 打开（`safe_open`）。
* **张量并行（*TP*）、*KV Cache* 与 *LoRA*：** **张量并行（*Tensor Parallelism*）**将大模型切分到多张 GPU 上（每张 GPU 作为一个 ***Rank***，持有一个按列/行切分的分片 ***shard***）。***KV Cache*** 在生成过程中保存过去的注意力 Key/Value 张量（可溢出转存到主机 RAM 或 NVMe）。***LoRA*（低秩自适应）**在冻结的基础模型之上动态热切换小型适配器权重文件。

---

## 1. 虚拟内存、多级页表与 *TLB* 机制

Linux 中的每一个用户态进程（包括 Python、PyTorch 和 vLLM worker）都运行在隔离的**虚拟地址（*VA*）**空间内。如果两个 Python 进程都在虚拟地址 `0x7f00_1000_0000` 分配了一个张量，它们绝不会互相覆盖，因为 Linux 内核和 CPU 硬件会透明地将每个进程的虚拟地址翻译为 DDR5 RAM 中相互独立的**物理地址（*PAs*）**。这层抽象还允许进程将 100 GB 的张量视为单一连续的地址范围，即便其底层 4 KB 物理页帧实际上零散分布在 RAM 各处。在 x86-64 上，标准硬件采用 **4 级分页**（48 位虚拟地址 = 256 TB 可寻址空间）或 **5 级分页**（57 位 VA = 128 PB）。

### 1.1 4 级页表遍历解剖（4 KB 基础页）

你可以把虚拟到物理的地址翻译想象成一棵存储在系统 RAM 中的 4 层树，每个节点是包含 512 个条目的查找数组。一个 48 位虚拟地址被划分为五个字段：

$$\text{VA}[47:0] = [\underbrace{\text{PGD}}_{9\text{b}} \mid \underbrace{\text{PUD}}_{9\text{b}} \mid \underbrace{\text{PMD}}_{9\text{b}} \mid \underbrace{\text{PTE}}_{9\text{b}} \mid \underbrace{\text{Page Offset}}_{12\text{b}}]$$

* 第 `[11:0]` 位（$2^{12} = 4,096$ 字节）索引 **4 KB 物理页帧**内部的位置。
* 第 `[47:12]` 位在四级页表的每一级中分别从 512 个条目（$2^9 = 512 \times 8\text{B} = 4\text{ KB}$）里选出 1 个：**PGD**（页全局目录，由 CPU 寄存器 `CR3` 指向）$\rightarrow$ **PUD**（页上级目录）$\rightarrow$ **PMD**（页中间目录）$\rightarrow$ **PTE**（页表项）。
* ***TLB Miss* 的代价：** 如果该翻译不在缓存中，硬件页表遍历器（*PTW*）必须在真正开始读取数据之前，先执行 **4 次顺序依赖的 DDR5 读取**——每次未命中耗时 **~100–350 ns**！

### 1.2 *TLB Reach* 与大页（2 MB / 1 GB）

为了避免每次加载/存储都进行 4 步页表遍历，每个 CPU 核心都内嵌了**转译后备缓冲器（*TLB*）**：
* **L1 dTLB：** 约 ~64 个针对 4 KB 页的条目（~4 周期，与 L1d *VIPT* 并行访问）。
* **L2 STLB（共享 *TLB*）：** 约 ~1,536–2,048 个条目（~8–12 周期）。

在标准 **4 KB 页**下，一个 2,048 条目的 STLB 的总 ***TLB Reach*** 为：
$$2,048 \times 4\text{ KB} = \mathbf{8\text{ MB}}$$

对于在 RAM 中持有 **70 GB 模型**或 **32 GB *KV-cache*/*pinned host buffers*** 的 LLM *runtime* 而言，8 MB 的 *TLB reach* 仅覆盖了工作集的 **0.01%–0.02%**——导致几乎不间断的 *TLB thrashing*！

**大页（*Huge Pages*）**通过提前终止页表遍历解决这一问题：
* **2 MB 大页：** 在 **PMD** 层停止（3 级遍历；21 位页内偏移）。***TLB Reach* 跃升 512 倍**（例如 1,024 个 STLB 条目 = **2 GB**）。
* **1 GB 大页：** 在 **PUD** 层停止（2 级遍历；30 位页内偏移）。***TLB Reach* 跃升 262,144 倍**（哪怕极小的 32 条目 1 GB TLB 也能覆盖 **32 GB**）。

#### 生产环境中的 *THP* vs. `hugetlbfs`
1. **透明大页（*THP*, *Transparent Huge Pages*）：** 内核自动将连续的 4 KB 分配升级为 2 MB 大页（`/sys/kernel/mm/transparent_hugepage/enabled`）。
   * *隐患（`always` 模式）：* 当内存碎片化时，同步 THP 分配会触发直接内存规整（*memory compaction*）停顿（在推理服务循环中造成 **10–100+ ms 的延迟尖峰**！）。采用 `madvise` 模式（`echo madvise > .../enabled`）配合显式 `madvise(addr, len, MADV_HUGEPAGE)`，既能为模型/*KV* 内存池带来大页 *TLB* 收益，又不会在小内存分配上引发不可预测的规整停顿。
2. **显式 `hugetlbfs`（`vm.nr_hugepages` / `MAP_HUGETLB`）：** 在开机时预留 2 MB 或 1 GB 大页。这些页被**永久锁定**（永不换出、零规整停顿、保证 *TLB* 覆盖率），广泛用于 DPDK、高频推理内存池以及专用的 *pinned DMA* 池。

### 1.3 缺页异常：*Minor* vs. *Major*

Linux 采用**按需分页（*demand paging*）**：`malloc()` 或 `mmap()` 仅在内核元数据中创建一个虚拟内存区域（`vm_area_struct` / *VMA*）——在第一条 CPU 指令触碰某个地址之前，分配的物理 RAM 为零：

* **次缺页（*Minor / Soft Page Fault*，~1–3 $\mu$s）：** 该页已经存在于 RAM 中（例如来自 `malloc` 的全新清零匿名页、写时复制页，或已驻留在 *Linux Page Cache* 中的文件页）。内核分配/链接一个 `struct page`，更新 PTE，使过时的 TLB 条目失效，然后恢复指令执行——**无磁盘 I/O**。
* **主缺页（*Major / Hard Page Fault*，~50–200+ $\mu$s）：** 该页*不在* RAM 中（必须从 NVMe 或 *swap* 读取）。内核发起一次异步块 I/O 请求，将触发缺页的线程置入睡眠（`D` / 不可中断睡眠），上下文切换到其他线程，直到 NVMe DMA 完成后才唤醒该线程。**在冷态下触发主缺页的循环会在每一个 4 KB/预读边界上彻底停顿。**

---

## 2. 虚拟到物理地址翻译与 *NUMA* 拓扑图

```mermaid
flowchart TD
    VA["虚拟地址 (48-bit VA)"] --> TLB{"L1 dTLB / L2 STLB 命中?"}
    TLB -->|"命中 (~1-3 ns)"| PA["物理地址 (PA)"]
    TLB -->|"未命中 (Miss)"| PTW["硬件页表遍历器 (CR3)"]
    PTW -->|"4 KB 页 (4 级遍历)"| P4["PGD -> PUD -> PMD -> PTE (~100-300 ns)"]
    PTW -->|"2 MB 大页 (3 级遍历)"| P2["PGD -> PUD -> PMD (512x TLB Reach)"]
    P4 --> Fault{"PTE Present Bit = 1?"}
    P2 --> Fault
    Fault -->|"是"| PA
    Fault -->|"否 (Minor Fault)"| PC["链接 Page Cache / Zero Page (~2 us)"]
    Fault -->|"否 (Major Fault)"| NVME["同步 NVMe 读取 (~50-150 us)"]
    PC --> PA
    NVME --> PA

    PA --> NUMA{"本地 Socket 内存?"}
    NUMA -->|"本地 Node 0"| DDR0["Node 0 DDR5 (~80 ns, ~400 GB/s)"]
    NUMA -->|"远端 Node 1"| UPI["跨 Socket UPI / xGMI (~180 ns, ~64-128 GB/s)"]
    UPI --> DDR1["Node 1 DDR5"]
```

---

## 3. *Linux Page Cache*、`mmap` 与 *Zero-Copy I/O*

### 3.1 标准带缓冲 `read()` 路径（2 次拷贝 + 2 倍 RAM）

当 Python 或 C++ 程序调用标准 `read(fd, buf, size)`（例如 `open(path, "rb").read()` 或未启用 `mmap=True` 的传统 `torch.load()`）时：
1. NVMe 控制器通过 DMA 将数据块从 NAND 闪存写入内核 ***Page Cache***（由 Linux 在空闲 DDR5 中管理的 `struct page` 页帧）。
2. CPU 执行 `copy_to_user()`，将字节从内核 *Page Cache* 拷贝到用户态堆缓冲区 `buf`。
* **代价：** 内存消耗翻倍（加载一个 140 GB 的模型会同时占用 140 GB *Page Cache* **加上** 140 GB 进程堆内存），在 `memcpy` 期间打满 CPU 内存带宽，并且每块都要经历系统调用切换。

### 3.2 `mmap()`（内存映射文件）

调用 `mmap(NULL, file_size, PROT_READ, MAP_SHARED, fd, 0)` 会把文件在内核 ***Page Cache*** 中的页直接映射到进程的虚拟地址空间——让 Python/PyTorch 像访问内存数组一样直接读取文件，无需拷贝任何一个字节：
* **零 CPU `copy_to_user()`：** 用户态直接读取由 NVMe DMA 填充的同一批物理 DDR5 页帧。
* **跨进程共享：** 如果 4 个张量并行（*Tensor-Parallel*）工作进程 `mmap` 同一个 140 GB 模型文件，Linux 会将全部 4 个进程的页表映射到 *Page Cache* 中的 **1 份共享物理副本**（节省 420 GB 主机 RAM！）。
* **通过 `madvise` 控制预读与逐出：**
  * `madvise(ptr, len, MADV_SEQUENTIAL)`：将内核异步预读窗口翻倍（最高可达 `read_ahead_kb`，通常为 128 KB–4 MB），并积极丢弃游标之后的已读页面。
  * `madvise(ptr, len, MADV_WILLNEED)`：在工作进程抵达相应偏移量*之前*异步触发非阻塞内核预读进入 *Page Cache*，将未来的主缺页转化为次缺页。
  * `madvise(ptr, len, MADV_DONTNEED)`：在权重上传至 GPU VRAM 完成后立即解除 PTE 映射（针对私有匿名页）或提示释放 *Page Cache*，防止主机 OOM。

### 3.3 为何 `mmap` 能加速 `safetensors` 加载

传统的 PyTorch `.bin` / `.pt` *checkpoints* 将权重包裹在 Python **`pickle`** 字节流中：
* 加载 `.bin` 需要在 Python 中顺序执行 *pickle* 操作码、为每个张量分配独立的堆缓冲区、通过带缓冲 I/O 读取（引起 CPU 拷贝），并逐个重建张量——完全无法进行惰性切片或零拷贝共享。

相比之下，**`safetensors`** 采用了一种专为 `mmap` 设计的二进制布局：
```text
[ 8 bytes: uint64 little-endian header_length N ]
[ N bytes: UTF-8 JSON metadata { "layer.0.weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33554432]}, ... } ]
[ Raw, contiguous, aligned little-endian tensor byte payloads ]
```
1. **瞬间打开（<1 ms）：** `safe_open(..., framework="pt")` 仅仅调用 `mmap()` 并解析小型 JSON 头部（几百 KB）。前期读取的张量字节数为零。
2. **选择性张量并行分片：** 张量并行组中的第 $k$ 个 *Rank* 仅触碰对应其列/行分片的精确字节切片 `[start:end]`；未触碰的分片绝不会触发主缺页或浪费 RAM/磁盘 I/O！
3. **以 DRAM 速度进行暖缓存重载：** 当推理工作进程重启或切换早已预热在 *Linux Page Cache* 中的 LoRA/模型 *checkpoints* 时，`mmap` 通过次缺页映射已有页面（每 2 MB/4 KB 仅 ~1–3 $\mu$s），并以 DDR5 带宽而非 NVMe 速度喂给 `cudaMemcpy`。
4. **重要注意事项：** 在*冷* *Page Cache* 下，跨线程随机读取 `mmap` 可能触发同步的 4 KB–128 KB 主缺页；此外，`mmap` 内存属于**可换页内存（*pageable*）**——因此直接在 `mmap` 指针上调用 `cudaMemcpy` 仍会迫使 CUDA 驱动绕道内部 *pinned staging buffer*，除非事先注册（`cudaHostRegister`）或经由 *pinned* 内存池拷贝。

### 3.4 超越 `mmap`：`O_DIRECT`、`io_uring` 与 *GPUDirect Storage*（*GDS*）

| 机制 | 是否使用 *Page Cache*？ | 是否有 CPU 数据拷贝？ | 最佳推理应用场景 |
| :--- | :--- | :--- | :--- |
| **`read()`** | 是 | 是（`copy_to_user`） | 小型配置文件 / *tokenizer* 文件 |
| **`mmap()`** | 是 | **否**（共享映射） | `safetensors` 加载、多进程权重共享、热重启 |
| **`O_DIRECT`** | **否**（DMA 直达对齐用户缓冲区） | **否** | 工作集大于主机 RAM 的超大模型或 *KV-cache* SSD 溢出转存（防止 *Page Cache* 挤占活跃内存并触发 OOM） |
| **`io_uring`** | 可选（`O_DIRECT` 或带缓冲） | 视模式而定 | 通过无锁共享环形缓冲区实现高 *QD* 异步 NVMe *KV-cache* 溢出/预取（启用 `IORING_SETUP_SQPOLL` 可实现每次 I/O 零系统调用开销） |
| ***GPUDirect Storage*（*GDS* / `cuFileRead`）** | **否** | **否**（绕过 CPU 与主机 RAM） | NVMe $\leftrightarrow$ PCIe Switch/RC $\leftrightarrow$ GPU HBM 直连 DMA，适用于超大规模 *KV offloading* 或极速冷启动，不消耗 DDR5 带宽 |

---

## 4. *Pinned Memory*（`mlock`、`cudaHostAlloc`、`cudaHostRegister`）与 *DMA* 物理机制

### 4.1 为何 DMA 引擎需要锁定的物理页

GPU 内部的 PCIe 直接内存访问（*DMA*）引擎（*Copy Engines*）和 NVMe 控制器都在**物理总线地址**（或经 IOMMU 翻译的 IOVA $\rightarrow$ 物理页帧映射）上工作。它们**不会**遍历 CPU 进程页表，也无法在一次 PCIe 突发传输中途暂停下来处理 Linux 缺页异常！

在正常情况下，Linux 将用户态内存（`malloc`、标准 `mmap`）视为**可换页的（*pageable*）**：内核在任意微秒都可以自由地：
* 将页面换出到磁盘（`kswapd`），
* 跨 NUMA 节点迁移页面（`numabalancing`），或者
* 为大页规整/重定位物理页帧。

如果把一个可换页缓冲区的物理地址交给 GPU DMA 引擎，而 Linux 在传输途中迁移了该页面，GPU 就会悄无声息地读到垃圾数据或覆写另一个进程的内存！

### 4.2 可换页 `cudaMemcpy` vs. 锁页 `cudaHostAlloc`

在 PyTorch 中，这一硬件区别由 `pin_memory=True`（例如在 `DataLoader` 或 `tensor.pin_memory()` 中）配合 `tensor.to("cuda", non_blocking=True)` 控制：

1. **可换页主机指针（`pin_memory=False`）：**
   * 由于用户缓冲区未被锁定，CUDA 驱动必须分配一个内部的**锁页暂存缓冲区（*pinned staging buffer*）**（由约 ~4–16 MB 小块组成的环形池），让 **CPU 将数据**从可换页缓冲区拷贝到锁页暂存缓冲区，*只有在这之后*才触发 GPU DMA *Copy Engine*。
   * **惩罚：** 耗尽一个或多个 CPU 核心 100% 算力来执行 `memcpy`，即使在 PCIe Gen5 上也将 H2D/D2H 吞吐量限制在 **~10–16 GB/s** 左右，并且**迫使 `cudaMemcpyAsync`（以及 `non_blocking=True`）在完成暂存拷贝之前表现为同步阻塞**！

2. **锁页主机内存（`cudaHostAlloc` / `cudaHostRegister` / `torch.empty(..., pin_memory=True)`）：**
   * 调用 Linux `mlock()`（将虚拟页锁定到不可换出、不可迁移的物理 RAM 页帧上），并在分配时一次性编程设置好 GPU 驱动 / IOMMU 页表。
   * **收益：** GPU *Copy Engine* 以全线速**直接**从物理 DDR5 页帧 DMA（**Gen4 x16 上 ~26 GB/s，Gen5 x16 上 ~54 GB/s**），**零 CPU 拷贝介入**，且专用非默认 CUDA 流上的 `cudaMemcpyAsync` 能真正与 GPU 计算 *kernels* 重叠！

> **运维失效模式（过度锁定 *Over-Pinning*）：** `mlock()` / `cudaHostAlloc()` 会将 RAM 从 Linux 的可回收内存池中移除（`/proc/meminfo` 中记为 `Unevictable`）。为 *KV-cache offloading* 锁定 80% 的系统 RAM 会使操作系统缓存、*slab* 分配器和工作进程没有足够余量——从而触发突发的 **OOM Killer** 终止进程，或导致剩余内存发生剧烈的 *swap* 抖动。可通过 `ulimit -l` 检查限制。

---

## 5. 标准 `read()` + 可换页 `cudaMemcpy()` vs. `mmap` + *Pinned DMA*

```mermaid
sequenceDiagram
    autonumber
    participant App as "推理进程"
    participant K as "Linux 内核 / Page Cache"
    participant NVMe as "NVMe SSD"
    participant Driver as "CUDA Driver"
    participant GPU as "GPU Copy Engine + HBM"

    Note over App,GPU: 路径 A - 标准 read() + 可换页 cudaMemcpy() (4 次传输, CPU 负载重)
    App->>K: read(fd, malloc_buf, 64MB)
    K->>NVMe: DMA 写入内核 Page Cache
    NVMe-->>K: 64MB 抵达 Page Cache
    K->>App: CPU copy_to_user() 拷贝至 malloc_buf (RAM 占用翻倍)
    App->>Driver: cudaMemcpy(d_ptr, malloc_buf, 64MB)
    Driver->>K: CPU memcpy malloc_buf -> 驱动 Pinned Staging Buffer
    Driver->>GPU: 从 Staging Buffer 触发 GPU DMA (~12-16 GB/s)

    Note over App,GPU: 路径 B - mmap() + Pinned 注册 + 异步 DMA (零 CPU 拷贝)
    App->>K: mmap(fd) + madvise(MADV_WILLNEED)
    K->>NVMe: 异步预读 DMA 进入 Page Cache
    NVMe-->>K: 页已驻留 (零拷贝映射进 App 虚拟地址)
    App->>Driver: cudaHostRegister(mapped_ptr) / mlock()
    Driver->>K: 锁定物理页 + 映射 IOMMU
    App->>GPU: cudaMemcpyAsync(d_ptr, mapped_ptr, 64MB, stream)
    GPU->>K: 从 Page Cache 页帧直接 PCIe DMA (~26-54 GB/s)
```

*（注：对于超出 RAM 容量的模型或极高吞吐的 *offloading*，在某些文件系统/内核组合上对 `mmap` 调用 `cudaHostRegister` 可能会遇到内核限制；标准生产模式通常是：`mmap` $\rightarrow$ 可复用的 *pinned staging pool* $\rightarrow$ `cudaMemcpyAsync`，或者 `O_DIRECT` 直接读入 `cudaHostAlloc` 缓冲区，又或者采用完全绕过主机 RAM 的 GPUDirect Storage `cuFileRead`。）*

---

## 6. *NUMA* 拓扑与跨 *Socket* 惩罚

现代双路服务器（以及配置为 ***NPS4***——即每 *Socket* 4 个 NUMA 节点——的高核心数单路 AMD EPYC 处理器）都属于**非统一内存访问（*NUMA*）**架构机器。每个 CPU *socket*/*die* 都拥有自己本地的 DDR5 内存通道和自己的 PCIe *Root Complex* 通道。

### 6.1 跨 *Socket* 互联瓶颈（*UPI* / *xGMI*）

* **本地访问（CPU0 $\rightarrow$ Node 0 上的 DDR5）：** 延迟 ~70–90 ns，带宽 ~350–460 GB/s。
* **远端访问（CPU0 经 Intel *UPI* 或 AMD *Infinity Fabric xGMI* 访问 Node 1 上的 DDR5）：** 延迟 ~140–220 ns（**~2 倍惩罚**），且带宽塌缩至 **~64–128 GB/s**（并由所有跨 *socket* 流量共享）。
* **GPU 与 *NUMA* 错配：** 如果 `GPU 0` 在物理上连接到 Socket 0 的 PCIe 通道，但推理进程却把 `pin_memory=True` 的主机缓冲区分配在了 Socket 1 的 DDR5 上，那么每一次 H2D/D2H PCIe DMA 都必须跨越 **Socket 1 DDR5 $\rightarrow$ UPI/xGMI $\rightarrow$ Socket 0 Root Complex $\rightarrow$ PCIe $\rightarrow$ GPU 0**——使有效 H2D 带宽暴跌 **30%–50%**，并严重污染 *socket* 间互联链路！

### 6.2 检查与强制 *NUMA* 亲和性

在多 GPU / 多 *socket* 节点上绑定工作进程之前，务必先核实物理拓扑：

```bash
# 1. 检查 NUMA 节点、CPU 核心列表以及距离矩阵
numactl --hardware

# 2. 检查每张 PCIe GPU 归属于哪一个 NUMA 节点
nvidia-smi topo -m
cat /sys/bus/pci/devices/0000:c1:00.0/numa_node
```

**将工作进程绑定到其 GPU 所在的本地 NUMA 节点：**
```bash
# 严格在 NUMA Node 0 的 CPU 和 Node 0 的 DDR5 上运行 GPU 0 的工作进程
CUDA_VISIBLE_DEVICES=0 numactl --cpunodebind=0 --membind=0 python serve.py
```

### 6.3 Linux“首次接触（*First-Touch*）”分配陷阱

即使没有使用 `numactl` 限制内存，Linux 也会把物理页分配给**首次写入（触发缺页）该页面的线程**所在的 NUMA 节点（`first-touch policy`）：
* **经典 Bug：** Thread 0（位于 NUMA Node 0）分配并清零初始化了一个 32 GB 的 *KV-offload* 缓冲区（`memset` 或 `torch.zeros`），将全部 32 GB 钉死在了 Node 0 的内存控制器上。随后，位于 Node 1 上的工作线程读写该缓冲区，在服务器的整个生命周期内悄无声息地承受远端 *UPI/xGMI* 惩罚！
* **修复方案：** 在最终拥有该内存的工作线程（或已绑定 NUMA 的进程）内部初始化/触发缺页，或者通过 `mbind()` / `numa_alloc_onnode()` 显式指定放置位置。

---

## 页面导航

* **上一篇：** [02 — 硬件执行模型](./02-hardware-execution-models.md)
* **上级：** [关卡 1 目录](./README.md)
* **下一篇：** [04 — 热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md)
