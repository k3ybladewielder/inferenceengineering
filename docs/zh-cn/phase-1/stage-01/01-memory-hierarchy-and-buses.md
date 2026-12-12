# 01 — 内存层级与总线

[关卡 1 目录](./README.md) | [下一篇：02 — 硬件执行模型](./02-hardware-execution-models.md)

---

本文档解释为什么**移动数据**（而非执行数学运算）是现代服务器中的主要瓶颈，并追踪数据从长期存储到处理器运算单元所经过的精确物理路径。在深入硬件数值之前，下文首先界定本指南中使用的所有硬件、操作系统及 AI 推理术语。

## 核心概念与术语

### 1. 基础计算与芯片构建模块
* **硅裸片（*Silicon Die*）与晶体管（*Transistors*）：** 现代计算机芯片蚀刻在微小的平面方形硅片上，称为**裸片（*dies*）**。每块 *die* 包含数十亿个微观电子开关，称为**晶体管（*transistors*）**。**摩尔定律（*Moore's Law*）**指出晶体管数量大约每两年翻一番，而 **Dennard 缩放定律（*Dennard scaling*）**在历史上意味着更小的晶体管也会按比例消耗更少的功耗（这一趋势现已基本终结，使每次操作的能耗变得至关重要）。
* **时钟周期（*Clock Cycle*）与时钟频率（GHz）：** 处理器按照内部电子节拍器的节奏运行。该节拍器的一次滴答即为一个**时钟周期（*clock cycle*）**。一颗 4.0 GHz 的处理器每秒滴答 40 亿次，意味着每个时钟周期持续 **0.25 纳秒（ns）**（1 ns = 十亿分之一秒；1 **$\mu$s** = 1 微秒 = 1,000 ns）。能量则以**皮焦（pJ）**（$10^{-12}$ J）和**微焦（$\mu$J）**（$10^{-6}$ J）为单位衡量。
* **封装引脚（*Package Pins*）、PCB 与信号完整性（*Signal Integrity*）：** 为了与外部内存或其他芯片通信，电信号必须通过金属**封装引脚（*package pins*）**离开 *silicon die*，并沿着**印刷电路板（*PCB*）**上的铜**走线（*traces*）**传输——PCB 通常由玻璃纤维 **FR-4 介电材料（*dielectric*）**制成。将信号发送到片外在物理上受限于**电容（*capacitance*）**、**信号完整性（*signal integrity*）**（高速下的噪声与失真）、引脚数量以及电信号在铜线中的传播速度（约每纳秒 15 厘米）。
* **CPU（中央处理器）与核心（*Cores*）：** 服务器的通用大脑，专为高速运行操作系统与复杂控制逻辑而设计。现代服务器 CPU 包含数十个独立的处理单元，称为**核心（*cores*）**，封装在一个物理芯片**插槽（*socket*）**中（内部常进一步划分为更小的 *chiplets*，称为 **CCDs**，即 *Core Complex Dies*）。
* **ALU（算术逻辑单元，*Arithmetic Logic Unit*）：** 处理器核心内部真正执行数学运算（加法、乘法）和逻辑运算的电子电路。
* **MAC（乘加运算，*Multiply-Accumulate*）：** 单次组合数学运算（$a \times b + c$），是神经网络最基本的运算基石。
* **GPU（图形处理器）与 *Tensor Cores*：** 一种专用加速器芯片，包含数千个面向大规模并行数学运算的简单算术核心。现代 AI GPU 还配备了 ***Tensor Cores***，这是能够在单个时钟周期内完成整个小矩阵乘法的专用硬件单元。
* **数值格式（*FP32*、*FP16*、*BF16*）：** 计算机以二进制浮点格式存储小数。**FP32**（32 位单精度）每个数占用 4 字节。**FP16**（16 位半精度）和 **BF16**（*Brain Float 16*，以牺牲小数位精度为代价换取更宽的指数范围）每个数仅占用 2 字节，在 AI 工作负载中将显存流量减半并使算力 *throughput* 翻倍。

### 2. 处理器内存与缓存机制
* **内存层级（*Memory Hierarchy*）：** 由于高速内存价格昂贵且物理容量极小，计算机将多层内存堆叠起来——从紧邻 ALU 的极小、超高速存储，到距离更远的巨大、较慢存储。
* **寄存器（*Registers*：*GPRs*、*PRF*、*AVX-512 ZMM*）：** CPU 核心内部最快、最小的存储层级，用于保存 ALU 当前正在计算的即时操作数。**架构寄存器（*Architectural Registers*）**（如 16–32 个**通用寄存器 *GPRs*** 与宽 512 位的 ***AVX-512 ZMM*** 向量寄存器）是软件可见的命名空间，而硬件通过**硬件寄存器重命名（*hardware register renaming*）**将其透明地映射到更大的**物理寄存器文件（*PRF*，*Physical Register File*）**池中。
* ***SRAM* vs. *DRAM*：** ***SRAM*（静态随机存取存储器）**每比特需要 6 个晶体管；它速度极快且直接位于 CPU/GPU *silicon die* 上，但占用大量芯片面积。***DRAM*（动态随机存取存储器）**每比特仅需 1 个晶体管 + 1 个微型电容；它密度高得多且成本更低，因此作为安装在外部内存条（***DIMMs***）上的主系统 RAM，但代价是访问延迟高得多。
* **缓存（*Cache*：*L1i*、*L1d*、*L2*、*L3* / *LLC*）：** 位于片上的小型 *SRAM* 池，自动保存最近使用过的 *DRAM* 数据副本，使 CPU 无需等待缓慢的片外读取。**L1 缓存**按核心划分为 ***L1i***（指令）和 ***L1d***（数据）。**L2 缓存**是每个核心私有的更大容量缓存。**L3 缓存**（也称 ***LLC***，末级缓存 *Last-Level Cache*）是跨多个核心共享的大型缓存池（有时通过 ***3D V-Cache*** 技术垂直堆叠）。
* **时间局部性与空间局部性（*Temporal & Spatial Locality*）：** 缓存之所以有效，是因为程序普遍表现出**时间局部性**（如果你现在读取某个字节，不久后很可能再次读取它）和**空间局部性**（如果你读取地址 $X$ 的字节，不久后很可能读取邻近地址 $X+1, X+2$）。
* **缓存行（*Cache Line*，64 字节对齐块）：** 缓存并不按单字节进行追踪。相反，硬件以固定的 **64 字节块**（称为 ***cache lines***）为单位读取和存储数据。
* **组相联缓存（*Set-Associative Cache*）、*Tag*、*Set Index* 与 *Byte Offset*：** 缓存将 64 字节行组织成多个**组（*sets*）**（例如，8 路组相联缓存每组保存 8 个缓存行）。为了查找内存地址，硬件将地址拆分为三部分：**字节偏移（*Byte Offset*）**（需要该行内的哪 64 个字节之一）、**组索引（*Set Index*）**（检查哪一组）以及**标签（*Tag*）**（用于验证是否命中的高位地址比特）。
* **虚拟内存（*Virtual Memory*）、*Pages*、*TLB* 与 *VIPT*：** 操作系统为每个程序提供隔离的**虚拟地址（*virtual address*）**空间，将其划分为固定大小的块，称为**页（*pages*）**（通常为 4 KB 或 2 MB），并将其翻译为真实的硬件**物理地址（*physical addresses*）**。***TLB*（转译后备缓冲器，*Translation Lookaside Buffer*）**是缓存近期虚拟到物理地址翻译结果的微型硬件缓存。***VIPT*（虚拟索引、物理标签，*Virtually Indexed, Physically Tagged*）**是一种巧妙设计：*L1d* 利用虚拟地址比特选择缓存组，*与此同时* *TLB* 并行查找物理 *tag*，从而隐藏地址翻译延迟。
* **行填充缓冲区（*Line Fill Buffer*，*LFB* / *MSHR*）：** CPU 核心内部的一个小型硬件队列，用于追踪尚未完成、正在等待下级内存返回数据的缓存未命中请求。
* **硬件预取器（*Hardware Prefetcher*）与指针追踪（*Pointer Chasing*）：** **硬件预取器**持续监测内存访问模式（如顺序流或固定步长），在 CPU 实际请求之前推测性地预取后续缓存行。**指针追踪（*Pointer chasing*）**（沿着散布在 RAM 各处的内存地址跳转，如链表或 Python 对象图）具有不可预测性，会使预取器失效。
* **缓存一致性（*Cache Coherence*：*MESI* / *MOESI*）、*RFO* 与伪共享（*False Sharing*）：** 由于每个核心都有私有的 L1/L2 缓存，硬件运行**一致性协议（*coherence protocol*）**（如 ***MESI*** 或 ***MOESI***）以确保所有核心看到一致的内存视图。在 Core 0 修改单个字节之前，它必须通过 ***RFO*（*Read-For-Ownership*）**申请整个 64 字节缓存行的独占所有权，使其他核心上的副本失效。当两个核心修改恰好位于**同一个** 64 字节缓存行内的*不同*变量时，就会发生**伪共享（*false sharing*）**，迫使该缓存行在核心之间反复弹跳。
* **非临时存储（*Non-Temporal Stores*）与写合并缓冲区（*Write-Combining Buffers*，*WC*）：** 普通的内存写入会先将目标缓存行加载到 L1/L2，从而逐出有用数据。**非临时存储（*Non-temporal store*）**指令（`MOVNTDQ` / `VMOVNTDQ`）完全绕过缓存，将写入累积在**写合并（*WC*）缓冲区**中，并将完整的 64 字节行直接刷回 RAM。

### 3. 主系统内存（DDR5）与多 *Socket* 服务器
* ***DDR5*（双倍数据速率 5 代）与 *MT/s*：** 当前主流的服务器主系统 RAM 标准。“双倍数据速率”在时钟信号的上升沿和下降沿同时传输数据，因此 **DDR5-4800** 运行在 2,400 MHz 时钟下即可实现 4,800 **MT/s（每秒百万次传输，*Megatransfers per second*）**。服务器内存条包含 ***ECC*（纠错码，*Error-Correcting Code*）**比特，用于检测并修复比特翻转。
* **集成内存控制器（*IMC*，*Integrated Memory Controller*）与 *STREAM Triad*：** ***IMC*** 是 CPU *die* 上负责与 *DDR5 DIMMs* 通信的电路。***STREAM Triad*** 是用于测量*真实持续*内存带宽（而非理论峰值）的标准 *benchmark*。
* ***DRAM* 内部组织（*Channel*、*Rank*、*Bank Group*、*Bank*、*Row*、*Column*）：** 一个 DDR5 子系统被拆分为并行的**通道（*channels*）**（以及 32 位**子通道 *sub-channels***）。在每颗芯片内部，内存组织为 ***ranks***、***bank groups*** 与 ***banks***，其中每个 *bank* 是一个由**行（*rows*）**（也称 *DRAM pages*，宽 8–16 KB）和**列（*columns*）**构成的二维网格。读取一行会将其复制到**感测放大器（*sense amplifiers*）**（即 *row buffer*）中。***row-buffer hit*** 直接从已打开的行中读取（**`CAS` / `tCL`**）；***row-buffer miss*** 则必须先关闭旧行（**`PRECHARGE` / `tRP`**）并打开新行（**`ACTIVATE` / `tRCD`**），然后再读取数据，整个过程穿过物理 ***PHY*** 和 ***uncore***（非核心芯片逻辑）。
* ***NUMA*（非统一内存访问，*Non-Uniform Memory Access*）与 *UPI* / *xGMI*：** 在双路服务器（单块主板上安装两颗物理 CPU）中，每颗 CPU 拥有自己直接连接的 DDR5 RAM（***Local NUMA***）。访问连接到*另一颗* CPU 的 RAM（***Remote NUMA***）必须跨过处理器间互联总线——Intel 称为 ***UPI*（*Ultra Path Interconnect*）**，AMD 称为 ***xGMI*（*Infinity Fabric*）**——使延迟翻倍且带宽大幅下降。
* ***HBM* / *HBM3e*（高带宽内存，*High Bandwidth Memory*）：** 一种专门的 DRAM 类型，通过 3D 垂直堆叠紧邻 GPU *die* 放置，提供海量并行总线带宽（3–5+ TB/s），远超 DDR5（约 400 GB/s）。

### 4. 总线、*PCIe*、*DMA* 与 *NVMe* 存储
* ***PCIe*（*Peripheral Component Interconnect Express*）：** 连接 CPU **根复合体（*Root Complex*, *RC*）**与 GPU、**网卡（*NICs*, *Network Interface Cards*）**及 SSD 等扩展设备的高速串行扩展总线。每条链路由称为**通道（*lanes*）**的双向线对组成（例如 **x4** = 4 条 *lanes*，**x16** = 16 条 *lanes*）。每一代（**Gen3、Gen4、Gen5、Gen6**）都将单 *lane* 速率翻倍，单位为 **GT/s（每秒千兆传输，*Gigatransfers per second*）**。
* **线路编码（*Line Coding*：`8b/10b`、`128b/130b`、*PAM4/FLIT*）：** 物理导线需要频繁的电压跳变来保持发送端与接收端的时钟同步。Gen3–Gen5 采用 **`128b/130b` 编码**（每 128 比特数据附加 2 比特同步头）。Gen6 切换为 ***PAM4***（4 电平电压信号）和固定 ***FLIT*** 帧，并由 ***CRC***（错误检测）和 ***FEC***（前向纠错，*Forward Error Correction*）保护。
* ***TLP*、*DLLP*、*MPS* 与 *MRRS*：** 在 *PCIe* 上，数据封装在数据包中传输：***TLPs*（事务层数据包，*Transaction Layer Packets*）**携带有效载荷以及头部、序列号和 ***LCRC*** 校验和；***DLLPs*（数据链路层数据包，*Data Link Layer Packets*）**处理链路确认（***ACKs***）与流控。***MPS*（最大载荷大小，*Max Payload Size*）**限制单个 TLP 可容纳多少有效载荷字节，而 ***MRRS*（最大读请求大小，*Max Read Request Size*）**限制单次读请求可请求多少数据。头部的每 4 个字节称为一个 ***DWORD***。
* ***MMIO*、*DMA* 与 *H2D* / *D2H*：** ***MMIO*（内存映射 I/O，*Memory-Mapped I/O*）**允许 CPU 通过向特殊物理地址写入数据来向设备发送小型控制命令（以 ***RTT*** 往返时间衡量）。对于批量数据，***DMA*（直接内存访问，*Direct Memory Access*）**使 GPU 的 ***Copy Engine*** 或存储控制器能够直接在 RAM 与设备之间搬运数 GB 数据，无需 CPU 逐字节拷贝。将数据从 CPU RAM 搬运到 GPU 显存称为 ***H2D*（*Host-to-Device*）**；搬回主机称为 ***D2H*（*Device-to-Host*）**。***Pinned memory***（锁页内存）是固定在物理地址上的主机 RAM，使 DMA 硬件可以安全地直接读写，从而启用异步传输（`cudaMemcpyAsync`），取代较慢的非锁页 `cudaMemcpy`。
* ***NVMe SSD* 与 *NAND Flash*：** ***NVMe*（非易失性内存主机控制器接口，*Non-Volatile Memory Express*）**是直接构建在 *PCIe* 之上的高速存储协议，取代了老式的 **SATA/AHCI** 磁盘接口。***SSD*（固态硬盘）**将数据存储在 ***NAND flash*** 单元中——高速 ***SLC***（1 bit/cell，常作写缓存）、标准 ***TLC***（3 bits/cell）或高密度 ***QLC***（4 bits/cell）——并受 ***LDPC ECC*** 保护。数据以 4 KB ***LBAs*（逻辑块地址，*Logical Block Addresses*）**编址，通过**提交队列条目（*SQEs*，*Submission Queue Entries*）**、**完成队列条目（*CQEs*，*Completion Queue Entries*）**以及 ***MSI-X*** 中断进行交互。**队列深度（*QD*，*Queue Depth*）**表示同时在途（in-flight）的 I/O 请求数，***IOPS*** 表示每秒 I/O 操作次数。***RAID-0*** 将数据条带化分布到多块 SSD 上以成倍提升带宽。
* ***Linux Page Cache*：** Linux 内核自动将空闲的主机 DDR5 RAM 用作近期读取过的 SSD 文件块的缓存。

### 5. 性能定律与 LLM 推理术语
* **延迟（*Latency*）vs. 吞吐量/带宽（*Throughput/Bandwidth*）与 *Little's Law*：** **延迟（$L$）**是单次操作完成所需的时间；**带宽（$B$）**是每秒通过管道的字节数。**利特尔法则（*Little's Law*）**（$\text{Concurrency} = B \times L$）证明了要使高带宽管道保持 100% 满载，必须同时有多少字节处于“在途（*in flight*）”状态。
* ***LLM*（大语言模型）、*Tokens*、*Weights* 与 *Logits*：** ***LLM*** 利用数十亿个学得的数值参数（称为**权重 *weights***），每次生成一个 ***token***（词元）。每一步中，模型都会输出 ***logits***（覆盖整个 *token* 词表的原始未归一化概率分数）。**语法受限解码（*Grammar-constrained decoding*）**应用**词表位掩码（*vocabulary bitmask*）**将无效 *token* 置零（例如用于强制生成合法的 JSON）。
* ***Prefill*、*Decode* 与 *TTFT*：** 并行处理用户输入提示词（*prompt*）的阶段称为 ***Prefill***；逐个生成输出 *token* 的阶段称为 ***Decode***。***TTFT*（首字延迟，*Time To First Token*）**是用户看到第一个生成 *token* 前等待的时间，是一项关键的 ***SLA*（服务等级协议，*Service-Level Agreement*）**指标。
* ***KV Cache*、*GQA* 与 `head_dim`：** 在生成过程中，LLM 会缓存过去 *token* 的中间 **Key 与 Value（*KV*）**注意力张量，从而避免重复计算。***GQA*（分组查询注意力，*Grouped-Query Attention*）**通过在多个查询头之间共享 KV 头（每个头的维度为 `head_dim`）来减小 *KV Cache* 体积。
* ***MoE*（混合专家模型，*Mixture of Experts*）：** 一种 LLM 架构，每个 *token* 仅激活一小部分专用子网络（“专家 *experts*”），而非整个模型的全部权重。
* ***KEDA* 与 *Ray Serve*：** Kubernetes/分布式**自动扩缩容（*autoscaling*）**工具，按需拉起新的 GPU 推理 *pod*——其中冷启动速度直接受限于 SSD 与 *PCIe* 的权重加载耗时。

---

## 1. 第一性原理：为何内存主导计算

在 PyTorch 中，写下 `y = x @ W` 或调用 `model.to("cuda")` 看起来像是一个单一、均匀的操作。然而在底层，现代服务器硬件具有极其剧烈的不对称性：**执行算术运算极其廉价且迅速，而把数字搬运到算术单元则既缓慢又耗能**。

算术逻辑单元（*ALU*）和 GPU *Tensor Cores* 直接位于 *silicon die* 内部，并随晶体管密度提升而扩展（摩尔定律）。相比之下，将电信号发送到硅片*之外*——穿过微小的封装引脚、穿过玻璃纤维印刷电路板（*PCB*）上的铜走线、再穿过 *PCIe* 金手指连接器——受制于寄生电容、信号完整性（高频噪声）、有限的引脚数量以及电信号在铜中的物理传播速度（在 FR-4 PCB 介电材料中约为 ~$15\text{ cm/ns}$）。

因此，**数据搬运在时间和能量上的开销比算术运算高出数个数量级**：

* 在 5nm–7nm 工艺芯片上，一次 FP16 乘加运算（*MAC*，$a \times b + c$）仅消耗 **~0.2–0.9 pJ** 能量，并在 **1 个时钟周期**（~0.25–0.5 ns）内完成。
* 从片外 DDR5 DRAM（系统 RAM）读取该操作数则消耗 **~300–600 pJ**，耗时 **70–100 ns**（相当于 ~300–400 个 CPU 时钟周期，在此期间运算单元只能空等）。
* 从 NVMe SSD 读取该操作数则会消耗**数微焦**（数百万皮焦）能量，并耗时 **10–80 $\mu$s**（~50,000–300,000 个 CPU 时钟周期）。

为了弥合计算速度与存储延迟之间这 5 个数量级的鸿沟，计算机体系结构构建了严格的**内存层级（*memory hierarchy*）**：一个由容量逐级增大、速度逐级变慢的内存层构成的塔式结构。这一层级之所以能够奏效，完全依赖于真实程序普遍展现出的**时间局部性（*temporal locality*）**（如果代码现在读取了某个张量元素或循环计数器，不久后大概率会再次读取它）与**空间局部性（*spatial locality*）**（如果代码读取了 `tensor[i]`，下一步大概率会读取 `tensor[i+1]`）。硬件通过将最近使用的数据及其邻近数据保留在紧邻 ALU 的极小、超高速片上 ***SRAM caches*** 中，自动利用这两种局部性。

---

## 2. 内存层级的定量剖析

下表列出了代表现代服务器平台（例如双路 AMD EPYC Genoa/Turin 或 Intel Xeon Emerald/Granite Rapids 搭配 PCIe Gen4/Gen5 GPU 和 NVMe 硬盘）的具体硬件指标。从上到下阅读时，请注意其中的根本权衡：**容量增长了 9 个以上数量级（从 KB 到 TB），而延迟恶化了 5 个数量级（从亚纳秒到数十微秒），同时带宽急剧萎缩**。

同时请注意最右侧一列——**管理方式 / 传输单元（*Management / Unit of Transfer*）**。在 Python 或 PyTorch 中，你习惯以单个 `float32`（4 字节）或任意张量切片来思考。但硬件绝不会在片外总线上一次只搬运 4 个字节——它总是以固定大小的块（64 字节 *cache lines*、4 KB 操作系统 *pages* 或 128 KB SSD 突发块）为单位移动数据，以此摊销控制开销。

| 层级 | 典型容量 | 访问延迟（周期数 / 挂钟时间） | 持续带宽 | 管理方式 / 传输单元 |
| :--- | :--- | :--- | :--- | :--- |
| **CPU 架构寄存器（*Registers*）** | ~1–4 KB（16–32 个 GPRs + 32 个 AVX-512 ZMMs = ~2.2 KB；由 ~200–300+ 物理 PRF 条目支撑） | 0–1 周期（~0.2–0.3 ns @ 3.5–4.5 GHz） | 跨核心聚合 >20–50 TB/s | 编译器 / 硬件寄存器重命名；4–64 字节 |
| **L1 缓存（*L1i* + *L1d*）** | 每核 32–64 KB（指令/数据分离） | 3–5 周期（~0.8–1.4 ns） | 每核 ~200–400 GB/s | 硬件管理；**64 字节 *cache line*** |
| **L2 缓存** | 每核 512 KB – 2 MB（私有） | 12–16 周期（~3.5–5 ns） | 每核 ~100–200 GB/s | 硬件管理；64 字节 *cache line* |
| **L3 缓存（*LLC*）** | 32 MB – 384+ MB（按 CCD/*socket* 共享；搭配 3D V-Cache 可达 >1 GB） | 40–80 周期（~12–25 ns） | 聚合 ~400–1,200+ GB/s | 硬件管理（*ring/mesh* 互联）；64 字节 *cache line* |
| **DDR5 系统 RAM（*Local NUMA*）** | 每 *socket* 128 GB – 4+ TB | ~250–350 周期（**70–100 ns**；*row-hit* ~14–20 ns，*row-miss* ~100+ ns） | **~300–460 GB/s**（8–12 通道 DDR5-4800/5600） | 硬件内存控制器 + OS *Pages*（4 KB / 2 MB） |
| **DDR5 系统 RAM（*Remote NUMA*）** | 远端 *socket* 容量 | ~450–750 周期（**140–220 ns**） | **~64–128 GB/s**（受限于 *UPI* / *xGMI*） | 跨 *socket* 互联总线 |
| **PCIe Gen4 x16 总线** | 互联通道（CPU Root Complex $\leftrightarrow$ GPU/NIC） | ~0.8–1.5 $\mu$s RTT（MMIO/DMA 描述符） | 理论 **31.51 GB/s**（持续 DMA ~25–28 GB/s） | *TLP* 数据包（128B–512B *MPS*） |
| **PCIe Gen5 x16 总线** | 互联通道（CPU Root Complex $\leftrightarrow$ GPU/NIC） | ~0.7–1.2 $\mu$s RTT | 理论 **63.02 GB/s**（持续 DMA ~50–56 GB/s） | *TLP* 数据包（128B–512B *MPS*） |
| **NVMe SSD（PCIe Gen4 / Gen5 x4）** | 每盘 1 TB – 61+ TB | **10–80 $\mu$s**（SLC 缓存 ~10 $\mu$s；TLC NAND 读取 ~25–75 $\mu$s） | **~7 GB/s**（Gen4 x4）/ **~14 GB/s**（Gen5 x4） | 4 KB 逻辑块（*LBA*），128 KB–1 MB 顺序突发 |

```mermaid
flowchart TD
    CPU["CPU Core 执行单元 (0.25 ns 时钟)"]
    REG["架构与物理 Registers (~2 KB, 0-1 cycle, >20 TB/s)"]
    L1["L1d / L1i Cache (每核 32-64 KB, ~1 ns, ~300 GB/s/core)"]
    L2["L2 私有 Cache (每核 1-2 MB, ~4 ns, ~150 GB/s/core)"]
    L3["L3 共享 Last-Level Cache (32-384 MB, ~15 ns, ~800 GB/s)"]
    MC["集成内存控制器 (IMC)"]
    DDR5["DDR5 Local RAM (8-12 通道, 70-100 ns, 300-460 GB/s)"]
    NUMA["远端 Socket DDR5 via UPI / xGMI (140-220 ns, 64-128 GB/s)"]
    RC["PCIe Root Complex (Gen4/Gen5)"]
    NVME["NVMe SSD x4 (10-80 us, 7-14 GB/s)"]
    GPU["GPU via PCIe x16 (Gen4 ~26 GB/s, Gen5 ~54 GB/s) -> HBM3e (3-5 TB/s)"]

    CPU --> REG
    REG --> L1
    L1 --> L2
    L2 --> L3
    L3 --> MC
    MC --> DDR5
    MC -.->|"跨 Socket 跳数"| NUMA
    L3 --> RC
    RC --> NVME
    RC --> GPU
```

---

## 3. CPU 缓存与 64 字节 *Cache Line* 机制

当你的代码从 NumPy 数组或 PyTorch CPU 张量中读取单个 4 字节 `float32` 时，CPU **并不会**只从 RAM 中提取 4 个字节。在硬件缓存中追踪单个字节所需的地址元数据（“*tags*”）甚至会比实际存储的数值还要大。相反，x86-64 和服务器 ARM64 CPU 以固定的 **64 字节块**管理缓存内存，称为 ***cache lines***（注：Apple Silicon M 系列芯片使用 128 字节 *cache lines*）。一条 64 字节的 *cache line* 可以同时容纳 16 个 `float32` 值或 32 个 `bf16` 值——这就是为什么沿着行主序张量的最后一维连续遍历（`x[i, :]`）会比跨列跳跃遍历（`x[:, j]`）快出几个数量级。

### 3.1 物理地址分解

为了在不逐槽扫描的情况下判断所请求的内存地址是否已经位于 L1d 缓存中，硬件将每个 64 位物理地址拆分为三个比特字段。对于 64 字节的 *cache line*，最低 6 位指定行内的字节偏移（$2^6 = 64$）：

$$\text{Physical Address} = [\underbrace{\text{Tag}}_{\text{remaining upper bits}} \mid \underbrace{\text{Set Index}}_{\log_2(\text{Sets})\text{ bits}} \mid \underbrace{\text{Byte Offset}}_{6\text{ bits}}]$$

考虑一个经典的 **32 KB、8 路组相联 *L1d cache***（64 字节行，即缓存被划分为多个“组 *sets*”，每组可容纳 8 个候选 *cache lines*）：
* 总行数：$\frac{32,768}{64} = 512$ 行。
* 组数：$\frac{512}{8\text{-way}} = 64$ 组 $\implies$ 需要 6 比特作为 *Set Index*（第 6–11 位）。
* *Offset* 比特：6 比特（第 0–5 位）。
* 注意第 0–11 位（$6 + 6 = 12$ 比特 = 4 KB）完全落在一个 **4 KB 虚拟内存页**之内！由于虚拟到物理地址的翻译只会改变高位页号比特（第 12 位及以上），而保持 `[11:0]` 位不变，因此 L1d 可以采用 ***VIPT*（虚拟索引、物理标签）**设计：硬件使用虚拟地址比特 `[11:6]` 索引 L1 组，同时**并行**进行物理 *tag* `[47:12]` 的 TLB 查找，从而在 L1 命中时完全隐藏地址翻译延迟。

### 3.2 发生 *Cache Miss* 时会发生什么

当所请求地址的 *tag* 在 L1d、L2 和 L3 中均未找到时，就会发生 ***cache miss***，硬件随即触发多步恢复序列：

1. **合并填充（*Coalesced Fill* / 关键字优先 *Critical-Word-First*）：** 如果核心读取偏移量 24 处的 4 字节并发生 L1/L2/L3 未命中，内存控制器会从 RAM 抓取**整个 64 字节对齐的块**（`addr & ~0x3F`）。DDR5 每次事务突发传输 64 字节（在 DDR5 中，每个子通道宽 32 比特 + 8 比特 ECC，突发长度为 16，每个独立子通道恰好传输 $32\text{ bits} \times 16 / 8 = 64\text{ bytes}$！）。所请求的 8 字节字会立即前递给核心（“*critical word first*”），使停顿的指令得以恢复执行，同时其余 56 字节填充进 *Line Fill Buffer*（*LFB*）。
2. **空间利用率惩罚：** 由于每次未命中无论你实际使用多少字节都会传输 64 字节，内存布局直接决定了有效带宽。如果一个设计不佳的调度器扫描一个 128 字节结构体的数组，却只读取每个结构体中单个 4 字节的 `status` 标志，那么 **96.875% 的已抓取 DRAM 带宽都被浪费了**（每 64 字节仅用到 4 字节，若跨步更大则每 128 字节仅用到 4 字节）。这正是 **结构体数组拆分（*SoA*, *Structure-of-Arrays*）**布局——将每个字段存放在各自连续的数组中，就像列式 DataFrame 或 PyTorch 张量那样——远胜于 **结构体数组（*AoS*, *Array-of-Structures*）**布局的硬件根源。
3. **硬件预取器（*Hardware Prefetchers*）：** 每个核心内部的流式与跨步预取器会观察连续的 L1/L2 未命中（例如 `addr`、`addr+64`、`addr+128`），并在程序执行**之前**推测性地发出 DRAM 读请求，从而隐藏 80 ns 的延迟。相反，**指针追踪（*pointer chasing*）**——沿着散布在堆内存中的地址跳转，例如遍历 Python 字典组成的 `list`、链表或不平衡树——是不可预测的，会彻底击穿硬件预取器，使每一跳都暴露完整的 ~80–100 ns DRAM 延迟。
4. **一致性协议（*MESI* / *MOESI*）：** 每个核心的私有 L1/L2 缓存以 **64 字节粒度**在所有核心之间维护单一、一致的内存视图。Core 0 对单个字节的写入，都需要通过 ***RFO*（*Read-For-Ownership*）**使 Core 1–63 中该整条 64 字节缓存行失效；如果线程共享相邻的变量，就会引发剧烈的延迟尖峰（**伪共享 *false sharing***，详见 [04 — 热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md)）。
5. **非临时存储（*Non-Temporal Stores*）：** 当拷贝数 GB 模型权重或将 CPU 近期不会再读取的大型缓冲区清零时，普通写入会污染 L1/L2/L3 缓存（RFO 会先将旧的 64B 行从 RAM 拉入缓存仅仅为了覆盖它，同时逐出热点数据）。非临时指令（`MOVNTDQ` / `VMOVNTDQ`）完全绕过缓存，将写入缓冲在**写合并（*Write-Combining*, *WC*）缓冲区**中，并将完整的 64B 行直接刷回 RAM。

---

## 4. DDR5 RAM 物理特性与带宽计算

DDR5（*Double Data Rate 5*）在时钟信号的上升沿和下降沿同时传输数据。市场标称速度——例如 **DDR5-4800** 或 **DDR5-6400**——是以 **MT/s（*Megatransfers per second*）**而非 MHz 衡量的（实际的 I/O 时钟频率只有一半：2400 MHz 或 3200 MHz）。

### 4.1 理论峰值带宽公式

每个 DDR5 DIMM 通道提供一条 **64 位（8 字节）数据总线**（内部拆分为两个独立的 32 位子通道，以提升 64 字节 *cache-line* 请求的并发性）：

$$\text{Peak Bandwidth} = \text{Transfer Rate (MT/s)} \times 8\text{ bytes/channel} \times N_{\text{channels}}$$

具体服务器配置示例：
* **单通道 DDR5-4800：** $4.8 \times 10^9 \times 8\text{ B} = \mathbf{38.4\text{ GB/s}}$。
* **8 通道 Intel Xeon（DDR5-5600）：** $5.6 \times 10^9 \times 8 \times 8 = \mathbf{358.4\text{ GB/s}}$ 理论值（持续 *STREAM Triad* 实测约 ~270–300 GB/s）。
* **12 通道 AMD EPYC Genoa（DDR5-4800）：** $4.8 \times 10^9 \times 8 \times 12 = \mathbf{460.8\text{ GB/s}}$ 理论值（持续实测约 ~360–390 GB/s）。

### 4.2 DRAM 行缓冲区机制（为何随机访问很慢）

与 *SRAM*（行为类似于扁平查找表）不同，*DRAM* 将每个比特存储在微型电容中，读取时电容电量会略微泄放。为了读取单条 64 字节 *cache line*，内存控制器必须先将一整行 **8–16 KB 的行（*row*）**复制到一排**感测放大器（*sense amplifiers*）**（称为 ***row buffer***）中，将微弱的电容电压放大为干净的 0 和 1。

因此，DRAM 芯片按层级组织为 **Channels $\rightarrow$ Ranks $\rightarrow$ Bank Groups $\rightarrow$ Banks $\rightarrow$ 2D Rows（Pages，通常 8–16 KB）$\times$ Columns**。根据目标行是否已经在感测放大器中打开，读取会走两条截然不同的路径：
1. ***Row-Buffer Hit*（行缓冲区命中）：** 目标行已经在 *bank* 的感测放大器中打开（常见于顺序张量扫描）。只需发出 `CAS`（列地址选通，`tCL`）即可选中目标列：**~14–20 ns**。
2. ***Row-Buffer Miss*（关闭/冲突）：** 当前打开的是另一行。内存控制器必须先将旧行写回其电容（`PRECHARGE`，`tRP`），再将新行打开至感测放大器（`ACTIVATE`，`tRCD`），然后才读取列（`tCL`）：DRAM 内部耗费 **~45–60 ns** + 内存控制器排队 + PHY/*uncore* 穿越 = CPU 核心观测到的 **70–100 ns**。

---

## 5. PCIe Gen4 / Gen5 带宽与协议开销

当你在 PyTorch 中调用 `tensor.to("cuda")` 时，张量从系统 DDR5 RAM 出发，经过 CPU 的 **Root Complex（*RC*）**，穿过主板上的 ***PCIe*（*Peripheral Component Interconnect Express*）**插槽，进入 GPU 显存。*PCIe* 是一种**点对点、全双工串行互联总线**：为了避免高速下多根并行导线之间的时序偏斜（*skew*），PCIe 不采用 64 根线并行传输，而是通过 $N$ 对称为 ***lanes*** 的独立双向导线（x1、x4、x8、x16）以数千兆赫兹速率串行发送比特。

### 5.1 GT/s、编码开销（`128b/130b`）与原始链路带宽

原始信号速率以 **GT/s（*Gigatransfers per second*）**表示——即每条 *lane* 每秒传输的原始比特数，其中*包含*物理层线路编码开销。由于 *PCIe* 不会在数据线旁单独发送一根时钟线，接收端必须直接从数据流本身的电压跳变中恢复时钟时序；如果出现连续长串的 `0` 或 `1`，接收端时钟就会漂移。线路编码保证了频繁的电平跳变：

* **PCIe Gen1 / Gen2** 使用 `8b/10b` 编码（20% 开销：每 8 比特载荷需发送 10 比特）。
* **PCIe Gen3、Gen4 与 Gen5** 使用 **`128b/130b` 编码**：每 128 比特载荷前附加一个 2 比特同步头（`01` 表示数据块， `10` 表示有序集），以确保时钟恢复与直流平衡（*DC balance*）。
  $$\text{Line Coding Efficiency} = \frac{128}{130} \approx \mathbf{98.46\%} \quad (\text{1.538\% 开销})$$
* *（注：PCIe Gen6 转向 64 GT/s 的 PAM4 信号，采用固定 256 字节 FLIT 帧，携带 242B 载荷 + 6B TLP/DLP + 8B CRC/FEC，FLIT 效率约 ~94.5%，x16 单向带宽约 ~121 GB/s。）*

每条 *lane* 及 x16 插槽的精确单向原始载荷带宽如下：

| PCIe 代际 | 信号速率 | 编码方式 | 单向 / *Lane* | 单向 x16 理论值 | 典型持续 x16 DMA 载荷 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PCIe Gen3** | 8.0 GT/s | 128b/130b | $0.985\text{ GB/s}$ | $15.75\text{ GB/s}$ | ~12–13 GB/s |
| **PCIe Gen4** | 16.0 GT/s | 128b/130b | $1.969\text{ GB/s}$ | **$31.51\text{ GB/s}$** | **~25–28 GB/s** |
| **PCIe Gen5** | 32.0 GT/s | 128b/130b | $3.938\text{ GB/s}$ | **$63.02\text{ GB/s}$** | **~50–56 GB/s** |

PCIe Gen5 x16 的计算验证：
$$\text{BW}_{\text{Gen5 x16}} = 16\text{ lanes} \times \frac{32 \times 10^9\text{ bits/s}}{8\text{ bits/byte}} \times \frac{128}{130} = 64 \times 0.984615 = \mathbf{63.015\text{ GB/s}}$$

### 5.2 为何实际 DMA 带宽约为理论值的 ~85–88%

即使经过 `128b/130b` 编码，PCIe 传输数据时仍需封装在 ***TLPs*（事务层数据包）**和 ***DLLPs*（数据链路层数据包）**中：
* 每个 TLP 都会增加 **12–16 字节的 TLP 头部**（32 位/64 位寻址占用 3–4 个 DWORD）+ **2 字节序列号** + **4 字节 LCRC** + **2 字节帧定界** = **20–24 字节数据包开销**。
* **最大载荷大小（*MPS*, *Max Payload Size*）：** 在 BIOS/OS 枚举阶段由 *Root Complex* 与 GPU/NVMe 协商确定（常见为 **256 字节**或 **512 字节**，但在配置不当的平台上有时会被限制在 128B！）。
  * 当 `MPS = 256B` 且数据包开销为 24B 时：$\frac{256}{256 + 24} = 91.4\%$。结合 `128b/130b`（$0.9846$），峰值线路效率为 $0.914 \times 0.9846 = 90.0\% \implies 64 \times 0.90 = 57.6\text{ GB/s}$，再加上流控 ACK DLLP 与根复合体周转开销，持续 *throughput* 降至 **~50–56 GB/s**。
  * 当 `MPS = 128B`（一种常见的隐蔽 BIOS 错误配置）时：在计入 DLLP/周转之前效率就只有 $\frac{128}{128 + 24} = 84.2\%$，会悄无声息地将实际 H2D 带宽拉低至 Gen5 约 ~45 GB/s 或 Gen4 约 ~21 GB/s。
* **PCIe Switch / Root Complex 拓扑：** 如果两张 GPU 或一块 NVMe 硬盘与一张 GPU 共享同一个上游 PCIe switch 端口或 Root Complex 链路，并发流量就会争抢同一组 *lanes*。你可以通过以下命令检查协商后的链路速度、宽度与 MPS：
  ```bash
  sudo lspci -vvv -s 0000:c1:00.0 | grep -E "LnkCap:|LnkSta:|MaxPayload|MaxReadReq"
  ```

---

## 6. NVMe 存储物理特性

*NVMe*（*Non-Volatile Memory Express*）直接挂载到 PCIe *lanes* 上（通常为 **PCIe x4**，企业级插卡偶尔为 x8），用多达 **64,000 个提交/完成队列**取代了传统 SATA/AHCI 的单队列 32 条命令限制，每个队列在直接映射到 CPU 核心的无锁环形缓冲区（*ring buffers*）中可支持 **64,000 条命令**。

* **带宽上限：**
  * PCIe Gen4 x4 NVMe：理论值 $7.88\text{ GB/s}$，实际顺序读取 **~7.0–7.4 GB/s**。
  * PCIe Gen5 x4 NVMe：理论值 $15.75\text{ GB/s}$，实际顺序读取 **~13.8–14.5 GB/s**。
* **延迟特征：**
  * NAND 闪存单元感测 + ECC（*LDPC*）解码对 TLC NAND 耗时 **~25–75 $\mu$s**（QLC 则 >100 $\mu$s）；控制器 SLC 写缓冲可在 **~10–15 $\mu$s** 内返回写入确认。
  * **队列深度（*QD*）敏感性：** 在 `QD=1` 且使用 4 KB 随机读取时，一块 50 $\mu$s 延迟的硬盘仅能提供 $\frac{1}{50\times 10^{-6}} = 20,000\text{ IOPS} \approx \mathbf{80\text{ MB/s}}$——不到其 14 GB/s 标称带宽的 1%！要达到峰值顺序带宽，必须使用大块 I/O（128 KB–1 MB）以及深度的异步队列。

---

## 7. 访问延迟 vs. 吞吐量与 *Little's Law*

工程师常常混淆**延迟（*latency*）**（单次操作完成的时间，$L$）与**吞吐量/带宽（*throughput/bandwidth*）**（每秒传输的字节速率，$B$）。一个系统完全可能同时拥有极差的延迟与极高的带宽：高速公路上一辆装满 NVMe 硬盘的卡车延迟高达 10 小时，但它每天仍能交付数 PB 的数据。

**利特尔法则（*Little's Law*）**给出了连接带宽、延迟以及打满任何硬件链路所需的**并发量（在途字节数，*bytes in flight*）**之间的精确数学桥梁：

$$\text{Concurrency (Bytes in Flight)} = \text{Bandwidth (Bytes/s)} \times \text{Latency (s)}$$

为了达到某条总线或内存层级 100% 的带宽，请求方必须让至少 $B \times L$ 字节同时处于挂起（流水线化）状态存在于硬件队列中。如果你的代码发出一次读取、等待它完成、然后再发出下一次读取（同步执行），那么无论总线有多宽，带宽都会塌缩为 $\frac{\text{Request Size}}{L}$——这正是 PyTorch `DataLoader(num_workers=0)` 会让 GPU 饥饿，而 `num_workers=8` 配合 `pin_memory=True` 能让流水线保持满载的同一物理原因。

### 具体的 *Little's Law* 计算

1. **为什么 1 个 CPU 核心无法打满 DDR5：**
   * 假设 12 通道 DDR5 在 $L = 90\text{ ns}$ 延迟下提供 $B = 400\text{ GB/s}$ 带宽：
     $$\text{In-Flight Bytes} = 400 \times 10^9\text{ B/s} \times 90 \times 10^{-9}\text{ s} = \mathbf{36,000\text{ bytes}} = \mathbf{562.5\text{ cache lines (64B)}}$$
   * 单个现代 x86 核心通常只有 **10 到 16 个行填充缓冲区（*LFBs* / *MSHRs*）**来追踪未完成的缓存未命中。即使所有 16 个 LFB 同时满载，单核的最大 DDR5 带宽也受限于：
     $$B_{\text{1 core}} \le \frac{16 \times 64\text{ bytes}}{90\text{ ns}} = \frac{1024\text{ B}}{90 \times 10^{-9}\text{ s}} \approx \mathbf{11.4\text{ GB/s}}$$
   * **结论：** 你需要 **~35 个以上活跃核心**（或跨核心的硬件预取器 + 非阻塞流）才能打满一套 400 GB/s 的 DDR5 子系统！

2. **打满 PCIe Gen5 x4 NVMe：**
   * $B = 14\text{ GB/s}$，$L = 60\text{ }\mu\text{s}$：
     $$\text{In-Flight Bytes} = 14 \times 10^9 \times 60 \times 10^{-6} = \mathbf{840\text{ KB}}$$
   * 若采用 4 KB 读取，你需要 $\frac{840\text{ KB}}{4\text{ KB}} = \mathbf{210\text{ 个并发 I/O}}$ 的队列深度。若采用 128 KB 顺序读取，你只需要 $\text{QD} \ge \mathbf{7}$。

3. **打满 PCIe Gen5 x16 GPU DMA：**
   * $B = 55\text{ GB/s}$，$L = 1.2\text{ }\mu\text{s}$：
     $$\text{In-Flight Bytes} = 55 \times 10^9 \times 1.2 \times 10^{-6} = \mathbf{66\text{ KB}}$$
   * 逐 *token* 的小数据搬运（例如通过同步 `cudaMemcpy` 发送一个 4 字节的 *token ID* 或 4 KB 的激活值切片）永远无法填满 66 KB 的流水线——它们是 **100% 延迟受限（*latency-bound*）**的（无论 Gen4 还是 Gen5，每次调用都需要 ~1–5 $\mu$s）。只有批量传输（>1–4 MB）才是**带宽受限（*bandwidth-bound*）**的。

---

## 8. 执行时间线：*Cache Hit* vs. *DDR5 Miss* vs. *NVMe-to-GPU* 传输

下面的时序图对比了三种典型场景下的精确硬件交互：*L1d* 命中（~1 ns）、本地 DDR5 未命中（~85 ns）以及冷态 NVMe 到 GPU 的权重加载（每块 ~100 $\mu$s+）。

```mermaid
sequenceDiagram
    autonumber
    participant Core as "CPU Core"
    participant L1 as "L1d Cache (VIPT)"
    participant L3 as "L3 Shared Cache"
    participant IMC as "DDR5 内存控制器"
    participant RC as "PCIe Root Complex"
    participant NVMe as "NVMe SSD"
    participant GPU as "GPU Copy Engine"

    Note over Core,L1: 情况 1 - L1d Cache 命中 (~1 ns)
    Core->>L1: 读取 8B (VIPT 索引 + TLB tag 检查)
    L1-->>Core: 4 周期内返回字数据 (~1 ns)

    Note over Core,IMC: 情况 2 - L1/L2/L3 未命中并访问 DDR5 (~85 ns)
    Core->>L1: 读取 8B (Miss，分配 LFB 条目)
    L1->>L3: 查找 64B cache line (Miss, ~15 ns)
    L3->>IMC: 发出 64B 读请求
    IMC->>IMC: PRECHARGE + ACTIVATE + CAS (~55 ns)
    IMC-->>L1: 流式返回 64B 行 (关键字优先)
    L1-->>Core: 解除停顿指令阻塞 (总计 ~85 ns)

    Note over Core,GPU: 情况 3 - 冷态 NVMe 权重加载至 GPU VRAM
    Core->>RC: 通过 MMIO doorbell 提交 NVMe Read SQE
    RC->>NVMe: PCIe TLP 读请求
    NVMe->>NVMe: NAND flash 感测 + LDPC ECC (25-75 us)
    NVMe->>RC: DMA 将 128 KB 块写入主机 DDR5 Page Cache
    RC-->>Core: MSI-X 完成中断 / 轮询 CQE
    Core->>GPU: 入队 cudaMemcpyAsync H2D DMA 描述符
    GPU->>RC: 发出 PCIe Memory Read TLPs (MRRS=512B-4KB)
    RC->>IMC: 获取 pinned 主机 RAM 缓存行
    IMC-->>GPU: 以 ~26-54 GB/s 将 TLP 完成包流式写入 HBM
```

---

## 9. 对 LLM 推理的直接影响

### 9.1 模型权重加载与自动扩缩容冷启动
以 BF16 精度部署一个 **Llama-3 70B** 模型（**140 GB** 权重）为例：
* **来自单块 PCIe Gen4 x4 NVMe（7.0 GB/s）：** 物理耗时下限 = $\frac{140\text{ GB}}{7.0\text{ GB/s}} = \mathbf{20.0\text{ 秒}}$，这仅仅是磁盘读取时间（尚未计入张量反序列化或 H2D 拷贝！）。
* **来自 RAID-0 4x Gen5 NVMe（~50 GB/s）或温热 *Linux Page Cache*：** 磁盘读取降至 **0–2.8 秒**。
* **通过 PCIe Gen4 x16（~26 GB/s）vs. Gen5 x16（~54 GB/s）传输到 GPU：** 若使用 ***pinned memory***，H2D 传输在 Gen4 上耗时 **5.4 秒**，在 Gen5 上耗时 **2.6 秒**（未锁页的 `cudaMemcpy` 会停滞在 ~10–14 GB/s，将 H2D 拉长到 **10–14 秒**）。
* 对于 *serverless*/自动扩缩容 GPU *pod*（*KEDA* / *Ray Serve*），*PCIe* 代际、NVMe 条带化以及主机暖缓存直接决定了冷启动 *SLA* 是 5 秒还是 45 秒。

### 9.2 *KV-Cache Offloading* 与 *MoE* 中的 H2D / D2H 传输
假设一个长上下文推理引擎为 70B *GQA* 模型（8 个 KV 头、80 层、`head_dim=128`、BF16 $\implies$ **每个 *token* 327.68 KB**）卸载或恢复 *KV Cache* 块：
* 卸载或恢复一个 **32,768 *token* 的上下文**需要搬运 $32,768 \times 327.68\text{ KB} = \mathbf{10.74\text{ GB}}$。
* 通过 **PCIe Gen4 x16（~26 GB/s）**：耗时 **413 ms**（几乎半秒的 *TTFT*！）。
* 通过 **PCIe Gen5 x16（~54 GB/s）**：耗时 **199 ms**。
* 如果引擎不慎使用了非锁页主机缓冲区或遭遇跨 *NUMA* 跳数，有效带宽会跌至 **~10 GB/s**，将这次恢复拉长到 **1.07 秒**；若未在异步 *CUDA copy stream* 上与计算重叠，更会直接卡死 GPU *decode* 循环。
* 同理，**CPU 卸载的 *MoE***（每个 *token* 都从 DDR5 向 GPU 流式传输激活的专家权重）严格受限于 *PCIe* 带宽：通过 PCIe Gen5 x16 每个 *token* 流式传输哪怕区区 10 GB 的激活专家权重，就会将 *decode* 速度限制在 **<5.4 tokens/s**（$\sim 185\text{ ms/token}$），完全独立于 GPU *Tensor Cores* 本身有多快。

### 9.3 CPU 侧 *Hot Paths*（*Tokenization*、调度、*Logit* 处理）
*serving engine* 的 Python/C++/Rust 控制循环在相邻两次 GPU 迭代之间持续运行：
* 词表掩码（例如 FP32 精度下 128,256 *token* 词表的位掩码/*logits*，每个请求占用 **512 KB**）如果连续存储，可以轻松装入单个核心的 **L2/L3 缓存**（512 KB–32 MB）中。
* 然而，如果一个设计糟糕的 *grammar-constrained decoder* 在超过 50 MB 的堆对象之间追踪零散的指针树，就会跌出 L3 缓存，陷入 **80–100 ns 的 DDR5 未命中**，使每步 CPU 延迟暴增 10x–50x，并在 GPU 时间线上制造大量空闲气泡（*bubbles*）。

---

## 页面导航

* **上级：** [关卡 1 目录](./README.md)
* **下一篇：** [02 — 硬件执行模型](./02-hardware-execution-models.md)
