# 01 — 高速网络互联

> **页面导航：** [关卡 9 目录](./README.md) | **下一篇：** [02 — 分离式 Prefill/Decode 架构](./02-disaggregated-prefill-decode-architecture.md)

跨越众多图形处理器运行大型 AI 模型，需要在芯片与服务器之间以微秒级速度搬运海量数据。本文档阐明支撑多 GPU 推理保持高速与可预测性的物理互联架构、无损网络协议以及零拷贝软件机制。

---

## 核心概念与术语

下文按依赖顺序定义了本文使用的全部硬件组件、网络协议与软件原语：

### 1. LLM 推理与延迟指标
* **大语言模型（*LLM*）与推理（*Inference*）：** 一种训练用于逐个片段预测文本的 AI 模型；*inference* 指运行训练好的模型以回答用户提示词。
* ***Token*：** 模型处理或生成的最小文本单元（大致相当于四分之三个英文单词）。
* ***Transformer* 层、隐藏维度（$H$）与激活张量：** 现代 LLM 堆叠了数十个相同的 *Transformer layers*（例如 80 层）。在每一层内，每个 *token* 由一个长度为 $H$ 的数字向量表示，而一批此类向量构成了从一步操作传递到下一步操作的 *activation tensor*。
* ***FP16*（16 位浮点）：** 一种每值占 2 字节的紧凑数值格式（仅为标准 32 位浮点的一半大小），用于加速 AI 运算并削减显存/网络流量。
* ***Prefill* 与 *Decode*（自回归生成）：** 推理包含两个阶段。*Prefill* 并行处理用户输入提示词的所有 *token*。*Decode* 随后一次生成一个输出 *token*，并将每个新产生的 *token* 喂回作为下一步的输入（即 *autoregressive*）。
* ***KV Cache*（键值缓存）：** 为每个已处理 *token* 计算出的中间注意力向量（*Keys* 与 *Values*），保存在显存中以避免在每个 *Decode* 步重新计算。
* ***TTFT*、*ITL*、*SLO* 与 *P99*：** ***TTFT*（*Time to First Token*）** 是从发送提示词到第一个输出 *token* 抵达的延迟。***ITL*（*Inter-Token Latency*）** 是 *Decode* 期间相邻两个输出 *token* 之间的延迟。***SLO*（服务等级目标）** 是严格的延迟指标上限，通常在 ***P99***（第 99 百分位——即 99% 的请求必须快于该目标完成）上度量。

### 2. GPU 计算、显存与多 GPU 执行
* **GPU、*SM*、*Tensor Core* 与 *HBM*：** **GPU**（图形处理器）跨称为 ***SMs*（流式多处理器）**的计算单元并行执行数千个操作。每个 *SM* 内部有专为高速矩阵乘法设计的电路 ***Tensor Cores***。***HBM*（高带宽内存）**是直接封装在 GPU 芯片旁边的超高速堆叠内存。
* ***Compute-Bound* vs. *Memory-Bound* vs. *Communication-Bound*：** 当算术运算速度限制性能时负载为 *compute-bound*；当读写 *HBM* 限制性能时为 *memory-bound*；当在 GPU 或服务器之间搬运数据限制性能时为 *communication-bound*。
* **张量并行（*TP*）与混合专家模型（*MoE*）：** ***TP*** 将每层的权重矩阵切分到多张 GPU 上，使它们并行计算每一层的一部分。***MoE*** 仅将每个 *token* 路由至分布在不同 GPU 上的少数几个专用子网络（“*experts*”）。
* **集合通信（`AllReduce`、`ReduceScatter`、`AllGather`、`AllToAll`）：** 协调的多 GPU 通信操作。`AllReduce` 对每张 GPU 的局部张量求和并将完全相同的总和发回所有 GPU（通常实现为 `ReduceScatter`——求和并切分块——紧接收集全部块的 `AllGather`）。`AllToAll` 在每一对 GPU 之间交换各自独立的数据切片。
* **分离式 *Prefill*/*Decode*：** 将 *Prefill* 与 *Decode* 阶段隔离到不同的 GPU 资源池上互不干扰，并通过网络将计算出的 *KV Cache* 从 *Prefill* 池传输至 *Decode* 池。

### 3. 硬件总线、*PCIe* 与节点内 GPU 互联
* ***PCIe*（外设组件互连标准，*Gen5 x16*）：** 连接 CPU、GPU 与网卡的标准主板扩展总线。一条 *Gen5 x16* 插槽提供 16 条高速通道（单向 64 GB/s，即双向 128 GB/s）。
* ***CPU Root Complex*、*NUMA*、*UPI*/*xGMI* 与 *IOMMU*：** ***Root Complex*** 是管理 *PCIe* 流量的 CPU 硬件模块。多路服务器采用 ***NUMA*（非统一内存访问）**，其中每个 CPU 插槽拥有本地 **宿主机 DRAM（*DDR5*）**，并通过 ***UPI***（Intel）或 ***xGMI***（AMD）链路连接到其他插槽。***IOMMU*** 将设备内存地址翻译为物理 RAM 地址。
* ***TLP*、*BAR* / *BAR1*、*MMIO* 与 *ACS*：** *PCIe* 设备使用 ***TLPs*（事务层数据包）**进行通信。GPU 通过称为 ***BAR1*（基址寄存器 1）**的内存窗口向其他 *PCIe* 设备暴露其 *HBM*。***MMIO*（内存映射 I/O）**允许软件像写普通内存地址一样写入硬件控制寄存器。***ACS*（访问控制服务）**是一项 *PCIe* 隔离特性，它强制对等设备间的数据包上行至 *CPU Root Complex* 进行安全检查——若保持开启，会严重拖慢 GPU 到 *NIC* 的传输。
* ***NVLink*（4.0 / 5.0）与 *NVSwitch*（Gen3 / Gen4）：** NVIDIA 专有的高速 GPU 间互联（远快于 *PCIe*）。***NVSwitch*** 是服务器或机柜内部的专用交换芯片，将所有 GPU 直接互连在一起。
* ***GB200 NVL72* 与 `NVLink C2C`：** 一种机柜级系统，通过 *NVSwitch Gen4* 芯片将 72 颗 Blackwell GPU 联结成一个共享内存地址空间，并使用 `NVLink C2C`（芯片间互联）连接 Grace CPU 与 Blackwell GPU。
* ***SHARP*（可扩展分层聚合与归约协议）：** 嵌入在 *NVSwitch* 芯片内部的硬件逻辑，在数据包流经交换机途中完成 `AllReduce` 张量求和，直接将链路流量减半。

### 4. 网络物理层与数据中心拓扑
* ***NIC*（网卡）与 *Switch ASIC*：** ***NIC*** 是将服务器接入网络的硬件适配器（如 NVIDIA ConnectX）。***Switch ASIC*** 是网络交换机内部以线速转发数据包的定制硅芯片。
* ***SerDes*、*PAM4*、线速（*Line Rate*）、*FEC* 与有效载荷率（*Goodput*）：** ***SerDes***（串行器/解串器）将片上并行数据转换为经铜缆或光纤传输的高速串行信号。***PAM4*** 在每个电/光脉冲中编码 2 比特。***Line rate*** 是原始物理比特率；***FEC*（前向纠错）**添加冗余比特以在无需重传数据包的情况下修复误码；***goodput*** 是扣除 *FEC* 与包头后实际可用的应用数据速率。
* ***Leaf/Spine* 拓扑、*Rail-Optimized* 拓扑、对分带宽（*Bisection Bandwidth*）与超额订阅（*Oversubscription*）：** 大型集群采用两层交换机：***Leaf*** 交换机直连服务器，***Spine*** 交换机互连 *Leaf* 交换机。在 ***rail-optimized* 拓扑**中，每台 8-GPU 服务器的第 $i$ 块 *NIC* 插入第 $i$ 台 *Leaf* 交换机（“*Rail $i$*”），使得节点 A 上的 GPU $i$ 仅需经过单台交换机跳跃即可与节点 B 上的 GPU $i$ 通信，完全不触及 *Spine* 交换机。**对分带宽**是网络最坏对半切分下的总带宽；**超额订阅**意味着 *Spine* 上行链路总带宽小于服务器下行链路总带宽。

### 5. 有损 vs. 无损协议（*TCP/IP*、*InfiniBand*、*RoCEv2*）
* ***TCP/IP*、*POSIX Sockets*（`send`/`recv`）、系统调用（*Syscall*）、`sk_buff`、中断（*Interrupt*）与 *DMA*：** ***TCP/IP*** 是操作系统的标准网络协议栈。使用 ***POSIX sockets***（`send`/`recv`）的应用程序必须陷入操作系统内核（***syscall***）、将数据拷贝到内核 `sk_buff` 结构并处理 CPU **中断**。***DMA*（直接内存访问）**是允许 *NIC* 直接读写内存而无需 CPU 拷贝字节的硬件能力。
* ***InfiniBand*（*IB* — *HDR*、*NDR*、*XDR*）、虚拟通道（*Virtual Lanes*, *VL*）与基于信用的流控（`FCP`、`FCCL`、`CT`）：** ***InfiniBand*** 是一种无损高性能网络（*HDR* = 200 Gbps，*NDR* = 400 Gbps，*XDR* = 800 Gbps）。链路被划分为称为 **虚拟通道（*VLs*）**的独立逻辑信道。**基于信用的流控**防止缓冲区溢出：接收端通过链路层 **流控包（`FCP`）**通告可用的 64 字节缓冲区信用（`FCCL`），发送端追踪已发送信用（`CT`）并在溢出接收端前暂停发送。
* ***RoCEv2*（*RDMA over Converged Ethernet v2*）、*UDP/IP*、*CoS*、*DSCP/TC*、*Go-Back-N*、*BDP* 与 *RTT*：** ***RoCEv2*** 将 *InfiniBand* 传输层数据包封装在标准 ***UDP/IP*** 以太网帧（UDP 端口 4791）中，使 *RDMA* 得以在以太网交换机上运行。***CoS***（服务类别）与 ***DSCP/TC***（流量类别）按优先级标记数据包。标准以太网是*有损*的——若交换机缓冲区溢出则会丢包，ConnectX *NIC* 随即触发 ***Go-Back-N*** 恢复，丢弃并重传整个在途数据包窗口。***RTT*（往返时间）**是信号到达接收端再返回的时间；***BDP*（带宽延迟积）**即 $\text{link rate} \times \text{RTT}$（链路上“在途”的数据量）。
* ***PFC*（基于优先级的流控 — IEEE 802.1Qbb）、`XOFF`/`XON`、队头阻塞（*HoL Blocking*）与 *PFC* 死锁：** ***PFC*** 通过在交换机缓冲区超过 **`XOFF`** 水位线时发送 `PAUSE` 帧（并在降至 **`XON`** 以下时恢复），按优先级队列使以太网达到无损。如果慢速接收端暂停了交换机端口，该暂停会向后级联并阻塞不相关的健康数据流（**队头阻塞 / *HoL Blocking***），甚至形成环状僵死（***PFC* 死锁**）。
* ***ECN*、*WRED*、*DCQCN*、*CNP* 与大象流 vs. 老鼠流（*Elephant vs. Mice Flows*）：** ***ECN*（显式拥塞通知）**允许交换机在队列深度增长至 `K_min` 与 `K_max` 之间时（使用 ***WRED***，加权随机早期检测）在缓冲区溢出*前*标记 IP 包头（`CE = 11`）。***DCQCN*** 利用这些标记：接收端 *NIC* 向发送端 *NIC* 发回一个 ***CNP*（拥塞通知包）**，促使发送端在 *PFC* 触发前主动放慢硬件发送速率。**大象流（*Elephant flows*）**是巨型批量传输（如 *KV caches*），而**老鼠流（*mice flows*）**是微小的延迟敏感消息。

### 6. *RDMA Verbs*、内核旁路与 *GPUDirect RDMA*
* ***RDMA*（远程直接内存访问）与内核旁路（*Kernel-Bypass*）：** 允许一台服务器的 *NIC* 直接读写另一台服务器的内存，每次传输均绕过操作系统内核（***kernel-bypass***）与远端 CPU 的机制。
* **`libibverbs`、*PD*、`ibv_reg_mr`、`ibv_reg_dmabuf_mr`、`mlock`/`pin_user_pages`、*MTT*、`lkey` 与 `rkey`：** `libibverbs` 是 Linux 的标准 *RDMA* C 库。**保护域（*PD*）**隔离进程的 *RDMA* 资源。**内存注册**（`ibv_reg_mr` 或 `ibv_reg_dmabuf_mr`）将虚拟内存页锁定在物理 RAM 中（`mlock` / `pin_user_pages`）使操作系统无法移动它们，将虚实地址映射写入 *NIC* 的 ***MTT*（内存翻译表）**，并返回 **`lkey`**（授权本地 *NIC DMA*）与 **`rkey`**（与远端对等体共享以授权远程 *RDMA* 访问）。
* ***QP*（*SQ*, *RQ*）、*CQ*、*WQE*、*CQE*、`ibv_post_send`、`ibv_post_recv`、`ibv_poll_cq`、*Doorbell* 与 *UAR*：** **队列对（*Queue Pair*, *QP*）**将**发送队列（*SQ*）**与**接收队列（*RQ*）**环形缓冲区配对，而**完成队列（*CQ*）**记录已结束的操作。软件将描述传输的 ***WQE*（工作队列元素）**写入 *SQ*（`ibv_post_send`），并通过向 *NIC* 的 ***UAR*（用户访问区）**执行 *MMIO* 写入来敲响 ***Doorbell***。*NIC* 执行 *DMA* 传输并在 *CQ* 中写入一个 ***CQE*（完成队列元素）**，应用程序通过 `ibv_poll_cq` 检查它。
* **单边 vs. 双边 *Verbs*（`IBV_WR_SEND`、`RDMA_WRITE`、`RDMA_WRITE_WITH_IMM`、`RDMA_READ`）与 *IBGDA*：** 双边 `IBV_WR_SEND` 消耗目标端预先投递的接收缓冲区（`ibv_post_recv`）。单边 `RDMA_WRITE` 与 `RDMA_READ` 利用 `rkey` 直接读写远端地址，**零远端 CPU 参与**；`RDMA_WRITE_WITH_IMM` 额外向目标 *CQ* 投递一个 32 位立即数。***IBGDA*（*InfiniBand GPUDirect Async*）**允许 GPU 线程直接构建 *WQEs* 并敲响 *NIC* 门铃，完全无需宿主机 CPU。
* ***GPUDirect RDMA*（*GDR*）、宿主机中转弹跳（*Host-Staged Bouncing*）、`cudaMalloc`、`cudaMemcpy`、`nvidia-peermem` 与 `dma-buf`：** 没有 *GDR* 时，通过网络传输 GPU 显存需要 **宿主机中转弹跳**（先 `cudaMemcpy` 从 GPU *HBM* 拷贝到宿主机 DRAM，再由 *NIC DMA* 发出，接收端再反向拷贝一次）。***GDR*** 利用 `nvidia-peermem` 或 Linux `dma-buf` 将 GPU 的 *PCIe BAR1* 地址暴露给 *NIC*，使 *NIC* 直接往返 GPU *HBM* 执行 *DMA*。

---

## 1. 互联物理特性与 LLM 敏感度

在单 GPU PyTorch 推理中，执行速度受限于 GPU 乘矩阵的速度（*Prefill* 期间为 *compute-bound*）或将模型权重从 *HBM* 流式送入 *Tensor Cores* 的速度（*Decode* 期间为 *memory-bound*）。分布式 LLM 推理彻底改变了这一瓶颈：它将 GPU 执行转化为一个***communication-bound* 的系统问题**。

考察在 8 张 GPU 上使用张量并行（`TP=8`）的 PyTorch 模型。每个 *Transformer* 层将注意力与 *MLP* 权重矩阵切分到 8 张 GPU 上，每张 GPU 算出形状为 `[B, H]` 的局部输出张量。在任何 GPU 能够执行下一个 *LayerNorm* 或残差连接之前，全部 8 张 GPU 必须通过 `AllReduce` 集合通信将它们的局部 `[B, H]` 张量求和——这是一个硬同步屏障。每 *Transformer* 层包含 2 次 `AllReduce` 屏障，一个 80 层的模型每生成一个 *token* 就要执行 **160 次同步屏障**。同理，混合专家（*MoE*）模型每层执行两次 `AllToAll` 集合通信以将 *token* 路由至远端 GPU 上的 *experts*，而分离式 *Prefill*/*Decode* 集群必须在数毫秒内跨服务器传输 10+ GB 的 *KV Cache*。在这三种场景下，决定首字延迟（*TTFT*）与 *token* 间延迟（*ITL*）的都是网络互联，而非 *Tensor Core*。

每一次跨越网络结构的传输都会产生三个可加的延迟分量：

$$T_{\text{transfer}}(B) = T_{\text{sw\_ctrl}} + T_{\text{wire}} + T_{\text{serialization}} = T_{\text{sw\_ctrl}} + \sum_{\text{hops}} t_{\text{hop}} + \frac{B}{\text{BW}_{\text{effective}}}$$

其中：
* $T_{\text{sw\_ctrl}}$：软件栈、内核驱动与门铃提交开销——类似于启动许多微小 CUDA *kernels* 时 Python 到 C++ 的分发开销，只不过这里是把缓冲区交给网络硬件的时间（Linux *TCP/IP sockets* 约 10–40 µs；用户态 *RDMA verbs* 约 0.8–2.0 µs；GPU 发起的读写或 *IBGDA* 约 0.1–0.5 µs）。
* $t_{\text{hop}}$：物理传播延迟（光或电脉冲穿过光纤/铜缆约 5 ns/米）加上交换机 *ASIC* 直通转发延迟（每跳 *InfiniBand* 交换机约 100–250 ns；每跳以太网交换机用于检查包头并转发约 300–600 ns）。
* $\text{BW}_{\text{effective}}$：串行化带宽——物理线速乘以协议效率（扣除 *FEC* 纠错比特、包帧头与 *PCIe* 开销之后）。将 $B$ 字节推上导线需要 $B / \text{BW}_{\text{effective}}$ 秒。

### 为何标准 *TCP/IP* 在分布式推理中会失效

考虑在隐藏维度 $H = 8192$、*FP16*（$2\text{ bytes}$）、*batch size* $B = 32$ 下运行 80 层模型的自回归 *Decode* 步。每次 `AllReduce` 交换形状为 `[32, 8192]`、大小为 $32 \times 8192 \times 2 = 524,288\text{ bytes} = 512\text{ KB}$ 的激活张量。使用环状 `ReduceScatter` + `AllGather` 算法，每张 GPU 每次屏障实际上发送并接收约 $2 \times 512\text{ KB}$。跨越每 *token* 160 次 `AllReduce` 屏障：
* 通过 ***NVLink 4.0***（单向 450 GB/s，<1 µs 延迟）：$160 \times (\sim 1.5\,\mu\text{s} + \frac{2 \times 512\text{ KB}}{450\text{ GB/s}}) \approx 0.6\text{ ms}$ 每生成 *token* 总通信耗时。
* 通过 ***TCP/IP 100GbE***（约 12 GB/s，约 25 µs 内核 *socket* 延迟，CPU 拷贝抖动）：$160 \times (\sim 25\,\mu\text{s} + 85\,\mu\text{s}) \approx 17.6\text{ ms}$——一旦算上 *P99 TCP* 拥塞/重传抖动，甚至还没计入任何 GPU 矩阵运算，单靠通信就已经击穿了整条 30 ms 的 *ITL SLO*。

---

## 2. 节点内互联：*NVLink* 与 *NVSwitch*

在单台 GPU 服务器（或机柜级一致性域）内部，NVIDIA *NVLink* 与 *NVSwitch* 取代 *PCIe* 承担 GPU 间通信。标准 *PCIe* 是旨在将 CPU 连接到 SSD、网卡与 GPU 的通用主板总线；其 64 GB/s 的单向带宽（*Gen5 x16*）对于每 *token* 160 次 `AllReduce` 屏障而言过于狭窄，且经由 *PCIe* 树路由 GPU 间流量会引入争用。*NVLink* 为每张 GPU 提供专用的高速点对点串行链路，彻底绕过 CPU 与 *PCIe* 总线。

### 链路级架构与代际演进

| 互联代际 | GPU 架构 | 每 GPU 链路数 | 单链路带宽（双向） | 每 GPU 总单向带宽 | 每 GPU 总双向带宽 | 交换芯片与域规模 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ***PCIe Gen5 x16*** *（基线）* | H100 / B200 宿主机链路 | 1 插槽（16 通道） | 128 GB/s（单向各 64 GB/s） | 64 GB/s | 128 GB/s | *PCIe* 交换机 / *CPU Root Complex* |
| ***NVLink 4.0*** | Hopper（H100 / H200） | 18 条链路 | 50 GB/s（单向各 25 GB/s） | **450 GB/s** | **900 GB/s** | ***NVSwitch Gen3***（每节点 8 GPU，总计 7.2 TB/s） |
| ***NVLink 5.0*** | Blackwell（B200 / GB200） | 18 条链路 | 100 GB/s（单向各 50 GB/s） | **900 GB/s** | **1,800 GB/s** | ***NVSwitch Gen4***（GB200 NVL72 最高 72 GPU，总计 130 TB/s） |

### *NVSwitch* 全对全拓扑与 *SHARP*

在一块 HGX H100 8-GPU 基板上，GPU **并非**以直连点对点网状拓扑相连（那会把 18 条链路不均匀地分摊给 7 个邻居，任意两卡间只有约 2–3 条链路）。相反，每张 GPU 的全部 18 条 *NVLink 4.0* 链路全部接入 **4 颗 *NVSwitch Gen3 ASIC***（每卡向每颗交换芯片拉出 4–5 条链路），构成无阻塞交叉开关（*crossbar*）结构：
1. **无阻塞对分带宽：** 任意 GPU 可以同时以满速 **450 GB/s 单向（900 GB/s 双向）** 与其他任意 GPU 通信——在 8-GPU 域内提供 3.6 TB/s 单向（7.2 TB/s 双向）对分带宽。用 PyTorch 的话说，跨 8 张 GPU 调用 `torch.distributed.all_gather` 或 `all_to_all` 时，无论哪张 GPU 与哪张通信，都能获得均匀无争用的带宽。
2. **网络内归约（*SHARP* — 可扩展分层聚合与归约协议）：** 在基于环的标准 `AllReduce`（`ReduceScatter` + `AllGather`）中，每张 GPU 必须先发出自己的局部张量再接收求和后的分块，意味着每个字节大约要穿过互联结构两遍。*NVSwitch Gen3* 与 *Gen4* 通过在交换芯片硅片内部直接嵌入算术逻辑单元（*ALUs*）消除了第二遍传输。对于 *Tensor Parallelism* 的 `AllReduce`，每张 GPU 只需向 *NVSwitch* 发送一次局部 `[B, H]` 张量；交换机在数据包抵达途中实时将向量相加，并将最终求和张量组播回传——直接将链路流量砍半，并把集合通信延迟降低约 30–40%。
3. ***NVLink 5.0* 与机柜级一致性域（*GB200 NVL72*）：** Blackwell 将单通道 *SerDes* 信号速率翻倍至 200G PAM4（每 *NVLink 5.0* 端口双向 100 GB/s，每 GPU **1,800 GB/s**）。在一个 NVL72 机柜中，18 个计算托盘（72 颗 B200 GPU）通过无源铜背板盒连接到 9 个 *NVSwitch* 托盘。每一颗 GPU 共享统一的内存地址空间（`NVLink C2C` + GPU 间直接 load/store 语义），使得 GPU 0 上的 CUDA *kernel* 可以用标准内存指针直接读写 GPU 71 *HBM* 中的张量——从而完全在 *NVLink* 域内启用 **TP=72 或 EP=72**，根本无需将数据打包成 *InfiniBand* 或以太网数据包。

---

## 3. 节点间无损互联：*InfiniBand*（*NDR* 与 *XDR*）

一旦模型并行、*MoE Expert Parallelism* 或分离式 *KV Cache* 传输跨越服务器边界（超出 8-GPU 节点或 72-GPU NVL72 机柜），流量就会进入外部交换网络结构。***InfiniBand*（*IB*）** 从底层起就是专为高性能计算而非普通办公/互联网流量设计的无损、硬件卸载型互联结构。

### 线速与多轨（*Multi-Rail*）服务器拓扑

| *InfiniBand* 代际 | 调制与通道宽度 | 原始线速 | 有效载荷率（扣除 256b/257b 与包头后） | 典型 *NIC* | 8-GPU 节点总聚合（1 *NIC*/GPU） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***HDR*** | 4x 50G PAM4 | 200 Gbps（25 GB/s） | ~23.5 GB/s | ConnectX-6 | 1.6 Tbps（200 GB/s） |
| ***NDR*** | 4x 100G PAM4 | **400 Gbps（50 GB/s）** | **~46–48 GB/s** | ConnectX-7 | **3.2 Tbps（~380 GB/s）** |
| ***XDR*** | 4x 200G PAM4 | **800 Gbps（100 GB/s）** | **~93–96 GB/s** | ConnectX-8 | **6.4 Tbps（~760 GB/s）** |

***Rail-Optimized* 拓扑：** 在多节点 GPU 集群中，一台 8-GPU 服务器配有 8 块 *NIC*，其中 *NIC* $i$ 与 GPU $i$ 共享同一个本地 *PCIe Gen5* 交换机。如果把全部 8 块 *NIC* 都插进同一台机架顶交换机，节点 A 上 GPU 0 与节点 B 上 GPU 0 之间的跨节点流量就会与所有其他 GPU 竞争，且常常需要穿越上层 *Spine* 交换机。相反，在 *rail-optimized* 拓扑中，每台服务器的 *NIC* $i$ 全部连入 ***Leaf* 交换机 $i$（*Rail $i$*）**。结果就是，同 *rank* 传输——例如 *Pipeline Parallelism* 阶段间发送、跨节点 *rank* $i$ 上的 `AllReduce`，或者从 *Prefill* GPU $i$ 向 *Decode* GPU $i$ 传输 *KV cache*——**仅需穿过单台 *Leaf* 交换机**（1 跳，约 200 ns 交换延迟，零 *Spine* 超额订阅）。跨 *rank* 流量（$i \to j$，如 *MoE* `AllToAll`）则要么经由 *Spine* 交换机路由，要么先在节点内走 *NVLink* 再从目标轨道离开。

### 基于信用的流控（无损保障）

标准以太网处理拥塞的方式是任由交换机缓冲区填满并静默丢弃多余数据包，指望发送端操作系统在几毫秒后察觉丢包并重传——这在网页浏览时没问题，但当 8 张 GPU 正在等待一次同步 `AllReduce` 时会引发剧烈的长尾延迟尖峰。*InfiniBand* **绝不会因为缓冲区溢出而丢包**。相反，每条物理链路被划分为独立的逻辑信道（**虚拟通道 *VLs***，如 VL0–VL7），并在数据链路层运行硬件 **基于信用的流控（*credit-based flow control*）**：

1. **缓冲区信用分配：** 下游交换机端口或 *NIC* 将给定 *VL* 的入向 RX 缓冲区划分为 64 字节的**信用单元（*credit units*）**。假设 RX 缓冲区可容纳 $C_{\text{max}} = 2048$ 个信用（$128\text{ KB}$）。
2. **`FCCL` 通告：** 随着接收端不断排空其 RX 缓冲区中的数据包，它会持续向上游发送微小的链路层 **流控包（`FCP`）**，其中携带 `FCCL`（流控信用上限 = 累计已处理信用 + 可用缓冲区）。
3. **发送门控：** 上游发送端维护 `CT`（已发送信用）。在发送一个包含 $k$ 个 64 字节单元的数据包之前，硬件检查：
   $$CT + k \le FCCL$$
   若检查不通过（意味着接收端缓冲区没有足够空闲空间），上游链路层会在该 *VL* 上**暂停发送**数微秒，直到新的 `FCCL` 更新到达——同时完全不影响其他虚拟通道。
4. **对推理的意义：** 零缓冲区丢包意味着零超时重传。在 *RoCEv2* 或 *TCP* 中，哪怕丢掉单个 4 KB 的 *RDMA* 数据包，也会触发 *Go-Back-N* 恢复停顿（通常 50–500 µs，若触发硬件定时器甚至长达数毫秒），在等待集合通信屏障的同步 GPU 之间造成灾难性的 *P99 ITL* 尖峰。

---

## 4. 融合以太网互联：*RoCEv2* 与拥塞调优

虽然 *InfiniBand* 开箱即提供确定性的无损性能，但许多云厂商和企业出于成本、供应商多元化以及运维习惯，依然标准化采用以太网交换机。***RoCEv2*（*RDMA over Converged Ethernet v2*）** 通过将 *InfiniBand* 传输层封装在标准 *UDP/IP* 数据包（`UDP destination port 4791`）内部来架起桥梁，允许在通用 L3 *spine-leaf* 以太网交换机上运行 *RDMA*：

```text
+-------------+-----------+-----------+----------------------+-------------+------+-----+
| Ethernet L2 |  IPv4/L3  | UDP (L4)  |  IB BTH / RETH / Imm |  Payload    | ICRC | FCS |
|  (14-18 B)  |  (20 B)   |  (8 B)    |     (12 - 28 B)      | (up to 4KB) |(4 B) |(4 B)|
+-------------+-----------+-----------+----------------------+-------------+------+-----+
```

由于标准以太网本质上是**有损的**（出向队列填满时交换机就会丢包），不经调优直接运行 *RoCEv2* 会让性能彻底崩溃：ConnectX *NICs* 在丢包时默认执行 ***Go-Back-N*** 重传，哪怕只丢了一个 4 KB 数据包，也会丢弃并重传整个在途数据包窗口。要在 *RoCEv2* 上获得接近 *InfiniBand* 的尾延迟，必须紧密协同调优 ***PFC* + *ECN* + *DCQCN***——将紧急刹车（*PFC*）与自适应巡航控制（*ECN* + *DCQCN*）结合起来。

### 1. *PFC*（基于优先级的流控 — IEEE 802.1Qbb）

*PFC* 按流量类别（*CoS* 队列，通常将队列 3 或 4 预留给 *RDMA*）提供链路级无损保障，在交换机缓冲区即将溢出时充当紧急刹车：
* 每个交换机入向端口在其共享缓冲池中维护一个 `XOFF` 水位线与一个 `XON` 水位线。
* 当队列深度超过 `XOFF` 时，交换机向上游发送以太网 ***PFC PAUSE*** 帧，仅针对该特定 *CoS* 优先级指定暂停时间片（最高 65,535 *bit-times*）——让 TCP/SSH/控制队列保持畅通。一旦队列排空至 `XON` 以下，传输恢复。
* **预留空间（*Headroom*）测算要求：** `Buffer_Size - XOFF` 必须大于链路的 **带宽延迟积（*BDP*）** 加上交换机/*NIC* 流水线反应时间，这样在发出 `PAUSE` 时已经在导线上的在途字节才不会溢出缓冲区。在 400 Gbps、100 米光纤链路上（约 500 ns *RTT* + 约 300 ns *ASIC* 反应 = 约 800 ns），在途字节数为 $50\text{ GB/s} \times 800\text{ ns} = 40\text{ KB}$，每端口约需 100–150 KB 预留空间。
* ***PFC* 的失效模式：** 由于 *PFC* 会暂停给定端口上某一优先级队列的*所有*流，在正常流量下依赖它会导致严重的连带损伤：
  * **队头阻塞（*HoL Blocking*）/ 拥塞扩散：** 某个慢速接收端（例如卡顿的 *Decode* GPU）暂停了它的 *leaf* 交换机端口；*leaf* 交换机填满后暂停 *spine* 端口；*spine* 进而暂停共享同一 *CoS* 队列的无关健康 *Prefill* 节点。
  * ***PFC* 死锁：** 跨 *spine-leaf* 环路的循环缓冲区依赖会永久冻结该优先级上的全部流量。

### 2. *ECN*（显式拥塞通知）与 *DCQCN*

为了防止 *PFC* 在正常运行期间被触发，***DCQCN*（数据中心量化拥塞通知）** 利用 *ECN* *主动*对发送端限速——在缓冲区触及 `XOFF` 之前充当自适应巡航控制：

```text
入向/出向交换机队列深度:
0 --------[ K_min ]--------[ K_max ]--------[ PFC_XOFF ]--------[ 缓冲区丢包 ]
             |                |                   |
         概率性 ECN         100% ECN            硬性 PAUSE
           标记               标记             (最后手段)
```

1. **交换机标记（*WRED* + *ECN*）：** 当出向队列占用位于 `K_min` 与 `K_max` 之间时，交换机按线性递增的概率（最高至 `P_max`，通常为 10–20%）随机将 IP 包头的 *ECN* 字段标记为 `CE = 11`（遇到拥塞）；超过 `K_max` 时，100% 的数据包都会被标记。关键在于 `K_max < PFC_XOFF`，从而确保拥塞信号早在需要任何暂停帧之前就发出！
2. **接收端通知（*CNP*）：** 当目的端 *NIC* 看到 `CE = 11` 时，它会向源端 *NIC* 回发一个 ***CNP*（拥塞通知包）**（限频为每流每例如 50 µs 至多一个 *CNP*，以免引发控制风暴）。
3. **发送端 *NIC* 硬件限速：** 源端 *NIC* 硬件立即按乘性方式削减该队列对的注入速率（$\alpha$ 加权降速），并通过内部定时器 + 字节计数器逐步恢复速率（加性增）——全程在 *NIC* 硬件内完成，无需唤醒 CPU。
4. **LLM 推理的调优铁律：** 分离式 *KV cache* 传输是 *大象流（elephant flows）*（400 Gbps 下 100 MB–10 GB 的突发流量，极易打满交换机缓冲区），而 *MoE* `AllToAll` 与控制元数据则是 *老鼠流（mice flows）*（微小、延迟极度敏感的消息）。正确的 *RoCEv2* 部署必须将 *RDMA* 控制/小型集合通信与批量 *KV* 传输隔离到不同的 *DSCP/TC* 队列中，或者配置激进的 `K_min`/`K_max` 阈值（约为缓冲区的 5–15%），使 *DCQCN* 早在 *PFC* 暂停级联并卡死老鼠流之前就完成收敛。

---

## 5. *RDMA Verbs* 与零拷贝内核旁路（`libibverbs`）

在基于 *POSIX sockets*（`send`/`recv`）的标准 Python/PyTorch 网络编程中，每一次传输都要通过系统调用陷入操作系统内核，把张量字节拷贝进内核 `sk_buff` 结构，穿过由 CPU 执行的 *TCP/IP* 协议栈（计算校验和并管理拥塞窗口），获取 *socket* 锁，并在接收端 CPU 上触发硬件中断。***RDMA*** 通过将**控制平面**（慢速一次性建立，由内核介入）与**数据平面**（高速执行，100% 用户态硬件直通）分离，彻底消除了这笔软件税负。

### 控制路径（启动时执行一次，而非逐请求执行）

1. **`ibv_open_device` / `ibv_alloc_pd`：** 打开 ConnectX *NIC* 并分配保护域（`PD`），为当前进程隔离资源。
2. **`ibv_reg_mr`（内存注册）：** 锁定虚拟内存页（`mlock` / `pin_user_pages`），防止操作系统虚拟内存管理器在 *NIC* 读取期间将其换出或重定位，将虚实地址翻译写入 *NIC* 的 ***MTT*（内存翻译表）**，并返回：
   * `lkey`（本地键）：授权本地 *NIC* 对该缓冲区执行 *DMA* 读写。
   * `rkey`（远端键）：带外共享给远端对等体，以授权单边 *RDMA* 访问。
3. **`ibv_create_cq` 与 `ibv_create_qp`：** 在用户态 RAM（或 GPU 显存）中分配应用程序与 *NIC* 硬件均可直接读写的内存映射环形缓冲区：
   * **发送队列（`SQ`）** 与 **接收队列（`RQ`）** 共同组成 **队列对（`QP`）**。
   * **完成队列（`CQ`）** 用于 *NIC* 写入完成状态条目。

### 数据路径（零拷贝内核旁路）

一旦 `QP` 转换至 `IBV_QPS_RTS`（就绪发送）状态，数据传输期间**绝不会调用操作系统内核**——这与预分配的 *CUDA stream* 允许 PyTorch 异步入队 GPU 工作而无需 OS 介入非常相似：

1. 用户态应用程序（或通过 *IBGDA* 的 GPU 线程）直接在 *SQ* 环形缓冲区中构造一个 ***WQE*（工作队列元素）**——一个指定 `[opcode, local_addr, length, lkey, remote_addr, rkey]` 的小型描述符。
2. 应用程序调用 `ibv_post_send()`，写入 *WQE* 并通过向 *NIC* 的 `UAR`（用户访问区）*BAR* 页执行一次非缓存 *PCIe MMIO* 写入来敲响 *NIC* **门铃（*Doorbell*）**——通知 *NIC* 硬件新任务已就绪。
3. *NIC* 的硬件 *DMA* 引擎读取 *WQE*，通过 `lkey` 直接从内存中提取张量载荷，封包并发送到链路上。
4. 收到硬件 `ACK` 后，*NIC* 将一个 64 字节的 ***CQE*（完成队列元素）** *DMA* 写入 `CQ`。应用程序在用户态轮询 `ibv_poll_cq()`，全程零操作系统中断。

### 单边 vs. 双边 *Verbs*

| *Verb* 操作码（`ibv_post_send`） | 语义 | 目标端 CPU 参与 | 主要推理用例 |
| :--- | :--- | :--- | :--- |
| **`IBV_WR_SEND`** | 双边：消耗目标端 `RQ` 中预先投递的 *WQE*。 | 目标端必须预先投递 `ibv_post_recv` 并轮询 `CQ`。 | 控制消息、元数据交换（`rkey` / 块列表）。 |
| **`IBV_WR_RDMA_WRITE`** | 单边：利用 `rkey` 直接写入目标虚拟地址。 | **零**（目标 CPU/GPU 完全无感，直到轮询标志位）。 | 流式 *KV cache* 块传输；*DeepEP*/*NVSHMEM token dispatch*。 |
| **`IBV_WR_RDMA_WRITE_WITH_IMM`** | 单边写 + 向目标 `CQ` 投递一个 32 位 `imm_data` 值（消耗 1 个 `RQ` 条目）。 | 极少（目标端轮询 `CQ` 以获知*哪个*层/请求已完成）。 | 逐层 *KV* 传输完成通知。 |
| **`IBV_WR_RDMA_READ`** | 单边：利用 `rkey` 将远端地址数据拉取到本地缓冲区。 | 远端侧为**零**。 | 基于 *Pull* 的从 *Mooncake* / *Prefill* 暂存区拉取 *KV cache*。 |

---

## 6. *GPUDirect RDMA*（*GDR*）

即便拥有了内核旁路 *RDMA*，如果 *NIC* 只能访问宿主机 CPU RAM，朴素的多节点 PyTorch 传输依然会撞墙。没有 *GPUDirect RDMA* 时，将张量从节点 A 的 GPU 0 发送到节点 B 的 GPU 0 需要**宿主机中转弹跳（*host-staged bouncing*）**：
1. `cudaMemcpyDeviceToHost` 将张量从 GPU *HBM* 经由 *PCIe* 总线拷贝进宿主机固定（*pinned*）DRAM。
2. 节点 A 的 *NIC* 从宿主机 DRAM 再次经 *PCIe* *DMA* 读取张量并发送到网络导线上。
3. 节点 B 的 *NIC* 将传入的张量经 *PCIe* *DMA* 写入节点 B 的宿主机 DRAM。
4. `cudaMemcpyHostToDevice` 从节点 B 宿主机 DRAM 经 *PCIe* 拷贝进节点 B GPU *HBM*。

这白白浪费了 **2 倍 *PCIe* 往返**，打满了稀缺的宿主机 DDR5 内存带宽（全节点 8 张 GPU 和 CPU 共享区区约 200–400 GB/s），并注入了宿主机 CPU 缓存一致性与 `cudaMemcpy` 同步延迟。

### *GPUDirect RDMA* 的硬件机制

***GPUDirect RDMA*** 将宿主机 DRAM 从数据路径中彻底剔除，它允许 ConnectX *NIC* 的 *PCIe DMA* 引擎通过 GPU 的 *PCIe* ***BAR1*（基址寄存器 1）**窗口——一段直接映射到 GPU *HBM* 的 *PCIe* 总线地址窗口——直接读写 **GPU *HBM***：

1. **内存映射（`nvidia-peermem` 或 Linux `dma-buf`）：** 当对一个 `cudaMalloc` 指针（例如 `torch.Tensor.data_ptr()`）调用 `ibv_reg_mr`（或在 $\ge 5.12$ 的现代 Linux 内核上无需树外模块 `nvidia-peermem` 而调用 `ibv_reg_dmabuf_mr`）时，NVIDIA 内核驱动会将支撑这些 GPU *HBM* 页的物理 *PCIe BAR1* 总线地址暴露给 *InfiniBand* 核心驱动，由后者写入 *NIC* 的 *MTT*。
2. ***PCIe* 对等（*P2P*）拓扑（关键硬件细节）：**
   * **最优（单颗 *PCIe* 交换机）：** GPU $i$ 与 *NIC* $i$ 挂载在**同一颗 *PCIe Gen5* 交换机**（例如 Broadcom PEX89000）下方。当 *NIC* $i$ 发起以 GPU $i$ 的 *BAR1* 地址为目标的 *PCIe* 内存读写 *TLP* 时，*PCIe* 交换机直接在下游端口之间路由该 *TLP*——**绝不触及 *CPU Root Complex* 或宿主机 DRAM**。在约 1.5 µs 延迟下即可实现完整的约 55–60 GB/s *PCIe Gen5 P2P* 带宽。
   * **次优（*Root Complex* / 跨插槽）：** 若 *NIC* 与 GPU 位于不同的 CPU *PCIe Root Complex*（或不同的 *NUMA* 插槽）下，*P2P TLPs* 必须穿越 *CPU Root Complex* 与插槽间 *UPI*/*xGMI* 总线。许多服务器 CPU 在跨 *Root Complex* 时会使 *P2P* 吞吐暴跌 30–70%，并且必须在 BIOS/内核中禁用 ***PCIe ACS*（访问控制服务）**（`pci=realloc`、`setpci`）——否则 *ACS* 会强迫每一个 *P2P TLP* 上行至 *CPU Root Complex* 接受 *IOMMU* 安全检查，悄无声息地废掉 *GDR* 带宽。

```mermaid
flowchart TD
    subgraph HostStaged["宿主机中转 TCP/IP 路径 (4 次 PCIe/内存跳 + 内核态)"]
        direction TB
        HA_GPU["Node A: GPU 0 HBM"] -->|"1. cudaMemcpy D2H (PCIe)"| HA_RAM["Node A: Host DRAM + 内核 sk_buff"]
        HA_RAM -->|"2. CPU TCP 协议栈 + NIC DMA (PCIe)"| HA_NIC["Node A: NIC"]
        HA_NIC -->|"3. Ethernet / TCP 网络"| HB_NIC["Node B: NIC"]
        HB_NIC -->|"4. NIC DMA + 内核 sk_buff (PCIe)"| HB_RAM["Node B: Host DRAM"]
        HB_RAM -->|"5. cudaMemcpy H2D (PCIe)"| HB_GPU["Node B: GPU 0 HBM"]
    end

    subgraph GDRPath["GPUDirect RDMA 路径 (PCIe 交换机直连 P2P, 零宿主机拷贝)"]
        direction TB
        GA_GPU["Node A: GPU 0 HBM (BAR1 映射)"] <-->|"1. 经 PCIe 交换机直连 P2P DMA 读取"| GA_NIC["Node A: ConnectX NIC (MTT -> BAR1)"]
        GA_NIC -->|"2. 无损 IB / RoCEv2 网络 (RDMA Write)"| GB_NIC["Node B: ConnectX NIC (MTT -> BAR1)"]
        GB_NIC <-->|"3. 经 PCIe 交换机直连 P2P DMA 写入"| GB_GPU["Node B: GPU 0 HBM (BAR1 映射)"]
    end
```

### 端到端 *GPUDirect RDMA Write* 追踪

以下时序图追踪一次零拷贝 `IBV_WR_RDMA_WRITE_WITH_IMM`，将 *KV cache* 张量直接从节点 A 的 GPU 0 *HBM* 传输至节点 B 的 GPU 0 *HBM*：

```mermaid
sequenceDiagram
    autonumber
    participant GPUA as "Node A GPU 0 HBM"
    participant CPUA as "Node A 用户态进程"
    participant NICA as "Node A ConnectX NIC"
    participant Fabric as "IB / RoCEv2 交换机"
    participant NICB as "Node B ConnectX NIC"
    participant CPUB as "Node B 用户态进程"
    participant GPUB as "Node B GPU 0 HBM"

    Note over GPUA,GPUB: 控制平面建立 (仅在引擎启动时执行一次)
    CPUB->>GPUB: cudaMalloc(kv_arena)
    CPUB->>NICB: ibv_reg_dmabuf_mr(kv_arena) -> 返回 rkey 与 BAR1 MTT 映射
    CPUB->>CPUA: 通过 TCP/gRPC 交换元数据 (remote_va, rkey, qpn)
    CPUA->>GPUA: cudaMalloc(kv_src)
    CPUA->>NICA: ibv_reg_dmabuf_mr(kv_src) -> 返回 lkey 与 BAR1 MTT 映射
    CPUB->>NICB: ibv_post_recv() 以捕获 32 位立即数通知

    Note over GPUA,GPUB: 热数据路径 (零内核调用, 零宿主机 DRAM 拷贝)
    CPUA->>NICA: ibv_post_send(IBV_WR_RDMA_WRITE_WITH_IMM, lkey, remote_va, rkey, imm=layer_id)
    CPUA->>NICA: 将 WQE 写入 SQ + 通过 PCIe MMIO BAR 敲响门铃
    NICA->>GPUA: 经 PCIe 交换机直接从 BAR1 HBM 窗口 P2P DMA 读取
    GPUA-->>NICA: 返回张量载荷 TLPs
    NICA->>Fabric: 发送 RDMA Write 数据包 (IB BTH + RETH + Payload)
    Fabric->>NICB: 直通转发 (基于信用流控或 ECN 标记)
    NICB->>GPUB: 经 PCIe 交换机直接 P2P DMA 写入 Node B BAR1 HBM
    NICB->>CPUB: 将带有 imm_data=layer_id 的 CQE 写入 Node B CQ
    NICB->>Fabric: 发送硬件 RDMA ACK 包
    Fabric->>NICA: 投递 ACK
    NICA->>CPUA: 将 Send CQE 写入 Node A CQ
    CPUB->>NICB: ibv_poll_cq() 检测到 layer_id 完成 -> 解除 Decode kernel 阻塞
```

---

> **页面导航：** [关卡 9 目录](./README.md) | **下一篇：** [02 — 分离式 Prefill/Decode 架构](./02-disaggregated-prefill-decode-architecture.md)
