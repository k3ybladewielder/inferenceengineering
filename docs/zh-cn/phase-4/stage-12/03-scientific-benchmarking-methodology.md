# 03 — 科学 *Benchmarking* 方法论

[← 云边协同架构](./02-hybrid-cloud-edge-architectures.md) · [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md) · [下一篇：*Pareto* 前沿分析 →](./04-pareto-frontier-analysis.md)

---

在真实生产流量下准确测量一台推理服务器跑得有多快，比想象中容易出错得多：简单的测试脚本往往会掩盖排队延迟、遗漏突发到达，或不小心把一次性的启动开销算进稳态成绩。本指南建立产出可信、可复现 LLM *benchmarks* 所需的统计学、硬件与工作负载隔离实践。

## 核心概念与基础术语

下文按依赖顺序定义了本文中使用的每一个技术术语、GPU 机制与统计学概念：

* ***Batch Size*（$B$）、并发度（$C$）与 *Continuous Batching*：** ***Batch size*（$B$）**是单次 GPU 前向传播中一起处理的请求数；**并发度（$C$）**是同时处于在途状态的活跃请求数。***Continuous batching***（用于 `vLLM`、`SGLang` 与 `TensorRT-LLM` 等 *serving engines*）在每一个 *decode* 步动态加入新请求并移除已完成请求，而无需等待整批全部完成。
* ***KV Cache*、*PagedAttention* 与 *Chunked Prefill*：** ***KV Cache*** 在 GPU 高带宽显存（***HBM***）中存储活跃 *tokens* 的注意力 Key/Value 张量。***PagedAttention*** 以固定大小的非连续内存块（“页”）管理 *KV Cache*，防止显存碎片并在显存占满时支持**淘汰/重计算**。***Chunked Prefill*** 将长 *prompt prefills* 切分为更小的 *token* 分块并与活跃 *decode* 步交错执行，使长 *prompts* 不会阻塞正在进行中的流。
* ***MFU* 与 *NCCL AllReduce*：** ***Model FLOPs Utilization*（*MFU*）**是 GPU 理论峰值浮点数学算力实际被利用的比例。***NCCL AllReduce*** 是 NVIDIA 跨多颗 GPU 同步部分张量结果的集合通信原语。
* ***JIT* 编译、*Triton* `@triton.autotune`、*PTX*/*SASS*、`torch.compile` 与 *FlashInfer*：** ***JIT*（即时）编译**在首次遇到新张量形状时将 GPU *kernels*（从 Python/*Triton* 编译为虚拟 ***PTX*** 与原生 ***SASS*** 机器码）。**`@triton.autotune`** 会在首次运行时基准测试几十种分块配置（`BLOCK_M/N/K`、`num_warps`、`num_stages`），导致长达数秒的停顿，除非在预热期间提前覆盖。
* **`CUDACachingAllocator` 与 `cudaMalloc`：** **`cudaMalloc`** 是向 NVIDIA 驱动申请物理 GPU 显存的慢速调用；PyTorch 的 **`CUDACachingAllocator`** 将已释放的显存块保留在内部池中，使稳态迭代无需操作系统/驱动锁即可复用指针。
* ***CUDA Graphs*（`cudaGraphCreate` / `cudaStreamBeginCapture`）：** 一项 *CUDA* 特性，将一段 GPU *kernel* 启动序列记录一次并作为单一单元重放，从而消除每个 *kernel* $5\text{–}15\ \mu\text{s}$ 的 CPU 启动开销。
* ***DVFS*、*P-States* 与持久化模式（*Persistence Mode*）：** ***DVFS*（动态电压与频率调节）**根据负载与温度自动升降 GPU 时钟频率（在 ***P-states*** 即功耗/性能状态间切换）。**持久化模式（`nvidia-smi -pm 1`）**与锁频（`-lgc`、`-lmc`）可冻结 GPU 核心与 *HBM* 频率以消除热漂移/加速漂移，而 **`nvidia-smi dmon`** 则监控降频标志位。
* ***Prefix Caching*（*APC* / *RadixAttention*）与 *Nonce*：** ***Automatic Prefix Caching*（*APC*）**（或 SGLang 中的 ***RadixAttention***）在共享相同 *prompt* 前缀（如系统 *prompts*）的请求间复用已缓存的 *KV* 块。***Nonce***（例如唯一随机 ***UUID***）是测试冷 *prefill* 时前置拼接在 *prompt* 开头以刻意打断前缀缓存命中的一次性字符串。
* **闭环（*Closed-Loop*）vs. 开环（*Open-Loop*）*Benchmarking* 与协同遗漏（*Coordinated Omission*）：** 在**闭环**测试中，固定数量的 $N$ 个 *workers* 会等待上一个响应完成后才发送下一个请求。在**开环**测试中，无论先前请求是否仍在运行，新请求都会严格按照预定的挂钟时间表发出。**协同遗漏**（由 Gil Tene 提出）是指闭环 *workers* 在服务器卡顿时随之暂停发送请求，从而掩盖真实世界队列积压与尾部延迟的统计学偏差。
* **`t_scheduled`、`t_actual_send` 与 `client_dispatch_skew`：** **`t_scheduled`** 是在开环测试中请求*理应*发出的预计算挂钟时间；**`t_actual_send`** 是客户端实际发出的时间。两者之差 **`client_dispatch_skew`** 必须保持极小（$<5\text{ ms}$），以免客户端事件循环滞后伪装成服务器延迟。
* ***Poisson* 过程（$\lambda$）、指数分布与变异系数（$CV$）：** **齐次 *Poisson* 过程**对平均速率为 $\lambda$ req/s 的独立随机到达建模，其到达间隔 $\Delta t_k$ 服从**指数分布**（$\text{Exponential}(\lambda)$）。**变异系数（$CV = \sigma / \mu$）**衡量突发性：$CV = 0$ 为刚性恒定间隔，$CV = 1.0$ 为纯 *Poisson* 随机性，而 $CV > 1$ 则表示突发流量。
* ***M/M/1* vs. *M/D/1* 队列、*Pollaczek–Khinchine*、*Gamma*/*Weibull* 与 *MMPP*：** 在排队论中，***M/D/1*** 建模恒定速率到达（$CV = 0$），而 ***M/M/1*** 建模随机 *Poisson* 到达（$CV = 1$）；**Pollaczek–Khinchine** 公式表明后者的排队方差大约高出 $2\times$。形状参数 $k < 1$ 的 ***Gamma* / *Weibull*** 分布以及在平静速率（$\lambda_{\text{low}}$）与突发速率（$\lambda_{\text{high}}$）间切换的 ***MMPP*（马尔可夫调制泊松过程）**可用于建模重尾生产突发（$CV > 1$）。
* ***NUMA*、`taskset` 与 Swap（`swapoff -a`）：** ***NUMA*（非统一内存访问）**是多插槽 CPU 内存布局；**`taskset`** 将压测客户端绑定至独立的 CPU 核心/*NUMA* 节点，避免客户端 JSON/*SSE* 解析抢占推理服务器的 CPU 周期。**`swapoff -a`** 禁用基于磁盘的虚拟内存（**swap**），使操作系统换页绝不会阻塞测量。
* ***EOS* 与 `ignore_eos`：** ***EOS*（序列结束符）**是模型生成完毕时输出的特殊停止 *token*。设置 **`ignore_eos=True`** 可强制引擎生成精确的目标 *token* 数，防止细微量化差异扭曲总吞吐量。
* **经验工作负载数据集（`ShareGPT`、`LMSYS-Chat-1M`、`LongBench`、`RULER`、`Needle-in-a-Haystack`、`SWE-bench`、`BurstGPT`）：** 覆盖通用对话（`ShareGPT`/`LMSYS-Chat-1M`）、长上下文检索（`LongBench`/`RULER`/`Needle-in-a-Haystack`）与突发编程/智能体轨迹（`SWE-bench`/`BurstGPT`）的标准真实世界 *prompt*/输出长度分布。
* **百分位数（`P50`、`P95`、`P99`、`P99.9`）、*eCDF* 与 *Bootstrap CI*：** ***P99*** 是 99% 的请求低于该阈值完成的延迟值（暴露被平均值掩盖的尾部尖峰）。***eCDF*（经验累积分布函数）**绘制完整延迟分布，而 ***Bootstrap CI*（置信区间）**通过重采样估计每个百分位数的统计不确定度。
* ***TTFT*、*ITL*、*TPOT* 与 *E2E* 延迟：** ***TTFT*（首 *Token* 时间）**是直到第 1 个 *token* 到达的总耗时；***ITL*（*Token* 间延迟）**是每对相邻 *tokens* 之间的间隔（暴露单步停顿）；***TPOT*（每输出 *Token* 时间）**是单请求平均每 *token decode* 时间；***E2E*（端到端）延迟**是从预定发送时间到最后一个 *token* 的总耗时。

---

## 1. 为何朴素同步顺序循环产出毫无价值的 *Benchmarks*

LLM 评估中最常见的错误是编写阻塞的顺序压测脚本：

```python
# 反模式：顺序闭环基准测试 (并发度 = 1)
for prompt in prompts:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(model="llama-3-70b", messages=prompt)
    latencies.append(time.perf_counter() - t0)
```

这种朴素循环几乎会让所有系统级结论失效：
1. **将 *Batch Size* 锁死在 $B = 1$：** 现代 *serving engines*（`vLLM`、`SGLang`、`TensorRT-LLM`）依赖 *continuous batching* 与 *Chunked Prefill* 在数十个并发请求间摊销 *HBM* 权重读取。在 $B = 1$ 时，$70\text{B}$ 模型仅运行在 $\sim 1\text{–}3\%$ *Model FLOPs Utilization*（*MFU*），彻底掩盖了调度器开销、*KV* 块分配压力以及 *prefill-decode* 干扰。
2. **掩盖排队与抢占：** 当并发度 $C = 1$ 时，等待队列永远为空（$Q = 0$）。你永远观察不到多请求负载下的 *PagedAttention* 块耗尽、*KV Cache* 淘汰/重计算，或 *NCCL AllReduce* 争用。
3. **混入未预热的冷态伪影：** 将前 1–5 个请求计入统计会把一次性的 *Triton JIT* 编译、*CUDA* 上下文创建与分配器预热混入稳态百分位数。

---

## 2. 规范的 GPU 预热与状态稳定

在记录任何一个计时请求之前，*serving engine* 必须先达到**热力学、显存与编译稳态**：

1. ***JIT* 与 *Triton Kernel* 自动调优：** 使用 `torch.compile`、*Triton* 或 *FlashInfer* 的框架在遇到未见过的序列长度分桶或注意力头维度时会惰性编译 *PTX*/*SASS*。*Triton* 自动调优（`@triton.autotune`）会在**首次调用**时测试几十组 `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)` 配置，单次前向传播可卡顿 $500\text{ ms–}15\text{ s}$。预热必须覆盖目标工作负载分布中的代表性 *prompt* 长度与 *batch sizes*。
2. ***CUDA* 缓存分配器稳定：** PyTorch 的 `CUDACachingAllocator` 仅按需通过 `cudaMalloc` 向 NVIDIA 驱动申请物理显存块，并在内部池中缓存释放的块。最初几轮迭代需支付 OS/驱动页表映射锁开销；预热会提前填满内存池，使稳态迭代执行无锁指针复用。
3. ***CUDA Graph* 捕获：** vLLM 与 SGLang 等引擎会跨离散 *batch-size* 分桶（例如 $B \in \{1, 2, 4, 8, 16, 32, 64, 128, 256, 512\}$）捕获静态 *decode* 图（`cudaGraphCreate` / `cudaStreamBeginCapture`），以消除 CPU *kernel* 启动开销（每次启动约 $\sim 5\text{–}15\ \mu\text{s} \times$ 每步数百个 *kernels*）。若预热未触及压测期间的峰值 *batch size*，图捕获（或未入图的即时执行回退）就会在测量中途发生并污染尾部延迟。
4. ***DVFS* 时钟与热爬坡：** 冷态 GPU 停留在空闲 *P-states*（$210\text{ MHz}$），随后激进升频直至达到热平衡（$65\text{–}83^\circ\text{C}$）。持续运行 $30\text{–}60\text{ s}$ 的预热可稳定 GPU 核心/显存时钟与风扇曲线。
5. **预热后的前缀缓存卫生：** 预热请求往往会填充 *Automatic Prefix Caching*（*APC*）或 *RadixAttention* 树！如果基准测试旨在评估**冷 *prefill***，必须在预热后清空前缀缓存（或禁用 *APC*），或者确保计时请求在起始处携带预热期间从未出现过的唯一加密前缀。

---

## 3. 开环 vs. 闭环流量与 *Coordinated Omission*

即便是经验丰富的工程师也常掉入一个更隐蔽的陷阱：**多 *worker* 闭环 *benchmarking***。在 Python `asyncio` 中，朴素的 `for _ in range(N): await send_request()` 循环会等待服务器完成后再发下一个请求，每当服务器变慢时就会人为隐藏排队延迟：

### 3.1 闭环 *Benchmarking* 与 *Coordinated Omission*

在**闭环**负载生成器中，$N$ 个固定 *worker* 线程/协程各自循环执行：
`发送请求 -> 等待完整响应 -> (可选思考时间) -> 发送下一个请求`。

这会遭遇 ***Coordinated Omission*（协同遗漏）**（由 Gil Tene 命名的统计学失真）：
* 假设一个开放的生产系统接收 $\lambda = 20\text{ req/s}$（每 $50\text{ ms}$ 到来 $1$ 个请求）。
* 在 $t = 10.00\text{ s}$ 时，推理服务器经历了一次 $2{,}000\text{ ms}$ 的停顿（例如 $64\text{K}$-*token prefill* 独占算力、Python GC 暂停或 *KV* 抢占风暴）。
* **在真实生产环境（开放世界）中：** 外部用户并*不会*因为服务器卡顿而暂停发请求。在这 $2.0\text{ s}$ 内，$20 \times 2.0 = \mathbf{40}$ 个新请求照常到达并堆进队列！请求 #1 等待 $2000\text{ ms}$；请求 #2（在 $10.05\text{ s}$ 到达）等待 $1950\text{ ms}$；请求 #3 等待 $1900\text{ ms}$；这 40 个请求全部承受了严重的排队延迟，并且波及到卡顿结束*之后*的请求。
* **在闭环基准测试（$N = 8$ 个 *workers*）中：** 全部 8 个 *workers* 在 $t = 10.00\text{ s}$ 都被卡在 `await response` 里，并在这 $2\text{ s}$ 停顿期间**停止发送任何新请求**！最终只有 8 个请求记录到了停顿，而不是 40+ 个，且排队积压为零。基准测试**遗漏（*omits*）**了那些恰恰定义了生产环境 *P95*/*P99* 延迟的排队请求！

### 3.2 开环 *Poisson* 与突发到达过程

**开环**负载生成器将**请求到达时间**与**服务器完成时间**彻底解耦。独立调度器预先算出精确的目标发送时间戳 $\{t_0, t_1, t_2, \dots\}$，无论此前有多少请求仍在途，都在那些精确的挂钟时刻生成异步任务发出请求。

#### 齐次 *Poisson* 过程（$\lambda$ req/s）
对于以平均速率 $\lambda$ req/s 到达的无记忆独立随机到达，到达间隔 $\Delta t_k = t_k - t_{k-1}$ 服从**指数分布**：
$$\Delta t_k \sim \text{Exponential}(\lambda) \implies \Delta t_k = -\frac{\ln(1 - U_k)}{\lambda}, \quad U_k \sim \text{Uniform}(0, 1)$$
* 平均到达间隔：$\mathbb{E}[\Delta t] = 1/\lambda$，标准差 $\sigma = 1/\lambda$，**变异系数** $CV = \sigma / \mu = 1.0$。
* 固定恒定间隔发送（`sleep(1 / lambda)`）的 $CV = 0$，会人为抹平微突发，使排队方差被低估约 $2\times$（符合 *Pollaczek–Khinchine* 关于 *M/D/1* vs. *M/M/1* 队列的理论！）。

#### 建模生产突发性（$CV > 1$）
真实 LLM API 流量比纯 *Poisson* 更加重尾和突发（由于智能体扇出与批处理任务，$CV \approx 1.5\text{–}4.0$）：
* ***Gamma* / *Weibull* 到达间隔：** 参数化形状 $k < 1$，可在保持完全相同平均速率 $\lambda$ 的同时获得受控的 $CV = 1/\sqrt{k} > 1$。
* **马尔可夫调制泊松过程（*MMPP*）：** 在基线速率 $\lambda_{\text{low}}$ 与突发区间 $\lambda_{\text{high}}$（例如在 $10\text{ s}$ 窗口内达到 $3\times$ 平均速率）之间交替切换，用于测试 *autoscaling* 触发器与 *KV Cache* 水位滞后控制。
* **带时间戳轨迹重放：** 直接重放来自真实生产轨迹（如 Azure LLM Inference Trace、BurstGPT）的归一化到达时间差。

```python
# 开环 Poisson 到达调度器 (确定性随机种子)
rng = np.random.default_rng(seed=42)
inter_arrivals = rng.exponential(scale=1.0 / rate_rps, size=num_requests)
scheduled_offsets = np.cumsum(inter_arrivals)
t_start = time.perf_counter()

async def dispatch_at(offset: float, req_payload: dict):
    delay = (t_start + offset) - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    t_scheduled = t_start + offset  # 将延迟锚定到预定时间 t_scheduled！
    await send_streaming_request(req_payload, t_scheduled)
```

> [!IMPORTANT]
> **将延迟锚定到 `t_scheduled`，而非 `t_actual_send`：** 如果 Python/Go 客户端事件循环在极高并发下轻微滞后，按 `TTFT = t_first_token - t_actual_send` 计算会重新引入客户端侧的 *coordinated omission*。务必依据 `t_scheduled = t_start + offset` 记录延迟（同时记录 `client_dispatch_skew = t_actual_send - t_scheduled` 并断言 $\text{P99 skew} < 5\text{ ms}$，确保客户端饱和绝不会伪装成服务器延迟）。

---

## 4. 真实数据集分布 vs. 合成固定张量

仅使用固定的 `(input_len=512, output_len=128)` 参数对进行测试会严重扭曲真实引擎行为：
* **同步 *Batch* 退出：** 均匀的输出长度会导致整个 *batch* 同时完成，人为地在纯 *prefill* 尖峰与空 *decode* 队列之间交替。
* **隐藏 *PagedAttention* 碎片与抢占：** 变长长输出（$2\text{K–}8\text{K}$）与短输出（$20\text{–}100$）混杂，才能真正考验动态 *KV* 块回收与 *chunked prefill token* 预算切片。
* **控制 `ignore_eos`：** 若在自然 *EOS* 停止条件下对比 *FP16* 与 *INT4*/*FP8* 量化模型，微小的 *logit* 偏移就可能使平均输出长度改变 $\pm 15\%$（一个模型写 180 个 *tokens* 而另一个写 210 个），从而歪曲 *E2E* 延迟与总吞吐量。在孤立评估**纯系统吞吐量**时，应设置 `ignore_eos=True` 并从经验分布抽取目标输出长度；而在测量**任务级 *token* 效率**时再单独测试自然 *EOS*。

**标准经验工作负载画像：**
1. **ShareGPT / LMSYS-Chat-1M：** 通用对话分布；高度右偏的 *prompts*（中位数 $\sim 150\text{–}300$ *tokens*，长尾 $>4\text{K}$）与变长输出（中位数 $\sim 200$，长尾 $>1.5\text{K}$）。
2. **LongBench / RULER / Needle-in-a-Haystack：** 长上下文 *RAG* 与摘要（$8\text{K–}128\text{K}$ 输入 *tokens*，短 $64\text{–}512$ 输出），重压 $O(N^2)$ 注意力 *prefill FLOPs*、*chunked prefill ITL* 干扰与 *KV* 显存容量。
3. **智能体 / 编程轨迹（SWE-bench / BurstGPT）：** 极高的前缀缓存重叠率（$80\%+$ 共享系统指令 + 仓库上下文）搭配突发性的短工具调用输出（$30\text{–}150$ *tokens*）。

---

## 5. 噪声隔离检查清单

在将 $5\%$ 的加速归功于某个 *kernel* 或启动参数之前，必须先消除软硬件混杂变量：

* **前缀缓存隔离：** 测试**冷 *prefill TTFT*** 时，必须显式禁用前缀缓存（vLLM 中使用 `--no-enable-prefix-caching`，SGLang 中使用 `--disable-radix-cache`）**或者**在每个 *prompt* 的索引 0 处前置拼接一个唯一的随机 16-*token nonce*（`req_id` UUID），从第 0 块起打断链式块哈希。反之，测试**温热缓存**工作负载时，必须在 *TTFT* 旁同时报告精确的 `prefix_cache_hit_rate`。
* **锁定 GPU 时钟与持久化模式：** 消除不同运行间的动态电压与频率调节（*DVFS*）漂移：
  ```bash
  sudo nvidia-smi -pm 1                 # 启用持久化模式
  sudo nvidia-smi -lgc 1980,1980        # 将 SM 时钟锁定至稳定的可持续频率
  sudo nvidia-smi -lmc 2619,2619        # 锁定 HBM 显存时钟 (依具体 SKU 而定)
  ```
* **热降频与功耗限制审计：** 持续轮询 `nvidia-smi dmon -s pct -d 1`（功耗、时钟、温度、降频原因位）。任何采样出现 `HW Thermal Slowdown` 或 `SW Power Cap` 都会使横向吞吐对比失效。
* **CPU / *NUMA* 与客户端隔离：** 将压测负载生成器运行在与 GPU 推理服务器 Python 调度器及 *NCCL worker* 线程相互隔离的 CPU 核心（`taskset`）与独立 *NUMA* 节点上（或跨 25/100GbE 的独立宿主机），确保客户端 JSON/*SSE* 解析绝不窃取调度器 CPU 周期。
* **操作系统后台噪声：** 在测量窗口期间禁用定时任务（cron jobs）、日志轮转、容器自动更新以及操作系统 swap（`swapoff -a`）。

---

## 6. 严谨的延迟与百分位数定义

平均值（$\mu$）会掩盖尾部延迟灾难。生产级基准测试必须在充分大样本（预热后 $N \ge 1{,}000$ 个请求）上报告 ***P50*（中位数）、*P95*、*P99*（以及当 $N \ge 5{,}000$ 时的 *P99.9*）**，并附带**经验累积分布函数（*eCDFs*）**。

设某个请求在预定时间 $t_{\text{sched}}$ 到达，在 $t_1$ 收到第一个非空 *token* 分块，在 $t_2, \dots, t_{M}$ 收到后续 *tokens*（$M = N_{\text{out}}$），并在 $t_M$ 完成：

1. ***TTFT*（首 *Token* 时间）：**
   $$\text{TTFT} = t_1 - t_{\text{sched}}$$
   涵盖客户端序列化 + 网络入口 + **调度器队列等待** + *prompt prefill* + 首 *token* 采样 + *SSE* 返回。务必区分*端到端客户端 TTFT* 与*引擎内部 TTFT*（后者不含网络与 *API gateway* 开销）。
2. ***ITL*（*Token* 间延迟）：**
   $$\text{ITL}_i = t_i - t_{i-1}, \quad \forall i \in \{2, \dots, M\}$$
   捕获**每一次单步抖动**。如果一次长 *chunked prefill* 每隔 $100$ 个 *tokens* 阻塞活跃 *decode* 请求 $180\text{ ms}$，***TPOT* 会把这个停顿平均抹平**，而 ***P99 ITL*** 则会精准暴露用户眼中的 $180\text{ ms}$ 文本卡顿！
3. ***TPOT*（每输出 *Token* 时间）：**
   $$\text{TPOT} = \frac{t_M - t_1}{M - 1} = \frac{1}{M-1}\sum_{i=2}^{M} \text{ITL}_i$$
   衡量单个请求的平均 *decode* 节奏。适用于 *SLA* 吞吐容量规划（$\text{用户 Token 速率} = 1/\text{TPOT}$），但对请求内部的微停顿完全盲视。*（边界情况：输出 $M \le 1$ 个 token 的请求没有定义的 TPOT/ITL，必须显式过滤并记录其计数，绝不能静默强转为零。）*
4. ***E2E* 请求延迟：**
   $$L_{\text{E2E}} = t_M - t_{\text{sched}} = \text{TTFT} + \sum_{i=2}^{M} \text{ITL}_i$$

---

## 7. 科学有效的开环 *Benchmark* 框架流程图

```mermaid
flowchart TD
    Config["固定配置 (Seed, 到达率 Lambda, 数据集, SLA)"] --> Isolate["噪声隔离 (锁定 GPU 时钟, 禁用 Swap, Taskset 绑核客户端)"]
    Isolate --> Warmup["预热阶段 (JIT/Triton + CUDA 分配器 + CUDA Graphs + 热平衡)"]
    Warmup --> CacheReset{"是否冷 Prefill 测试?"}
    CacheReset -->|"是"| Flush["禁用前缀缓存或前置唯一 Nonce"]
    CacheReset -->|"否"| KeepCache["保留温热前缀状态 + 记录命中率"]
    Flush --> Poisson["开环调度器 (t_k = cumsum(Exp(1/Lambda)))"]
    KeepCache --> Poisson
    Poisson --> AsyncPool["异步 HTTP/gRPC 客户端池 (追踪 client_dispatch_skew)"]
    AsyncPool --> Telemetry["逐请求与逐 Token 时间戳 -> 不可变 JSONL"]
    Telemetry --> Agg["统计聚合器 (P50 / P95 / P99 TTFT, ITL, TPOT, E2E + Bootstrap CI)"]
```

---

## 8. 闭环 *Coordinated Omission* vs. 开环 *Poisson* 时序对比

```mermaid
sequenceDiagram
    participant Gen as "负载生成器"
    participant Queue as "服务器请求队列"
    participant GPU as "推理引擎 (GPU)"

    Note over Gen,GPU: 有缺陷的闭环测试 (N=2 workers) 遭遇 1000ms GPU 停顿
    Gen->>Queue: "在 t=0ms 发送 Req 1 与 Req 2"
    Queue->>GPU: "执行 Req 1 与 Req 2"
    Note over GPU: "服务器停顿 1000ms (JIT / 长 Prefill / GC)"
    Note over Gen: "Workers 阻塞等待 - 生成零个新请求!"
    GPU-->>Gen: "Req 1 与 Req 2 在 t=1050ms 完成"
    Gen->>Queue: "在 t=1050ms 发送 Req 3 与 Req 4 (队列空，虚假的低 P99)"

    Note over Gen,GPU: 科学有效的开环 Poisson (Lambda = 20 req/s)
    Gen->>Queue: "t=0ms: Req 1 | t=42ms: Req 2"
    Note over GPU: "服务器停顿 1000ms"
    Gen->>Queue: "t=95ms..t=980ms: Req 3..Req 21 按计划持续到达!"
    Note over Queue: "队列深度增长至 20+ 个待处理请求"
    GPU-->>Gen: "停顿在 t=1000ms 解除 -> 排空积压队列"
    Note over Gen: "Req 3..Req 21 记录到真实排队延迟 (捕获到 P99 TTFT > 900ms)"
```

---

## 导航

* **上一篇：** [← 02 — 云边协同架构](./02-hybrid-cloud-edge-architectures.md)
* **上级：** [关卡 12 概览](./README.md) · [主文档](../../README.md) · [教学大纲](../../syllabus.md)
* **下一篇：** [04 — *Pareto* 前沿分析 →](./04-pareto-frontier-analysis.md)
