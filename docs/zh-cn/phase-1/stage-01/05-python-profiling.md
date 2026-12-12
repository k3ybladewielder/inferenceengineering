# 05 — Python 性能剖析

[上一篇：04 — 热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md) | [关卡 1 目录](./README.md)

---

本文档教授如何测量并诊断一个 AI 推理服务器究竟是被 Python CPU 开销、内存泄漏，还是被 GPU 本身拖慢。下文先以平实的语言界定涉及的每一项 Python 运行时、性能剖析、GPU 执行以及 AI 推理术语。

## 核心概念与术语

### 1. Python 运行时、并发与操作系统进程
* ***CPython*、字节码与引用计数（*Reference Counting*）：** 标准 Python（***CPython***）将代码编译为**字节码**指令，并用每个对象上的**引用计数**（`PyObject->ob_refcnt`）追踪对象生命周期。
* **操作系统进程（*OS Process*）、*PID*、线程（*Thread*）、*RSS* 与 *OOM-Killer*：** **操作系统进程**（由 **PID**，即进程 ID 标识）是一个拥有独立私有内存的隔离运行程序。**线程**是进程内部共享同一块内存的执行流。***RSS*（常驻内存集，*Resident Set Size*）**是进程当前占用的物理 RAM 大小；若 *RSS* 无休止增长（**内存泄漏**），**Linux OOM-killer** 会终止该进程。
* **互斥锁（*Mutex*）、条件变量（*Condition Variable*）与 *GIL*（全局解释器锁）：** **互斥锁**与**条件变量**用于协调线程，防止两个线程同时破坏共享数据。CPython 用一把全局锁——***GIL***——保护其非原子的引用计数，同一时刻**仅允许一个线程执行 Python 字节码**（大约每隔 `sys.getswitchinterval()` = 5 ms 切换一次，除非某个 C 扩展通过 `Py_BEGIN_ALLOW_THREADS` 显式释放该锁）。***GIL Convoying***（GIL 护航/阻塞效应）发生在一个线程因繁重的 CPU 工作（如 **`asyncio`/FastAPI** HTTP JSON 解析或 **Pydantic** 校验）持续持有 GIL 时，导致另一个仅需 GIL 来发射下一步 GPU 计算的线程陷入饥饿。
* **进程隔离与 *FFI*（`multiprocessing`、ZeroMQ IPC、`PyO3`/`nanobind`）：** 为了绕开 *GIL*，服务器要么运行独立进程（`multiprocessing`）并通过 **ZeroMQ IPC（进程间通信）**通讯，要么通过 ***FFI***（`PyO3`/`nanobind`）将 CPU 工作移入释放 *GIL* 的 C++/Rust 扩展中。

### 2. CPU 与内存剖析概念
* **确定性剖析（*Deterministic Profiling*）vs. 采样剖析（*Sampling Profiling*）与海森堡失真（*Heisenberg Distortion*）：** **确定性剖析**会在每一次函数调用和返回时挂钩，以拖慢程序为代价换取精确调用次数（**海森堡失真**：剖析器本身改变并扭曲了你试图测量的耗时）。**采样剖析**则周期性地暂停或窥视程序（例如每秒 250 次 = 250 Hz），开销 <1–2%。
* **`cProfile`（`sys.setprofile`、`ncalls`、`tottime`、`cumtime`）：** Python 内置的确定性剖析器（`sys.setprofile`）。它报告 **`ncalls`**（调用次数）、**`tottime`**（严格消耗在该函数自身内部的时间）以及 **`cumtime`**（该函数及其所调用的全部子函数的累计时间）。
* **`tracemalloc`（`PyMem_*` / `PyObject_*`、`nframe`）：** Python 内置的 CPU 堆分配器追踪工具。它记录 Python 堆分配的精确源代码行号及调用栈深度（**`nframe`**）（不追踪 GPU VRAM 或原生 C `malloc`）。
* **`py-spy` 与火焰图（*Flamegraphs*）：** **`py-spy`** 是一个外部采样剖析器，通过读取运行中进程的内存（`process_vm_readv`，需要 `CAP_SYS_PTRACE` 或同用户权限）工作，完全不触碰 *GIL*，可捕获 Python + C/C++/Rust 调用栈（`--native`）、持有 GIL 的线程（`--gil`）或睡眠线程（`--idle`）。其输出为**火焰图（*Flamegraph*）**：**Y 轴**代表调用栈深度（底部是调用者，顶部是当前活跃的叶子函数），而 **X 轴**代表按字母顺序排列的**采样占比**（**不是**按时间先后排列！）。

### 3. CUDA、GPU 执行与 `torch.profiler`
* **GPU *SMs*、*Tensor Cores* 与 *HBM*：** GPU 包含数十个**流式多处理器（*SMs*）**，内部装有 ***Tensor Cores***（快速矩阵运算单元）并由高速 ***HBM*（高带宽内存）**供数。`nvidia-smi dmon` 可实时监控 *SM* 与显存利用率。
* ***CUDA Runtime*、*CUDA Driver*、*CUDA Stream* 与异步发射：** 程序通过 ***CUDA Runtime / Driver*** 与 NVIDIA GPU 交互。***CUDA Stream*** 是一个按序执行的 GPU 命令队列。正常情况下，**`cudaLaunchKernel`** 或 **`cudaMemcpyAsync`** 等 CPU 调用是**异步的**：CPU 在数微秒内把命令丢进 *stream* 队列就立即继续往下走，而 GPU 稍后再执行。
* **隐式 *CUDA* 同步（*Implicit CUDA Synchronization*）与 *GPU Bubbles*：** 如果 Python 请求一个存储在 GPU 上的值（通过 `tensor.item()`、`tensor.cpu()`、`tensor.numpy()`、`print(tensor)`，或 `torch.nonzero()` / `torch.unique()` 等动态形状操作），CUDA 会悄无声息地注入 **`cudaMemcpyDtoH`**（设备到主机拷贝）+ **`cudaStreamSynchronize`**（或 `cudaDeviceSynchronize`），冻结 CPU 直到整个 GPU 队列排空。这会在 GPU 时间线上留下空荡荡的空闲间隙——称为 ***GPU Bubbles***。
* **CPU 发射受限（*CPU-Launch-Bound*）vs. *GPU-Bound*、算子融合（*Operator Fusion*）与 *CUDA Graphs*：** 如果 GPU 执行完微小 *kernels* 的速度比 CPU 调用 `cudaLaunchKernel` 还要快，该负载就是 ***CPU-launch-bound***（可通过 **`torch.compile` JIT** 或 ***Triton*** 进行**算子融合**，或通过 ***CUDA Graphs*** 在单次发射中重放整串 *kernels* 来解决）。如果 GPU *SMs* 或 *HBM* 持续 >85% 繁忙且没有间隙，则属于 ***GPU-bound***。（`cudaMalloc` 分配 GPU VRAM；**cuBLAS 启发式调优**在第 0 步选择最快的矩阵 *kernels*。）
* **`torch.profiler`、*CUPTI*、*ATen/Autograd* 与 *Perfetto*：** **`torch.profiler`** 将 PyTorch 的 C++ ***ATen/Autograd*** CPU 追踪与 **NVIDIA *CUPTI*（CUDA Profiling Tools Interface）**硬件 GPU 时间戳（通过 **`correlation_id`** 关联）融合为统一时间线，可在 ***Perfetto*（`ui.perfetto.dev`）**或 Chrome Tracing 中查看。使用 `schedule(wait, warmup, active, repeat)` 可跳过冷启动噪声，`record_function` 用于添加自定义标签。
* ***Pinned Memory*、*SIMD*、*SoA* 与 *False Sharing*：** ***Pinned H2D/D2H memory*** 支持主机 RAM 与 GPU 之间的全速 DMA 传输。***SIMD***（CPU 向量指令）、***SoA***（数组结构体）和 ***False Sharing***（跨线程缓存行争用）是 [04 — 热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md) 中介绍的 CPU 热路径优化概念。

### 4. LLM 推理指标与操作
* ***Tokens/s*、*TTFT*、*ITL* 与 *Roofline Model*：** 推理速度以每秒输出 ***tokens/s***、***TTFT*（首字延迟）**和 ***ITL*（词元间延迟）**衡量。***Roofline model*** 将实测速度与硬件的理论算力和显存带宽上限进行对比。
* ***Decode Loop*、`EOS_ID` 与 *KV Metadata*：** ***decode loop*** 每步生成一个 *token* 直至 **`EOS_ID`**（序列结束 *token*）。***KV metadata*** 追踪 Key-Value 注意力缓存块。
* ***BPE Pre-Tokenizer*、*SSE Streaming* 与 *Transformer Ops*：** ***BPE pre-tokenizers*** 在编码前用正则表达式切分文本；***SSE*（*Server-Sent Events*）**通过 HTTP 以 JSON 格式流式推送 *tokens*。***RMSNorm***、***RoPE***（旋转位置编码）、***QKV bias*** 和 ***SiLU*** 是每层中的小型神经网络算子；**量化**、***FlashAttention*** 与**批处理（*Batching*）**则是 GPU 级优化。

---

## 1. 推理流水线中的 Python *GIL* 瓶颈

在标准 CPython（3.8–3.12，以及 3.13+ 的默认构建）中，每个 Python 对象都使用非原子的引用计数（`PyObject->ob_refcnt`）来记录有多少变量指向它。每当 Python 执行 `x = y` 时，该计数器递增；当 `x` 离开作用域时，计数器递减。如果两个操作系统线程在没有锁的情况下同时更新这些计数器，计数就会损坏并引发内存泄漏或崩溃。为此，CPython 强制实施**全局解释器锁（*GIL*）**：一把单一的互斥锁 + 条件变量，**同一时刻只允许一个线程执行 Python 字节码**。

*（注：Python 3.13 通过 PEP 703 `python3.13t` 引入了实验性的自由线程构建，但如今生产级的 CUDA/PyTorch 推理生态仍主要受限于 *GIL*。）*

### 1.1 *GIL* 如何让 GPU 陷入饥饿

1. **切换间隔（`sys.getswitchinterval()` = 5 ms）：** 一个 Python 线程会一直持有 *GIL*，直到执行满 5 ms 字节码、遇到 I/O，或者进入一个显式调用 `Py_BEGIN_ALLOW_THREADS`（释放 *GIL*）的 C 扩展。
2. ***GIL Convoying*：** 假设 Thread A 运行一个 `asyncio`/FastAPI HTTP 服务器来解析传入的 JSON *prompts*，而 Thread B 运行 PyTorch *decode* 调度循环来分派 CUDA *kernels*。尽管 **PyTorch 在其 C++/CUDA *kernels* 内部会释放 *GIL***，但在相邻两次 *kernel* *之间*的每一行 Python 代码（遍历 *batch* 条目、检查 `if request.finished:`、切片列表、Pydantic 校验）都必须重新获取 *GIL*。如果 Thread A 持有 *GIL* 长达 4 ms 去解析 JSON，Thread B 就会卡死——于是 **GPU 在跑完当前步后陷入 100% 空闲**，干等下一次 *kernel* 发射！
3. **架构缓解：** 生产级 *serving engines* 将 GPU 调度器隔离在专用的操作系统进程中（`multiprocessing` / ZeroMQ IPC），把 HTTP/*tokenization* 放在独立的工作进程或能释放 *GIL* 的异步 Rust/C++ 线程中运行，并持续进行性能剖析以发现隐蔽的 *GIL* 串行化。

---

## 2. 采样剖析 vs. 确定性剖析

当一台 LLM 服务器比预期慢时，`nvidia-smi` 显示 30% GPU 利用率**并不**意味着 GPU 算得很快——它意味着 GPU 有 70% 的时间都在空闲等待 CPU、Python *GIL* 或同步停顿。选择正确的剖析器取决于你是需要检查 Python 字节码开销、原生 C++/Rust 扩展、主机内存泄漏，还是 CPU 到 GPU 的交接过程：

| 剖析器 | 机制 | 开销 | 可见性 | 最佳应用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **`cProfile`** | 确定性剖析（在每次 Python `call`/`return`/`c_call` 挂载 `sys.setprofile` 钩子） | 在紧凑 Python 循环上**极高（2x–10x 减速）** | 精确调用次数、Python 与 C 调用边界的 `tottime`、`cumtime` | 纯 Python 逻辑的微基准测试；**在生产环境中不安全**且会扭曲异步 GPU 时序 |
| **`py-spy`** | 经由 Linux `process_vm_readv` 的进程外采样（以 100–1000 Hz 读取目标栈） | **可忽略（<1–2%）**；零目标代码改动 | Python 调用栈 + 原生 C/C++/Rust 帧（`--native`）+ GIL 状态（`--gil`） | 生产环境火焰图、定位 *GIL* 瓶颈与隐蔽的原生 CPU 热点 |
| **`tracemalloc`** | 挂钩 CPython `PyMem_*` / `PyObject_*` 分配器 | **中等到高**（随 `nframe` 回溯深度增加） | **CPU Python 堆**分配的精确源代码行 + 大小（**不含 GPU VRAM！**） | 捕捉请求队列、*KV metadata* 或 *tokenizer* 缓存中的主机 RAM 泄漏 |
| **`torch.profiler`** | *CUPTI*（CUDA Profiling Tools Interface）+ PyTorch ATen/Autograd CPU 追踪钩子 | 活跃追踪窗口期间**中等**（配合 `schedule=` 使用） | 统一的 CPU + CUDA Runtime + GPU Kernel 时间线（Chrome/Perfetto JSON） | 定位 GPU *kernel* 间隙、CPU 发射开销以及隐式 `.item()` / `.cpu()` 同步停顿 |

---

## 3. 确定性剖析（`cProfile`）与分配追踪（`tracemalloc`）

### 3.1 `cProfile`：正确解读 `tottime` vs. `cumtime`

```python
import cProfile
import pstats

with cProfile.Profile() as pr:
    run_inference_batch(requests)

stats = pstats.Stats(pr).sort_stats("cumtime")
stats.print_stats(20)
```

* **`ncalls`：** 精确调用次数（例如对某个小辅助函数调用 `500000` 次，说明循环开销已主导工作）。
* **`tottime`（自身耗时）：** *严格*消耗在该函数内部的时间，不含子调用。纯 Python 函数中的高 `tottime` 表明存在 CPU 密集型字节码工作，应迁移到向量化 NumPy/Rust/C++。
* **`cumtime`（累计耗时）：** 消耗在该函数*加上*其全部被调用者中的时间。注意：调用了 `cudaStreamSynchronize` 的 C 函数会在 `built-in method item` 或 `method 'cpu' of 'torch._C.TensorBase'` 中显示为单个极高的 `tottime`——这会掩盖时间究竟花在了 CPU 计算还是 GPU 等待上！
* **海森堡失真：** 由于 `cProfile` 每次 Python 函数调用都会增加 ~500 ns–2 $\mu$s 开销，一个调用小型 Python 包装器 100,000 次的紧凑循环会被人为拖慢 5x–10x，彻底掩盖真实的 GPU 执行比例。

### 3.2 `tracemalloc`：排查主机内存泄漏

长期运行的推理服务器经常出现主机 *RSS* 缓慢攀升，直到被 Linux OOM-killer 杀掉。`tracemalloc` 可以精确定位是哪一行 Python 代码分配了未释放的 CPU 对象：

```python
import tracemalloc

tracemalloc.start(10)  # 每次分配最多捕获 10 层栈帧
snap1 = tracemalloc.take_snapshot()

for _ in range(1000):
    serve_one_request()

snap2 = tracemalloc.take_snapshot()
for stat in snap2.compare_to(snap1, "lineno")[:10]:
    print(f"{stat.traceback.format()[0]} | +{stat.size_diff / 1024:.1f} KiB ({stat.count_diff} blocks)")
```

> **关键作用范围边界：** `tracemalloc` 仅追踪经由 CPython `PyMem` API 路由的分配（Python 字典、字符串、列表，以及当 NumPy 的 `PyDataMem` 钩子激活时的 NumPy 数组）。它**不追踪** `cudaMalloc` 分配的 GPU VRAM（VRAM 请使用 `torch.cuda.memory_snapshot()` / `torch.cuda.max_memory_allocated()`），也**不追踪**扩展内部绕过 `PyMem` 的原生 C++/Rust `malloc` 分配。

---

## 4. 使用 `py-spy` 生成采样火焰图

`py-spy` 从外部附加到正在运行的 *PID*（需要 `CAP_SYS_PTRACE` 或同用户权限），在不暂停 *GIL* 的情况下异步采样调用栈：

```bash
# 1. 以 250 Hz 捕获原生 C/C++/Rust + Python 栈帧持续 30 秒，输出交互式 SVG 火焰图
py-spy record -p $(pgrep -f serve.py) --native --rate 250 --duration 30 -o flamegraph.svg

# 2. 仅隔离出正在积极持有 GIL 的线程（直接暴露 GIL 竞争！）
py-spy top -p $(pgrep -f serve.py) --gil

# 3. 包含空闲/睡眠线程（显示阻塞在锁、I/O 或 cudaStreamSynchronize 上的线程）
py-spy record -p $(pgrep -f serve.py) --native --idle -o flamegraph_with_idle.svg
```

### 4.1 如何正确阅读火焰图（*Flamegraph*）

1. **Y 轴 = 调用栈深度：** 最底部条形是进程/线程入口点（`_start` / `run_loop`）；向上追溯代表调用者 $\rightarrow$ 被调用者；**最顶部边缘**即为采样瞬间正在 CPU 上执行的叶子函数。
2. **X 轴 = 采样占比（不是时间！）：** 同一深度的栈帧按**字母顺序**排序，*而非按时间顺序*。一个宽条**并不**意味着“某一次耗时 10 秒的慢调用”；它意味着**该函数在所有捕获样本中出现在调用栈上的比例占 X%**（既可能是调用了一次很慢的函数，也可能是被调用了 1,000,000 次！）。
3. **诊断形态特征：**
   * **顶部的宽大平顶高原（*Wide Flat Plateaus*）：** 真正的 CPU 瓶颈！例如：*BPE* 预分词器中的 `re.findall`、流式 *SSE* 格式化期间的 `json.dumps`，或非锁页 H2D 暂存拷贝引发的 `libc.so` `memcpy`。
   * **宽阔的 `libpthread` / `take_gil` / `cudaStreamSynchronize` 高塔：** 等待/同步瓶颈（配合 `--idle` 和 `--native` 排查）。
   * **又深又窄的尖塔：** 框架/Pydantic/PyTorch 分派器开销；可通过批处理调用或融合算子优化。

---

## 5. `torch.profiler` 与解读 Chrome / *Perfetto* 追踪

`py-spy` 只能看到 CPU，而 **`torch.profiler`** 则将 CPU 执行与 **NVIDIA *CUPTI*** 硬件时间戳融合进同一条同步时间线，可在 **`ui.perfetto.dev`**（或 `chrome://tracing`）中查看。

### 5.1 正确的插桩模式

切勿剖析第 0 步（CUDA 上下文初始化 + cuBLAS 启发式调优 + `torch.compile` JIT 会严重扭曲追踪结果）。务必使用 `schedule(wait, warmup, active, repeat)`：

```python
import torch
from torch.profiler import profile, ProfilerActivity, schedule

prof_sched = schedule(wait=5, warmup=2, active=3, repeat=1)

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_sched,
    record_shapes=True,
    with_stack=True,
    profile_memory=False,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./traces"),
) as prof:
    for step in range(10):
        with torch.profiler.record_function("scheduler_and_prep"):
            batch = prepare_batch()
        with torch.profiler.record_function("model_forward"):
            logits = model(batch)
        with torch.profiler.record_function("sample"):
            next_tok = torch.argmax(logits[:, -1, :], dim=-1)
        prof.step()  # 标记 schedule 的迭代边界
```

### 5.2 解读 *Perfetto* / Chrome Trace 时间线

把 CPU 与 GPU 的关系想象成餐厅的点餐台：CPU 在几微秒内把 *kernel* 工单（`cudaLaunchKernel`）丢进 *CUDA Stream* 队列并立刻转身准备下一步，而 GPU 在后台异步消化这些排队的工单。一条健康的 *GPU-bound* 追踪曲线在 *CUDA Stream* 轨道上看起来像**一堵紧密排列的 GPU *kernels* 实心墙**，而 CPU `cudaLaunchKernel` 切片则在时间上**领先**于 GPU（异步排队）：

1. **CPU 线程轨道（`python` / `pt_autograd_0`）：**
   * 显示 `record_function` 标签、ATen C++ 分派器（`aten::mm`、`aten::scaled_dot_product_attention`）以及 **CUDA Runtime 调用**（`cudaLaunchKernel`、`cudaMemcpyAsync`、`cudaStreamSynchronize`、`cudaDeviceSynchronize`）。
   * **Kernel 发射开销（*Kernel Launch Overhead*）：** 每次 `cudaLaunchKernel` 在 CPU 上耗时 **~3–15 $\mu$s**。如果一个 *decode batch* 发射了 300 个微小 *kernels*（*RMSNorm*、*RoPE*、*QKV bias*、残差相加、*SiLU*），而每个在 H100 上只执行 **4 $\mu$s**，那么 CPU 分派将耗时 $300 \times 8\text{ }\mu\text{s} = 2.4\text{ ms}$，而 GPU 总计算时间却只有 $1.2\text{ ms}$！GPU 流轨道上会出现 **50% 的空闲间隙（“*bubbles*”）**——这就是典型的 ***CPU-launch-bound*** 执行（在关卡 8 中通过算子融合与 *CUDA Graphs* 解决）。
2. **关联流向箭头（*Correlation Flow Arrows*）：** 点击 CPU 轨道上的一个 `cudaLaunchKernel` 切片，会画出一条**流向箭头**指向 `stream 7` 上对应的 GPU *kernel* 切片（由 *CUPTI* `correlation_id` 匹配）。发射与执行之间较长的水平距离说明 CPU 成功跑在前面（队列深度充足）；零距离则说明 CPU 落后了，GPU 正在挨饿！
3. **GPU 流轨道（`stream 7` / 计算与 `stream 14` / 拷贝）：**
   * 检查连续 GPU *kernel* 矩形之间的**间隙（空白 / *bubbles*）**。每一微秒的间隙都意味着 *Tensor Cores* 和 *HBM* 带宽处于 **0% 利用率**。
4. **隐式 CUDA 同步点（第一号隐形性能杀手）：**
   PyTorch 操作正常情况下是**异步的**——CPU 把 *kernel* 压入 *CUDA stream* 后便立即返回。然而，任何需要在主机 CPU 上读取 GPU 数值的操作都会悄然注入一次 **`cudaMemcpyDtoH` + `cudaStreamSynchronize`**，阻塞 CPU 直到*整个已排队的 GPU 流水线彻底排空*：
   * **`tensor.item()`** / `int(tensor)` / `float(tensor)`（例如在发射下一步之前在 *decode loop* 里检查 `if next_token.item() == EOS_ID:`！）
   * **`tensor.cpu()`** / **`tensor.numpy()`**（默认流上的同步 D2H 拷贝）
   * **`print(tensor)`** 或 Python `bool(tensor > 0)` / `if tensor:`
   * **动态形状操作，如 `torch.nonzero(mask)` 或 `torch.unique()`**（CPU 在不知道 GPU 上有多少元素匹配之前无法分配输出张量 $\implies$ 强制同步！）。

---

## 6. GPU 饥饿时间线：*GIL* 竞争 + 隐式同步

下面的时序图展示了一个看似无害的 *decode loop* 如何因关卡 1 的两个问题叠加而遭受严重的 GPU 饥饿：先是另一个线程在 *tokenization*/JSON 解析期间霸占了 Python *GIL*，紧接着又触发了一次隐式 `.item()` 同步停顿。

```mermaid
sequenceDiagram
    autonumber
    participant HTTP as "Thread A - FastAPI / JSON (持有 GIL)"
    participant Sched as "Thread B - PyTorch Decode 循环"
    participant CUDA as "CUDA Driver / Stream 队列"
    participant GPU as "GPU SMs & Tensor Cores"

    Sched->>CUDA: 入队 Layer 0..32 kernels (异步, ~300 us CPU)
    CUDA->>GPU: 执行 Layer 0..32 (~1.5 ms GPU 工作)
    Note over Sched,GPU: GPU 忙碌的同时，CPU 本应立即准备 Step t+1
    Sched->>Sched: 调用 next_tok.item() (隐式同步!)
    Sched->>CUDA: 静默发出 cudaMemcpyDtoH + cudaStreamSynchronize
    Note over Sched: Thread B 阻塞 1.5 ms 等待 GPU 排空!
    GPU-->>CUDA: Step t 完成，GPU 陷入 100% 空闲 (Bubble!)
    CUDA-->>Sched: 返回标量 token ID，Thread B 唤醒
    HTTP->>HTTP: 获取 GIL 解析 50 KB JSON + 正则 tokenize (4 ms)
    Sched->>Sched: 阻塞等待 GIL! 无法发射 Step t+1
    Note over GPU: GPU 持续完全空闲 4.0 ms!
    HTTP-->>Sched: 在切换间隔 / C 调用后释放 GIL
    Sched->>CUDA: 终于发射 Step t+1 kernels
```

---

## 7. 诊断决策流程图：*CPU-Bound* vs. *GPU-Bound* 流水线

每当推理吞吐量（*tokens/s*）或延迟（*TTFT* / *ITL*）未达硬件 *Roofline* 预期时，请遵循下方的系统化排查流程：

```mermaid
flowchart TD
    Start["观测到推理缓慢 (低 Tokens/s 或高 ITL)"] --> CheckGPU["检查 GPU SM / HBM 利用率 (nvidia-smi dmon / Perfetto)"]
    CheckGPU -->|"GPU > 85% 繁忙，无 Stream 间隙"| GPUBound["GPU-Bound (受限于算力或 HBM 带宽)"]
    GPUBound --> Stage23["进入关卡 2/3/6/8 (量化, FlashAttention, Batching)"]

    CheckGPU -->|"GPU < 75% 繁忙，Kernels 间存在间隙"| Capture["捕获 torch.profiler Chrome Trace (wait=5, active=3)"]
    Capture --> SyncCheck{"看到长耗时 cudaStreamSynchronize 或 cudaMemcpyDtoH?"}

    SyncCheck -->|"是"| SyncFix["在 Perfetto 中定位调用 Python 栈: 移除 .item() / .cpu() / nonzero() 或改用异步事件 + Pinned D2H"]
    SyncCheck -->|"否"| LaunchCheck{"CPU 轨道塞满微小 cudaLaunchKernel 调用?"}

    LaunchCheck -->|"是 (CPU 发射开销 > GPU Kernel 耗时)"| LaunchFix["CPU Launch-Bound: 算子融合 (torch.compile / Triton) 或启用 CUDA Graphs"]
    LaunchCheck -->|"否 (CPU 轨道存在大段空白/Python 间隙)"| PySpy["运行 py-spy record --native --gil -p PID"]

    PySpy --> GILCheck{"在 take_gil 或线程竞争中耗时极高?"}
    GILCheck -->|"是"| GILFix["GIL-Bound: 将 GPU 循环隔离到独立进程，并在 C++/Rust FFI 中释放 GIL"]
    GILCheck -->|"否 (Python / 原生代码出现宽阔 CPU 高原)"| CPUHot["CPU Hot-Path 瓶颈: SIMD 向量化、修复 SoA/False Sharing、迁移至 PyO3/nanobind"]
    PySpy --> LeakCheck["主机 RAM 随时间持续增长? 运行 tracemalloc 快照对比"]
```

---

## 页面导航

* **上一篇：** [04 — 热路径上的 C/C++ 与 Rust](./04-c-cpp-and-rust-on-the-hot-path.md)
* **上级：** [关卡 1 目录](./README.md)
