# 04 — 热路径上的 C/C++ 与 Rust

[上一篇：03 — 面向 I/O 与内存的 Linux 内部机制](./03-linux-internals-for-io-and-memory.md) | [关卡 1 目录](./README.md) | [下一篇：05 — Python 性能剖析](./05-python-profiling.md)

---

本文档解释为什么 Python 会在 GPU 操作之间的 CPU 步骤中成为瓶颈，以及系统级语言（C、C++ 与 Rust）如何通过可预测的内存管理、缓存友好的数据布局、并行执行与 *zero-copy* 张量共享来彻底消除这些开销。下文先以平实的语言界定涉及的每一项系统、硬件与 AI 推理术语。

## 核心概念与术语

### 1. Python 开销与为何系统语言至关重要
* **热路径（*Hot Path* / *Critical Path*）：** 在每一个生成 *token* 上都会执行的精确代码序列——此处的任何延迟都会直接增加用户感知的延迟。
* ***CPython*、字节码（*Bytecode*）与装箱（*Boxing*）：** 标准 Python（***CPython***）将源代码编译为**字节码**指令，并在一个软件**解释器循环（*interpreter loop*）**（`_PyEval_EvalFrameDefault`）中逐条执行。每一个 Python 整数（`PyLongObject`）或浮点数（`PyFloatObject`）都是**装箱的（*boxed*）**——被包裹在一个约 ~28 字节且带有**引用计数（*reference count*）**的堆对象中，而非以原始 4 字节数字的形式存储。
* **指针追踪（*Pointer Chasing*）与 *GIL*：** Python 的 `list[int]` 本质上是一个由散布在 RAM 各处的内存地址（**指针**）组成的数组。顺着这些随机地址跳转（***pointer chasing***）会引发缓慢的 ***DDR5*** 内存未命中。此外，CPython 的 ***GIL*（全局解释器锁）**同一时刻仅允许一个线程运行 Python 字节码，彻底阻断了多核 CPU 并行。

### 2. 内存管理范式（C、C++ 与 Rust）
* **堆（*Heap*）vs. 栈（*Stack*）、`malloc`/`free` 与分配器锁竞争（*Allocator Contention*）：** 程序将临时局部变量存放在高速的每线程**栈**上，而将动态大小的数据存放在共享**堆**上（通过 `malloc`/`free` 或对齐的 `aligned_alloc`）。通用分配器（如 glibc 的 **`ptmalloc2`**）使用内部锁，会拖慢多线程代码。手动 `malloc`/`free` 则存在**内存泄漏（*memory leaks*）**（忘记释放）、**释放后使用（*use-after-free*）**（读取已释放内存）以及**双重释放（*double-free*）**等 Bug 风险。
* **区域 / 线性碰撞分配器（*Arena / Bump Allocator*）：** 与其反复分配和释放数千个小对象，***arena (bump) allocator*** 预先保留一整块连续内存，分配时只需简单地将偏移指针向前推进，并在一步结束时将偏移量重置为 `0`。
* **C++ *RAII*、`std::unique_ptr`、`std::span` 与 *Sanitizers*：** ***RAII*（资源获取即初始化，*Resource Acquisition Is Initialization*）**将资源清理（堆内存、文件句柄、**`mmap`** 区域、***CUDA streams***、*pinned buffers*）绑定到对象生命周期上：**构造函数**获取资源，**析构函数**在离开作用域时自动释放资源，避免了**垃圾回收器（*GC*）停顿**。**`std::unique_ptr`** 强制单一所有权；**`std::span`** 是轻量级的 `(pointer, length)` 视图（但若底层缓冲区发生扩容，C++ 仍允许出现**悬空视图 *dangling views*** 或**迭代器失效 *iterator invalidation***，需在测试阶段配合 `-fsanitize=address,thread` 等 ***Sanitizers*** 捕获）。
* **Rust 所有权（*Ownership*）、仿射类型（*Affine Types*）、借用检查器（*Borrow Checker*）、生命周期（*Lifetimes*）与 `Send`/`Sync`：** Rust 在编译期以零运行时成本强制保证内存与线程安全。其**仿射类型系统**赋予每个值**唯一所有者**（**移动 *moving*** 会转移所有权并使旧变量失效）。**借用检查器**强制执行 **XOR 可变性规则（*XOR Mutability Rule*）**：在任意时刻，一个值要么拥有*多个*只读共享引用（`&T`），要么拥有*唯一一个*独占可变引用（`&mut T`），而**生命周期（`'a`）**证明没有任何引用能活得比其所有者更久。**`Send`**（可安全跨线程移动）和 **`Sync`**（可安全跨线程共享 `&T`）*traits* 在编译期即消灭了**数据竞争（*data races*）**。

### 3. CPU 缓存、数据布局与多核并发
* ***L1d* / *L2* / *L3* 缓存、64 字节 *Cache Lines* 与硬件预取器：** CPU 核心以固定的 **64 字节 *cache lines*** 为单位将 RAM 读入高速片上 ***L1d/L2/L3*** 缓存。**硬件步长预取器（*hardware stride prefetcher*）**会预测顺序读取并提前抓取后续 *cache lines*。
* ***AoS*（结构体数组，*Array of Structures*）vs. *SoA*（数组结构体，*Structure of Arrays*）：** 按条目存储为一个结构体数组（***AoS***）会把不相关的字段混在一起，当循环只需要其中一个字段时会严重浪费缓存空间。将每个字段分别归组到各自连续的数组中（***SoA***），可在每条 64 字节 *cache line* 内紧密打包 16 个 4 字节值，实现峰值缓存与向量效率。
* **缓存一致性、*RFO* 与伪共享（*False Sharing*）：** CPU 核心通过 **ring/mesh 互联**以 64 字节粒度保持私有 L1/L2 缓存同步。写入单个字节会通过 ***RFO*（*Read-For-Ownership*）**申请整个 64 字节行的独占所有权，使其他核心上的副本失效。当两个线程更新位于**同一条** 64 字节 *cache line* 中的*不同*变量时，就会发生 ***false sharing***；修复方法是将每个槽位填充对齐到 64 字节（C++ 中用 `alignas(64)`，Rust 中用 `#[repr(align(64))]`）。

### 4. *SIMD* 向量化与多线程并行
* ***SIMD*（单指令流多数据流）、*AVX-512* 与 *ARM NEON*：** ***SIMD*** 指令同时对整向量数字执行相同的数学运算——例如 **x86 AVX-512** 上的 512 位 **`__m512`** 寄存器可装入 16 个 `float`（使用 ***FMA*** 融合乘加，或 `vpgatherdd` 等聚集指令），而 **ARM64 NEON** 上的 128 位 **`float32x4_t`** 寄存器可装入 4 个 `float`。
* **自动向量化（*Auto-Vectorization*）、内建函数（*Intrinsics*）、别名（*Aliasing*）与浮点结合律：** 编译器会尝试自动生成 *SIMD*（***auto-vectorization***），但只要指针可能重叠（**指针别名 *pointer aliasing***，可通过 C++ 的 `__restrict__` 或 Rust 的 `&mut` 规则解决）或循环存在顺序求和（**循环携带依赖 *loop-carried dependency***，因为 **IEEE-754 浮点**运算不满足结合律：$(a+b)+c \neq a+(b+c)$，除非使用 `-ffast-math` 或**展开 *unrolling*** 多个累加器），编译器就会放弃。**编译器内建函数（*Compiler intrinsics*）**允许程序员直接调用 *SIMD* 指令。
* **线程池（*Thread Pools*）、屏障（*Barriers*）、*OpenMP* 与 *Rayon*：** 与其为每个任务创建新的操作系统线程，**线程池**会复用持久化的工作线程（在**屏障 *barrier*** 处同步）。***OpenMP***（C/C++）通过 `#pragma omp parallel for` 并行化循环（`schedule(static)` vs. `schedule(dynamic, 1)`），并配合 `OMP_PROC_BIND`、`OMP_PLACES` 和 `OMP_NUM_THREADS` 调优以使线程保持在同一个 ***NUMA / L3 CCX（Core Complex）*** 域内，避免**超额订阅（*oversubscription*）**。***Rayon***（Rust）采用**工作窃取双端队列（*work-stealing deques*）**，使空闲线程自动从繁忙线程窃取任务。

### 5. *Zero-Copy FFI* 与 *DLPack* 协议
* ***FFI*（外部函数接口）、*C ABI* 与 `.so`：** ***FFI*** 允许 Python 调用打包在共享库（**`.so`**）中的已编译 C/C++/Rust 函数。***ABI*（应用二进制接口）**定义了精确的二进制内存布局与调用约定（***C ABI*** 是通用标准）。
* **`PyO3` / `maturin` 与 `nanobind`：** **`PyO3`**（搭配 **`maturin`** 与 Rust 的 **Cargo** 构建工具）直接从 Rust 构建 **PEP-517** Python 包，并通过 `py.allow_threads()` 释放 *GIL*。**`nanobind`**（比 `pybind11` 更快、更小的继任者）向 Python 暴露 C++17 函数与 **`nb::ndarray`** 视图，并通过 `nb::gil_scoped_release` 释放 *GIL*。
* ***DLPack*（`dlpack.h`、`DLManagedTensor`、`PyCapsule`）：** ***DLPack*** 是一个 *zero-copy C ABI* 标准，用于在框架（PyTorch、NumPy、C++、Rust）之间共享多维张量，而无需跨 ***PCIe***（***H2D***）或在 ***GPU HBM*** 内部（***D2D***）拷贝字节。`DLTensor` 描述原始 `data` 指针、`DLDevice`、`DLDataType`、`shape`、**`strides`**（每个维度的元素步长）和 `byte_offset`。**`__dlpack__`** 将 `DLManagedTensor`（外加清理 **`deleter`** 回调）封装在名为 `"dltensor"` 的 Python **`PyCapsule`** 中；**`from_dlpack`** 将其重命名为 `"used_dltensor"` 并在活动的 ***CUDA stream*** 上同步，从而使双方共享完全相同的 ***pinned host*** 或 GPU HBM 内存。

### 6. LLM 推理热路径任务
* ***Decode Loop*、*ITL*、*SLA* 与 *Speculative Decoding*：** 在 *token* 生成（***decode loop***）期间，***ITL*（词元间延迟）**是相邻两个输出 *token* 之间的时间间隔，受严格的延迟 ***SLAs*** 约束。***Speculative decoding*** 每步草拟多个候选 *token*，进一步压缩了单步的延迟预算。
* ***Tokenization*、*Grammar Masking*、*Sampling* 与量化：** ***BPE*（字节对编码）** *tokenization*（包含**正则预分词 *regex pre-tokenization*** 与 **ASCII/UTF-8** 扫描）将文本转换为 *token IDs*。***Logits***（原始词表得分）可由 ***FSM* 词表位掩码**过滤以强制结构化输出，随后进行 ***Top-$k$*** 与 ***Softmax*** *sampling*。其他 CPU *hot paths* 还包括 **INT4/FP8 权重反量化**、语义路由器中的**余弦相似度（*cosine similarity*）**、***beam search***、***Continuous Batching*** 调度器以及 ***KV-block tables***。

---

## 1. 为何 Python 会在推理热路径上折戟

在离线模型训练或批量分析中，Python 感觉很快，因为单次 PyTorch 调用（`y = x @ W`）99.9% 的时间都花在操作大张量的已编译 C++/CUDA *kernels* 内部。然而在**在线 LLM *serving*** 中，**逐 *token* 的 *decode loop*** 在每两次 GPU 前向传播之间都要在 Python 中跑一遍——更新请求队列、检查停止符、应用语法掩码以及分派下一批请求。消耗在 Python 中的每一微秒都直接位于**词元间延迟（*ITL*）**的关键路径上。对于一个以 10 ms/token（或在 *speculative decoding* 下以 2 ms/token）解码的 8B 快速模型，在 Python 中浪费 3 ms 会直接击穿延迟 *SLAs*：

* **字节码分派与装箱：** CPython 执行解释器循环（`_PyEval_EvalFrameDefault`），每条字节码操作码耗时 ~30–100 ns。每个整数（`PyLongObject`）或浮点数（`PyFloatObject`）都在堆上分配并带有引用计数（~28+ 字节而非 4 字节），彻底破坏 CPU L1/L2 缓存密度。
* **指针追踪：** 包含 128,256 个词表 *token* 的 Python `list[int]` 是一个散布在堆各处的 8 字节指针数组——必然导致 DDR5 缓存未命中并使 *SIMD* 向量化失效。
* ***GIL*：** 阻碍了 CPU 密集型的 *BPE tokenization*、正则预分词、JSON 语法位掩码以及批处理调度的多核并行。

将这些 *hot paths* 迁移到 **C/C++** 或 **Rust** 可以消除解释器开销，启用缓存对齐的连续内存，释放多核并行 + *SIMD* 威力，并通过 ***zero-copy FFI*** 和 ***DLPack*** 与 PyTorch/CUDA 无缝对接。

---

## 2. 内存管理范式：手动、*RAII* 与所有权/借用

### 2.1 手动内存管理（C）与自定义 *Arenas*

每个程序都使用两个 RAM 区域：一个高速的每线程**栈**（随着函数进入与返回自动分配和弹出固定大小的局部变量）以及一个共享**堆**（用于大小或生命周期超出单次函数调用的动态缓冲区）。在原生 C（`malloc`/`free`、`aligned_alloc(64, size)`）中，堆分配的生命周期完全由人工管理：
* **失效模式：** 内存泄漏（长期运行的 *serving* 进程在数天内缓慢 OOM）、释放后使用（破坏分配器元数据或 *logits*）、双重释放，以及通用分配器锁竞争（跨线程的 `ptmalloc2` arena 锁）。
* **推理模式 — *Arena / Bump Allocators*：** 与其为每个请求或 *token* 步骤调用 `malloc`/`free`，推理引擎预先分配一块连续大内存（例如对齐到 64B/2MB 的 64 MB 块），分配时仅用 **1–2 条 CPU 指令**推进单个偏移指针（`offset += aligned_size`），并在 *decode* 步骤结束时直接将 `offset = 0` 重置，完全无需逐对象的 `free()` 调用。

### 2.2 C++ *RAII*（资源获取即初始化）

C++ 将资源生命周期（堆内存、文件描述符、`mmap` 区域、*CUDA streams*、*pinned host buffers*）绑定到词法对象作用域：
* 构造函数获取资源（`cudaHostAlloc` / `mmap`）；析构函数（`~PinnedBuffer()`）在对象离开作用域时确定性地释放资源（`cudaFreeHost` / `munmap`）——即使发生异常也不例外，且**零垃圾回收停顿**。
* **现代惯用法：**
  * `std::unique_ptr<T, CustomDeleter>` 用于对原始/CUDA/MMAP 句柄的独占所有权。
  * `std::span<T>`（C++20）用于跨缓冲区的非拥有、零开销 `(pointer, length)` 切片。
* **隐蔽隐患：** C++ 仍然允许出现**悬空视图**（`std::span` 活得比其背后发生重分配的 `std::vector` 更久）以及跨线程的**迭代器失效**——这要求严格的工程纪律并借助 *sanitizers*（`-fsanitize=address,thread`）排查。

### 2.3 Rust 所有权、借用与无畏并发

Rust 通过其仿射类型系统在编译期静态强制保证 *RAII* **外加**别名/生命周期安全——且运行时成本为零：

1. **单一所有者：** 每个值恰好只有一个所有者；移动一个 `Vec<u32>` 会按值转移 `(ptr, len, cap)` 三元组，并在编译期使先前的绑定失效（彻底消除 *double-free*）。
2. **XOR 可变性规则（借用检查器）：** 在任意时间点，一个资源要么拥有：
   * **任意数量的不可变共享引用（`&T`）**，要么拥有
   * **唯一一个独占可变引用（`&mut T`）**。
3. **生命周期（`'a`）：** 编译器静态证明没有任何引用/切片（`&'a [f32]`）能活得比它所借用的缓冲区更久——使悬空 *span* 绝无可能。
4. **`Send` 与 `Sync` *Traits*：**
   * `Send`：可安全地跨线程转移所有权。
   * `Sync`：可安全地跨线程并发共享 `&T`。
   * **对推理的影响：** Rust 在**编译期**就能捕获多线程 *continuous-batch* 调度器、*KV-block* 表和并行 *tokenizers* 中的数据竞争，无需 *GIL*，也无需围绕只读共享词表/*trie* 表加运行时锁。

---

## 3. 面向数据的内存布局与缓存机制

### 3.1 结构体数组（*AoS*）vs. 数组结构体（*SoA*）

考虑在调度器或 *beam-search sampler* 中追踪 `N = 4,096` 个活跃序列状态（每个跟踪 `seq_id`、`cur_len`、`max_len`、`temperature`、`top_p`、`is_finished`，外加 64B 指针/填充）：

* ***AoS*（`struct SeqState { ... }; SeqState states[4096];`）：**
  如果一个热循环只需要检查 `is_finished` 并对全部 4,096 个序列递增 `cur_len`，每次步进都会跳过例如 64 或 128 字节——把用不到的字段（`temperature`、`top_p`、*prompt* 字符串）全部拉进 L1d 缓存，并**阻止连续 *SIMD* 加载**（被迫使用昂贵的 AVX-512 `vpgatherdd` 聚集指令）。
* ***SoA*（`struct SeqBatch { uint32_t* cur_len; float* temp; uint8_t* finished; ... };`）：**
  全部 4,096 个 `cur_len` 值连续存放在 `4096 * 4 = 16 KB` 中（**完全装入 32 KB L1d 缓存！**）。每条 64 字节 *cache line* 同时打包 **16 个 `cur_len` 值**，硬件步长预取器以峰值效率运行，AVX-512 单条指令即可处理 16 个元素。

### 3.2 64 字节一致性缓存行上的伪共享（*False Sharing*）

即使线程写入的是完全不相交的变量，CPU 缓存一致性依然以 **64 字节 *cache lines*** 为粒度运作（参见 [01 — 内存层级与总线](./01-memory-hierarchy-and-buses.md)）：

```cpp
// BAD: Thread 0..7 递增位于同一条 64 字节 cache line 内的相邻计数器！
uint64_t tokens_processed[8]; // 8 * 8B = 64 字节 -> 1 条单独的 cache line！
```

Core 0 的每一次递增都会向 Core 1–7 发出一次 *Read-For-Ownership*（*RFO*）失效请求，使这条单独的 64 字节行在 *ring/mesh* 互联上反复弹跳（**每次写入停顿 ~40–100 ns**——20x–50x 的性能暴跌！）。

**修复方案 — 显式 *Cache-Line* 对齐/填充：**
```cpp
// C++17: 将每个每线程槽位填充至 64 字节
struct alignas(64) AlignedCounter {
    uint64_t count = 0;
};
AlignedCounter tokens_processed[8];
```
```rust
// Rust: 将结构体对齐到 64 字节，确保数组元素绝不共享同一条 cache line
#[repr(align(64))]
struct AlignedCounter {
    count: u64,
}
```

---

## 4. *SIMD* 向量指令（*AVX-512* 与 *ARM NEON*）

诸如 **CPU 端 INT4/FP8 权重反量化**、**top-$k$ / softmax *logit* 过滤**、**语义路由器中的余弦相似度**以及 ***tokenizer* 中的 ASCII/UTF-8 扫描**等 CPU *hot paths*，借助 *SIMD* 可以实现 **4x–16x** 的加速。

### 4.1 自动向量化的局限 vs. 显式 *Intrinsics*

编译器（`gcc -O3`、`clang -O3`、`rustc -C target-cpu=native`）会尝试自动向量化，但常常因以下原因悄然放弃：
1. **指针别名（*Pointer Aliasing*）：** 编译器无法证明 `out` 不与 `in_a` 或 `in_b` 重叠（在 C/C++ 中通过 `__restrict__` 修复，而在 Rust 中由 `&mut` 与 `&` 规则自动保证！）。
2. **循环携带依赖（*Loop-Carried Dependencies*）：** 例如顺序累加 `sum += x[i]` 违背了 IEEE-754 浮点运算的非结合律，除非使用 `-ffast-math` 或手动多累加器展开。
3. **控制流 / 分支：** 循环内部存在不可预测的分支。

### 4.2 具体示例：*AVX-512* vs. *ARM NEON* 向量化点积

同时累加 4 个独立的向量和可以打断 4 周期的 *FMA* 流水线依赖链：

```cpp
// C++ AVX-512 点积 (16 个 float/通道, 2x/4x 展开 = 32 个 float/迭代)
#include <immintrin.h>
#include <cstddef>

float dot_avx512(const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
```

```cpp
// ARM64 NEON 等价实现 (4 个 float/通道, 例如 AWS Graviton3/4 或 Apple Silicon)
#include <arm_neon.h>

float dot_neon(const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
```

---

## 5. 线程并行：*OpenMP*（C/C++）与 *Rayon*（Rust）

一旦摆脱 *GIL*，CPU 推理任务（批量 *tokenization*、跨 $B$ 个请求的并行语法掩码构建、CPU embedding 查找）就能随物理核心数线性扩展：

### 5.1 *OpenMP*（C/C++）
```cpp
#pragma omp parallel for schedule(static) num_threads(8)
for (int b = 0; b < batch_size; ++b) {
    apply_grammar_bitmask(logits[b], fsm_states[b], vocab_size);
}
```
* **底层原理：** 在首次初始化（~50 $\mu$s 初始拉起，之后每次 *barrier* 仅 ~1–3 $\mu$s）后复用持久化工作线程池（`libgomp` / `libomp`）。
* **运维调优：** 务必设置 `OMP_PROC_BIND=close` 与 `OMP_PLACES=cores` 使线程保持在同一个 *NUMA/L3 CCX* 域内，并将 `OMP_NUM_THREADS` 匹配到物理核心数（避免当 PyTorch 启动自身 OpenMP 池时产生超额订阅！）。

### 5.2 *Rayon*（Rust）
```rust
use rayon::prelude::*;

pub fn batch_tokenize(tokenizer: &BpeTokenizer, prompts: &[&str]) -> Vec<Vec<u32>> {
    // 工作窃取线程池；&BpeTokenizer 满足 Sync -> 零锁且编译期保证无数据竞争
    prompts.par_iter().map(|p| tokenizer.encode(p)).collect()
}
```
* **工作窃取双端队列（*Work-Stealing Deques*）：** 对于 LLM 批量 *tokenization* 至关重要，因为 *prompt* 0 可能长达 8,192 *tokens*，而 *prompts* 1–31 只有 20 *tokens*！静态 OpenMP 调度会让 31 个核心干等 Core 0，而 Rayon 的工作窃取（或 OpenMP `schedule(dynamic, 1)`）能让所有核心保持负载均衡。

---

## 6. *Zero-Copy FFI* 与 *DLPack* 协议

为了在不重写整个栈的前提下用 C++/Rust 加速 Python *serving engines*，原生扩展在跨越 **Python $\leftrightarrow$ Native FFI 边界**时必须做到：
1. 极小的调用分派开销，
2. 在原生工作期间立即**释放 *GIL***，以及
3. 在 PyTorch、NumPy、C++ 与 Rust 之间传递数 MB 张量（`logits`、*KV block* 索引、*token* 缓冲区）时实现**零数据拷贝**。

### 6.1 `PyO3` / `maturin`（Rust）与 `nanobind`（C++）

* **`PyO3` + `maturin`（Rust）：** 直接从 Cargo *crates* 构建 PEP-517 Python *wheels*（`tokenizers` 和 `safetensors` 就是这样构建的）。
  ```rust
  use pyo3::prelude::*;

  #[pyfunction]
  fn encode_batch_parallel(py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<u32>>> {
      // 释放 GIL，使 asyncio / PyTorch 分派线程能够并发运行！
      let results = py.allow_threads(|| {
          texts.par_iter().map(|t| native_bpe_encode(t)).collect()
      });
      Ok(results)
  }
  ```
* **`nanobind`（C++17）：** `pybind11` 的继任者（用于现代 PyTorch C++ 扩展与 *serving kernels*）。它将 C++ 类型元数据存储在紧凑的表中，而非逐类型的 Python 堆对象中，从而实现 **~3x–5x 更快的 Python 到 C++ 调用分派**、**~2x–4x 更小的 `.so` 二进制体积**，以及带自动 *DLPack* 协商的原生 `nb::ndarray<nb::pytorch, float, nb::device::cuda>` 零拷贝封装：
  ```cpp
  #include <nanobind/nanobind.h>
  #include <nanobind/ndarray.h>
  namespace nb = nanobind;

  void mask_logits_cpu(nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> logits,
                       nb::ndarray<const uint32_t, nb::ndim<2>, nb::device::cpu> allowed_mask) {
      float* ptr = logits.data();
      size_t B = logits.shape(0), V = logits.shape(1);
      nb::gil_scoped_release release; // 在原生 OpenMP/SIMD 循环期间释放 Python GIL
      // 直接在 PyTorch 的底层 CPU 张量内存上操作！
  }
  ```

### 6.2 *DLPack* 协议（`DLManagedTensor`）

当在框架之间（例如 PyTorch $\leftrightarrow$ Rust `candle`/自定义 CUDA $\leftrightarrow$ C++ $\leftrightarrow$ JAX/CuPy）传递 **GPU CUDA 张量**（或 CPU 张量）时，跨 PCIe 拷贝甚至在 HBM 内部执行设备到设备（D2D）`cudaMemcpy` 都是极其浪费的。***DLPack*** 是一个极简、稳定的 ***C ABI* 标准**（单个头文件 `dlpack.h`），无需拷贝任何张量字节即可共享原始设备指针与元数据。

#### 精确的 C 结构体解剖（`dlpack.h`）
```c
typedef struct {
    DLDeviceType device_type; // 例如 kDLCPU = 1, kDLCUDA = 2, kDLCUDAHost = 3 (pinned)
    int32_t device_id;        // GPU 序号 (0, 1, ...)
} DLDevice;

typedef struct {
    uint8_t code;  // kDLInt=0, kDLUInt=1, kDLFloat=2, kDLBfloat=4
    uint8_t bits;  // 8, 16, 32, 64
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;          // 指向 GPU HBM 或 Host RAM 缓冲区的原始指针
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;      // 维度大小数组
    int64_t* strides;    // 元素步长 (NULL 或长度为 ndim 的数组)
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;                            // 生产者的引用计数上下文 (如 c10::TensorImpl*)
    void (*deleter)(struct DLManagedTensor* self); // 消费者使用完毕后调用的回调！
} DLManagedTensor;
```

#### 跨 FFI 的所有权与生命周期协议
1. **导出（`__dlpack__`）：** 生产者（如 PyTorch `tensor.__dlpack__()`）递增其内部存储的引用计数，将堆分配的 `DLManagedTensor` 包装进名为 **`"dltensor"`** 的 Python `PyCapsule` 中，并返回该 *capsule*。
2. **消费（`from_dlpack`）：** 消费者（Rust/C++ 扩展）从 `PyCapsule` 中提取 `DLManagedTensor*`，校验 `device_type`、`dtype` 和 `strides`，并将 ***capsule* 从 `"dltensor"` 重命名为 `"used_dltensor"`**（这样 Python 的 *capsule* 析构函数就不会重复释放它！）。
3. **零拷贝计算：** 消费者直接在同一个 GPU HBM 或 Host RAM 地址上读写 `dl_tensor.data`（通过 `__dlpack__(stream=...)` 同步，确保生产者与消费者使用正确的 CUDA stream！）。
4. **释放：** 当消费者丢弃其张量句柄时，它会调用 `managed_tensor->deleter(managed_tensor)`，从而递减 PyTorch 底层 `StorageImpl` 的引用计数并释放 `DLManagedTensor` 包装器。

```mermaid
flowchart LR
    Py["Python Tensor (GPU 0 上的 torch.Tensor)"] -->|"tensor.__dlpack__(stream)"| Cap["PyCapsule name='dltensor'"]
    Cap -->|"提取并重命名为 'used_dltensor'"| DMT["DLManagedTensor C 结构体 (data ptr, shape, strides, device, deleter)"]
    DMT -->|"Zero-Copy 借用 (无 H2D/D2D 拷贝)"| Native["C++ / Rust 原生扩展 (读写同一 HBM 指针)"]
    Py -.->|"指向"| HBM["物理 GPU 0 HBM 分配"]
    Native -.->|"指向同一块"| HBM
    Native -->|"Drop 时调用 deleter(self)"| DecRef["递减生产者引用计数"]
```

---

## 7. 端到端 *Zero-Copy Hot Path* 时序

下面的时序图追踪了单步推理控制流程：在多核 Rust 上完成批量 *tokenization*（释放 *GIL*），通过 *DLPack* 将 *pinned token IDs* 传入 PyTorch，发射 GPU 前向传播，并通过 FFI 传回 *zero-copy* GPU/CPU *logit* 掩码。

```mermaid
sequenceDiagram
    autonumber
    participant Py as "Python Serving 循环 (持有 GIL)"
    participant Rust as "Rust PyO3 扩展 (Rayon + SIMD)"
    participant Pinned as "Pinned Host / HBM 内存"
    participant GPU as "GPU CUDA Stream"

    Py->>Rust: encode_batch(prompts)
    Rust->>Py: py.allow_threads() - 释放 GIL
    Note over Py: Asyncio / HTTP 服务器并发处理新请求
    Rust->>Rust: 跨 8 核运行 Rayon 并行 BPE + SIMD UTF-8 扫描
    Rust->>Pinned: 将 token_ids 写入对齐的 DLManagedTensor 缓冲区
    Rust-->>Py: 重新获取 GIL，返回 PyCapsule("dltensor")
    Py->>Py: torch.from_dlpack(capsule) (0 拷贝包装，重命名为 "used_dltensor")
    Py->>GPU: cudaMemcpyAsync(H2D) + 发射 Transformer 前向传播
    GPU-->>Pinned: 直接将 logits [B, V] 写入 GPU HBM
    Py->>Rust: apply_grammar_mask(logits.__dlpack__(stream))
    Rust->>Py: 释放 GIL，校验 kDLCUDA 指针 + strides
    Rust->>GPU: 在同一 CUDA stream 上发射融合掩码 kernel (0 拷贝)
    Rust-->>Py: 重新获取 GIL、返回，并在 capsule 销毁时调用 deleter()
```

---

## 页面导航

* **上一篇：** [03 — 面向 I/O 与内存的 Linux 内部机制](./03-linux-internals-for-io-and-memory.md)
* **上级：** [关卡 1 目录](./README.md)
* **下一篇：** [05 — Python 性能剖析](./05-python-profiling.md)
