# Estágio 1: Fundamentos de Sistemas

[Voltar para Visão Geral dos Docs](../../README.md) | [Syllabus Completo](../../syllabus.md)

---

## Visão Geral

Motores modernos de inferência de *Large Language Models* (*LLM*) — sejam vLLM, SGLang, TensorRT-LLM ou *runtimes* customizados — são programas de sistemas distribuídos, acelerados por hardware e encapsulados em um plano de controle em Python. Quando uma implantação de inferência sofre com alto *Time-to-First-Token* (*TTFT*), *Inter-Token Latency* (*ITL*) instável, *cold starts* lentos ou baixa utilização de GPU apesar de *Tensor Cores* rápidos, a causa raiz frequentemente reside **abaixo da arquitetura do modelo**: em gargalos de *PCIe DMA*, *page faults* de memória virtual, tráfego *NUMA* entre *sockets*, contenção do *GIL* do Python ou acesso não *coalesced* à cache da CPU no *hot path* do *scheduler*/*tokenizer*.

O **Estágio 1: Fundamentos de Sistemas** constrói o modelo mental de baixo nível (*bare-metal*) necessário para raciocinar rigorosamente sobre cada byte movido e cada ciclo executado entre CPU, memória, armazenamento, interconexões, *kernel* do sistema operacional e aceleradores.

```mermaid
flowchart LR
    Disk["Armazenamento NVMe (10-80 us, 7-14 GB/s)"] -->|"Page Cache / mmap / GDS"| HostMem["RAM DDR5 do Host & NUMA (70-100 ns, 300-460 GB/s)"]
    HostMem -->|"Pinned DMA via PCIe Gen4/Gen5"| GPU["Acelerador GPU / NPU (SIMT / Systolic)"]
    HostMem -->|"Cache Lines de 64B (L3 -> L2 -> L1)"| CPU["CPU do Host (MIMD + AVX-512/NEON)"]
    CPU -->|"FFI Zero-Copy & DLPack"| Native["Hot Path em C++ / Rust"]
    Native -->|"Lançamento Assíncrono de Kernel (Sem GIL)"| GPU
    Profiler["Stack de Profiling (py-spy, cProfile, tracemalloc, torch.profiler)"] -.->|"Observa Stalls e Bolhas"| CPU
    Profiler -.->|"Linhas do Tempo CUPTI"| GPU
```

---

## Índice de Tópicos

| # | Documento | Foco Central de Sistemas | Impacto Direto na Inferência de LLMs |
| :--- | :--- | :--- | :--- |
| **01** | [Hierarquia de Memória e Barramentos](./01-memory-hierarchy-and-buses.md) | Registradores, caches L1/L2/L3, *cache lines* de 64B, DDR5, PCIe Gen4/Gen5 (`128b/130b`), NVMe, Lei de Little | Tempos de carregamento de pesos no *cold-start*, tetos de *offloading* H2D/D2H do *KV Cache*, saturação de largura de banda *single-core* vs. *multi-core* |
| **02** | [Modelos de Execução de Hardware](./02-hardware-execution-models.md) | CPU (MIMD/SIMD, OoO, predição de desvio), GPU (*warps* SIMT, *oversubscription* de 0 ciclos), NPU (*Systolic Arrays* *Weight*/*Output-Stationary*) | Por que CPUs lidam com *tokenization*/*scheduling*, por que GPUs ocultam latência de HBM e por que NPUs brilham em GEMM de *Prefill* mas subutilizam em *Decode* com `batch=1` |
| **03** | [Internals do Linux para E/S e Memória](./03-linux-internals-for-io-and-memory.md) | Memória virtual, TLBs, *Huge Pages* de 2MB/1GB, *Page Cache*, `mmap`, E/S *zero-copy*, `mlock`/`cudaHostAlloc`, NUMA | Carregamento de `safetensors` em sub-milissegundos, prevenção de gargalo de 2x–5x no *PCIe DMA* via *pinned memory*, eliminação de penalidades UPI/xGMI entre *sockets* |
| **04** | [C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md) | Memória manual, RAII, *ownership*/*borrowing* em Rust, AoS vs. SoA, *false sharing*, AVX-512/NEON, OpenMP/Rayon, `PyO3`/`nanobind`, DLPack | Troca de tensores *zero-copy* (`DLManagedTensor`) entre Python/Rust/C++/GPU, *sampling* de alto *throughput*, mascaramento gramatical e *tokenization* |
| **05** | [Profiling em Python](./05-python-profiling.md) | Mecânica do GIL do Python, *flamegraphs* com `py-spy`, `cProfile`, `tracemalloc`, `torch.profiler` e traços no Perfetto | Isolamento de *starvation* de GPU causado pelo GIL, diagnóstico de *overhead* de lançamento na CPU, detecção de vazamentos de memória e eliminação de *stalls* de sincronização implícita `.item()` / `.cpu()` |

---

## Navegação

* **Subir:** [Fase 1 / Visão Geral dos Docs](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Começar Leitura:** [01 — Hierarquia de Memória e Barramentos](./01-memory-hierarchy-and-buses.md)
* **Próximo Estágio:** [Estágio 2: Arquitetura de GPU e Silício Moderno →](../stage-02/README.md)
