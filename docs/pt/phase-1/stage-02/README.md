# Estágio 2: Arquitetura de GPU e Silício Moderno

[Voltar para Visão Geral do Currículo](../../README.md) | [Syllabus Completo](../../syllabus.md)

## Visão Geral

O desempenho da inferência moderna de *Large Language Models* (*LLM*) é governado inteiramente pelas restrições físicas do silício da GPU: como milhares de *threads* concorrentes são escalonadas pelos *Streaming Multiprocessors* (*SMs*), como os bytes viajam da HBM3/HBM3e através de caches e SRAM até os *register files*, como *Tensor Cores* amortizam a largura de banda de memória via aritmética matricial sistólica e como inovações arquiteturais nas arquiteturas NVIDIA Hopper (H100/H200) e Blackwell (B200/GB200) eliminam gargalos de movimentação de dados e quantização.

Este estágio constrói um modelo mental a partir de primeiros princípios sobre a arquitetura de hardware de GPUs NVIDIA, semântica de execução, física de memória e telemetria de hardware em produção — estabelecendo a base necessária para modelagem *Roofline* (Estágio 3), otimização de motores de serviço (Fase 2) e engenharia de *kernels* customizados em Triton/CUDA (Fase 3).

---

## Índice de Tópicos

| # | Documento | Foco Técnico Central | Impacto Direto na Arquitetura e Inferência |
| :--- | :--- | :--- | :--- |
| **01** | [Hierarquia de Execução CUDA](./01-cuda-execution-hierarchy.md) | *Grids*, *Thread Blocks* (CTAs), *Warps* (32 *threads*) e mapeamento de hardware nos *Streaming Multiprocessors* (SMs); execução SIMT, *Independent Thread Scheduling* (Volta+), máscaras ativas, penalidades de serialização de *predication* vs. divergência | Troca de contexto de *warp* com *overhead* zero, *warp schedulers* e razões de *stall* em hardware (dependência de memória, dependência de execução, barreiras) |
| **02** | [Hierarquia de Memória da GPU](./02-gpu-memory-hierarchy.md) | *Register files* por *thread* (256 KB/SM), pressão de registradores e *local memory spilling*; L1/*Shared Memory* unificada (SRAM), arquitetura de 32 *banks*, *bank conflicts*, *broadcasts* e *swizzling*; capacidade da cache L2 compartilhada, políticas de persistência e física de *stacks*/canais HBM3/HBM3e | Transações de setor de 32 bytes e *cache line* de 128 bytes, matemática de acesso *coalesced* vs. *strided* e cargas vetorizadas |
| **03** | [Unidades de Computação: CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md) | *Pipelines* escalares FMA (`FFMA`) em *CUDA Cores* vs. *matrix-multiply-accumulate* (`mma.sync`, `wgmma`, `tcgen05.mma`) em *Tensor Cores*; *layout* de operandos, reuso sistólico e por que *Tensor Cores* atingem FLOP/s $15\times$–$30\times+$ maiores que *CUDA Cores* FP32 | Precisão de acumulação (acumuladores FP32 vs. peculiaridades FP16/BF16/FP8) e formatos exatos em nível de bit: FP16, BF16, FP8 (E4M3 vs. E5M2) e FP4 / MXFP4 / NVFP4 |
| **04** | [Ocupação e Arquiteturas Modernas (Hopper e Blackwell)](./04-occupancy-and-modern-architectures.md) | *Occupancy* teórica vs. alcançada no SM, limitadores de recursos de hardware (registradores, *shared memory*, *slots* de *warp*/*bloco*) e Lei de Little para ocultação de latência; NVIDIA Hopper (*Tensor Memory Accelerator* TMA, barreiras assíncronas `mbarrier`, *Thread Block Clusters*, *Distributed Shared Memory* DSMEM, *Transformer Engine* e NVLink 4.0) | NVIDIA Blackwell: arquitetura *chiplet* *dual-die* sobre NV-HBI de 10 TB/s, NVLink 5.0 / NVLink-C2C, *Tensor Cores* de 5ª geração com TMEM e *microscaling* nativo MXFP4/NVFP4, e o *Decompression Engine* em hardware |
| **05** | [Telemetria de Hardware (`nvidia-smi` e DCGM)](./05-hardware-telemetry.md) | Contadores de *profiling* do `nvidia-smi dmon` vs. *Data Center GPU Manager* (`dcgmi dmon`); definições exatas em hardware de `sm_active`, `sm_occupancy`, `tensor_active` e `dram_active`, além de *throughput* NVLink/PCIe, *bitmasks* de *clock throttle* e contadores ECC | Assinaturas de telemetria para diagnosticar cargas de trabalho de inferência *compute-bound*, *memory-bandwidth-bound*, *launch/latency-bound*, *interconnect-bound* e em *throttling* — e por que `GPU-Util` engana engenheiros de *LLM* |

---

## Navegação

* **Subir:** [Fase 1 / Visão Geral dos Docs](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 1: Fundamentos de Sistemas](../stage-01/README.md)
* **Começar Leitura:** [01 — Hierarquia de Execução CUDA](./01-cuda-execution-hierarchy.md)
* **Próximo Estágio:** [Estágio 3: Anatomia da Inferência de Transformers e MoE →](../stage-03/README.md)
