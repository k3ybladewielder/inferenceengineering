# Estágio 12: Inferência em *Edge* e Portfólio

[Docs de Engenharia de Inferência](../../README.md) · [Syllabus Completo](../../syllabus.md) · **Estágio 12**

---

## Visão Geral

Os Estágios 1 a 11 estabeleceram a física, os *kernels*, as topologias distribuídas, a economia *FinOps* e as arquiteturas de roteamento de *gateway* necessários para operar *Large Language Models* em *clusters* de GPUs em datacenters. O **Estágio 12** fecha o ciclo ao longo de dois eixos convergentes de engenharia de sistemas:

1. **Execução no Lado do Cliente e Resiliência (Sistemas *Edge* e Híbridos):** Empurrar a inferência quantizada de *LLMs* diretamente para o silício de consumo — CPUs, Memória Unificada da Apple Silicon (*MLX*), execução híbrida *GGUF* do `llama.cpp` e GPUs em *sandbox* de navegador (*WebGPU*/*WGSL*) — e projetar *failover* determinístico e preservador de privacidade da nuvem para o *edge*, para que aplicações sobrevivam a quedas a montante, esgotamento de *rate-limit* e transições *offline* sem perder o estado conversacional.
2. **Rigor Científico e Comunicação de Sistemas (*Benchmarking* e Portfólio):** Avaliar *serving engines* sem cair na *omissão coordenada* (*coordinated omission*) de malha fechada, construir fronteiras de *Pareto* multi-objetivo restritas por *SLA* (Custo por 1M *tokens* vs. *TTFT* vs. *ITL* vs. *Goodput*) e publicar *teardowns* arquiteturais reproduzíveis fundamentados em análise de *IR* do *Triton*, *PTX* e *assembly* de hardware *SASS*.

---

## Índice do Currículo do Estágio 12

| # | Tópico | Mecânica Central de Sistemas |
| :--- | :--- | :--- |
| **01** | [***Runtimes* de *Edge* e Arquitetura Unificada**](./01-edge-runtimes-and-unified-architecture.md) | *Layout* binário *GGUF* do `llama.cpp` (`mmap`, alinhamento, *K-quants* `Q4_K_M`/`Q5_K_M`, *IQ-quants*, *offloading* híbrido CPU/GPU `-ngl`), *MLX* no Apple Silicon (*Unified Memory Architecture* *zero-copy* `MTLBuffer`, grafos de avaliação preguiçosa, *kernels* Metal `simdgroup`) e *WebGPU* no navegador (*compute shaders* *WGSL*, orquestração *WASM*, restrições de `maxBufferSize` e memória da aba). |
| **02** | [**Arquiteturas *Hybrid Cloud-Edge***](./02-hybrid-cloud-edge-architectures.md) | Detecção de falhas a montante (`429`/`503`, *watchdogs* de *stream* *TTFT*/*ITL*, *circuit breakers*), transferência transparente de estado para modelos locais 1B–4B, truncamento/sumarização da janela de contexto sob orçamentos de *VRAM* de *edge*, roteamento/redação local de *PII* e colaboração especulativa *edge-draft* / *cloud-verify*. |
| **03** | [**Metodologia Científica de *Benchmarking***](./03-scientific-benchmarking-methodology.md) | *Warmup* de GPU (*Triton JIT*, *pooling* do alocador *CUDA*, captura de *CUDA Graph*), processos de chegada *open-loop* *Poisson*/em rajadas vs. *coordinated omission* em *closed-loop*, *datasets* com caudas pesadas realistas (*ShareGPT*, *LongBench*), isolamento de ruído térmico/*DVFS*/*cache* e reporte de *P50*/*P95*/*P99* em *TTFT*, *ITL*, *TPOT* e latência *E2E*. |
| **04** | [**Análise de Fronteira de *Pareto***](./04-pareto-frontier-analysis.md) | Dominância de *Pareto* multi-objetivo sobre Custo/1M *tokens*, *TTFT*, *ITL* e *Goodput*; mascaramento rígido de *SLA* ($\text{P99 TTFT} \le 500\text{ ms}$, $\text{P99 TPOT} \le 50\text{ ms}$) vs. armadilhas de *throughput* bruto; varredura de concorrência, grau de *TP*, precisão e *engines* para localizar o joelho de *Pareto*; normalização de *unit economics* entre *SKUs* de GPU. |
| **05** | [**Comunicação Técnica de Engenharia**](./05-engineering-technical-communication.md) | Estrutura de *teardown* arquitetural em seis partes, leitura e anotação da pilha de *lowering* do compilador (*Triton TTIR*/*TTGIR*, *NVIDIA PTX*, *SASS* via `cuobjdump`/`ncu`) e empacotamento de artefatos 100% reproduzíveis (*digests* fixados de contêiner, *seeds* determinísticas, *traces JSONL* brutos, *pipelines* automatizados de gráficos). |

---

## Arquitetura Ponta a Ponta do Estágio 12

```mermaid
flowchart LR
    subgraph Edge["Execução no Cliente e Edge"]
        Client["App Cliente (Navegador / Laptop)"] --> Router["Engine de Política Híbrida (PII + Watchdog)"]
        Router -->|"Nuvem Saudável e Público"| Cloud["Cluster em Nuvem (vLLM / SGLang / TRT-LLM)"]
        Router -->|"503 / 429 / Offline / PII"| Local["Runtime de Edge (WebGPU / MLX / llama.cpp)"]
    end

    subgraph Eval["Avaliação Científica e Relato"]
        Cloud --> Bench["Harness Open-Loop Poisson"]
        Local --> Bench
        Bench --> Trace["Telemetria JSONL Imutável"]
        Trace --> Pareto["Fronteira de Pareto Mascarada por SLA"]
        Cloud --> Silicon["Profiler IR / PTX / SASS"]
        Pareto --> Teardown["Teardown de Arquitetura Reproduzível"]
        Silicon --> Teardown
    end
```

---

## Navegação

* **Subir:** [Índice Principal de Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 11: *AI Gateway*, Roteamento e Confiabilidade](../stage-11/README.md)
* **Começar Leitura:** [01 — *Runtimes* de *Edge* e Arquitetura Unificada](./01-edge-runtimes-and-unified-architecture.md)
