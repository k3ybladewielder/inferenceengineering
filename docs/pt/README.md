# Engenharia de Inferência de LLMs (*LLM Inference Engineering*)

Este projeto é um currículo estruturado de **24 semanas** e um *monorepo* de portfólio focado em **Engenharia de Inferência de LLMs** — cobrindo desde a física de hardware *bare-metal* e *kernels* de GPU customizados até *serving* distribuído, FinOps e arquiteturas de *fallback* em *edge*.

Seu objetivo é conectar teoria de sistemas de baixo nível a **12 projetos práticos com *benchmarks* empíricos**, validando empiricamente cada otimização (latência, *throughput*, largura de banda de memória, *MFU* e *unit economics*).

## Roadmap Interativo e Site de Estudos

Você pode navegar pelo currículo e acompanhar o seu progresso de estudos por meio do site estático interativo em [`../../index.html`](../../index.html) (abra-o diretamente no navegador ou sirva o diretório `inferenceengineering/` localmente, por exemplo com `python3 -m http.server`):

* **Acompanhamento de Progresso Sincronizado:** Marque estágios como concluídos usando os *checkboxes* no roadmap principal (`../../index.html`), em qualquer página de visão geral de fase (`../../pages/pt/phase-*/index.html`) ou no topo da página de cada estágio (`../../pages/pt/phase-*/stage-*.html`). O progresso é salvo no `localStorage` do navegador e permanece sincronizado entre páginas, abas e idiomas (`PT | EN | 简体中文`).
* **Filtros e Busca:** Filtre os estágios por status de conclusão (`Todos`, `Pendentes`, `Concluídos`), busque por tópicos e entregáveis, e expanda ou recolha os detalhes de cada estágio.
* **Barra de Progresso de Leitura:** Todas as páginas HTML (roadmap, fases, estágios e guias de estudo) incluem uma barra superior de progresso de leitura que acompanha a rolagem da página.
* **Guias de Estudo Renderizados:** Todos os guias em Markdown sob `docs/` possuem páginas HTML correspondentes em `../../pages/docs/` com equações LaTeX (KaTeX) e diagramas de arquitetura Mermaid renderizados.

<p align="center">
  <img src="../infe-eng-page2.gif" alt="Demonstração do Roadmap Interativo" width="680" />
</p>

## Estrutura da Documentação

* [**Syllabus Completo (`syllabus.md`)**](./syllabus.md) — Currículo integral cobrindo todas as 4 Fases, 12 Estágios, tópicos técnicos principais, entregáveis de estudo e os 12 projetos práticos de portfólio.
* [**Cronograma de Execução de 24 Semanas (`schedule.md`)**](./schedule.md) — Plano semana a semana (cadência de segunda a sábado), entregáveis, critérios de validação e recomendações de gestão de custos de GPU.

### Módulos de Estudo por Fase e Estágio

Guias técnicos detalhados (divididos por estágio e por tópico individual do *syllabus*, com fluxogramas de arquitetura e diagramas de sequência de execução em Mermaid) estão organizados dentro do diretório de cada fase:

* **`phase-1/` — Fundamentos de Hardware, Silício e Anatomia do Modelo** *(Semanas 1–4)*
  * [Estágio 1: Fundamentos de Sistemas](./phase-1/stage-01/README.md)
  * [Estágio 2: Arquitetura de GPU e Silício Moderno](./phase-1/stage-02/README.md)
  * [Estágio 3: Anatomia de Inferência de *Transformers* e *MoE*](./phase-1/stage-03/README.md)
* **`phase-2/` — *Serving Engines*, Memória e Compressão** *(Semanas 5–10)*
  * [Estágio 4: *Serving Engines* e *Constrained Decoding*](./phase-2/stage-04/README.md)
  * [Estágio 5: *KV Cache* e Hierarquias de Memória](./phase-2/stage-05/README.md)
  * [Estágio 6: Quantização e Compressão em Escala](./phase-2/stage-06/README.md)
* **`phase-3/` — *Kernels*, Paralelismo Avançado e Sistemas Distribuídos** *(Semanas 11–18)*
  * [Estágio 7: *Speculative Decoding* e Paralelismo Avançado](./phase-3/stage-07/README.md)
  * [Estágio 8: Otimização em Nível de *Kernel*](./phase-3/stage-08/README.md)
  * [Estágio 9: Inferência Distribuída e Desagregada](./phase-3/stage-09/README.md)
* **`phase-4/` — FinOps, Roteamento Inteligente, *Edge* e Portfólio** *(Semanas 19–24)*
  * [Estágio 10: *Autoscaling*, FinOps e Economia de Inferência](./phase-4/stage-10/README.md)
  * [Estágio 11: *AI Gateway*, Roteamento e Confiabilidade](./phase-4/stage-11/README.md)
  * [Estágio 12: Inferência em *Edge* e Portfólio](./phase-4/stage-12/README.md)

## Pilares Fundamentais

1. **Física de Silício e do Modelo:** Hierarquia de memória, *CUDA* / *Tensor Cores*, modelagem *Roofline*, gargalos de *Prefill* vs. *Decode* e matemática de *KV Cache*.
2. ***Serving* em Produção e Compressão:** *Continuous Batching*, *PagedAttention*, *Grammar-Constrained Decoding*, *offloading* hierárquico de *KV* e quantização *FP4*/*FP8*.
3. ***Kernels* e Escala Distribuída:** *Speculative Decoding*, *kernels* em *Triton*, *FlashAttention*, *profiling* com *Nsight Compute*, *clusters* desagregados de *Prefill*/*Decode* e *Expert Parallelism* em *MoE*.
4. **Resiliência e Economia:** *Autoscaling* de GPU baseado em fila (*KEDA*), *Semantic AI Gateways*, *Complexity Routing*, *fallback* em *edge* com *WebGPU*/*MLX* e *benchmarking* de fronteira de *Pareto*.
