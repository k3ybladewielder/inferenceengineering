# Estágio 7: *Speculative Decoding* e Paralelismo Avançado

[Visão Geral do Projeto](../../README.md) | [Syllabus Completo](../../syllabus.md) | [Cronograma de 24 Semanas](../../schedule.md)

---

## Visão Geral

O Estágio 7 conecta a física de largura de banda de memória de uma única GPU com a execução distribuída multi-GPU e multi-nó. O *decode* autorregressivo de *LLMs* é fundamentalmente gargalado pela **largura de banda de memória *HBM*** (operações *GEMV* de baixa intensidade aritmética que leem pesos de modelo de múltiplos gigabytes para um único *token* por passo), enquanto modelos densos de fronteira e *Mixture-of-Experts* (*MoE*) excedem os limites de capacidade de *VRAM*, orçamento computacional ou comprimento de contexto de um único acelerador.

Este estágio cobre as duas alavancas arquiteturais principais para quebrar as barreiras de latência de *decode* e capacidade de uma única GPU sem sacrificar a exatidão matemática:

1. ***Speculative Decoding* e Arquiteturas de *Drafting* (Tópicos 1–2):** Trocar *FLOPs* subutilizados de *Tensor Cores* por menor *Inter-Token Latency* (*ITL*) verificando $\gamma$ *tokens* candidatos em um único *forward pass* em *batch*, preservando matematicamente a distribuição de probabilidade exata do modelo *target*.
2. **Topologias de Paralelismo e Comunicação Coletiva (Tópicos 3–5):** Particionar pesos, camadas, *experts* e sequências ultra-longas entre múltiplas GPUs e nós — e quantificar o custo exato de comunicação `NCCL` de cada esquema de particionamento em malhas *PCIe*, *NVLink*/*NVSwitch* e *InfiniBand*.

---

## Tópicos no Estágio 7

| # | Tópico | Foco Principal |
| :---: | :--- | :--- |
| **01** | [**Fundamentos de *Speculative Decoding***](./01-speculative-decoding-foundations.md) | Física do *decode* *memory-bound*, verificação paralela, prova exata de *rejection sampling*, derivação de *speedup* e $\gamma^*$ ótimo |
| **02** | [**Arquiteturas de *Drafting***](./02-drafting-architectures.md) | *Draft-Target*, *Medusa* (cabeças *MLP* paralelas + *tree attention*), *EAGLE* / *EAGLE-2* / *EAGLE-3* (extrapolação de *features* + árvores dinâmicas), *N-gram* / *Prompt Lookup* / *Lookahead Jacobi decoding* |
| **03** | [**Paralelismo Intra-Camada e Inter-Camada**](./03-intra-and-inter-layer-parallelism.md) | *Tensor Parallelism* por Coluna/Linha estilo *Megatron-LM* (2 `AllReduce`s por camada), *Sequence Parallelism* (`ReduceScatter` + `AllGather`), *Pipeline Parallelism* (*GPipe*, *1F1B*, fórmula de *bubble*, *throughput* vs. latência) |
| **04** | [**Paralelismo Especializado (*EP* e *SP*)**](./04-specialized-parallelism-ep-and-sp.md) | *Expert Parallelism* em *MoE* (*dispatch*/*combine* via `AllToAll`, desbalanceamento de carga, híbrido *TP*+*EP*), *DeepSpeed-Ulysses* vs. *Ring Attention* com rotação de *KV* *P2P* sobreposta |
| **05** | [**Comunicação Coletiva (*NCCL*)**](./05-collective-communication-nccl.md) | Fórmulas de bytes de `AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`, `Broadcast`; *Ring* vs. *Tree* vs. *NVLS* (*SHARP*); impacto de *PCIe* vs. *NVLink* vs. *InfiniBand* no *ITL* por *token* |

---

## Navegação

* **Acima:** [Visão Geral do Projeto](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 6: Quantização e Compressão em Escala](../../phase-2/stage-06/README.md)
* **Começar Leitura:** [01 — Fundamentos de *Speculative Decoding*](./01-speculative-decoding-foundations.md)
* **Próximo Estágio:** [Estágio 8: Otimização em Nível de *Kernel* →](../stage-08/README.md)