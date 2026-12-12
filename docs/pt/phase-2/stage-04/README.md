# Estágio 4: *Serving Engines* e *Constrained Decoding*

[Voltar para Visão Geral](../../README.md) | [Syllabus Completo](../../syllabus.md)

---

## Visão Geral do Estágio

O Estágio 4 faz a transição da física de *Transformers* em requisição única (Fase 1) para **sistemas de *serving* de LLMs *multi-tenant* em produção**. Executar um LLM de forma eficiente em produção exige resolver dois problemas de sistemas acoplados:

1. **Maximizar a utilização da GPU sob cargas estocásticas e de comprimento variável:** As requisições chegam de forma assíncrona com comprimentos de *prompt* amplamente variáveis ($L_{\text{in}}$) e comprimentos de geração imprevisíveis ($L_{\text{out}}$). Como a decodificação autorregressiva é estritamente limitada por largura de banda de memória (*memory-bandwidth-bound*), os *serving engines* precisam agrupar dezenas ou centenas de sequências concorrentes em um *batch* sem travar por *padding*, *slots* ociosos após término ou esgotamento de memória contígua.
2. **Impor contratos estruturais determinísticos sem quebrar a eficiência do *batching*:** Agentes em produção, *pipelines* de *tool-calling* e sistemas de extração exigem saídas 100% sintaticamente válidas (JSON, SQL, gramáticas *EBNF*) compiladas a partir de esquemas formais até *bitmasks* de *logits* por passo na GPU — e aceleradas avançando rapidamente *tokens* estruturais determinísticos enquanto mantêm o *KV Cache* matematicamente consistente.

---

## Módulos de Tópicos

| # | Documento do Tópico | Escopo Técnico Principal |
| :---: | :--- | :--- |
| **01** | [Escalonamento Dinâmico e *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md) | Escalonamento estático vs. em nível de iteração (*Orca*), *selective batching*, filas `waiting`/`running`/`swapped`, preempção (*recomputation* vs. *CPU swap*) e *trade-offs* entre *TTFT* e *ITL*. |
| **02** | [Gerenciamento Paginado de Memória e *PagedAttention*](./02-paged-memory-management-pagedattention.md) | Física da fragmentação de *KV* contíguo, tabelas de blocos lógicos para físicos, blocos *KV* de tamanho fixo, contagem de referências (*reference counting*), *Copy-on-Write* (*CoW*) e tradução de endereço virtual dentro do *kernel* CUDA de atenção. |
| **03** | [Arquiteturas de *Engines*](./03-engine-architectures.md) | Dissecação arquitetural profunda de **vLLM** (*engine* multiprocesso V0 e V1), **SGLang** (*RadixAttention*, *overlap scheduler* com *zero-overhead*, *DSL*), **TensorRT-LLM** (planos `.engine` compilados *AoT*, *inflight batching* em C++) e **TGI** (*router* em Rust + gRPC + *shards* em Python). |
| **04** | [*Constrained Decoding* e Saídas Estruturadas](./04-constrained-decoding-structured-outputs.md) | Hierarquia de Chomsky (*Regex*/*DFA* vs. *CFG*/*PDA*), compilação de *JSON Schema*, riscos de alinhamento de fronteiras de *tokens* *BPE* e índices pré-computados de máscaras de *tokens* em *Outlines*, *XGrammar* e `llguidance`. |
| **05** | [*Logit Masking* e *Jump-Forward Decoding*](./05-logit-masking-and-jump-forward-decoding.md) | Matemática de mascaramento com $-\infty$ pré-*softmax*, *kernels* de *bitmask* em CPU vs. GPU, ordenação do *pipeline* de *sampling* (*temperature*/*top-$k$*/*top-$p$*), avanço determinístico via *jump-forward* e consistência de *KV Cache* + *BPE*. |

---

## Acoplamento de Sistemas no Estágio 4

```mermaid
flowchart LR
    Req["Requisições Recebidas\n(L_in, L_out e Schema Variáveis)"] --> Sched["01: Continuous Batching\nScheduler (Waiting/Running/Swapped)"]
    Sched --> Paged["02: PagedAttention\nBlock Tables & CoW"]
    Sched --> Eng["03: Serving Runtime\n(vLLM / SGLang / TRT-LLM / TGI)"]
    Paged --> Eng
    Req --> Grammar["04: Grammar Compiler\n(JSON Schema -> DFA/PDA)"]
    Grammar --> Mask["05: GPU Bitmask &\nJump-Forward Decoding"]
    Eng --> Mask
    Mask --> Out["Stream de Tokens Válidos\n& KV Cache Consistente"]
```

---

## Navegação

* **Subir:** [Visão Geral da Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 3: Anatomia de Inferência de *Transformers* e *MoE*](../../phase-1/stage-03/README.md)
* **Começar Leitura:** [01 — Escalonamento Dinâmico e *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md)
* **Próximo Estágio:** [Estágio 5: *KV Cache* e Hierarquias de Memória →](../stage-05/README.md)
