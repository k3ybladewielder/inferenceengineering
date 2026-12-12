# Estágio 11: *AI Gateway*, Roteamento e Confiabilidade

[Voltar para Visão Geral do Projeto](../../README.md) | [Syllabus Completo](../../syllabus.md)

---

## Visão Geral do Estágio

Nos estágios anteriores, focamos na otimização individual das *serving engines* (*Continuous Batching*, *PagedAttention*, *Prefix Caching*, Quantização, *Kernels* Customizados) e no seu escalonamento entre *clusters* de GPUs desagregados e grupos de *autoscaling*. Contudo, réplicas brutas de *serving* — mesmo implantações altamente ajustadas de *vLLM*, *SGLang* ou *TensorRT-LLM* — não conseguem impor de forma independente *unit economics* em toda a frota, deduplicação semântica, escalonamento com afinidade de prefixo, governança de *tokens* por *tenant* ou tolerância a falhas multi-provedor.

O **Estágio 11** posiciona-se diretamente acima da camada de *serving*, na camada de ***AI Gateway* e Plano de Controle**. Seu mandato central é garantir que:
1. **Nenhum *FLOP* caro de GPU seja desperdiçado** em consultas que podem ser respondidas por uma resposta em *cache*, um modelo quantizado pequeno ou blocos de *KV Cache* aquecidos já residentes na *HBM*.
2. **A latência de cauda (*P95*/*P99 TTFT* e *ITL*)** permaneça previsível sob cargas de trabalho *multi-tenant* em rajadas, prefixos quentes (*hot prefixes*) e falhas cinzentas (*gray failures*) a montante.
3. **A confiabilidade e a observabilidade** sejam verificáveis empiricamente por meio de telemetria granular *OpenTelemetry*/*Prometheus* e *Chaos Engineering* controlado antes que incidentes de produção ocorram.

### *Pipeline* Ponta a Ponta de Requisições no *AI Gateway*

```mermaid
flowchart LR
    Client["Cliente / Agente"] --> RL["1. Rate Limiter Token-Bucket (TPM / ITPM / OTPM)"]
    RL -->|"429 Too Many Requests"| Client
    RL --> SC["2. Semantic Cache (ONNX Embedder + HNSW + Guardrails)"]
    SC -->|"Hit > 0.98 (<10 ms)"| OTel["Telemetria (OTel + Prometheus)"]
    SC -->|"Hit > 0.98 (<10 ms)"| Client
    SC -->|"Cache Miss"| DR["3. Roteador Dinâmico / Classificador de Cascata"]
    DR -->|"Consulta Simples"| Small["Camada 8B Quantizada"]
    DR -->|"Consulta Complexa"| Frontier["Camada de Fronteira (70B / 405B / MoE)"]
    Small -->|"Escalonamento por Baixa Confiança"| Frontier
    Small --> PR["4. Load Balancer Session e Prefix-Aware"]
    Frontier --> PR
    PR --> CB["5. Circuit Breaker e Cadeia de Fallback"]
    CB -->|"Primário Saudável"| RepA["Réplica A (KV Cache Quente)"]
    CB -->|"Open / 503 / Violação de SLO"| RepB["Região / Provedor Secundário"]
    RepA --> OTel
    RepB --> OTel
    Chaos["Injetor de Falhas Chaos"] -.->|"503 / Latência / SIGKILL"| RepA
```

---

## Índice de Tópicos

| # | Documento | Foco Técnico Principal |
| :---: | :--- | :--- |
| **01** | [**Roteamento Dinâmico e *Model Cascading***](./01-dynamic-routing-and-model-cascading.md) | Pontuação de complexidade de *prompt* (entropia de *tokens*, perplexidade, classificadores *ModernBERT*/*DeBERTa*, heurísticas de *AST*, fatoração de matrizes *RouteLLM*), *model cascading* especulativo com verificadores de saída e *trade-offs* de *Pareto* latência–custo–qualidade. |
| **02** | [***Semantic Caching***](./02-semantic-caching.md) | *Bi-encoders* quantizados *ONNX*/*TensorRT* abaixo de 5 ms, índices vetoriais *HNSW* e *IVF-PQ* (*Redis*, *Qdrant*, *Milvus*), calibração de cosseno `0.98+`, *guardrails* lexicais/numéricos/de negação, invalidação de *RAG*/*tenant* e armadilhas *multi-turn*. |
| **03** | [**Roteamento *Session-Aware* e *Prefix-Aware***](./03-session-aware-and-prefix-routing.md) | Por que *round-robin* destrói taxas de acerto de *RadixAttention*/*APC*, *Consistent Hashing* *Jump*/*Bounded-Load*, roteamento composto de afinidade de *KV* + profundidade de fila (*SGLang Router*, *vLLM Production Stack*, *NVIDIA Dynamo*) e limites entre *cache-hit* vs. latência de cauda. |
| **04** | [**Controle de Tráfego e Confiabilidade**](./04-traffic-control-and-reliability.md) | Estimativa de *tokens* *pre-flight* e reconciliação de *TPM* pós-conclusão, *circuit breakers* *Closed*/*Open*/*Half-Open* em erros 5xx e violações de *SLO*, *hedged requests*, *exponential backoff* com *full jitter* e continuação graciosa de *fallback* no meio do *stream*. |
| **05** | [**Observabilidade e *Chaos Engineering***](./05-observability-and-chaos-engineering.md) | Histogramas *OTel*/*Prometheus* (*TTFT*, *ITL* vs. *TPOT*, *E2E*, espera em fila, utilização de *KV*), histogramas *HDR*/nativos vs. armadilhas de média apenas, propagação de *W3C `traceparent`* entre *prefill*/*decode* desagregados e injeção de falhas *chaos*. |

---

## Navegação

* **Subir:** [Visão Geral do Projeto](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 10: *Autoscaling*, *FinOps* e Economia de Inferência](../stage-10/README.md)
* **Começar Leitura:** [01 — Roteamento Dinâmico e *Model Cascading*](./01-dynamic-routing-and-model-cascading.md)
* **Próximo Estágio:** [Estágio 12: Inferência em *Edge* e Portfólio →](../stage-12/README.md)
