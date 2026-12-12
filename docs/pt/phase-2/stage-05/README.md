# Estágio 5: *KV Cache* e Hierarquias de Memória

[Documentação de Engenharia de Inferência](../../README.md) · [Syllabus Completo](../../syllabus.md) · **Estágio 5**

---

## Visão Geral

No *serving* moderno de *Large Language Models* (LLMs) autorregressivos, o *Key-Value (KV) cache* é simultaneamente o principal habilitador da geração de *tokens* em $O(1)$ por passo e o consumidor dominante da *High-Bandwidth Memory* (*HBM*) da GPU. À medida que as janelas de contexto escalam de $8\text{K}$ para $128\text{K}$–$1\text{M}$ *tokens* e fluxos agênticos *multi-turn* compartilham repetidamente *system prompts* massivos, definições de ferramentas (*tools*) e *corpora* de recuperação, a alocação ingênua de *KV* por requisição colapsa sob dois modos de falha:

1. **Computação Redundante de *Prefill*:** Recomputar projeções *KV* idênticas para prefixos de *prompt* compartilhados desperdiça *FLOPs* dos *Tensor Cores* e infla o *Time-to-First-Token* (*TTFT*).
2. **Gargalos de Capacidade de *VRAM* e Interferência:** Estado *KV* ilimitado esgota a *HBM* da GPU, limita a concorrência máxima ($B_{\max}$) e força *prefills* longos a travarem iterações ativas de *decode* — causando picos na *Inter-Token Latency* (*ITL*).

O Estágio 5 disseca os cinco pilares arquiteturais que transformam o *KV cache* de um *buffer* plano e efêmero na GPU em uma **hierarquia de memória endereçada por conteúdo, comprimida, escalonada e em camadas (*tiered*)**.

## Índice Curricular do Estágio 5

| # | Tópico | Mecânicas Centrais de Sistemas |
| :--- | :--- | :--- |
| **01** | [**Reuso de Contexto: *Prefix Caching***](./01-context-reuse-prefix-caching.md) | *Automatic Prefix Caching* por *hash* de bloco (*hashing* encadeado *XXH3*/*SHA-256* do vLLM) vs. árvores de prefixo comprimidas dinâmicas (*RadixAttention* do SGLang), *longest-prefix matching*, escalonamento *cache-aware* e colapso do *TTFT*. |
| **02** | [**Escalonamento Híbrido: *Chunked Prefill***](./02-hybrid-scheduling-chunked-prefill.md) | Interferência *prefill-decode*, *batching* por orçamento de *tokens* (`max_num_batched_tokens`), saturação *roofline* dos *Tensor Cores* durante o *decode*, limitação da *tail latency* de *ITL* e atenção *varlen*/paginada sobre prefixos *KV* parciais. |
| **03** | [**Compressão de Estado: Quantização de *KV Cache***](./03-state-compression-kv-quantization.md) | Quantização dinâmica/estática (*FP8 E4M3*, *INT8*, *INT4*), granularidades de escala, *outliers* por canal em *Key* (*pre-RoPE* vs. *post-RoPE*) vs. variância por *token* em *Value*, *layouts* assimétricos no estilo *KIVI* e *kernels* fusionados de dequantização. |
| **04** | [**Hierarquia de *Offloading*: VRAM → RAM → NVMe**](./04-offloading-hierarchy.md) | Física de largura de banda *PCIe* vs. *HBM*, *pinned host memory*, sobreposição *dual-stream* `cudaMemcpyAsync` + `cudaEvent`, *GPUDirect Storage* (`cuFile`), Linux `io_uring`, `O_DIRECT` e *prefetching* assíncrono. |
| **05** | [**Políticas de Gerenciamento e *Eviction***](./05-management-policies-eviction.md) | *Pinning* de blocos por contagem de referências, *LRU*/*LFU* vs. *eviction* sensível a custo e profundidade, filtros de admissão, histerese por *watermark* e prevenção de *cache thrashing* multi-camada e *write amplification* em *NVMe*. |

---

## Como Esses Mecanismos se Compõem em um *Serving Engine* em Produção

```mermaid
flowchart LR
    Req["Requisição Recebida (Tokens + Session ID)"] --> Match["1. Prefix Matcher (APC Hash Table / RadixTree)"]
    Match -->|"Acerto de Prefixo (Parcial/Total)"| Pin["2. Fixar Blocos Acertados (ref_count++)"]
    Match -->|"Cache Miss (Delta Suffix)"| Sched["3. Chunked Prefill Scheduler (Token Budget)"]
    Pin --> TierCheck{"Residência do Bloco KV?"}
    TierCheck -->|"VRAM (HBM)"| Attn["5. Paged Attention Fusionada + Dequantize"]
    TierCheck -->|"Pinned RAM / NVMe"| Prefetch["4. Async Prefetch (Copy Stream / GDS / io_uring)"]
    Prefetch --> Attn
    Sched --> Attn
    Attn --> WriteKV["6. Quantize-on-Write (FP8 / INT4 KIVI)"]
    WriteKV --> Evict["7. Gerenciador de Tiered Eviction & Admissão"]
```

---

## Navegação

* **Subir:** [Índice Principal da Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 4: *Serving Engines* e *Constrained Decoding*](../stage-04/README.md)
* **Começar Leitura:** [01 — Reuso de Contexto: *Prefix Caching*](./01-context-reuse-prefix-caching.md)
* **Próximo Estágio:** [Estágio 6: Quantização e Compressão em Escala →](../stage-06/README.md)
