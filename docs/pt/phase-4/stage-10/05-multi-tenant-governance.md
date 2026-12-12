# 05. Governança *Multi-Tenant*

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: *Unit Economics* de Inferência](./04-inference-unit-economics.md) | **Tópico 05 de 05**

---

Quando múltiplas equipes ou clientes pagantes compartilham um único *cluster* de IA, a plataforma precisa impedir que qualquer usuário monopolize a memória da GPU, deixe outros lentos, veja dados em *cache* de outro usuário ou acumule custos computacionais não faturados. Este capítulo cobre como contabilizar cada tipo de *token* com precisão, impor *rate limits* justos e isolamento no escalonamento da GPU, e construir um *pipeline* de faturamento confiável que nunca atrase a inferência ao vivo.

## Conceitos e Terminologia Fundamentais

Cada termo de governança, escalonamento, segurança e faturamento usado neste documento é definido abaixo em ordem de dependência:

### A. *Multi-Tenancy*, Autenticação e Taxonomia de Contabilização de *Tokens*
* **Plataforma *Multi-Tenant* e *Tenant*:** Um *cluster* de inferência compartilhado que atende múltiplas equipes independentes, produtos ou clientes externos (***tenants***).
* ***AuthN* (*Authentication*), *API Key*, *JWT* e *ACL*:** ***AuthN*** verifica quem é um chamador usando uma ***API Key*** ou ***JWT* (*JSON Web Token*)**; uma ***ACL* (*Access Control List*)** impõe quais modelos ou adaptadores aquele *tenant* tem permissão para invocar.
* **Classes de Custo de *Tokens*:** Como *tokens* diferentes consomem recursos de GPU amplamente distintos, a governança os classifica separadamente:
  * ***Uncached Prompt Tokens* ($N_{\text{in, miss}}$):** Novos *tokens* de entrada que exigem matemática completa de *prefill* paralelo (*GEMMs*) e escritas de *KV Cache* na *HBM*.
  * ***Cached Prefix Tokens* ($N_{\text{in, hit}}$):** Prefixos de *prompt* repetidos encontrados no ***Automatic Prefix Caching* (*APC*)** ou ***RadixAttention***, pulando a matemática de *prefill* e custando apenas leituras de *KV*.
  * ***Visible Completion Tokens* ($N_{\text{out, vis}}$):** *Tokens* de saída gerados transmitidos em *streaming* ao usuário.
  * ***Reasoning* / *Hidden Tokens* ($N_{\text{out, reason}}$):** *Tokens* internos de cadeia de pensamento (*chain-of-thought*) gerados dentro de blocos `<think>...</think>` por modelos de raciocínio (ex.: DeepSeek-R1, QwQ) antes da resposta final; eles consomem largura de banda de *decode* e *VRAM* completas.
  * ***Tool-Call* e Mascaramento por Gramática *FSM*:** Saídas JSON estruturadas impostas por uma **Máquina de Estados Finitos (*FSM*)** de gramática que restringe os próximos *tokens* permitidos a cada passo.
  * ***Speculative Rejected Draft Tokens* (cabeça *EAGLE*):** *Tokens* candidatos chutados por um modelo/cabeça *draft* rápida que falham na verificação e são descartados.
* **Divergência de *Tokenizer* e `stream_options: {"include_usage": true}`:** Modelos diferentes dividem o texto em contagens diferentes de *tokens* (ex.: `cl100k_base` da OpenAI vs. *tokenizer* do Llama-3). Passar `include_usage: true` em *streams SSE* (*Server-Sent Events*) instrui a *serving engine* a reportar contagens autoritativas de *tokens* ao final do *stream*.

### B. *Rate Limiting* e Controle de Cotas em Duas Fases
* ***RPM*, *TPM* (*ITPM* / *OTPM* / *Weighted TPM*) e *Max Concurrency*:** ***RPM*** limita Requisições Por Minuto; ***TPM*** limita *Tokens* Por Minuto (dividido em Entrada ***ITPM*** e Saída ***OTPM***, ou combinado como ***Weighted TPM*** onde *tokens* de saída carregam um multiplicador $\alpha \in [3, 5]$); ***Max Concurrency*** limita requisições ativas simultâneas/*tokens* de *KV*.
* ***Redis*, *Lua* (`EVALSHA`), *Token-Bucket* / *Sliding-Window* e *TTL*:** ***Redis*** é um banco chave-valor em memória. Executar um ***script Lua* (`EVALSHA`)** roda checagens e atualizações de cota como uma operação **atômica** (indivisível), prevenindo condições de corrida. Um ***TTL* (*Time-To-Live*)** expira automaticamente travas de concorrência vazadas caso um *gateway* caia.
* **Contabilização de Cotas em Duas Fases e HTTP `429`:** A **Fase 1 (*Pre-Flight*)** reserva o pior caso de *tokens* antes de encaminhar para a GPU (rejeitando chamadores acima do limite com **`429 Too Many Requests`** e cabeçalhos `Retry-After`); a **Fase 2 (*Post-Flight*)** reconcilia o `usage` real da *engine* e reembolsa a folga não utilizada.
* **Camada *Guaranteed* vs. Camada *Opportunistic Burst*:** Capacidade de base paga (***Guaranteed***) versus *throughput* extra temporário (***Burst***) concedido apenas quando a pressão de *KV* e de fila do *cluster* está baixa.

### C. Escalonamento Justo, Isolamento de *VRAM* e *Multi-LoRA*
* ***FCFS* e *Head-of-Line* (*HoL*) *Blocking*:** Enfileiramento ***First-Come, First-Served*** permite que um *batch* enorme de um *tenant* trave todos os usuários interativos posteriores atrás dele (***HoL blocking***).
* ***Deficit Round Robin* (*DRR*) e *Virtual Token Counter* (*VTC*):** Escalonadores de enfileiramento justo (*fair-queuing*) que mantêm sub-filas virtuais separadas por *tenant* e intercalam admissões com base no trabalho ponderado de *tokens* consumido (`virtual_work[i] / w_i`) para que *tenants* com rajadas não deixem os interativos famintos.
* ***Chunked Prefill* (`max_num_batched_tokens`):** Divisão de *prefills* de *prompts* longos em fatias limitadas intercaladas com passos de *decode* para proteger a *Inter-Token Latency* (*ITL*) de outros *tenants*.
* **Limites de Blocos *KV* por *Tenant* e Canal Lateral de *Prefix-Cache* (`namespace_isolation`):** Limitação de quantos blocos *KV* do *PagedAttention* um *tenant* pode ocupar, e aplicação de *salt* nos *hashes* de prefixo *KV* com `(tenant_id, prefix_hash)` para que um *tenant* não possa sondar se outro *tenant* consultou texto secreto ou ***PII* (*Personally Identifiable Information*)** medindo acelerações de *cache hit* no *TTFT*.
* ***S-LoRA* / *Punica* e *Kernels SGMV*:** Técnicas para hospedar 50–500 adaptadores ***LoRA*** ajustados por *fine-tuning* ($W = W_{\text{base}} + B_i A_i$) sobre um único modelo base compartilhado. *Kernels* ***SGMV* (*Segmented Gather Matrix-Vector/Matrix-Multiply*)** executam adaptadores heterogêneos de *tenants* em uma única passagem em *batch*, apoiados por um *cache* ***LRU* (*Least Recently Used*)** em camadas (`--max-loras` na *VRAM*, `--max-cpu-loras` na RAM do *host*).

### D. *Chargeback*, *Showback* e Medição Assíncrona
* ***Showback* vs. *Chargeback*, Códigos *GL* e *ERP*:** ***Showback*** reporta o uso de *tokens*/dólares por equipe para visibilidade; ***chargeback*** deduz gastos reais contra orçamentos de equipe, códigos contábeis de *General Ledger* (***GL***) ou faturas de ***ERP***/Stripe.
* ***Hot Path* e Medição Assíncrona Idempotente:** O ***hot path*** é o *loop* de requisição sensível à latência; gravações de faturamento devem acontecer **assincronamente** fora do *hot path* e ser **idempotentes** (seguras para retentar sem cobrar em duplicidade).
* ***Kafka* / *Redpanda* / *NATS JetStream*, *Protobuf* e `UUIDv7`:** Filas duráveis de mensagens que armazenam registros imutáveis `UsageEvent` (serializados em JSON ou ***Protobuf*** binário) marcados com um ID único ordenado no tempo **`UUIDv7`** para **deduplicação *exactly-once***.
* ***ClickHouse* (`ReplacingMergeTree`), *Apache Flink*, *Materialized Views* e *Rate Card*:** Processadores de *stream* de alta velocidade (***Flink***) e bancos analíticos (***ClickHouse***) que deduplicam eventos, multiplicam contagens de *tokens* por um ***Rate Card*** versionado (`$/1M tokens`) e mantêm agregações pré-computadas.
* **Reconciliação de Custos de Nuvem (*AWS CUR*, *GCP BigQuery*, *Kubecost*) e *Fleet Recovery Ratio*:** Comparação das faturas atribuídas aos *tenants* contra as faturas reais da nuvem (***AWS Cost & Usage Report***, ***GCP BigQuery***, ***Kubecost***) para medir quanta capacidade paga de GPU foi recuperada versus perdida para tempo ocioso ($1 - U_{\text{avg}}$).

---

## 1. Taxonomia Granular de Contabilização de *Tokens*

Em uma plataforma de inferência *multi-tenant* (*AI gateway* corporativo interno ou API comercial), a contagem ingênua de *tokens* (`len(prompt) + len(completion)`) cria graves imprecisões de faturamento, brechas de arbitragem e vazamentos de margem. *Pipelines* modernos de governança classificam cada *token* em classes de custo distintas que correspondem à sua verdadeira pegada no silício:

| Categoria de *Token* | Carga Física Executada | Regra de Faturamento / Medição |
| :--- | :--- | :--- |
| **1. *Uncached Prompt Tokens* ($N_{\text{in, miss}}$)** | *GEMMs* completos de *prefill* + atenção + escrita de *KV* na *HBM*. | Tarifa padrão de entrada (**1,0× entrada**). |
| **2. *Cached Prefix Tokens* ($N_{\text{in, hit}}$)** | Encontrados no *Automatic Prefix Cache* (*APC*) do *vLLM* ou *RadixAttention* do *SGLang*; **pula *GEMMs* de *prefill*** e escrita de *KV*, incorrendo apenas em leitura de *KV* durante a atenção do sufixo. | Tarifa de entrada com desconto (**0,1× – 0,5× entrada**, ex.: 50%–90% de desconto). Deve rastrear blocos atingidos com exatidão até a granularidade de bloco (ex.: blocos de 16 *tokens*). |
| **3. *Visible Completion Tokens* ($N_{\text{out, vis}}$)** | Passo de *decode* autoregressivo + residência de *KV Cache* ao longo de $N_{\text{out}}$ passos. | Tarifa cheia de saída (**1,0× saída**, 3×–10× tarifa de entrada). |
| **4. *Reasoning* / *Hidden Tokens* ($N_{\text{out, reason}}$)** | *Tokens* gerados dentro de blocos `<think>...</think>` por modelos de raciocínio (DeepSeek-R1, QwQ) antes de emitir a resposta visível ao usuário. | **Deve ser medido a 1,0× tarifa cheia de saída**, mesmo se removido ou resumido pela UI do cliente! Eles consomem largura de banda *HBM* e *VRAM* de *KV* idênticas. |
| **5. *Tokens* de *Tool-Call* e Gramática Estruturada** | Esquema JSON injetado no *prompt* ($N_{\text{in}}$) + argumentos de ferramenta/JSON gerados ($N_{\text{out}}$). Mascaramento por gramática *FSM* adiciona minúsculo *overhead* de CPU. | *Tokens* de esquema faturados como *prompt* (frequentemente em *prefix-cache* entre turnos!); JSON emitido faturado como saída. |
| **6. *Speculative Rejected Draft Tokens*** | *Tokens* candidatos propostos por modelo *draft*/cabeça *EAGLE* e rejeitados durante verificação pelo modelo alvo. | **Nunca faturados diretamente aos *tenants*** (o faturamento variaria imprevisivelmente com a entropia do *prompt*); amortizados internamente na tarifa efetiva por *token* de saída. |

### 1.1 Tokenização Exata e Contabilização em Desconexão no Meio do *Stream*

* **Divergência entre *Tokenizer* do *Gateway* vs. *Engine*:** Nunca calcule contagens finais de faturamento usando heurísticas de caracteres HTTP ou um *tokenizer* diferente (ex.: `cl100k_base` para Llama-3). As **contagens autoritativas de *tokens*** devem vir diretamente do bloco `usage` da resposta da *engine* de inferência (capturado via `stream_options: {"include_usage": true}` em *streams SSE*):
  ```json
  {
    "usage": {
      "prompt_tokens": 8192,
      "completion_tokens": 1420,
      "prompt_tokens_details": { "cached_tokens": 6144 },
      "completion_tokens_details": { "reasoning_tokens": 980 }
    }
  }
  ```
* **Caso de Borda de Aborto / *Timeout* do Cliente:** Se um cliente fecha o *socket TCP* após receber 400 *tokens* de um *stream* de 2.000 *tokens*, a *engine* aborta a geração por volta do *token* ~405. O *AI Gateway* **deve rastrear os *chunks* de *tokens SSE* emitidos** (ou consumir o *hook* de finalização de aborto da *engine*) para que o *tenant* seja cobrado com precisão pelos 405 *tokens* efetivamente gerados na GPU, em vez de perder telemetria de faturamento na desconexão do cliente.

---

## 2. Cotas Dinâmicas de *TPM*, *RPM* e Concorrência (Controle de Admissão)

O *rate limiting* protege tanto a estabilidade do *cluster* quanto os orçamentos financeiros em três dimensões ortogonais:

1. ***RPM* (*Requests Per Minute*):** Limita o *overhead* de *parsing* HTTP, despacho do roteador, CPU do *tokenizer* e entrada na fila do escalonador.
2. ***TPM* (*Tokens Per Minute*):** Limita a computação da GPU e o consumo de largura de banda *HBM*. Como *tokens* de saída custam 3×–10× mais tempo de GPU do que *tokens* de entrada, plataformas impõem ou:
   * Baldes separados de ***ITPM*** (*Input TPM*) e ***OTPM*** (*Output TPM*), **ou**
   * Um orçamento de ***Weighted Equivalent TPM***:
     $$\text{TPM}_{\text{weighted}} = N_{\text{in, miss}} + (0.25 \cdot N_{\text{in, hit}}) + (\alpha \cdot N_{\text{out}}) \quad \text{onde } \alpha \in [3, 5]$$
3. ***Max Concurrency* e Teto de *Tokens* Ativos de *KV*:** Essencial porque *TPM* sozinho falha contra ataques de rajada! Um *tenant* com cota de `1,000,000 TPM` poderia disparar **10 requisições concorrentes de 100K *tokens* em 50 ms**, travando instantaneamente 100% dos blocos do *KV Cache* do *cluster* e deixando todos os outros *tenants* famintos por 30 segundos enquanto permanece dentro de sua cota por minuto de *tokens*.

### 2.1 Reserva e Reconciliação de Cota em Duas Fases (Redis Lua Atômico)

Uma atualização de contador pós-requisição em fase única sofre de condição de corrida: 500 requisições concorrentes passam pela checagem em `t=0` antes de qualquer uma completar, estourando a cota em 50×. *Gateways* de produção implementam **Contabilização de Cotas em Duas Fases**:

1. **Fase 1 — Reserva Atômica *Pre-Flight* (Antes de Encaminhar à GPU):**
   * Estime rapidamente os *tokens* de entrada (`ceil(utf8_bytes / 3.5)` ou *binding* rápido em Rust de `tokenizers`) e calcule a reserva de saída de pior caso $R_{\text{out}} = \min(\text{max\_tokens}, \text{default\_reserve})$ (ex.: `2048` se `max_tokens` for omitido).
   * Execute um *script* atômico **Redis Lua (`EVALSHA`)** implementando uma checagem em *sliding-window* ou *token-bucket* sobre *RPM*, *Weighted TPM* e `active_concurrency`:
     * Se houver orçamento suficiente: deduza atomicamente `reserved_cost = est_in + alpha * R_out` e incremente `active_concurrency[tenant] += 1` (com um *TTL* de segurança, ex.: `180s`, para que quedas do *gateway* nunca vazem *slots* de concorrência!).
     * Se esgotado: rejeite imediatamente com HTTP **`429 Too Many Requests`**, retornando os cabeçalhos padrão `Retry-After`, `x-ratelimit-remaining-tokens` e `x-ratelimit-reset-tokens`.
2. **Fase 2 — Reconciliação *Post-Flight* (No Fim do *Stream* ou Aborto):**
   * Calcule `actual_cost` a partir do `usage` autoritativo da *engine* (creditando descontos de *prefix-cache* e *tokens* reais de saída/*reasoning*).
   * Aplique atomicamente `delta = actual_cost - reserved_cost` de volta no balde do *tenant* no Redis (tipicamente reembolsando a folga não utilizada de `max_tokens`) e decremente `active_concurrency[tenant] -= 1`.

### 2.2 Cotas Dinâmicas / Elásticas de Rajada (*Burst*)

Limites rígidos estáticos desperdiçam capacidade paga de GPU durante horários fora de pico (prejudicando $U_{\text{avg}}$). **Cotas dinâmicas de duas camadas** maximizam a utilização:
* **Camada *Guaranteed* (respaldada por *SLA*):** *Tenant* A paga por 200K *TPM* de capacidade garantida.
* **Camada *Opportunistic Burst*:** Se `gpu_cache_usage_perc < 0.50` no *cluster* e `num_requests_waiting == 0`, o *gateway* eleva temporariamente o multiplicador efetivo do *Tenant* A (ex.: até 3× *TPM*) marcado com `priority: "burst"`. Assim que a demanda da camada garantida sobe, o *throttling* de *burst* restringe de volta para 1,0× em segundos.

---

## 3. Isolamento de *Noisy-Neighbor* Dentro da *Engine* e do *Cluster*

*Rate limits* no *gateway* impedem o consumo excessivo agregado, mas **não conseguem impedir interferência em microescala dentro do escalonador de *continuous batching* da GPU**. Mesmo que dois *tenants* fiquem dentro de seus orçamentos de *tokens* por minuto, um único *tenant* submetendo 200 requisições de contexto longo simultaneamente pode monopolizar a fila *FIFO* e o *pool KV* compartilhado da *VRAM* a menos que o escalonador isole filas, blocos de memória e pesos *LoRA* por *tenant*.

### 3.1 Enfileiramento Justo via *Deficit Round Robin* (*DRR*)

*Serving engines* padrão usam por omissão escalonamento ***FCFS* (*First-Come, First-Served*)**. Se o *Tenant* A despejar 200 requisições de *prompt* longo na fila de espera em `t=0`, a requisição interativa de 100 *tokens* do *Tenant* B chegando em `t=10ms` sofre ***Head-of-Line* (*HoL*) *blocking***, ficando atrás de todo o *backlog* do *Tenant* A enquanto o *TTFT* dispara de 150 ms para 15 segundos.

***Deficit Round Robin* (*DRR*) / Enfileiramento Justo por Tempo Virtual (ex.: *VTC* — *Virtual Token Counter*):**
* Mantenha uma sub-fila de espera isolada $Q_i$ por *tenant* $i$, cada uma configurada com peso de prioridade $w_i$ (padrão $w_i = 1$).
* Rastreie um contador cumulativo de serviço por *tenant* `virtual_work[i]` (incrementado pelos *tokens* ponderados servidos: $\Delta = N_{\text{in}} + \alpha N_{\text{out}}$, decaindo exponencialmente ou normalizado contra o contador do menor *tenant* ativo para que *tenants* ociosos não acumulem crédito infinito de rajada!).
* Em cada passo de escalonamento, a *engine* admite a próxima requisição do *tenant* ativo com o **menor `virtual_work[i] / w_i`** (ou no *DRR*, adiciona `quantum * w_i` a `deficit[i]` e retira requisições enquanto `deficit[i] >= req_cost`).
* **Resultado:** A inundação de 200 requisições do *Tenant* A consome apenas sua fatia justa de *slots* de escalonamento; a requisição recém-chegada do *Tenant* B salta direto para a frente da admissão e alcança *TTFT* abaixo de 200 ms!
* **Pareado com *Chunked Prefill* (`max_num_batched_tokens=512..2048`):** Mesmo se o *Tenant* A tiver um *prompt* de 64K *tokens* admitido, fatiar seu *prefill* em fatias de 512 *tokens* intercaladas com os passos de *decode* do *Tenant* B impede que o *Tenant* A trave o *ITL* do *Tenant* B.

### 3.2 Limites de Cota de *KV Cache* na *VRAM* por *Tenant* e Segurança de *Prefix-Cache*

* **Limites de Blocos *KV* (`max_kv_blocks[tenant]`):** Imponha um teto (ex.: máx. 30% do total de blocos do *PagedAttention* por *tenant* em *pools* compartilhados) dentro do escalonador ou no portão de concorrência/*tokens* de contexto do *gateway*. Se o *Tenant* A abrir cinquenta sessões de contexto de 64K, apenas as requisições excedentes do *Tenant* A entram em fila ou sofrem preempção — prevenindo esgotamento global de *KV* que despejaria as sessões ativas de *decode* do *Tenant* B.
* **Isolamento contra Canal Lateral de Temporização no *Prefix-Cache*:** O *Automatic Prefix Caching* (*APC* / *RadixAttention*) calcula o *hash* de blocos de *tokens* (`hash(block_tokens)`) para compartilhar blocos *KV* entre requisições. **Risco de Segurança:** Se *hashes* de *KV* forem globais entre *tenants*, o *Tenant* A pode sondar se o *Tenant* B consultou recentemente um documento secreto ou uma *string* de *PII* medindo a latência de *TTFT* (50 ms *cache hit* vs. 500 ms *cache miss*!).
  * **Correção:** Aplique *salt* em todo *hash* de bloco *KV* com `(tenant_id, prefix_block_hash)` (`namespace_isolation`), restringindo o compartilhamento entre *tenants* exclusivamente a *prompts* de sistema imutáveis explicitamente publicados.

### 3.3 Isolamento de Adaptadores *LoRA Multi-Tenant* (*S-LoRA* / *Punica*)

Plataformas corporativas frequentemente hospedam **50–500 adaptadores *LoRA* ajustados por *fine-tuning*** ($W = W_{\text{base}} + B_i A_i$, posto $r \in [8, 64]$) por *tenant* sobre um único modelo base congelado compartilhado ($W_{\text{base}}$). Conceitualmente, cada requisição computa `y = W_base @ x + B_i @ (A_i @ x)`:
* **Execução Heterogênea em *Batch* (*Kernels Punica* / *SGMV*):** Em vez de dedicar GPUs separadas por adaptador de *tenant* (o que destrói $U_{\text{avg}}$), *kernels* *Segmented Gather Matrix-Vector/Matrix-Multiply* (`SGMV`) agrupam requisições visando adaptadores *LoRA* *diferentes* na mesma passagem *GEMM* base (`W_base @ X`), aplicando então a fatia de posto baixo $(A_i, B_i)$ respectiva de cada requisição em paralelo.
* ***Cache* Limitado de Adaptadores e Despejo:** Mantenha os *top-$K$* adaptadores *LoRA* quentes travados em um *pool* reservado na *VRAM* da GPU (`--max-loras 16`), transborde adaptadores mornos para um *cache LRU* em RAM *pinned* da CPU (`--max-cpu-loras 128`) e transmita adaptadores frios sob demanda do *NVMe*/*S3* — limitando o *overhead* de pior caso de *VRAM* dos *LoRAs* a < 2–4 GB.
* ***ACLs* Criptográficas Estritas:** O *Gateway* impõe a titularidade de `tenant_id` antes de passar `model="lora-tenant-A"` para a *engine* para que nenhum *tenant* possa invocar pesos proprietários de outro *tenant*.

---

## 4. *Pipelines* de Telemetria de *Chargeback* e *Showback*

A governança *FinOps* exige converter o uso bruto de inferência em atribuição financeira auditável:
* ***Showback*:** Expõe painéis de consumo de *tokens* e dólares de GPU por equipe/por produto para impulsionar consciência de custos de engenharia sem bloqueios automatizados de orçamento.
* ***Chargeback*:** Deduz gastos reais de nuvem/API contra orçamentos de *tenants*, códigos *GL* de centros de custo ou créditos pré-pagos/faturas de clientes.

### 4.1 *Pipeline* de Medição Assíncrono e Idempotente

**Regra Cardeal:** *Nunca grave transações síncronas de livro-razão de faturamento no hot path da inferência.* Travas de banco de dados ou soluços no ClickHouse nunca devem adicionar 1 ms ao *TTFT*.

1. **Emissão Imutável de `UsageEvent`:** Após a conclusão (ou aborto) da requisição, o *AI Gateway* publica um evento compacto JSON/*Protobuf* em um barramento durável de mensagens (**Kafka / Redpanda / NATS JetStream**):
   * `event_id` (*UUIDv7* — garante **deduplicação *exactly-once*** a jusante em retentativas).
   * `timestamp_utc`, `tenant_id`, `cost_center`, `api_key_id`, `model_id`, `sku_tier` (`h200-spot`, `h100-od`).
   * `prompt_tokens_uncached`, `prompt_tokens_cached`, `completion_tokens_visible`, `completion_tokens_reasoning`.
   * `ttft_ms`, `e2e_latency_ms`, `cache_hit_ratio`, `status` (`ok`, `client_abort`, `preempted`).
2. **Enriquecimento e Agregação de *Stream* (*Flink* / *ClickHouse Materialized Views*):**
   * Deduplique por `event_id` (`ReplacingMergeTree` no ClickHouse ou deduplicação com estado no Flink).
   * Faça *join* com a **Tabela Versionada de *Rate Card* / *Unit Economics*** (mapeando `(model_id, sku_tier, effective_date)` para \$/1M de entrada sem *cache*, \$/1M de entrada com *cache*, \$/1M de saída).
   * Materialize agregações de 1 minuto e 1 hora por `(tenant_id, model_id, cost_center)` para consultas em painel abaixo de um segundo e exportação de faturas Stripe/*ERP*.
3. **Reconciliação de Custos do *Cluster* (`Idle / Unallocated Cost`):**
   * Reconcilie o total de dólares faturados aos *tenants* contra o faturamento real de GPU da nuvem (*AWS CUR* / *GCP BigQuery* / *Kubecost*).
   * Calcule a ***Fleet Recovery Ratio*** $= \frac{\sum \text{Custo Atribuído aos Tenants}}{\text{Fatura Real de GPU na Nuvem}}$; qualquer lacuna expõe capacidade ociosa ($1 - U_{\text{avg}}$), desperdício de *cold start* ou precificação unitária descalibrada.

---

## 5. Diagramas de Governança *Multi-Tenant*

### 5.1 Arquitetura de Admissão *Multi-Tenant*, Enfileiramento Justo e *Chargeback*

```mermaid
flowchart TD
    REQ["Requisição de Tenant (API Key + Prompt + LoRA ID)"] --> AUTH["AI Gateway: AuthN + Checagem ACL de LoRA"]
    AUTH --> EST["Estimativa Rápida de Tokens + Reservar Orçamento"]
    EST --> REDIS["Checagem Atômica Redis Lua (RPM, Weighted TPM, Max Concurrency)"]

    REDIS -->|"Cota Excedida"| R429["HTTP 429 Too Many Requests + Retry-After"]
    REDIS -->|"Reservado OK"| DRR["Escalonador: Deficit Round Robin / Fila Justa Virtual Token"]

    DRR --> KVCAP{"Teto de Blocos KV por Tenant e Checagem de Salt de Prefixo"}
    KVCAP -->|"Teto Atingido"| WAIT["Reter na Fila Virtual do Tenant (Sem HoL Blocking Global)"]
    KVCAP -->|"Admitido"| EXEC["Engine Continuous Batch + Chunked Prefill + S-LoRA"]

    EXEC -->|"Chunks SSE + Usage Final"| RECON["Gateway: Reconciliação Post-Flight de Cota no Redis"]
    RECON -->|"Fire-and-Forget Assíncrono"| KAFKA["Kafka / Redpanda (UsageEvent Imutável UUIDv7)"]
    KAFKA --> CH["ClickHouse / Flink Deduplicação + Agregações de Custo"]
    CH --> BILL["FinOps Chargeback / Showback e Reconciliação de Fatura Cloud"]
```

### 5.2 Ciclo de Vida Ponta a Ponta da Requisição *Multi-Tenant*

```mermaid
sequenceDiagram
    participant Client as "Cliente Tenant A"
    participant GW as "AI Gateway"
    participant Redis as "Motor de Cotas Redis"
    participant Eng as "Engine vLLM / SGLang"
    participant Kafka as "Kafka + Livro-Razão ClickHouse"

    Client->>GW: "POST /v1/chat/completions (max_tokens=2000, lora=A)"
    GW->>GW: "Verificar JWT/API Key + Autorizar lora=A pertence ao Tenant A"
    GW->>Redis: "EVALSHA Reserve(est_in=4000, reserve_out=2000, alpha=4)"
    Redis-->>GW: "OK (Reservados 12,000 tokens ponderados, Concorrência 5/20)"

    GW->>Eng: "Despachar com metadados (tenant=A, prefix_salt=A)"
    Note over Eng: "Escalonador DRR intercala Tenant A atrás de turno interativo do Tenant B"
    Eng->>Eng: "Prefix Cache Hit: 3,000 tokens (com salt para Tenant A)"
    Eng->>Eng: "Prefill 1,000 tokens miss + Decode 600 reasoning + 250 tokens visíveis"
    Eng-->>GW: "Stream SSE + Usage Final (in=4000, cached=3000, out=850, reason=600)"
    GW-->>Client: "Encaminhar Stream SSE + Fechar de forma limpa"

    par Reconciliação e Faturamento Assíncronos
        GW->>Redis: "EVALSHA Reconcile(actual = 1000 + 0.25*3000 + 4*850 = 5150, reembolsar 6850)"
        GW->>Kafka: "Publicar UsageEvent(uuidv7, tenant=A, cached=3000, reason=600, vis=250)"
        Kafka->>Kafka: "Dedup + Multiplicar pelo Rate Card -> Creditar/Debitar Livro-Razão do Tenant"
    end
```

---

## 6. Antipadrões de Governança e Resumo de Endurecimento

| Antipadrão | Modo de Falha | Controle de Engenharia Exigido |
| :--- | :--- | :--- |
| ***TPM* não ponderado (`in + out` tratados 1:1)** | *Tenants* rodam *loops* de 0 entrada / 4.000 saída, saturando a largura de banda *HBM* enquanto ficam dentro do orçamento de *TPM*. | Impor ***OTPM*** separado ou *TPM* ponderado ($\alpha \cdot N_{\text{out}}$). |
| **Excluir *tokens* de *reasoning* `<think>` do `usage`** | Queima de *decode* na GPU 10× não faturada em modelos de raciocínio; margem negativa instantânea. | Medir `completion_tokens` incluindo `reasoning_tokens` a partir do `usage` da *engine*. |
| **Fila *FCFS* global sem tetos de *KV*** | *Batch* de 100K *tokens* de um único *tenant* bloqueia o *TTFT* de *tenants* interativos e aciona preempções de *KV*. | **Enfileiramento Justo *DRR* / *Virtual Token*** + ***Chunked Prefill*** + **Tetos de Blocos *KV* por *Tenant***. |
| ***Prefix Cache* global sem *salt*** | Canal lateral de temporização entre *tenants* vaza existência de *prompts*; falha de conformidade de segurança. | Indexar árvores *APC* / *Radix* com `(tenant_id, prefix_hash)`. |
| **Escrita síncrona de faturamento em Postgres por requisição** | Contenção de travas no BD de faturamento dispara o *P99 TTFT* e causa *timeouts* em cascata. | *Log* de eventos **assíncrono idempotente com *UUIDv7*** para Kafka/ClickHouse. |

---

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: *Unit Economics* de Inferência](./04-inference-unit-economics.md) | **Tópico 05 de 05**
