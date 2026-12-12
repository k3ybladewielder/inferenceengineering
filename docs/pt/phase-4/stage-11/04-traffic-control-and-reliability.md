# 04 — Controle de Tráfego e Confiabilidade

[← Anterior: 03 — Roteamento *Session-Aware* e *Prefix-Aware*](./03-session-aware-and-prefix-routing.md) | [Visão Geral do Estágio 11](./README.md) | [Próximo: 05 — Observabilidade e *Chaos Engineering* →](./05-observability-and-chaos-engineering.md)

---

Requisições de *LLMs* variam em ordens de grandeza quanto ao custo de GPU e tempo de execução, e respostas em *streaming* não podem ser retentadas como requisições web comuns uma vez que os *tokens* começam a fluir. Este documento explica *rate limiting* ciente de *tokens*, *circuit breakers* cientes de *SLO*, *hedged requests* e *failover* de continuação no meio do *stream* para *AI gateways* resilientes.

## Conceitos e Terminologia Fundamentais

* ***RPM* vs. *TPM* (*ITPM* e *OTPM*):** ***RPM* (*Requests Per Minute*)** conta chamadas HTTP independentemente do tamanho. ***TPM* (*Tokens Per Minute*)** governa a admissão por volume de *tokens*, dividido em ***ITPM* (*Input TPM*)** para *tokens* de ***prefill*** limitados por computação e ***OTPM* (*Output TPM*)** para *tokens* de ***decode*** limitados por largura de banda de memória.
* ***KV Cache*, *HBM*, *FP8*, `EOS` e `max_tokens`:** ***KV Cache*** armazena estado intermediário de atenção na ***HBM*** (*High-Bandwidth Memory*) da GPU. ***FP8*** é precisão de ponto flutuante de 8 bits. A geração para quando o modelo emite um *token* **`EOS` (*End-of-Sequence*)** ou atinge o limite **`max_tokens`** do cliente.
* ***Rate Limiting* em *Token-Bucket* vs. *Sliding-Window*:** Um ***Token Bucket*** rastreia a cota restante e reabastece continuamente à taxa $R = \text{TPM}/60$ até a capacidade de rajada $B$, frequentemente executado atomicamente via um ***script Lua* do Redis**. Uma ***Sliding-Window*** (usando um *Sorted Set* `ZSET` do Redis ou contadores de subjanelas) rastreia um histórico móvel de 60 segundos para evitar gasto duplo de rajadas na fronteira dos minutos.
* **Reserva e Reconciliação em Duas Fases (`RESERVE` / `REFUND`):** Como o comprimento de saída é desconhecido na admissão, a Fase 1 (`RESERVE`) conta os *tokens* de entrada (via *tokenizers* rápidos como `tiktoken`) e debita uma estimativa conservadora de `max_tokens` (retornando **HTTP `429 Too Many Requests`** com `Retry-After` se esgotado). A Fase 2 (`REFUND`) credita de volta *tokens* não usados após a conclusão do *stream* (`[DONE]`, ***EOF*** / *End-of-File*, ou erro), enquanto a **proteção contra *leases* órfãos** impede cotas vazadas se um *pod* cair (`SIGKILL`).
* ***TTFT*, *ITL* e *SLO*:** ***TTFT* (*Time to First Token*)** é a espera até o *token* 1 chegar; ***ITL* (*Inter-Token Latency*)** é o intervalo entre *tokens* de saída consecutivos. Um ***SLO* (*Service Level Objective*)** define limiares aceitáveis de latência/erro.
* ***Gray Failure* e *KV-Block Swapping*:** Uma ***gray failure*** (falha cinzenta) ocorre quando um *backend* continua retornando **`HTTP 200 OK`** enquanto está severamente degradado (ex.: *thermal throttling* ou *swapping* de blocos *KV* para CPU), travando o *TTFT* e o *ITL*.
* ***Circuit Breaker* (`Closed`, `Open`, `Half-Open`) e Semáforo de Sonda:** Uma máquina de estados de saúde móvel por `(provider, region, model)` que isola *backends* com falhas ou violando *SLO*. ***Closed*** permite tráfego normal; ***Open*** falha rápido para um *fallback* durante um período de resfriamento; ***Half-Open*** admite algumas sondas de teste protegidas por um **semáforo atômico de sonda** para evitar um ***thundering herd*** de retentativas concorrentes.
* ***SSE* (*Server-Sent Events*):** Um protocolo de *streaming* HTTP (`Content-Type: text/event-stream`) que empurra quadros incrementais `data:` de *tokens* para o cliente.
* ***Exponential Backoff* com *Full Jitter* e *Retry Budget*:** Randomizar atrasos de retentativa uniformemente dentro de $[0, \min(T_{\max}, T_{\text{base}} \cdot 2^a)]$ elimina **tempestades de retentativas** sincronizadas. Um ***retry budget*** limita a amplificação total de retentativas (ex.: $\le 15\%$ do ***RPS*** / *Requests Per Second* ativo) limitada por `x-request-deadline-ms`.
* ***Hedged Requests* e *HTTP/2 `RST_STREAM`*:** Despachar uma requisição de respaldo para uma réplica secundária se a primária não emitir o *token* #1 dentro de um temporizador de *P95 TTFT*, cancelando então a réplica mais lenta via ***HTTP/2 `RST_STREAM` / `CANCEL`***.
* **Falha no Meio do *Stream* e *Continuation Stitching*:** Uma vez que cabeçalhos *SSE* `HTTP 200 OK` e *tokens* parciais foram enviados, o *gateway* não pode reproduzir do *token* 0. ***Continuation stitching*** armazena `partial_assistant_text` em *buffer* e retoma em um modelo de *fallback* via *assistant-prefill* (`continue_final_message: true`).

---

## 1. Por que o *Rate Limiting* de Requisições HTTP (*RPM*) Falha para *LLMs*

Em *APIs REST* convencionais, cada requisição consome trabalho de CPU/BD aproximadamente comparável, tornando **Requisições Por Minuto (*RPM*)** uma unidade de admissão eficaz. Na inferência de *LLMs*, o custo da requisição varia em **4 a 5 ordens de grandeza**:

* **Requisição A (Classificador de Intenção):** $50$ *tokens* de entrada, $5$ *tokens* de saída ($0,5\text{ ms}$ de *prefill*, $40\text{ ms}$ de *decode*, $\sim 8\text{ MB}$ de *KV Cache*).
* **Requisição B (Síntese de Base de Código de Contexto Longo):** $100.000$ *tokens* de entrada, $4.000$ *tokens* de saída ($\sim 12\text{ s}$ de *prefill* em 70B *FP8*, $\sim 60\text{ s}$ de *decode*, **$16,6\text{ GB}$ de *KV Cache***).

Um *tenant* limitado a `1,000 RPM` enviando a Requisição B consome **$104.000.000\text{ TPM}$** e esgota toda a *HBM* e o orçamento de computação do *cluster* de GPUs em segundos, enquanto limitar a `100 RPM` deixa aplicações leves de *autocomplete* famintas. *AI Gateways* em produção devem, portanto, governar a admissão em ***Tokens Per Minute* (*TPM*)** — e separar especificamente ***Input TPM* (*ITPM*)** de ***Output TPM* (*OTPM*)** — porque *tokens* de *prefill* limitados por computação e *tokens* de *decode* limitados por largura de banda de memória têm perfis de custo de GPU radicalmente diferentes ($1\text{ token de saída} \approx 3\times\text{–}10\times$ o tempo/custo de GPU de $1\text{ token de entrada}$).

---

## 2. Admissão em *Token-Bucket* e *Sliding-Window* com Reconciliação Pós-Conclusão

Como o comprimento de saída $N_{\text{out}}$ é desconhecido no momento da admissão (a geração termina imprevisivelmente em `EOS` ou `max_tokens`), o *rate limiting* baseado em *tokens* exige um **Protocolo de Reserva e Reconciliação em Duas Fases** — reservando o orçamento de pior caso `max_tokens` antecipadamente e reembolsando *tokens* não utilizados assim que a geração para:

### 2.1 Algoritmos *Token-Bucket* vs. *Sliding-Window*

| Algoritmo | Estado Matemático | Comportamento de Rajada | Precisão | *Overhead* de Implementação |
| :--- | :--- | :--- | :--- | :--- |
| ***Token Bucket* (Reabastecimento Contínuo)** | `(tokens_remaining, last_refill_ts)` com capacidade $B$ e taxa de reabastecimento $R = \text{TPM}/60$ tok/s. | Permite rajadas curtas controladas até a capacidade $B$ enquanto impõe a média de longo prazo $R$. | Tempo contínuo exato; $O(1)$ de RAM por *tenant* (2 *floats*). | 1 *script Lua* atômico no Redis (`HMGET` + `HMSET`). |
| ***Sliding-Window Log* / Contador** | *Sorted Set* (`ZSET`) de reservas de *tokens* com *timestamp* podadas via `ZREMRANGEBYSCORE`, ou subjanelas em balde duplo ponderadas. | Previne **gasto duplo na fronteira de rajada** (ex.: gastar 100k em `:59s` e 100k em `:01s` em janelas fixas). | Janela móvel exata de 60s (`ZSET`), ou ~1% de erro com contadores de subjanela. | Maior RAM no Redis para `ZSET` se o *RPM* for enorme; limpeza $O(\log K)$. |

### 2.2 Contabilização em Duas Fases: Reserva *Pre-Flight* + Reconciliação Pós-Conclusão

1. **Fase 1 — Estimativa *Pre-Flight* (`RESERVE`):**
   * Conte *tokens* de entrada exatos $N_{\text{in}}$ usando um *tokenizer* rápido em Rust (`tiktoken` / HuggingFace `tokenizers` em $<0,5\text{ ms}$) ou uma heurística conservadora rápida por bytes (`ceil(bytes / 3.0)`) para *prompts* massivos.
   * Estime *tokens* de saída como $N_{\text{out\_est}} = \min(\text{request.max\_tokens} \text{ ou } \text{default\_max}, \text{cap})$.
   * Calcule o débito ponderado de admissão:
     $$W_{\text{est}} = N_{\text{in}} + w_{\text{out}} \cdot N_{\text{out\_est}}$$
     (onde $w_{\text{out}} = 1$ para *TPM* unificado, ou $w_{\text{out}} = 4$ para *TPM* normalizado por computação; alternativamente imponha dois baldes independentes: `ITPM` e `OTPM`).
   * Teste e deduza atomicamente $W_{\text{est}}$ no Redis. Se `tokens_remaining < W_est`, rejeite imediatamente com **HTTP `429 Too Many Requests`** e `Retry-After: ceil((W_est - tokens_remaining) / refill_rate)`.
2. **Fase 2 — Reconciliação Pós-Conclusão (`REFUND`):**
   * Suponha que um usuário defina `max_tokens=4096` (parâmetro padrão de *SDK*) mas o modelo pare após emitir $N_{\text{out\_actual}} = 120$ *tokens* (ou o cliente desconecte cedo no *token* $50$).
   * Após o encerramento do *stream* (`[DONE]`, *EOF* do cliente ou erro a montante), calcule o delta reservado em excesso:
     $$\Delta_{\text{refund}} = w_{\text{out}} \cdot (N_{\text{out\_est}} - N_{\text{out\_actual}})$$
   * Credite $\min(B, \text{tokens\_remaining} + \Delta_{\text{refund}})$ de volta no balde do *tenant*!
   * **Proteção contra *Leases* Órfãos:** Se um *pod* do *gateway* sofre `SIGKILL` no meio do *stream*, a Fase 2 nunca executa. Usar um teto limitado de `max_tokens` (ex.: limitar reservas não verificadas em `4096`) e reabastecimento contínuo do *token-bucket* garante que reservas vazadas se recuperem em segundos sem travar permanentemente a cota de um *tenant*.

```lua
-- Script Lua Atômico Redis: Fase 1 Reserva Pre-Flight Token-Bucket
-- KEYS[1] = "ratelimit:tpm:{tenant_id}"
-- ARGV[1] = capacity (máximo de tokens em rajada)
-- ARGV[2] = refill_rate_per_sec (TPM / 60.0)
-- ARGV[3] = now_ms
-- ARGV[4] = estimated_cost (N_in + w_out * N_out_est)
local bucket = redis.call("HMGET", KEYS[1], "tokens", "last_ts")
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])

local tokens = tonumber(bucket[1]) or cap
local last_ts = tonumber(bucket[2]) or now

local elapsed_sec = math.max(0, (now - last_ts) / 1000.0)
tokens = math.min(cap, tokens + elapsed_sec * rate)

if tokens < cost then
    local wait_sec = math.ceil((cost - tokens) / rate)
    redis.call("HMSET", KEYS[1], "tokens", tokens, "last_ts", now)
    redis.call("PEXPIRE", KEYS[1], 120000)
    return {0, math.floor(tokens), wait_sec}  -- Rejeitar 429
end

tokens = tokens - cost
redis.call("HMSET", KEYS[1], "tokens", tokens, "last_ts", now)
redis.call("PEXPIRE", KEYS[1], 120000)
return {1, math.floor(tokens), 0}  -- Admitir
```

---

## 3. *Circuit Breakers*: Tratando Falhas Rígidas e Falhas Cinzentas de *SLO*

Quando um *pool* de réplicas de inferência a montante ou uma API externa de *LLM* falha ou entra em congestionamento severo, retentar às cegas transforma uma queda localizada em uma **cascata de esgotamento de *threads*/conexões em todo o *gateway***. Um ***Circuit Breaker*** monitora telemetria móvel de saúde por *endpoint* `(provider, region, model)` e coloca em curto-circuito *backends* com falha imediatamente.

### 3.1 Por que *Circuit Breakers* de *LLM* Precisam Desarmar em Violações de *SLO*, Não Apenas 5xx

Frotas de *serving* de GPU frequentemente sofrem ***gray failures***:
* Uma GPU sofre *thermal-throttling* ou entra em *swapping* pesado de blocos *KV* (*thrashing* de *offload* para CPU no `vllm`), continuando a retornar **`HTTP 200 OK`** — mas o ***TTFT* degrada de $250\text{ ms}$ para $18\text{ s}$** e o ***ITL* trava em $400\text{ ms/token}$**.
* Um *circuit breaker* ingênuo baseado apenas em HTTP 5xx mantém o *endpoint* quebrado ***Closed***, prendendo milhares de conexões *SSE* em *streaming* abertas até que *timeouts* nos clientes entrem em cascata!

Portanto, *circuit breakers* de *LLM* em produção avaliam um predicado composto de saúde em janela móvel (sobre ex. últimos $W = 30\text{ s}$ ou $N_{\min} = 20$ requisições):
* **Taxa de Falha Rígida:** `5xx_rate + connect_timeout_rate + mid_stream_reset_rate > 15%`
* **Taxa de Violação de *SLO*:** `fraction(TTFT > ttft_slo_ms OR P95_ITL > itl_slo_ms) > 25%`

### 3.2 Máquina de Estados do *Circuit Breaker* e Fluxo de Admissão *Token-Bucket*

```mermaid
stateDiagram-v2
    [*] --> AdmissionCheck

    state AdmissionCheck {
        [*] --> RateLimit
        RateLimit: "Reserva Token Bucket (N_in + N_out_est)"
        RateLimit --> Reject429 : "tokens < cost"
        RateLimit --> CircuitEval : "tokens reservados"
    }

    state CircuitEval {
        [*] --> Closed
        Closed --> Open : "5xx/Timeout > 15% OU Violação SLO > 25% (mín 20 reqs)"
        Open --> HalfOpen : "Timer de Cooldown Expirado (ex. 15-30 s)"
        Open --> FallbackRoute : "Fail-Fast (<0.1 ms) para Região / Provedor Secundário"
        HalfOpen --> Closed : "K Requisições Sonda Têm Sucesso Dentro do SLO TTFT/ITL"
        HalfOpen --> Open : "Qualquer Sonda Falha ou Viola SLO (Reiniciar Cooldown)"
    }

    Reject429 --> [*]
    FallbackRoute --> Reconcile : "Reembolso de Tokens Pós-Conclusão"
    Closed --> Reconcile : "Stream Primário Conclui"
    Reconcile --> [*]
```

* **Prevenção de *Thundering Herd* em `Half-Open`:** Nunca deixe todas as requisições concorrentes entrarem em `Half-Open` simultaneamente quando o *cooldown* expirar. Proteja o estado `Half-Open` com um **semáforo atômico de sonda** (`max_probes = 3`). Enquanto 3 requisições sonda testam o *endpoint* em recuperação, todas as outras requisições concorrentes continuam falhando rápido para o *pool* de *fallback* até que as sondas confirmem *TTFT* saudável e conclusão sem erros.

---

## 4. *Hedged Requests* e *Exponential Backoff* com *Full Jitter*

### 4.1 *Exponential Backoff* com *Full Jitter* e *Retry Budgets*

Quando um *upstream* retorna um `429` ou `503` transitório antes de o *streaming* começar, retentativas determinísticas (`1s, 2s, 4s`) sincronizam todos os clientes com falha em **tempestades periódicas de retentativas** que derrubam repetidamente o *cluster* de GPUs em recuperação.

Usando ***Exponential Backoff* com *Full Jitter*** (Brooker, Arquitetura AWS):
$$t_{\text{cap}}(a) = \min\big(T_{\max},\; T_{\text{base}} \cdot 2^{a}\big)$$
$$\text{sleep}(a) = \text{Uniform}\big(0,\; t_{\text{cap}}(a)\big)$$
Para $T_{\text{base}} = 100\text{ ms}$, $T_{\max} = 5\text{ s}$, a tentativa $a \in \{0, 1, 2\}$ espalha retentativas uniformemente ao longo de `[0, 100ms]`, `[0, 200ms]`, `[0, 400ms]`, eliminando completamente picos sincronizados.

* **Teto de *Retry Budget*:** Retentativas amplificam a carga durante *brownouts*. Imponha um ***retry budget*** no nível do *gateway* (ex.: máx. $15\%$ do *RPS* ativo total a montante podem ser retentativas, além de `max_attempts = 2–3` por requisição limitado por um cabeçalho de prazo total da requisição `x-request-deadline-ms`). Se um *cluster* está $100\%$ saturado, retentativas são suprimidas em favor de *fallback* imediato ou *load shedding* `503`.

### 4.2 *Hedged Requests* (Corte de Latência de Cauda)

Para tráfego interativo crítico em latência (sem efeitos colaterais), ***Hedged Requests*** eliminam a latência de cauda *P99* causada por *garbage collection* súbita de réplica, *head-of-line blocking* de *prefill* ou microrrajadas de rede:
1. Despache a Requisição #1 para a Réplica Primária $A$.
2. Inicie um temporizador de *hedge* definido para o ***P95 TTFT*** esperado da camada (ex.: $t_{\text{hedge}} = 350\text{ ms}$).
3. Se a Réplica $A$ emitir o primeiro *token* não vazio antes de $350\text{ ms}$ ($95\%$ das requisições), cancele o temporizador de *hedge* — **zero trabalho extra de GPU**.
4. Se $350\text{ ms}$ passarem sem nenhum primeiro *token* de $A$, despache imediatamente a Requisição #2 (o *hedge*) para a Réplica Secundária $B$ (ou uma região secundária).
5. A réplica que emitir o *token* #1 primeiro vence a corrida! Envie imediatamente um **HTTP/2 `RST_STREAM` / `CANCEL`** para a réplica perdedora para que a *engine* aborte seu trabalho restante de *prefill*/*decode* imediatamente.
* ***Guardrail* de Custo:** Faça *hedge* **apenas antes do *token* #1**, e imponha um **orçamento de *tokens* de *hedging*** (ex.: desabilite *hedging* sempre que a utilização de *KV* da frota $> 75\%$ para que o *hedging* nunca acelere a saturação do *cluster*!).

---

## 5. Cadeias de *Fallback* Multi-Provedor / Multi-Região e Recuperação no Meio do *Stream*

Um *AI Gateway* resiliente encadeia *backends* heterogêneos em ordem de prioridade:
`Primário (H100 Self-Hosted us-east) -> Secundário (Self-Hosted us-west) -> Terciário (API Gerenciada Externa / Modelo Quantizado Menor)`.

### 5.1 Falha Pré-Primeiro-*Token* vs. Falha no Meio do *Stream*

* **Falha Pré-Primeiro-*Token*:** Se o Primário retornar `503`, `429`, *reset* de *TCP* ou exceder o *timeout* de *TTFT* *antes* de qualquer bloco de dados *SSE* ter sido enviado ao cliente, o *fallback* é **100% transparente**: o cliente vê um *TTFT* ligeiramente maior e recebe um *stream SSE* limpo `200 OK` do Secundário.
* **Falha no Meio do *Stream* (O Dilema do *Streaming*):** Uma vez que o *gateway* envia `HTTP/1.1 200 OK` + `Content-Type: text/event-stream` e transmite 180 *tokens* ao usuário, **é impossível pela semântica HTTP retratar o código de status `200` e reproduzir do *token* 0 sem duplicar texto já renderizado!**

#### Protocolo de Recuperação no Meio do *Stream* em Produção (*Continuation Stitching*)
1. ***Buffer* de Acumulação de Delta:** Conforme o *gateway* encaminha blocos *SSE* ao cliente, ele armazena em *buffer* o `partial_assistant_text` emitido (e conta os *tokens* de completação emitidos $N_{\text{emitted}}$).
2. **Detecção de Falha no Meio do *Stream*:** Suponha que no *token* 180 o Primário sofra um *OOM* de GPU / `SIGKILL` ou exceda um ***timeout* de travamento inter-*token*** (ex.: `itl_stall_timeout = 5.0 s` com zero bytes *SSE*).
3. **Reescrita Transparente de Continuação:** Em vez de derrubar o *socket TCP* ou emitir JSON quebrado, o *gateway* constrói uma **requisição de continuação** para o Secundário anexando a geração parcial exata como um turno de assistente pré-preenchido:
   ```json
   {
     "model": "secondary-70b",
     "messages": [
       {"role": "system", "content": "..."},
       {"role": "user", "content": "Explique o consenso Raft."},
       {"role": "assistant", "content": "<exatos 180 tokens de partial_assistant_text>"}
     ],
     "continue_final_message": true
   }
   ```
   *(Observação: Engines como vLLM/SGLang suportam nativamente `continue_final_message: true` / `add_generation_prompt: false`, forçando o modelo secundário a tratar o texto em buffer como seu próprio prefixo sem inserir um delimitador artificial de turno! Para APIs externas sem suporte a assistant-prefill, injete uma instrução de sistema leve de continuação: `"Continue seamlessly from the exact character where your previous response stopped, without repeating anything."`)*
4. **Quadro de Erro Terminal (Último Recurso):** Se todas as camadas de *fallback* se esgotarem no meio do *stream*, emita um evento *SSE* bem formado (`event: error`, `data: {"error": "upstream_interrupted", "tokens_emitted": 180, "recoverable": true}`) seguido por `data: [DONE]\n\n` para que os *SDKs* clientes analisem o truncamento parcial deterministicamente em vez de quebrar com *chunked encoding* malformado.

### 5.2 Linha do Tempo Ponta a Ponta de Falha, Abertura de Circuito e *Fallback*

```mermaid
sequenceDiagram
    participant Client as "App Cliente"
    participant GW as "AI Gateway"
    participant Redis as "Limitador TPM Redis"
    participant P1 as "Região Primária (us-east)"
    participant P2 as "Região Secundária (us-west)"

    Client->>GW: "POST /v1/chat/completions (max_tokens=2048, stream=true)"
    GW->>Redis: "RESERVE 1500 + 2048 = 3548 tokens"
    Redis-->>GW: "Admitido (restante=46,452)"

    GW->>GW: "Checar Circuit(us-east) == CLOSED"
    GW->>P1: "Encaminhar requisição (TTFT timeout = 2.0 s)"
    P1-->>GW: "HTTP 503 Service Unavailable (ou timeout TTFT de 2.0 s)"
    GW->>GW: "Registrar falha -> Taxa de erro móvel = 18% > 15%"
    GW->>GW: "Transicionar Circuit(us-east): CLOSED -> OPEN (cooldown 20 s)"

    Note over GW,P2: "Fallback automático pré-primeiro-token (zero impacto ao cliente)"
    GW->>P2: "Requisição fallback para Secundária (us-west)"
    P2-->>GW: "Transmitir chunks SSE (310 tokens reais de completação)"
    GW-->>Client: "Transmitir chunks SSE transparentemente (HTTP 200 OK)"

    GW->>Redis: "Reembolso RECONCILE (2048 - 310 = +1738 tokens)"
    Redis-->>GW: "Balde creditado (restante=48,190)"
```

---

[← Anterior: 03 — Roteamento *Session-Aware* e *Prefix-Aware*](./03-session-aware-and-prefix-routing.md) | [Visão Geral do Estágio 11](./README.md) | [Próximo: 05 — Observabilidade e *Chaos Engineering* →](./05-observability-and-chaos-engineering.md)
