# 05 — Observabilidade e *Chaos Engineering*

[← Anterior: 04 — Controle de Tráfego e Confiabilidade](./04-traffic-control-and-reliability.md) | [Visão Geral do Estágio 11](./README.md)

---

Temporizadores agregados de requisição não conseguem diagnosticar travamentos de *LLMs* em *streaming* nem provar que mecanismos de *failover* funcionam sob falhas reais de GPU. Este documento explica métricas de inferência separadas por fase, *tracing* distribuído ponta a ponta e experimentos controlados de injeção de falhas para *AI gateways* em produção.

## Conceitos e Terminologia Fundamentais

* ***OpenTelemetry* (*OTel*), *OTLP*, *Prometheus*, *Tempo*/*Jaeger* e *Grafana*:** ***OpenTelemetry*** é um padrão neutro de fornecedor para emitir métricas e *traces* sobre ***OTLP*** (*OpenTelemetry Protocol*, tipicamente *gRPC*). ***Prometheus*** (ou ***Mimir***) coleta e armazena métricas em séries temporais; ***Tempo*** e ***Jaeger*** armazenam *traces* distribuídos; ***Grafana*** visualiza painéis e roteia alertas via ***Alertmanager***.
* **Métricas de Inferência Separadas por Fase (`TTFT`, `ITL`, `TPOT`, `E2E`, `Goodput`):** ***TTFT* (*Time to First Token*)** mede o tempo de espera até o *token* 1 chegar. ***ITL* (*Inter-Token Latency*)** mede cada intervalo individual de passo entre *tokens* de *decode* consecutivos, expondo congelamentos no meio do *stream*. ***TPOT* (*Time Per Output Token*)** é o tempo médio de *decode* por requisição (o que esconde travamentos de passo único). **Latência *E2E*** é o tempo total até `EOS` (*End-of-Sequence*). ***Goodput*** conta apenas requisições por segundo (`req/s`) que atendem a *ambos* os ***SLOs*** (*Service Level Objectives*) de *TTFT* e *ITL*.
* ***Queue Wait*, *Prefill*, *KEDA* e Utilização Ativa de *KV*:** ***Queue Wait Time*** é o tempo gasto esperando no escalonador da *engine* antes do início do ***prefill*** nos ***Tensor Cores*** da GPU, dirigindo o ***KEDA*** (*Kubernetes Event-Driven Autoscaling*) e o transbordamento *bounded-load*. **Utilização Ativa de *KV*** rastreia blocos alocados do *Key-Value cache* na ***HBM*** da GPU; exceder $85\%$ arrisca ***KV eviction thrashing*** (***preemption*** de requisições ativas) ou ***OOM*** (*Out of Memory*).
* **Percentis Não Aditivos, Histogramas *HDR* e Histogramas Nativos do *Prometheus*:** Percentis (como ***P99***) não podem ser calculados por média entre *pods* — contagens brutas de histograma devem ser somadas primeiro. **Histogramas *HDR* (*High Dynamic Range*)** e **Histogramas Nativos do *Prometheus* (*DDSketch*)** usam *buckets* logarítmicos/exponenciais para manter $\le 1\%$ de erro relativo de $1\text{ ms}$ a $100.000\text{ ms}$ sem ajuste manual de *buckets*.
* **Cardinalidade de Rótulos e *WAL*:** **Cardinalidade de rótulos** (*label cardinality*) é a contagem de combinações únicas de rótulos de métricas; IDs ilimitados (`user_id`, `request_id`) esgotam a RAM do Prometheus e a E/S do ***WAL*** (*Write-Ahead Log*).
* ***Tracing* Distribuído, *W3C `traceparent`*, *Spans* e *RDMA*/*NIXL*:** ***Tracing* distribuído** liga operações cronometradas (***spans*** e ***span events***) através do *Gateway*, *Router*, *Prefill*, ***RDMA*/*NIXL*** (transferência *zero-copy* de *KV*) e *workers* de *Decode* usando o cabeçalho padronizado ***W3C `traceparent`*** e as **Convenções Semânticas *GenAI* do *OTel*** (atributos `gen_ai.*`).
* ***Prometheus Exemplars*:** Ponteiros amostrados `(trace_id, value, timestamp)` anexados a *buckets* de histograma para que clicar em um *outlier* no Grafana pule diretamente para seu *trace* distribuído.
* ***Chaos Engineering*, *Blast Radius* e Ferramentas de Injeção de Falhas:** ***Chaos Engineering*** testa a resiliência em um ***blast radius*** limitado (ex.: tráfego canário) com abortos automatizados por ***error budget***, usando ferramentas como ***Chaos Mesh*** (`HTTPChaos`), **`tc netem`** do Linux (injeção de latência/*jitter* de rede), derrubadas de *pod* por `SIGKILL` e **`nvidia-smi`** (travar *clocks* dos ***SM*** / *Streaming Multiprocessor* da GPU em valores baixos para simular ***gray failures***).
* ***SSE*, *TCP RST* e *EOF*:** ***SSE* (*Server-Sent Events*)** é o protocolo HTTP de *streaming* de *tokens*; uma queda no meio do *stream* aparece como um ***TCP `RST`*** inesperado (*connection reset*) ou ***EOF*** (*End-of-File*).

---

## 1. Telemetria Granular de Inferência de *LLMs* (*OpenTelemetry* e *Prometheus*)

A observabilidade tradicional de microsserviços rastreia métricas grosseiras como `http_requests_total` e `http_request_duration_seconds`. Para inferência de *LLMs* em *streaming*, a duração agregada da requisição é em grande parte inútil: uma resposta de $50\text{ tokens}$ levando $4\text{ s}$ parece quebrada, enquanto uma resposta de $1.000\text{ tokens}$ levando $10\text{ s}$ ($100\text{ tok/s}$) parece instantânea. *AI Gateways* e *serving engines* em produção precisam instrumentar **métricas físicas separadas por fase**.

### 1.1 Definições Exatas de Métricas e Fronteiras de Medição

| Métrica | Definição Matemática Exata | Fase Física Medida | Diagnóstico Primário de Falha |
| :--- | :--- | :--- | :--- |
| ***TTFT*** (*Time to First Token*) | $t_{\text{first\_non\_empty\_token\_sent}} - t_{\text{request\_received\_at\_gateway}}$ | *Overhead* do *gateway* + Espera na fila + *Prefill* + 1º passo de *decode* | *TTFT* alto indica **acúmulo em fila**, ***prefix cache* frio** ou **saturação de *prefill compute-bound***. |
| ***ITL*** (*Inter-Token Latency*) | $\Delta t_i = t_{\text{token}_i} - t_{\text{token}_{i-1}}$ para todo $i \ge 2$ | Iteração única de *decode* autoregressivo | Captura **travamentos por passo** (preempção de *KV*, interferência de *chunked-prefill*, pausas de *GC*, *jitter* de *RDMA*). |
| ***TPOT*** (*Time Per Output Token*) | $\frac{t_{\text{EOS}} - t_{\text{first\_token}}}{N_{\text{out}} - 1}$ | Tempo médio de *decode* por requisição | Útil para custo unitário e velocidade média de *stream*; **mascara congelamentos no meio do *stream***! |
| **Latência *E2E*** | $t_{\text{EOS}} - t_{\text{request\_received}} = \text{TTFT} + \sum_{i=2}^{N_{\text{out}}} \text{ITL}_i$ | Ciclo de vida completo da requisição | Tempo total de conclusão percebido pelo cliente; governa ocupação de conexões nos *workers*. |
| ***Queue Wait Time*** | $t_{\text{scheduled\_on\_gpu}} - t_{\text{enqueued\_in\_engine}}$ | *Backlog* do escalonador | Aciona ***autoscaling KEDA*** e **transbordamento *bounded-load*** antes que o *TTFT* viole *SLOs*. |
| ***Prefill Duration*** | $t_{\text{first\_logit\_complete}} - t_{\text{scheduled\_on\_gpu}}$ | Computação pura de *prefill* nos *Tensor Cores* | Isola eficiência do *prefix cache* e escalonamento com comprimento do *prompt* ($O(L)$ / $O(L^2)$). |
| ***Token Throughput* e *Goodput*** | $\text{tok/s}$ (entrada e saída separadamente); ***Goodput*** = $\text{req/s}$ atendendo *ambos* $\text{TTFT} \le S_1$ e $\text{ITL}_{\text{P99}} \le S_2$ | Rendimento efetivo do *cluster* | Evita ganhos falsos de capacidade obtidos sobrecarregando *batches* às custas da *UX*. |
| ***Cache Hit Ratio*** | Semântico: $\frac{\text{sem\_hits}}{\text{total\_reqs}}$; Prefixo: $\frac{\text{cached\_prompt\_tokens}}{\text{total\_prompt\_tokens}}$ | Taxa de acerto vetorial no *gateway* e reuso *Radix*/*APC* na GPU | Valida aderência de roteamento (*stickiness*) e saúde do limiar de *embedding*. |
| **Utilização Ativa de *KV*** | $\frac{\text{allocated\_kv\_blocks}}{\text{total\_kv\_blocks}}$ (+ contador de preempções) | Pressão na *HBM* da GPU | Prediz ***KV eviction thrashing*** iminente ou travamentos por *OOM*/*swap* (alerta $>85\%$). |

### 1.2 Por que Médias Mentem: *ITL* vs. *TPOT* e Percentis de Cauda

Considere uma geração de $100\text{ tokens}$ onde $98$ passos de *decode* rodam suavemente a $20\text{ ms}$, mas no *token* $50$ um *prompt* longo aciona uma pausa de preempção de *KV Cache* de $2.000\text{ ms}$:
* ***TPOT* Médio:** $\frac{98 \times 20 + 2000}{99} = \mathbf{40.0\text{ ms}}$ ($25\text{ tok/s}$ — parece completamente saudável em um painel de médias!).
* ***ITL P99* por Passo:** **$\mathbf{2.000\text{ ms}}$** — o usuário sofreu um congelamento chocante de 2 segundos no meio da frase!

Da mesma forma, fazer a média das latências *P99* entre 16 *pods* no Grafana (`avg(p99_ttft)`) é matematicamente inválido — percentis são não aditivos. Você precisa agregar **os *buckets* brutos do histograma** entre todos os *pods* (`histogram_quantile(0.99, sum by (le, model) (rate(llm_ttft_seconds_bucket[5m])))`).

### 1.3 Histogramas Clássicos em *Buckets* vs. Histogramas Nativos / *HDR*

Latências de *LLMs* abrangem **4–5 ordens de grandeza** — de um *semantic cache hit* de $3\text{ ms}$ a um *trace E2E* de raciocínio de $45.000\text{ ms}$:
* ***Buckets* Lineares Fixos Falham:** *Buckets* grosseiros (`[0.1, 0.5, 1.0, 5.0, 10.0]`) destroem a resolução em *ITL* `<50 ms` e *cache hits* (interpolação linear entre `0` e `100 ms` produz erros massivos de *P99*), enquanto adicionar 100 *buckets* finos em cada rótulo de métrica explode a memória de séries temporais do Prometheus.
* **Histogramas *HDR* (*High Dynamic Range*) e Histogramas Nativos do *Prometheus* (*DDSketch*):**
  * **Histogramas *HDR*** codificam valores usando um **expoente logarítmico + mantissa de precisão limitada** (ex.: 2–3 dígitos significativos), garantindo **erro relativo $\le 1\%$** uniformemente de $1\text{ ms}$ a $100.000\text{ ms}$ com memória mínima.
  * **Histogramas Nativos do *Prometheus*** (*buckets* exponenciais esparsos) eliminam o ajuste manual de *buckets* no momento do *scrape* e permitem fusão exata entre *pods* sem distorção por interpolação.

### 1.4 Higiene de Cardinalidade de Rótulos

Cada combinação única de rótulos cria uma série temporal separada no Prometheus (ocupando ~3 KB de RAM + *churn* de *WAL*):
* **Permitidos (Cardinalidade Limitada):** `model`, `tier`, `region`, `replica_pool`, `cache_status` (`hit_l1`, `hit_semantic`, `miss`), `finish_reason` (`stop`, `length`, `error`, `cancelled`).
* **Proibidos em Métricas (Cardinalidade Ilimitada):** `request_id`, `trace_id`, `user_id`, `session_id`, `prompt_hash`. Colocar `user_id` em um histograma de 30 *buckets* com $10^5$ usuários cria **$3 \times 10^6$ séries temporais**, derrubando o Prometheus! Coloque identificadores de alta cardinalidade estritamente dentro de ***Traces* do *OpenTelemetry*** e ***Prometheus Exemplars***.

---

## 2. *Tracing* Distribuído Através de *Gateway* → *Router* → *Prefill* → *Decode*

Quando uma única requisição sofre um pico de *P99 TTFT* de $4,2\text{ s}$, métricas dizem *que* um pico aconteceu; o ***tracing* distribuído** diz *onde* no *pipeline* os 4,2 segundos foram gastos — exatamente como `torch.profiler` decompõe um passo lento de treinamento em espera do `DataLoader`, despacho da CPU e tempo de *kernel CUDA*:

### 2.1 Propagação Ponta a Ponta de Contexto *W3C Trace*

O *AI Gateway* injeta cabeçalhos ***W3C Trace Context*** (`traceparent: 00-<128bit-trace-id>-<64bit-span-id>-01`) no *ingress* e os propaga através de cada salto — inclusive **entre *workers* desagregados de *Prefill* $\to$ Transferência *KV* via *RDMA*/*NIXL* $\to$ *Decode*** (anexando `traceparent` aos metadados *RPC* do plano de controle de transferência de *KV*!):

1. `gateway.ingress` (*Span* Raiz)
   * `gateway.rate_limit.reserve` (`token_est`, `tpm_remaining`)
   * `gateway.semantic_cache.lookup` (`embed_ms`, `hnsw_ms`, `top_cosine`, `guardrail_result`)
   * `gateway.dynamic_router` (`classifier_ms`, `p_frontier`, `selected_tier`)
   * `gateway.prefix_lb` (`matched_prefix_tokens`, `target_replica`, `spillover_triggered`)
2. `engine.prefill` (*Span* Servidor/Produtor)
   * `engine.scheduler.queue_wait` (`queue_depth`, `pending_prefill_tokens`)
   * `engine.prefill.forward` (`kv_cache_hit_tokens`, `computed_tokens`)
   * `engine.kv_transfer.rdma` (`bytes_transferred`, `nic_bw_gbps`) *(em clusters desagregados)*
3. `engine.decode` (*Span* Consumidor/*Stream*)
   * *Span Event*: `gen_ai.first_token` (marca a fronteira exata de *TTFT*!)
   * *Span Event*: `gen_ai.fallback_triggered` / `gen_ai.itl_stall` (se $\Delta t_i > 250\text{ ms}$)
   * Atributos (Convenções Semânticas *GenAI* do *OTel*): `gen_ai.system`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.response.finish_reasons`.

### 2.2 *Prometheus Exemplars* (Conectando Métricas a *Traces*)

Um ***Exemplar*** anexa uma tupla amostrada `(trace_id, value, timestamp)` diretamente a um incremento de *bucket* de histograma do Prometheus quando uma requisição excede um limiar de *SLO* (ou via amostragem por reservatório). No Grafana, clicar em um ponto *outlier* no **mapa de calor de *P99 TTFT*** salta direto para o *trace* distribuído exato no Jaeger/Tempo mostrando `queue_wait = 3,850 ms` em `prefill-pod-07`!

---

## 3. Arquitetura de Observabilidade e *Chaos Engineering*

```mermaid
flowchart TD
    Client["Tráfego de Clientes + Sondas Sintéticas"] --> GW["AI Gateway (OTel SDK + Filtro Chaos)"]
    ChaosCtrl["Controlador Chaos (Chaos Mesh / Política de Falhas)"] -.->|"1. Tempestade HTTP 503"| GW
    ChaosCtrl -.->|"2. Latência / Jitter tc netem"| Net["Rede Gateway <-> Réplica"]
    ChaosCtrl -.->|"3. Queda de Pod SIGKILL / OOM"| P1["Réplica Prefill / Decode 1"]
    ChaosCtrl -.->|"4. Clock Throttle nvidia-smi"| P2["Réplica 2 (Gray Failure)"]

    GW -->|"W3C traceparent"| Net
    Net --> P1
    Net --> P2

    GW -->|"Traces + Métricas OTLP gRPC"| Col["OTel Collector"]
    P1 -->|"OTLP + /metrics"| Col
    P2 -->|"OTLP + /metrics"| Col

    Col -->|"Exemplars + Histogramas Nativos"| Prom["Prometheus / Mimir"]
    Col -->|"Árvores Completas de Spans"| Tempo["Tempo / Jaeger Trace Store"]
    Prom --> Graf["Painéis SLO Grafana + Alertmanager"]
    Tempo --> Graf
```

---

## 4. *Chaos Engineering* para Resiliência de Inferência de *LLMs*

*Chaos Engineering* é a disciplina de **experimentar em um sistema distribuído dentro de um *blast radius* controlado** para provar que os mecanismos de resiliência (*circuit breakers*, transbordamento *bounded-load*, *fallback* de continuação no meio do *stream*, *autoscaling KEDA*) realmente sustentam sob física real de falhas — antes que uma queda real exponha *timeouts* mal configurados ou tempestades de retentativas.

### 4.1 Protocolo de Experimento *Chaos* (Invariantes de Segurança)
Todo experimento *chaos* segue quatro controles estritos:
1. **Hipótese de Estado Estacionário:** Quantifique o comportamento normal antes da injeção (ex.: *"Com carga mista de 200 RPS, Goodput $\ge 99,5\%$, P99 TTFT $\le 1,2\text{ s}$, P99 ITL $\le 80\text{ ms}$, zero vazamentos entre tenants."*).
2. **Contenção do *Blast Radius*:** Mire ou um *cluster* espelho dedicado de *staging* recebendo tráfego real, ou uma fatia canário estrita (`x-chaos-eligible: true` / $\le 5\%$ de tráfego não crítico em uma zona de disponibilidade).
3. **Condição Automatizada de Aborto:** Interrompa imediatamente a injeção de falhas se a *burn rate* global de *error budget* exceder o limiar ou a capacidade saudável de *fallback* saturar ($>85\%$ de utilização de *KV*).
4. **Verificar Observabilidade + Recuperação:** Nunca declare um teste *chaos* aprovado a menos que **tanto** os *SLOs* do usuário se mantenham *quanto* os *traces* do *OTel*/alertas do Prometheus diagnostiquem com precisão a falha injetada!

### 4.2 Cenários de Injeção de Falhas Específicos para *LLMs*

| Classe de Falha | Mecanismo de Injeção | Modo de Falha Alvo Exposto | Comportamento Esperado do *Gateway* |
| :--- | :--- | :--- | :--- |
| **1. Tempestades HTTP 503 / 429** | Filtro de falhas *Envoy* / *Gateway* ou *Chaos Mesh* `HTTPChaos` retornando `503` em $40\%$ das respostas da região Primária. | Tempestades de retentativas (ausência de *full jitter*), *thundering herds* de *circuit breaker* não atômico em `Half-Open`. | Circuito desarma `CLOSED -> OPEN` em $<5\text{ s}$; tráfego migra de forma limpa para Secundária; sondas `Half-Open` limitadas a $k=3$. |
| **2. Picos Sintéticos de Latência de Rede** | `tc qdisc add dev eth0 root netem delay 600ms 250ms distribution normal` do Linux nos *pods* de réplica ou saída do *gateway*. | *Timeouts* de leitura/*TTFT* ausentes, *streams SSE* travados pendurados abertos indefinidamente, amplificação por tempestade de *hedge*. | *Hedged requests* disparam em $t_{\text{hedge}}$ e cancelam o perdedor lento; *circuit breaker* baseado em *SLO* desarma na violação de *TTFT*; *keepalives SSE* detectam enlaces travados. |
| **3. Quedas por *OOM* / `SIGKILL` de Réplica** | `kubectl delete pod vllm-rep-0 --grace-period=0 --force` ou `kill -9` no meio do *decode* enquanto segura 30 *streams* ativos e *KV caches* quentes. | Truncamento silencioso de *TCP* no meio do *stream*, tempestade de remapeamento no anel de *consistent hash*, *OOM* em cascata nas réplicas restantes absorvendo tráfego. | Roteador *bounded-load* remove o nó morto; nós restantes transbordam graciosamente sem exceder o teto de *KV*; *gateway* executa ***fallback* de continuação no meio do *stream*** para os *streams* ativos! |
| **4. *Throttling* Térmico / de *Clock* da GPU (*Gray Failure*)** | Travar *clocks* dos *SMs* da GPU baixos (`nvidia-smi -lgc 300,300`) ou injetar *sleep* por passo de *kernel* para degradar velocidade de *decode* em $5\times$ enquanto retorna `HTTP 200`. | *Health checks* ingênuos de `200 OK` deixam a GPU degradada na rotação indefinidamente, arruinando o *P99 ITL*! | *Gateway* rastreia `P95_ITL > 100 ms` móvel por réplica -> desarma ***Circuit Breaker* ciente de *SLO*** -> coloca em quarentena a GPU com *gray failure* automaticamente! |

---

## 5. Linha do Tempo de Falha no Meio do *Stream* Injetada por *Chaos* e Recuperação por *Trace*

O diagrama de sequência abaixo rastreia um **experimento *Chaos `SIGKILL`* ponta a ponta** executado no meio do *decode* na `Réplica 1`, verificando que ***spans* W3C `traceparent`**, **recuperação por continuação no meio do *stream*** e **métricas *SLO* do Prometheus** operam juntos perfeitamente.

```mermaid
sequenceDiagram
    participant Client as "Cliente / Gerador de Carga"
    participant GW as "AI Gateway"
    participant Chaos as "Controlador Chaos"
    participant R1 as "Réplica 1 (Primária)"
    participant R2 as "Réplica 2 (Fallback)"
    participant OTel as "OTel Collector / Prom"

    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>GW: "Iniciar Span Raiz (trace_id=9a4f...)"
    GW->>R1: "Encaminhar prompt + traceparent: 00-9a4f...-01"
    R1-->>GW: "Transmitir tokens 1..85 (TTFT=190 ms)"
    GW-->>Client: "Encaminhar chunks SSE 1..85 (bufferizar partial_text)"

    Note over Chaos,R1: "Injeção Chaos: SIGKILL rígido no meio da geração"
    Chaos->>R1: "SIGKILL no Pod (Grace Period 0s)"
    R1-->>GW: "TCP RST / EOF inesperado no token 85"

    GW->>GW: "Registrar Span Event: stream_interrupted + Desarmar Circuito(R1)"
    GW->>R2: "Continuação no meio do stream (partial_text + traceparent: 00-9a4f...-02)"
    R2-->>GW: "Transmitir tokens de continuação 86..240"
    GW-->>Client: "Encaminhar chunks SSE 86..240 + [DONE] (Zero erro no cliente)"

    GW-)OTel: "Exportar Trace 9a4f (mostra prefill R1 + falha R1 + recuperação R2)"
    GW-)OTel: "Incrementar fallback_total{reason='mid_stream_reset'} + Gravar Histograma HDR E2E"
```

---

[← Anterior: 04 — Controle de Tráfego e Confiabilidade](./04-traffic-control-and-reliability.md) | [Visão Geral do Estágio 11](./README.md)
