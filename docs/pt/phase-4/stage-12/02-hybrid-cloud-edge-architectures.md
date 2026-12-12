# 02 — Arquiteturas *Hybrid Cloud-Edge*

[← *Runtimes* de *Edge* e Arquitetura Unificada](./01-edge-runtimes-and-unified-architecture.md) · [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md) · [Próximo: Metodologia Científica de *Benchmarking* →](./03-scientific-benchmarking-methodology.md)

---

Aplicações de IA em produção frequentemente combinam grandes modelos na nuvem com modelos menores executando diretamente no *laptop*, telefone ou navegador do usuário para que permaneçam rápidas, privadas e disponíveis mesmo quando servidores remotos ficam lentos ou fora do ar. Este guia cobre os padrões de detecção de falhas, privacidade, transferência de estado (*state-handoff*) e execução colaborativa que tornam sistemas *hybrid cloud-edge* confiáveis.

## Conceitos e Terminologia Fundamentais

Cada termo técnico, mecanismo de rede e conceito de inferência usado neste documento é definido abaixo em ordem de dependência:

* **Modelo de Fronteira vs. Modelo de *Edge*:** Um **modelo de fronteira** é um *LLM* massivo ($70\text{B–}405\text{B+}$ parâmetros) hospedado em um datacenter na nuvem. Um **modelo de *edge*** é um *LLM* compacto e quantizado ($1\text{B–}4\text{B}$ parâmetros) executando localmente no dispositivo do usuário via uma ***NPU* (*Neural Processing Unit***, um *chip* de IA dedicado de baixo consumo), ***MLX*** do Apple Silicon, **`llama.cpp`** ou ***WebGPU*** (uma API de computação em GPU de navegador).
* ***WAN*, *RTT* e *Handshake TCP/TLS*:** ***WAN* (*Wide Area Network*)** refere-se à internet pública conectando um dispositivo cliente a servidores remotos na nuvem. ***RTT* (*Round-Trip Time*, $T_{\text{RTT}}$)** é o tempo que um pacote de rede leva para viajar do cliente ao servidor e voltar. ***TCP*** (protocolo de transporte) e ***TLS*** (protocolo de criptografia) realizam um ***handshake*** multi-pacote para estabelecer uma conexão HTTPS segura antes de os dados fluírem.
* **Códigos de Erro HTTP (`408`, `429`, `500`, `502`, `503`, `504`) e *Rate Limiting* por *Token-Bucket*:** Códigos de status web padrão indicando falha: `408` (*Request Timeout*), `429` (*Too Many Requests*) e `500/502/503/504` (queda do servidor, *bad gateway*, serviço indisponível ou *gateway timeout*). APIs na nuvem impõem cotas usando ***rate limiting* por *token-bucket***, retornando cabeçalhos como `Retry-After` e `x-ratelimit-reset-tokens` quando o orçamento de um *tenant* se esgota.
* ***SSE* (*Server-Sent Events*) e `AsyncIterable<StreamChunk>`:** ***SSE*** é um protocolo leve de *streaming* HTTP onde o servidor envia blocos de texto gerados ("deltas") um a um sobre uma conexão aberta. Em TypeScript/JavaScript, **`AsyncIterable` / `AsyncGenerator`** fornece uma interface de programação uniforme para consumir blocos transmitidos assincronamente independentemente de virem da nuvem ou de um *runtime* local.
* ***TTFT* e *ITL*:** ***Time to First Token* (*TTFT*)** é o tempo decorrido desde o envio de um *prompt* até o primeiro *token* de saída chegar. ***Inter-Token Latency* (*ITL*)** é a lacuna de tempo entre *tokens* consecutivos transmitidos.
* ***Gray Failure*, *Watchdog* e `AbortController`:** Uma ***gray failure*** é um travamento silencioso onde uma conexão HTTP permanece aberta sem código de erro, mas para de enviar *tokens*. Um ***watchdog*** é um temporizador no lado do cliente (`TTFT Watchdog`, `ITL Stall Watchdog`) que detecta esses travamentos e chama **`AbortController.abort()`** — um sinal padrão de navegador/Node.js que cancela imediatamente uma requisição `fetch()` em voo.
* ***Circuit Breaker* (`CLOSED`, `OPEN`, `HALF-OPEN`), *Ring Buffer*, *Exponential Backoff + Jitter* e *Thundering Herd*:** Um ***Circuit Breaker*** é uma máquina de estados de tolerância a falhas que impede um cliente de esperar repetidamente em um *endpoint* quebrado na nuvem:
  * **`CLOSED`:** Operação normal; resultados recentes de requisições são rastreados em um ***ring buffer*** de tamanho fixo (array circular).
  * **`OPEN`:** Acionado quando falhas excedem um limiar; todas as requisições pulam imediatamente a nuvem ($0\text{ ms}$ de espera) e executam localmente por um período de *cooldown*.
  * **`HALF-OPEN`:** Após o *cooldown*, uma requisição de teste ("canário") ou sonda `/health` verifica se a nuvem se recuperou.
  * ***Exponential Backoff + Jitter*:** Dobrar o *cooldown* após cada sonda com falha adicionando pequena variação aleatória de tempo (***jitter***) para que milhares de clientes não se reconectem simultaneamente causando uma sobrecarga de ***thundering herd***.
* ***Tokenizer*, Vocabulário, *BPE*, *UTF-8*, `\uFFFD` e `<|eot_id|>`:** Um ***tokenizer*** divide texto em IDs numéricos de *tokens* usando um **vocabulário** específico do modelo e regras de mesclagem ***BPE* (*Byte-Pair Encoding*)**. Como modelos de nuvem e de *edge* usam vocabulários incompatíveis, transferências (*handoffs*) devem passar texto ***UTF-8*** puro (removendo qualquer caractere substituto multibyte quebrado ao final **`\uFFFD`**) em vez de IDs de *tokens*. **`<|eot_id|>`** é um marcador de fim de turno; omiti-lo durante a **continuação por *assistant prefill*** instrui o modelo local a continuar a resposta parcial transparentemente.
* **Janela de Contexto ($N_{\text{ctx}}$), *RAG*, *KV Cache*, *GQA*, *FLOPs* e *TFLOPS*:** A **janela de contexto** é o número máximo de *tokens* que um modelo pode processar de uma vez. ***RAG* (*Retrieval-Augmented Generation*)** injeta documentos externos recuperados no *prompt*. O ***KV Cache*** armazena tensores de atenção *Key*/*Value* para todos os *tokens* de contexto; ***GQA* (*Grouped-Query Attention*)** compartilha cabeças *Key*/*Value* entre cabeças *Query* para reduzir a memória *KV*. ***FLOPs*** medem operações matemáticas totais, e ***TFLOPS*** medem trilhões de *FLOPs* por segundo.
* **Compactação de Contexto, *IndexedDB* e *SQLite*:** **Compactação de contexto** encolhe um histórico longo de nuvem para caber em um orçamento local menor de *tokens* podando esquemas de ferramentas e resumindo turnos mais antigos, armazenando resumos localmente no ***IndexedDB*** (banco do navegador) ou ***SQLite*** (banco de arquivo local).
* ***PII*, Soberania de Dados, *Zero-Egress* e Conformidade (`HIPAA`, `GDPR`, `SOC2`):** ***PII* (*Personally Identifiable Information*)** inclui nomes, números de previdência/CPF, prontuários médicos e credenciais. Políticas de **soberania de dados** e ***zero-egress*** garantem que dados restritos nunca deixem o dispositivo local, atendendo às regras de saúde (**HIPAA**), privacidade da UE (**GDPR**) e segurança corporativa (**SOC2**).
* ***Pre-Flight PII Guard*, *Regex*, *Luhn Checksum*, Entropia de Shannon, *NER*, *ONNX*/*WASM* e Pseudonimização:** Um *scanner* local rápido combinando ***Regex*** (correspondência de padrões), ***Luhn checksums*** (validação de dígitos de cartão de crédito), **entropia de Shannon** (medindo aleatoriedade de caracteres para detectar chaves de API) e um minúsculo classificador ***NER* (*Named Entity Recognition*)** (ex.: BERT/DeBERTa) rodando via ***ONNX*** (*Open Neural Network Exchange*) e ***WASM*** (*WebAssembly*). **Pseudonimização (*Redact-Burst-Rehydrate*)** troca temporariamente *PII* por marcadores (`[PERSON_1]`) antes da inferência na nuvem e restaura o texto real localmente no retorno.
* ***Speculative Decoding* (*Edge-Draft* / *Cloud-Verify*), *Rejection Sampling*, *PoP* e *gRPC*:** ***Speculative decoding*** pareia um modelo ***draft*** local rápido que propõe $\gamma$ *tokens* candidatos com um grande **verificador alvo** na nuvem que checa todas as $\gamma + 1$ posições em uma passagem *forward* paralela. ***Rejection sampling*** padrão garante matematicamente a exata mesma distribuição de saída que o modelo na nuvem sozinho. Um ***PoP* (*Point of Presence*)** é um servidor regional de *edge* próximo ao usuário que reduz $T_{\text{RTT}}$, e ***gRPC*** é um protocolo binário *Remote Procedure Call* de alto desempenho.

---

## 1. Motivação: Resiliência, Privacidade e Economia de Latência

Depender exclusivamente de APIs de fronteira remotas cria três vulnerabilidades em produção:

1. **Falhas de Disponibilidade e Latência de Cauda:** *Clusters* de inferência na nuvem sofrem preempção de GPUs, quedas regionais (`HTTP 502/503/504`), esgotamento de *token-bucket* do *tenant* (`HTTP 429`) e travamentos em fila onde o *TTFT* dispara de $200\text{ ms}$ para $>10\text{ s}$. Em ambientes *offline* ou com conectividade intermitente (aviões, engenharia de campo, clientes móveis desconectados), APIs na nuvem falham com taxas de erro de $100\%$.
2. **Soberania de Dados e Vazamento de *PII*:** Enviar prontuários médicos não redigidos, credenciais, código-fonte ou identificadores financeiros através de enlaces *WAN* externos viola fronteiras estritas de conformidade (*HIPAA*, *GDPR*, *SOC2*) ou políticas corporativas de *zero-egress*.
3. **Assimetria de Custo e Largura de Banda:** Tarefas triviais de classificação, formatação e contexto curto pagam *RTT* de rede na nuvem e margens por *token* desnecessárias quando um modelo local quantizado de $1\text{B–}4\text{B}$ já reside ocioso na *NPU*, GPU Apple Silicon ou dispositivo *WebGPU* do usuário.

Uma **Arquitetura *Hybrid Cloud-Edge*** unifica modelos de fronteira na nuvem ($70\text{B–}405\text{B+}$) e modelos compactos *on-device* ($1\text{B–}4\text{B}$, ex.: Llama-3.2-3B-Instruct, Qwen2.5-3B, Phi-3.5-mini) atrás de uma única ***Inference Policy Engine*** no lado do cliente, transformando o *runtime* de *edge* de um brinquedo em um plano automático de sobrevivência e privacidade.

---

## 2. Detecção de Falhas, *Watchdogs* e *Circuit Breakers*

*Failover* ingênuo captura apenas respostas explícitas `HTTP 500/503` após um *timeout* de *TCP*/*TLS* de vários segundos. Clientes híbridos em produção precisam detectar **degradação branda** (travamentos silenciosos de *stream* e violações de *SLA*) usando temporizadores em camadas e máquinas de estados — muito parecido com adicionar um *watchdog* de *timeout* por *token* em torno de um *loop* `async for chunk in stream` em Python:

### 2.1 Quatro Sinais Concretos de Falha

| Modo de Falha | Mecanismo de Detecção | Limiar Típico | Ação |
| :--- | :--- | :--- | :--- |
| ***Offline* Rígido / Queda de Rede** | `navigator.onLine === false`, `ENETUNREACH`, falha no *handshake* DNS/TLS | Imediato ($< 200\text{ ms}$) | Ignorar nuvem imediatamente; rotear direto para o *runtime* local. |
| **Esgotamento de *Rate-Limit*** | `HTTP 429 Too Many Requests` + `Retry-After` / `x-ratelimit-reset-tokens` | Imediato nos cabeçalhos da resposta | Desarmar *cooldown* curto de *rate-limit*; fazer *failover* para modelo local em vez de travar a *UX*. |
| **Sobrecarga / Queda a Montante** | `HTTP 500, 502, 503, 504` ou `HTTP 408` | Imediato no código de status | Incrementar contador de falhas do *circuit breaker*; fazer *failover* local da requisição atual. |
| **Travamento de *SLA* em *Streaming* (*Gray Failure*)** | ***TTFT Watchdog*** ($T_{\text{first\_delta}} > T_{\text{TTFT\_max}}$) e ***ITL Stall Watchdog*** (lacuna entre blocos *SSE* $> T_{\text{stall\_max}}$) | `TTFT_max = 1500–2500 ms`, `ITL_stall = 3000 ms` | `AbortController.abort()` no *stream* `fetch()` travado na nuvem; transferir estado para o *runtime* local. |

### 2.2 Máquina de Estados do *Circuit Breaker* no Lado do Cliente

Falhar no *timeout* de *TTFT* em *toda* requisição de usuário durante um *brownout* de 10 minutos na nuvem adicionaria $2\text{ s}$ de tempo morto de espera a cada turno. Um ***Circuit Breaker* de janela deslizante** elimina penalidades repetidas de *timeout*:

* **`CLOSED` (Normal):** Requisições tentam execução na nuvem. Um *ring buffer* rastreia as últimas $W = 20$ requisições (ou janela de $60\text{ s}$). Se a taxa de falhas (5xx + 429 + abortos do *watchdog* de *TTFT*) exceder o limiar $p_{\text{fail}} \ge 0,30$ (ou $3$ falhas consecutivas), transiciona para `OPEN`.
* **`OPEN` (Modo de Sobrevivência em *Edge*):** Todas as requisições não críticas contornam a nuvem imediatamente ($0\text{ ms}$ de espera em rede) e executam no *runtime* local *WebGPU*/*MLX* por uma duração de *cooldown* $T_{\text{cooldown}}$ (ex.: $30\text{ s}$ com *exponential backoff* + *jitter* de $\pm 20\%$).
* **`HALF-OPEN` (Sondagem):** Após $T_{\text{cooldown}}$ expirar, **uma** requisição canário (ou uma sonda leve não bloqueante `/health` em segundo plano) tem permissão para atingir a nuvem. Se tiver sucesso dentro do *SLA* de *TTFT*, transiciona de volta para `CLOSED`; se falhar, volta para `OPEN` com *cooldown* dobrado (limitado a $5\text{ min}$). O *jitter* impede que frotas sincronizadas de clientes criem um *thundering herd* quando a nuvem se recupera.

---

## 3. *Failover* Transparente e Preservação de Estado

Para a UI e a lógica de agentes a jusante, os *backends* de nuvem e de *edge* devem implementar um contrato assíncrono de *streaming* idêntico (`AsyncIterable<StreamChunk>` emitindo deltas normalizados no estilo OpenAI).

### 3.1 *Failover* Pré-Primeiro-*Token* vs. No Meio do *Stream*

O *failover* divide-se em dois casos distintos de transferência de estado (*state-handoff*):

1. ***Failover* Pré-Primeiro-*Token* (Zero *Tokens* Emitidos):**
   * A nuvem falha com `503`/`429` ou desarma o *TTFT Watchdog* antes de emitir qualquer *token* de conteúdo ao usuário.
   * **Transferência:** O cliente cancela o `AbortController`, compacta o histórico da conversa para o orçamento de contexto local e despacha o *prompt* completo de forma limpa para o modelo local *WebGPU*/*MLX*. O usuário percebe apenas um *TTFT* levemente maior ($\sim 1,8\text{ s}$ em vez de $0,4\text{ s}$) e zero erro na UI.

2. ***Failover* No Meio do *Stream* (Prefixo Parcial Já Renderizado):**
   * Suponha que a nuvem transmita $k = 42$ *tokens* (`"Para configurar o listener TLS no NGINX, primeiro..."`) e então trave por $>3\text{ s}$ (preempção de nó GPU ou *reset* de *proxy* a montante). Você **não pode** limpar a tela do usuário nem recomeçar do zero sem corromper drasticamente a *UX*.
   * **Transferência de Prefixo de Continuação:** O cliente captura a *string* parcial acumulada do assistente $Y_{\text{partial}}$ já exibida ao usuário, anexa-a como uma **continuação por *assistant prefill*** (ou sufixo bruto de completação no *template* de *chat* sem fechar `<|eot_id|>`) e roda o *prefill* local sobre `[Compacted_Messages + Y_partial]`.
   * **Armadilha de Fronteira de *Tokenizer*:** Como o modelo na nuvem (ex.: GPT-4o `o200k_base` ou DeepSeek-V3) e o modelo local 3B (ex.: Llama-3 `tiktoken` 128K ou Qwen2.5 151K) usam **vocabulários e regras de mesclagem *BPE* diferentes**, você deve transferir **texto *UTF-8***, nunca IDs brutos de *tokens*! Além disso, se a conexão da nuvem caiu no meio de um caractere *UTF-8* multibyte ou espaço em branco, remova bytes substitutos Unicode incompletos no final (`\uFFFD`) antes de retokenizar no *tokenizer* local *WASM*/*MLX*. Se $Y_{\text{partial}}$ termina no meio de uma palavra (ex.: `"configur"`), alimentar `"configur"` como texto de prefixo força o *tokenizer* local a tokenizar `"configur"` e continuar transparentemente (`"ação"`), preservando a continuidade gramatical.

```typescript
// Wrapper conceitual de stream unificado com watchdog TTFT/ITL + transferência de continuação
async function* streamWithEdgeFailover(
  messages: ChatMessage[],
  localRuntime: EdgeRuntime,
  policy: HybridPolicy
): AsyncGenerator<string> {
  let emittedText = "";
  const abortCtrl = new AbortController();

  if (circuitBreaker.allowCloud() && navigator.onLine) {
    try {
      const cloudStream = fetchCloudSSE(messages, abortCtrl.signal, {
        ttftTimeoutMs: policy.ttftBudgetMs,   // ex. 1500 ms
        itlStallTimeoutMs: policy.itlMaxMs,   // ex. 3000 ms
      });
      for await (const delta of cloudStream) {
        emittedText += delta;
        yield delta;
      }
      circuitBreaker.recordSuccess();
      return;
    } catch (err) {
      abortCtrl.abort();
      circuitBreaker.recordFailure(err);
      // Segue de forma limpa para a engine de sobrevivência local de edge
    }
  }

  // Adaptação de contexto para VRAM/janela de contexto local menor
  const adapted = await compactContextForEdge(messages, emittedText, localRuntime);
  for await (const delta of localRuntime.generateStream(adapted)) {
    yield delta;
  }
}
```

### 3.2 Truncamento da Janela de Contexto e Sumarização Rolante

Uma API de fronteira na nuvem mantém rotineiramente $64\text{K–}200\text{K}$ *tokens* de histórico de conversa, blocos *RAG* recuperados e esquemas de ferramentas. Em um *laptop* de consumo ou aba de navegador rodando um modelo 3B Q4, tentar fazer *prefill* de $64\text{K}$ *tokens* aciona duas falhas catastróficas:
* ***OOM* de *KV Cache*:** Mesmo com *GQA* ($n_{\text{kv\_heads}} = 8$, $d_{\text{head}} = 128$, $L = 28$ camadas, *FP16*), a pegada de *KV* é:
  $$M_{\text{KV}} = 2 \times 28 \times 8 \times 128 \times 2\text{ B} \times N_{\text{ctx}} = 114{,}688\text{ B/token} \approx 112\text{ KB/token}$$
  Em $N_{\text{ctx}} = 64.000$, o *KV* sozinho consome **$7,17\text{ GB}$**, estourando o `maxBufferSize` do navegador ($1\text{–}4\text{ GB}$) e a RAM de 8 GB do *laptop*! Em $N_{\text{ctx}} = 4.096$, o *KV* consome apenas **$448\text{ MB}$**.
* **Parede de Latência de *Prefill*:** No *WebGPU* sem *Tensor Cores* em hardware ($\sim 3\text{–}8\text{ TFLOPS}$ *FP16* efetivos), fazer *prefill* de $64\text{K}$ *tokens* em um modelo 3B exige $\sim 3,84 \times 10^{14}\text{ FLOPs} \implies 48\text{–}128\text{ segundos}$ de *TTFT*!

Portanto, antes de transferir para o modelo de *edge*, o **Compactador de Contexto** impõe um orçamento local estrito de *tokens* $B_{\text{local}}$ (ex.: $4.096$ ou $8.192$ *tokens* menos `max_new_tokens`), contado usando o ***tokenizer* exato do modelo local** (já que contagens de *tokens* divergem em $5\text{–}15\%$ entre *tokenizers*):

1. **Poda de Sistema e Esquema de Ferramentas:** Troque esquemas JSON verbosos de chamadas de ferramentas na nuvem e *system prompts* de várias páginas por uma instrução de sistema compacta ajustada para *edge* ($<300$ *tokens*) e apenas o subconjunto ativo de ferramentas.
2. **Cabeça Fixa + Janela de Cauda Rolante:** Preserve sempre `System_Prompt` (turno 0) + `Most_Recent_Turns` ($T_{n-2}, T_{n-1}, T_n$) + `Y_partial`.
3. **Sumarização Rolante em Segundo Plano:** Enquanto a nuvem estiver saudável, ou assincronamente via o modelo local 1B/3B entre turnos, comprima turnos antigos despejados $[T_1 \dots T_{n-3}]$ em um bloco denso de $250$ *tokens* `<conversation_summary>` armazenado no *IndexedDB*/*SQLite* do cliente. No *failover*, o modelo de *edge* enxerga `[Compact_System, Summary, Recent_Turns, Y_partial]` — retendo continuidade semântica dentro de um orçamento de $2\text{K–}4\text{K}$.

---

## 4. Roteamento Local Preservador de Privacidade

O *failover* é reativo; o **roteamento por privacidade** é proativo. Antes que qualquer *prompt* cruze a interface de rede, um ***Pre-Flight PII & Sensitivity Guard*** *on-device* inspeciona o *payload* em $<10\text{ ms}$:

1. **Camada 1 — Varredura Determinística de Padrões e Entropia ($<1\text{ ms}$):** *Regex* + validadores *Luhn*/*checksum* para cartões de crédito, SSNs, *JWTs*, prefixos de segredos AWS/OpenAI/GitHub (`sk-`, `AKIA`, `ghp_`), checagens de entropia de Shannon ($H > 4,5\text{ bits/char}$) para segredos base64 e *tags* explícitas de política de usuário/espaço de trabalho (`sensitivity: "restricted"`).
2. **Camada 2 — Classificador *NER* Compacto *On-Device* ($5\text{–}15\text{ ms}$):** Um classificador de *tokens* *BERT*/*DeBERTa-v3-xsmall* quantizado de $20\text{–}60\text{ MB}$ em *ONNX*/*WASM* identificando `PERSON`, `ORG`, `LOC`, `MEDICAL_CONDITION` e `ACCOUNT_ID`.

Dependendo da política corporativa, a sensibilidade detectada aciona um de dois caminhos:
* **Fixação Local Estrita (*Zero-Egress*):** Qualquer turno (ou sessão inteira uma vez marcada) contendo *PII*/credenciais é fixado exclusivamente no *runtime* local *MLX* / `llama.cpp` / *WebGPU*. A telemetria de nuvem é suprimida para que *prompts* brutos nunca toquem *logs* remotos.
* ***Redact-Burst-Rehydrate* Local (Pseudonimização):** Quando raciocínio de fronteira é necessário em um documento contendo entidades *PII* isoladas, o cliente substitui entidades localmente por marcadores reversíveis (`"Redija um aviso de desligamento para [PERSON_1] em [EMAIL_1]"`), envia o *prompt* sanitizado em rajada para o modelo de fronteira na nuvem e reidrata deterministicamente `[PERSON_1]` $\rightarrow$ `"Alice Vance"` localmente conforme os blocos *SSE* chegam. *(Aviso de caso de borda: quase-identificadores indiretos — como cargos únicos + datas — não podem ser capturados por simples substituição de entidades; cargas de trabalho de alta garantia devem usar Fixação Local Estrita.)*

---

## 5. Colaboração Especulativa *Edge-Draft* / *Cloud-Verify*

Além de *fallback* e privacidade, modelos de *edge* e de nuvem podem colaborar **dentro de uma única geração** via ***Distributed Speculative Decoding***:

* **Mecanismo:** O cliente executa um modelo *draft* rápido de $0,5\text{B–}1,5\text{B}$ localmente (ex.: Qwen2.5-0.5B a $>120\text{ tok/s}$ no Apple Silicon *MLX*) para gerar $\gamma$ *tokens* candidatos $(x_1, \dots, x_\gamma)$ junto com probabilidades de rascunho $q(x_i \mid x_{<i})$. O cliente transmite `[prompt_delta, x_1 ... x_gamma, q_1 ... q_gamma]` ao servidor na nuvem executando o verificador alvo de $70\text{B–}405\text{B}$.
* **Verificação na Nuvem:** O servidor na nuvem avalia todas as $\gamma + 1$ posições em uma **única passagem *forward* paralela** (*prefill* de verificação), computa probabilidades alvo $p(x_i \mid x_{<i})$, executa *rejection sampling* especulativo padrão sem perdas (aceitando $x_i$ com probabilidade $\min(1, p_i / q_i)$, amostrando de $\text{norm}(\max(0, p_i - q_i))$ na primeira rejeição) e retorna o comprimento do prefixo aceito $\alpha \in [0, \gamma]$ mais o *token* bônus/de correção $x_{\alpha+1}$ em uma única resposta HTTP/*gRPC*.

### 5.1 A Desigualdade de Latência *WAN* (Quando a Colaboração Vence vs. Perde)

Ao contrário do *speculative decoding* intra-nó (onde a comunicação rascunho-para-verificador é $<10\ \mu\text{s}$ sobre *NVLink*/*HBM*), a especulação *edge-to-cloud* paga um **tempo de ida e volta na rede ($T_{\text{RTT}}$)** em cada ciclo de verificação:

$$T_{\text{spec\_cycle}} = \gamma \cdot T_{\text{edge\_tok}} + T_{\text{RTT}} + T_{\text{cloud\_verify}}(\gamma + 1)$$

Comparando contra *streaming* autoregressivo padrão na nuvem gerando $(\alpha + 1)$ *tokens* no tempo de *decode* na nuvem $T_{\text{cloud\_tok}}$:

$$\text{Speedup} \iff \gamma \cdot T_{\text{edge\_tok}} + T_{\text{RTT}} + T_{\text{cloud\_verify}}(\gamma + 1) < (\alpha + 1) \cdot T_{\text{cloud\_tok}}$$

**Números Concretos:**
* **Regime Ruim (*RTT* Alto, Nuvem Rápida):** Se $T_{\text{RTT}} = 80\text{ ms}$, $\gamma = 4$, $\alpha = 3$ ($4$ *tokens* líquidos), $T_{\text{edge\_tok}} = 8\text{ ms}$, $T_{\text{cloud\_verify}} = 35\text{ ms}$ e $T_{\text{cloud\_tok}} = 20\text{ ms}$ ($50\text{ tok/s}$):
  $$T_{\text{spec\_cycle}} = 32 + 80 + 35 = 147\text{ ms}\ \text{vs.}\ 4 \times 20 = 80\text{ ms}\quad (\mathbf{1.84\times\text{ mais lento!}})$$
* **Regime Vencedor (*Edge PoP* Regional de Baixo *RTT* + Nuvem 405B Pesada + $\gamma$ Maior / *Tree Draft*):** Se $T_{\text{RTT}} = 12\text{ ms}$, $\gamma = 10$ (ou uma árvore de *tokens* rendendo $\alpha = 7$, $8$ *tokens* líquidos), $T_{\text{edge\_tok}} = 5\text{ ms}$, $T_{\text{cloud\_verify}} = 55\text{ ms}$ e $T_{\text{cloud\_tok}} = 45\text{ ms}$ ($22\text{ tok/s}$ em 405B):
  $$T_{\text{spec\_cycle}} = 50 + 12 + 55 = 117\text{ ms}\ \text{vs.}\ 8 \times 45 = 360\text{ ms}\quad (\mathbf{3.08\times\text{ mais rápido!}})$$

Mesmo quando a aceleração bruta de relógio é marginal, **a ocupação de *decode* da GPU na nuvem cai por $(\alpha + 1)\times$** (transformando 8 passos seriais de *decode memory-bound* em 1 passo de verificação eficiente em computação), cortando drasticamente o custo de computação do servidor na nuvem enquanto permite à UI de *edge* renderizar *tokens* rascunho otimistas especulativamente com *rollback* visual em rejeições raras.

---

## 6. Fluxograma da *Engine* de Decisão Híbrida

```mermaid
flowchart TD
    Req["Turno do Usuário Recebido + Histórico da Conversa"] --> PII{"Varredura Local Pre-Flight de PII / Política"}
    PII -->|"PII Restrita Detectada (Zero-Egress)"| Compact["Compactador de Contexto (Orçamento Tokenizer Local)"]
    PII -->|"PII Redigível"| Redact["Mascarar Entidades Localmente (Mapa de Tokens)"]
    PII -->|"Público / Não Sensível"| NetCheck{"Online e Circuit Breaker Closed ou Half-Open?"}
    Redact --> NetCheck

    NetCheck -->|"Não (Offline / Circuito OPEN)"| Compact
    NetCheck -->|"Sim"| Mode{"Edge-Draft Especulativo Habilitado e Baixo RTT?"}

    Mode -->|"Sim"| Draft["Edge 0.5B-1.5B Rascunha Gamma Tokens"]
    Draft --> CloudVerify["RPC de Verificação Paralela Alvo na Nuvem"]
    CloudVerify -->|"Prefixo Aceito + Bônus"| StreamOut["Reidratar PII (se preciso) + Emitir Stream"]
    CloudVerify -->|"503 / 429 / Timeout"| Trip["Atualizar Circuit Breaker + Cancelar Requisição"]

    Mode -->|"Não"| CloudStream["Stream SSE Nuvem (Watchdogs TTFT e ITL Armados)"]
    CloudStream -->|"Chunks Saudáveis"| StreamOut
    CloudStream -->|"429 / 503 / TTFT > 1.5s / Travamento ITL > 3s"| Trip

    Trip --> Compact
    Compact -->|"Preservar Sistema + Resumo + Recentes + Saída Parcial"| LocalRun["Runtime de Edge (WebGPU / MLX / llama.cpp)"]
    LocalRun --> StreamOut
```

---

## 7. Linha do Tempo de Execução de *Failover*: Travamento na Nuvem até Sobrevivência Local em *Edge*

```mermaid
sequenceDiagram
    participant UI as "UI Cliente"
    participant Engine as "Engine de Política Híbrida"
    participant Cloud as "API Nuvem (Fronteira 70B+)"
    participant Edge as "Runtime Local (WebGPU / MLX 3B)"

    Note over UI,Edge: Fase 1 - Streaming Normal na Nuvem
    UI->>Engine: "Enviar Turno 1 (Prompt Público)"
    Engine->>Cloud: "POST /v1/chat/completions (timer TTFT = 1500ms)"
    Cloud-->>Engine: "Deltas SSE HTTP 200 (TTFT = 320ms)"
    Engine-->>UI: "Transmitir tokens de forma limpa"

    Note over UI,Edge: Fase 2 - Travamento no Meio do Stream e Failover Transparente
    UI->>Engine: "Enviar Turno 8 (contexto nuvem 18K)"
    Engine->>Cloud: "POST /v1/chat/completions (timer TTFT = 1500ms)"
    Cloud-->>Engine: "HTTP 200 + 14 tokens emitidos (Y_partial)"
    Note over Cloud: "GPU da nuvem trava ou upstream retorna 503 / reset"
    Engine->>Engine: "Watchdog ITL dispara (>3000ms) -> abort() + desarma Circuit Breaker"
    Engine->>Engine: "Compactar histórico 18K -> resumo 3.5K + recentes + Y_partial"
    Engine->>Edge: "Prefill contexto compactado + continuação Y_partial"
    Edge-->>Engine: "Gerar tokens restantes (25-70 tok/s on-device)"
    Engine-->>UI: "Continuação transparente a partir do token 15 (zero erro na UI)"
```

---

## Navegação

* **Anterior:** [← 01 — *Runtimes* de *Edge* e Arquitetura Unificada](./01-edge-runtimes-and-unified-architecture.md)
* **Subir:** [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md)
* **Próximo:** [03 — Metodologia Científica de *Benchmarking* →](./03-scientific-benchmarking-methodology.md)
