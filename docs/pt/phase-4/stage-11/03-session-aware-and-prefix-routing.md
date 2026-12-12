# 03 — Roteamento *Session-Aware* e *Prefix-Aware*

[← Anterior: 02 — *Semantic Caching*](./02-semantic-caching.md) | [Visão Geral do Estágio 11](./README.md) | [Próximo: 04 — Controle de Tráfego e Confiabilidade →](./04-traffic-control-and-reliability.md)

---

*Load balancers* web padrão espalham requisições uniformemente pelos servidores, o que destrói acidentalmente *prefix caches* na GPU e força toda réplica a recomputar prefixos idênticos de *prompt*. Este documento explica como roteadores cientes de inferência preservam a localidade do *Key-Value cache* entre réplicas enquanto previnem sobrecarga por *hot-prefix*.

## Conceitos e Terminologia Fundamentais

* ***KV Cache* (*Key-Value Cache*):** Tensores intermediários de atenção *Key* e *Value* computados para *tokens* do *prompt* e armazenados na ***HBM*** (*High-Bandwidth Memory*) da GPU ou ***DRAM*** da CPU para que passos ou turnos subsequentes não os recomputem.
* ***Prefill*, *Decode* e *FLOPs*:** ***Prefill*** processa todos os *tokens* do *prompt* de entrada em paralelo ($\approx 2 \cdot P \cdot L$ operações de ponto flutuante, ou ***FLOPs***, para um modelo de $P$ parâmetros e *prompt* de $L$ *tokens*). ***Decode*** gera *tokens* de saída sequencialmente um por vez.
* ***Tensor Parallelism* (*TP*), *FP8* e *Tensor Cores*:** ***Tensor Parallelism*** divide camadas do modelo entre múltiplas GPUs (ex.: `TP=4`). ***FP8*** é um formato de ponto flutuante de 8 bits executado em unidades matriciais especializadas da GPU (***Tensor Cores***) classificadas em ***TFLOP/s*** ($10^{12}$ FLOP/s) ou ***PFLOPs*** ($10^{15}$ FLOPs).
* ***GQA* (*Grouped-Query Attention*):** Um design de atenção onde múltiplas cabeças de *query* compartilham menos cabeças de *Key*/*Value* (ex.: 8 cabeças *KV*), reduzindo a memória do *KV Cache* por *token*.
* ***Prefix Caching* (`RadixAttention` / `APC` / `KV Cache Reuse`):** Reuso no nível da *engine* de blocos *KV* armazenados entre requisições que compartilham um prefixo inicial de *tokens*. **`RadixAttention` do *SGLang*** indexa prefixos em uma ***radix tree*** (*trie* de prefixos comprimida), enquanto **`APC` (*Automatic Prefix Caching*) do *vLLM*** indexa blocos de *tokens* de tamanho fixo por *hash*.
* ***TTFT* e *ITL*:** ***TTFT* (*Time to First Token*)** é a espera até o *token* 1 ser emitido; ***ITL* (*Inter-Token Latency*)** é o tempo entre *tokens* de saída consecutivos.
* ***Round-Robin*, *Least-Connections* e Despejo *LRU*:** *Proxies* padrão (`kube-proxy`, NGINX, Envoy) alternam requisições sequencialmente (***Round-Robin***) ou escolhem o servidor com menos *sockets* abertos (***Least-Connections***). **Despejo *LRU* (*Least Recently Used*)** descarta os blocos *KV* mais antigos sem uso quando a *HBM* enche.
* ***Consistent Hashing* (`xxHash64`, `BLAKE3`, `Jump`, `HRW`, `Maglev`):** Mapeamento determinístico de uma chave de roteamento (`session_id` ou *hash* rápido de prefixo via `xxHash64`/`BLAKE3`) para uma réplica de modo que escalar em 1 nó mova apenas $\sim 1/N$ das chaves. ***Jump Consistent Hash*** é um mapeador de *buckets* sem memória $O(\ln N)$ (apenas escalonamento na cauda), enquanto ***Rendezvous Hashing* (*HRW*)** e ***Virtual-Node Hash Rings* / *Maglev*** lidam de forma limpa com nós arbitrários que caem.
* **Sobrecarga de *Hot-Prefix* e *Bounded-Load Consistent Hashing*:** **Sobrecarga de *hot-prefix*** ocorre quando um *prompt* popular (assimetria Zipfiana) sobrecarrega sua única GPU atribuída. ***Bounded-load consistent hashing*** impõe um teto de carga por réplica (`Cap`) usando fator de desequilíbrio $\epsilon$, transbordando tráfego excedente ao longo de uma sequência determinística de sondagem para réplicas secundárias aquecidas.
* **Preempção de *KV* e *Head-of-Line Blocking*:** **Preempção de *KV*** ocorre quando uma GPU sobrecarregada despeja ou pausa requisições ativas de *decode* para liberar *HBM*. ***Head-of-line blocking*** ocorre quando requisições ficam na fila atrás de trabalho pesado de *prefill*, disparando a latência de cauda (***P95*/*P99***).
* **Roteadores Nativos de Inferência (*SGLang Router*, *vLLM Production Stack* / *LMCache*, *NVIDIA Dynamo*):** Roteadores que rastreiam o posicionamento ao vivo de prefixos e a profundidade de fila das réplicas via mensageria ***Prometheus***, ***ZMQ*** (*ZeroMQ*) ou ***NATS*** para balancear afinidade de *cache* contra tempo de espera em fila.
* ***Serving* Desagregado, *RDMA*, *NIXL* e *NVMe*:** Separação entre GPUs de ***Prefill*** e GPUs de ***Decode*** com transferência dos blocos *KV* computados sobre rede *zero-copy* ***RDMA*** (*Remote Direct Memory Access*) / ***NIXL***, ou descarregamento (*offloading*) de blocos *KV* frios para *DRAM* da CPU / *SSDs* ***NVMe***.

---

## 1. Por que o *Load Balancing* Ingênuo Destrói o *Prefix Caching* e o *RadixAttention*

*Serving engines* modernas de *LLMs* — como ***SGLang*** (`RadixAttention`), ***vLLM*** (`Automatic Prefix Caching / APC`) e ***TensorRT-LLM*** (`KV Cache Reuse`) — preservam tensores *Key-Value* (*KV*) computados entre requisições na *HBM* da GPU (e camadas de *DRAM* da CPU) indexados por blocos de *tokens* de prefixo ou uma *radix tree*. Quando uma requisição recebida compartilha um prefixo de $L_{\text{hit}}$ *tokens* com uma entrada residente no *KV Cache*, a *engine* pula completamente o *prefill* desses $L_{\text{hit}}$ *tokens*.

### 1.1 A Física do Reuso de Prefixo

Considere um agente de código *multi-turn* ou *pipeline RAG* corporativo enviando um **prefixo compartilhado de $16.384$ *tokens*** (instruções de sistema + definições de ferramentas + contexto do repositório) seguido por uma nova mensagem de usuário de $256$ *tokens* em uma implantação **Llama-3-70B *FP8*** ($TP=4$ em $4\times$ H100):
* **Custo Computacional de *Prefill*:** O *prefill* denso de *transformer* exige $\approx 2 \cdot P \cdot L$ *FLOPs*:
  $$2 \times 70 \times 10^9 \times 16,384 \approx 2.29 \times 10^{15}\text{ FLOPs (2.29 PFLOPs)}$$
  A $\sim 1.200\text{ TFLOP/s}$ de *throughput* efetivo agregado *FP8* dos *Tensor Cores* em $4\times$ H100 (contabilizando tráfego de memória de atenção e sincronização coletiva), um ***cache miss* frio** incorre em **$\approx 1.900\text{ ms}$** de computação pura de *prefill* antes de emitir o *token* 1!
* ***Prefix Cache Hit* Quente:** Fazer o *prefill* apenas dos $256$ novos *tokens* de sufixo exige $2 \times 70 \times 10^9 \times 256 \approx 35,8\text{ TFLOPs}$ (mais a leitura dos blocos *KV* em *cache* durante a atenção), derrubando o ***TTFT* de $\sim 1.900\text{ ms}$ para $\sim 35\text{–}60\text{ ms}$** — uma **redução de $30\times\text{–}50\times$ no *TTFT*** e uma **redução de $98,4\%$ nos *FLOPs* de *prefill* da GPU**!

### 1.2 A Catástrofe do *Round-Robin* / *Least-Connections*

*Services* tradicionais do Kubernetes (`kube-proxy`), NGINX e Envoy usam por padrão *load balancing* ***Round-Robin*** ou ***Least-Connections*** sobre uma frota de $N$ réplicas de GPU idênticas. Como cada réplica de GPU mantém seu próprio *KV Cache* isolado em *HBM* (como processos Python separados com dicionários independentes em memória), espalhar turnos sequenciais por réplicas aleatórias força toda réplica a recomputar o *system prompt* compartilhado do zero:

1. **Colapso da Taxa de Acerto de Sessão Única:** Se um agente executa um *loop* de 8 turnos sob *Round-Robin* através de $N=16$ réplicas, o Turno 1 cai na Réplica 0, o Turno 2 cai na Réplica 1, o Turno 3 cai na Réplica 2... **Cada turno individual pousa em uma réplica fria com $0\%$ de taxa de acerto de *prefix cache*!** Mesmo depois de 16 turnos darem a volta, os blocos *KV* do Turno 1 na Réplica 0 provavelmente já foram despejados por pressão *LRU* do tráfego de outros *tenants*.
2. **Duplicação de *KV* na *HBM* por Toda a Frota (Desperdício de $N\times$):** Para *system prompts* populares compartilhados (ex.: 500 usuários concorrentes compartilhando o mesmo *prompt* de assistente de código de 10k *tokens*), o *Round-Robin* pulveriza requisições por todas as $N=16$ réplicas. Toda réplica precisa materializar e reter sua própria cópia redundante daquele *KV Cache* de 10k *tokens* na *HBM*!
   * Para Llama-3-70B (*GQA* com $8$ cabeças *KV*, $80$ camadas, $d_{\text{head}}=128$, *FP8* = $1\text{ byte}$):
     $$\text{KV/token} = 2 \times 80 \times 8 \times 128 \times 1\text{ B} = 163,840\text{ bytes} \approx 160\text{ KB/token}$$
     Um prefixo de 16k *tokens* consome **$2,56\text{ GB}$ de *HBM***. Replicá-lo redundantemente entre $16$ réplicas desperdiça **$40,96\text{ GB}$ de *HBM* preciosa** em vez de fixá-lo uma vez em $1\text{–}2$ réplicas e usar a *HBM* restante da frota para contextos distintos de usuários!

---

## 2. *Consistent Hashing* em *Hashes* de Prefixo e IDs de Sessão

Para restaurar a localidade do *KV Cache*, o *gateway* precisa rotear requisições que compartilham um prefixo ou conversa deterministicamente para a **mesma réplica**, minimizando a rotatividade de chaves (*key churn*) quando réplicas escalam para cima ou caem.

### 2.1 Escolhendo a Chave de Roteamento: `session_id` vs. `prefix_hash`

| Estratégia de Chave de Roteamento | Construção | Pontos Fortes | Pontos Cegos |
| :--- | :--- | :--- | :--- |
| **`session_id` / `conversation_id`** | Cabeçalho HTTP explícito (`x-session-id`) ou ID de *thread*. | *Hash* de *string* $O(1)$ trivial; isola estado de usuário *multi-turn* de forma limpa. | Perde reuso de prefixo **entre usuários** (1.000 usuários compartilhando um *system prompt* de 12k *tokens* + doc *RAG* ainda se espalham pelas $N$ réplicas!). |
| ***Hash* Canônico de Bloco de Prefixo** | Tokenize ou fatie por bytes os primeiros $K$ caracteres/*tokens* (ex.: *prompt* `system` + `tools` + `documents` iniciais, ou blocos alinhados de 512 *tokens*) e calcule *hash* via `xxHash64` / `BLAKE3`. | Captura **tanto** reuso *multi-turn* de usuário único *quanto* reuso de prefixo compartilhado entre usuários automaticamente com zero cabeçalhos no cliente. | Precisa de correspondência hierárquica do prefixo mais longo caso *prompts* diverjam após o *token* $K$ (ex.: Turno 2 adiciona 500 *tokens* após o *system prompt*). |
| ***Hashes* Hierárquicos de Prefixo** | Calcule *hashes* rolantes de blocos `[h_0, h_1, ..., h_m]` sobre blocos fixos de $B$ *tokens* (ex.: $B=64$ *tokens*). | Espelha a tabela exata de blocos *APC* do *vLLM*; casa profundidades arbitrárias de prefixo (`system` + `doc` + `turn_1` + `turn_2`). | *Overhead* de estado/CPU do roteador ligeiramente maior do que *hashing* único de `session_id`. |

### 2.2 *Hash Ring* vs. *Jump Consistent Hash* vs. *Bounded-Load Hashing*

O `hash(key) % N` padrão falha durante o *autoscaling* (adicionar 1 réplica de $N=8 \to 9$ remapeia $\sim 89\%$ das chaves, causando uma **tempestade de *cache* em toda a frota**). *Gateways* de produção usam algoritmos especializados de *consistent hashing*:

1. ***Jump Consistent Hash* (Lamping & Veach, 2014):**
   Um algoritmo *stateless* de **zero memória** que mapeia uma chave de 64 bits para um *bucket* em `[0, num_buckets - 1]` em **tempo $O(\ln N)$** com balanceamento uniforme exato e movimento mínimo de chaves ($1/N$ das chaves se movem ao adicionar um *bucket*):
   ```python
   def jump_consistent_hash(key: int, num_buckets: int) -> int:
       b = -1
       j = 0
       while j < num_buckets:
           b = j
           key = ((key * 2862933555777941757) + 1) & 0xFFFFFFFFFFFFFFFF
           j = int((b + 1) * (1 << 31) / ((key >> 33) + 1))
       return b
   ```
   *Limitação:* Suporta encolher/crescer apenas pela cauda (`bucket N-1`). Se a Réplica #3 cair dentre `[0..15]`, ***Rendezvous Hashing* (*HRW*)** ou um ***Virtual-Node Hash Ring* / Tabela *Maglev*** é preferível para que réplicas mortas arbitrárias possam ser removidas sem deslocar os IDs restantes.

2. ***Bounded-Load Consistent Hashing* (Mirrokni et al., Google):**
   O *consistent hashing* puro sofre do **Problema de Sobrecarga de *Hot-Prefix***: se um *system prompt* de agente viral gera $40\%$ do tráfego do *cluster*, sua única GPU atribuída derrete com 200 requisições na fila enquanto as outras $15$ GPUs ficam a $5\%$ de utilização!
   ***Bounded-Load Hashing*** impõe um teto estrito de carga por réplica usando o parâmetro de desequilíbrio $\epsilon \in [0,1, 0,5]$ (ex.: $c = 1 + \epsilon = 1,25$):
   $$\text{Cap} = \left\lceil (1 + \epsilon) \cdot \frac{\sum_{i=1}^{N} L_i + 1}{N} \right\rceil$$
   onde $L_i$ é a carga ativa atual da réplica $i$ (requisições em voo ou *tokens* de *prefill* pendentes). Se a réplica primária pelo *consistent hash* $r_0$ satisfaz $L_{r_0} < \text{Cap}$, roteia para $r_0$ (preservando o *KV Cache* quente). Se $L_{r_0} \ge \text{Cap}$, percorre deterministicamente a sequência de sondagem do *hash* $(r_1, r_2, \dots)$ até encontrar a primeira réplica abaixo de $\text{Cap}$ — criando uma **réplica secundária aquecida** em vez de espalhar a carga aleatoriamente!

---

## 3. Roteamento Composto *Prefix-Aware* + *Load-Aware*

O *bounded-load consistent hashing* usa um limiar binário de capacidade (`< Cap`). Roteadores modernos nativos de inferência — ***SGLang Router***, ***vLLM Production Stack* (*LMCache Router*)** e ***NVIDIA Dynamo*** — substituem o *hashing* cego por **roteamento composto *KV-aware* + *Load-aware***, rastreando *onde* os prefixos realmente vivem em tempo real.

### 3.1 Comparando *Round-Robin* Ingênuo vs. Roteamento *Prefix-Aware Bounded-Load*

```mermaid
flowchart TD
    Req["Requisição Recebida (Prefixo Compartilhado 16k + 256 Tokens Novos)"] --> Strat{"Arquitetura de Roteamento"}

    Strat -->|"Round-Robin Ingênuo"| RR["Ciclo: R0 -> R1 -> R2 -> R3"]
    RR --> RR0["R0: Miss Frio (Prefill 16k)"]
    RR --> RR1["R1: Miss Frio (Prefill 16k)"]
    RR --> RR2["R2: Miss Frio (Prefill 16k)"]
    RR0 --> ResRR["Resultado: ~0% Hit Rate, 4x KV Redundante na HBM, ~1900 ms TTFT"]
    RR1 --> ResRR
    RR2 --> ResRR

    Strat -->|"Prefix-Aware Bounded-Load"| Trie["1. Buscar Prefixo na RadixTree / Mapa de Blocos do Roteador"]
    Trie --> Match["2. Ranquear Réplicas por Comprimento de Prefixo Casado (L_hit)"]
    Match --> LoadCheck{"3. Carga Réplica Primária < Bounded Cap / Limiar de Custo?"}
    LoadCheck -->|"Sim (Fila Saudável e KV Livre)"| Primary["Rotear para Réplica Sticky (Hit KV Quente)"]
    Primary --> ResWarm["Resultado: 98% Prefill Pulado, ~45 ms TTFT"]
    LoadCheck -->|"Não (Sobrecarga de Hot Prefix)"| Spill["Rotear para Próxima Réplica Ociosa de Menor Custo (Reconstruir e Rastrear)"]
    Spill --> ResSpill["Resultado: Previne Explosão de Latência de Cauda, Expande Hot Prefix para 2 Réplicas"]
```

### 3.2 Arquiteturas em Produção

#### A. *SGLang Router* (*RadixTree* Aproximada + Comutação por Limiar de *Cache*)
O *SGLang Cache-Aware Router* mantém uma ***RadixTree* aproximada leve** na memória do *gateway* (com poda *LRU* periódica acompanhando a capacidade de *HBM* dos *workers*) em vez de consultar tabelas completas de *KV* pela rede a cada requisição:
1. Para o *prompt* $p$, case o prefixo de *tokens*/caracteres de $p$ contra a árvore aproximada de cada *worker* para obter `matched_len[w]`.
2. Verifique o balanço de carga do *cluster*: compute $\text{imbalance} = \max_w(\text{queue}_w) - \min_w(\text{queue}_w)$ (ou razão $\max/\min$).
3. **Modo *Cache-Affinity* (*Cluster* Balanceado):** Selecione o *worker* $w^* = \arg\max_w \text{matched\_len}[w]$ para maximizar o reuso de *RadixAttention*.
4. **Modo *Load-Balancing* (Desbalanceado / *Hot Prefix*):** Quando `imbalance > balance_abs_threshold` e `max / min > balance_rel_threshold`, mude para o ***worker* de menor fila** $w_{\min}$ para proteger a latência de cauda, e insira $p$ na árvore aproximada de $w_{\min}$ para que rajadas subsequentes se balanceiem naturalmente entre $w^*$ e $w_{\min}$.

#### B. *vLLM Production Stack* / Controlador *LMCache*
Réplicas expõem métricas da *engine* em tempo real via Prometheus/*ZMQ* (`vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:gpu_cache_usage_perc`, além de eventos de blocos de *prefix-cache*). O roteador combina:
* **Afinidade de *Prefix-Hash*:** Correspondência de bloco pelo prefixo mais longo sobre blocos de `block_size=16` *tokens*.
* **Penalidade de Pressão de *KV*:** Evita rotear um *prompt* longo para uma réplica cujo `gpu_cache_usage_perc > 90%`, pois pousar lá acionaria imediatamente **preempção ou despejo de blocos *KV*** de requisições ativas de *decode*!

#### C. Planejador *KV-Aware NVIDIA Dynamo* (Modelo Explícito de Custo de Tempo)
Em vez de limiares heurísticos, o *Dynamo* modela o **custo exato de *time-to-first-token*** de rotear o *prompt* $p$ (comprimento total $L_{\text{total}}$) para a réplica $r$ usando **eventos de criação/despejo de blocos *KV*** em tempo real publicados pelos *workers* sobre *NATS*/*ZMQ*:

$$\text{Score}(r, p) = w_{\text{overlap}} \cdot \underbrace{\big(L_{\text{total}} - L_{\text{matched}}(r, p)\big)}_{\text{Tokens Exigindo Prefill}} + w_{\text{load}} \cdot \underbrace{\text{PendingPrefillTokens}(r)}_{\text{Trabalho em Espera na Fila}} + w_{\text{decode}} \cdot \underbrace{\text{ActiveDecodeLoad}(r)}_{\text{Pressão de KV e Banda}}$$

Observe a beleza física dessa formulação: **se a réplica $r_0$ detém 16.000 *tokens* de prefixo em *cache* ($L_{\text{matched}} = 16.000$) mas tem 40.000 *tokens* na fila à sua frente**, uma réplica ociosa $r_1$ ($L_{\text{matched}} = 0$, $\text{PendingPrefillTokens} = 0$) vence sempre que:
$$t_{\text{prefill}}(16,000) < t_{\text{queue\_wait}}(40,000)$$
Isto é, o roteador transborda **precisamente no ponto físico de cruzamento** onde recomputar o *KV Cache* do zero em uma GPU ociosa é mais rápido do que esperar na fila pela GPU quente!

---

## 4. Linha do Tempo de Roteamento *Sticky Multi-Turn* e Transbordamento *Bounded-Load*

```mermaid
sequenceDiagram
    participant Agent as "Agente de Código"
    participant LB as "Roteador Prefix-Aware"
    participant R0 as "Réplica 0 (Primária)"
    participant R1 as "Réplica 1 (Secundária)"

    Note over Agent,R1: "Turno 1: Cold Start -> Atribuição Sticky"
    Agent->>LB: "Turno 1 (System Prompt 16k + Consulta 1)"
    LB->>LB: "Prefix hash -> R0 (load=2 < Cap=8)"
    LB->>R0: "Despachar Turno 1"
    R0-->>LB: "Prefill 16k + Decode (TTFT 1.9 s) -> KV em cache na HBM de R0"
    LB-->>Agent: "Transmitir resposta do Turno 1"

    Note over Agent,R1: "Turno 2: Sticky Hit em KV Cache Quente"
    Agent->>LB: "Turno 2 (16k + Turno 1 + Consulta 2)"
    LB->>LB: "Prefix match -> R0 (L_hit=16.5k, load=3 < Cap=8)"
    LB->>R0: "Despachar Turno 2"
    R0-->>LB: "RadixAttention Hit! Prefill apenas 120 tokens (TTFT 42 ms)"
    LB-->>Agent: "Transmitir resposta do Turno 2"

    Note over Agent,R1: "Turno 3: Rajada de Hot-Prefix Excede Bounded Load em R0"
    Agent->>LB: "Turno 3 (16k + Turnos 1-2 + Consulta 3)"
    LB->>LB: "Prefix match -> R0, MAS load R0=12 >= Cap=8 (Pico na Fila!)"
    LB->>LB: "Percorrer sondagem / pontuação -> Selecionar R1 ociosa (load=1 < Cap=8)"
    LB->>R1: "Transbordar Turno 3 para R1"
    R1-->>LB: "Reconstruir KV em R1 (TTFT 1.95 s vs >5 s na fila de R0)"
    LB->>LB: "Atualizar RadixTree do Roteador: prefixo agora quente em R0 e R1"
    LB-->>Agent: "Transmitir resposta do Turno 3 (Latência de cauda protegida)"
```

---

## 5. *Trade-Offs* de Taxa de Acerto de *Cache* vs. Latência de Cauda

Ajustar o botão de afinidade-versus-balanceamento-de-carga ($\epsilon$ do *bounded-load*, `balance_rel_threshold` do *SGLang* ou razão $w_{\text{overlap}}/w_{\text{load}}$ do *Dynamo*) governa uma curva clássica de latência de cauda em formato de U:

| Regime | Configuração da Política | Taxa de Acerto de Prefixo | Capacidade de *Prefill* da Frota | Comportamento de *P99 TTFT* e *ITL* |
| :--- | :--- | :---: | :---: | :--- |
| ***Load-Balance* Puro** ($\epsilon \to 0$) | *Least-Queue* / *Round-Robin* | $\sim \frac{1}{N} \approx 5\text{–}10\%$ | **Severamente degradada** (toda GPU desperdiça ciclos refazendo *prefill* de *tokens* idênticos) | Baixa variância em *RPS* minúsculo, **abismo de saturação catastrófico** em *RPS* moderado conforme filas de *prefill* explodem. |
| ***Sticky* Puro / Ilimitado** ($\epsilon \to \infty$) | *Consistent Hash* Estrito | $\sim 90\text{–}98\%$ | Reuso máximo de *FLOPs* em tráfego uniforme | **Severo *head-of-line blocking* e picos de *P99*** sob tráfego Zipfiano/*hot-prefix*; uma GPU sofre *OOM*/preempção enquanto pares ficam ociosos. |
| **Ponto Doce *Bounded-Load* / *Cost-Aware*** ($\epsilon \approx 0,2\text{–}0,35$) | Afinidade dentro do teto de carga; transbordamento baseado em custo | $\sim 75\text{–}90\%$ | Quase ótima (prefixos quentes replicam naturalmente por $2\text{–}k$ GPUs proporcionalmente à demanda!) | **Menor *P95*/*P99 TTFT* e *ITL*** tanto em cargas uniformes quanto assimétricas. |

### Sutileza-Chave: Prefixos Quentes Auto-Escalonáveis
No roteamento *bounded-load* ou *cost-aware*, prefixos quentes **replicam-se automaticamente de forma proporcional à sua taxa de requisições** sem configuração manual:
* Um prefixo frio/raro permanece fixado em **1 réplica** (zero *HBM* desperdiçada).
* Um prefixo moderadamente popular excedendo o $\text{Cap}$ de 1 GPU transborda deterministicamente para a **sonda #2**, aquecendo uma segunda réplica e dobrando seu *throughput* efetivo enquanto ainda alcança ~90% de taxa de acerto de *cache* entre essas 2 réplicas.
* Um *system prompt* global massivo aquece naturalmente **apenas tantas réplicas quantas seu *RPS* exigir**, deixando o restante do *cluster* livre para *prompts* de cauda longa.

### Interação com *Prefill*/*Decode* Desagregado (Ligação com o Estágio 9)
Em *clusters* desagregados onde *pools* de ***Prefill*** e *pools* de ***Decode*** são separados:
* **O roteamento *prefix-aware* aplica-se primariamente ao *pool* de *Prefill*** (para pular *FLOPs* redundantes de *prefill* via blocos *Radix*/*APC* quentes ou armazenamentos *KV* em CPU/*NVMe* como *Mooncake*/*LMCache*).
* Assim que o nó de *Prefill* termina, apenas o delta *KV* recém-gerado (ou blocos *KV* completos) é transferido via ***RDMA*/*NIXL*** para um **nó de *Decode*** escolhido puramente pela **capacidade livre de *KV* na *HBM* e utilização ativa de *decode* em *batch*** — desacoplando a afinidade de prefixo da pressão de memória de *decode*!

---

[← Anterior: 02 — *Semantic Caching*](./02-semantic-caching.md) | [Visão Geral do Estágio 11](./README.md) | [Próximo: 04 — Controle de Tráfego e Confiabilidade →](./04-traffic-control-and-reliability.md)
