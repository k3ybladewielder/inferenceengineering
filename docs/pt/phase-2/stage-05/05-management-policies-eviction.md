# 05 — Políticas de Gerenciamento: *Pinning*, Admissão, *Eviction* e *Anti-Thrashing*

[← Anterior: Hierarquia de *Offloading*](./04-offloading-hierarchy.md) · [Visão Geral do Estágio 5](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md)

---

Quando a memória da GPU, a RAM do sistema e as unidades de estado sólido enchem todos com históricos de conversa em *cache*, o servidor precisa decidir quais blocos manter, quais rebaixar (*demote*) e quais descartar. Esta lição explica as regras que protegem requisições ativas contra corrupção de dados, impedem *jobs* em *batch* de uso único de expulsarem *prompts* compartilhados e evitam que as camadas de memória entrem em *thrashing*.

## Conceitos e Terminologia

* ***KV Cache* e Camadas de Memória (*Tier 1 VRAM*, *Tier 2 Pinned RAM*, *Tier 3 NVMe*):** Blocos de atenção *Key-Value* salvos armazenados em três níveis: ***Tier 1*** (***VRAM* / *HBM*** rápida da GPU), ***Tier 2*** (***Pinned Host RAM*** travada em página conectada via ***PCIe***) e ***Tier 3*** (armazenamento *flash* ***NVMe SSD***).
* ***Prefill*, *Decode*, *TTFT*, *ITL*, *QPS* e *SLA*:** ***Prefill*** processa *prompts* de entrada; ***Decode*** gera *tokens* de saída um a um. ***TTFT*** é o *time-to-first-token*; ***ITL*** é a *inter-token latency*; ***QPS*** é *queries* por segundo; e ***SLA* (*Service Level Agreement*)** é a meta de latência prometida aos usuários.
* ***Async DMA* (`d2h_stream`, `h2d_stream`), `cudaEvent_t`, `io_uring` e `cuFile`:** Transferências de hardware em segundo plano movendo blocos entre *VRAM* e RAM (**D2H** = despejo *Device-to-Host*; **H2D** = *prefetch Host-to-Device*) ou entre RAM/GPU e *NVMe* (**`io_uring`**, **`cuFile`**). Um **`cudaEvent_t` (`dma_fence`)** é um marcador de conclusão na GPU verificado via `cudaEventQuery(...) == cudaSuccess` para confirmar que uma transferência terminou.
* ***Chained-Hash APC*, *RadixTree* e Invariante *Leaf-First*:** Índices de *prefix caching* em que blocos posteriores dependem de blocos anteriores. Sob a **invariante *leaf-first***, blocos mais profundos (fim de sequência) precisam sofrer *eviction* antes de blocos anteriores (raiz compartilhada) para que prefixos pais nunca fiquem órfãos.
* ***Reference-Counted Pinning* (`ref_count`, `dma_pin`) e Preempção de Sequência:** Cada bloco físico rastreia um **`ref_count`** (número de requisições ativas mais transferências *DMA* ativas usando-o). Qualquer bloco com `ref_count > 0` está **fixado (*pinned*)** e não pode sofrer *eviction*. Se 100% da *VRAM* estiver fixada por requisições em execução (`free_blocks == 0`), o escalonador precisa realizar **preempção de sequência** — pausando e fazendo *swap*/recomputação de uma requisição em execução de menor prioridade para liberar seus blocos.
* **`dirty_in_vram` e *Clean-First Eviction*:** `dirty_in_vram` é uma *flag* booleana indicando que um bloco da *VRAM* ainda não teve cópia de respaldo na RAM do *Tier 2* ou no *NVMe* do *Tier 3*. ***Clean-first eviction*** prefere descartar blocos em que `dirty_in_vram == false` porque podem ser liberados imediatamente com zero tráfego de escrita no *PCIe*.
* ***LRU*, *LFU*, *W-TinyLFU* e *Scan Resistance*:** ***LRU* (*Least Recently Used*)** aplica *eviction* no bloco não acessado há mais tempo (rápido $O(1)$ via lista duplamente ligada + mapa *hash*, mas falha em ***scan resistance*** quando um grande *prompt* de uso único expulsa *prompts* compartilhados quentes). ***LFU* (*Least Frequently Used*)** aplica *eviction* no bloco menos acessado; ***W-TinyLFU* (*Windowed TinyLFU*)** usa contagens de frequência com decaimento para que picos antigos de popularidade desapareçam com o tempo.
* ***GDSF*, *HiCache*, *LMCache*, *MoE* e *Session TTL Lease*:** ***GDSF* (*Greedy-Dual-Size-Frequency*)**, **SGLang *HiCache*** e ***LMCache*** são políticas sensíveis a custo que ponderam frequência de acerto, tamanho em *bytes* e custo de recomputação (especialmente alto para modelos densos grandes ou ***MoE*, *Mixture-of-Experts***). Um ***Session TTL (Time-To-Live) lease*** protege os blocos de um usuário ativo através de **intervalos inter-turnos bimodais** (pausas curtas de ferramentas vs. pausas mais longas de leitura humana).
* **Controle de Admissão, *Ghost Cache*, *Write Amplification*, *DWPD* e *IOPS*:** **Controle de admissão** decide se um bloco recém-criado deve sequer entrar em *cache* nas camadas inferiores, prevenindo ***NVMe write amplification*** (escritas excessivas em *flash* que desgastam a durabilidade do SSD, medida em ***DWPD*, *Drive Writes Per Day***) e ***IOPS*** (*input/output operations per second*) desperdiçadas. Um ***Ghost Cache*** (ou um ***Bloom filter*** compacto) armazena apenas minúsculos *hashes* de 64 bits de blocos vistos recentemente, de modo que um prefixo só é gravado no *NVMe* em sua segunda aparição (***Write-on-Second-Hit***).
* ***Cache Thrashing*, *Working Set* ($W_{\text{active}}$) e Histerese por *Watermark*:** ***Cache thrashing*** ocorre quando os dados ativos (***working set* $W_{\text{active}}$**) excedem a capacidade da camada, fazendo os blocos ficarem em *ping-pong* interminável entre camadas. **Histerese de *high/low watermark*** inicia o despejo em segundo plano em um limiar alto (ex.: 90% cheio) e para em um limiar mais baixo (ex.: 80% cheio) para agrupar transferências em lote e deixar folga para rajadas.
* **Antioscilação (`pin_boost`), *Backpressure* ($B_{\max}$) e *Consistent Hashing*:** **Antioscilação** detecta blocos recarregados dentro de uma janela de *cooldown* $\Delta t_{\text{osc}}$ e eleva sua prioridade (`pin_boost`) ou aplica ***scheduler backpressure*** (reduzindo o *batch size* máximo concorrente $B_{\max}$). ***Consistent hashing*** roteia turnos repetidos de uma sessão para a mesma réplica de GPU (***sticky sessions***) para que seu prefixo em *cache* permaneça quente.

---

## 1. Por que a Substituição Ingênua de *Cache* Falha no *Serving* Hierárquico de LLMs

Em *caching* tradicional de CPU/web (ex.: Redis, Linux Page Cache), todo *cache miss* incorre em uma penalidade relativamente uniforme, objetos são independentes e objetos são imutáveis após inseridos. **O gerenciamento de *KV cache* viola todas as três suposições**:

1. **Mutabilidade *In-Flight* e *Pinning*:** Blocos pertencentes a requisições atualmente em execução ou a transferências *DMA* assíncronas ativas (`d2h_stream` / `h2d_stream`) **não podem** sofrer *eviction*, independentemente da idade.
2. **Dependências Estruturais de Prefixo:** No *APC* com *hash* encadeado ou em *RadixTrees*, fazer *eviction* de um bloco inicial (`[0..15]`) torna cada bloco descendente (`[16..16000]`) matematicamente inalcançável ou órfão, a menos que invariantes *leaf-first* sejam mantidas.
3. **Custo Heterogêneo de *Miss*:** Recomputar um prefixo profundo de $32\text{K}$ *tokens* custa $\sim 3\text{–}6\text{ s}$ de computação dos *Tensor Cores*, enquanto recomputar um sufixo de $64$ *tokens* custa $<2\text{ ms}$. Da mesma forma, recarregar um bloco da *Pinned RAM* leva $\sim 3\ \mu\text{s/token}$ vs. recomputar a $\sim 120\ \mu\text{s/token}$.
4. ***Thrashing* Severo e Desgaste de SSD:** Sob carga *multi-tenant* superassinada (*oversubscribed*), o *LRU* ingênuo promove todo *prompt* de uso único para todas as camadas, expulsando *system prompts* compartilhados quentes e queimando a durabilidade de escrita do *NVMe*.

---

## 2. *Pinning* por Contagem de Referências de Blocos *In-Flight*

Cada descritor de bloco *KV* físico (`BlockMeta`) mantém um contador explícito de referências (`ref_count`) e *flags* de estado antes que possa sequer ser elegível para *eviction* ou migração entre camadas:

```text
struct BlockMeta {
    uint32_t phys_id;
    uint64_t prefix_hash;
    uint32_t ref_count;       // Sequências ativas + operações DMA ativas fixando este bloco
    uint32_t prefix_depth;    // Deslocamento de token / índice de bloco na sequência (proxy de custo)
    uint64_t last_access_ns;  // Timestamp monotônico do último acerto/criação
    uint32_t hit_frequency;   // Contagem de acessos com decaimento (para LFU / TinyLFU)
    Tier     tier;            // VRAM | PINNED_RAM | NVME | FREED
    bool     dirty_in_vram;   // True se ainda não tiver cópia na RAM/NVMe
    cudaEvent_t dma_fence;    // Não-nulo enquanto cópia assíncrona H2D/D2H está em andamento
};
```

### Invariantes de *Pinning*

Pense em `ref_count` como o contador interno de referências de objeto do Python: enquanto pelo menos uma requisição ativa ou cópia *DMA* em segundo plano mantiver uma referência para um bloco *KV* físico, o gerenciador de memória está proibido de recuperar ou sobrescrever aquela fatia de memória da GPU.

* ***Pin* de Execução de Sequência (`ref_count >= 1`):**
  Quando uma requisição casa 500 blocos de prefixo em *cache* e aloca 10 novos blocos, todos os 510 blocos têm `ref_count += 1`. Mesmo que uma sequência leve 15 segundos para transmitir 500 *tokens* de saída, seus blocos ficam **estritamente fixados (*pinned*)** (`ref_count > 0`) e excluídos da fila de *eviction*.
* ***Pin* de *DMA* Assíncrono (`dma_fence` / `dma_pin`):**
  Enquanto `d2h_stream` está copiando um bloco da *VRAM* para a *Pinned RAM* — ou enquanto `h2d_stream` está fazendo *prefetch* para um *slot* da *VRAM* — o `ref_count` do bloco permanece $\ge 1$ (ou `dma_in_flight = true`). Somente após `cudaEventQuery(dma_fence) == cudaSuccess` confirmar que a cópia de hardware terminou é que o gerenciador em segundo plano decrementa o *pin* e transiciona o bloco para `Evictable` (ou `Offloaded`).
* **Exceção de Preempção:**
  Se a *VRAM* ficar 100% fixada por sequências ativas em execução (ex.: todas as requisições ativas cresceram via *decode* e atingiram `free_blocks == 0`), **a *eviction* não consegue liberar nenhum bloco com `ref_count == 0`**. O escalonador precisa disparar **preempção de sequência** (pausando e fazendo *swap out* ou descartando-para-recomputar a requisição *running* de menor prioridade, liberando seu `ref_count` e devolvendo seus blocos ao *pool* livre).

---

## 3. Máquina de Estados do Ciclo de Vida do Bloco

Um bloco *KV* físico transiciona por estados bem definidos governados por `ref_count`, residência em *cache* e cercas de conclusão de *DMA*:

```mermaid
stateDiagram-v2
    [*] --> Freed: Pool Inicializado

    Freed --> Active: Alocar para Prefill / Decode (ref_count = 1)
    Active --> Active: Acerto Compartilhado por Req Concorrente (ref_count += 1)
    Active --> Cached: Última Req Ativa Conclui ou Libera (ref_count == 0)

    Cached --> Active: Cache Hit em Nova Req (ref_count += 1)
    Cached --> Evictable: Rebaixamento Disparado (VRAM Watermark Excedida)

    Evictable --> Active: Acerto Tardio Antes de Recuperação (Resgatado, ref_count = 1)
    Evictable --> Offloading: Spill Selecionado (Fixa Cerca DMA, Lança D2H / io_uring)
    Evictable --> Freed: Descartar Sem Spill (Baixo Valor / Já Salvo no Tier 2 ou 3)

    Offloading --> Offloaded: cudaEvent / io_uring Concluído (Reside na RAM ou NVMe)
    Offloaded --> Prefetching: Acerto no Tier 2 ou Tier 3 (Aloca VRAM, Lança H2D / cuFile)
    Prefetching --> Active: Cerca de Prefetch Concluída (Residente na VRAM, ref_count = 1)
    Offloaded --> Freed: Evicted da Camada Mais Baixa (TTL Expirado ou Camada Cheia)
```

---

## 4. Políticas de *Eviction*: Do *LRU*/*LFU* Clássico às Políticas Sensíveis a Custo

Quando a contagem de blocos livres de uma camada cai abaixo de seu limiar de *low-watermark*, o motor de *eviction* seleciona blocos vítimas do *pool* `ref_count == 0` (impondo **ordenação *leaf-first*** em árvores/cadeias de prefixos para que blocos pais sobrevivam a seus filhos).

### 4.1 *Least Recently Used* (*LRU*)
* **Regra:** Aplica *eviction* no bloco folha não fixado com o menor `last_access_ns`.
* **Ponto Forte:** $O(1)$ usando uma lista duplamente ligada + mapa *hash*; adapta-se naturalmente a mudanças de recência em conversas *multi-turn*.
* **Ponto Fraco:** Completamente cego à frequência e ao custo de recomputação. Um único *job* de sumarização em *batch* de uso único de $64\text{K}$ *tokens* passa $4{,}000$ blocos pela *VRAM* e **expulsa um *system prompt* de $4\text{K}$ usado por 500 *QPS* de tráfego interativo** ("falha de *scan resistance*").

### 4.2 *Least Frequently Used* (*LFU*) e *Windowed TinyLFU* (*W-TinyLFU*)
* **Regra:** Aplica *eviction* nos blocos com a menor frequência de acesso `hit_frequency` (com decaimento exponencial ou divisão por 2 periódica para que picos antigos obsoletos não fiquem presos para sempre).
* **Ponto Forte:** Imune a varreduras (*scans*) de *prompts* longos de uso único; mantém *system prompts* compartilhados e documentos *RAG* populares na *VRAM* do *Tier 1*.
* **Ponto Fraco:** Lento para reagir quando uma carga quente muda, e o *LFU* puro ignora *quão caro* é regenerar um bloco.

### 4.3 *Eviction* Sensível a Prioridade / Custo (*GDSF* / Pontuação Sensível a Profundidade e Camada)

*Caches* modernos de *serving* de LLMs (inspirados por ***Greedy-Dual-Size-Frequency***, **SGLang *HiCache*** e ***LMCache***) pontuam cada bloco candidato à vítima $b$ pela sua **utilidade líquida esperada por *byte*** — equilibrando probabilidade de acerto, economia de recomputação/recarregamento e vitalidade da sessão:

$$\text{Score}(b) = \text{TierPriority}(b) \times \frac{f_{\text{decay}}(b) \cdot \big(C_{\text{recompute}}(b) - C_{\text{reload}}(b)\big)}{\text{Size}(b)} + \alpha \cdot \text{SessionTTL}(b)$$

Principais fatores específicos de domínio dentro de $\text{Score}(b)$:

1. **Profundidade de Prefixo e Penalidade *Leaf-First*:**
   Em *Transformers* causais, o bloco de prefixo $0$ tem **maior valor de *fan-out*** do que o bloco $500$ (milhares de ramos compartilham `[0..15]`, enquanto `[8000..8015]` pode pertencer a um único ramo). Ainda mais praticamente, se o bloco $i$ estiver faltando, os blocos $> i$ não podem ser usados como prefixo! Assim, a *eviction* **estritamente remove blocos folha mais profundos primeiro**, mantendo naturalmente quentes as raízes rasas compartilhadas.
2. **Custo de Recomputação vs. Latência de Recarregamento:**
   * Um bloco pertencente a um modelo *MoE*/denso grande pesado em computação ($C_{\text{recompute}}$ alto) ou já respaldado na *Pinned RAM* ($C_{\text{reload}}$ minúsculo, já com `dirty_in_vram == false`) tem menor perda marginal se sofrer *eviction* da *VRAM* para a RAM, em comparação a um descarte limpo onde não existe cópia em RAM/*NVMe*.
   * ***Clean-First Eviction*:** Prefira aplicar *eviction* em blocos da *VRAM* que **já possuem uma cópia idêntica na RAM do *Tier 2*** (`dirty_in_vram == false`), porque liberá-los requer **0 largura de banda de escrita no *PCIe***!
3. ***Session TTL* / *Multi-Turn Lease* Ativo:**
   Usuários de chat/agentes interativos exibem **intervalos inter-turnos bimodais** (tempo de leitura humana de $5\text{–}60\text{ s}$, ou tempo de execução de ferramenta de $0.5\text{–}10\text{ s}$). Atribuir um ***Session TTL lease*** explícito (ou camada de *SLA* de *tenant*: ex.: `realtime-agent` vs. `batch-eval`) protege o estado de conversa recente de um usuário ativo na RAM do *Tier 2* enquanto rebaixa agressivamente sessões expiradas ou apenas de *batch* para o *Tier 3* / *Freed*.

---

## 5. Políticas de Admissão: Barrando a Poluição no Portão

A *eviction* decide *o que sai*; o **controle de admissão** decide *se um bloco recém-computado merece sequer entrar em uma camada*. Um "escrever-tudo-em-todas-as-camadas" incondicional causa **saturação do *PCIe* e *NVMe write amplification***.

1. **Admissão em Dois Acertos / Probatória (*Bloom Filter* / *Ghost Cache*):**
   * **Não** despeje blocos de turno único recém-computados para o *NVMe* (ou mesmo para a RAM do *Tier 2*) na primeira aparição.
   * Mantenha um minúsculo ***Ghost Cache*** em memória (essencialmente um `dict` leve do Python ou *ring buffer* armazenando apenas o `prefix_hash` de 64 bits + *timestamp* — apenas $\sim 8\text{ B}$ por bloco em vez de $32\text{ KiB}$–$2.5\text{ MiB}$ de tensores *KV* reais, uma pegada de metadados $4{,}000\times$–$300{,}000\times$ menor!).
   * Somente quando um *hash* de prefixo é visto uma **segunda vez** (um "*ghost hit*", provando reuso!) ele é admitido na camada persistente de *NVMe SSD* (***Write-on-Second-Hit***). Isso corta o tráfego de escrita no *NVMe* em **$50\%\text{–}80\%$**, preservando a durabilidade do SSD (*DWPD*) e a largura de banda *PCIe* para *prefetches* quentes.
2. **Filtragem de Cauda de *Decode*:**
   * Durante o *decode*, *tokens* de saída gerados raramente são compartilhados entre usuários diferentes, a menos que seja uma sessão *multi-turn* continuando exatamente a transcrição. Completações em *batch*/sem estado (`n_turns == 1`, `stream_complete`) podem marcar blocos de saída gerados como **não armazenáveis em *cache* (`no_admit`)** ou pular a persistência no *Tier 3*, a menos que um `session_id` *multi-turn* seja declarado.
3. **Comprimento Mínimo de Prefixo / Portão de Razão Computacional:**
   * Evite fazer *offloading* de caudas minúsculas de $16$ *tokens* para o *NVMe*, onde *IOPS* aleatório de SSD + *overhead* de metadados excedem o custo de $<1\text{ ms}$ de recomputar $16$ *tokens*. Faça *offloading* apenas de *chunks* contíguos $\ge N_{\min}$ (ex.: $\ge 256$ *tokens* / $\ge 4\text{ MB}$).

---

## 6. Prevenindo *Cache Thrashing* Entre Camadas de Memória

***Cache thrashing*** ocorre quando o *working set* ativo $W_{\text{active}}$ excede a capacidade de uma camada $C_{\text{tier}}$, fazendo com que blocos fiquem continuamente em *ping-pong* (`VRAM → RAM → VRAM` ou `RAM → NVMe → RAM`), de modo que o sistema gasta mais largura de banda *PCIe*/E/S movendo blocos do que fazendo inferência útil.

### Quatro Defesas de Engenharia Contra *Thrashing* Multi-Camada

1. **Histerese de *High/Low Watermark*:**
   Nunca execute *eviction* sincronamente um bloco por vez a $100\%$ de utilização. Configure dois limiares por camada — por exemplo:
   * `VRAM_HIGH_WATERMARK = 90%` (*spill* assíncrono em segundo plano começa a rebaixar os blocos não fixados mais frios)
   * `VRAM_LOW_WATERMARK = 80%` (*spill* em segundo plano para, deixando um *buffer* de $10\%$ de folga para *prefills* em rajada entrantes).
   A histerese agrupa despejos *DMA* em grandes varreduras contíguas e absorve picos súbitos de alocação sem bloquear o escalonador.
2. ***Offloading* com Orçamento de Largura de Banda (*Throttling* de Admissão no *PCIe*):**
   Limite o *throughput* de *spill D2H* em segundo plano (ex.: $\le 30\%$ da largura de banda *PCIe* disponível) e dê **prioridade estrita ao *Prefetch H2D*** sobre o *Spill D2H*. Se o *PCIe* estiver saturado por *prefetches*, descarte de forma limpa os blocos da *VRAM* não fixados de menor valor (`Evictable -> Freed`) em vez de enfileirar um *backlog* ilimitado de *spills D2H* que rouba largura de banda *PCIe* das requisições ativas!
3. **Detecção de *Thrash* via Recarregamento Antes do *Cooldown* (Antioscilação):**
   Se um bloco for rebaixado da *VRAM* para a RAM e então sofrer *prefetch* imediatamente de volta para a *VRAM* dentro de uma janela curta de *cooldown* $\Delta t_{\text{osc}}$ (ex.: $< 500\text{ ms}$), marque-o como ***thrashing-hot*** (`pin_boost`) e pause o *offloading* de sua coorte, OU encolha a concorrência admitida de *batch* ($B_{\max}$) via *backpressure* do escalonador para que o *working set* ativo caiba dentro da *VRAM* do *Tier 1*.
4. **Roteamento de Requisições *Cache-Aware* / *Sticky Sessions*:**
   Entre múltiplas réplicas de GPU, *consistent hashing* sobre `(prefix_hash[:k], session_id)` roteia o turno $t+1$ de volta para o **mesmo nó de GPU** cujo *Tier 1*/*Tier 2* já mantém o prefixo — evitando que $N$ réplicas dupliquem e entrem em *thrashing* no mesmo $W_{\text{active}}$ independentemente.

---

## 7. Carga *Multi-Tenant* Superassinada: *Thrashing* vs. Gerenciamento Sensível a Prioridade

Considere uma GPU superassinada ($30\text{ GB}$ de *VRAM* *KV*) servindo duas cargas de trabalho concorrentes:
* ***Tenant* A (Coorte de Agente Interativo):** $10\text{ GB}$ de prefixo compartilhado de sistema/ferramentas + sessões *multi-turn* ativas (`alta frequência`, `SLA estrito de ITL/TTFT`).
* ***Tenant* B (Sumarizador em *Batch* de Uso Único):** Transmite documentos únicos de $25\text{ GB}$ uma vez (`reuso zero`, `baixa prioridade`).

```mermaid
sequenceDiagram
    participant TenantA as "Tenant A (Prefixo Quente de Agente, 10 GB)"
    participant TenantB as "Tenant B (Batch Uso Único 25 GB)"
    participant Naive as "LRU Ingênuo + Spill Incondicional"
    participant Smart as "Admissão por Prioridade + Ghost Cache + Histerese"

    Note over TenantA,Naive: Cenário 1: Cache Thrashing (LRU Ingênuo)
    TenantA->>Naive: Requisição A1 (Acerta prefixo quente de 10 GB na VRAM)
    TenantB->>Naive: Transmite doc único de 25 GB (Excede 30 GB VRAM)
    Naive->>Naive: Evict no prefixo quente de 10 GB do Tenant A -> Spill para RAM/NVMe!
    TenantA->>Naive: Requisição A2 chega -> MISS na VRAM!
    Naive->>Naive: Recarrega 10 GB sobre PCIe (fazendo eviction no Tenant B no meio do stream!)
    Note over Naive: Ping-pong satura PCIe & gera picos de TTFT/ITL para todos!

    Note over TenantA,Smart: Cenário 2: Admissão Sensível a Prioridade & Anti-Thrashing
    TenantA->>Smart: Requisição A1 (prefixo 10 GB: alta frequência -> Pinned/Score Alto na VRAM)
    TenantB->>Smart: Transmite doc único de 25 GB
    Smart->>Smart: Verificação Ghost Cache: prefixo Tenant B visto 1ª vez -> Ignora Tier 3 NVMe!
    Smart->>Smart: Eviction por watermark mantém blocos de score alto do Tenant A na VRAM
    Smart->>Smart: Evict em chunks não fixados mais antigos do Tenant B conforme janela deslizante avança
    TenantA->>Smart: Requisição A2 chega -> 100% VRAM HIT (0 tráfego PCIe, TTFT ~40ms)
```

---

## Navegação

* [← Anterior: Hierarquia de *Offloading*](./04-offloading-hierarchy.md)
* [Visão Geral do Estágio 5](./README.md)
* [Índice Principal da Documentação](../../README.md) · [Syllabus Completo](../../syllabus.md)
