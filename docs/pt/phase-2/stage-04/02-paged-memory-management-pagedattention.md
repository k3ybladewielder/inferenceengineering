# 02 — Gerenciamento Paginado de Memória e *PagedAttention*

[Anterior: 01 — Escalonamento Dinâmico e *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md) | [Visão Geral do Estágio 4](./README.md) | [Próximo: 03 — Arquiteturas de *Engines*](./03-engine-architectures.md)

---

O *continuous batching* mantém a computação da GPU ocupada, mas armazenar o histórico de atenção de cada requisição em um único *buffer* contíguo desperdiça a maior parte da memória da GPU. Este módulo explica como os *serving engines* pegam emprestada a paginação de memória virtual dos sistemas operacionais para eliminar a fragmentação de memória e compartilhar prefixos de *prompt* com zero cópia.

## Conceitos e Terminologia

Todos os conceitos de hardware, sistema operacional e *kernel* de GPU usados neste módulo são definidos abaixo em ordem de dependência:

* ***Continuous Batching* e *KV Cache*:** ***Continuous batching*** escalona requisições a cada passo individual de geração de *token*. O ***KV Cache*** armazena os vetores intermediários de *Key* e *Value* computados pelas camadas de Atenção para todos os *tokens* anteriores de uma sequência.
* ***HBM* / *VRAM* e *OOM*:** ***HBM*** (*High Bandwidth Memory*, também chamada de ***VRAM***) é a memória rápida no pacote da GPU que armazena pesos e *KV caches*. ***OOM*** (*Out-of-Memory*) é uma falha fatal quando uma alocação excede a *VRAM* disponível.
* ***Contiguous Buffer*, `cudaMalloc` e *Caching Allocator*:** Um ***contiguous buffer*** é um intervalo ininterrupto e adjacente de endereços de memória. **`cudaMalloc`** é o alocador de memória de GPU de baixo nível do CUDA, e o ***caching allocator*** do PyTorch gerencia um *pool* de alocações contíguas na GPU.
* **`max_model_len`, `max_tokens` e `<EOS>`:** **`max_model_len`** é o comprimento máximo de contexto suportado pelo modelo; **`max_tokens`** é o limite de saída de uma requisição; **`<EOS>`** (*End-of-Sequence*) é o *token* de parada que encerra a geração.
* ***Reservation Waste*, *Internal Fragmentation* e *External Fragmentation*:** ***Reservation waste*** é pré-alocar `max_model_len` *slots* para uma requisição que termina cedo. ***Internal fragmentation*** é o espaço não utilizado preso *dentro* de um bloco alocado. ***External fragmentation*** ocorre quando a memória livre se divide em lacunas não adjacentes entre alocações ativas, fazendo com que novas requisições grandes falhem mesmo quando a memória livre total é suficiente.
* **Paginação de Memória Virtual de SO (*Virtual Address Space*, *Page*, *Frame*, *Page Table*, *Page Fault*):** Sistemas operacionais dão a cada processo um ***virtual address space*** contíguo dividido em ***virtual pages*** de tamanho fixo (por exemplo, 4 KB), mapeadas por uma ***page table*** (`VPN -> PFN`) para ***physical page frames*** não adjacentes na ***DRAM*** da CPU (memória principal). Um ***page fault* / *lazy allocation*** atribui um *frame* físico apenas quando o programa escreve pela primeira vez em uma página virtual.
* ***PagedAttention* (*Logical KV Block*, *Physical KV Block*, *Block Table*):** ***PagedAttention*** aplica paginação de SO aos *KV caches*: os *tokens* de uma sequência são divididos em ***logical KV blocks*** de tamanho fixo ($B$ *tokens* cada) e mapeados por uma ***block table*** por requisição para ***physical KV blocks*** não adjacentes em um *slab* pré-alocado na *HBM*.
* **Parâmetros do Modelo e *Dtype* (`n_layers`, `n_kv_heads`, `d_head`, *GQA*, *FP16*/*BF16*/*FP8*/*INT8*):** Profundidade do *Transformer* (**`n_layers`**), contagem de cabeças *Key*/*Value* (**`n_kv_heads`**, reduzida via ***GQA*** / *Grouped-Query Attention*), tamanho do vetor por cabeça (**`d_head`**) e formatos numéricos (***FP16*/*BF16*** = 2 bytes; ***FP8*/*INT8*** = 1 byte).
* **Hierarquia de Execução da GPU (*CUDA Kernel*, *SM*, *Thread Block*, *Warp*, *Registers*, *Shared Memory*, *Global*/*L2*):** Um ***CUDA kernel*** é uma função paralela de GPU. Um ***SM*** (*Streaming Multiprocessor*) é um agrupamento independente de núcleos da GPU (por exemplo, 132 *SMs* na H100). Um ***thread block*** roda em um *SM*, compartilhando ***Shared Memory (`__shared__`)*** rápida no *chip* e ***registers*** privados, enquanto ***warps*** (32 *threads* em passo síncrono) leem da ***Global Memory* (*HBM*)** através da ***L2 cache***.
* ***Coalesced Loads* (`LDG.E.128`, `int4`/`uint4`) e *Tensor Core MMA Tiles* (`NHD`/`HND`):** ***Coalesced loads*** fundem leituras de *threads* adjacentes de um *warp* em rajadas largas de 128 bits (16 bytes) da *HBM* (`LDG.E.128`). **`NHD`/`HND`** são ordenações de dimensões do tensor (`[num_blocks, block_size, heads, dim]` vs. `[..., heads, block_size, dim]`) alinhadas aos blocos de hardware (*tiles*) de ***Tensor Core MMA*** (*Matrix Multiply-Accumulate*).
* ***Parallel Sampling* (`n > 1`), *Beam Search* (`beam_width > 1`), *Reference Counting* e *Copy-on-Write* (*CoW*):** ***Parallel sampling*** gera $n$ completações independentes a partir de um *prompt*; ***beam search*** acompanha os top-$k$ caminhos candidatos. ***Reference counting* (`ref_count`)** rastreia quantas sequências compartilham um bloco físico; ***Copy-on-Write* (`fork()`, *CoW*)** compartilha blocos somente leitura (`ref_count > 1`) com zero cópia até que uma sequência escreva em um deles, copiando apenas aquele bloco sob demanda.
* ***Online Softmax*, *Split-KV* (*PagedAttention v2*), `reshape_and_cache`, `slot_mapping` e *32-bit Overflow*:** ***Online Softmax*** calcula probabilidades exatas de atenção incrementalmente em registradores (`max_logit`, `exp_sum`) sem armazenar a matriz de pontuações $O(L)$. ***Split-KV*** divide contextos longos entre múltiplos *thread blocks* e combina saídas parciais via reescalonamento *log-sum-exp*. **`reshape_and_cache`** grava novos vetores *K*/*V* na *HBM* usando **`slot_mapping`**. ***32-bit index overflow*** é o estouro de inteiro quando deslocamentos de bytes/elementos excedem $2^{31}$ em GPUs de grande *VRAM*.

---

## 1. O Problema da Fragmentação do *KV Cache* Contíguo

O *continuous batching* elimina bolhas de computação, mas sem gerenciamento virtualizado de memória ele bate imediatamente em uma **parede de capacidade de *VRAM***.

Em *serving engines* anteriores ao *PagedAttention* (por exemplo, FasterTransformer, Orca, versões iniciais do HuggingFace TGI), os tensores de *Key* e *Value* de cada sequência eram armazenados como um **único *buffer* contíguo** na *HBM* da GPU:

```text
Key Cache Tensor:   [batch_slot, num_kv_heads, max_model_len, head_dim]
Value Cache Tensor: [batch_slot, num_kv_heads, max_model_len, head_dim]
```

Como alocadores de GPU (`cudaMalloc` / *caching allocator* do PyTorch) exigem intervalos de endereços virtuais/físicos contíguos para indexação de tensores com *stride* fixo — assim como `torch.empty((B, n_kv_heads, max_model_len, head_dim))` assume que cada elemento fica em `base + b * stride_b + h * stride_h + t * stride_t` — não é possível crescer dinamicamente o *buffer* de uma sequência no lugar sem pré-alocar `max_model_len` ou alocar um tensor maior e copiar todo o histórico (`torch.cat`). Como o comprimento real de saída $L_{\text{out}}$ de uma sequência é desconhecido no momento da admissão, *engines* contíguos sofrem de **três formas distintas de desperdício de memória**:

1. ***Reservation Waste* (Superalocação de *Slots* Futuros):** O alocador precisa pré-reservar `max_model_len` (por exemplo, $4{,}096$ ou $32{,}768$ *tokens*) para cada requisição ativa, mesmo que a requisição termine de fato após $120$ *tokens*. Para uma sequência de 120 *tokens* em um *buffer* de 4.096 *slots*, **97,1% da *VRAM* reservada fica vazia**.
2. ***Internal Fragmentation*:** Mesmo que uma requisição especifique um limite `max_tokens` mais apertado (digamos 512), quaisquer *slots* não utilizados entre a posição real de `<EOS>` e `max_tokens` permanecem presos dentro da alocação contígua daquela sequência até sua conclusão.
3. ***External Fragmentation*:** Conforme requisições de diferentes tamanhos de `max_tokens` entram e saem continuamente, a *VRAM* livre se divide em lacunas não contíguas (`[free 256] [used 1024] [free 512] [used 512]`). Mesmo que $768$ *slots* de *tokens* estejam livres no agregado, uma nova requisição pedindo um *buffer* contíguo de $600$ *tokens* falha com *Out-of-Memory* (`OOM`) ou dispara cópias custosas de desfragmentação.

Medições empíricas do artigo do vLLM (Kwon et al., SOSP 2023) mostraram que, em sistemas contíguos, **apenas 20,4% a 38,2% da memória alocada de *KV Cache* realmente continha *tokens* ativos** — o que significa que $60\%\text{–}80\%$ da cara *HBM* era desperdiçada, limitando diretamente o *batch size* máximo $B_{\max}$ e o *throughput* de *decode*.

---

## 2. *PagedAttention*: Memória Virtual para *KV Caches*

O ***PagedAttention*** adapta o mecanismo clássico de **paginação de memória virtual** dos sistemas operacionais para *KV caches* de *Transformers*.

### 2.1 Mapeamento Memória Virtual de SO $\leftrightarrow$ *PagedAttention*

| Conceito de Memória Virtual de SO | Equivalente no *PagedAttention* |
| :--- | :--- |
| ***Process Virtual Address Space*** | Sequência lógica de *tokens* de uma requisição ($0, 1, \dots, L-1$) |
| ***Virtual Page*** (ex.: 4 KB) | ***Logical KV Block*** armazenando um número fixo de $B$ *tokens* (ex.: $B = 16$ ou $32$) |
| ***Physical Page Frame*** na *DRAM* | ***Physical KV Block*** pré-alocado em um *slab* contíguo na *HBM* da GPU |
| ***Page Table*** (`VPN -> PFN`) | ***Block Table*** (`block_table[seq_id][logical_idx] -> physical_block_id`) |
| ***Page Fault* / *Lazy Allocation*** | Alocação de bloco físico sob demanda quando `seq_len % B == 0` |
| ***Copy-on-Write* (`fork()`)** | Blocos *KV* compartilhados por contagem de referências para *sampling* `n > 1`, *beam search* e prefixos compartilhados |

### 2.2 *Layout* do *Slab* Físico Pré-Alocado de *KV*

Na inicialização do *engine* (após carregar os pesos do modelo e executar um *forward pass* fictício de pior caso para medir o pico temporário de memória de ativação exigido pelas camadas intermediárias), o *engine* aloca a *HBM* restante da GPU (por exemplo, `gpu_memory_utilization = 0.90`) como **um *pool* gigante pré-alocado de *KV*** dividido em $N_{\text{blocks}}$ blocos físicos idênticos de tamanho fixo:

$$\text{Bytes por Bloco Físico} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times B \times d_{\text{head}} \times \text{sizeof(dtype)}$$

#### Exemplo Resolvido de Dimensionamento de Memória (Llama-3-8B, *BF16*, H100 80 GB)
* Parâmetros: $n_{\text{layers}} = 32$, $n_{\text{kv\_heads}} = 8$ (*GQA*), $d_{\text{head}} = 128$, $\text{dtype} = \text{BF16}$ ($2\text{ bytes}$), $B = 16\text{ tokens/bloco}$.
* Bytes de *KV* por *token* $= 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = 128\text{ KB/token}$.
* Bytes de *KV* por bloco ($B=16$) $= 16 \times 128\text{ KB} = 2\text{ MB/bloco}$.
* Se $16\text{ GB}$ guardam pesos + ativações e $56\text{ GB}$ são dedicados ao *pool* de *KV*:
  $$N_{\text{blocks}} = \frac{56\text{ GB}}{2\text{ MB/bloco}} = 28{,}672\text{ blocos físicos} \implies 458{,}752\text{ tokens em cache no total.}$$

Dentro da *HBM*, os *caches* de *Key* e *Value* são tipicamente organizados para **leituras CUDA coalescidas de 128 bits** (`LDG.E.128`, 16 bytes por *thread*). Um *warp* da GPU (32 *threads* executando em passo síncrono) atinge o pico de largura de banda da *HBM* quando *threads* adjacentes leem endereços adjacentes em uma única rajada larga de 16 bytes (`x = 8` valores *BF16* por *thread*) em vez de pequenas leituras espalhadas:

```text
Key Cache Pool:   [num_layers, num_physical_blocks, num_kv_heads, head_dim // x, block_size, x]
                  onde x = 16 / sizeof(dtype)   (x = 8 para FP16/BF16, x = 16 para FP8/INT8)
Value Cache Pool: [num_layers, num_physical_blocks, num_kv_heads, head_dim, block_size]
```

*(Observação: layouts paginados do FlashAttention / FlashInfer frequentemente usam `[num_physical_blocks, block_size, num_kv_heads, head_dim]` (`NHD` ou `HND`) para que uma única fatia de tensor se alinhe diretamente aos fragmentos de *tile* de *MMA* dos *Tensor Cores*.)*

---

## 3. Eliminação da Fragmentação e *Trade-Offs* do Tamanho de Bloco

### 3.1 Limites Exatos de Fragmentação

Como blocos físicos são alocados **um bloco por vez sob demanda** à medida que a sequência cresce — e blocos físicos de uma mesma sequência lógica **não precisam ser adjacentes na *HBM***:

* ***External Fragmentation* $= 0$:** Qualquer bloco físico livre em qualquer lugar do *pool* pode atender qualquer requisição em qualquer deslocamento de bloco lógico. Uma simples pilha/fila de IDs de blocos livres (`free_blocks: deque[int]`) lida com todas as alocações em tempo $O(1)$ com zero compactação necessária.
* ***Reservation Waste* $= 0$:** Uma sequência de comprimento $L$ retém apenas $\lceil L / B \rceil$ blocos físicos — nunca `max_model_len`.
* ***Internal Fragmentation* $\le B - 1$ *tokens*:** O desperdício fica estritamente confinado aos *slots* finais não preenchidos do **último** bloco lógico:
  $$\text{Slots Desperdiçados} = \left(B - (L \bmod B)\right) \bmod B \in [0, B - 1]$$
  Para uma distribuição uniforme de comprimentos de sequência com $B = 16$, o desperdício interno esperado é $\frac{15}{2} = 7.5\text{ tokens/sequência}$. Em um comprimento médio de contexto $L = 1{,}000$, a fragmentação interna é de apenas $\mathbf{0.75\%}$.

### 3.2 *Trade-Offs* de Engenharia na Escolha do Tamanho de Bloco $B$

| Tamanho de Bloco $B$ | Desperdício Interno (Méd.) | *Lookup* de `block_table` e *Overhead* de *Kernel* | Granularidade de *CoW* / Compartilhamento de Prefixo | Coalescência na *HBM* e Alinhamento a *Tensor Cores* |
| :--- | :--- | :--- | :--- | :--- |
| **$B = 1$** (Nível de *token*, ex.: `TokenToKVPool` do SGLang) | **0 *tokens*** (0%) | Alto: `block_table` tem comprimento $L$; cada *token* exige *lookup* indireto, a menos que agrupado em intervalos | Compartilhamento exato de 1 *token* | Coalescência de rajada ruim entre *tokens*, salvo se reunido em `page_size=1` do FlashInfer ou *slabs* contíguos |
| **$B = 16$** (Padrão do vLLM) | $7.5$ *tokens* | Baixo: `block_table` $16\times$ menor | Pedaços de 16 *tokens* | Bom: 16 *tokens* $\times 128\text{ dims} \times 2\text{B}$ alinha-se de forma limpa às transações de memória em nível de *warp* |
| **$B = 32$ / $64$** | $15.5$ / $31.5$ *tokens* | Muito Baixo | Fronteiras mais grossas de 32/64 *tokens* | Ótimo para tamanhos de *tile* `BlockN = 64` ou `128` do FlashAttention-2/3 (menos indireções na *block-table* dentro do *loop* interno) |

**Regra Prática:** $B = 16$ ou $B = 32$ é o ponto ideal para *kernels* gerais de *PagedAttention*; *kernels* paginados do TensorRT-LLM e do FlashAttention-3 frequentemente favorecem $B = 32$ ou $B = 64$ para casar com as larguras de *tile* de *MMA* dos *Tensor Cores* *Hopper* (`64x128`) e minimizar instruções de perseguição de ponteiros (*pointer-chasing*) por *tile* de atenção.

---

## 4. Contagem de Referências e *Copy-on-Write* (*CoW*)

Muitas cargas de trabalho de LLMs compartilham prefixos idênticos entre múltiplas trajetórias de saída ativas:
1. ***Parallel Sampling* (`n > 1`):** Gerar $n=4$ completações candidatas a partir de um único *prompt* de 2.000 *tokens*.
2. ***Beam Search* (`beam_width > 1`):** Manter os top-$k$ caminhos candidatos que se bifurcam de prefixos comuns e podam ramos perdedores a cada passo.
3. ***System Prompts* Compartilhados / *Templates* *Few-Shot*:** Múltiplas requisições compartilhando um prefixo de instrução de sistema idêntico.

### 4.1 Contagem de Referências de Blocos Físicos

Em vez de chamar `.clone()` no *KV cache* de um *prompt* compartilhado para $n$ amostras paralelas — o que duplicaria imediatamente gigabytes de *HBM* — todas as $n$ sequências apontam exatamente para os mesmos IDs de blocos físicos. Cada bloco físico $P_k$ mantém um contador inteiro de referências `ref_count[P_k]`:
* `ref_count == 0`: O bloco está livre e reside em `free_block_queue`.
* `ref_count == 1`: O bloco pertence exclusivamente a um único *slot* de sequência lógica; **escritas *append* *in-place* são seguras**.
* `ref_count > 1`: O bloco é **compartilhado** entre múltiplas sequências (invariante somente leitura!). Qualquer escrita neste bloco **precisa disparar *Copy-on-Write* (*CoW*)**.

### 4.2 Mecânica Exata de *Fork* e Divergência em *Copy-on-Write* (*CoW*)

Considere um *prompt* de $L = 37$ *tokens* com tamanho de bloco $B = 16$, bifurcado (*forked*) em $n = 2$ sequências de *parallel sampling* (`Seq A` e `Seq B`):

1. ***Prefill* (*Prompt* = 37 *tokens*):**
   * Requer $\lceil 37 / 16 \rceil = 3$ blocos lógicos:
     * Bloco Lógico 0 (*tokens* $0\dots 15$, cheio: 16/16) $\to P_{10}$
     * Bloco Lógico 1 (*tokens* $16\dots 31$, cheio: 16/16) $\to P_{24}$
     * Bloco Lógico 2 (*tokens* $32\dots 36$, parcial: 5/16) $\to P_{7}$
2. ***Fork* (`n = 2`):**
   * `Seq A` e `Seq B` inicializam tabelas de blocos idênticas `[P10, P24, P7]`.
   * As contagens de referência tornam-se: `ref[P10] = 2`, `ref[P24] = 2`, `ref[P7] = 2`.
   * **Zero memória *KV* extra foi copiada durante o *fork*!**
3. **Primeiro Passo de *Decode* (Posição 37 $\to$ Bloco Lógico 2, Deslocamento 5):**
   * **`Seq A` anexa o *token* $y_{A,0}$:** Ele mira o Bloco Lógico 2, atualmente mapeado para $P_7$.
     * Verifica `ref[P7]`: é $2 > 1$ (compartilhado!). Escrever diretamente em $P_7[5]$ corromperia a atenção futura de `Seq B`!
     * ***CoW* Disparado:**
       1. Retira o bloco livre $P_{31}$ (`ref[P31] = 1`).
       2. Emite cópia GPU *device-to-device* dos 5 *tokens* existentes de $P_7[0..4] \to P_{31}[0..4]$ (em *batch* via *kernel* `copy_blocks`).
       3. Decrementa `ref[P7]` ($2 \to 1$).
       4. Atualiza a tabela de blocos de `Seq A`: `block_table[SeqA][2] = P31`.
       5. Grava *K*/*V* de $y_{A,0}$ em $P_{31}[5]$.
   * **`Seq B` anexa o *token* $y_{B,0}$:** Ele mira o Bloco Lógico 2, ainda mapeado para $P_7$.
     * Verifica `ref[P7]`: agora é **$1$** (exclusivo!).
     * **Nenhuma cópia necessária!** `Seq B` escreve $y_{B,0}$ diretamente *in-place* em $P_7[5]$!
4. **Passos de *Decode* Subsequentes (Posições $38\dots 47$):**
   * Tanto `Seq A` (`P31`, `ref=1`) quanto `Seq B` (`P7`, `ref=1`) anexam *in-place* até a posição $48$, quando cada uma aloca seu próprio novo bloco (`P42`, `P45`).
   * Durante toda a geração, `P10` e `P24` (os 32 *tokens* de prefixo) permanecem **compartilhados somente leitura com `ref=2`**, reduzindo a *VRAM* do prefixo *KV* em 50% (ou $\frac{n-1}{n}$ em geral).
5. **Conclusão / Poda de *Beam*:**
   * Quando `Seq A` atinge `<EOS>`, o *engine* decrementa `ref_count` em cada bloco da tabela de blocos de `Seq A`:
     * `ref[P10]: 2 -> 1` (permanece vivo para `Seq B`!)
     * `ref[P24]: 2 -> 1` (permanece vivo para `Seq B`!)
     * `ref[P31]: 1 -> 0` $\implies$ empurrado imediatamente para `free_block_queue`.
     * `ref[P42]: 1 -> 0` $\implies$ empurrado imediatamente para `free_block_queue`.

### 4.3 Diagrama Estrutural de Tabelas de Blocos Lógicos para Físicos e *CoW*

```mermaid
flowchart LR
    subgraph SeqA["Block Table da Sequência A (Amostra 0)"]
        A0["Lógico 0 (tok 0-15)"]
        A1["Lógico 1 (tok 16-31)"]
        A2["Lógico 2 (tok 32-37)"]
    end

    subgraph SeqB["Block Table da Sequência B (Amostra 1)"]
        B0["Lógico 0 (tok 0-15)"]
        B1["Lógico 1 (tok 16-31)"]
        B2["Lógico 2 (tok 32-37)"]
    end

    subgraph Pool["Pool de Blocos KV Físicos (HBM da GPU)"]
        P10["Bloco Físico 10\nref_count = 2 (Prefixo Compartilhado)"]
        P24["Bloco Físico 24\nref_count = 2 (Prefixo Compartilhado)"]
        P7["Bloco Físico 7\nref_count = 1 (Exclusivo Seq B)"]
        P31["Bloco Físico 31\nref_count = 1 (Cópia CoW para Seq A)"]
        PFree["Bloco Físico 99\nref_count = 0 (Pilha Livre)"]
    end

    A0 --> P10
    B0 --> P10
    A1 --> P24
    B1 --> P24
    A2 -->|"CoW Alocado + Copiado tok 32-36"| P31
    B2 -->|"Escrita In-Place tok 37"| P7
```

### 4.4 Diagrama de Sequência do Ciclo de Vida do Bloco (*Prefill*, *Fork* *CoW*, Liberação no *EOS*)

```mermaid
sequenceDiagram
    autonumber
    participant Sched as Escalonador
    participant BM as BlockManager
    participant GPU as Pool KV da GPU

    Note over Sched,GPU: 1. Prefill de Prompt de 37 tokens (Block Size = 16)
    Sched->>BM: allocate_prefill(Prompt, len=37)
    BM->>BM: Retira P10, P24, P7 (ref=1 cada)
    BM-->>Sched: block_table = [P10, P24, P7]
    Sched->>GPU: Executa Prefill & grava KV em P10, P24, P7[0..4]

    Note over Sched,GPU: 2. Fork de n=2 Amostras Paralelas (SeqA, SeqB)
    Sched->>BM: fork(parent, children=[SeqA, SeqB])
    BM->>BM: Copia refs da block_table -> ref[P10]=2, ref[P24]=2, ref[P7]=2
    Note right of BM: Zero bytes de HBM copiados no fork

    Note over Sched,GPU: 3. Passo 1 de Decode (Gravar token 37 no offset 5)
    Sched->>BM: append_slot(SeqA)
    BM->>BM: ref[P7] == 2 (>1) -> Dispara CoW!
    BM->>BM: Retira P31 (ref=1), dec ref[P7] (2->1), mapeia SeqA[2]=P31
    BM->>GPU: copy_blocks(src=P7, dst=P31, len=5)
    Sched->>BM: append_slot(SeqB)
    BM->>BM: ref[P7] == 1 (exclusivo) -> Escrita in-place em P7[5]
    Sched->>GPU: Passo 1 de Decode grava SeqA->P31[5] e SeqB->P7[5]

    Note over Sched,GPU: 4. SeqA Atinge EOS -> Liberar Blocos
    Sched->>BM: free(SeqA)
    BM->>BM: dec ref[P10]=1, dec ref[P24]=1 (mantidos para SeqB)
    BM->>BM: dec ref[P31]=0 -> Devolve P31 para Pilha Livre
```

---

## 5. Mapeamento de Bloco Virtual para Físico Dentro do *Kernel* de Atenção

Como a GPU calcula a atenção sobre blocos físicos não contíguos sem copiá-los para um *buffer* temporário contíguo?

**O *kernel* de atenção executa a tradução de virtual para físico diretamente em registradores.**

### 5.1 Fórmula de Tradução de Endereço dentro do *Kernel* CUDA

Durante o *decode*, cada **Thread Block** CUDA (ou *Warp Group*) computa a saída de atenção para um único par `(seq_idx, query_head_idx)` (ou um grupo *GQA* compartilhando `kv_head_idx = query_head_idx / group_size`).

Dados:
* `seq_idx`: índice da sequência no *batch* atual
* `seq_len`: comprimento total atual da sequência ($L$) de `seq_idx`
* `block_size`: constante fixa $B$ (parâmetro de *template* em tempo de compilação, ex.: `16`)
* `block_tables`: tensor 2D `int32` na GPU de formato `[num_seqs, max_num_blocks_per_seq]`

Para ler os vetores *Key* e *Value* da posição histórica de *token* $t \in [0, L - 1]$ (por exemplo, o *token* $t = 37$ com `BLOCK_SIZE = 16` mapeia para `logical_block_idx = 37 // 16 = 2` e `block_offset = 37 % 16 = 5`):

```cpp
// 1. Decomposição de endereço virtual (bitshift em tempo de compilação quando B é potência de 2)
const int logical_block_idx = t / BLOCK_SIZE;   // t >> 4 para B=16
const int block_offset      = t % BLOCK_SIZE;   // t & 15 para B=16

// 2. Consulta à page table na Global/Shared Memory
const int physical_block_id = block_tables[seq_idx * max_num_blocks_per_seq + logical_block_idx];

// 3. Aritmética de ponteiro físico na HBM para K e V
// Layout de K: [num_blocks, num_kv_heads, head_dim / x, block_size, x]
// Layout de V: [num_blocks, num_kv_heads, head_dim, block_size]
const int64_t k_offset = (int64_t)physical_block_id * k_block_stride
                       + (int64_t)kv_head_idx * k_head_stride
                       + (int64_t)block_offset * x;

const int64_t v_offset = (int64_t)physical_block_id * v_block_stride
                       + (int64_t)kv_head_idx * v_head_stride
                       + (int64_t)block_offset;
```

### 5.2 Fluxo de Execução do *Kernel* (*PagedAttention* v1 vs. v2)

Dentro do *loop* interno do *kernel* sobre `logical_block_idx`:
1. ***Prefetch* de `block_table`:** Um *warp* carrega `block_tables[seq_idx, 0 ... num_blocks - 1]` para a ***Shared Memory* (`__shared__`)** — um *scratchpad* minúsculo (~228 KB/*SM*), ultrarrápido e *on-chip*, compartilhado por todas as *threads* em um *thread block* — uma vez no início do *kernel* para que as iterações do *loop* interno não paguem latência lenta repetida da *HBM* pela *page table*.
2. **Leituras Vetorizadas Coalescidas:** Cada *thread* em um *warp* lê `x` elementos consecutivos (`16 bytes` via `int4` / `uint4`) ao longo de `head_dim` para um dado `block_offset` dentro de `physical_block_id`. Como os *tokens* dentro de um único bloco *são* contíguos na *HBM*, as transações de memória permanecem **100% coalescidas dentro de cada bloco**.
3. **Produto Escalar $q \cdot K_j^T$ e *Online Softmax*:** As *threads* calculam $\frac{q \cdot K_j}{\sqrt{d}}$, mantêm `max_logit` e `exp_sum` correntes (*Online Softmax*) e acumulam imediatamente $p_j \cdot V_j$ em registradores sem nunca materializar a matriz de atenção $O(L)$ na *HBM*.
4. ***PagedAttention* v2 (Particionamento *Split-KV* / *FlashDecoding*):**
   Quando $B_{\text{batch}}$ é pequeno (ex.: 4) e o comprimento de contexto $L$ é enorme (ex.: 32.768), lançar apenas `batch_size * num_heads` *thread blocks* subocupa os 132 *SMs* de uma H100!
   O *PagedAttention* v2 particiona os blocos lógicos da sequência em pedaços de tamanho `PARTITION_SIZE` (ex.: 512 *tokens*):
   * ***Kernel* 1 (Atenção por Partição em Paralelo):** Lança `batch_size * num_heads * num_partitions` *thread blocks*, gravando saídas parciais `tmp_out[seq, head, part]`, `max_logits[seq, head, part]` e `exp_sums[seq, head, part]`.
   * ***Kernel* 2 (Redução Entre Partições):** Funde os `num_partitions` resultados parciais via reescalonamento exato *log-sum-exp* na saída final `[batch_size, num_heads, head_dim]`.

### 5.3 Casos Extremos Sutis e Modos de Falha

1. ***Kernel* de Escrita no *KV Cache* (`reshape_and_cache`):** Antes de a Atenção rodar em cada passo, um pequeno *kernel* fusionado grava os vetores `key[tok]` e `value[tok]` recém-computados em seus *slots* físicos designados usando um vetor `slot_mapping[total_tokens]` (`slot_id = physical_block_id * block_size + block_offset`). Um único erro de *off-by-one* em `slot_mapping` sobrescreve silenciosamente *tokens* vizinhos ou *KV caches* de requisições vizinhas!
2. **Latência de *Pointer-Chasing* em Blocos Minúsculos:** Se $B$ for pequeno demais (ex.: $B=1$) em contexto 128k, o próprio `block_table` cresce para $128\text{K} \times 4\text{B} = 512\text{ KB}$ por sequência — excedendo a *Shared Memory* por *SM* ($228\text{ KB}$ na H100) — forçando leituras repetidas na memória global/*L2* para IDs de blocos. Usar $B=16$ ou $32$ encolhe a *page table* de 128k para apenas $16\text{–}32\text{ KB}$, cabendo facilmente na *L1*/*Shared Memory*.
3. **Estouro de Índice de 32 bits (*32-bit Index Overflow*):** Observe `(int64_t)physical_block_id * k_block_stride` no trecho C++ acima! Em GPUs de 80 GB, 141 GB (H200) ou 192 GB (B200), o *pool* do *KV cache* excede $2^{31}$ elementos ($>8\text{ GB}$ de elementos *FP16*/*BF16*). Usar `int` de 32 bits para multiplicação de deslocamento causa *wraparound* silencioso de inteiros e falhas de acesso ilegal à memória em alta utilização de *VRAM*.

---

## Navegação

* **Anterior:** [01 — Escalonamento Dinâmico e *Continuous Batching*](./01-dynamic-scheduling-continuous-batching.md)
* [Visão Geral do Estágio 4](./README.md)
* **Próximo:** [03 — Arquiteturas de *Engines*](./03-engine-architectures.md)
