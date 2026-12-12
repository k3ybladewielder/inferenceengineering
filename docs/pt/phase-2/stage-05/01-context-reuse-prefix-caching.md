# 01 — Reuso de Contexto: *Automatic Prefix Caching* e *RadixAttention*

[← Visão Geral do Estágio 5](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md) · [Próximo: *Chunked Prefill* →](./02-hybrid-scheduling-chunked-prefill.md)

---

Ao servir *Large Language Models* (LLMs), diferentes usuários e conversas *multi-turn* frequentemente enviam requisições que começam exatamente com o mesmo texto de abertura — como instruções de sistema ou documentos compartilhados. Esta lição explica como os *engines* de inferência salvam e reutilizam os tensores intermediários de *Key* e *Value* dessas aberturas compartilhadas para que a GPU não precise recomputá-los do zero a cada requisição.

## Conceitos e Terminologia

* ***Token* e *Token ID*:** A unidade básica de texto processada por um LLM (uma palavra, subpalavra ou sinal de pontuação), mapeada para um inteiro chamado ***token ID***.
* **Geração Autorregressiva e *Logits*:** LLMs geram texto um *token* por vez, realimentando cada novo *token* como entrada para o próximo passo. Ao final de cada passo, o modelo gera ***logits*** — pontuações brutas para cada possível próximo *token* em seu vocabulário — para escolher o próximo *token*.
* **Camada *Transformer* ($L$), *Hidden State*, Pesos e Dimensão do Modelo ($d_{\text{model}}$):** Um LLM é uma pilha de $L$ blocos de processamento repetidos chamados **camadas**. Cada *token* é representado dentro do modelo como uma lista de números (um vetor) de comprimento $d_{\text{model}}$ chamada ***hidden state***, que é transformada pelos parâmetros numéricos aprendidos pelo modelo (**pesos**).
* ***Self-Attention*, *Query* ($Q$), *Key* ($K$), *Value* ($V$) e *Causal Attention*:** Dentro de cada camada, a ***self-attention*** permite que cada *token* colete contexto de *tokens* anteriores usando três vetores projetados: ***Query* ($Q$)** (o que o *token* está procurando), ***Key* ($K$)** (um rótulo descrevendo o que o *token* contém) e ***Value* ($V$)** (a informação real repassada se houver correspondência). A similaridade por produto escalar entre *queries* e *keys* forma a **matriz de pontuações de atenção ($QK^\top$)**. A ***causal attention*** garante que o *token* $t$ só possa olhar para os *tokens* $0 \dots t$, nunca para *tokens* futuros.
* **Projeções Lineares e *MLP*:** Uma **projeção linear** multiplica vetores de *tokens* por uma matriz de pesos para produzir $Q$, $K$, $V$ ou a saída da atenção ($O$). Uma ***MLP* (*Multi-Layer Perceptron*)** é o sub-bloco de rede neural *feed-forward* em cada camada (com projeções *up*, *gate* e *down*) que processa cada *token* independentemente.
* ***KV Cache* (*Key-Value Cache*):** Armazenar vetores $K$ e $V$ computados anteriormente na memória da GPU para que não precisem ser recalculados ao gerar *tokens* subsequentes ou lidar com turnos posteriores.
* ***VRAM* / *HBM* (*High Bandwidth Memory*):** Os chips de memória ultrarrápidos montados diretamente ao lado do processador da GPU (frequentemente chamados de ***VRAM*** ou ***HBM***).
* ***GEMM* (*General Matrix Multiply*) e *Tensor Cores*:** Uma ***GEMM*** é uma multiplicação densa de matriz 2D por matriz — a operação central por trás de projeções lineares e *MLPs*. ***Tensor Cores*** são unidades de hardware especializadas em GPUs modernas (como a NVIDIA H100 SXM5) construídas para executar *GEMMs* em velocidade massiva.
* ***FLOPs*, *TFLOPS*, *BF16* e *MFU*:** Um ***FLOP*** é uma única operação aritmética em ponto flutuante (ex.: uma multiplicação ou adição); ***TFLOPS*** significa trilhões de *FLOPs* por segundo. ***BF16* (*Brain Float 16*)** é um formato numérico de 16 bits comumente usado para armazenar pesos e ativações de LLMs. ***MFU* (*Model FLOPs Utilization*)** é a porcentagem do pico teórico de *TFLOPS* de uma GPU efetivamente alcançada por matemática útil do modelo.
* ***Compute-Bound* vs. *Memory-Bandwidth-Bound*:** Uma carga de trabalho é ***compute-bound*** quando a velocidade é limitada por quão rápido os *Tensor Cores* conseguem fazer matemática, e ***memory-bandwidth-bound*** quando a velocidade é limitada por quão rápido pesos e *bytes* do *KV cache* conseguem ser buscados da *HBM*.
* ***Prefill*, *Decode* e *TTFT* (*Time-to-First-Token*):** ***Prefill*** é a fase inicial que processa todos os *tokens* do *prompt* de entrada em paralelo (*compute-bound*). ***Decode*** é a fase de geração que produz um novo *token* por passo por requisição enquanto lê todos os pesos e dados *KV* em *cache* da *HBM* (*memory-bandwidth-bound*). ***TTFT*** é o atraso desde quando um usuário envia um *prompt* até a chegada do primeiro *token* de saída.
* **Adaptador *LoRA* (*Low-Rank Adaptation*):** Um pequeno conjunto intercambiável de pesos de *fine-tuning* adicionado sobre um modelo base para personalizar seu comportamento para uma tarefa ou usuário específico.
* ***Prefix Caching* e *APC* (*Automatic Prefix Caching*):** Salvar e reutilizar o *KV cache* de sequências iniciais idênticas de *tokens* (**prefixos**) entre requisições para que o *engine* compute apenas os novos *tokens* finais (***delta suffix***).
* ***PagedAttention*, Bloco ($B$), `block_table`, *Zero-Copy* e `ref_count`:** ***PagedAttention*** divide a memória do *KV cache* em pedaços de tamanho fixo chamados **blocos** (cada um guardando $B$ *tokens*, ex.: $16$ ou $32$) armazenados de forma não contígua na *VRAM*, mapeados por uma lista por requisição chamada **`block_table`**. Múltiplas requisições compartilhando um prefixo apontam diretamente para o mesmo ID de bloco físico na *VRAM* sem copiar *bytes* (***zero-copy***), e um contador de referências (**`ref_count`**) rastreia quantas requisições ativas dependem daquele bloco para que ele nunca seja sobrescrito enquanto estiver em uso.
* **Função *Hash*, *Chained (Merkle-Style) Hashing*, *XXH3*, *SHA-256* e *SipHash*:** Uma **função *hash*** mapeia dados de comprimento variável (como um bloco de IDs de *tokens*) para uma impressão digital compacta de tamanho fixo. ***Chained hashing*** alimenta o *hash* do bloco $i-1$ no cálculo do *hash* do bloco $i$ para que um bloco só dê *match* se todo o prefixo precedente coincidir. ***XXH3*** é um *hash* não criptográfico ultrarrápido acelerado por instruções vetoriais da CPU (***AVX2*** em x86, ***NEON*** em ARM); ***SHA-256*** é um *hash* criptograficamente resistente a colisões e mais lento; ***SipHash*** é o `hash()` embutido do Python.
* ***Namespace Salt* / *Cache Salt* (`extra_keys` / `cache_salt`):** Metadados extras misturados no *hash* de um bloco (ex.: ID do adaptador *LoRA*, *hash* de conteúdo de imagem multimodal ou um `cache_salt` secreto por *tenant*) para evitar que diferentes contextos ou *tenants* compartilhem falsamente blocos em *cache* ou vazem informações via canal lateral de tempo (*timing*).
* ***Eviction* *LRU* (*Least Recently Used*):** Uma regra de recuperação de memória que remove o bloco não fixado (*unpinned*) em *cache* que está há mais tempo sem ser acessado.
* ***Trie*, *Radix Tree* (*Patricia Trie*), *Path Compression*, *RadixAttention* e *LPM*:** Uma ***trie*** é uma árvore onde caminhos a partir da raiz representam prefixos. Uma ***Radix Tree*** aplica ***path compression*** fundindo cadeias de nós com filho único em uma única aresta rotulada com um trecho multi-*token*. ***RadixAttention*** (usada pelo SGLang) armazena páginas do *KV cache* em uma *Radix Tree* dinâmica, enquanto o escalonamento ***LPM* (*Longest-Prefix-Match*)** prioriza requisições em espera que compartilham o maior prefixo já em *cache* para que rodem antes que esse prefixo sofra *eviction*.
* ***FlashAttention* / *FlashInfer*, *SWA*, *SSM* e *Cache Thrashing*:** ***FlashAttention*** e ***FlashInfer*** são *kernels* de GPU de alta velocidade que calculam atenção sem escrever a enorme matriz $QK^\top$ na *HBM*. ***SWA* (*Sliding Window Attention*)** restringe cada *token* a atender apenas aos últimos $W$ *tokens*. ***SSM* (*State Space Models*, ex.: Mamba)** comprimem o histórico em uma matriz de estado recorrente de tamanho fixo $S_t$ atualizada *in-place* em vez de um *KV cache* apenas de anexação. ***Cache thrashing*** acontece quando dados em *cache* sofrem *eviction* e são recomputados repetidamente porque as requisições chegam em uma ordem que excede a capacidade do *cache*.

---

## 1. A Física do *Prefill* Redundante em Cargas *Multi-Turn* e Agênticas

Durante o *serving* autorregressivo de LLMs, a execução da requisição se divide em duas fases com gargalos de hardware opostos:

1. ***Prefill*:** Processa todos os $N_{\text{prompt}}$ *tokens* de entrada em paralelo. Em termos de PyTorch, todos os *embeddings* de *tokens* são empilhados em uma única matriz de formato `[N_prompt, d_model]`, de modo que projeções lineares ($Q, K, V, O$ e *up*/*gate*/*down* da *MLP*) executam como grandes multiplicações matriciais densas (`[N_prompt, d_model] @ [d_model, d_out]`). Como a GPU executa muitas operações matemáticas para cada *byte* de peso carregado da memória, o *prefill* é ***compute-bound*** nos *Tensor Cores*; sua latência escala aproximadamente de forma linear com $N_{\text{prompt}}$ (e quadraticamente $O(N_{\text{prompt}}^2)$ na matriz de pontuações de atenção $QK^\top$ em contextos ultralongos).
2. ***Decode*:** Gera 1 *token* por sequência por *forward pass*. Com $B$ requisições ativas, a matriz de entrada tem formato `[B, d_model]` (tipicamente uma matriz fina), mas a GPU ainda precisa transmitir todos os pesos do modelo e todos os blocos *KV* em *cache* da *HBM* a cada único passo. Como a movimentação de dados domina a aritmética, o *decode* é ***memory-bandwidth-bound***.

No tráfego real de produção, as requisições raramente começam a partir de um contexto vazio e único:

* ***System Prompts* e *Tool Schemas*:** Agentes corporativos prefixam $2\text{K}$–$16\text{K}$ *tokens* de instruções, esquemas JSON e políticas de segurança em *toda* chamada de API.
* ***Few-Shot* / *In-Context Learning*:** Exemplares estáticos ($1\text{K}$–$8\text{K}$ *tokens*) precedem consultas variáveis dos usuários.
* **Conversas *Multi-Turn* e *Loops* de *Tool-Calling*:** Uma trajetória de agente de 10 turnos envia $[P_0, U_1, A_1, T_1, U_2, A_2, \dots, U_{10}]$. Sem *prefix caching*, o Turno 10 recomputa os tensores *KV* dos turnos $1\dots 9$ tudo de novo.
* ***Tree-of-Thoughts* / *Best-of-$N$* / *Beam Search*:** Múltiplas continuações candidatas se ramificam de um *prompt* raiz idêntico.

Como a atenção em *Transformers* é **causal** (cada *token* $t$ é mascarado para não enxergar nenhum *token* $> t$, logo a linha $t$ da saída da atenção depende *apenas* das linhas $0 \dots t$), os tensores *Key* e *Value* $K_l[0:P], V_l[0:P]$ em toda camada $l \in [0, L-1]$ para um prefixo de comprimento $P$ são **funções puras e determinísticas dos *tokens* de prefixo $[t_0, t_1, \dots, t_{P-1}]$** (mais os pesos do modelo e o ID do adaptador *LoRA* ativo). Alterar ou anexar *tokens* após a posição $P-1$ não pode alterar retroativamente $K_l[0:P]$ ou $V_l[0:P]$. Portanto, se esses tensores *KV* forem retidos na memória e indexados pela identidade exata do prefixo, qualquer requisição subsequente que compartilhe os primeiros $P$ *tokens* pula completamente a computação de *prefill* para $[0, P)$ e computa apenas o ***delta suffix*** $[P, N_{\text{prompt}})$.

### Colapso Quantitativo do *TTFT*

Seja $\text{FLOP}_{\text{prefill}}(N) \approx 2 \cdot P_{\text{active}} \cdot N + 4 \cdot L \cdot d_{\text{model}} \cdot N^2$ (para modelos densos com $P_{\text{active}}$ parâmetros, $L$ camadas e termo de atenção quando $N$ é grande). Em uma NVIDIA H100 SXM5 ($989\text{ TFLOPS}$ *BF16* de pico, ~70% de *Model FLOPs Utilization* durante o *prefill* $\approx 692\text{ TFLOPS}$ efetivos) rodando um modelo denso 70B:

* **Sem *Prefix Caching* ($N = 16{,}384$ *tokens*):**
  $$\text{Compute} \approx 2 \times 70 \times 10^9 \times 16{,}384 \approx 2.29 \times 10^{15}\text{ FLOPs} \implies \text{TTFT} \approx \frac{2.29 \times 10^{15}}{6.92 \times 10^{14}} \approx 3.31\text{ s}$$
* **Com *Prefix Caching* ($P = 16{,}000$ em *cache*, $\Delta = 384$ novos *tokens*):**
  $$\text{Compute} \approx 2 \times 70 \times 10^9 \times 384 + \text{attention}(\Delta \times 16{,}384) \approx 5.4 \times 10^{13}\text{ FLOPs} \implies \text{TTFT} \approx 78\text{ ms}$$

O reuso de prefixo alcança uma **redução de $\sim 42\times$ no *TTFT*** e libera $3.23\text{ s}$ de ocupação dos *Tensor Cores* para outras requisições.

---

## 2. Paradigma A: *Automatic Prefix Caching* por *Hash* de Bloco (vLLM *APC*)

O vLLM constrói o reuso de prefixos diretamente sobre o ***PagedAttention***, onde a memória *KV* é particionada em blocos físicos de tamanho fixo de $B$ *tokens* (tipicamente $B = 16$ ou $B = 32$ *tokens* por bloco). Em vez de alocar um tensor gigante contíguo `torch.empty(S, H_kv, d_head)` por requisição — o que fragmenta a memória e impede compartilhamento — o *engine* pré-aloca um tensor global de *pool* *KV* de formato `[num_blocks, B, H_kv, d_head]` por camada. O *KV cache* lógico de cada sequência é simplesmente uma lista ordenada de índices inteiros nesse *pool* global (`block_table`, ex.: `[42, 87, 103]`). Como `block_table` é apenas uma lista de ponteiros, duas requisições podem incluir o mesmo ID de bloco físico `42` em sua `block_table` sem copiar um único *byte* de dados de tensor (**compartilhamento *zero-copy***).

### 2.1 Por que o *Hashing* Ingênuo de Blocos Falha (O Risco de Falso *Match*)

Suponha tamanho de bloco $B = 16$ e duas requisições que contêm os mesmos 16 *tokens* `"def solve(x): ..."` no índice de bloco 1 (*tokens* $16\dots 31$), mas *tokens* **diferentes** no índice de bloco 0 (*tokens* $0\dots 15$).

* **Requisição A:** `[System_Prompt_Math (0..15)] [def solve(x): ... (16..31)]`
* **Requisição B:** `[System_Prompt_SQL  (0..15)] [def solve(x): ... (16..31)]`

Como a *self-attention* é contextual, os *hidden states* — e portanto as projeções *Key*/*Value* — nas posições $16\dots 31$ dependem fortemente das posições $0\dots 15$. Se o bloco 1 recebesse *hash* apenas a partir de seus 16 IDs de *tokens* locais `H(tokens[16:32])`, a Requisição B acertaria falsamente o bloco 1 da Requisição A e prestaria atenção a estados *KV* corrompidos condicionados a `[System_Prompt_Math]`!

### 2.2 *Chained (Merkle-Style) Block Hashing*

Para impor **equivalência causal exata de prefixo**, o *APC* do vLLM calcula a chave de *cache* de cada bloco como um ***hash* encadeado criptográfico ou de alta entropia** que incorpora o *hash* do bloco precedente:

$$\text{hash}_0 = H\big(\text{NONE},\ \text{tokens}[0:B],\ \text{extra\_keys}\big)$$
$$\text{hash}_i = H\big(\text{hash}_{i-1},\ \text{tokens}[iB : (i+1)B],\ \text{extra\_keys}\big)$$

Onde `extra_keys` (o ***namespace salt***) impede contaminação cruzada entre contextos de execução não equivalentes:
* **ID / *Hash* do Adaptador *LoRA*:** Diferentes pesos *LoRA* produzem diferentes projeções $K/V$ para *tokens* idênticos.
* ***Hashes* de Conteúdo de Imagem/Áudio Multimodal:** *Tokens* *placeholder* de imagem (ex.: `<image>`) compartilham IDs de *tokens* idênticos entre imagens diferentes; o resumo perceptual/de conteúdo do *patch* de *embedding* multimodal que cai dentro do bloco $i$ precisa ser incluído no *hash* em `extra_keys`.
* ***Cache Salt* / Isolamento de *Tenant*:** *Salt* criptográfico opcional por *tenant* (`cache_salt`) para impedir ataques de canal lateral de tempo (*timing side-channel*) entre *tenants* (em que um atacante sonda o *TTFT* para inferir se outro usuário consultou um prefixo sensível).
* ***Hash* de *Prompt Embedding* / *Soft Prompt*:** Quaisquer *embeddings* de entrada não textuais que se sobreponham ao bloco.

> [!IMPORTANT]
> **Requisito de Granularidade de Bloco Completo:** No *APC* do vLLM, um bloco só pode ser inserido na tabela *hash* de prefixos (`cached_blocks: Dict[BlockHash, PhysicalBlock]`) depois que estiver **completamente preenchido** com $B$ *tokens*. Um bloco final parcialmente preenchido de $r \in [1, B-1]$ *tokens* tem comprimento variável e continua sofrendo mutação durante o *decode*; calcular *hash* de blocos parciais criaria fragmentos desalinhados ilimitados ou mutaria chaves *in-place*. Assim, se um *prompt* tem $100$ *tokens* com $B = 16$, os blocos $0\dots 5$ ($96$ *tokens*) entram em *cache* e dão *match*, enquanto os $4$ *tokens* restantes ficam em um bloco final fora do *cache* e são recomputados no turno seguinte (até que *tokens* suficientes se acumulem para selar o bloco $6$).

### 2.3 Escolha da Função *Hash*: *SHA-256* vs. *XXH3*

Versões anteriores do vLLM usavam `hash()` (o *SipHash* do Python, instável entre processos e lento para blocos grandes) ou `SHA-256`. A mais de 100K *tokens*/s, calcular *hash* de todo bloco de 16 *tokens* com *SHA-256* cria *overhead* mensurável no escalonador de CPU. O vLLM moderno usa ***XXH3* (64 bits ou 128 bits)** ou ***SHA-256*** (configurável via `--prefix-caching-hash-algo`):

* ***XXH3-128*:** Vetorizado (*AVX2*/*NEON*), roda a $>30\text{ GB/s}$ por núcleo de CPU (~$5\text{ ns}$ por bloco de 16 *tokens*), probabilidade de colisão $\approx 2^{-128}$ (desprezível).
* ***SHA-256*:** Criptograficamente resistente a colisões ($2^{-256}$) quando *tenants* não confiáveis poderiam teoricamente fabricar entradas com colisão de *hash* para envenenar *caches* compartilhados, embora mais lento (~$100$–$300\text{ ns}$ por bloco).

### 2.4 Mecânica de Busca e Alocação no vLLM

1. **Caminhada Sequencial no Prefixo:** Quando uma requisição chega com *tokens* $T[0:N]$, o escalonador fatia $T$ em $\lfloor N/B \rfloor$ blocos completos e computa `hash_0, hash_1, ...` sequencialmente em Python/C++ antes de lançar qualquer *kernel* na GPU.
2. **Regra de Acerto Contíguo de Prefixo:** A busca consulta `cached_blocks` de $i = 0$ para cima e para no **primeiro *miss*** no índice de bloco $k$. Como cada *hash* encadeia a partir do bloco anterior (`hash_{i} = H(hash_{i-1}, ...)`), um *miss* no bloco $k$ significa que todo *hash* encadeado subsequente `hash_{k+1}` também diferirá de qualquer prefixo não relacionado, e a *eviction* folha-primeiro garante que um prefixo anterior `[0..k]` nunca sofra *eviction* enquanto `[0..k+1]` permanecer em *cache*. Assim, uma única caminhada sequencial a partir de $i = 0$ identifica com segurança o exato maior prefixo em *cache* `[0 : kB)` e marca apenas `[kB : N)` para computação de *prefill* na GPU.
3. ***Copy-on-Write* / *Pinning* por *Refcount*:** Os blocos acertados $[0 \dots k-1]$ têm seu `ref_count` incrementado (análogo ao contador de referências do Python mantendo vivo um armazenamento compartilhado de `torch.Tensor`) e são anexados diretamente à `block_table` da requisição. Seus *frames* físicos na *VRAM* são compartilhados *zero-copy* entre todas as requisições concorrentes que usam aquele prefixo, e o alocador de memória não pode sobrescrevê-los enquanto `ref_count > 0`.
4. **Caso Extremo — Requisito de *Logit* do Último *Token*:** Se **100%** do *prompt* acertar no *cache* ($N = kB$, todos os blocos em *cache*), pular o *forward pass* inteiramente deixaria o *engine* sem nenhum tensor `logits[:, -1, :]` para o *token* $N-1$ a partir do qual amostrar o *primeiro* *token* gerado! Portanto, o vLLM (e o SGLang) recomputam intencionalmente pelo menos o **1 *token* final** (ou o bloco parcial final) sempre que o *prompt* inteiro é um *match* exato em *cache*, garantindo que o modelo execute um *forward pass* para emitir `logits[N-1]`.

---

## 3. Paradigma B: Árvores Dinâmicas de Prefixo (*RadixAttention* do SGLang)

Enquanto o vLLM trata o *KV cache* como um mapa *hash* não ordenado de blocos de tamanho fixo $B$ *tokens*, a ***RadixAttention* do SGLang** mantém uma ***trie* de prefixo comprimida (*Radix Tree*)** explícita diretamente sobre sequências de *tokens*.

### 3.1 Estrutura de *Trie* Comprimida (*Path Compression*)

Em uma *trie* padrão, cada aresta representa 1 *token*, criando $N$ saltos de perseguição de ponteiros (*pointer-chasing*) para um *prompt* de comprimento $N$. Uma ***Radix Tree* (*Patricia Trie*)** comprime qualquer cadeia não ramificada de nós com filho único em uma única aresta rotulada com um **trecho (*span*) de *tokens* de comprimento variável** $T[a:b]$ e seu *array* correspondente de índices de *slots*/páginas do *KV cache*:

* **Nó (`TreeNode`):**
  * `children: Dict[TokenID, TreeNode]` (indexado pelo *primeiro* *token* do trecho da aresta filha, ou uma tupla de sub-bloco)
  * `parent: TreeNode`
  * `edge_tokens: List[int]` (a sequência de *tokens* na aresta de entrada vinda de `parent`)
  * `kv_indices: Tensor[int32]` (IDs físicos de *slots*/páginas do *pool* *KV* correspondentes a `edge_tokens`)
  * `lock_ref: int` (contador de referências de requisições atualmente em execução fixando esta subárvore)
  * `last_access_time: float` (*timestamp* monotônico para *eviction* *LRU*)

### 3.2 Operações Dinâmicas: *Match*, *Split*, *Insert* e *Evict*

Diferente do *APC* de bloco fixo, uma *RadixTree* opera em **granularidade de nível de *token* (ou sub-trecho alinhado à página)**, eliminando fragmentação interna em blocos finais parciais:

1. ***Longest-Prefix Match* (`match_prefix(tokens)`):**
   Começando em `root`, busca `children[tokens[pos]]`. Compara `edge_tokens` com `tokens[pos:]` para encontrar o maior comprimento de prefixo comum $m$:
   * Se $m == \text{len}(\text{edge\_tokens})$: consome toda a aresta, coleta `node.kv_indices`, avança `pos += m` e desce para `node`.
   * Se $0 < m < \text{len}(\text{edge\_tokens})$: ***Edge Split*!** Uma nova requisição diverge no meio da aresta (ex.: dois agentes compartilham 513 *tokens* de uma aresta de 600 *tokens* e divergem no *token* 514). A árvore divide `node` em:
     * `new_mid_node` com `edge_tokens[:m]` e `kv_indices[:m]`
     * `node` atualizado para `edge_tokens[m:]` e `kv_indices[m:]` como filho de `new_mid_node`.
     A requisição acerta todos os $m$ *tokens* sem esperar por alinhamento de bloco de $B$ *tokens*!
2. **Inserção (`insert(tokens, kv_indices)`):**
   Após uma requisição concluir *prefill*/*decode* para o *delta suffix*, os recém-computados `(tokens[pos:], kv_indices[pos:])` são anexados como um novo nó folha sob o último nó que deu *match*/*split*.
3. ***Eviction* *LRU* Estruturada em Árvore:**
   Como uma *RadixTree* codifica explicitamente dependências pai-filho, a *eviction* **mira apenas nós folha destravados (`len(children) == 0` e `lock_ref == 0`)** ordenados pelo `last_access_time` mais antigo. Fazer *eviction* de uma folha devolve seus `kv_indices` de forma limpa para o *pool* de memória livre, e se seu pai passar a ter 0 filhos e `lock_ref == 0`, o pai torna-se uma folha passível de *eviction*. Isso garante estruturalmente que um prefixo pai nunca sofra *eviction* antes de seus descendentes.

### 3.3 Escalonamento de Requisições *Cache-Aware* (*Longest-Prefix-First*)

Em uma fila *FIFO* plana, se a Requisição 1 (prefixo `A`) e a Requisição 3 (prefixo `A`) estiverem separadas pela Requisição 2 (prefixo `B`), executar `[1, 2, 3]` pode forçar `A` a sofrer *eviction* durante `2` e ser recomputado para `3`.

Como o SGLang mantém a *RadixTree* global no escalonador, ele implementa ***Cache-Aware Scheduling* (*Longest-Shared-Prefix* / Escalonamento *LPM*):**
1. Para cada requisição em espera na fila, calcula `matched_len = radix_tree.match_prefix(req.tokens)` (travessia somente leitura sem modificar a árvore).
2. Ordena ou prioriza requisições em espera por `matched_len` decrescente (sujeito a limites de envelhecimento anti-*starvation* para que requisições curtas/sem *cache* não fiquem presas indefinidamente).
3. **Resultado:** Requisições compartilhando prefixos comuns (ex.: *prompts* de avaliação em *batch*, árvores multi-agente, coortes de *system prompt*) coalescem naturalmente na mesma onda de execução *enquanto seu prefixo compartilhado está quente na VRAM*, maximizando a taxa de acerto de *cache* e minimizando *thrashing*.

---

## 4. Comparação Arquitetural: vLLM *APC* vs. SGLang *RadixTree*

| Dimensão | vLLM *Automatic Prefix Caching* (*APC*) | SGLang *RadixAttention* (*RadixTree*) |
| :--- | :--- | :--- |
| **Estrutura de Índice** | Tabela *hash* plana (`Dict[ChainedBlockHash, PhysicalBlock]`) | *Trie* de prefixo comprimida (`RadixTree` de trechos de comprimento variável) |
| **Granularidade** | Tamanho de bloco fixo $B$ (ex.: 16 ou 32 *tokens*); bloco final parcial fica fora do *cache* | Granularidade em nível de *token* (ou página de sub-bloco) via *edge splitting* dinâmico |
| **Garantia de Identidade de Prefixo** | *Hash* encadeado estilo Merkle `H(prev_hash, tokens, salt)` | Caminho explícito na árvore de `root` até `node` |
| **Fragmentação de Memória** | Até $B - 1$ *tokens* de prefixo fora do *cache* por ponto de divergência | Zero desperdício na fronteira do prefixo (até 1 *token*, ou tamanho de página do *FlashInfer*) |
| **Complexidade de Busca** | $O(\lceil N / B \rceil)$ cálculos de *hash* + $O(1)$ buscas em *hash* | $O(\text{profundidade da árvore} + \text{tokens casados})$ comparações de trechos |
| **Ordenação de *Eviction*** | `Refcount == 0` + *heap LRU* (precisa rastrear folha-primeiro ou *timestamps* dos blocos) | *LRU* estrutural apenas de folhas (`children == 0 && lock_ref == 0`) |
| **Sinergia com o Escalonador** | Tipicamente *FCFS* / prioridade; busca por *hash* ocorre na alocação de blocos | Escalonamento nativo *Longest-Prefix-Match* (*LPM*) sobre a fila de espera |
| **Melhor Adequação de Carga** | *System prompts* fixos/alinhados, grandes blocos *multi-turn*, integração simples ao *PagedAttention* | *Tree-of-Thoughts*, agentes ramificados, programas SGLang estruturados, pontos de divergência arbitrários |

### Diagrama de Comparação Estrutural

```mermaid
flowchart TD
    subgraph VLLM["vLLM APC: Tabela Hash Encadeada de Blocos (Block Size B = 16)"]
        direction TB
        VT0["Tokens 0..15 + Salt"] --> VH0["H0 = XXH3(NONE, T0..15, Salt)"]
        VH0 --> VT1["Tokens 16..31"] --> VH1["H1 = XXH3(H0, T16..31, Salt)"]
        VH1 --> VT2["Tokens 32..37 (Parcial: 6 tokens)"] --> VSkip["Cauda Sem Cache (Recomputada)"]
        VH0 --> VMap["Tabela Hash: H0 -> PhysBlock 42"]
        VH1 --> VMap2["Tabela Hash: H1 -> PhysBlock 87"]
    end

    subgraph SGLANG["SGLang RadixAttention: Trie de Prefixo Comprimida"]
        direction TB
        Root["Nó Raiz (ref=0)"] -->|"Aresta: System Prompt (0..500), KV Slots 0..500"| Mid["Nó Dividido (ref=2, LRU=t2)"]
        Mid -->|"Aresta: Agent Tool A (501..612), KV Slots 501..612"| LeafA["Folha A (ref=0, Evictable)"]
        Mid -->|"Aresta: Agent Tool B (501..589), KV Slots 700..788"| LeafB["Folha B (ref=1, Pinned)"]
    end
```

---

## 5. Linha do Tempo Ponta a Ponta: Acerto de Prefixo em Agente *Multi-Turn*

Considere um agente de codificação *multi-turn* no Turno 4:
* **Prefixo em *Cache* dos Turnos 1–3:** $12{,}000$ *tokens* (`System + Tools + Repo Context + Turns 1-3`).
* ***Delta Suffix* do Turno 4:** $256$ *tokens* (`Tool Output + User Follow-up`).
* Assuma tamanho de bloco $B = 16$: $12{,}000 / 16 = 750$ blocos completos acertam na *VRAM*; $256 / 16 = 16$ novos blocos são alocados para o *delta suffix*.

```mermaid
sequenceDiagram
    participant Client as "Cliente Agente"
    participant Sched as "Escalonador do Engine"
    participant Index as "Índice de Prefixo (APC / RadixTree)"
    participant Alloc as "Alocador de Blocos KV"
    participant GPU as "Computação GPU (Prefill / Attn)"

    Client->>Sched: Submete Turno 4 (12.256 tokens)
    Sched->>Index: Busca maior prefixo em cache (hashes 0..765 ou caminhada na trie)
    Index-->>Sched: Acerto de 750 blocos (12.000 tokens), Miss de 256 tokens de sufixo
    Sched->>Alloc: Fixa 750 blocos acertados (ref_count++) e aloca 16 novos blocos
    Alloc-->>Sched: Block Table [B0..B749 (compartilhados), B750..B765 (novos)]
    Note over Sched,GPU: Computa APENAS o delta suffix (comprimento Q = 256, comprimento KV = 12.256)
    Sched->>GPU: Lança Kernel de Prefill (q_tokens=256, block_table=B0..B765)
    GPU->>GPU: Projeta Q,K,V apenas para os tokens 12.000..12.255
    GPU->>GPU: Grava novos K,V em B750..B765
    GPU->>GPU: Causal Attention Q[12000..12255] x KV[0..12255] via Paged/FlashAttn
    GPU-->>Sched: Amostra Token 12.256 (TTFT ~65ms em vez de ~2.4s)
    Sched->>Index: Insere blocos recém-selados B750..B765 no índice de prefixo
    Sched-->>Client: Transmite Token 12.256 e inicia Loop de Decode
```

### Casos Extremos Críticos e Modos de Falha

1. **Divergência Numérica Não Determinística Entre Acerto vs. Recomputação:**
   A adição em ponto flutuante não é estritamente associativa. Computar tensores *KV* para *tokens* `[0..12000]` em um único *batch* vs. reutilizar tensores *KV* em *cache* computados em um *batch* anterior de tamanho diferente (ou divisão diferente de *tiles* dos *Tensor Cores*) pode produzir diferenças de arredondamento de $10^{-3}$ em *BF16*, ocasionalmente invertendo escolhas *greedy*/quase empatadas de *tokens*. Sistemas que exigem reprodutibilidade bit a bit precisam manter *kernels* invariantes a *batch* ou desabilitar o reuso de prefixos entre *batches*.
2. ***Sliding Window Attention* (*SWA*) e Estado Híbrido (*Mamba*/*SSM*/Atenção Linear):**
   * Para ***SWA*** (ex.: Mistral), *tokens* além da janela $W$ não prestam atenção a *tokens* mais antigos; *contudo*, a camada $l$ ainda depende da camada $l-1$ através de um campo receptivo efetivo $L \cdot W$; o *hashing* encadeado continua válido, embora blocos mais antigos fora da janela que sofreram *eviction* possam não ser necessários se uma sequência apenas decodificar para frente.
   * Para **modelos híbridos *SSM*/*Transformer*** (ex.: Jamba, Qwen3-Next/Atenção Linear), o estado recorrente do *SSM* $S_t$ é uma matriz de tamanho fixo sobrescrita *in-place* a cada *token*, em vez de uma sequência *KV* apenas de anexação. A menos que ***state checkpoints*** periódicos sejam capturados nas fronteiras dos blocos, o reuso de prefixos não consegue reverter um estado *SSM* mutado *in-place* para um ponto de ramificação anterior!
3. **Poluição de *Cache* por *Prompts* Longos de Uso Único:**
   Inserir todo documento único de 100K *tokens* imediatamente causa *eviction* de *system prompts* de 4K altamente reutilizados, a menos que seja governado por **políticas de admissão e *eviction* sensível a custo** (abordado em [05 — Políticas de Gerenciamento e *Eviction*](./05-management-policies-eviction.md)).

---

## Navegação

* [← Visão Geral do Estágio 5](./README.md)
* **Próximo:** [02 — Escalonamento Híbrido: *Chunked Prefill* →](./02-hybrid-scheduling-chunked-prefill.md)
