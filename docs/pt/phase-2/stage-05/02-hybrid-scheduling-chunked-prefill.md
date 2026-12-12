# 02 — Escalonamento Híbrido: *Chunked Prefill* e *Mixed Batching*

[← Anterior: *Prefix Caching*](./01-context-reuse-prefix-caching.md) · [Visão Geral do Estágio 5](./README.md) · [Próximo: Quantização de *KV* →](./03-state-compression-kv-quantization.md)

---

Quando um servidor de LLM atende muitos usuários ao mesmo tempo, um único *prompt* enorme recém-chegado pode congelar a GPU por segundos e fazer o texto em *streaming* de todos os outros usuários engasgar. Esta lição explica como fatiar *prompts* longos em pedaços pequenos e misturá-los com a geração contínua de *tokens* mantém o *streaming* suave para todo mundo.

## Conceitos e Terminologia

* ***Prefill*, *Decode* e `<EOS>`:** ***Prefill*** processa todos os *tokens* de entrada de um novo *prompt* em paralelo. ***Decode*** gera um *token* de saída por vez por requisição ativa até que o modelo emita um *token* especial de parada chamado **`<EOS>` (*End-of-Sequence*)**.
* ***Continuous Batching* (Escalonamento em Nível de Iteração):** Um método de escalonamento em que o servidor reavalia quais requisições estão ativas a *cada passo individual de forward pass (iteração)*, permitindo que novas requisições entrem e requisições finalizadas saiam imediatamente sem esperar que um *batch* inteiro atinja `<EOS>`.
* ***TTFT*, *ITL*, $P_{99}$ *ITL* e *SLA*:** ***TTFT* (*Time-to-First-Token*)** é quanto tempo o usuário espera pelo primeiro *token* de saída. ***ITL* (*Inter-Token Latency*)** é o intervalo entre *tokens* transmitidos consecutivamente. ***$P_{99}$ ITL*** é o intervalo do 99º percentil (cauda de pior caso), que precisa permanecer abaixo da meta garantida de ***SLA* (*Service Level Agreement*)** de um serviço.
* ***HBM3*, *SRAM*, Registradores e *Tensor Cores*:** ***HBM3* (*High Bandwidth Memory 3*)** é a memória principal fora do *chip* da GPU (ex.: $3.35\text{ TB/s}$ em uma NVIDIA H100 SXM5). ***SRAM*** e **registradores** são memórias minúsculas e ultrarrápidas dentro do *chip*, bem ao lado dos ***Tensor Cores*** (as unidades de hardware dedicadas à multiplicação matricial da GPU).
* ***BF16*, *FP8*, *TFLOPS*, *MFU* e *Tensor Parallelism* (*TP*):** ***BF16*** (2 bytes/número) e ***FP8*** (1 byte/número) são formatos compactos de ponto flutuante. ***TFLOPS*** mede trilhões de operações em ponto flutuante por segundo; ***MFU* (*Model FLOPs Utilization*)** é a fração do pico de *TFLOPS* alcançada por matemática útil do modelo. ***Tensor Parallelism* (*TP=2*)** divide as matrizes de pesos de um modelo entre 2 GPUs para que ambas computem cada passo juntas.
* ***GEMM*, *MMA Tiles*, *RMSNorm*, *Residual Add* e *MLP* ($d_{\text{ffn}}$):** Uma ***GEMM*** é uma multiplicação matricial densa executada em blocos de hardware chamados ***MMA* (*Matrix Multiply-Accumulate*) *tiles***. Dentro de cada camada *Transformer*, os *tokens* passam por ***RMSNorm*** (um passo leve de normalização), projeções ***QKV*** e ***Output* ($O$)**, um ***Residual Add*** (somando a entrada da camada de volta à sua saída) e um bloco *feed-forward* ***MLP*** cuja largura intermediária é $d_{\text{ffn}}$.
* **Modelo *Roofline*, *Arithmetic Intensity* e *Ridge Point* ($I_{\text{ridge}}$):** ***Arithmetic intensity*** é a razão de operações matemáticas executadas por *byte* de dado lido da *HBM* ($\text{FLOPs/byte}$). O **Modelo *Roofline*** traça o desempenho contra a *arithmetic intensity*: abaixo do ***ridge point*** do hardware ($I_{\text{ridge}} = \text{Peak FLOP/s} \div \text{Peak HBM BW}$), a GPU passa fome esperando leituras da *HBM*; no ou acima do $I_{\text{ridge}}$, os *Tensor Cores* rodam em velocidade máxima.
* ***Chunked Prefill*, `max_num_batched_tokens` e *Speculative Decoding*:** ***Chunked Prefill*** divide um *prompt* longo em fatias menores limitadas por um orçamento de *tokens* por passo (**`max_num_batched_tokens`**) para que os passos de *decode* nunca fiquem bloqueados por segundos. ***Speculative decoding*** é uma aceleração opcional em que um modelo *draft* pequeno adivinha $k$ *tokens* futuros e o modelo principal verifica $k+1$ *tokens* em um passo. **Ponto de *Pareto*** refere-se a um *trade-off* ótimo em que nem *TTFT* nem *ITL* podem ser melhorados sem piorar o outro.
* ***Ragged Tensor* e *RoPE* (`position_id`):** Um ***ragged (1D flattened) tensor*** empacota *tokens* de diferentes requisições de comprimentos desiguais ponta a ponta em um único *array* contíguo sem zeros de *padding*. ***RoPE* (*Rotary Position Embeddings*)** codifica a ordem de cada *token* em sua sequência usando seu **`position_id`** inteiro.
* ***PagedAttention*, `block_table`, `slot_mapping` e `reshape_and_cache`:** ***PagedAttention*** armazena o *KV cache* em blocos físicos de memória de tamanho fixo mapeados por uma **`block_table`** por requisição. Antes de a atenção rodar, um *kernel* fusionado na GPU (**`reshape_and_cache`**) usa um *array* de índices **`slot_mapping`** para espalhar vetores $K$ e $V$ recém-computados em seus blocos físicos atribuídos.
* **Máscara Causal (*Top-Left* vs. *Bottom-Right Aligned*):** Uma **máscara causal** impede um *token* de atender a *tokens* futuros. Quando um *chunk* de *query* de comprimento `q_len` atende a um histórico *KV* mais longo de comprimento `kv_len`, o **alinhamento *bottom-right*** desloca a diagonal em `kv_len - q_len` para que novos *tokens* de *query* ainda enxerguem todos os *tokens* anteriores em *cache*.
* ***Warp*, *Split-K*, *CTA*, Indexação *CSR*, *FlashAttention Varlen* e *FlashInfer*:** Um ***warp*** é um grupo de 32 *threads* da GPU executando juntas; um ***CTA* (*Cooperative Thread Array* / *thread block*)** é um grupo maior de *warps* compartilhando *SRAM* *on-chip*. ***Split-K*** paraleliza uma única *query* de atenção de *decode* entre múltiplos *warps* ao longo do comprimento da sequência e reduz os resultados parciais. ***CSR* (*Compressed Sparse Row*)** usa *arrays* de deslocamentos (`qo_indptr`, `kv_indptr`, `kv_page_indices`, `kv_last_page_len`) para descrever sequências de comprimento variável (**varlen**) em um *ragged batch* para *kernels* como **FlashAttention-2/3** (`flash_attn_varlen_func`) e **FlashInfer**, evitando cópias extras de divisão/concatenação e ***CUDA kernel launch overhead*** (o custo de CPU/*driver* para iniciar cada *kernel* na GPU).
* **Memória de Ativação e Amplificação de Leitura *KV* (*KV Read Amplification*):** **Memória de ativação** é a *VRAM* temporária usada para guardar saídas intermediárias das camadas durante um *forward pass*. ***KV read amplification*** é o tráfego extra de leitura da *HBM* causado quando *chunks* posteriores de *prefill* releem repetidamente os blocos de *KV cache* de *chunks* anteriores. ***Adaptive chunk sizing*** aumenta dinamicamente o tamanho dos *chunks* quando não há requisições de *decode* esperando, reduzindo essas leituras repetidas.

---

## 1. O Problema da Interferência *Prefill–Decode*

O *continuous batching* (escalonamento em nível de iteração) elimina a espera até que toda requisição em um *batch* atinja `<EOS>`, permitindo que novas requisições entrem no meio da geração. Em uma chamada padrão `model(input_ids)` do PyTorch, toda sequência no *batch* precisa terminar o *forward pass* antes que a amostragem possa emitir o próximo *token*. Como *prefill* e *decode* têm durações de computação fundamentalmente incompatíveis, o *continuous batching* ingênuo ainda sofre de **interferência *prefill-decode***.

### 1.1 Por que o *Prefill* Sem *Chunking* Causa "Travamentos de Geração" (Picos de *ITL*)

Considere um *serving engine* de LLM rodando em uma H100 SXM5 (pico *BF16* de $989\text{ TFLOPS}$, largura de banda *HBM3* de $3.35\text{ TB/s}$) servindo um modelo denso 70B ($140\text{ GB}$ de pesos em *BF16* em 2×H100 *TP*=2, ou *FP8* em 1×H100):

* ***Batch* de *Decode* em Regime Permanente ($B = 64$ sequências ativas):**
  Cada *forward pass* processa $64$ *tokens* (1 *token* por sequência). A *arithmetic intensity* é $\approx 64\text{ FLOPs/byte}$ — muito abaixo do *ridge point* da H100 ($\frac{989\text{ TFLOPS}}{3.35\text{ TB/s}} \approx 295\text{ FLOPs/byte}$).
  Ler $70\text{ GB}$ de pesos *FP8* mais o *KV cache* leva aproximadamente $25$–$35\text{ ms}$ por iteração. Assim, usuários ativos em *streaming* observam uma ***Inter-Token Latency* (*ITL*)** suave de $\sim 30\text{ ms}$ ($\sim 33\text{ tokens/s}$).
* **Chegada de um *Prompt* Longo ($N_{\text{prompt}} = 16{,}384$ *tokens*):**
  Em um escalonador **que prioriza *prefill*** ou **sem *chunking*** (ex.: linha de base do Sarathi / Orca inicial / vLLM v0 sem *chunked prefill*), o escalonador faz uma de duas coisas:
  1. **Pausa todos os *decodes* em execução** para rodar o *prefill* de $16{,}384$ *tokens* sozinho, OU
  2. **Agrupa o *prefill* inteiro de $16{,}384$ *tokens*** em um *batch* gigante com os 64 *tokens* de *decode*.

Em ambos os casos, executar $16{,}384$ *tokens* de *prompt* requer $\sim 2 \times 70\times 10^9 \times 16{,}384 \approx 2.29 \times 10^{15}\text{ FLOPs}$. Mesmo a $70\%$ de *MFU*, aquele único passo de *forward* leva **$1.65$–$3.3\text{ segundos}$**!

Absolutamente todo cliente de *decode* atualmente recebendo *tokens* em *streaming* experimenta um **travamento de geração**: seu *ITL* salta de $30\text{ ms}$ para $2{,}000+\text{ ms}$ ($P_{99}\text{ ITL}$ explode em $60\times$–$100\times$), causando engasgos severos na interface e violações de *SLA*.

Inversamente, se o escalonador priorizar estritamente o *decode* sobre *prefills* em espera (**priorização de *decode***), requisições em espera sofrem *starvation* indefinidamente sob carga sustentada de *decode*, explodindo o ***Time-to-First-Token* (*TTFT*)**.

---

## 2. *Chunked Prefill*: *Batching* Híbrido com Orçamento de *Tokens*

O ***Chunked Prefill*** (introduzido no **Sarathi / Sarathi-Serve** e adotado em **vLLM**, **SGLang** e **TensorRT-LLM**) resolve o dilema *TTFT–ITL* ao desacoplar o *comprimento do prompt* da *duração computacional da iteração*.

### 2.1 Mecanismo Central: Orçamento Fixo `max_num_batched_tokens`

Em vez de tratar um *prefill* de comprimento $N_{\text{prompt}}$ como um passo atômico indivisível, o escalonador fatia qualquer *prompt* maior que um orçamento de *tokens* configurado $T_{\text{budget}}$ (ex.: `max_num_batched_tokens = 512` ou `2048`) em *chunks* sequenciais de tamanho $c \le T_{\text{budget}}$.

Em **cada *tick* do escalonador (iteração $t$)**:
1. **Reservar *Slots* de *Decode* Primeiro (Alocação com Prioridade para *Decode*):**
   Cada uma das $B_{\text{dec}}$ sequências de *decode* atualmente em execução consome exatamente **1 *token*** do orçamento de *tokens* da iteração (ou $k+1$ *tokens* se *speculative decoding* estiver ativo).
   $$T_{\text{rem}} = T_{\text{budget}} - B_{\text{dec}}$$
2. **Embarcar *Chunks* de *Prefill* no Orçamento Restante:**
   Se $T_{\text{rem}} > 0$, o escalonador puxa *tokens* da(s) próxima(s) requisição(ões) de *prefill* na fila:
   $$\text{chunk\_size} = \min\big(T_{\text{rem}},\ \text{req.remaining\_prefill\_tokens}\big)$$
   Múltiplos *prefills* curtos podem preencher $T_{\text{rem}}$, ou um *prefill* longo toma uma fatia de tamanho $T_{\text{rem}}$ e cede a vez até a iteração $t+1$.
3. **Construir Um Único *Batch* Unificado de *Forward*:**
   O *engine* concatena todos os $B_{\text{dec}}$ *tokens* de *decode* e todos os $M$ *tokens* de *chunk* de *prefill* em um **único *ragged token tensor* 1D achatado** de comprimento $T_{\text{batch}} = B_{\text{dec}} + \sum \text{chunk\_size} \le T_{\text{budget}}$.

### 2.2 Física *Roofline*: Carona Computacional "Gratuita" (*Piggybacking*)

Por que embarcar *chunks* de *prefill* em um *batch* de *decode* quase não aumenta o *ITL* do *decode*? Observe o **Modelo *Roofline* da GPU**:

* ***Ridge Point* ($I_{\text{ridge}}$):**
  $$I_{\text{ridge}} = \frac{\text{Computação de Pico (FLOP/s)}}{\text{Largura de Banda de Pico da HBM (Byte/s)}}$$
  Para uma H100 SXM5:
  * *BF16*: $\frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/byte}$
  * *FP8*: $\frac{1979 \times 10^{12}}{3.35 \times 10^{12}} \approx 590\text{ FLOPs/byte}$
* ***Arithmetic Intensity* de Camada Linear ($I_{\text{GEMM}}$):**
  Para uma *GEMM* $Y = XW$ com $T_{\text{batch}}$ *tokens* e matriz de pesos $W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$ em $b_{\text{w}}$ bytes/elemento:
  $$I_{\text{GEMM}} = \frac{2 \cdot T_{\text{batch}} \cdot d_{\text{in}} \cdot d_{\text{out}}}{b_{\text{w}} \cdot d_{\text{in}} \cdot d_{\text{out}} + b_{\text{act}} \cdot T_{\text{batch}} (d_{\text{in}} + d_{\text{out}})} \approx \frac{2 \cdot T_{\text{batch}}}{b_{\text{w}}}\quad (\text{quando } d \gg T_{\text{batch}})$$

Em *BF16* ($b_{\text{w}} = 2$ bytes):
* ***Decode* Puro ($B_{\text{dec}} = 32$):** $I_{\text{GEMM}} \approx 32\text{ FLOPs/byte}$. Os *Tensor Cores* ficam em **$\sim 10.8\%$ de utilização** ($32 / 295$); a GPU gasta ~89% de seu orçamento de ciclos travada esperando buscas de pesos na *HBM*!
* ***Batch* Misto ($32\text{ decode} + 256\text{ prefill chunk} = 288\text{ tokens}$):** $I_{\text{GEMM}} \approx 288\text{ FLOPs/byte} \approx I_{\text{ridge}}$.

Como as matrizes de pesos $W$ de formato `[d_in, d_out]` já são transmitidas da *HBM* para a *SRAM*/registradores *on-chip* uma vez por passo de *forward* para os 32 *tokens* de *decode*, processar $256$ *tokens* extras de *prefill* **reutiliza exatamente esses mesmos pesos já buscados em *SRAM*/registradores**. Conceitualmente, uma vez que `W` é carregado no *chip*, multiplicar `[288, d_in] @ [d_in, d_out]` leva quase o mesmo tempo de relógio que `[32, d_in] @ [d_in, d_out]` até que a GPU atinja seu teto de computação (`I_ridge`). Portanto, adicionar $256$ *tokens* de *prefill* satura *Tensor Cores* que estariam ociosos enquanto adiciona latência marginal mínima ao passo — criando um **escalonamento saturado em computação ("livre de travamentos")** onde o *ITL* permanece limitado (ex.: $30$–$55\text{ ms}$) em todas as iterações!

> [!TIP]
> **Ajustando `max_num_batched_tokens`:**
> * Definir `max_num_batched_tokens` próximo ao *ridge point* do hardware ($256$–$512$ para *BF16*, $512$–$1024$ para *FP8* na H100) gera o melhor **ponto de *Pareto* entre *ITL* e *TTFT*** para *serving* interativo sensível à latência.
> * Definir orçamentos maiores ($2048$–$8192$) aumenta o *throughput* de *prefill* (menos passadas de leitura de pesos ao longo de um *prompt* longo) ao custo de um *ITL* em regime permanente mais alto por passo de *chunk*.

---

## 3. Implicações de Memória e *Kernels* de Atenção

Misturar *tokens* de *decode* (em que cada um atende 1 *query* contra $S_i$ *tokens* *KV* passados) e *chunks* parciais de *prefill* (que atendem $c$ *queries* contra $S_{\text{prefix}} + c$ *tokens* *KV*) dentro de um **único *forward pass*** impõe restrições não triviais de formato de tensor e de *kernels*.

### 3.1 Projeções Lineares vs. Divisão da Atenção

1. ***QKV*, *Output Projection*, *MLP*, *RMSNorm*, *Residual Add* (Independentes de *Token*):**
   Esses operadores agem de maneira idêntica sobre todo *token*, independentemente de ter vindo de um *chunk* de *prefill* ou de uma sequência de *decode*. Em vez de fazer *padding* das sequências em um tensor PyTorch 3D `[B, max_seq_len, d_model]` (que desperdiça computação e memória com zeros de `<pad>`), o *engine* empacota todos os *tokens* ativos ponta a ponta em uma matriz *ragged* 2D de formato `[T_batch, d_model]` e executa **uma *GEMM* fusionada** — maximizando a eficiência de *tiles* dos *Tensor Cores* (*MMA tiles* `128x256`).
2. ***RoPE* (*Rotary Position Embeddings*):**
   O *RoPE* depende do `position_id` exato de cada *token* (ex.: um *token* de *decode* na posição $4{,}091$, ou um 3º *chunk* de *prefill* cobrindo as posições $[1024, 1535]$). Como os *tokens* são achatados em `[T_batch, d_model]`, o *kernel* fusionado de *RoPE* indexa um *array* paralelo 1D de metadados `positions[T_batch]` para aplicar o ângulo de rotação correto a cada linha.
3. ***Self-Attention* (Dependente de Sequência — Precisa Lidar com $L_q \neq L_{kv}$ Assimétrico):**
   Diferente do *prefill* inicial sem *chunking* (onde $L_q = L_{kv}$) ou do *decode* puro (onde $L_q = 1, L_{kv} = S$), um **passo de *chunked prefill*** tem:
   $$L_q = c \quad \text{e} \quad L_{kv} = S_{\text{prefix}} + c \quad (\text{com } S_{\text{prefix}} > 0\text{ para } \text{chunk} \ge 2)$$

### 3.2 Deslocamento da Máscara Causal com `q_seqlen < kv_seqlen`

No *Chunk* 2 de um *prompt* de 2048 *tokens* com tamanho de *chunk* $512$:
* Os *tokens* $[0, 511]$ já foram gravados em blocos físicos *KV* durante o *Chunk* 1.
* O *Chunk* 2 passa *tokens* de *query* $[512, 1023]$ ($L_q = 512$) e atende sobre as posições *KV* $[0, 1023]$ ($L_{kv} = 1024$).
* O índice de *query* $q_{\text{local}} \in [0, 511]$ corresponde à posição absoluta da sequência $p = S_{\text{prefix}} + q_{\text{local}} = 512 + q_{\text{local}}$.
* No PyTorch padrão, `torch.tril(torch.ones(512, 1024))` alinha a diagonal no **canto superior esquerdo (*top-left*)** (`k <= q_local`), o que restringiria o primeiro *token* do *Chunk* 2 ($q_{\text{local}} = 0$) a enxergar apenas a posição *KV* `0` e o cegaria para `[1..511]`! Em vez disso, a **máscara causal** precisa permitir que a *query* $q_{\text{local}}$ atenda a todas as posições *KV* $k \in [0, S_{\text{prefix}} + q_{\text{local}}]$ — ou seja, **mascaramento causal alinhado ao canto inferior direito (*bottom-right aligned*)** (padrão no FlashAttention-2/3 via `causal=True` quando `q_len <= kv_len`, onde a diagonal se desloca à direita em `kv_len - q_len`).

### 3.3 Semântica *Write-Before-Read* do *KV Cache* e Despacho de *Kernels*

Antes de a atenção executar na camada $l$, os recém-projetados $K_{\text{new}}, V_{\text{new}}$ tanto para os *tokens* de *decode* quanto para os *tokens* do *chunk* de *prefill* são espalhados em seus blocos físicos pré-alocados do *PagedAttention* por meio de um *kernel* fusionado `reshape_and_cache` (usando `slot_mapping[T_batch]`).

Para a fase de atenção em si, os *engines* usam uma de duas estratégias de *kernel*:
* **Estratégia A — Despacho de Atenção Dividida (vLLM v0 / TensorRT-LLM):**
  Divide a saída da projeção *QKV* ao longo da dimensão de *tokens* em `prefill_qkv` e `decode_qkv`:
  * Roteia `decode_qkv` ($L_q = 1$) para ***PagedAttention*** (otimizado para *split-K* / redução em nível de *warp* sobre $L_{kv}$ alto com $L_q = 1$).
  * Roteia `prefill_qkv` ($L_q > 1$) para ***FlashAttention Varlen* (`flash_attn_varlen_func` com `block_table`)** ou ***Chunked Paged FlashAttention***, lendo *chunks* anteriores diretamente de blocos *KV* paginados.
  * Concatena as saídas de volta em $[T_{\text{batch}}, d_{\text{model}}]$ antes da *GEMM* da projeção $O$.
* **Estratégia B — *Ragged Paged Attention* Unificada (*FlashInfer* / *Kernel* Unificado do *FlashAttention-3*):**
  Trata *decode* ($L_q = 1$) e *chunks* de *prefill* ($L_q = c$) uniformemente via um **descritor de *query* *ragged* indexado por *CSR*** (`qo_indptr`, `kv_indptr`, `kv_page_indices`, `kv_last_page_len`). Um único *kernel* unificado (ou escalonador persistente de *CTAs* no *FlashInfer*) agrupa *tiles* de *decode* com $L_q$ pequeno e *tiles* de *prefill* com $L_q$ grande de forma limpa, evitando cópias extras de divisão/concatenação na memória e *overhead* de lançamento de *kernels* CUDA.

### 3.4 *Overhead* de Memória e *Trade-offs* do *Chunked Prefill*

1. **Redução da Memória de Ativação:**
   Um *prefill* sem *chunking* de $32\text{K}$ *tokens* materializa ativações intermediárias de *MLP*/norma/residual de formato $[32768, d_{\text{ffn}}]$ — que para Llama-3-70B ($d_{\text{ffn}} = 28{,}672$, *BF16*) consome $\sim 1.88\text{ GB}$ por *buffer* de ativação (múltiplos GBs de pico!). Fatiar em $T_{\text{budget}} = 512$ limita o pico de memória de ativação a $[512, 28672] \approx 29\text{ MB}$ (**pegada de ativação $64\times$ menor**), liberando *VRAM* para mais blocos de *KV cache*.
2. **Amplificação de Leitura *KV* (Leituras Repetidas de Prefixo):**
   Observe o custo sutil de fatiar um *prompt* longo de $N$ *tokens* em $K = N / c$ *chunks*:
   * O *Chunk* 1 escreve $c$ *tokens* *KV* e lê $c$ *tokens* *KV*.
   * O *Chunk* 2 lê $2c$ *tokens* *KV* (relendo o *KV* do *Chunk* 1 da *HBM*!).
   * O *Chunk* $K$ lê $K \cdot c = N$ *tokens* *KV*.
   O total de *bytes* do *KV cache* lidos da *HBM* ao longo de todos os $K$ *chunks* é:
   $$\text{KV\_Bytes\_Read} \propto \sum_{k=1}^{K} k \cdot c = \frac{K(K+1)}{2} c = \frac{N(N+c)}{2c}$$
   Com $N = 32{,}768$ e $c = 512$ ($K = 64$), o *kernel* de atenção lê os blocos *KV* do *Chunk* 1 $64$ vezes em vez de $1$ vez! Em contextos extremos ($>64\text{K}$), tamanhos pequenos de *chunk* ($c = 256$) deslocam a atenção de *compute-bound* para *HBM-bandwidth-bound*. Escalonadores de produção contra-atacam isso escalando dinamicamente o tamanho dos *chunks* para cima quando não há requisições de *decode* esperando ou quando $S_{\text{prefix}}$ é grande (***Adaptive Chunk Sizing***).
3. **Atraso do Primeiro *Token* (*Trade-off* de *TTFT* do *Chunked Prefill*):**
   Um *prompt* de $16\text{K}$ *tokens* não consegue emitir seu primeiro *token* até que seu *último* *chunk* conclua. Se a concorrência de *decode* $B_{\text{dec}}$ for alta e $T_{\text{budget}}$ for pequeno, $T_{\text{rem}}$ encolhe, esticando o *TTFT* do *prompt* por mais iterações.

---

## 4. Fluxograma de Montagem de *Batch* Misto

```mermaid
flowchart TD
    Start["Tick do Escalonador (Iteração t)"] --> Init["Define remaining_budget = max_num_batched_tokens"]
    Init --> DecLoop["Itera Requisições de Decode Ativas"]
    DecLoop --> CheckDec{"Decode cabe em remaining_budget?"}
    CheckDec -->|"Sim"| AddDec["Anexa 1 token por req de decode; remaining_budget -= 1"]
    CheckDec -->|"Não (Orçamento Cheio)"| Preempt["Adia / Aplica preempção aos decodes restantes para o próximo tick"]
    AddDec --> PrefillCheck{"remaining_budget > 0 E existem prefills em waiting/chunked?"}
    Preempt --> PrefillCheck
    PrefillCheck -->|"Não"| Assemble["Monta Batch Ragged (T_batch <= max_num_batched_tokens)"]
    PrefillCheck -->|"Sim"| Slice["chunk = min(remaining_budget, req.num_prompt_tokens - req.num_computed_tokens)"]
    Slice --> AddPref["Anexa 'chunk' tokens (posições: computed .. computed+chunk-1); remaining_budget -= chunk"]
    AddPref --> UpdateProg["req.num_computed_tokens += chunk (Emite logit só se for o chunk final)"]
    UpdateProg --> PrefillCheck
    Assemble --> Linear["Kernel Unificado QKV + RoPE + Escrita no Paged KV"]
    Linear --> AttnDispatch{"Despacho de Atenção"}
    AttnDispatch -->|"q_len == 1 (Decode)"| PagedAttn["PagedAttention (Atende sobre 0..S)"]
    AttnDispatch -->|"q_len > 1 (Chunk de Prefill)"| FlashVarlen["Varlen Paged FlashAttention (Máscara Causal Bottom-Right sobre 0..prefix+chunk)"]
    PagedAttn --> PostAttn["Concatena Saídas -> O-Proj Unificada + MLP -> Amostra Próximos Tokens"]
    FlashVarlen --> PostAttn
```

---

## 5. Comparação de Linha do Tempo: *Prefill* Sem *Chunking* vs. *Chunked Prefill*

O diagrama abaixo contrasta dois clientes concorrentes: **Cliente A** (já decodificando *tokens* $t_1, t_2, t_3, \dots$ suavemente a $30\text{ ms}$ de *ITL*) e **Cliente B** (submetendo um *prompt* pesado de $8{,}192$ *tokens* em $t = 30\text{ ms}$).

```mermaid
sequenceDiagram
    participant ClientA as "Cliente Decode A (Streaming)"
    participant ClientB as "Cliente Prefill B (8192 tokens)"
    participant Unchunked as "Escalonador Ingênuo Sem Chunking"
    participant Chunked as "Escalonador Chunked Prefill (Budget 512)"

    Note over ClientA,Unchunked: Cenário 1: Prefill Sem Chunking (Travamento de Geração)
    Unchunked-->>ClientA: t=30ms Token 1 (ITL = 30ms)
    ClientB->>Unchunked: t=35ms Submete prompt de 8192 tokens
    Unchunked->>Unchunked: Executa prefill completo de 8192 tokens monopolizando GPU (~900ms)
    Note over ClientA: Cliente A TRAVADO por ~900ms (pico de ITL 30x!)
    Unchunked-->>ClientB: t=935ms Primeiro Token (TTFT = 900ms)
    Unchunked-->>ClientA: t=965ms Token 2 (ITL = 935ms!)

    Note over ClientA,Chunked: Cenário 2: Chunked Prefill (ITL Limitado Suave)
    Chunked-->>ClientA: t=30ms Token 1 (ITL = 30ms)
    ClientB->>Chunked: t=35ms Submete prompt de 8192 tokens (16 chunks de ~511)
    loop Cada Iteração de ~45ms (16 Passos)
        Chunked->>Chunked: Forward Batch = 1 Decode (A) + 511 Prefill Chunk (B)
        Chunked-->>ClientA: Emite próximo token suavemente (ITL ~ 45ms!)
    end
    Chunked-->>ClientB: t=755ms Chunk final termina -> Primeiro Token (TTFT ~ 720ms, 0 travamentos)
```

---

## Navegação

* [← Anterior: *Prefix Caching*](./01-context-reuse-prefix-caching.md)
* [Visão Geral do Estágio 5](./README.md)
* [Próximo: Quantização de *KV Cache* →](./03-state-compression-kv-quantization.md)
