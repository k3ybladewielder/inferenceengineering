# 02. Matemática do *KV Cache*

[← 01. Anatomia das Fases de Inferência](./01-inference-phase-anatomy-prefill-vs-decode.md) | [Visão Geral do Estágio 3](./README.md) | [Próximo: 03. Memória de Atenção e Contextos Longos →](./03-attention-memory-and-long-contexts.md)

À medida que um modelo de linguagem gera uma resposta longa, ele precisa se lembrar de cada palavra anterior sem reler toda a conversa do zero a cada passo. Este documento deriva as fórmulas exatas de memória por trás desse *buffer* de memória e compara os designs de atenção usados por modelos modernos para evitar que ele esgote a memória da GPU.

---

## Conceitos e Terminologia Central

Cada conceito abaixo é ordenado de modo que definições posteriores dependam apenas das anteriores:

* ***Token* e Comprimento de Contexto ($S$):** Um *token* é a unidade básica de texto (palavra ou subpalavra) processada por um modelo; **comprimento de contexto ($S$)** é o número total de *tokens* em uma sequência ($S_{\text{prompt}} + S_{\text{generated}}$).
* **Transformer e Camadas ($n_{\text{layers}}$):** Uma rede neural construída a partir de $n_{\text{layers}}$ blocos empilhados, cada um contendo uma subcamada de *Self-Attention* e uma *Feed-Forward Network*.
* **Estado Oculto ($x_t$) e Dimensão do Modelo ($d_{\text{model}}$):** O vetor de comprimento $d_{\text{model}}$ que representa o *token* $t$ à medida que ele flui de uma camada para a seguinte.
* ***Query* ($Q$), *Key* ($K$), *Value* ($V$) e Dimensão da Cabeça ($d_{\text{head}}$):** Dentro da *Self-Attention*, $x_t$ é multiplicado por matrizes de pesos aprendidas ($W_Q, W_K, W_V$) para criar vetores ***Query*** (o que o *token* $t$ procura), ***Key*** (o que cada *token* anuncia) e ***Value*** (qual conteúdo cada *token* repassa), divididos entre **cabeças (*heads*)** paralelas de atenção de largura $d_{\text{head}}$.
* ***Causal Self-Attention* e *Softmax*:** A atenção compara uma *Query* $q_t$ contra todas as *Keys* passadas e atuais $K_{1:t}$, divide por $\sqrt{d_{\text{head}}}$, aplica *softmax* (transformando pontuações brutas em pesos positivos que somam $1$) e faz uma soma ponderada dos *Values* $V_{1:t}$. O **mascaramento causal** impede o *token* $i$ de atender a *tokens* futuros $> i$.
* ***Prefill* vs. *Decode*:** *Prefill* processa todos os *tokens* do *prompt* em paralelo em uma passagem; *Decode* gera um novo *token* por passo, alimentando cada novo *token* de volta como entrada.
* **HBM (*High Bandwidth Memory*, ex.: HBM3) e VRAM:** A memória principal fora do chip da GPU (frequentemente chamada de VRAM; ex.: 80 GB em uma NVIDIA H100) que armazena pesos do modelo, ativações e tensores em cache.
* ***KV (Key-Value) Cache*:** Vetores *Key* e *Value* armazenados $(k_i, v_i)$ salvos na HBM da GPU para todos os *tokens* processados anteriormente, de modo que o *Decode* projete apenas o único *token* mais recente em vez de recomputar $K_{1:t}, V_{1:t}$ do zero (o que transformaria o trabalho total $O(S^2)$ em $O(S^3)$).
* **Precisão Numérica ($b$ bytes/param: FP32, BF16, FP16, FP8, INT8):** Tamanho de armazenamento por número: **FP32** (4 bytes), **BF16 / FP16** (2 bytes), **FP8** (1 byte; E4M3 e E5M2 são *layouts* de bits de ponto flutuante de 8 bits) e **INT8** (inteiro de 1 byte).
* **Unidades Binárias vs. Decimais (KiB/MiB/GiB vs. KB/MB/GB) e ECC:** Unidades binárias usam potências de $2$ ($1\text{ KiB} = 1.024\text{ B}$, $1\text{ MiB} = 2^{20}\text{ B}$, $1\text{ GiB} = 2^{30}\text{ B}$); unidades decimais usam potências de $10$ ($1\text{ GB} = 10^9\text{ B}$). **ECC (*Error-Correcting Code*)** reserva uma pequena porção da VRAM para detectar e reparar erros de bits de memória em hardware.
* **MHA, MQA e GQA (Variantes de Compartilhamento de Cabeças de Atenção):**
  * **MHA (*Multi-Head Attention*):** Cada cabeça *Query* tem sua própria cabeça *Key* e *Value* dedicada ($n_{\text{kv\_heads}} = n_{\text{q\_heads}}$).
  * **MQA (*Multi-Query Attention*):** Todas as cabeças *Query* compartilham uma única cabeça *Key* e uma única cabeça *Value* ($n_{\text{kv\_heads}} = 1$).
  * **GQA (*Grouped-Query Attention*):** Cabeças *Query* são divididas em $n_{\text{kv\_heads}}$ grupos, onde cada grupo de $G = n_{\text{q\_heads}} / n_{\text{kv\_heads}}$ cabeças *Query* compartilha uma cabeça *Key* e *Value*.
* ***Tensor Parallelism* (TP) e *TP Ranks*:** Dividir camadas do modelo entre múltiplas GPUs (chamadas *ranks*); se $\text{TP} > n_{\text{kv\_heads}}$, as cabeças KV precisam ser duplicadas entre os *ranks* em vez de particionadas de forma limpa.
* **Projeção de Baixo Posto (*Low-Rank Projection*) e Vetor Latente ($c_t^{KV}$):** Comprimir um vetor de alta dimensão em um vetor intermediário compacto ("latente") de tamanho $d_c \ll n_h d_h$ através de uma matriz de subprojeção (*down-projection*), depois expandindo de volta quando necessário.
* **RoPE (*Rotary Position Embedding*):** Uma codificação que injeta a posição $t$ do *token* multiplicando vetores *Query* e *Key* por uma matriz de rotação 2D dependente da posição $R_t$.
* **MLA (*Multi-Head Latent Attention*) e Absorção Matricial (*Matrix Absorption*):** Mecanismo de atenção do DeepSeek que comprime conjuntamente $K$ e $V$ em um vetor latente $c_t^{KV}$ mais uma pequena **chave RoPE desacoplada (*decoupled RoPE key*)** $k_t^R$. Durante o *Decode*, a **absorção matricial** usa associatividade matricial para dobrar as matrizes de superprojeção ($W^{UK}, W^{UV}$) dentro de $W_Q$ e $W_O$ para que tensores completos $K^C, V^C$ nunca precisem ser materializados na HBM.
* **Contexto CUDA e *Workspace* de Ativações:** Memória base da GPU reservada pelo *driver*/*runtime* NVIDIA CUDA e *buffers* temporários de rascunho usados durante a execução da camada.

---

## 1. Por que o *KV Cache* Existe: Trocando Memória por Computação Quadrática

Na *causal self-attention*, uma sequência de comprimento $t$ exige que cada vetor *query* $q_t$ atenda sobre todas as *keys* passadas e atuais $k_1, \dots, k_t$ e *values* $v_1, \dots, v_t$:

$$\text{Attention}(q_t, K_{1:t}, V_{1:t}) = \text{softmax}\!\left(\frac{q_t K_{1:t}^T}{\sqrt{d_{\text{head}}}}\right) V_{1:t}$$

Pense no que acontece em um *loop* de geração PyTorch ingênuo sem *caching*: a cada passo $t$, você concatena o novo *token* na sequência `tokens = torch.cat([tokens, next_token], dim=1)` e chama `model(tokens)` sobre todo o histórico `1..t`. Isso força o modelo a reexecutar as projeções lineares $K_{1:t} = X_{1:t} W_K$ e $V_{1:t} = X_{1:t} W_V$ através de todos os $t$ *tokens* precedentes em cada único passo — transformando um processo de geração total $O(S^2)$ em computação $O(S^3)$.

Como o mascaramento causal garante que o estado oculto $x_i$ (para $i < t$) nunca depende de *tokens* futuros $x_{i+1}, \dots, x_t$, seu vetor *Key* projetado $k_i$ e seu vetor *Value* $v_i$ são **matematicamente imutáveis** uma vez computados durante o *Prefill* ou um passo anterior de *Decode*. Ao salvar $(k_i, v_i)$ em um tensor persistente na HBM da GPU — o ***KV Cache*** — e anexar apenas a fatia do novo *token* `(k_t, v_t)` a cada passo, o *Decode* projeta apenas 1 *token* (`[B, 1, d_model] @ [d_model, d_kv]`) em vez de $t$ *tokens*. Isso reduz o trabalho de projeção por passo de $O(t)$ para $O(1)$, trocando **capacidade de VRAM e largura de banda de leitura na HBM** por economias massivas de FLOPs.

---

## 2. Equação Exata de Memória do *KV Cache*

No PyTorch, o *KV Cache* para uma única camada Transformer é um par de tensores `(K_cache, V_cache)`, cada um com forma `[B, n_kv_heads, S, d_head]`. Para um Transformer *decoder-only* padrão com $n_{\text{layers}}$ blocos, $n_{\text{kv\_heads}}$ cabeças de atenção *Key-Value* por camada, dimensão de cabeça $d_{\text{head}}$ e precisão numérica de $b$ bytes por parâmetro ($\text{bytes\_per\_param}$), a memória exata de *KV Cache* necessária por *token* é:

$$\text{Bytes por Token} = 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_param}$$

Cada fator tem um significado físico exato:
* **$2$**: Armazena dois tensores distintos por *token* por camada — um tensor ***Key* ($K$)** e um tensor ***Value* ($V$)**.
* **$n_{\text{layers}}$**: Cada camada Transformer mantém suas próprias matrizes independentes de projeção de atenção ($W_K^{(l)}, W_V^{(l)}$) e portanto seu próprio estado KV.
* **$n_{\text{kv\_heads}} \times d_{\text{head}}$**: Largura oculta total da projeção $K$ (ou $V$) por *token* por camada. Crucialmente, isso depende de $n_{\text{kv\_heads}}$, **não** de $n_{\text{q\_heads}}$ ou $d_{\text{model}}$.
* **$\text{bytes\_per\_param}$ ($b$)**: $2$ bytes para BF16/FP16, $1$ byte para FP8 (E4M3/E5M2) ou INT8 (ignorando pequenos fatores de escala por cabeça/por *token*), ou $4$ bytes para FP32.

Para um *batch* de $B$ sequências ativas, cada uma com comprimento total de contexto $S = S_{\text{prompt}} + S_{\text{generated}}$, a alocação total do *KV Cache* é:

$$\text{Total de Bytes do KV Cache} = B \times S \times 2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_param}$$

*(Nota de engenharia sobre unidades: Capacidades de memória em hardware como "H100 de 80 GB" são comercializadas em GB decimais ($10^9$ B) ou equivalem na verdade a $80\text{ GiB}$ na SXM5 ($80 \times 2^{30} \approx 85{,}9\text{ GB}$, embora ~79,1–79,6 GiB sejam utilizáveis após reserva de ECC/driver). Como comprimentos de tokens são potências de dois ($8\text{k} = 8.192$, $32\text{k} = 32.768$, $128\text{k} = 131.072$), relatamos tanto **GiB** binário exato ($2^{30}$ B) quanto **GB** decimal ($10^9$ B) nos exemplos trabalhados.)*

---

## 3. Evolução Arquitetural: MHA, MQA, GQA e MLA

Como o tamanho do *KV Cache* escala linearmente com $n_{\text{kv\_heads}} \times d_{\text{head}}$, arquiteturas modernas de *LLM* comprimem agressivamente a dimensão KV mantendo rica a dimensão *Query*.

### 3.1 *Multi-Head Attention* (MHA)
* **Design:** Usado no GPT-3, Llama-1 e Llama-2 7B/13B. Toda cabeça *Query* tem sua própria cabeça *Key* e *Value* dedicada:
  $$n_{\text{kv\_heads}} = n_{\text{q\_heads}}, \quad d_{\text{kv}} = n_{\text{q\_heads}} \cdot d_{\text{head}} = d_{\text{model}}$$
* **Impacto:** Máxima flexibilidade representacional, mas *KV Cache* catastroficamente grande por *token*. Para um modelo da classe 70B ($n_{\text{layers}}=80, n_h=64, d_h=128$), MHA consome **$2{,}5\text{ MiB}$ por *token***, limitando a concorrência a apenas algumas requisições por GPU.

### 3.2 *Multi-Query Attention* (MQA)
* **Design:** Introduzido por Shazeer (2019) e usado no Falcon-40B/180B e PaLM. Todas as $n_{\text{q\_heads}}$ cabeças *Query* compartilham uma **única** cabeça *Key* e uma **única** cabeça *Value*:
  $$n_{\text{kv\_heads}} = 1$$
* **Impacto:** Encolhe o tamanho do *KV Cache* e a largura de banda HBM da atenção no *decode* por um fator de $n_{\text{q\_heads}}$ (ex.: **redução de 32x a 64x**).
* ***Trade-off*:** Pode exibir leve degradação de qualidade ou instabilidade de treinamento em escala de fronteira em comparação ao MHA, e restringe o *Tensor Parallelism* (se $\text{TP} > n_{\text{kv\_heads}}$, a única cabeça KV precisa ser replicada entre os *ranks* TP em vez de dividida em *shards*).

### 3.3 *Grouped-Query Attention* (GQA)
* **Design:** Introduzido por Ainslie et al. (2023) e adotado no Llama-2 70B, Llama-3 (8B/70B/405B), Mistral e Qwen2.5. Cabeças *Query* são particionadas em $n_{\text{kv\_heads}}$ grupos, onde cada cabeça KV atende um grupo de $G = n_{\text{q\_heads}} / n_{\text{kv\_heads}}$ cabeças *Query*:
  $$1 < n_{\text{kv\_heads}} < n_{\text{q\_heads}}, \quad \text{Fator de Compressão} = G = \frac{n_{\text{q\_heads}}}{n_{\text{kv\_heads}}}$$
  Em termos de PyTorch, o *KV Cache* armazena apenas `n_kv_heads` fatias na HBM, e o *kernel* de atenção transmite (*broadcast*) cada cabeça *Key/Value* para suas $G$ cabeças *Query* pareadas em tempo real dentro da SRAM rápida *on-chip* — nunca materializando um tensor duplicado `n_q_heads` na HBM.
* **Impacto:** Alcança qualidade de modelo próxima ao MHA enquanto encolhe o *KV Cache* em $4\times$ a $8\times$ (ex.: $n_{\text{kv\_heads}} = 8$ permite *sharding* limpo em até $8$ GPUs sob ***Tensor Parallelism*** ($\text{TP}=8$), onde cada GPU possui $1$ cabeça KV e $n_q/8$ cabeças *Query* sem replicar *KV caches* entre GPUs).

### 3.4 *Multi-Head Latent Attention* (MLA — DeepSeek-V2 / V3 / R1)
* **Design:** Introduzido no DeepSeek-V2 e escalado no DeepSeek-V3/R1 (671B MoE). Em vez de projetar tensores $K$ e $V$ separados por cabeça e armazená-los em cache, o MLA realiza **compressão conjunta de baixo posto (*low-rank*) de KV** em um único vetor latente compacto $c_t^{KV} \in \mathbb{R}^{d_c}$ (onde $d_c \ll n_h d_h$, ex.: $d_c = 512$ vs. $128 \times 128 = 16.384$):
  $$c_t^{KV} = x_t W^{DKV}, \quad K_t^C = c_t^{KV} W^{UK}, \quad V_t^C = c_t^{KV} W^{UV}$$
  Aqui $W^{DKV}$ é uma matriz de subprojeção que comprime $x_t$ no vetor latente de $512$ elementos, e $W^{UK}, W^{UV}$ são matrizes de superprojeção que o expandem de volta em *Keys* e *Values* completos por cabeça.
* **RoPE Desacoplado (*Decoupled RoPE*):** *Rotary Position Embeddings* (RoPE) injetam uma matriz de rotação dependente da posição $R_t$ entre $q_t$ e $k_t$ ($q_t R_t K_j^T$). Se RoPE fosse aplicado diretamente a $K_t^C = c_t^{KV} W^{UK}$, a rotação dependente da posição $R_t$ ficaria *entre* $W^{UK}$ e $W_Q$, impedindo que mesclássemos $W^{UK}$ em $W_Q$ antecipadamente. O MLA resolve isso dividindo tanto *Queries* quanto *Keys* em uma parte de **conteúdo** livre de posição ($C$) e uma pequena chave **RoPE desacoplada** compartilhada $k_t^R = \text{RoPE}(x_t W^{KR}) \in \mathbb{R}^{d_h^R}$ (ex.: $d_h^R = 64$, transmitida a todas as cabeças *query*), e concatenando-as:
  $$q_t = [q_t^C;\; q_t^R], \quad k_t = [K_t^C;\; k_t^R]$$
* **Bytes Exatos por *Token* do *KV Cache* MLA:** Durante a inferência, armazenamos em cache **apenas** o vetor latente comprimido $c_t^{KV}$ e a chave RoPE desacoplada $k_t^R$ (nunca os descomprimidos $K_t^C, V_t^C$!):
  $$\text{Bytes por Token}_{\text{MLA}} = n_{\text{layers}} \times (d_c + d_h^R) \times \text{bytes\_per\_param}$$
  *(Note que **não há fator de 2** porque $c_t^{KV}$ gera conjuntamente tanto $K^C$ quanto $V^C$!)*
* **Truque de Absorção Matricial na Inferência:** Durante o *Decode*, o MLA evita materializar $K^C = c^{KV} W^{UK}$ e $V^C = c^{KV} W^{UV}$ na HBM explorando a propriedade associativa da multiplicação de matrizes — $(AB)C = A(BC)$:
  $$(q_t^C) (c_j^{KV} W^{UK})^T = \underbrace{(q_t^C (W^{UK})^T)}_{\text{absorvido na Query}} (c_j^{KV})^T$$
  Como $q_t^C$ é um único vetor de *decode*, multiplicá-lo por $(W^{UK})^T$ uma vez antes do *loop* de atenção permite que o *kernel* faça o produto escalar diretamente contra as entradas comprimidas $c_j^{KV}$ na HBM. Da mesma forma, $W^{UV}$ é absorvido na projeção de saída $W^O$. Consequentemente, o *kernel* de atenção do *decode* lê **apenas $d_c + d_h^R = 576$ escalares por *token* por camada** da HBM — alcançando uma pegada de *KV Cache* menor que GQA enquanto iguala ou supera a qualidade do MHA completo de 128 cabeças.

```mermaid
flowchart LR
    X["Estado Oculto de Entrada x_t (1 x d_model)"] --> MHA["MHA: K, V cada (n_q x d_head) -> Cache 2 * n_q * d_head"]
    X --> GQA["GQA: K, V cada (n_kv x d_head), G = n_q/n_kv -> Cache 2 * n_kv * d_head"]
    X --> MQA["MQA: K, V cada (1 x d_head) -> Cache 2 * d_head"]
    X --> MLA["MLA: Latente Conjunto c_KV (d_c) + Chave RoPE k_R (d_h_R) -> Cache d_c + d_h_R"]
```

---

## 4. Mecânica de Leitura/Anexação Autorregressiva do *KV Cache*

Durante o passo de *Decode* $t$ (quando a sequência já tem $S = S_p + t - 1$ *tokens* em cache), toda camada Transformer executa um ciclo de vida estrito **anexar-então-ler (*append-then-read*)** em seu *buffer* de *KV Cache*:

```mermaid
sequenceDiagram
    participant Tok as "Token de Decode x_t"
    participant Proj as "Camadas Lineares QKV"
    participant HBM as "KV Cache na HBM3"
    participant Attn as "Kernel de Atenção"

    Tok->>Proj: Projetar token único (1 x d_model)
    Proj-->>Attn: Saída q_t (n_q x d_head)
    Proj->>HBM: Escrever k_t, v_t no slot de índice S (Anexar 1 token)
    HBM->>Attn: Transmitir todos K_0..S e V_0..S da HBM (Ler S + 1 tokens)
    Attn->>Attn: Computar pontuações q_t * K_0..S^T / sqrt(d_h) e softmax
    Attn->>Attn: Acumular soma ponderada sobre V_0..S
    Attn-->>Tok: Vetor de contexto de saída (n_q x d_head) -> O_proj
```

Observe a assimetria: no passo $t$, apenas **1 *token*** é escrito no *KV Cache*, enquanto **$S + 1$ *tokens*** precisam ser lidos da HBM através de cada camada. Quando $S$ atinge $32\text{k}\text{--}128\text{k}$, transmitir o *KV Cache* domina a largura de banda HBM.

---

## 5. Comparações Numéricas Trabalhadas (Contextos de 8k, 32k, 128k)

Vamos computar as pegadas exatas de *KV Cache* em BF16 ($b = 2$ bytes) em quatro configurações de referência:

1. **Llama-3 8B (GQA):** $n_{\text{layers}}=32,\; n_{\text{q}}=32,\; n_{\text{kv}}=8,\; d_{\text{head}}=128$, pesos estáticos BF16 $\approx 16{,}06\text{ GB}$ ($14{,}96\text{ GiB}$).
2. **Llama-3 8B (MHA Hipotético):** Mesma arquitetura com $n_{\text{kv}}=32$ (para comparação).
3. **Llama-3 70B (GQA):** $n_{\text{layers}}=80,\; n_{\text{q}}=64,\; n_{\text{kv}}=8,\; d_{\text{head}}=128$, pesos estáticos BF16 $\approx 141{,}1\text{ GB}$ ($131{,}4\text{ GiB}$).
4. **Llama-3 70B (MHA Hipotético):** Mesma arquitetura com $n_{\text{kv}}=64$ (para comparação).
5. **DeepSeek-V3 / R1 (MLA):** $n_{\text{layers}}=61,\; n_{\text{q}}=128,\; d_c=512,\; d_h^R=64$, pesos totais $671\text{B}$ ($\sim 1.342\text{ GB}$ BF16 / $671\text{ GB}$ FP8).

### 5.1 Bytes Exatos por *Token* (BF16, $b = 2$)

* **Llama-3 8B (MHA Hipotético):**
  $$2 \times 32 \times 32 \times 128 \times 2 = 524.288\text{ B/tok} = 512{,}0\text{ KiB/tok} = 0{,}524\text{ MB/tok}$$
* **Llama-3 8B (GQA Real, $G=4$):**
  $$2 \times 32 \times 8 \times 128 \times 2 = 131.072\text{ B/tok} = 128{,}0\text{ KiB/tok} = 0{,}131\text{ MB/tok}$$
* **Llama-3 70B (MHA Hipotético):**
  $$2 \times 80 \times 64 \times 128 \times 2 = 2.621.440\text{ B/tok} = 2.560{,}0\text{ KiB/tok} = 2{,}50\text{ MiB/tok}\; (2{,}621\text{ MB/tok})$$
* **Llama-3 70B (GQA Real, $G=8$):**
  $$2 \times 80 \times 8 \times 128 \times 2 = 327.680\text{ B/tok} = 320{,}0\text{ KiB/tok} = 0{,}328\text{ MB/tok}$$
* **DeepSeek-V3 (MLA):**
  $$61 \times (512 + 64) \times 2 = 70.272\text{ B/tok} = 68{,}625\text{ KiB/tok} = 0{,}0703\text{ MB/tok}$$

*(Compare o MLA do DeepSeek-V3 contra um modelo MHA equivalente de 61 camadas e 128 cabeças com $d_h=128$: $2 \times 61 \times 128 \times 128 \times 2 = 3.997.696\text{ B/tok} \approx 3{,}81\text{ MiB/tok}$. O MLA reduz o KV Cache em **56,9x** — ou **98,2%** — em relação ao MHA de 128 cabeças!)*

### 5.2 Pegada Entre Comprimentos de Contexto ($B = 1$)

| Modelo e Tipo de Atenção | Bytes / *Token* (BF16) | 8k ($8.192$) | 32k ($32.768$) | 128k ($131.072$) |
| :--- | :---: | :---: | :---: | :---: |
| **Llama-3 8B (MHA)** | $512{,}0\text{ KiB}$ | $4{,}00\text{ GiB}$ ($4{,}29\text{ GB}$) | $16{,}00\text{ GiB}$ ($17{,}18\text{ GB}$) | $64{,}00\text{ GiB}$ ($68{,}72\text{ GB}$) |
| **Llama-3 8B (GQA-8)** | $128{,}0\text{ KiB}$ | $1{,}00\text{ GiB}$ ($1{,}07\text{ GB}$) | $4{,}00\text{ GiB}$ ($4{,}29\text{ GB}$) | $16{,}00\text{ GiB}$ ($17{,}18\text{ GB}$) |
| **Llama-3 70B (MHA)** | $2.560{,}0\text{ KiB}$ | $20{,}00\text{ GiB}$ ($21{,}47\text{ GB}$) | $80{,}00\text{ GiB}$ ($85{,}90\text{ GB}$) | $320{,}00\text{ GiB}$ ($343{,}60\text{ GB}$) |
| **Llama-3 70B (GQA-8)** | $320{,}0\text{ KiB}$ | $2{,}50\text{ GiB}$ ($2{,}68\text{ GB}$) | $10{,}00\text{ GiB}$ ($10{,}74\text{ GB}$) | $40{,}00\text{ GiB}$ ($42{,}95\text{ GB}$) |
| **DeepSeek-V3 (MLA)** | $68{,}625\text{ KiB}$ | $0{,}536\text{ GiB}$ ($0{,}58\text{ GB}$) | $2{,}145\text{ GiB}$ ($2{,}30\text{ GB}$) | $8{,}578\text{ GiB}$ ($9{,}21\text{ GB}$) |

### 5.3 Escalonamento Multi-*Batch* ($B = 1, 8, 32, 64$)

Multiplicar pelo *batch size* $B$ expõe por que **a capacidade do *KV Cache* — não os pesos do modelo — dita o dimensionamento de *clusters*** para cargas de trabalho de contexto longo:

| Modelo (KV BF16) | Contexto $S$ | $B = 1$ | $B = 8$ | $B = 32$ | $B = 64$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Llama-3 8B (GQA)** | **8k** | $1{,}00\text{ GiB}$ ($1{,}07\text{ GB}$) | $8{,}00\text{ GiB}$ ($8{,}59\text{ GB}$) | $32{,}00\text{ GiB}$ ($34{,}36\text{ GB}$) | $64{,}00\text{ GiB}$ ($68{,}72\text{ GB}$) |
| **Llama-3 8B (GQA)** | **32k** | $4{,}00\text{ GiB}$ ($4{,}29\text{ GB}$) | $32{,}00\text{ GiB}$ ($34{,}36\text{ GB}$) | $128{,}00\text{ GiB}$ ($137{,}44\text{ GB}$) | $256{,}00\text{ GiB}$ ($274{,}88\text{ GB}$) |
| **Llama-3 8B (GQA)** | **128k** | $16{,}00\text{ GiB}$ ($17{,}18\text{ GB}$) | $128{,}00\text{ GiB}$ ($137{,}44\text{ GB}$) | $512{,}00\text{ GiB}$ ($549{,}76\text{ GB}$) | $1.024{,}0\text{ GiB}$ ($1{,}10\text{ TB}$) |
| **Llama-3 70B (GQA)** | **8k** | $2{,}50\text{ GiB}$ ($2{,}68\text{ GB}$) | $20{,}00\text{ GiB}$ ($21{,}47\text{ GB}$) | $80{,}00\text{ GiB}$ ($85{,}90\text{ GB}$) | $160{,}00\text{ GiB}$ ($171{,}80\text{ GB}$) |
| **Llama-3 70B (GQA)** | **32k** | $10{,}00\text{ GiB}$ ($10{,}74\text{ GB}$) | $80{,}00\text{ GiB}$ ($85{,}90\text{ GB}$) | $320{,}00\text{ GiB}$ ($343{,}60\text{ GB}$) | $640{,}00\text{ GiB}$ ($687{,}19\text{ GB}$) |
| **Llama-3 70B (GQA)** | **128k** | $40{,}00\text{ GiB}$ ($42{,}95\text{ GB}$) | $320{,}00\text{ GiB}$ ($343{,}60\text{ GB}$) | $1.280{,}0\text{ GiB}$ ($1{,}37\text{ TB}$) | $2.560{,}0\text{ GiB}$ ($2{,}75\text{ TB}$) |
| **DeepSeek-V3 (MLA)** | **32k** | $2{,}15\text{ GiB}$ ($2{,}30\text{ GB}$) | $17{,}16\text{ GiB}$ ($18{,}42\text{ GB}$) | $68{,}63\text{ GiB}$ ($73{,}69\text{ GB}$) | $137{,}25\text{ GiB}$ ($147{,}37\text{ GB}$) |
| **DeepSeek-V3 (MLA)** | **128k** | $8{,}58\text{ GiB}$ ($9{,}21\text{ GB}$) | $68{,}63\text{ GiB}$ ($73{,}69\text{ GB}$) | $274{,}50\text{ GiB}$ ($294{,}74\text{ GB}$) | $549{,}00\text{ GiB}$ ($589{,}48\text{ GB}$) |

### 5.4 Consequência Prática de Capacidade em uma H100 de 80 GB

Suponha que implantemos **Llama-3 8B (BF16)** em uma única GPU **H100 80 GB** ($\approx 79{,}2\text{ GiB}$ utilizáveis):
* Pesos estáticos do modelo ocupam $\approx 14{,}96\text{ GiB}$, e contexto CUDA + *workspace* de ativações consomem $\approx 4{,}24\text{ GiB}$, deixando **$\mathbf{60{,}0\text{ GiB}}$** para o *pool* do *KV Cache*.
* **Máximo de Requisições Concorrentes ($B_{\max}$):**
  * Em $S = 8\text{k}$ ($1{,}0\text{ GiB/req}$): $B_{\max} = \mathbf{60\text{ requisições}}$.
  * Em $S = 32\text{k}$ ($4{,}0\text{ GiB/req}$): $B_{\max} = \mathbf{15\text{ requisições}}$.
  * Em $S = 128\text{k}$ ($16{,}0\text{ GiB/req}$): $B_{\max} = \mathbf{3\text{ requisições}}$!
* Sem GQA (se o Llama-3 8B usasse MHA a $16{,}0\text{ GiB}$ por requisição de $32\text{k}$), uma única H100 de 80 GB conseguiria segurar apenas **3 requisições em 32k** e **zero requisições de 128k** ($64\text{ GiB} > 60\text{ GiB}$).

---

**Navegação:** [← 01. Anatomia das Fases de Inferência](./01-inference-phase-anatomy-prefill-vs-decode.md) | [Visão Geral do Estágio 3](./README.md) | [Próximo: 03. Memória de Atenção e Contextos Longos →](./03-attention-memory-and-long-contexts.md)
