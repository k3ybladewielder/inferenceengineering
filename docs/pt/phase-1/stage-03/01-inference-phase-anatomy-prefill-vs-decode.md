# 01. Anatomia das Fases de Inferência: *Prefill* vs. *Decode*

[← Visão Geral do Estágio 3](./README.md) | [Syllabus Completo](../../syllabus.md) | [Próximo: 02. Matemática do KV Cache →](./02-kv-cache-mathematics.md)

Toda requisição a um modelo de linguagem moderno divide-se em duas etapas fisicamente opostas: uma etapa inicial que lê todo o seu *prompt* de uma vez, e um *loop* mais lento que gera sua resposta um pedaço por vez. Entender por que a mesma GPU roda a quase 100% da capacidade de computação na primeira etapa e trava abaixo de 1% na segunda exige começar exatamente pelos blocos básicos de hardware e matemática matricial.

---

## Conceitos e Terminologia Central

Cada termo abaixo é ordenado de modo que definições posteriores dependam apenas das anteriores:

* ***Token*:** A unidade básica de texto (uma palavra, subpalavra ou sinal de pontuação) que um modelo de linguagem lê e escreve. Internamente, cada *token* é mapeado para um vetor de números.
* ***Large Language Model* (*LLM*) e Transformer:** Uma arquitetura de rede neural (o *Transformer*) usada por *LLMs* modernos que processa uma sequência de *tokens* através de camadas empilhadas de *Self-Attention* (comparando *tokens* entre si) e *Feed-Forward Networks* (transformando o vetor de cada *token* independentemente).
* ***Forward Pass*:** Uma passagem completa dos vetores de *tokens* de entrada por todas as camadas da rede neural para computar probabilidades de saída para o próximo *token*.
* **Geração Autorregressiva (*Autoregressive Generation*):** Produzir texto um *token* por vez, onde cada *token* recém-escolhido é anexado à sequência e realimentado no próximo *forward pass* para prever o *token* seguinte.
* **Mascaramento Causal (*Causal Masking*):** Uma regra dentro de Transformers *decoder-only* que garante que a posição de *token* $i$ só possa ler informações das posições $1 \dots i$, nunca de posições futuras $> i$.
* **Projeção Linear, Pesos e Ativações:** Uma projeção linear multiplica uma matriz de *ativações* (vetores temporários por *token* fluindo pelo modelo) por uma matriz de *pesos* aprendida (parâmetros fixos do modelo). Em um Transformer, $W_Q, W_K, W_V, W_O$ são os pesos de projeção da Atenção, e $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ são os pesos de uma **SwiGLU MLP / FFN** (um bloco *Feed-Forward Network* com *gating*).
* ***KV (Key-Value) Cache*:** Vetores intermediários *Key* e *Value* computados para cada *token* processado e salvos na memória da GPU para que não precisem ser recomputados em passos futuros de geração.
* ***Prefill* (Fase de Processamento de *Prompt*):** A primeira fase da inferência, onde todos os $S_p$ *tokens* do *prompt* do usuário são processados juntos em paralelo em um único *forward pass* para popular o *KV Cache* inicial e produzir o primeiro *token* de saída.
* ***Decode* (Fase de Geração de *Tokens*):** A segunda fase da inferência, onde o modelo executa um *forward pass* por passo para gerar **1 novo *token*** por requisição ativa, lendo todas as *Keys* e *Values* anteriores do *KV Cache* e anexando a *Key* e o *Value* do novo *token*.
* **TTFT, ITL, TPOT e Latência E2E:** Métricas de velocidade percebidas pelo usuário:
  * **TTFT (*Time to First Token*):** Tempo decorrido desde quando uma requisição começa a executar (após a fila) até o primeiro *token* de saída ser produzido.
  * **ITL (*Inter-Token Latency*):** Tempo decorrido entre *tokens* de saída consecutivos durante o *Decode*.
  * **TPOT (*Time Per Output Token*):** Tempo médio gasto gerando cada *token* de saída subsequente.
  * **Latência E2E (*End-to-End*):** Tempo total desde a chegada da requisição até o *token* de parada **EOS (*End-of-Sequence*)** ou o limite de comprimento encerrar o fluxo.
* **GEMM vs. GEMV:** **GEMM (*General Matrix-Matrix Multiplication*)** multiplica duas matrizes 2D ($M \times K$ por $K \times N$) com $M > 1$, permitindo que cada peso seja reutilizado entre $M$ *tokens*. **GEMV (*General Matrix-Vector Multiplication*)** é o caso degenerado $M = 1$ (um único vetor vezes uma matriz), onde os pesos são lidos uma única vez para um único *token* sem reuso.
* **Precisão Numérica (BF16, FP16, FP8, INT4):** Formatos para armazenar números na memória. **BF16** (*Brain Float 16*) e **FP16** (*IEEE Half-Precision*) usam $b = 2$ bytes por número. **FP8** (*float* de 8 bits, $b = 1$ byte) e **INT4** (inteiro de 4 bits, $b = 0{,}5$ bytes) são formatos comprimidos (*quantizados*). ***Weight-only quantization*** armazena pesos em FP8/INT4 compacto mantendo ativações em BF16/FP16.
* **HBM (*High Bandwidth Memory*, ex.: HBM3 / HBM3e) e VRAM:** A memória principal grande e fora do chip empilhada ao lado de uma GPU (frequentemente chamada de VRAM; ex.: 80 GB em uma NVIDIA H100 SXM5 com taxa de transferência de pico de $3{,}35\text{ TB/s}$). Pesos, *KV Caches* e ativações ficam armazenados aqui.
* **SRAM (*On-Chip Shared Memory*) e *Tiling*:** Memória minúscula e ultrarrápida construída diretamente dentro dos *cores* de computação da GPU. ***Tiling*** carrega pequenos blocos retangulares de matrizes da HBM para a SRAM para que a GPU possa reutilizá-los repetidamente sem reler a HBM. (*Cache misses* ou *split-$K$ writebacks* ocorrem quando resultados parciais precisam ser escritos de volta na HBM.)
* ***Tensor Cores* e MMA:** Unidades de hardware especializadas dentro de GPUs NVIDIA construídas especificamente para executar operações **MMA (*Matrix Multiply-Accumulate*)** em velocidade extrema.
* **FLOP, FLOPs, FLOP/s e FMA:** Um **FLOP** é uma operação aritmética de ponto flutuante (adição ou multiplicação); **FLOPs** é uma contagem total de operações; **FLOP/s** (ex.: $\text{TFLOP/s} = 10^{12}\text{ FLOP/s}$) é a velocidade de execução. Um **FMA (*Fused Multiply-Add*)** computa $a \times b + c$ em uma instrução de hardware, equivalendo a $2\text{ FLOPs}$.
* **Intensidade Aritmética ($I$):** A razão entre operações matemáticas realizadas e bytes de HBM transferidos: $I = \text{FLOPs} / \text{Bytes}_{\text{HBM}}$ (em $\text{FLOPs/Byte}$).
* **Modelo *Roofline*, *Ridge Point* ($I^*$), *Compute-Bound* vs. *Memory-Bandwidth-Bound*:** O modelo *Roofline* afirma que a velocidade de computação alcançada não pode exceder nem a taxa matemática de pico da GPU ($F_{\text{peak}}$) nem seu teto de largura de banda de memória ($I \times \text{BW}_{\text{peak}}$). O *Ridge Point* ($I^* = F_{\text{peak}} / \text{BW}_{\text{peak}}$) é a intensidade aritmética onde ambos os tetos se cruzam:
  * ***Memory-Bandwidth-Bound* ($I < I^*$):** Unidades de computação ficam parcialmente ociosas esperando dados da HBM.
  * ***Compute-Bound* ($I \ge I^*$):** A HBM alimenta dados rápido o suficiente para saturar os *Tensor Cores*.
* **GQA, *Continuous Batching*, *Speculative Decoding* e SLA:**
  * **GQA (*Grouped-Query Attention*):** Um design de atenção onde múltiplas cabeças *Query* compartilham menos cabeças *Key/Value*, encolhendo a projeção e o cache KV.
  * ***Continuous Batching*:** Uma política de escalonamento de motor que adiciona novas requisições e remove as concluídas a cada passo de *decode* em vez de esperar um *batch* estático inteiro terminar.
  * ***Speculative Decoding*:** Adivinhar múltiplos *tokens* futuros de forma barata e verificá-los em paralelo em um *forward pass* para aumentar $M$ durante o *Decode*.
  * **SLA (*Service Level Agreement*):** Metas de latência ou *throughput* (ex.: TTFT ou TPOT máximo permitido) prometidas aos usuários.

---

## 1. As Duas Fases Físicas da Inferência Autorregressiva

Um Transformer autorregressivo *decoder-only* modela a probabilidade conjunta de uma sequência $x = (x_1, x_2, \dots, x_T)$ através da regra da cadeia:

$$P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})$$

No PyTorch, isso significa que gerar uma resposta é inerentemente um *loop* `for` sequencial: você não consegue prever o *token* $x_{t+1}$ até ter terminado de rodar o modelo no *token* $x_t$ e feito o *sample* dele a partir dos *logits* de saída. Contudo, o *prompt* de entrada do usuário $(x_1, \dots, x_{S_p})$ já é completamente conhecido no momento em que a requisição chega. Por causa do **mascaramento causal** — que garante que o *token* $i$ só leia *Keys* e *Values* das posições $1 \dots i$ e nunca espie adiante em $j > i$ — o modelo pode computar os estados ocultos para todos os $S_p$ *tokens* do *prompt* em uma única operação matricial em lote, exatamente como durante o treinamento.

Essa assimetria estrutural divide toda requisição de *LLM* em duas fases distintas de execução. Embora ambas as fases executem exatamente as mesmas camadas `nn.Linear` e pesos do Transformer, suas formas de tensores — e portanto seus gargalos de hardware — são completamente opostas:

1. ***Prefill* (Fase de Processamento de *Prompt*):**
   * **O que acontece:** Todos os $S_p$ *tokens* do *prompt* são empilhados em um tensor de forma `[B, S_p, d_model]` (achatado para `[M, d_model]` onde $M = B \cdot S_p$) e empurrados através de todas as camadas Transformer em um único *forward pass*.
   * **Por que funciona em paralelo:** O mascaramento causal garante que o *token* $i$ atenda apenas aos *tokens* $1 \dots i$, permitindo que todas as $S_p$ posições executem simultaneamente ao longo da dimensão de sequência. Essa passagem única popula o ***KV Cache*** inicial para todo o *prompt* e gera os *logits* para o primeiro *token* gerado $x_{S_p+1}$.
   * **Métrica de latência percebida pelo usuário:** **TTFT (*Time to First Token*)** — tempo decorrido desde quando uma requisição começa a executar (após qualquer espera em fila) até o primeiro *token* de saída $x_{S_p+1}$ ser produzido.
   * **Regime de hardware:** Como $M = B \cdot S_p$ é grande (centenas ou milhares de *tokens*), cada projeção linear é uma grande Multiplicação Matriz-Matriz (**GEMM**). Cada peso carregado da memória da GPU é reutilizado entre todos os $M$ *tokens*, rendendo alta intensidade aritmética e saturando os *Tensor Cores* da GPU (***compute-bound***).

2. ***Decode* (Fase de Geração Autorregressiva de *Tokens*):**
   * **O que acontece:** O modelo entra em um *loop* sequencial, gerando **1 novo *token* por *forward pass*** ($x_{S_p+1}, x_{S_p+2}, \dots$) por requisição ativa. O tensor de entrada encolhe de `[B, S_p, d_model]` para `[B, 1, d_model]` ($M = B$). Em vez de recomputar *Keys* e *Values* para todos os *tokens* anteriores, cada camada projeta apenas o 1 novo *token*, anexa sua *Key* e seu *Value* ao ***KV Cache*** e atende sobre todas as *Keys* e *Values* prévias em cache.
   * **Métrica de latência percebida pelo usuário:** **ITL (*Inter-Token Latency*)** ou **TPOT (*Time Per Output Token*)** — tempo decorrido entre *tokens* emitidos consecutivos. A latência total da requisição é:
     $$\text{Latência E2E} = \text{TTFT} + (S_g - 1) \times \text{TPOT}$$
     onde $S_g$ é o número de *tokens* gerados.
   * **Regime de hardware:** Para uma única requisição ($B=1$), $M = 1$, então toda projeção `nn.Linear` degenera em uma Multiplicação Matriz-Vetor (**GEMV**). A GPU precisa transmitir toda a matriz de pesos da memória fora do chip (**HBM3/HBM3e**) apenas para multiplicá-la contra um único vetor, deixando os *Tensor Cores* famintos e ociosos (***memory-bandwidth-bound***).

```mermaid
flowchart TD
    Req["Requisição Entrante: Prompt de Sp tokens"] --> PhaseSplit{"Fase de Execução"}

    PhaseSplit -->|"Passo 0: Paralelo"| Prefill["FASE PREFILL: Entrada B x Sp x d_model (M = B * Sp)"]
    Prefill --> P_Op["Projeções Lineares: GEMM Denso (M x K vezes K x N)"]
    P_Op --> P_Attn["Causal Self-Attention: Escreve KV Cache inicial (Sp entradas)"]
    P_Attn --> P_Regime["Alta Intensidade Aritmética: Satura Tensor Cores (COMPUTE-BOUND)"]
    P_Regime --> FirstTok["Sample Primeiro Token (Mede TTFT)"]

    FirstTok --> DecodeLoop{"Stop Token ou Compr. Máx?"}
    DecodeLoop -->|"Não"| Decode["PASSO DECODE t: Entrada B x 1 x d_model (M = B)"]
    Decode --> D_Op["Projeções Lineares: GEMV ou GEMM Fino (M x K vezes K x N)"]
    D_Op --> D_Attn["Causal Attention: Lê Sp + t - 1 entradas KV, anexa 1"]
    D_Attn --> D_Regime["Baixa Intensidade Aritmética: Travado em Leituras HBM (MEMORY-BOUND)"]
    D_Regime --> NextTok["Sample Token t (Mede ITL / TPOT)"]
    NextTok --> DecodeLoop
    DecodeLoop -->|"Sim"| Done["Stream Concluído (Latência E2E)"]
```

---

## 2. Física Exata da Camada Linear: FLOPs, Bytes Movidos e Intensidade Aritmética

Mais de 90% dos parâmetros e operações em um Transformer padrão residem em projeções lineares densas (`torch.nn.Linear` sem *bias*): $W_Q, W_K, W_V, W_O$ dentro da Atenção, e $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ dentro da *Feed-Forward Network* (SwiGLU MLP). No PyTorch, você escreve `Y = X @ W`, onde as dimensões de *batch* e sequência são achatadas em uma única dimensão de linha $M$:

$$Y = X W, \quad X \in \mathbb{R}^{M \times K}, \quad W \in \mathbb{R}^{K \times N}, \quad Y \in \mathbb{R}^{M \times N}$$

onde:
* **$M$**: Total de *tokens* processados concorrentemente no *batch* ($M = B \cdot S_p$ no *Prefill*; $M = B \cdot 1 = B$ no *Decode*).
* **$K$**: Dimensão de características de entrada (ex.: $d_{\text{model}} = 4096$ ou $d_{\text{ffn}} = 14336$).
* **$N$**: Dimensão de características de saída (ex.: $d_{\text{ffn}} = 14336$ ou $d_{\text{model}} = 4096$).

### 2.1 Contagem Exata de FLOPs

Computar cada entrada escalar de saída $Y_{i,j} = \sum_{k=1}^{K} X_{i,k} W_{k,j}$ exige $K$ multiplicações e $K-1 \approx K$ adições (executadas pelos *Tensor Cores* da GPU como $K$ instruções *Fused Multiply-Add* ou FMA, onde $1\text{ FMA} = 2\text{ FLOPs}$). Através de todos os $M \cdot N$ elementos de saída:

$$\text{FLOPs}(M, N, K) = 2 \cdot M \cdot N \cdot K$$

*(Nota: Estritamente, o somatório leva $K-1$ somas, dando $M N (2K - 1)$ FLOPs; para dimensões de Transformer $K \ge 1024$, a discrepância é $< 0{,}05\%$ e $2MNK$ é o padrão analítico universal.)*

### 2.2 Bytes Exatos Transferidos da HBM

Quando você aloca um `torch.Tensor` com `.to("cuda")`, ele reside na **HBM (*High Bandwidth Memory*)** — a grande VRAM fora do chip (ex.: 80 GB em uma H100). Contudo, os *Tensor Cores* da GPU não conseguem fazer matemática diretamente na HBM; dados precisam primeiro ser buscados através do barramento de memória para uma **SRAM** *on-chip* minúscula e ultrarrápida (*shared memory* dentro de cada bloco de computação), multiplicados e escritos de volta na HBM.

Como a SRAM é minúscula (centenas de kilobytes por unidade de computação), *kernels* de multiplicação matricial na GPU usam ***tiling***: eles carregam um pequeno bloco retangular de $X$ e um pequeno bloco retangular de $W$ na SRAM, computam todos os produtos entre esses blocos enquanto eles estão na SRAM rápida e só escrevem o bloco finalizado de $Y$ de volta na HBM.

Assuma que ativações e pesos estão armazenados em **BF16 ou FP16** ($b = 2\text{ bytes/parâmetro}$), e ignore *cache misses on-chip* ou *split-$K$ writebacks* (o tráfego mínimo teórico de HBM fora do chip assumindo *tiling* perfeito em SRAM):
* Ler matriz de ativação de entrada $X$ (`[M, K]`): $b \cdot M \cdot K$ bytes
* Ler matriz de pesos $W$ (`[K, N]`): $b \cdot K \cdot N$ bytes
* Escrever matriz de saída $Y$ (`[M, N]`): $b \cdot M \cdot N$ bytes

Tráfego mínimo total na HBM em precisão geral de $b$ bytes (e especificamente para BF16/FP16 onde $b = 2$):

$$\text{Bytes}_{\text{HBM}}(M, N, K) = b \cdot (M K + K N + M N)$$

$$\text{Bytes}_{\text{HBM, BF16}}(M, N, K) = 2 \cdot (M K + K N + M N)$$

*(Ressalva para quantização weight-only FP8/INT4: Se os pesos $W$ usam $b_W = 0{,}5\text{ B}$ ou $1\text{ B}$ enquanto as ativações $X, Y$ permanecem em $b_A = 2\text{ B}$, o tráfego total torna-se $b_A (MK + MN) + b_W KN$. Note que quantizar pesos encolhe o termo $K \cdot N$ sem alterar as $2MNK$ operações matemáticas — motivo pelo qual a quantização weight-only acelera diretamente o Decode memory-bound sem alterar os FLOPs de computação.)*

### 2.3 Derivação Exata da Intensidade Aritmética

A **Intensidade Aritmética** ($I$, medida em $\text{FLOPs/Byte}$) mede quanta matemática a GPU executa para cada byte que ela precisa buscar da HBM. Pense nela como a "razão computação-para-dados":

$$I(M, N, K) = \frac{\text{FLOPs}}{\text{Bytes}_{\text{HBM}}} = \frac{2 M N K}{b \cdot (M K + K N + M N)}$$

Para **BF16 / FP16** ($b = 2$), o fator $2$ cancela de forma limpa:

$$I_{\text{BF16}}(M, N, K) = \frac{M \cdot N \cdot K}{M K + K N + M N}$$

Dividir numerador e denominador por $M N K$ revela a estrutura harmônica exata:

$$I_{\text{BF16}}(M, N, K) = \frac{1}{\frac{1}{N} + \frac{1}{M} + \frac{1}{K}}$$

Essa única equação explica toda a física do comportamento de fases na inferência de *LLMs*:
* $I_{\text{BF16}}$ é limitada superiormente pela **menor** das três dimensões da matriz: $I_{\text{BF16}} < \min(M, N, K)$.
* Como $N$ e $K$ são constantes arquiteturais fixas do modelo (tipicamente $4096$ a $32768$), **$M$ é a única variável em tempo de execução que determina se a GPU roda no pico de computação ou passa fome na largura de banda HBM**. Quando $M = 1$, $\frac{1}{M} = 1$ domina o denominador, prendendo $I_{\text{BF16}} \approx 1$. Quando $M = 2048$, $\frac{1}{M}$ torna-se minúsculo, permitindo que $I_{\text{BF16}}$ suba acima de $1.000$.

---

## 3. Por que $M = 1$ Bate na Parede de Memória (E Como o *Batching* Recupera Intensidade)

Uma GPU tem dois limites físicos de velocidade independentes: quão rápido seus ***Tensor Cores*** conseguem executar matemática ($F_{\text{peak}}$ em FLOP/s), e quão rápido seu **barramento de memória HBM** consegue entregar números a esses *Tensor Cores* ($\text{BW}_{\text{peak}}$ em Bytes/s). O **Modelo *Roofline*** captura isso com um teto simples:

$$\text{Throughput Alcançável} = \min\!\left(F_{\text{peak}},\;\; I \times \text{BW}_{\text{peak}}\right)$$

Se cada byte entregue pela HBM alimenta apenas $I$ operações matemáticas, então o barramento de memória pode sustentar no máximo $I \times \text{BW}_{\text{peak}}$ FLOP/s. O ***Ridge Point* ($I^*$)** é a intensidade aritmética exata de cruzamento onde $I \times \text{BW}_{\text{peak}} = F_{\text{peak}}$ — significando que o barramento de memória finalmente alimenta dados rápido o bastante para manter 100% dos *Tensor Cores* ocupados.

Considere uma **NVIDIA H100 SXM5 (80 GB HBM3)** rodando uma camada SwiGLU FFN do **Llama-3 8B** ($K = 4096, N = 14336$) em BF16 ($b = 2$):
* **Pico dos *Tensor Cores* BF16 da H100:** $F_{\text{peak}} = 989{,}4\text{ TFLOP/s} = 9{,}894 \times 10^{14}\text{ FLOP/s}$ *(denso, não esparso)*.
* **Largura de Banda de Pico HBM3 da H100:** $\text{BW}_{\text{peak}} = 3{,}35\text{ TB/s} = 3{,}35 \times 10^{12}\text{ B/s}$.
* ***Ridge Point* BF16 da H100 ($I^*$):**
  $$I^*_{\text{H100, BF16}} = \frac{F_{\text{peak}}}{\text{BW}_{\text{peak}}} = \frac{989{,}4 \times 10^{12}\text{ FLOP/s}}{3{,}35 \times 10^{12}\text{ B/s}} \approx 295{,}3\text{ FLOPs/Byte}$$

Uma operação precisa realizar pelo menos $295{,}3\text{ FLOPs}$ para cada byte lido da HBM ($I \ge 295{,}3$) para manter todos os *Tensor Cores* ocupados; qualquer coisa abaixo de $295{,}3$ é estritamente ***memory-bandwidth-bound*** porque as unidades matemáticas terminam seu trabalho e ficam ociosas esperando os próximos bytes chegarem da HBM.

### Caso A: *Decode* de Requisição Única ($M = 1$, GEMV)

Substitua $M = 1, K = 4096, N = 14336$ em nossas equações BF16:
* **FLOPs:** $2 \times 1 \times 14336 \times 4096 = 117.440.512\text{ FLOPs} \approx 117{,}4\text{ MFLOPs}$.
* **Bytes Lidos/Escritos:** $2 \times (4096 + 4096 \times 14336 + 14336) = 117.477.376\text{ B} \approx 117{,}5\text{ MB}$.
* **Intensidade Aritmética:**
  $$I_{\text{BF16}}(1) = \frac{1}{\frac{1}{14336} + \frac{1}{1} + \frac{1}{4096}} = \frac{1}{1{,}000314} \approx 0{,}9997\text{ FLOPs/Byte}$$

Observe a lacuna no *Roofline*:
* *Throughput* de computação alcançável = $I \times \text{BW}_{\text{peak}} = 0{,}9997 \times 3{,}35\text{ TB/s} = 3{,}35\text{ TFLOP/s}$.
* **Utilização dos *Tensor Cores*:** $\frac{3{,}35}{989{,}4} = \mathbf{0{,}34\%}$! **99,66% da capacidade dos *Tensor Cores* da GPU fica ociosa** esperando a matriz de pesos de $117{,}4\text{ MB}$ $W$ fluir da HBM3 para um único *token*.
* Em geral, para $M = 1$ em precisão $b$:
  $$I(1) \approx \frac{2 N K}{b \cdot N K} = \frac{2}{b} \quad \Longrightarrow \quad 1{,}0\text{ FLOP/B (BF16)}, \; 2{,}0\text{ FLOP/B (FP8)}, \; 4{,}0\text{ FLOP/B (INT4)}$$

### Caso B: *Prefill* ($S_p = 2048, B = 1 \implies M = 2048$, GEMM)

Agora substitua $M = 2048, K = 4096, N = 14336$:
* **FLOPs:** $2 \times 2048 \times 14336 \times 4096 \approx 240{,}5\text{ GFLOPs}$.
* **Bytes Lidos/Escritos:** $2 \times (2048 \times 4096 + 4096 \times 14336 + 2048 \times 14336) \approx 192{,}9\text{ MB}$.
* **Intensidade Aritmética:**
  $$I_{\text{BF16}}(2048) = \frac{1}{\frac{1}{14336} + \frac{1}{2048} + \frac{1}{4096}} \approx \mathbf{1246{,}5\text{ FLOPs/Byte}}$$

Como $1246{,}5 \gg 295{,}3\text{ FLOPs/Byte}$, o *Prefill* senta-se **4,2x além do *ridge point***, claramente ***compute-bound***.

### Caso C: *Batch Size* Crítico $M^*$ para Alcançar o *Ridge Point*

Durante o *Decode*, $M = B$ (com 1 *token* por sequência). Quão grande precisa ser o *batch size* $B$ para que as camadas lineares alcancem o *ridge point* $I^*$ da GPU? Resolvendo $I_{\text{BF16}}(M^*) = I^*$:

$$\frac{1}{\frac{1}{M^*} + \frac{1}{N} + \frac{1}{K}} = I^* \implies M^* = \frac{1}{\frac{1}{I^*} - \frac{1}{N} - \frac{1}{K}}$$

Para H100 ($I^* = 295{,}3$) e Llama-3 8B FFN ($K = 4096, N = 14336$):

$$M^* = \frac{1}{\frac{1}{295{,}3} - \frac{1}{14336} - \frac{1}{4096}} = \frac{1}{0{,}003386 - 0{,}000070 - 0{,}000244} = \frac{1}{0{,}003072} \approx \mathbf{325{,}5\text{ tokens}}$$

Observe uma consequência importante de hardware:
* Em uma **H100** ($I^* = 295{,}3$), uma FFN densa do Llama-3 8B precisa de **$M \ge 326$ *tokens* no *batch*** apenas para empatar no *Roofline* BF16!
* Para projeções menores como $W_Q$ ($K=4096, N=4096$), $M^* = \frac{1}{1/295{,}3 - 2/4096} \approx \mathbf{345}$, e para GQA $W_K/W_V$ ($K=4096, N=1024$), $M^* = \frac{1}{1/295{,}3 - 1/1024 - 1/4096} \approx \mathbf{462}$.
* Mais criticamente ainda, mover para **FP8** na H100 dobra o pico de FLOP/s dos *Tensor Cores* ($1979\text{ TFLOP/s}$) mantendo a largura de banda HBM3 fixa ($3{,}35\text{ TB/s}$), empurrando $I^*_{\text{FP8}} \approx \mathbf{591\text{ FLOPs/Byte}}$ — o que significa que se tanto pesos quanto ativações forem FP8 ($b=1$), $I_{\text{FP8}}(M) = \frac{2MNK}{MK+KN+MN}$, então o ponto de equilíbrio $M^*$ permanece em torno de $\sim 320\text{--}450$ *tokens*! Na **Blackwell B200** (FP4 / FP8 com razão FLOP-para-largura-de-banda ainda maior), o *batch size* crítico necessário cresce ainda mais a menos que quantização de pesos ou *speculative decoding* sejam usados.

| Contagem de *Batch* / *Tokens* $M$ | $I_{\text{BF16}}$ (FLOP/B) em $4096 \times 14336$ | Regime H100 | Teto *Roofline* Atingido | Gargalo |
| :---: | :---: | :--- | :--- | :--- |
| **1** (*Decode* Único) | $1{,}00$ | *Memory-Bound* | $3{,}35\text{ TFLOP/s}$ ($0{,}34\%$) | Leituras de Pesos da HBM |
| **16** (*Decode* *Batch* Pequeno) | $15{,}9$ | *Memory-Bound* | $53{,}3\text{ TFLOP/s}$ ($5{,}4\%$) | Leituras de Pesos da HBM |
| **64** (*Decode* *Batch* Médio) | $62{,}7$ | *Memory-Bound* | $210{,}0\text{ TFLOP/s}$ ($21{,}2\%$) | Leituras de Pesos da HBM |
| **256** (*Decode* *Batch* Grande) | $237{,}0$ | *Memory-Bound* (Perto do *Ridge*) | $794{,}0\text{ TFLOP/s}$ ($80{,}2\%$) | Tráfego de Pesos + Ativações |
| **326** ($M^*$ Crítico) | $295{,}3$ | ***Ridge Point*** | $989{,}4\text{ TFLOP/s}$ ($100\%$) | Balanceado |
| **2048** (*Prefill*, $S_p=2048$) | $1246{,}5$ | *Compute-Bound* | $989{,}4\text{ TFLOP/s}$ ($100\%$) | *Throughput* MMA dos *Tensor Cores* |

```mermaid
xychart-beta
    title "Intensidade Aritmetica BF16 vs Tokens no Batch M (K=4096, N=14336)"
    x-axis "Tokens Ativos M" [1, 16, 64, 128, 256, 326, 512, 1024, 2048]
    y-axis "Intensidade Aritmetica (FLOPs/Byte)" 0 --> 1300
    line [1.0, 15.9, 62.7, 123.1, 237.0, 295.3, 441.2, 774.9, 1246.5]
    line [295.3, 295.3, 295.3, 295.3, 295.3, 295.3, 295.3, 295.3, 295.3]
```

*(No gráfico acima, a curva ascendente acompanha $I_{\text{BF16}}(M)$ e a linha horizontal plana marca o ridge point BF16 da H100 em $295{,}3\text{ FLOPs/Byte}$.)*

### Por que o *Decode* Não Pode Simplesmente Fazer *Batch* Até $M = 512$ Sem Restrições

Se agrupar em *batch* até $M \ge 326$ restaura a eficiência de computação, por que nem todos os servidores de inferência simplesmente agrupam 512 requisições de *decode* juntas? Três restrições físicas impedem o *batching* ilimitado no *decode*:
1. **Parede de Capacidade do *KV Cache*:** Cada sequência ativa no *batch* carrega seu próprio *KV Cache* através de todas as camadas e *tokens* de contexto (Tópico 02). Em comprimentos longos de contexto (32k–128k), a VRAM enche em $B = 4\text{ a }32$ muito antes de atingir $M^* = 326$.
2. **O Núcleo da Atenção Permanece *Memory-Bound* Independentemente de $B$:** Diferente dos pesos das projeções lineares $W$ (que são **compartilhados** entre todas as $B$ requisições em um *batch*, permitindo reuso dos pesos), cada requisição no *batch* tem seu **próprio *KV Cache* distinto**. Portanto, agrupar $B$ requisições multiplica as leituras KV da atenção por $B$ junto aos FLOPs da atenção por $B$ — mantendo a Atenção do *Decode* travada em uma intensidade aritmética de $\approx 1\text{ FLOP/Byte}$ (em BF16, 1 *token* de *query* por entrada KV) independentemente do *batch size*!
3. **Degradação da Latência ITL:** Mesmo enquanto *memory-bound*, uma vez que o tráfego de ativações e as leituras do *KV Cache* crescem com $B$, o total de bytes lidos por passo de *decode* aumenta ($\text{Bytes}_{\text{weights}} + B \cdot \text{Bytes}_{\text{KV\_per\_seq}}$), aumentando o TPOT e arriscando violações de SLA.

---

## 4. Ciclo de Vida Ponta a Ponta da Requisição: TTFT Seguido de *Decode* Autorregressivo

Para conectar a física das fases à telemetria de serviço, considere um cliente enviando um *prompt* de 1.024 *tokens* e recebendo uma resposta de 4 *tokens*. Observe como a GPU transiciona bruscamente de uma única passagem de *Prefill* de alta intensidade (que define o **TTFT**) para passos sequenciais de *Decode* de baixa intensidade (cada um definindo o **ITL/TPOT**).

```mermaid
sequenceDiagram
    participant Client as "Aplicação Cliente"
    participant Sched as "Engine Scheduler"
    participant HBM as "Memória GPU HBM3"
    participant TC as "Tensor Cores da GPU"

    Client->>Sched: Enviar Prompt (Sp = 1024 tokens)
    Sched->>HBM: Preparar IDs de Entrada (M = 1024)
    Note over HBM,TC: FASE PREFILL (GEMM, Compute-Bound)
    HBM->>TC: Transmitir Pesos da Camada (1x leitura reutilizada em 1024 tokens)
    TC->>TC: Executar QKV, Causal Attention, O, SwiGLU (I > 295 FLOP/B)
    TC->>HBM: Escrever KV Cache Inicial (1024 entradas por camada)
    TC->>Sched: Fazer Sample do Primeiro Token x_1025
    Sched-->>Client: Transmitir Token 1 (Decorrido = TTFT)

    Note over HBM,TC: PASSO DECODE 1 (GEMV, Memory-Bound)
    Sched->>HBM: Preparar Token x_1025 (M = 1)
    HBM->>TC: Transmitir Pesos Completos + Ler 1024 entradas KV
    TC->>TC: Computar projeções (I ~ 1 FLOP/B, 99% TC ocioso)
    TC->>HBM: Anexar entrada KV 1025
    TC->>Sched: Fazer Sample do Token x_1026
    Sched-->>Client: Transmitir Token 2 (Decorrido = ITL 1)

    Note over HBM,TC: PASSO DECODE 2 (GEMV, Memory-Bound)
    Sched->>HBM: Preparar Token x_1026 (M = 1)
    HBM->>TC: Transmitir Pesos Completos + Ler 1025 entradas KV
    TC->>TC: Computar projeções (I ~ 1 FLOP/B, travado na HBM)
    TC->>HBM: Anexar entrada KV 1026
    TC->>Sched: Fazer Sample do Token x_1027
    Sched-->>Client: Transmitir Token 3 (Decorrido = ITL 2)

    Note over HBM,TC: PASSO DECODE 3 (EOS amostrado)
    Sched->>HBM: Preparar Token x_1027 (M = 1)
    HBM->>TC: Transmitir Pesos Completos + Ler 1026 entradas KV
    TC->>HBM: Anexar entrada KV 1027
    TC->>Sched: Fazer Sample do Token EOS
    Sched-->>Client: Transmitir Token Final + Concluir (E2E = TTFT + Soma dos ITLs)
```

---

## 5. Verificação Analítica em Python

O *script* autossuficiente a seguir calcula FLOPs exatos, bytes na HBM, intensidade aritmética e utilização *Roofline* para uma camada linear variando $M$ em uma H100 SXM5:

```python
def analyze_linear_layer(
    M: int,
    K: int = 4096,
    N: int = 14336,
    bytes_per_elem: int = 2,      # 2 para BF16/FP16, 1 para FP8
    peak_tflops: float = 989.4,   # H100 SXM5 BF16 denso
    peak_bw_tbs: float = 3.35,    # H100 SXM5 HBM3
) -> dict:
    flops = 2 * M * N * K
    bytes_moved = bytes_per_elem * (M * K + K * N + M * N)
    arith_intensity = flops / bytes_moved
    ridge_point = (peak_tflops * 1e12) / (peak_bw_tbs * 1e12)

    # Desempenho alcançável no Roofline (FLOP/s) e latência teórica mínima
    attainable_tflops = min(peak_tflops, arith_intensity * peak_bw_tbs)
    min_time_us = (flops / (attainable_tflops * 1e12)) * 1e6
    regime = "Compute-Bound" if arith_intensity >= ridge_point else "Memory-Bound"

    return {
        "M": M,
        "GFLOPs": round(flops / 1e9, 3),
        "MB_moved": round(bytes_moved / 1e6, 2),
        "AI_FLOPs_per_B": round(arith_intensity, 2),
        "ridge_point": round(ridge_point, 1),
        "attainable_TFLOPs": round(attainable_tflops, 2),
        "tc_utilization_pct": round(100.0 * attainable_tflops / peak_tflops, 2),
        "min_time_us": round(min_time_us, 2),
        "regime": regime,
    }

for m in [1, 16, 64, 256, 326, 2048]:
    print(analyze_linear_layer(M=m))
```

Observe o que acontece com `min_time_us` no regime *memory-bound* ($M = 1$ vs. $M = 64$):
* Em $M = 1$: $\text{Bytes} \approx 117{,}5\text{ MB} \implies t_{\min} = \frac{117{,}5\text{ MB}}{3{,}35\text{ TB/s}} \approx 35{,}1\ \mu\text{s}$.
* Em $M = 64$: $\text{Bytes} \approx 119{,}8\text{ MB} \implies t_{\min} = \frac{119{,}8\text{ MB}}{3{,}35\text{ TB/s}} \approx 35{,}8\ \mu\text{s}$.

Aumentar o *batch size* de $1$ para $64$ computa **64x mais *tokens*** em praticamente o **exato mesmo tempo físico de execução ($35{,}1\ \mu\text{s} \to 35{,}8\ \mu\text{s}$)** porque a leitura da matriz de pesos ($117{,}4\text{ MB}$) é amortizada entre todos os 64 *tokens*. Essa invariância física é o fundamento matemático do ***Continuous Batching*** e do escalonamento de *throughput* de inferência.

---

**Navegação:** [← Visão Geral do Estágio 3](./README.md) | [Syllabus Completo](../../syllabus.md) | [Próximo: 02. Matemática do KV Cache →](./02-kv-cache-mathematics.md)
