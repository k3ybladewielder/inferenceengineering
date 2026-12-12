# 04. Arquiteturas *Mixture-of-Experts* (*MoE*)

[← 03. Memória de Atenção e Contextos Longos](./03-attention-memory-and-long-contexts.md) | [Visão Geral do Estágio 3](./README.md) | [Próximo: 05. Métricas de Eficiência: MFU e MBU →](./05-efficiency-metrics-mfu-and-mbu.md)

Modelos *Mixture-of-Experts* empacotam centenas de bilhões de parâmetros na memória enquanto executam apenas uma pequena fração deles em cada palavra. Este documento explica como o roteamento esparso funciona, por que ele corta drasticamente a computação durante o processamento do *prompt* e por que ele bate inesperadamente em uma parede de largura de banda de memória durante a geração *token* a *token*.

---

## Conceitos e Terminologia Central

Cada conceito abaixo é ordenado de modo que definições posteriores dependam apenas das anteriores:

* ***Token*, Estado Oculto ($x_t$) e Bloco Transformer:** Um *token* é a unidade básica de texto, representado dentro de uma camada por um vetor $x_t$ de comprimento $d_{\text{model}}$. Cada bloco Transformer aplica **Atenção**, **RMSNorm** (*Root Mean Square Normalization*), uma **conexão residual** (*residual connection*, somando a entrada $x_t$ de volta à saída da subcamada) e uma ***Feed-Forward Network* (FFN)**.
* **Transformer Denso vs. *Mixture-of-Experts* (*MoE*):** Em um Transformer **denso**, todo *token* passa por 100% dos pesos de cada camada. O ***MoE*** substitui a única grande FFN em cada bloco por $E$ sub-redes FFN menores paralelas chamadas **especialistas (*experts*)**, ativando apenas $K \ll E$ especialistas por *token*.
* **Parâmetros Totais ($P_{\text{total}}$) vs. Parâmetros Ativos ($P_{\text{active}}$):** $P_{\text{total}}$ é cada peso armazenado na memória da GPU (*embeddings*, a projeção final de vocabulário ***LM head***, camadas de atenção, normas, roteadores e todos os $E$ especialistas). $P_{\text{active}}$ é o subconjunto de pesos efetivamente executado para processar um *token*.
* **Rede de *Gating* (*Router*), *Logits* ($h_t$) e Roteamento *Top-$K$*:** Uma pequena camada linear ($W_g$) que pontua cada especialista para o *token* $x_t$ (produzindo pontuações brutas chamadas *logits* $h_t$) e seleciona os *Top-$K$* especialistas de maior pontuação.
* ***Gating Softmax* vs. *Sigmoid*:** *Softmax* converte *logits* em probabilidades que somam $1$ (forçando especialistas a competir); *Sigmoid* ($\sigma(h) = 1 / (1 + e^{-h})$) pontua cada especialista independentemente entre $0$ e $1$ antes da seleção *Top-$K$* e normalização.
* **Colapso de Roteamento (*Routing Collapse*), Balanceamento de Carga e *Perplexity*:** *Routing collapse* ocorre durante o treinamento quando poucos especialistas capturam quase todos os *tokens* enquanto outros ficam sem uso, criando *stragglers* (GPUs sobrecarregadas). A ***Auxiliary loss*** ($\mathcal{L}_{\text{aux}}$) e a ***router z-loss*** penalizam roteamento desigual, enquanto o **balanceamento por viés sem perda auxiliar (*auxiliary-loss-free bias balancing*)** ajusta um viés de seleção por especialista $b_i$ sem prejudicar a *perplexity* (erro de predição de texto).
* **Especialistas Compartilhados (*Shared Experts*, $N_s$) vs. Especialistas Roteados (*Routed Experts*, $N_r$ / $E$):** *Shared experts* executam incondicionalmente em todo *token* para capturar padrões comuns da linguagem; *routed experts* são especialistas de grão fino selecionados condicionalmente pelo roteador.
* ***Expert Capacity* ($C$), *Capacity Factor* ($\text{CF}$) e *Token Dropping*:** Sistemas *MoE* iniciais alocavam *buffers* fixos de $C$ *tokens* por especialista; se mais que $C$ *tokens* escolhessem um especialista, os *tokens* excedentes eram descartados (*dropped*, pulados) enquanto especialistas subpreenchidos desperdiçavam trabalho em preenchimento com zeros (*zero-padding*).
* ***Grouped GEMM* (*Dropless MoE*):** Uma multiplicação matricial na GPU que agrupa *tokens* por ID de especialista e executa multiplicações matriciais de tamanhos variáveis ($M_i \times K \times N$) em um único lançamento sem preencher zeros nem descartar *tokens*.
* **HBM, SRAM, Precisão Numérica (FP32, BF16, FP8, FP4) e FLOPs:** **HBM** é memória da GPU fora do chip (VRAM); **SRAM** é memória rápida *on-chip*. **FP32** (4 B), **BF16** (2 B), **FP8** (1 B) e **FP4** (0,5 B) são formatos numéricos. **FLOPs** conta operações matemáticas de ponto flutuante.
* **GEMV, Intensidade Aritmética ($I$), *Ridge Point* ($I^*$) e *Memory-Bound* vs. *Compute-Bound*:** **GEMM** multiplica duas matrizes ($M > 1$); **GEMV** multiplica um único vetor por uma matriz ($M = 1$). **Intensidade aritmética** ($I = \text{FLOPs} / \text{Bytes}_{\text{HBM}}$) abaixo do *ridge point* da GPU ($I^*$) é *memory-bound* (unidades de computação travam esperando leituras da HBM); igual ou acima de $I^*$ é *compute-bound*.
* ***Prefill*, *Decode*, ITL e Desagregação *Prefill*/*Decode*:** *Prefill* processa *tokens* do *prompt* em paralelo; *Decode* gera 1 *token* por requisição por passo (medido por **ITL**, *Inter-Token Latency*). **Desagregação** separa *Prefill* e *Decode* em *pools* independentes de GPUs.
* ***Data Parallelism* (DP), *Expert Parallelism* (EP) e Despacho *All-to-All*:** **DP** roda *batches* diferentes de requisições em GPUs separadas; **EP** coloca especialistas diferentes em GPUs (*ranks*) diferentes. ***All-to-All*** é uma troca coletiva em rede onde cada GPU roteia *tokens* para qualquer GPU que detenha o especialista escolhido.

---

## 1. Escalonamento Esparso: Parâmetros Totais vs. Parâmetros Ativos por *Token*

Em um Transformer denso, todo *token* passa exatamente pelas mesmas camadas `nn.Linear` de FFN, acoplando rigidamente a capacidade do modelo (conhecimento armazenado nos pesos) aos FLOPs de computação por *token* ($\text{FLOPs} \approx 2 \cdot P_{\text{total}}$ por *token*). O ***Mixture-of-Experts* (*MoE*)** quebra esse acoplamento substituindo a única grande *Feed-Forward Network* (FFN) em cada bloco Transformer por uma `nn.ModuleList` de $E$ **especialistas (*experts*)** FFN menores paralelos mais uma leve **rede de *gating* (roteador)** (`nn.Linear(d_model, E)`) que ativa apenas $K \ll E$ especialistas por *token*.

Mesmo que cada *token* execute apenas $K$ especialistas, **todos os $E$ especialistas precisam permanecer residentes na VRAM da GPU** porque *tokens* diferentes em um *batch* — ou *tokens* consecutivos em uma única sequência — serão roteados para especialistas diferentes. Isso cria uma distinção nítida entre duas contagens de parâmetros:
* **Parâmetros Totais ($P_{\text{total}}$):** Cada peso residindo na HBM (*embeddings*, projeções de atenção, normas, roteadores, especialistas compartilhados e todos os $E$ especialistas roteados). Determina a **capacidade estática de VRAM** e a contagem mínima de GPUs.
* **Parâmetros Ativos por *Token* ($P_{\text{active}}$):** Parâmetros efetivamente executados para o *forward pass* de um único *token* (projeções de atenção, especialistas compartilhados e os $K$ especialistas roteados selecionados por camada). Determina os **FLOPs por *token***.

$$P_{\text{total}} = P_{\text{shared\_backbone}} + L_{\text{moe}} \cdot E \cdot P_{\text{expert}}, \qquad P_{\text{active}} = P_{\text{shared\_backbone}} + L_{\text{moe}} \cdot K \cdot P_{\text{expert}}$$

*(Nota: Projeções de atenção e embeddings estão sempre ativos para todo token, então $P_{\text{shared\_backbone}}$ inclui todas as camadas de atenção, especialistas compartilhados se presentes, normas, roteadores e embeddings/LM head não compartilhados.)*

### Arquiteturas *MoE* de Fronteira Concretas

| Modelo | Parâmetros Totais ($P_{\text{total}}$) | Parâmetros Ativos / *Token* ($P_{\text{active}}$) | Especialistas Roteados ($E$) | *Top-$K$* | Especialistas Compartilhados ($N_s$) | VRAM dos Pesos em BF16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mixtral 8x7B** | $46{,}7\text{B}$ | $12{,}9\text{B}$ | $8$ | $2$ | $0$ | $\sim 93{,}4\text{ GB}$ |
| **Mixtral 8x22B** | $141\text{B}$ | $39\text{B}$ | $8$ | $2$ | $0$ | $\sim 282\text{ GB}$ |
| **Qwen2.5 / Qwen3-235B-A22B** | $235\text{B}$ | $22\text{B}$ | $128$ | $8$ | $0$ | $\sim 470\text{ GB}$ |
| **DeepSeek-V3 / R1** | $671\text{B}$ | $37\text{B}$ | $256$ | $8$ | $1$ | $\sim 1.342\text{ GB}$ ($671\text{ GB}$ FP8) |

Observe a alavancagem de escala: o DeepSeek-V3 guarda **671B de parâmetros** de conhecimento do modelo enquanto executa apenas **37B de parâmetros ativos** por *token* (~5,5% dos pesos totais), dando a ele o perfil de FLOPs de um modelo denso de ~37B durante o treinamento e o *Prefill* *compute-bound*.

---

## 2. Redes de *Gating*, Funções de Roteamento e Balanceamento de Carga

Dado um estado oculto de *token* de entrada $x_t \in \mathbb{R}^{d_{\text{model}}}$ saindo da subcamada Atenção + Post-Attention RMSNorm, o roteador computa *logits* escalares de afinidade $h_t \in \mathbb{R}^E$ via uma pequena projeção linear $W_g \in \mathbb{R}^{d_{\text{model}} \times E}$ (quase sempre mantida em FP32 para estabilidade numérica):

$$h_t = x_t W_g$$

### 2.1 *Gating Top-$K$ Softmax* vs. *Sigmoid*

Dois esquemas principais de normalização convertem *logits* brutos $h_{t,i}$ em pesos de mistura de especialistas $g_{t,i}$:

1. ***Gating Top-$K$ Softmax* (Switch Transformer, Mixtral):**
   * *Pre-TopK Softmax* computa $p_t = \text{softmax}(h_t)$ entre todos os $E$ especialistas, e então seleciona o *Top-$K$* (e opcionalmente renormaliza).
   * *Top-$K$-then-Softmax* (Mixtral 8x7B) seleciona os $K$ maiores *logits* primeiro, e então aplica *softmax* estritamente sobre esses $K$ vencedores:
     $$g_{t,i} = \begin{cases} \dfrac{\exp(h_{t,i})}{\sum_{j \in \text{TopK}(h_t)} \exp(h_{t,j})} & \text{se } i \in \text{TopK}(h_t) \\ 0 & \text{caso contrário} \end{cases}$$
   * **Comportamento:** *Softmax* força competição entre especialistas ($\sum g_{t,i} = 1$). Quando $E$ é enorme (ex.: $E = 256$), *softmax* competitivo sobre todos os $E$ especialistas pode sofrer de gradientes evanescentes e diluição de probabilidade.

2. ***Gating Sigmoid* com Normalização *Top-$K$* (DeepSeek-V3):**
   * A afinidade de cada especialista é computada independentemente via sigmoide logística:
     $$s_{t,i} = \sigma(h_{t,i}) = \frac{1}{1 + e^{-h_{t,i}}}$$
   * Seleciona $\mathcal{T}_t = \text{TopK}(s_t, K)$, e então normaliza apenas através dos $K$ pesos escolhidos:
     $$g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}} \quad \text{para } i \in \mathcal{T}_t$$

A saída FFN roteada é a soma ponderada das saídas dos especialistas selecionados:

$$y_{\text{routed}}(x_t) = \sum_{i \in \mathcal{T}_t} g_{t,i} \cdot \text{FFN}_i(x_t)$$

### 2.2 Balanceamento de Carga: *Auxiliary Loss* vs. Balanceamento por Viés Sem Perda Auxiliar

Sem regularização explícita, roteadores sofrem ***routing collapse***: um ciclo de retroalimentação positiva onde alguns especialistas treinados cedo recebem ligeiramente mais *tokens*, melhoram mais rápido, ganham *logits* maiores do roteador e capturam rapidamente 99% de todos os *tokens* — deixando os demais especialistas como peso morto e criando *stragglers* severos na GPU sob *Expert Parallelism*.

1. **Perda Auxiliar Clássica de Balanceamento de Carga (Switch / GShard / Mixtral):**
   Adiciona uma penalidade diferenciável à perda de treinamento sobre um *batch* de $T$ *tokens*:
   $$\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^{E} f_i \cdot P_i$$
   onde $f_i = \frac{1}{T K} \sum_{t=1}^{T} \mathbb{I}(i \in \mathcal{T}_t)$ é a fração real de seleções roteadas para o especialista $i$, e $P_i = \frac{1}{T} \sum_{t=1}^{T} p_{t,i}$ é a probabilidade média do roteador atribuída ao especialista $i$ (frequentemente pareada com uma pequena ***router z-loss*** $\mathcal{L}_z = \frac{1}{T} \sum_t (\log \sum_i e^{h_{t,i}})^2$ para evitar explosão dos *logits*).
   * **Desvantagem:** Ajustar $\alpha$ cria um *trade-off* adversarial: pequeno demais causa *routing collapse*; grande demais força o roteador a empurrar *tokens* para especialistas subótimos puramente para satisfazer carga uniforme, degradando diretamente a *perplexity*.

2. **Balanceamento por Viés Sem Perda Auxiliar (*Auxiliary-Loss-Free Bias Balancing*, DeepSeek-V3):**
   Remove completamente $\mathcal{L}_{\text{aux}}$ do objetivo de gradiente ($\alpha = 0$) e em vez disso introduz um termo de viés dinâmico não diferenciável por especialista $b_i$ usado **apenas durante a seleção do índice *Top-$K$***:
   $$\mathcal{T}_t = \text{TopK}\!\left(\{s_{t,i} + b_i\}_{i=1}^E,\; K\right), \qquad g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{T}_t} s_{t,j}}$$
   Note que o viés $b_i$ desloca *qual* especialista ganha o *slot Top-$K$*, enquanto o peso de escala da saída $g_{t,i}$ ainda usa a afinidade **pura, sem viés** $s_{t,i}$. Após cada passo de treinamento, se o especialista $i$ recebeu mais *tokens* que a média, $b_i \leftarrow b_i - \gamma$; se subcarregado, $b_i \leftarrow b_i + \gamma$ (com taxa de atualização $\gamma \approx 10^{-3}$). Em tempo de inferência, $b_i$ é congelado como um vetor estático de viés do roteador, alcançando balanceamento de carga quase perfeito sem comprometer a qualidade da modelagem de linguagem.

---

## 3. Especialistas Compartilhados vs. Especialistas Roteados (DeepSeekMoE)

*MoEs* tradicionais de granularidade grossa (como Mixtral $E=8, K=2$) sofrem de **redundância de conhecimento**: capacidades sintáticas e fundamentais comuns (ex.: pontuação, gramática básica, entidades comuns) precisam ser duplicadas independentemente através de múltiplos especialistas roteados porque nenhum especialista individual enxerga todo *token*.

O **DeepSeekMoE** resolve isso através de dois mecanismos arquiteturais:
1. **Especialistas Compartilhados ($N_s$):** Um conjunto dedicado de $N_s$ especialistas (ex.: $N_s = 1$ ou $2$) que **todo *token* executa incondicionalmente** com peso $1{,}0$, contornando o roteador. Eles capturam representações universais entre domínios.
2. **Segmentação Fina de Especialistas ($N_r$):** Em vez de 8 especialistas enormes, a largura intermediária restante da FFN é fatiada em $N_r$ especialistas estreitos (ex.: $N_r = 64$ ou $256$, cada um com $d_{\text{ffn}}^{\text{expert}} = 2048$ no DeepSeek-V3 vs. $14336$ no Mixtral), ativando $K = 8$ deles.
   * As combinações combinatórias saltam de $\binom{8}{2} = 28$ para $\binom{256}{8} \approx 4{,}2 \times 10^{14}$, impulsionando drasticamente a especialização.

$$y_{\text{MoE}}(x_t) = x_t + \sum_{s=1}^{N_s} \text{FFN}_s^{\text{shared}}(x_t) + \sum_{i \in \mathcal{T}_t} g_{t,i} \cdot \text{FFN}_i^{\text{routed}}(x_t)$$

```mermaid
flowchart TD
    In["Estado Oculto x_t após Atenção + RMSNorm"] --> Shared["Shared Experts (N_s sempre ativos, contornam roteador)"]
    In --> Router["Projeção Linear do Roteador: h = x_t * W_g"]
    Router --> Gate["Gating: Sigmoid/Softmax + Bias + Seleção Top-K"]
    Gate -->|"Despachar token para K especialistas ativos"| Exp0["Especialista 0 (Inativo para x_t)"]
    Gate -->|"Peso g_1"| Exp1["Especialista 1 (Selecionado)"]
    Gate -->|"Peso g_k"| ExpK["Especialista i (Selecionado)"]
    Gate --> ExpN["Especialista E-1 (Inativo)"]
    Shared --> Sum["Soma Residual: x_t + y_shared + Soma(g_i * y_i)"]
    Exp1 --> Sum
    ExpK --> Sum
    Exp0 -.->|"Pulado"| Sum
    ExpN -.->|"Pulado"| Sum
```

---

## 4. *Expert Capacity*, *Token Dropping* e Execução *Grouped GEMM*

Como GPUs atingem eficiência de pico em formas uniformes de tensores, *frameworks MoE* iniciais (GShard, Switch Transformer) impunham um *buffer* fixo de ***Expert Capacity* ($C$)** por especialista para um *batch* de $T$ *tokens*:

$$C = \left\lceil \frac{T \cdot K}{E} \cdot \text{CF} \right\rceil$$

onde $\text{CF} \ge 1{,}0$ é o ***Capacity Factor*** (tipicamente $1{,}0\text{--}1{,}5$).
* **Alocação de *Buffer*:** Cada especialista recebe um tensor de entrada estático de forma `[C, d_model]`, permitindo uma única multiplicação matricial em lote uniforme (`torch.bmm`) sobre todos os `E` especialistas: `[E, C, d_model] @ [E, d_model, d_ffn]`.
* ***Token Dropping*:** Se mais do que $C$ *tokens* forem roteados para um especialista popular ("quente"), os *tokens* excedentes além da capacidade $C$ são descartados (*dropped*) — contornando a FFN do especialista completamente e propagando-se apenas pela conexão residual ($x_t + 0$). Por outro lado, especialistas subcarregados desperdiçam computação e largura de banda HBM multiplicando *slots* preenchidos com zero (*zero-padded*).
* **Inferência *MoE* Sem Descarte (*Dropless*, MegaBlocks / *Grouped GEMM*):** Motores modernos de inferência (vLLM, SGLang, TensorRT-LLM) evitam o *token dropping* completamente durante o serviço ($\text{CF} = \infty$). Em vez de preencher todo especialista até um comprimento fixo $C$ ou rodar um *loop* `for` lento em Python com $E$ lançamentos separados de *kernel*, o motor ordena/permuta *tokens* na memória para que *tokens* atribuídos ao mesmo especialista fiquem contíguos, e então lança um único *kernel* ***Grouped GEMM***. Isso executa multiplicações matriciais de $M_i$ variável ($M_i \times K \times N$) através de todos os especialistas ativos em um único lançamento na GPU sem preencher zeros nem descartar *tokens*.

---

## 5. O Gargalo de Leitura de Pesos da HBM Durante o *Decode*

Um equívoco difundido é que um modelo *MoE* com $37\text{B}$ parâmetros ativos roda tão rápido quanto um modelo denso de $37\text{B}$ durante o *Decode*. Na realidade, **em *batch sizes* pequenos a moderados, o *MoE* perde sua aceleração de parâmetros ativos para a largura de banda de leitura de pesos da HBM.**

A razão é simples: em um modelo denso, todo *token* em um *batch* de $B$ requisições usa os **mesmos** pesos, então a GPU lê esses pesos da HBM uma vez e os reutiliza $B$ vezes. Em um modelo *MoE*, requisições diferentes no *batch* roteiam para especialistas **diferentes** — assim, mesmo que cada *token* individual toque apenas $K$ especialistas, a *união* dos especialistas necessários pelo *batch* rapidamente se aproxima de todos os $E$ especialistas, forçando a GPU a transmitir quase todos os $P_{\text{total}}$ pesos da HBM enquanto cada especialista recebe apenas um punhado de *tokens*.

### 5.1 Prova Matemática: Especialistas Ativos Esperados vs. *Batch Size* $B$

Durante o *Decode*, um *batch* de $B$ requisições independentes fornece $M = B$ *tokens* por passo (1 *token* por sequência). Suponha que o roteador distribua *tokens* aproximadamente de forma uniforme entre $E$ especialistas, selecionando $K$ especialistas distintos por *token*. A probabilidade de qualquer **único** especialista $i$ **não** ser escolhido por um dado *token* é $1 - \frac{K}{E}$. Através de $B$ *tokens* independentes, a probabilidade de o especialista $i$ ser selecionado por **pelo menos um** *token* no *batch* é:

$$P(\text{especialista } i \text{ atingido}) = 1 - \left(1 - \frac{K}{E}\right)^B$$

Pela linearidade da esperança, o número esperado de especialistas distintos que precisam ser carregados da HBM e executados em um único passo de *Decode* é:

$$\mathbb{E}[E_{\text{active}}(B)] = E \cdot \left[1 - \left(1 - \frac{K}{E}\right)^B\right]$$

Enquanto isso, o número médio de *tokens* processados **por especialista ativo** é apenas:

$$\bar{M}_{\text{expert}}(B) = \frac{B \cdot K}{\mathbb{E}[E_{\text{active}}(B)]} \xrightarrow{B\text{ grande}} \frac{B \cdot K}{E}$$

### 5.2 Colapso Numérico Concreto: Mixtral 8x7B vs. DeepSeek-V3

Avalie ambos os modelos em uma H100 (*ridge point* BF16 $I^* = 295{,}3\text{ FLOPs/B}$, ou FP8 $I^* = 591\text{ FLOPs/B}$):

| *Batch Size* $B$ | Mixtral 8x7B ($E=8, K=2$): $\mathbb{E}[E_{\text{active}}]$ | Mixtral: Média *Tokens* / Especialista | DeepSeek-V3 ($E=256, K=8$): $\mathbb{E}[E_{\text{active}}]$ | DeepSeek-V3: Média *Tokens* / Especialista | Regime de Intensidade Aritmética |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **$B = 1$** | $2{,}0$ ($25\%$) | $1{,}00$ | $8{,}0$ ($3{,}1\%$) | $1{,}00$ | **GEMV Severo** ($I \approx 1$ FLOP/B) |
| **$B = 4$** | $5{,}47$ ($68{,}4\%$) | $1{,}46$ | $30{,}5$ ($11{,}9\%$) | $1{,}05$ | **GEMV** ($I \approx 1\text{--}1{,}5$ FLOP/B) |
| **$B = 16$** | $7{,}92$ ($99{,}0\%$) | $4{,}04$ | $102{,}0$ ($39{,}8\%$) | $1{,}25$ | ***Memory-Bound*** ($I \approx 1{,}3\text{--}4$ FLOP/B) |
| **$B = 64$** | $8{,}00$ ($100\%$) | $16{,}0$ | $222{,}5$ ($86{,}9\%$) | $2{,}30$ | ***Memory-Bound*** ($I \approx 2{,}3\text{--}16$ FLOP/B) |
| **$B = 256$** | $8{,}00$ ($100\%$) | $64{,}0$ | $255{,}9$ ($99{,}97\%$) | $8{,}00$ | **Ainda *Memory-Bound*!** ($I \approx 8\text{--}63$ FLOP/B) |

Olhe de perto para **$B = 64$** no DeepSeek-V3 ($671\text{B}$ totais / $37\text{B}$ ativos):
* Um modelo **Denso de 37B** em $B = 64$ lê **$37\text{B}$ pesos uma vez** da HBM ($M = 64 \implies I_{\text{BF16}} \approx 62\text{ FLOPs/B}$).
* O **DeepSeek-V3** em $B = 64$ atinge **$222{,}5$ de $256$ especialistas** por camada, forçando o *cluster* de GPUs a transmitir **$\sim 585\text{B}$ parâmetros** da HBM a cada único passo de *decode* — **15,8x mais tráfego de pesos na HBM** do que um modelo denso de 37B — enquanto cada especialista executa um GEMM ultrafino com uma média de **apenas $2{,}3$ *tokens*** ($I_{\text{BF16}} \approx 2{,}3\text{ FLOPs/B}$)!

Para empurrar cada especialista roteado no DeepSeek-V3 ($E=256, K=8$) até um *ridge point* BF16 da H100 de $M^*_{\text{expert}} \approx 326$ *tokens* por especialista, o *batch size* total de *decode* teria de alcançar:

$$B^*_{\text{MoE}} \approx \frac{E}{K} \cdot M^* = \frac{256}{8} \times 326 = \mathbf{10.432\text{ tokens concorrentes}}$$

Mesmo em $B = 1$ (*decode* de usuário único), enquanto o *MoE* lê apenas $P_{\text{active}}$ ($37\text{B}$) em vez de $P_{\text{total}}$ ($671\text{B}$), ***Prefill* vs. *Decode* divergem drasticamente**:

```mermaid
sequenceDiagram
    participant Batch as "Batch de Tokens de Entrada"
    participant Router as "Roteador Top-K"
    participant HBM as "Pesos dos Especialistas na HBM3"
    participant TC as "Tensor Cores"

    Note over Batch,TC: PREFILL (M = 4096 tokens, E = 256, K = 8 -> ~128 tokens/especialista)
    Batch->>Router: Computar logits para 4096 tokens
    Router-->>Batch: Agrupar tokens por ID do Especialista (M_i ~ 128)
    HBM->>TC: Transmitir Pesos do Especialista uma vez por grupo
    TC->>TC: Grouped GEMM Denso (M_i = 128, Alto Reuso)

    Note over Batch,TC: DECODE (M = 64 tokens, E = 256, K = 8 -> ~2,3 tokens/especialista)
    Batch->>Router: Computar logits para 64 tokens
    Router-->>Batch: 222 de 256 especialistas recebem 1 a 3 tokens cada
    HBM->>TC: Transmitir 87% de TODOS os 671B Pesos de Especialistas da HBM
    TC->>TC: GEMV Fino (M_i ~ 2,3, Travado na Largura de Banda HBM)
```

### Consequências de Engenharia para Serviço de *MoE*
1. **Amplificação de *Batch Size* via *Data Parallel Attention* + *Expert Parallelism* (EP):** Como cada *rank* de GPU não comporta 671B pesos sozinho (nem 10.432 *KV caches*), *MoEs* de fronteira executam **Atenção com *Data Parallelism*** entre ex. 32–64 GPUs (cada uma segurando um pequeno *batch* local de *decode* $B_{\text{local}}$) e fazem **despacho *All-to-All*** de todos os *tokens* para um *pool* compartilhado de ***Expert Parallelism*** de modo que $B_{\text{global}} = 64 \times B_{\text{local}}$ agregue *tokens* suficientes por especialista para amortizar leituras de pesos da HBM.
2. **Quantização de Pesos (FP8 / FP4) é Duplamente Valiosa para *Decode* de *MoE*:** Reduzir pela metade os pesos dos especialistas de BF16 para FP8 ou FP4 corta a parede de *streaming* de pesos da HBM pela metade diretamente proporcional à ITL.
3. **Desagregação *Prefill*/*Decode*:** Separar o *Prefill* ($M_{\text{expert}} \gg 100$) do *Decode* impede que grandes *batches* de *Prefill* travem passos de *Decode* sensíveis à latência enquanto permite que os *pools* de *Decode* escalem *batching* e EP independentemente.

---

**Navegação:** [← 03. Memória de Atenção e Contextos Longos](./03-attention-memory-and-long-contexts.md) | [Visão Geral do Estágio 3](./README.md) | [Próximo: 05. Métricas de Eficiência: MFU e MBU →](./05-efficiency-metrics-mfu-and-mbu.md)
