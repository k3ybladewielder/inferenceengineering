# 04 — Esparsidade e *Pruning*

[← 03 — Execução em Hardware (`W4A16` vs. `W8A8`)](./03-hardware-execution-w4a16-vs-w8a8.md) · [Índice do Estágio 6](./README.md) · **Próximo:** [05 — Avaliação Científica de Qualidade →](./05-scientific-quality-evaluation.md)

---

*Pruning* encolhe uma rede neural definindo pesos redundantes como zero exato, mas as GPUs só conseguem transformar esses zeros em acelerações reais quando eles seguem um padrão rígido e amigável ao hardware. Este documento explica como a esparsidade estruturada `2:4` da NVIDIA funciona no silício, por que ela precisa ser pareada com quantização para acelerar a geração de *tokens* e como algoritmos modernos fazem *pruning* em modelos de 70B parâmetros em minutos.

## Conceitos e Terminologia

Todos os termos técnicos, mecanismos de hardware, formatos numéricos e algoritmos de *pruning* usados neste documento são definidos abaixo em ordem de dependência:

1. **Execução em GPU e Taxonomia de Esparsidade:**
   * ***Pruning* e Esparsidade:** *Pruning* define pesos selecionados do modelo $W \in \mathbb{R}^{K \times N}$ como exatamente `0.0`; esparsidade é a fração de entradas zeradas.
   * ***Warp*, `SIMT` e *Warp Divergence*:** Um *warp* são 32 *threads* da GPU executando a mesma instrução em passo síncrono (`SIMT`: *Single Instruction, Multiple Threads*). *Warp divergence* ocorre quando *threads* tomam ramos `if/else` diferentes, forçando execução serializada.
   * **Leituras Não Coalescidas e `CSR` / `CSC` / `COO`:** Leituras não coalescidas ocorrem quando *threads* buscam endereços espalhados de memória. `CSR` (*Compressed Sparse Row*), `CSC` (*Compressed Sparse Column*) e `COO` (*Coordinate list*) são formatos esparsos gerais que armazenam índices de coordenadas de 16 a 32 bits por valor não nulo.
   * ***Coarse Structured Pruning*:** Remover cabeças de atenção inteiras, canais de *MLP* ou camadas *Transformer* para produzir uma matriz densa menor.
   * **Esparsidade Semi-Estruturada (`2:4`):** Um padrão imposto pelo hardware em que todo bloco contíguo de 4 elementos ao longo da dimensão de redução $K$ contém no máximo 2 valores não nulos (pelo menos 2 zeros).
   * **Índices de Metadados de 2 Bits (`E`) e *Nibble*:** Na compressão `2:4`, cada um dos 2 não nulos sobreviventes em um bloco de 4 elementos é marcado por um índice de posição de 2 bits (`00`, `01`, `10`, `11`), formando um *nibble* de 4 bits por bloco de 4 elementos.

2. **Hardware de GPU, Memória e Formatos de Precisão:**
   * ***HBM* / *HBM3*, `SMEM`, Registradores e *SM Occupancy*:** Memória principal da GPU fora do *chip* (*HBM*/*HBM3*), *Shared Memory* (`SMEM`) *on-chip*, registradores por *thread* e *SM occupancy* (quão completamente *warps* ativos mantêm ocupados os *Streaming Multiprocessors*).
   * ***MAC*, *FLOPs*, *TFLOPS* e *ISA*:** *Multiply-Accumulate* (`a * b + c`), operações em ponto flutuante (*FLOPs*), trilhões de *FLOPs*/seg (*TFLOPS*) e *Instruction Set Architecture* (*ISA*, o conjunto de instruções nativo da GPU).
   * ***Tensor Cores*, *Sparse Tensor Cores* (`mma.sp.sync`, `wgmma.mma_async.sp`), `MUX` e `cusparseLt`:** Unidades de hardware de multiplicação matricial operando sobre *tiles* fixos. *Sparse Tensor Cores* (expostos via biblioteca `cusparseLt` da NVIDIA) usam multiplexadores 2:1 em hardware (`MUX`) guiados pelos índices de metadados de 2 bits para pular ativações zeradas e dobrar o *throughput* lógico em $K$.
   * **`FP16`, `BF16`, `FP8`, `INT8`, `INT4`, `FP4`, `FP32`, `W4A16` e `W8A8`:** Formatos numéricos de 16, 8, 4 e 32 bits e esquemas de precisão peso/ativação (`W4A16` = pesos de 4 bits, ativações de 16 bits; `W8A8` = pesos de 8 bits, ativações de 8 bits).
   * ***Prefill*, *Decode*, *TTFT* e `Marlin` / `Sparse-Marlin`:** *Prefill* processa *tokens* do *prompt* em paralelo (*compute-bound*, governando *Time to First Token* ou `TTFT`); *decode* gera *tokens* de saída um passo por vez (*memory-bound*). `Marlin` é um *kernel* rápido fusionado `W4A16`; `Sparse-Marlin` estende-o para pesos `INT4` comprimidos em `2:4`.

3. **Algoritmos de *Pruning* e Recuperação:**
   * ***Post-Training Pruning* (*PTP*) vs. `LoRA` / `Sparse-QAT`:** *PTP* faz *pruning* em um modelo treinado em minutos/horas usando ~128 sequências de calibração sem retreino completo; `LoRA` (*Low-Rank Adaptation*) e `Sparse-QAT` (*Sparse Quantization-Aware Training*) executam *fine-tuning* leve de recuperação nos pesos sobreviventes.
   * ***Naive Magnitude Pruning*, `RTN` e *Activation Outliers*:** Zerar os menores $|W_{ij}|$ (como a quantização ingênua *Round-to-Nearest* `RTN`) falha porque pesos minúsculos multiplicados por enormes *activation outliers* ($X_j$) ainda afetam fortemente as saídas.
   * **`Wanda` e Norma $\ell_2$ ($\|X_j\|_2$):** Um método de *pruning* sem atualizações que pontua cada peso por $S_{j,n} = |W_{j,n}| \cdot \|X_j\|_2$, onde $\|X_j\|_2$ é a norma euclidiana ($\ell_2$) do canal de entrada $j$ ao longo dos *tokens* de calibração.
   * **`SparseGPT`, `OBS` (*Optimal Brain Surgeon*), `GPTQ`, Hessiana ($H$), $H^{-1}$ e Decomposição de Cholesky:** `SparseGPT` adapta a compensação de curvatura de segunda ordem de *OBS*/*GPTQ* (usando uma Hessiana de entrada amortecida $H = 2XX^\top + \lambda I$, $H^{-1}$ invertida por Cholesky e atualizações preguiçosas em blocos $B=128$) para ajustar analiticamente pesos sobreviventes de modo que absorvam o sinal perdido dos pesos zerados — e consegue fazer *pruning* e quantização em conjunto.

---

## 1. Taxonomia da Esparsidade no Silício da GPU

O *pruning* remove parâmetros redundantes de matrizes de pesos $W \in \mathbb{R}^{K \times N}$ definindo entradas selecionadas como zero exato (`0.0`). No PyTorch, zerar 50% de um tensor (`W[mask] = 0`) deixa `X @ W` rodando exatamente na mesma velocidade porque *kernels* densos de `matmul` ainda carregam e multiplicam cada zero. Trocar para formatos esparsos gerais como `CSR` ou `COO` ajuda em CPUs com *loops* cheios de desvios, mas em GPUs massivamente paralelas — onde 32 *threads* em um *warp* executam em passo síncrono (`SIMT`) e *Tensor Cores* operam estritamente sobre *tiles* matriciais rígidos (`16×8×16`, `64×N×32`) — índices irregulares espalham leituras de memória e travam *warps*. Consequentemente, a **estrutura geométrica** dos zeros determina se o *pruning* acelera a inferência ou na verdade a *desacelera*:

| Tipo de Esparsidade | Restrição de Padrão | *Overhead* de Armazenamento | Suporte em *Tensor Cores* da GPU? | Impacto Típico na Inferência |
| :--- | :--- | :--- | :---: | :--- |
| **Esparsidade Não Estruturada** | Pesos individuais arbitrários zerados | Alto (índices `CSR`/`CSC`/`COO`: 16–32 bits por não nulo) | **Não** | Mais lenta que denso até >90%–95% de esparsidade (leituras não coalescidas + *warp divergence*) |
| ***Coarse Structured Pruning*** | Cabeças de atenção inteiras, canais de *MLP* ou camadas *Transformer* removidos | **Zero** (produz uma matriz densa menor) | **Sim** (*Tensor Cores* densos padrão) | Aceleração imediata, mas queda severa de acurácia acima de ~15%–25% de *pruning* sem retreino |
| **Esparsidade Semi-Estruturada (`2:4`)** | Pelo menos **2 zeros em cada bloco contíguo de 4 elementos** ao longo de $K$ | **Baixo** (2 bits por não nulo armazenado = 4 bits por bloco de 4 elementos) | **Sim** (*Sparse Tensor Cores* NVIDIA *Ampere* / *Hopper* / *Blackwell*) | **Redução de 50% nos valores de peso + 2× no pico de *FLOP/s* matemáticos de *Tensor Cores*** |

---

## 2. Esparsidade Estruturada `2:4` da NVIDIA: Mecânica de Silício e Memória

Introduzida na NVIDIA *Ampere* (A100) e mantida através da *Hopper* (H100) e *Blackwell* (B200), a **esparsidade estruturada `2:4`** impõe uma invariante estrita em hardware ao longo da dimensão de redução ($K$) de uma matriz de pesos (ou operando $A$ nas convenções de `cusparseLt` / `mma.sp`):

> **Invariante `2:4`:** Todo vetor contíguo de 4 elementos ao longo da dimensão de redução $K$ contém **no máximo 2 valores não nulos** (isto é, pelo menos 2 zeros).

### 2.1 *Layout* de Armazenamento Comprimido e Matemática Exata de Orçamento de Bits

Suponha que um grupo de 4 elementos em $K$ seja `[0.0, 1.42, 0.0, -0.87]`:
1. ***Array* de Valores (`W_compressed`):** Armazena apenas os 2 elementos não nulos contiguamente: `[1.42, -0.87]`, reduzindo o armazenamento de valores em exatamente **50%** (de $K \times N$ para $(K/2) \times N$).
2. ***Array* de Índices de Metadados (`E`):** Precisa codificar de quais 2 posições dentre `{0, 1, 2, 3}` os dois não nulos vieram. Há $\binom{4}{2} = 6$ combinações válidas, cada uma unicamente identificada por **dois índices de 2 bits**:
   * No nosso exemplo `[0.0, 1.42, 0.0, -0.87]`:
     * Não nulo #0 (`1.42`) está na posição **`1` (`01_2`)**.
     * Não nulo #1 (`-0.87`) está na posição **`3` (`11_2`)**.
   * *Nibble* de metadados de 4 bits empacotado para o grupo: **`[11 | 01]_2`**.
   * Observe que **2 bits por valor não nulo armazenado** equivale a **4 bits por bloco original de 4 elementos** = **1 bit por parâmetro original**.

#### Nuance Crucial: A Economia Real de Memória Depende da Largura de Bits do Elemento!

Um equívoco generalizado é achar que a esparsidade `2:4` corta a pegada de memória em 50%. Na realidade, os **4 bits fixos de metadados por bloco de 4 elementos (1 bit/param original)** consomem uma fração cada vez maior do total de *bytes* à medida que a precisão do elemento cai:

| Formato Base | Bloco de 4 Elementos Não Comprimido | Valores Comprimidos (2 Não Nulos) | Metadados (2 × 2-bit) | Bloco Comprimido Total | Bits Efetivos / Param Original | **Tamanho Real vs. Denso** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FP16 / BF16`** (16 bits) | $64\text{ bits}$ | $32\text{ bits}$ | $4\text{ bits}$ | **$36\text{ bits}$** | **$9.0\text{ bits}$** | **$56.25\%$** (43,75% economizados) |
| **`FP8 / INT8`** (8 bits) | $32\text{ bits}$ | $16\text{ bits}$ | $4\text{ bits}$ | **$20\text{ bits}$** | **$5.0\text{ bits}$** | **$62.50\%$** (37,50% economizados) |
| **`INT4 / FP4`** (4 bits) | $16\text{ bits}$ | $8\text{ bits}$ | $4\text{ bits}$ | **$12\text{ bits}$** | **$3.0\text{ bits}$** | **$75.00\%$** (25,00% economizados) |

*(Observação: Para `INT4`, o hardware `mma.sp` Ampere/Hopper da NVIDIA lida com metadados de 4 bits por par de 2 elementos ou regras de grupo de 4 bits de forma diferente dependendo da geração da ISA — ex.: `wgmma.sp` da Hopper suporta nativamente `FP16`/`BF16`/`FP8`/`INT8`, enquanto kernels `INT4` `2:4` frequentemente desempacotam para `FP16`/`INT8` ou usam instruções esparsas `FP4` da Blackwell. Mesmo em `INT4` `2:4` empacotado em software, valores de 4 bits + metadados de 4 bits a cada 4 pesos resultam em $12 / 4 = 3.0$ bits/param no mínimo antes dos fatores de escala!)*

### 2.2 Como *Sparse Tensor Cores* Alcançam 2× de *Throughput* de Computação

Dentro de uma instrução de *Sparse Tensor Core* (`mma.sp.sync` na *Ampere*/*Ada*, `wgmma.mma_async.sp` na *Hopper*), o hardware pareia uma matriz de pesos comprimida com uma matriz de ativações densa sem desperdiçar multiplicadores em zeros:
1. O hardware carrega o operando de peso **comprimido** ($K/2$ elementos não nulos) junto com seus **índices de metadados de 2 bits**, e carrega o *tile* de ativação **denso completo** ($K$ elementos) na memória *on-chip*.
2. **Multiplexadores 2:1** em hardware (`MUX` — chaves seletoras digitais rápidas) embutidos diretamente no *datapath* do *Tensor Core* leem cada índice de 2 bits e roteiam *apenas* os 2 elementos de ativação correspondentes de cada fatia de 4 elementos de $X$ para os multiplicadores, descartando as 2 posições onde o peso é zero.
3. Como cada multiplicador executa apenas **metade das operações *MAC*** por unidade de área de silício, o dobro de elementos lógicos em $K$ conclui por ciclo de *clock* — dobrando o pico de *throughput* matemático dos *Tensor Cores*:
   * **Pico Esparso `FP16` da H100 SXM5:** $1{,}979\text{ TFLOPS}$ (vs. $989\text{ TFLOPS}$ denso).
   * **Pico Esparso `FP8` da H100 SXM5:** $3{,}958\text{ TFLOPS}$ (vs. $1{,}979\text{ TFLOPS}$ denso).

---

## 3. Algoritmos de *Pruning* Pós-Treinamento para LLMs

O *pruning* `2:4` tradicional exigia um caro **Retreino Consciente de Quantização/*Pruning*** (ex.: mais de 50B de *tokens* de *fine-tuning*). O *post-training pruning* (*PTP*) moderno alcança esparsidade `2:4` em **minutos a horas** em uma única GPU usando apenas 128 sequências de calibração.

### 3.1 Por que o *Pruning* Ingênuo por Magnitude Falha

Fazer *pruning* dos menores pesos $|W_{ij}|$ dentro de cada grupo de 4 elementos falha em LLMs pela exata mesma razão pela qual a quantização ingênua `RTN` falha: ***activation outliers***. Um peso pequeno $W_{ij} = 0.01$ multiplicado por uma ativação *outlier* $X_j = 50.0$ contribui com $|0.50|$ para a saída, enquanto um peso maior $W_{ik} = 0.10$ multiplicado por $X_k = 0.1$ contribui com apenas $|0.01|$.

### 3.2 `Wanda`: *Pruning* por Pesos E Ativações

Introduzido por Sun et al. (2023), o ***Wanda*** exige **zero atualizações de pesos, zero inversões de Hessiana e zero retropropagação**.

#### Métrica de Importância e Comparação por Linha
Dada a matriz de pesos $W \in \mathbb{R}^{K \times N}$ (ou $W_{\text{out} \times \text{in}}$) e ativações de calibração $X \in \mathbb{R}^{M \times K}$, compute a norma $\ell_2$ de cada canal de *feature* de entrada $j$ ao longo de todos os $M$ *tokens* de calibração:

$$\| X_j \|_2 = \sqrt{\sum_{m=1}^{M} X_{m, j}^2}$$

A pontuação de importância do *Wanda* para o peso $W_{j, n}$ (conectando a *feature* de entrada $j$ ao neurônio de saída $n$) é:

$$S_{j, n} = |W_{j, n}| \cdot \| X_j \|_2$$

Para ***pruning* estruturado `2:4`**, particione cada linha do neurônio de saída $n$ em blocos contíguos de 4 elementos ao longo da dimensão de entrada $j$, e **zere os 2 pesos com os menores $S_{j, n}$ em cada bloco de 4**!

* **Por que funciona:** $S_{j, n}$ mede diretamente a perturbação $\ell_2$ na saída causada ao zerar o peso $W_{j, n}$ isoladamente: $\| W_{j, n} X_j \|_2 = |W_{j, n}| \cdot \| X_j \|_2$.
* **Velocidade de execução:** Computar $\|X_j\|_2$ leva um único *forward pass* de calibração (~1–5 minutos para um modelo de 70B).

### 3.3 `SparseGPT`: *Pruning* de Segunda Ordem + Compensação de Erro

Introduzido por Frantar & Alistarh (2023), o ***SparseGPT*** adapta o arcabouço da Hessiana de *Optimal Brain Surgeon* (*OBS*) / *GPTQ* ao *pruning*: **quando 2 pesos em um grupo de 4 elementos são forçados a zero, os 2 pesos sobreviventes restantes (e colunas posteriores) são ajustados analiticamente para absorver o sinal perdido!**

#### Mecânica do Algoritmo
1. Acumule a Hessiana de entrada compartilhada da camada $H = 2 X X^\top + \lambda I$ a partir de sequências de calibração e compute $H^{-1}$ via decomposição de Cholesky.
2. Processe colunas em blocos preguiçosos de $B = 128$ (assim como no *GPTQ*):
   * Compute a **pontuação de saliência *OBS*** para cada peso no bloco:
     $$\epsilon_{j, n} = \frac{W_{j, n}^2}{[H^{-1}]_{jj}}$$
     *(Observação: $[H^{-1}]_{jj}$ captura tanto a energia de ativação de entrada QUANTO as correlações entre canais!)*
   * Dentro de cada grupo-$K$ de 4 elementos, selecione os 2 pesos com o menor $\epsilon_{j, n}$ para formar a máscara binária de *pruning* $M_{j, n} = 0$.
   * Para cada peso podado ($M_{j, n} = 0$), compute o erro de *pruning* $E_{j, n} = W_{j, n} - 0$ e atualize todos os **pesos restantes não podados** no bloco e em blocos subsequentes via:
     $$\delta_F = -\frac{W_{j, n}}{[H^{-1}]_{jj}} \cdot H^{-1}_{:, j}$$
3. **Esparsidade + Quantização Conjuntas (`SparseGPT + INT4/FP8`):** Durante o mesmo *loop* de bloco, pesos não nulos sobreviventes (`M == 1`) são quantizados imediatamente (`quant(W_{j, n})`), e o erro *combinado* de *pruning* + quantização é compensado em todas as colunas restantes simultaneamente!

#### Comparação *Wanda* vs. *SparseGPT*

| Propriedade | ***Wanda* (`2:4`)** | ***SparseGPT* (`2:4`)** |
| :--- | :--- | :--- |
| **Base Matemática** | Norma de saída de primeira ordem $\|W_{j,n}\| \cdot \|X_j\|_2$ | Hessiana de segunda ordem $W_{j,n}^2 / [H^{-1}]_{jj}$ + reconstrução *OBS* |
| **Atualiza Pesos Sobreviventes?** | **Não** (mascaramento puro) | **Sim** (compensa o erro do *pruning* nos pesos não mascarados) |
| **Custo Computacional (Modelo 70B)** | ~2 minutos (sem inversão de matriz) | ~30–60 minutos (Cholesky + *GEMMs* de bloco) |
| **Acurácia em `2:4` (7B–70B)** | Forte em modelos grandes (70B), lacuna perceptível em modelos menores 7B/8B | **Acurácia estritamente maior** em `2:4`, especialmente para 7B–13B e `2:4` + `INT4` conjunto |

---

## 4. Combinando Esparsidade `2:4` com `INT4`/`FP8` e o Choque de Realidade *Roofline* no *Decode*

Uma questão crítica de engenharia de sistemas: **A esparsidade `2:4` acelera o *decode* de LLMs?**

### 4.1 Por que a Esparsidade `2:4` `FP16` Não Consegue Vencer o `W4A16` Denso no *Decode*

Considere o *decode* *batch-1* *memory-bandwidth-bound* em uma H100 (`3.35 TB/s`):
* **`FP16` Denso:** Transmite $16\text{ bits/param}$. Velocidade base de *decode* `1.0×`.
* **`2:4` Esparso `FP16`:** Transmite $9\text{ bits/param}$ (`56.25%` do `FP16`) + usa matemática 2× de *Sparse Tensor Cores*. Como o *decode* *batch-1* é 100% *HBM-bandwidth-bound*, o *speedup* máximo teórico é apenas $16 / 9 = \mathbf{1.78\times}$ (empiricamente **~1.3×–1.5×** devido ao carregamento de metadados e menor *SM occupancy*).
* **`W4A16` Denso (`Marlin`):** Transmite $4.125\text{ bits/param}$ (`25.8%` do `FP16`)! O *speedup* teórico é $16 / 4.125 = \mathbf{3.88\times}$!

**Conclusão principal:** Para *decode* *memory-bound*, **a esparsidade `2:4 FP16` é >2× mais lenta que o `W4A16` denso**, além de perder mais acurácia! A esparsidade `2:4` **só** faz sentido para inferência de LLMs quando **empilhada com quantização** ou durante ***prefill* *compute-bound* / *decode* em *batch* massivo**:

### 4.2 Empilhando `2:4` + `FP8`/`INT8` (`W8A8-2:4`) vs. `2:4` + `INT4` (`W4A16-2:4`)

1. **`W8A8-2:4` (`FP8` ou `INT8` + *Sparse Tensor Cores* `2:4`):**
   * **Pegada na *HBM*:** $5.0\text{ bits/param}$ (62,5% do `FP8` denso, apenas ligeiramente maior que `INT4` denso).
   * **Teto de computação (H100):** **$3{,}958\text{ TFLOPS}$** (4× `FP16` denso, 2× `FP8` denso!).
   * **Ponto ideal:** ***Prefill* *compute-bound*** e ***continuous serving* em *batch* muito alto** ($B > 300$), onde `FP8 2:4` alcança *TTFT* até ~1,6×–1,8× mais rápido que `FP8` denso com perda mínima de *perplexity* quando calibrado via `SparseGPT` ou `FP8` + leve recuperação *QAT*.
2. **`W4A16-2:4` (ex.: `Sparse-Marlin`: `INT4` + `2:4`):**
   * **Pegada na *HBM*:** $3.0\text{ bits/param}$ de carga útil + $\sim 0.25$ bits/param de escalas de grupo ($g=128$ ao longo de $K/2$ comprimido) $\approx \mathbf{3.25\text{ bits/param}}$ — cortando o tráfego na *HBM* em outros **~21%–25%** abaixo do `W4A16` denso!
   * **Realidade no *decode*:** `Sparse-Marlin` desempacota pesos `INT4` comprimidos em `2:4` e metadados de 2 bits em registradores, usando `mma.sp` de *Sparse Tensor Core* `FP16` (ou expandindo em `SMEM`/registradores) para atingir ***decode* *batch-1* ~1,2×–1,35× mais rápido** que `Marlin W4A16` denso E fazendo modelos maiores caberem em *VRAM* apertada.
   * **Ressalva de acurácia:** Descartar 50% dos pesos (`2:4`) *e* quantizar sobreviventes para 4 bits compõe duas fontes de erro não lineares. Em modelos <13B, `W4A16-2:4` pós-treinamento frequentemente causa degradação acentuada em raciocínio/código a menos que seja pareado com compensação conjunta do `SparseGPT` ou recuperação leve pós-*pruning* com `LoRA` (`Sparse-QAT`), ou restringido a camadas *MLP* menos sensíveis mantendo a Atenção densa.

---

## 5. *Layout* de Compressão `2:4` e Execução em *Sparse Tensor Cores*

### 5.1 *Layout* de Compressão `2:4` e Comparação de Orçamento de Bits

```mermaid
flowchart TD
    DENSE["Bloco K Denso de 4 Elementos: [ 0.00, 1.42, 0.00, -0.87 ]"] --> PRUNE["Aplica Máscara 2:4 do Wanda ou SparseGPT"]
    PRUNE --> VALS["Valores Não Nulos Comprimidos (2 Elementos): [ 1.42, -0.87 ]"]
    PRUNE --> META["Metadados de Índice 2-Bit (4 Bits Total): [ pos1=01, pos3=11 ]"]

    VALS --> FP16_B["FP16 2:4 = 32b vals + 4b meta = 36b (9.0 b/param, 56.25% do tamanho)"]
    META --> FP16_B

    VALS --> FP8_B["FP8 2:4 = 16b vals + 4b meta = 20b (5.0 b/param, 62.50% do tamanho)"]
    META --> FP8_B

    VALS --> INT4_B["INT4 2:4 = 8b vals + 4b meta = 12b (3.0 b/param, 75.00% do tamanho)"]
    META --> INT4_B
```

### 5.2 Busca de Metadados Esparsos e Execução Comprimida `mma.sp` no *Tensor Core*

```mermaid
sequenceDiagram
    autonumber
    participant HBM as "GPU HBM3"
    participant SMEM as "Shared Memory (SMEM)"
    participant MUX as "MUX de Ativação 2:1 do Tensor Core"
    participant STC as "Sparse Tensor Core (mma.sp / wgmma.sp)"

    HBM->>SMEM: Carrega pesos não nulos comprimidos W_comp (K/2 x N) + metadados 2-bit E
    HBM->>SMEM: Carrega tile completo de ativação densa X (M x K)
    SMEM->>MUX: Alimenta fatia densa de 4 elementos de X e metadados de 4 bits [idx0, idx1]
    MUX->>MUX: Seleciona 2 elementos de ativação correspondentes X[idx0] e X[idx1], descarta posições zero
    MUX->>STC: Transmite 2x ativações selecionadas + 2x pesos comprimidos W_comp
    STC->>STC: Executa produto escalar de meia largura a 2x throughput lógico em K (3958 TFLOPS FP8 na H100)
    STC-->>SMEM: Grava tile de saída acumulado em FP32 nos registradores / epílogo
```

---

[← 03 — Execução em Hardware (`W4A16` vs. `W8A8`)](./03-hardware-execution-w4a16-vs-w8a8.md) · [Índice do Estágio 6](./README.md) · **Próximo:** [05 — Avaliação Científica de Qualidade →](./05-scientific-quality-evaluation.md)
