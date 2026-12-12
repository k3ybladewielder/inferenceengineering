# 02 — *Outliers* e Calibração

[← 01 — Representação Numérica](./01-numerical-representation.md) · [Índice do Estágio 6](./README.md) · **Próximo:** [03 — Execução em Hardware (`W4A16` vs. `W8A8`) →](./03-hardware-execution-w4a16-vs-w8a8.md)

---

Simplesmente arredondar os números de um *large language model* para 8 bits ou 4 bits frequentemente arruína sua acurácia porque uma fração minúscula dos sinais internos dispara muito acima do restante. Algoritmos de calibração resolvem isso *offline* usando uma pequena amostra de texto para reescalar ou ajustar pesos antes do *deploy*, preservando a acurácia sem desacelerar a execução na GPU.

## Conceitos e Terminologia

Todos os termos técnicos, formatos numéricos, conceitos de hardware e algoritmos de calibração usados neste documento são definidos abaixo em ordem de dependência:

1. **Fundamentos de *Transformer* e Camadas Lineares:**
   * **Pesos ($W$), Ativações ($X$) e *Hidden States*:** Pesos são os parâmetros aprendidos de uma camada linear $Y = XW$ ($W \in \mathbb{R}^{K \times N}$); ativações (ou *hidden states*) são os tensores intermediários ($X \in \mathbb{R}^{M \times K}$) fluindo entre camadas para $M$ *tokens* ao longo de $K$ canais de entrada e $N$ neurônios de saída.
   * ***Residual Stream*, `LayerNorm` e `RMSNorm`:** O *residual stream* é a soma vetorial corrente passada através dos blocos *Transformer*; `LayerNorm` e `RMSNorm` são camadas de normalização que reescalam ativações para estabilizar magnitudes.
   * **`QKV`, `Out_proj` (`O_proj`), `V_proj`, `Gate/Up`, `Down_proj`, `SwiGLU` e `SiLU`:** Projeções padrão dentro de cada bloco *Transformer*. `QKV` cria vetores *Query*, *Key* e *Value*; `V_proj` e `O_proj` projetam saídas de *Value* e de atenção; `Gate/Up` e `Down_proj` formam a *MLP* *feed-forward* usando a ativação com *gating* `SwiGLU` (não linearidade `SiLU`).
   * ***Perplexity* (*PPL*) e Domínios *Out-of-Distribution* (*OOD*):** *Perplexity* mede a incerteza da modelagem de linguagem (menor é melhor). Domínios *OOD* são tipos de texto (como código, matemática ou texto não inglês) pouco representados na amostra de calibração.

2. **Conceitos de Quantização e *Outliers*:**
   * **`RTN` (*Round-to-Nearest*):** Quantização ingênua que arredonda todo número para seu valor de grade representável mais próximo sem ajustes de calibração.
   * **`FP16`, `BF16`, `INT8`, `INT4`, `UINT4`, `FP8` e `MXFP8`:** Formatos de 16 bits (`FP16`, `BF16`), 8 bits (`INT8`, `FP8`, `MXFP8` com escalas de bloco de 32 elementos) e 4 bits (`INT4` com sinal, `UINT4` sem sinal).
   * **`W8A8`, `W4A16`, `W3A16` e `W2A16`:** Abreviação de largura em bits onde `W` são os bits de peso e `A` são os bits de ativação (ex.: `W4A16` = pesos de 4 bits, ativações de 16 bits).
   * **Escala ($s$, $\Delta$), Escalonamento *Per-Token*, *Per-Channel* e *Group-Wise* ($g=128$):** Tamanhos de passo compartilhados por linha de *token*, por coluna de saída ou por fatia contígua de $g$ elementos ao longo de $K$.
   * ***Activation Outliers* e `LLM.int8()`:** *Activation outliers* são canais fixos de *features* ($\le 0.1\%$ de $K$) cujas magnitudes atingem $20\times$–$100\times$ valores normais em todo *token*. O `LLM.int8()` isolou essas colunas *outliers* em `FP16` mantendo colunas normais em `INT8`.
   * ***Attention Sink*:** *Tokens* iniciais/âncora que acumulam magnitudes de atenção ou ativação desproporcionalmente grandes.
   * **Conjunto de Calibração (*Calibration Dataset*: *Pile*, *C4*, *WikiText-2*):** Um pequeno conjunto de 128–512 sequências de texto representativas passadas pelo *forward pass* do modelo para coletar estatísticas de ativação sem retropropagação (*backpropagation*).

3. **Hardware da GPU e Execução de *Kernels*:**
   * ***GEMM*, Dimensão de Redução ($K$) e `GEMM` *BLAS*:** *General Matrix Multiply* ($Y = XW$) somando ao longo da dimensão interna compartilhada $K$; `GEMM` *BLAS* é uma rotina padrão de multiplicação matricial densa de alto desempenho.
   * ***Tensor Core* (`IMMA`), *GPU Warps* e *FLOPs*:** `IMMA` é a unidade de multiplicação matricial inteira do *Tensor Core*; um *warp* são 32 *threads* da GPU executando em passo síncrono; *FLOPs* contam operações aritméticas em ponto flutuante.
   * **Largura de Banda da *HBM*, Leituras Coalescidas e *Kernel Fusion* / Epílogo:** *HBM* é a memória fora do *chip* da GPU. Leituras coalescidas ocorrem quando *threads* adjacentes leem endereços contíguos de memória (*gathers* espalhados travam a *HBM*). *Kernel fusion* funde matemática *elementwise* ao final (epílogo) de um *kernel* precedente da GPU para evitar passadas extras pela memória.
   * ***Marlin Kernel* e `g_idx`:** Um *kernel* rápido e fusionado de GPU `W4A16`; `g_idx` é uma tabela de busca de índice de grupo usada quando colunas de peso são reordenadas.

4. **Algoritmos de Calibração e Ferramentas Matemáticas:**
   * **`SmoothQuant` ($\alpha$, $\text{diag}(s)$):** Um algoritmo `W8A8` que migra a dificuldade de quantização das ativações para os pesos via $Y = (X\text{diag}(s)^{-1})(\text{diag}(s)W)$, incorporando $s^{-1}$ na camada de normalização precedente.
   * **`AWQ` (*Activation-Aware Weight Quantization*) e Norma de Frobenius ($\|\cdot\|_F$):** Um algoritmo `W4A16` que protege o top 0,1%–1% de canais salientes de peso (selecionados pela magnitude média de ativação $\mathbf{s}_X$) escalando-os para cima antes da quantização, usando uma busca em grade de 20 pontos em $\alpha$ para minimizar a norma de Frobenius (erro quadrático matricial de reconstrução $\ell_2$).
   * **`GPTQ` e `OBQ` (*Optimal Brain Quantization*):** Métodos de quantização de segunda ordem que ajustam ativamente os pesos ainda não quantizados restantes para compensar o erro de arredondamento de pesos já quantizados.
   * **Hessiana ($H = 2XX^\top$), Hessiana Inversa ($H^{-1}$) e Multiplicadores de Lagrange:** $H$ é a matriz de curvatura de segunda ordem do erro quadrático de saída por camada; $H^{-1}$ codifica correlações entre canais usadas para resolver a minimização quadrática restrita de erro (via multiplicadores de Lagrange) para atualizações ótimas de pesos.
   * **Decomposição de Cholesky e Amortecimento (*Dampening* $\lambda I$, $\text{Tr}(H)$):** A decomposição de Cholesky fatora uma matriz definida positiva em fatores triangulares ($L L^\top$) para estabilidade numérica; *dampening* adiciona $\lambda I$ (proporcional ao traço $\text{Tr}(H)$, a soma das entradas da diagonal) para que os autovalores permaneçam positivos.
   * **`actorder` (`desc_act`):** Uma opção do *GPTQ* que quantiza colunas em ordem decrescente de $\text{diag}(H)$ (maior energia de ativação primeiro) para que as colunas restantes possam compensá-las.

---

## 1. O Fenômeno dos *Activation Outliers* em *Transformers* Grandes

Se pesos e ativações de *Transformers* fossem tensores gaussianos limpos e isotrópicos, a quantização ingênua *round-to-nearest* (`RTN`) para `INT8` ou `FP8` preservaria a acurácia sem esforço. Na realidade, assim que *Transformers* autorregressivos escalam além de **~6,7 bilhões de parâmetros**, ocorre uma transição de fase abrupta em seus *hidden states* internos — caracterizada sistematicamente pela primeira vez por Dettmers et al. (`LLM.int8()`, 2022).

### 1.1 Anatomia dos *Outliers* Emergentes de *Features*

1. **Disparidade Extrema de Magnitude ($20\times\text{--}100\times$):** Enquanto a vasta maioria (>99,9%) dos valores de ativação em $X \in \mathbb{R}^{M \times K}$ cai dentro de $[-3.0, +3.0]$, um subconjunto minúsculo de **canais fixos da dimensão oculta** (tipicamente $\le 0.1\%$ de $K$, ex.: 4 a 20 índices específicos dentre $K = 4096$ ou $8192$) exibe consistentemente magnitudes de **$20$ a $100+$**.
2. **Sistemático por Canal, Não Aleatório por *Token*:** Esses *outliers* **não** são picos isolados em *tokens* únicos. Uma vez que o modelo cruza o limiar de emergência de ~6,7B, os **exatos mesmos índices de canal $j \in \mathcal{O}$** disparam com alta magnitude ao longo de **todo *token* na sequência** e ao longo da **maioria das camadas *Transformer*** (impulsionados pela acumulação no *residual stream* através de `LayerNorm`/`RMSNorm` e mecanismos de *attention sink* / codificação de variância).
3. **Assimetria Entre Pesos e Ativações:**
   * **Pesos $W$** são regulares, suaves e bem-comportados entre canais (raramente excedendo $\pm 0.5$ a $\pm 2.0$), tornando direta a quantização de pesos em `INT8` ou `FP8`.
   * **Ativações $X$** exibem severa **variância inter-canais** (até $100\times$ entre colunas $k$), mantendo-se relativamente uniformes dentro de um dado canal $k$ ao longo dos *tokens* $m$.

### 1.2 Por que *Outliers* Quebram a Quantização Padrão de Ativações

Considere a **quantização dinâmica `INT8` *per-token*** em uma única linha de *token* $x_m \in \mathbb{R}^{K}$ onde o canal $j^* = 1024$ tem valor $x_{m, 1024} = 64.0$ e todos os outros 4095 canais ficam em $[-1.0, +1.0]$:

$$s_x[m] = \frac{\max_k |x_{m, k}|}{127} = \frac{64.0}{127} \approx 0.504$$

Todo canal normal com $|x_{m, k}| < 0.252$ arredonda identicamente para **`0`**, e os valores normais restantes em $[-1.0, +1.0]$ são comprimidos em apenas **5 níveis inteiros** (`{-2, -1, 0, +1, +2}`) — uma precisão efetiva de **~2,3 bits**!

```text
Índice do Canal k:    0       1       2   ...   1024 (Outlier)  ...  4095
Ativação Real x:   [ 0.21,  -0.48,   0.11, ... ,   64.00,       ..., -0.35 ]
Escala Per-Token:   64.0 / 127 = 0.5039
INT8 Quantizado q: [   0,     -1,      0,  ... ,    127,        ...,   -1  ]
x_hat Dequant:     [ 0.00,  -0.50,   0.00, ... ,   64.00,       ..., -0.50 ] -> Features normais obliteradas!
```

* **Por que o escalonamento de ativação *per-channel* ($s_x[k]$) não pode ser usado diretamente na *GEMM*:** Na notação do PyTorch, o escalonamento *per-token* computa `X.abs().max(dim=-1, keepdim=True)` (formato `[M, 1]`), que se fatora de forma limpa para fora de `X @ W`. Em contraste, escalonar ao longo da dimensão de *feature* $k$ (`X.abs().max(dim=0)`, formato `[1, K]`) senta-se ao longo da **dimensão de redução** de $Y_{mn} = \sum_{k=1}^K X_{mk} W_{kn}$. Uma escala $s_x[k]$ dependente de $k$ não pode ser fatorada para fora do produto escalar `IMMA`/`FP8` do *Tensor Core* sem dequantizar dentro do *loop* interno (a menos que se use escalonamento de bloco em hardware fino como `MXFP8` em $k=32$).
* **Por que a decomposição *mixed-precision* do `LLM.int8()` é lenta demais:** Dividir $X$ e $W$ em colunas *outliers* `FP16` ($\mathcal{O}$) e colunas normais `INT8` ($[K] \setminus \mathcal{O}$) requer coletar colunas não contíguas da memória, rodar duas *GEMMs* separadas e somar seus resultados — *overhead* que torna o `LLM.int8()` **mais lento que `FP16` puro** em GPUs modernas.

Para manter ***GEMMs* inteiras/`FP8`/`INT4` puras, densas e rápidas**, algoritmos de calibração transformam os pesos e escalas *offline* usando um pequeno conjunto de calibração (tipicamente 128–512 sequências de *Pile*/*C4*/*WikiText-2*) para que multiplicações matriciais padrão e contíguas preservem a acurácia.

---

## 2. *SmoothQuant*: Migrando a Dificuldade das Ativações para os Pesos

Introduzido por Xiao et al. (2023), o ***SmoothQuant*** resolve o gargalo dos *activation outliers* em `W8A8` com **zero *overhead* de *mixed-precision* em tempo de execução**, observando que ativações são difíceis de quantizar entre canais enquanto pesos são fáceis de quantizar nesses mesmos canais.

### 2.1 Equivalência Matemática via Migração de Escala Diagonal

Para qualquer projeção linear $Y = X W$ ($X \in \mathbb{R}^{M \times K}, W \in \mathbb{R}^{K \times N}$), podemos inserir uma matriz identidade $I = \text{diag}(s)^{-1} \text{diag}(s)$ para qualquer vetor positivo de suavização *per-channel* $s \in \mathbb{R}_{>0}^{K}$ sem alterar a saída matemática exata:

$$Y = X W = \left( X \, \text{diag}(s)^{-1} \right) \cdot \left( \text{diag}(s) \, W \right) = \widehat{X} \, \widehat{W}$$

Em termos de PyTorch, isso divide a coluna `j` de `X` por `s[j]` (`X / s[None, :]`) e multiplica a linha `j` de `W` por `s[j]` (`W * s[:, None]`). Dividir a coluna $j$ de $X$ por $s_j$ encolhe o canal *outlier* de ativação $j$ para dentro do intervalo normal, enquanto multiplicar a linha $j$ de $W$ por $s_j$ aumenta a magnitude da linha correspondente de pesos do canal de entrada — **migrando a dificuldade de quantização de $X$ para $W$** antes que qualquer um dos tensores seja arredondado.

### 2.2 Fator de Balanceamento $\alpha$

Quão grande deve ser $s_j$?
* Se $s_j$ for pequeno demais, $\widehat{X}_{:, j}$ ainda terá *outliers*.
* Se $s_j$ for grande demais, $\widehat{W}_{j, :}$ desenvolve *outliers* de peso que degradam a quantização *per-tensor*/*per-channel* dos pesos.

O *SmoothQuant* define a força ótima de migração usando um hiperparâmetro $\alpha \in [0, 1]$ calibrado a partir dos máximos de ativação *per-channel* sobre um conjunto de calibração:

$$s_j = \frac{\left( \max(|X_{:, j}|) \right)^{\alpha}}{\left( \max(|W_{j, :}|) \right)^{1 - \alpha}}$$

* **$\alpha = 0.5$** (padrão para OPT, BLOOM, LLaMA-1/2): Divide a dificuldade de intervalo dinâmico igualmente para que $\max(|\widehat{X}_{:, j}|)$ e $\max(|\widehat{W}_{j, :}|)$ tenham escala balanceada.
* **$\alpha \in [0.75, 0.85]$** (ex.: GLM-130B ou modelos com picos extremos de ativação): Transfere mais intervalo dinâmico para os pesos, que toleram melhor variância maior quando quantizados *per-channel*.

### 2.3 Incorporação *Offline* nos Pesos e Fusão em Tempo de Execução

Onde $\text{diag}(s)^{-1}$ executa durante a inferência?
1. **Projeções `QKV` de Atenção e `Gate/Up` da *MLP*:** Essas camadas são imediatamente precedidas por `LayerNorm` ou `RMSNorm`:
   $$\text{Norm}(x) = \frac{x - \mu}{\sigma} \odot \gamma + \beta$$
   Fundimos $\text{diag}(s)^{-1}$ diretamente nos parâmetros afins da normalização *offline*:
   $$\gamma' = \gamma \oslash s, \qquad \beta' = \beta \oslash s$$
   Resultado: **literalmente zero *FLOPs* ou leituras de memória extras em tempo de execução!**
2. **Projeções `Out_proj` de Atenção e `Down_proj` da *MLP*:** Nenhuma camada de normalização senta-se entre `V` $\to$ `O_proj` ou `SwiGLU` $\to$ `Down_proj`. Aqui, ou:
   * $s^{-1}$ é fundido nos pesos de saída precedentes de `V_proj` / `Up_proj` (para caminhos lineares como `V` $\to$ `O_proj` entre cabeças), OU
   * Para ativações não lineares (`SwiGLU`), uma multiplicação *elementwise* leve por $s^{-1}$ é fundida no *kernel* de epílogo de *SiLU*/quantização antes de `Down_proj`.

### 2.4 Modos de Falha do *SmoothQuant*

* **Colapso abaixo de 4 bits:** Migrar um *activation outlier* de $80\times$ para os pesos força linhas de pesos para cima em $\sim 9\times\text{--}30\times$. Em `INT8` (255 níveis), os pesos absorvem isso facilmente; em `INT4` (15 níveis), escalar uma linha arruína a precisão para o restante do tensor, a menos que escalonamento *group-wise* seja usado.
* **Sensibilidade a picos do conjunto de calibração:** Como $s_j$ usa $\max(|X_{:, j}|)$, um conjunto de calibração pouco representativo (ex.: *prompts* curtos fictícios sem código ou *tokens* multilíngues) subestima $s_j$ para certos canais, causando *clipping* em tempo de execução.

---

## 3. *AWQ*: *Activation-Aware Weight Quantization*

Enquanto o *SmoothQuant* mira `W8A8` (quantizando tanto pesos quanto ativações), o ***AWQ*** (Lin et al., 2023) mira **`W4A16`** (pesos de 4 bits, ativações de 16 bits).

### 3.1 Intuição Central: A Saliência dos Pesos Vive nas Ativações

Em `W4A16`, as ativações permanecem em `FP16`/`BF16`, de modo que *activation outliers* **não** sofrem *clipping* de quantização. Ainda assim, a quantização uniforme `RTN` `INT4` dos pesos degrada fortemente a *perplexity*. Por quê?

Considere um termo do produto escalar $y = \sum_{j=1}^K x_j w_j$. Um erro de arredondamento de peso $\Delta w_j = \hat{w}_j - w_j$ é amplificado linearmente pela **magnitude da ativação de entrada** $|x_j|$:

$$|\hat{y} - y| = \left| \sum_{j=1}^K x_j (\hat{w}_j - w_j) \right|$$

Se o canal $j^*$ tem $|x_{j^*}| = 40.0$ enquanto canais normais têm $|x_j| = 0.4$, um pequeno erro de arredondamento em $w_{j^*}$ causa uma **perturbação na saída $100\times$ maior** que o mesmo erro em $w_j$! Empiricamente, proteger apenas o **top 0,1%–1% dos canais salientes de peso** (selecionados pela magnitude média da ativação $\frac{1}{M}\sum_m |X_{m, j}|$, *não* pela magnitude do peso $|W_{j,:}|$) recupera quase integralmente a acurácia `FP16`.

### 3.2 Protegendo Pesos Salientes Sem *Mixed Precision*

Manter 1% das colunas de peso em `FP16` e 99% em `INT4` cria *layouts* de hardware esparso-densos irregulares que travam *warps* da GPU. O *AWQ* elimina *mixed precision* usando **escalonamento equivalente *per-channel*** $s_j \ge 1$ nos pesos, derivado por análise de erro:

Seja um grupo de pesos $w$ com escala de grupo $\Delta = \frac{\max(|w|)}{2^{b-1}-1}$ (simétrico) ou intervalo/15 (assimétrico), e erro de quantização $\text{Err}(Q(w)) = \Delta \cdot \text{RoundErr}(w/\Delta)$, onde $|\text{RoundErr}(\cdot)| \le 0.5$. Agora escale o canal saliente $j$ para cima por $s_j > 1$ antes de quantizar e divida a ativação $x_j$ por $s_j$:

$$Q(w_j \cdot s_j) \cdot \frac{x_j}{s_j} = \Delta' \cdot \left( \frac{w_j s_j}{\Delta'} + \text{RoundErr}\!\left(\frac{w_j s_j}{\Delta'}\right) \right) \cdot \frac{x_j}{s_j}$$

Assumindo que $w_j s_j$ não se torne o máximo dominante de todo o grupo (ou aumente $\Delta' \approx \Delta$ moderadamente enquanto reduz o passo relativo no canal $j$):

$$\text{Erro de Saída no Canal } j = \left( \frac{\Delta'}{\Delta} \cdot \frac{1}{s_j} \right) \cdot \Delta \cdot \text{RoundErr}(\cdot) \cdot x_j$$

Enquanto $\Delta' / \Delta < s_j$, escalar para cima o canal saliente $j$ encolhe seu erro de reconstrução na saída em até **$1/s_j$**! Entretanto, tornar $s_j$ arbitrariamente grande infla a escala do grupo $\Delta'$ e prejudica todos os canais *não salientes* no mesmo grupo.

### 3.3 Objetivo de Calibração por Busca em Grade

O *AWQ* resolve esse *trade-off* de forma limpa sem retropropagação nem inversão de Hessiana. Para cada camada/bloco:
1. Calcule o vetor de magnitude média de ativação *per-channel* $\mathbf{s}_X \in \mathbb{R}^K$, onde $s_{X, j} = \frac{1}{M}\sum_{m=1}^{M} |X_{m, j}|$.
2. Parametrize o vetor de escala candidato como $\mathbf{s} = \mathbf{s}_X^{\alpha}$ com $\alpha \in [0, 1]$ buscado sobre uma grade rápida de 20 pontos ($\alpha \in \{0.00, 0.05, \dots, 1.00\}$):
   $$\alpha^* = \arg\min_{\alpha \in [0, 1]} \left\| Q\!\left(W \cdot \text{diag}(\mathbf{s}_X^\alpha)\right) \left(\text{diag}(\mathbf{s}_X^\alpha)^{-1} X\right) - W X \right\|_F$$
3. Incorpore $\text{diag}(\mathbf{s}^*)^{-1}$ na camada `LayerNorm`/`RMSNorm` precedente ou na camada linear precedente (ou armazene como um vetor de pré-escala `FP16` se adjacente a uma ativação não linear).

**Por que o *AWQ* Generaliza Excepcionalmente Bem:** Como o *AWQ* depende apenas da **magnitude média de primeira ordem** $\mathbf{s}_X$ e busca um único escalar $\alpha$ por camada, ele não consegue sofrer *overfitting* dos pesos ao texto de calibração — tornando o *AWQ* notavelmente robusto em domínios *out-of-distribution* (código, multilíngue, raciocínio) mesmo com apenas 128 sequências de calibração.

---

## 4. *GPTQ*: *Optimal Brain Quantization* de Segunda Ordem

Enquanto o *AWQ* otimiza uma escala diagonal de canal antes do arredondamento, o ***GPTQ*** (Frantar et al., 2023) modifica os **próprios valores inteiros quantizados**, usando curvatura de segunda ordem para compensar o erro de quantização de um peso ajustando *pesos subsequentes ainda não quantizados* na mesma linha.

### 4.1 Reconstrução Camada a Camada e Derivação da Hessiana

Considere uma única camada linear $W \in \mathbb{R}^{K \times N}$ (em notação *row-major* por neurônio de saída $w \in \mathbb{R}^K$, quantizamos cada linha de saída independentemente; aqui $X \in \mathbb{R}^{K \times M}$ denota entradas de calibração empilhadas). Em vez de minimizar o erro dos pesos $\|W - \widehat{W}\|_F^2$ isoladamente, o *GPTQ* minimiza o **erro real na saída da camada** sobre as entradas de calibração:

$$\min_{\widehat{W}} \| W X - \widehat{W} X \|_2^2 = \sum_{n=1}^{N} \| w_n^\top X - \hat{w}_n^\top X \|_2^2$$

Tomando uma expansão de Taylor de segunda ordem da perda $L(w) = \| w^\top X - \hat{w}^\top X \|_2^2$ em torno do ótimo não quantizado $w$ (onde o gradiente $\nabla L(w) = 0$ porque $\delta w = 0$ já é um mínimo):

$$\delta L \approx \frac{1}{2} \delta w^\top H \, \delta w, \qquad \text{onde } H = 2 X X^\top \in \mathbb{R}^{K \times K}$$

Aqui $H$ é a matriz Hessiana (de curvatura) da perda quadrática de reconstrução — essencialmente a matriz de covariância não normalizada das *features* de entrada. Crucialmente, **$H = 2 X X^\top$ depende apenas das entradas da camada $X$ e é compartilhada identicamente entre todos os $N$ canais de saída** daquela camada linear, de modo que só precisa ser invertida uma vez por camada em vez de $N$ vezes!

### 4.2 Fórmula de Atualização do *Optimal Brain Quantization* (*OBQ*)

Suponha que quantizemos o índice de peso $q$ de $w_q$ para $\text{quant}(w_q)$, introduzindo a restrição $\delta w_q = \text{quant}(w_q) - w_q$. Resolver a minimização quadrática restrita $\min_{\delta w} \frac{1}{2}\delta w^\top H \delta w \text{ s.a. } e_q^\top \delta w = \text{quant}(w_q) - w_q$ via multiplicadores de Lagrange produz o aumento mínimo exato da perda e a atualização compensatória ótima $\delta_F$ para todos os pesos restantes não quantizados:

$$\Delta L_q = \frac{\left(\text{quant}(w_q) - w_q\right)^2}{2 [H^{-1}]_{qq}}, \qquad \delta_F = - \frac{w_q - \text{quant}(w_q)}{[H^{-1}]_{qq}} \cdot H^{-1}_{:, q}$$

Em palavras: se quantizar $w_q$ o arredonda *para cima* em $+0.02$, o *GPTQ* ajusta os pesos não quantizados restantes $w_{j > q}$ ao longo da coluna $q$ de $H^{-1}$ para que *features* de entrada correlacionadas cancelem a perturbação $+0.02 \cdot x_q$ na saída final $Y$!

### 4.3 Três Avanços que Escalaram o *OBQ* para Modelos de 175B

O *OBQ* clássico levava horas para uma pequena ResNet porque escolhia avidamente (*greedily*) uma ordem ótima *diferente* de pesos $q$ para cada única linha $n$, forçando $O(N \cdot K^3)$ inversões separadas de Hessiana ($O(d_{\text{row}} \cdot d_{\text{col}}^3)$). O *GPTQ* torna isso $O(K^3 + N K^2)$ (minutos/horas para modelos de 70B–175B) por meio de três percepções:

1. **Ordem de Coluna Fixa Arbitrária:** Para $K$ grande (4096+), a ordenação gulosa por linha traz ganho desprezível de acurácia em relação a quantizar colunas em uma **única ordem compartilhada** em todas as $N$ linhas simultaneamente. Como todas as linhas compartilham exatamente a mesma sequência de $H^{-1}$, as atualizações vetorizam em todas as $N$ linhas de uma vez!
2. **Atualizações Preguiçosas em Lote (*Lazy Batch-Updates*, $B = 128$):** Atualizar toda a matriz restante $W_{:, q+1:}$ a cada única coluna $q$ é severamente limitado por largura de banda da *HBM*. O *GPTQ* particiona colunas em blocos de $B = 128$:
   * Dentro do bloco $[i, i+B)$, aplica compensação de erro imediatamente às colunas dentro do bloco usando o fator de Cholesky de $H^{-1}$.
   * Acumula os erros normalizados $E = (W_{\text{block}} - Q_{\text{block}}) / \text{diag}(H^{-1}_{\text{block}})$ e atualiza **todas as colunas restantes** $W_{:, i+B:}$ com uma **única multiplicação matricial densa (`GEMM` *BLAS*)** ao final do bloco de 128 colunas:
     $$W_{:, i+B:} \leftarrow W_{:, i+B:} - E \cdot H^{-1}_{i:i+B, \, i+B:}$$
3. **Decomposição de Cholesky com *Dampening*:** Eliminações gaussianas repetidas de posto-1 de $H^{-1}$ acumulam desvio de arredondamento em ponto flutuante que pode inverter autovalores para negativos e explodir atualizações de pesos. O *GPTQ* estabiliza $H$ adicionando ***dampening*** proporcional à energia média da diagonal (tipicamente $p = 0.01$):
   $$H_{\text{damp}} = H + \lambda I, \qquad \lambda = p \cdot \frac{\text{Tr}(H)}{K}$$
   e pré-computando o fator triangular superior de Cholesky $L = \text{cholesky}(H_{\text{damp}}^{-1})^\top$ em uma única passada, evitando completamente inversões iterativas de matriz.

### 4.4 *Trade-Off* de `actorder` (`desc_act`)

Habilitar `desc_act=True` ordena colunas em **ordem decrescente de $\text{diag}(H)$** (maior energia de ativação de entrada quantizada primeiro, enquanto todas as colunas restantes ainda estão disponíveis para compensar!). Isso melhora consistentemente a *perplexity* `INT4`, especialmente em modelos `g=128` ou *per-channel*, **mas cria uma grande penalidade em tempo de execução**: como índices de escala *group-wise* agora seguem a ordem permutada de colunas em vez da ordem contígua de $K$, *kernels* ingênuos `W4A16` precisam executar *gathers* não coalescidos de ativação (`X[:, perm]`), desacelerando o *decode* em 15%–40% a menos que reempacotados cuidadosamente (ex.: suporte de *shuffle* `g_idx` do *Marlin*).

---

## 5. Comparação Direta: *SmoothQuant* vs. *AWQ* vs. *GPTQ*

| Dimensão | ***SmoothQuant*** | ***AWQ*** | ***GPTQ*** |
| :--- | :--- | :--- | :--- |
| **Regime Alvo** | **`W8A8`** (*prefill* e *batch* grande `INT8`/`FP8`) | **`W4A16`** (*decode* *memory-bound* `INT4`/`UINT4`) | **`W4A16`** / `W3A16` / `W2A16` |
| **Mecanismo Central** | Migração diagonal de escala $s = \frac{\max(\|X\|)^\alpha}{\max(\|W\|)^{1-\alpha}}$ | Proteção por saliência de ativação $\mathbf{s} = \mathbf{s}_X^\alpha$ + busca em grade | Compensação de erro pela Hessiana de segunda ordem $\delta_F \propto H^{-1}_{:,q}$ |
| **Modifica Valores Quantizados da Grade?** | Não (escala $X$ e $W$ equivalentemente, depois *RTN*) | Não (escala $X$ e $W$ equivalentemente, depois *RTN*) | **Sim** (ajusta ativamente pesos não quantizados) |
| **Estatística de Calibração** | Máximos por canal $\max(\|X_j\|)$ | Média absoluta por canal $\text{mean}(\|X_j\|)$ | Covariância de entrada de segunda ordem $H = 2XX^\top$ |
| **Custo Computacional de Calibração** | Segundos–Minutos (*forward pass* apenas) | Minutos (*forward pass* + grade de 20 pts $\alpha$) | Dezenas de minutos–Horas (Cholesky + *GEMMs* de bloco) |
| **Risco de *Overfitting* ao Conjunto de Calibração** | Baixo (sensível principalmente a picos *outliers*) | **Muito Baixo** (apenas 1 escalar $\alpha$/camada) | **Moderado** (pode sofrer *overfitting* de $H$ em conjuntos pequenos/enviesados) |
| **Impacto no *Kernel* em Tempo de Execução** | Zero *overhead* se incorporado na Norm; requer *GEMM* `W8A8` | Zero *overhead* se incorporado; usa `Marlin`/`AWQ` `W4A16` padrão | `Marlin` `W4A16` padrão (`desc_act=False`); penalidade de *gather* se `desc_act=True` |

---

## 6. *Pipelines* de Calibração e Rastro de Execução

### 6.1 Comparação de *Pipelines* de Calibração

```mermaid
flowchart TD
    CAL["Dataset de Calibração (128-512 Sequências, ex.: Pile / WikiText-2 / Code)"] --> FWD["Forward Pass Camada por Camada"]

    FWD --> SQ["Caminho SmoothQuant (Alvo: W8A8)"]
    FWD --> AWQ["Caminho AWQ (Alvo: W4A16)"]
    FWD --> GPTQ["Caminho GPTQ (Alvo: W4A16 / W3A16)"]

    SQ --> SQ1["Registra Pico por Canal max(|X_j|)"]
    SQ1 --> SQ2["Computa s_j = max(|X_j|)^alpha / max(|W_j|)^(1-alpha)"]
    SQ2 --> SQ3["Incorpora diag(s)^-1 na Norm Anterior & diag(s) em W"]
    SQ3 --> SQ4["Quantização RTN de W & Calibra Escalas de X (INT8 / FP8)"]

    AWQ --> AWQ1["Registra Saliência Média por Canal s_X = mean(|X_j|)"]
    AWQ1 --> AWQ2["Busca em Grade alpha em [0,1] Minimizando ||Q(W*s)*X/s - WX||"]
    AWQ2 --> AWQ3["Incorpora diag(s)^-1 na Camada Anterior & Escala W_salient para Cima"]
    AWQ3 --> AWQ4["Quantização RTN Group-Wise para UINT4 (g=128)"]

    GPTQ --> GPTQ1["Acumula Hessiana H = 2 * X * X^T"]
    GPTQ1 --> GPTQ2["Amortece H + lambda*I & Computa Cholesky de H^-1"]
    GPTQ2 --> GPTQ3["Loop de Bloco (B=128): Quantiza Col q, Compensa via H^-1"]
    GPTQ3 --> GPTQ4["Atualização Preguiçosa por GEMM nas Colunas Restantes"]
```

### 6.2 Passagem pelo Conjunto de Calibração: Estatísticas de Hessiana / Ativação e Atualização de Pesos

```mermaid
sequenceDiagram
    autonumber
    participant DS as "Dataset de Calibração"
    participant Mod as "Bloco Transformer (Camada L)"
    participant Stat as "Coletor de Calibração"
    participant Solver as "Solver AWQ / GPTQ"
    participant Quant as "Checkpoint Quantizado"

    loop Sobre N batches de calibração (ex.: 128 x 2048 tokens)
        DS->>Mod: Alimenta batch de tokens X_in
        Mod->>Stat: Captura entradas X entrando em Linear(W)
        Stat->>Stat: Acumula s_X += sum(|X|) e H += 2 * X * X^T
        Mod->>Mod: Executa forward FP16 original para produzir X_out da próxima camada
    end

    Stat->>Solver: Passa s_X acumulado, H e pesos FP16 W

    alt Calibração AWQ
        Solver->>Solver: Varre alpha em [0.0..1.0], avalia ||Q(W*s)*X/s - WX||_F
        Solver->>Mod: Incorpora diag(s^*)^-1 ótimo no gamma da RMSNorm precedente
        Solver->>Quant: Empacota pesos UINT4 + escalas de grupo FP16 (g=128)
    else Calibração GPTQ
        Solver->>Solver: Adiciona dampening lambda*I a H e computa Cholesky(H^-1)
        loop Sobre blocos de colunas de tamanho B=128
            Solver->>Solver: Quantiza col q e aplica erro delta_F dentro do bloco
            Solver->>Solver: Aplica atualização preguiçosa GEMM BLAS às colunas restantes W[:, i+B:]
        end
        Solver->>Quant: Empacota pesos INT4 + escalas de grupo FP16 (g=128)
    end

    Quant->>Mod: Propaga saídas da camada quantizada como entradas para a Camada L+1
```

*(Observe o passo final crucial: a calibração sequencial camada por camada alimenta a saída **quantizada** da Camada $L$ como entrada $X$ para a Camada $L+1$, permitindo que a Camada $L+1$ se adapte ao ruído de quantização a montante!)*

---

[← 01 — Representação Numérica](./01-numerical-representation.md) · [Índice do Estágio 6](./README.md) · **Próximo:** [03 — Execução em Hardware (`W4A16` vs. `W8A8`) →](./03-hardware-execution-w4a16-vs-w8a8.md)
