# 04 — Algoritmos Exatos de Atenção (*FlashAttention-1, 2 & 3*)

[Anterior: *Operator Fusion* e *CUDA Graphs*](./03-operator-fusion-and-cuda-graphs.md) | [Índice do Estágio 8](./README.md) | [Próximo: *Profiling* e Análise *Roofline*](./05-profiling-and-roofline-analysis.md)

---

Este guia explica como o ***FlashAttention*** computa a atenção exata do *Transformer* sem ficar sem memória ou travar em transferências lentas *off-chip*, traçando sua evolução através de três gerações de hardware de GPU. Cada conceito matemático, de hardware e de precisão usado abaixo é definido em ordem de dependência antes de seu primeiro uso.

## Conceitos e Terminologia Principais

### 1. Matemática da Atenção e Fases de Inferência
* ***Scaled Dot-Product Attention* ($Q, K, V, S, P, O$), Máscara Causal e *Softmax*:** A atenção compara matrizes *Query* ($Q$) e *Key* ($K$) para produzir pontuações de similaridade $S = Q K^T / \sqrt{d}$. Uma **máscara causal** define posições futuras de *tokens* como $-\infty$, ***Softmax*** normaliza cada linha em probabilidades $P$, e multiplicar por *Value* ($V$) produz a saída $O$.
* ***Prefill* vs. *Decode* Autorregressivo:** O ***Prefill*** processa todos os *tokens* do *prompt* ($N$) em paralelo. O ***Decode* Autorregressivo** gera um novo *token* por vez ($N_Q = 1$) enquanto dá atenção a todos os *tokens* *Key*/*Value* passados em *cache* ($N_{\text{KV}}$).
* ***Safe Softmax*, *Online Softmax* e *Logsumexp* ($L = m + \ln \ell$):** ***Safe Softmax*** subtrai o máximo da linha $m(x)$ antes de exponenciar para evitar *overflow* numérico. ***Online Softmax*** computa o máximo exato da linha $m$, a soma exponencial $\ell$ e a saída $O$ em uma única passagem em *streaming* sobre *tiles* reescalonando acumuladores anteriores com $\alpha = \exp(m^{\text{old}} - m^{\text{new}})$. ***Logsumexp*** ($L = m + \ln \ell$) é o normalizador logarítmico compacto.

### 2. Execução em GPU, Memória e Unidades de Computação
* ***HBM*, *SRAM* (*Shared Memory*), Registradores e *OOM*:** ***HBM*** é a grande memória principal *off-chip* da GPU (lenta, ~400–800 ciclos). ***SRAM* (*Shared Memory*)** é memória *on-chip* rápida (~20–30 ciclos) dentro de cada ***SM* (*Streaming Multiprocessor*)**. **Registradores** são armazenamento privado de *thread* de 0 ciclo. ***OOM*** é um erro de *Out-Of-Memory* quando a capacidade da *HBM* é excedida.
* ***Thread*, *Warp*, *CTA* (*Thread Block*) e *Warpgroup*:** Um ***warp*** são 32 *threads* executando em passo travado; um ***CTA*** é um *thread block* em um *SM*. Em GPUs *Hopper*, um ***warpgroup*** são 4 *warps* (128 *threads*) cooperando como uma única unidade de matemática matricial.
* ***GEMM*, `bmm`, *TFLOP/s*, *PFLOP/s*, Intensidade Aritmética e *Ridge Point*:** ***GEMM*** é Multiplicação Geral de Matrizes (`bmm` é Multiplicação de Matrizes em *Batch*). ***TFLOP/s*** ($10^{12}$ *FLOPs*/s) e ***PFLOP/s*** ($10^{15}$ *FLOPs*/s) medem a taxa de computação. **Intensidade Aritmética** (*FLOPs* por byte movido) e o ***Ridge Point*** (~295 *FLOPs*/Byte em *BF16* na H100) separam *kernels* ***HBM-bandwidth-bound*** de *kernels* ***compute-bound***.
* ***Tensor Cores* (`mma.sync`, `wgmma.mma_async`) vs. *SFU* (`MUFU.EX2`, `exp2f`):** ***Tensor Cores*** executam *Matrix Multiply-Accumulate* de alto *throughput* (`mma.sync` no *Ampere*; **`wgmma.mma_async`** assíncrono no *Hopper*). A ***SFU* (*Special Function Unit*)** computa funções transcendentais como exponencial de base 2 (`exp2f` / `MUFU.EX2`) a ~16x menos *throughput* que os *Tensor Cores*.

### 3. Precisão, Movimentação de Dados e Sincronização
* **Formatos de Precisão (`FP32`, `FP16`, `BF16`, `FP8 E4M3`, Mantissa, Subnormais):** `FP32` (4 bytes, máx. `FLT_MAX`), `FP16` (2 bytes, máx. `HALF_MAX` $\approx 65,504$), `BF16` (2 bytes, faixa ampla) e `FP8 E4M3` (1 byte, 4 bits de expoente, **3 bits de mantissa**, máx. 448). A precisão estreita *FP8* pode sofrer *underflow* de valores pequenos para zero ou **subnormais** quando grandes ***outliers* por canal** dominam a escala de um tensor.
* **Cópia Assíncrona (`cp.async`, *TMA*, `mbarrier`) e *XOR Swizzling*:** `cp.async` (*Ampere*) e ***TMA* (`cp.async.bulk.tensor`)** (*Hopper*) copiam *tiles* da *HBM* para a *SRAM* com ***XOR swizzling*** (livre de *bank conflicts*) em segundo plano, sinalizando conclusão via objetos de hardware **`mbarrier`**.
* **Instruções de Fragmento e Sincronização (`ldmatrix`, `stmatrix`, `bar.sync`, `shfl.sync.bfly`, `setmaxnreg`):** `ldmatrix` / `stmatrix` movem *tiles* matriciais entre *SRAM* e registradores; `bar.sync` / **barreiras nomeadas** sincronizam *warps*; `shfl.sync.bfly` troca valores de registradores dentro de um *warp*. **`setmaxnreg.dec` / `setmaxnreg.inc`** do *Hopper* transferem dinamicamente o orçamento de registradores dos *warpgroups* Produtores para Consumidores.

### 4. Variantes de Atenção e Processamento Incoerente *FP8*
* ***FlashAttention-1*, 2, 3 e *FlashDecoding*:** ***FA-1*** faz *tiling* da atenção na *SRAM* com um laço externo em $K,V$ e *warps* *Split-K*. ***FA-2*** inverte para um laço externo em $Q$, adia a normalização para o epílogo, usa `exp2f` e usa *warps* ***Split-Q***. ***FlashDecoding*** divide um $N_{\text{KV}}$ longo entre *CTAs* durante o *decode* (***Split-KV***). ***FA-3*** usa ***Warp-Specialization*** no *Hopper* (*Producer TMA* + sobreposição ***Ping-Pong*** *Consumer WGMMA/Softmax*) e escalonamento *FP8*.
* **Quantização por Bloco e Processamento Incoerente *Hadamard* (*FWHT*, *Rademacher*, *RMSE*):** **Escalonamento por bloco** dá a cada *tile* de *SRAM* seu próprio fator de escala *FP32*. Multiplicar $Q, K$ por uma matriz ortogonal aleatorizada de *Hadamard* $H = D \cdot H_d$ ($D$ possui sinais aleatórios $\pm 1$ de ***Rademacher***) via ***Fast Walsh-Hadamard Transform* (*FWHT*)** em $O(d \log d)$ espalha picos *outliers* uniformemente sem alterar $Q K^T$, reduzindo o ***RMSE* (*Root Mean Square Error*)** do *FP8*.

---

## 1. Por que a Atenção Padrão Materializa Matrizes $O(N^2)$ na *HBM*

Para uma única cabeça de atenção com comprimento de sequência $N$ e dimensão de cabeça $d$ (ex.: $d = 128$), a *scaled dot-product attention* computa:

$$S = \frac{Q K^T}{\sqrt{d}} \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S_{\text{masked}}) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d}$$

onde $Q, K, V, O \in \mathbb{R}^{N \times d}$. Embora as entradas e saídas sejam estritamente de tamanho $O(Nd)$, uma **implementação padrão não fusionada em PyTorch** (`S = Q @ K.T / sqrt(d); P = softmax(S + mask); O = P @ V`) executa uma sequência de *kernels* distintos (`bmm` -> `mask` -> `softmax` -> `bmm`), forçando que as matrizes de pontuação $N \times N$ $S$ e $P$ sejam materializadas na *HBM* *off-chip*:

1. ***Kernel* 1 (*GEMM* `QK^T`):** Lê $Q, K$ ($2Nd$ elementos), **escreve $S$ ($N^2$ elementos) na *HBM***.
2. ***Kernel* 2 (Escala e Máscara Causal):** Lê $S$ ($N^2$), aplica $1/\sqrt{d}$ e triângulo superior causal $-\infty$, **escreve $S$ mascarado ($N^2$) na *HBM***.
3. ***Kernel* 3 (*Safe Softmax* de 3 Passagens):**
   * Passagem 3a: Lê $S$ ($N^2$), computa máximos por linha $m \in \mathbb{R}^N$.
   * Passagem 3b: Lê $S$ ($N^2$) + $m$, computa $\exp(S - m)$ e somas por linha $\ell \in \mathbb{R}^N$.
   * Passagem 3c: Divide por $\ell$, **escreve $P$ ($N^2$ elementos) na *HBM***.
4. ***Kernel* 4 (*GEMM* `PV`):** **Lê $P$ ($N^2$)** e $V$ ($Nd$) da *HBM*, escreve $O$ ($Nd$).

### Matemática Concreta de Falha de *HBM* em Contexto Longo

Considere o *prefill* em um modelo de 32 cabeças (ex.: Llama-3-8B) em comprimento de contexto $N = 65,536$ em *BF16* (2 bytes/elemento), mesmo para `batch_size = 1`:

$$\text{Memória}(S) = B \cdot H \cdot N^2 \cdot 2\text{ B} = 1 \times 32 \times (65,536)^2 \times 2\text{ B} = \mathbf{274.88\text{ GiB}}$$

Uma única matriz de atenção $S$ (mais $P$) exige **>274 GiB** — derrubando instantaneamente uma H100 de 80 GB com um erro de *Out-Of-Memory* (*OOM*)! Mesmo em $N = 8,192$ ($4.29\text{ GiB}$ por matriz), escrever e ler $S$ e $P$ ao longo de 4–6 passagens transfere **~25+ GiB pela *HBM*** para apenas $2 \cdot (2 N^2 d) = 1.1\text{ TFLOPs}$ de matemática real (uma Intensidade Aritmética de ~40 *FLOPs*/Byte, muito abaixo do *ridge point* de 295 *FLOPs*/Byte da H100). A atenção padrão é simultaneamente ***VRAM-capacity-bound*** e ***HBM-bandwidth-bound***.

---

## 2. *Online Softmax*: Exatidão em *Streaming* de Passagem Única

Para evitar materializar $S$ e $P$ na *HBM*, precisamos fazer *tiling* de $Q, K, V$ dentro da ***SRAM* (*Shared Memory*)** *on-chip* e nunca escrever intermediários $N \times N$ de volta para a *HBM*. O obstáculo matemático central é a **normalização *Softmax***:

$$\text{softmax}(x_i) = \frac{e^{x_i - m(x)}}{\sum_{k=1}^{N} e^{x_k - m(x)}}, \qquad m(x) = \max_{1 \le k \le N} x_k$$

Subtrair o máximo global da linha $m(x)$ (*"safe softmax"*) é obrigatório em *FP16*/*BF16*/*FP32* para evitar que $\exp(x_i)$ dê *overflow* para `inf` (ex.: $e^{89} > \text{FLT\_MAX}$ em *FP32*, $e^{11.1} > \text{HALF\_MAX}$ em *FP16*). Ingenuamente, computar $m(x)$ exige ver **todas as $N$ colunas** antes de computar $\exp(x_k - m(x))$, e ver todos os termos $\exp$ antes de dividir por $\ell(x)$ — uma dependência de 3 passagens através de toda a sequência!

O ***Online Softmax*** (Milakov & Gimelshein, 2018; estendido para $O = PV$ por Dao et al., 2022) prova que tanto o normalizador $\ell(x)$ quanto a saída ponderada $O$ podem ser computados **exatamente em uma única passagem em *streaming*** sobre *tiles* de coluna $j = 1, 2, \dots, T_c$. O *insight* algébrico central é que, se você inicialmente deslocar os expoentes por um máximo local $m^{\text{old}}$ e mais tarde encontrar um máximo maior $m^{\text{new}}$ em um *tile* subsequente, multiplicar a soma corrente antiga e a saída por $\alpha = \exp(m^{\text{old}} - m^{\text{new}})$ reancora retroativamente cada termo visto anteriormente para $m^{\text{new}}$ em uma multiplicação, sem nunca reler *tiles* passados da *HBM*.

### Equações Exatas de Recorrência

Particione uma linha de pontuação $S_i \in \mathbb{R}^N$ em $T_c$ blocos de coluna $[S_i^{(1)}, S_i^{(2)}, \dots, S_i^{(T_c)}]$, cada um de largura $B_c$, pareados com blocos de valor correspondentes $V^{(j)} \in \mathbb{R}^{B_c \times d}$.

Inicialize o estado corrente para o *tile* de *query* $Q_i \in \mathbb{R}^{B_r \times d}$ em **registradores**:
$$m_i^{(0)} = -\infty \in \mathbb{R}^{B_r}, \qquad \ell_i^{(0)} = 0 \in \mathbb{R}^{B_r}, \qquad \tilde{O}_i^{(0)} = \mathbf{0} \in \mathbb{R}^{B_r \times d}$$

Para cada *tile* entrante de *Key*/*Value* $j = 1 \dots T_c$:

1. **Computar pontuações do *tile* local (na *SRAM*/*Tensor Cores*):**
   $$S_{ij} = \frac{Q_i K_j^T}{\sqrt{d}} \in \mathbb{R}^{B_r \times B_c}$$
   *(Aplicar máscara causal $-\infty$ às posições inválidas triangulares superiores dentro de $S_{ij}$).*

2. **Computar o máximo por linha do *tile* local e atualizar o máximo global corrente:**
   $$\tilde{m}_{ij} = \text{rowmax}(S_{ij}), \qquad m_i^{\text{new}} = \max\left(m_i^{\text{old}}, \; \tilde{m}_{ij}\right)$$

3. **Computar o fator de reescalonamento $\alpha$ para estatísticas acumuladas anteriormente:**
   $$\alpha = \exp\left(m_i^{\text{old}} - m_i^{\text{new}}\right) \in (0, 1]^{B_r}$$
   Como $m_i^{\text{new}} \ge m_i^{\text{old}}$, o expoente é sempre $\le 0$, garantindo $\alpha \in (0, 1]$ com **risco zero de *overflow***!

4. **Computar probabilidades locais não normalizadas deslocadas pelo *novo* máximo:**
   $$\tilde{P}_{ij} = \exp\left(S_{ij} - m_i^{\text{new}}\right) \in \mathbb{R}^{B_r \times B_c}$$

5. **Reescalonar e atualizar a soma corrente $\ell_i$:**
   $$\ell_i^{\text{new}} = \alpha \cdot \ell_i^{\text{old}} + \text{rowsum}(\tilde{P}_{ij})$$

6. **Reescalonar e acumular a saída não normalizada $\tilde{O}_i$ (normalização adiada do *FlashAttention-2*):**
   $$\tilde{O}_i^{\text{new}} = \text{diag}(\alpha) \cdot \tilde{O}_i^{\text{old}} + \tilde{P}_{ij} V_j$$

### Prova de Exatidão

Por indução, após o passo $j$, $m_i^{(j)}$ é igual ao máximo exato sobre as colunas $1 \dots j B_c$, $\ell_i^{(j)} = \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j)}}$, e $\tilde{O}_i^{(j)} = \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j)}} V_c$. Quando o passo $j+1$ chega com o novo máximo $m_i^{(j+1)}$:
$$\alpha \cdot \tilde{O}_i^{(j)} = e^{m_i^{(j)} - m_i^{(j+1)}} \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j)}} V_c = \sum_{c=1}^{j B_c} e^{S_{i,c} - m_i^{(j+1)}} V_c$$
Somar $\tilde{P}_{i,j+1} V_{j+1}$ produz a soma não normalizada exata deslocada para $m_i^{(j+1)}$. Após o *tile* final $T_c$, **uma única divisão** produz a saída exata da atenção:
$$O_i = \text{diag}\left(\ell_i^{(T_c)}\right)^{-1} \tilde{O}_i^{(T_c)}$$

---

## 3. *FlashAttention-1* vs. *FlashAttention-2*: *Tiling* e Ordem dos Laços

Tanto o *FlashAttention-1* quanto o *FlashAttention-2* alcançam **memória *HBM* $O(N)$** (apenas $Q, K, V, O$, e *logsumexp* $L = m + \ln \ell$ para treinamento, ou zero $L$ na inferência!). Entretanto, o ***FlashAttention-1* alcançava apenas ~25–40% do pico dos *Tensor Cores* da A100**, enquanto o ***FlashAttention-2* dobrou o *throughput* para ~70–75% do pico teórico** por meio de três redesenhos arquiteturais críticos.

### Inversão da Ordem dos Laços: *Outer-$K,V$* (*FA-1*) vs. *Outer-$Q$* (*FA-2*)

* ***FlashAttention-1* (Laço externo sobre $K_j, V_j$; Laço interno sobre $Q_i$):**
  * Cada *CTA* carregava $K_j, V_j$ na *SRAM* uma vez e iterava sobre todos os blocos $Q_i$.
  * **Falha fatal:** Toda iteração do laço interno precisava carregar $Q_i, O_i, m_i, \ell_i$ da *HBM*, atualizar $O_i, m_i, \ell_i$ e **escrever $O_i, m_i, \ell_i$ de volta para a *HBM*** antes de passar para $Q_{i+1}$! Isso causava $O(N^2 / B_c)$ leituras/escritas extras de $O$ na *HBM*!
  * Além disso, paralelizar através de $(B, H)$ produzia apenas $B \times H$ *CTAs* — deixando uma A100 de 108 *SMs* ou H100 de 132 *SMs* faminta sempre que $B \cdot H < 108$.

* ***FlashAttention-2* (Laço externo sobre $Q_i$ entre *CTAs*; Laço interno sobre $K_j, V_j$):**
  * Cada *CTA* recebe um *tile* de *query* $Q_i \in \mathbb{R}^{B_r \times d}$ (paralelizado através de $B \times H \times \lceil N / B_r \rceil$ *CTAs* independentes — milhares de blocos, mantendo todos os 132 *SMs* ocupados mesmo em *batch sizes* pequenos).
  * $Q_i$ é carregado da *HBM* **uma vez** para a *SRAM*/registradores e permanece fixado por todo o laço interno.
  * O acumulador $\tilde{O}_i$ e as estatísticas do *online softmax* $(m_i, \ell_i)$ permanecem **100% residentes nos registradores do *SM*** através de todas as iterações de $K_j, V_j$, e $O_i$ é escrito na *HBM* **exatamente uma vez** bem no final! Isso elimina o tráfego intermediário massivo na *HBM* que gargalava o *FlashAttention-1*.

### Cortando *FLOPs* Não-*Matmul* e Sincronização de *Shared Memory*

Em GPUs modernas (A100/H100), o *throughput* de *Tensor Core MMA* é **16x maior** que o *throughput* de *FP32 CUDA Core* / *SFU* (ex.: na H100: 989 TFLOP/s *BF16 MMA* vs. 67 TFLOP/s *FP32* vs. ~16 TFLOP/s *SFU* `MUFU.EX2`). Portanto, cada operação não-*matmul* (`exp`, `max`, `sum`, reescalonamento de `O`) ameaça gargalar o *kernel* inteiro. O *FA-2* otimiza isso de três formas:
1. **Acumulador Não Normalizado:** O *FA-1* dividia $\tilde{O}_i$ por $\ell_i$ dentro de cada iteração interna (`O = diag(ell_new)^-1 * (...)`). O *FA-2* mantém $\tilde{O}_i$ não normalizado, multiplicando apenas por $\alpha$ dentro do laço e executando **uma única divisão por $\ell_i$** no epílogo.
2. **Exponencial de Base 2 (`exp2f`):** Substitui o $\exp(x)$ natural por $2^{x \cdot \log_2 e}$, dobrando $\frac{\log_2 e}{\sqrt{d}}$ em uma única multiplicação escalar e executando a instrução única de hardware `MUFU.EX2`.
3. **Particionamento de *Warp* *Split-Q* (vs. *Split-K* do *FA-1*):** O *FA-1* dividia $K_j$ entre 4 *warps* dentro de um *CTA*, forçando *warps* a escrever fatias parciais de $PV$ na *SRAM*, chamar `bar.sync`, e lê-las/somá-las em cada iteração. O ***FA-2* divide $Q_i$ entre *warps*** (ex.: 4 *warps*, cada um detendo $B_r / 4 = 32$ linhas de $Q_i$, lendo os *mesmos* $K_j, V_j$ compartilhados na *SRAM*). Cada *warp* detém linhas independentes de $O_i$ com **zero escritas ou reduções em *SRAM* entre *warps***!

*(Nota de Inferência — ***FlashDecoding***: Durante o *decode* autorregressivo, $N_Q = 1$, portanto o paralelismo externo em $Q$ colapsa para apenas $B \times H$ *CTAs*. O *FlashDecoding* divide o longo contexto *KV* $N_{\text{KV}}$ entre múltiplos *CTAs* ao longo do eixo de sequência — *Split-KV* — computando parciais $(O_i^{(s)}, m_i^{(s)}, \ell_i^{(s)})$ em paralelo por todos os 132 *SMs*, seguidos por um minúsculo *kernel* de redução ponderada por *logsumexp*.)*

```mermaid
flowchart TD
    Q_Load["CTA Atribuído ao Tile Q_i (Br x d): Carregar Q_i Uma Vez da HBM"] --> Init["Init Registradores: O_tilde = 0, m = -inf, ell = 0"]
    Init --> LoopStart{"Mais Tiles K_j, V_j? (Checagem Causal: j*Bc <= max_q_row)"}
    LoopStart -->|"Sim"| LoadKV["Prefetch Assíncrono K_j, V_j (Bc x d) em SRAM com XOR-Swizzle"]
    LoadKV --> Gemm1["Tensor Core MMA: S_ij = (Q_i @ K_j^T) * (log2_e / sqrt_d)"]
    Gemm1 --> Mask["Aplicar Máscara Causal / Padding (-inf)"]
    Mask --> OnlineMax["m_new = max(m_old, rowmax(S_ij)); alpha = exp2(m_old - m_new)"]
    OnlineMax --> OnlineExp["P_tilde = exp2(S_ij - m_new); ell_new = alpha * ell_old + rowsum(P_tilde)"]
    OnlineExp --> RescaleO["O_tilde = alpha * O_tilde + P_tilde @ V_j (Cast P_tilde -> BF16/FP8)"]
    RescaleO --> LoopStart
    LoopStart -->|"Não (Laço Concluído)"| FinalDiv["Divisão Única no Epílogo: O_i = O_tilde / ell_new"]
    FinalDiv --> StoreHBM["Armazenamento Coalescido O_i (Br x d) na HBM Uma Vez"]
```

---

## 4. *FlashAttention-3* no *Hopper* (H100/H200)

Apesar das melhorias do *FA-2*, o *benchmark* do *FA-2* em uma **NVIDIA H100 SXM5** revela apenas **~35% de utilização dos *Tensor Cores* (~350 TFLOP/s de 989 TFLOP/s de pico *BF16*)** e escala ainda pior em *FP8*. Por quê?
1. **Serialização Síncrona *MMA*–*Softmax*:** No *FA-2*, todos os *warps* alternam sincronamente: computa `QK^T` -> trava os *Tensor Cores* enquanto *warps* executam `exp2f` na *SFU* -> computa `PV` -> trava os *Tensor Cores* enquanto espera pelos *tiles* *KV* de `cp.async`.
2. **Silício do *Hopper* Não Utilizado:** O *FA-2* usa `cp.async` + `mma.sync` do *Ampere* em vez do ***TMA* (*Tensor Memory Accelerator*)** assíncrono e do ***WGMMA* (*Warpgroup Matrix Multiply-Accumulate*, `wgmma.mma_async`)** do *Hopper*.

O ***FlashAttention-3*** (Shah et al., 2024) rearquiteta o *kernel* nativamente em torno de três inovações de hardware do *Hopper*, alcançando **75–85% de utilização (~740–840 TFLOP/s em *BF16* e >1.2 PFLOP/s em *FP8*)**.

### 1. *Warp-Specialization* (Arquitetura Produtor-Consumidor)

Em vez de todos os *warps* fazerem trabalho idêntico (*SIMT*/*SPMD* homogêneo), o *FA-3* particiona um *CTA* de 384 *threads* em **3 *Warpgroups* especializados** (128 *threads* = 4 *warps* por *warpgroup*). Conceitualmente, isso espelha um *pipeline* produtor-consumidor em Python: um trabalhador de E/S dedicado faz *prefetch* dos próximos *tiles* para um *ring buffer* compartilhado enquanto dois trabalhadores de computação alternam entre matemática matricial nos *Tensor Cores* e *softmax* na *SFU* sem travar na movimentação de dados:

* **1 *Producer Warpgroup* (128 *threads*):**
  * Emite zero instruções matemáticas! Executa um laço leve emitindo comandos ***TMA* `cp.async.bulk.tensor`** para puxar *tiles* $K_j, V_j$ da *HBM* para *ring buffers* circulares na *SRAM*, sincronizados via objetos de hardware **`mbarrier`** (`mbarrier.arrive.expect_tx`).
  * Usa a instrução dinâmica de realocação de registradores do *Hopper* **`setmaxnreg.dec.sync.aligned`** para reduzir seu orçamento de registradores para apenas **~24–40 registradores/*thread***, **doando os registradores liberados para os *warpgroups* Consumidores**!

* **2 *Consumer Warpgroups* (256 *threads*):**
  * Usam **`setmaxnreg.inc.sync.aligned`** para reivindicar até **232–240 registradores/*thread***, eliminando *spilling* enquanto mantêm enormes acumuladores $O_i$ em *FP32*.
  * Esperam pelos *bits* de paridade de `mbarrier` do *TMA*, e então emitem **`wgmma.mma_async`** diretamente contra descritores de *SRAM* para $K_j, V_j$ (nenhum `ldmatrix` para registradores é necessário para operandos $B$!).

### 2. Sobreposição Assíncrona *Ping-Pong* de *WGMMA* e *Softmax*

Como `wgmma.mma_async` executa assincronamente no *pipeline* dos *Tensor Cores* enquanto os núcleos *CUDA*/*SFU* do *warpgroup* estão livres, o *FA-3* usa **2 *Consumer Warpgroups* em um agendamento *Ping-Pong* intercalado** (imposto via `bar.sync` / barreiras nomeadas):

* **Fase A:** O *Consumer Warpgroup* 1 ocupa os *Tensor Cores* (`wgmma` para $Q K_j^T$ e $P V_j$), enquanto o *Consumer Warpgroup* 2 executa concorrentemente o *Online Softmax* pesado em *SFU* (`MUFU.EX2`, `FADD`, `FMUL`) em seu próprio *tile* $Q$!
* **Fase B:** Os papéis se invertem — o *Warpgroup* 2 executa `wgmma` nos *Tensor Cores* enquanto o *Warpgroup* 1 executa *Softmax* nas *SFUs*!

Além disso, dentro de um único *warpgroup*, o ***pipelining* intra-*warpgroup*** sobrepõe `wgmma` para $P_{j} V_{j}$ (passo $j$) simultaneamente com o *softmax* `exp2f` para $S_{j+1}$ (passo $j+1$), ocultando ~15–25% da latência não-*matmul* da *SFU* completamente atrás da execução dos *Tensor Cores*.

```mermaid
sequenceDiagram
    participant TMA as "Producer Warpgroup (TMA + mbarrier)"
    participant SRAM as "Circular SRAM Ring Buffer"
    participant WG1 as "Consumer Warpgroup 1 (WGMMA + SFU)"
    participant WG2 as "Consumer Warpgroup 2 (WGMMA + SFU)"

    Note over TMA,WG2: "setmaxnreg: Produtor cai para 40 regs, Consumidores expandem para 232 regs"
    TMA->>SRAM: "TMA cp.async.bulk(K_0, V_0 -> Estágio 0)"
    TMA-->>WG1: "mbarrier arrive (Estágio 0 pronto)"
    TMA->>SRAM: "TMA cp.async.bulk(K_1, V_1 -> Estágio 1) em segundo plano"

    par "Sobreposição de Execução Ping-Pong"
        WG1->>SRAM: "wgmma.mma_async(S_0 = Q_1 @ K_0^T) nos Tensor Cores"
    and
        WG2->>WG2: "SFU Online Softmax (exp2f + reescalonamento) no tile anterior"
    end

    Note over WG1,WG2: "Troca por barreira nomeada: Tensor Cores vs SFUs"
    par "Papéis Ping-Pong Invertidos"
        WG1->>WG1: "SFU Online Softmax (S_0 -> P_0, atualizar m, ell, alpha)"
    and
        WG2->>SRAM: "wgmma.mma_async(Q_2 @ K_0^T) nos Tensor Cores"
    end

    WG1->>SRAM: "wgmma.mma_async(O_1 += P_0 @ V_0) enquanto TMA busca K_2, V_2"
```

### 3. Processamento Incoerente *FP8* por Bloco via Transformadas de *Hadamard*

Os *Tensor Cores* *FP8* (`e4m3`) do *Hopper* dobram os *FLOP/s* de pico de 989 TFLOP/s (*BF16*) para **1,979 TFLOP/s**. Entretanto, rodar o *FlashAttention* ingenuamente em *FP8* causa severa degradação de perplexidade:
* *FP8 E4M3* tem apenas **3 bits de mantissa** ($\sim 12.5\%$ de passo de quantização) e faixa dinâmica estreita ($\max = 448$).
* Ativações $Q, K, V$ de *Transformers* exibem ***outliers* estruturados por canal** (dimensões específicas de cabeça tendo magnitude 10x–50x maior que dimensões vizinhas). Um fator de escala por tensor ou por bloco ditado por um único *outlier* esmaga valores normais para zero/subnormais.
* Além disso, `wgmma` em *FP8* exige *layout* contíguo em $K$ (`[d, B_c]`) para $V$ em `P @ V`, exigindo uma transposição em *SRAM* de $V$ (executada perfeitamente pelo *TMA* ou permutação de registradores / `stmatrix`).

O *FlashAttention-3* resolve a perda de acurácia do *FP8* com duas técnicas:
1. **Escalonamento de Quantização por Bloco:** Em vez de uma única escala global para o tensor inteiro, cada *tile* de *SRAM* $(Q_i, K_j, V_j)$ carrega seu próprio fator de desescalonamento *FP32* por bloco aplicado de forma limpa em registradores durante os epílogos de $Q K^T$ e $P V$.
2. **Processamento Incoerente via Transformada de *Hadamard* Aleatorizada:** Antes de quantizar $Q$ e $K$ para *FP8*, multiplique ambos por uma matriz ortogonal aleatorizada de *Hadamard* $H = D \cdot H_d$ (onde $H_d$ é a matriz de *Walsh-Hadamard* normalizada com entradas $\pm 1/\sqrt{d}$ e $D$ é uma matriz diagonal de sinais aleatórios de *Rademacher* $\pm 1$):
   $$\tilde{Q} = Q H, \qquad \tilde{K} = K H$$
   Como $H$ é ortogonal ($H H^T = I$), os produtos escalares exatos são **matematicamente invariantes**:
   $$\tilde{Q} \tilde{K}^T = (Q H)(K H)^T = Q (H H^T) K^T = Q K^T$$
   Fisicamente, multiplicar por $H$ espalha picos *outliers* uniformemente por todas as $d$ coordenadas (reduzindo a magnitude de pico dos *outliers* em $\approx O(\sqrt{d})$, ex.: $\sim 11\times$ para $d=128$). Crucialmente, a ***Fast Walsh-Hadamard Transform* (*FWHT*)** executa em $O(d \log d)$ adições/subtrações usando *butterfly warp shuffles* (`shfl.sync.bfly`) dentro de registradores sem nenhuma multiplicação matricial $d \times d$ — cortando o *RMSE* da atenção *FP8* em **~2.6x** enquanto preserva **>1.2 PFLOP/s** na H100!

---

## Navegação

* **Anterior:** [03 — *Operator Fusion* e *CUDA Graphs*](./03-operator-fusion-and-cuda-graphs.md)
* **Índice:** [Visão Geral do Estágio 8](./README.md)
* **Próximo:** [05 — *Profiling* e Análise *Roofline*](./05-profiling-and-roofline-analysis.md)