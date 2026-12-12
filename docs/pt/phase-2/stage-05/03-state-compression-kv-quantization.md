# 03 — Compressão de Estado: Quantização de *KV Cache* e Física dos *Outliers*

[← Anterior: *Chunked Prefill*](./02-hybrid-scheduling-chunked-prefill.md) · [Visão Geral do Estágio 5](./README.md) · [Próximo: Hierarquia de *Offloading* →](./04-offloading-hierarchy.md)

---

Conforme conversas crescem para dezenas de milhares de *tokens*, o *Key-Value (KV) cache* pode consumir mais memória da GPU do que os próprios pesos do modelo e desacelerar cada *token* gerado. Esta lição explica como comprimir tensores *KV* em menos bits por número — e por que *Keys* e *Values* precisam ser comprimidos ao longo de eixos diferentes para preservar a acurácia.

## Conceitos e Terminologia

* ***KV Cache*, $L$, $H_{\text{kv}}$, $d_{\text{head}}$, $S$ e $B$:** Durante a inferência, o modelo salva os vetores ***Key* ($K$)** e ***Value* ($V$)** de cada *token* ao longo de todas as $L$ camadas *Transformer* para que não sejam recomputados. O *KV cache* de uma camada armazena $H_{\text{kv}}$ cabeças de atenção, cada uma com $d_{\text{head}}$ dimensões de *features*, através do comprimento de sequência $S$ e *batch size* $B$.
* ***GQA* (*Grouped-Query Attention*):** Um design de *Transformer* economizador de memória em que múltiplas cabeças de *Query* compartilham um número menor de cabeças de *Key*/*Value* ($H_{\text{kv}}$), como $8\times$ menos cabeças *KV* do que cabeças de *Query*.
* ***HBM*, *Decode* e *ITL*:** ***HBM* (*High Bandwidth Memory*)** é a *VRAM* principal da GPU. Durante o ***decode*** (gerando um *token* por vez), a GPU fica limitada por quão rápido consegue ler pesos e *KV cache* da *HBM*, o que define diretamente a ***ITL* (*Inter-Token Latency*)** — o atraso entre *tokens* transmitidos.
* **Quantização e Formatos de Precisão (*FP16*, *BF16*, *FP8 E4M3*/*E5M2*, *INT8*, *INT4*, *INT2*):** **Quantização** reduz o número de bits usados para armazenar cada número ($b_{\text{elem}}$). Os formatos padrão ***FP16*/*BF16*** usam 16 bits ($2\text{ B}$). ***FP8*** usa 8 bits ($1\text{ B}$): ***E4M3*** tem 1 bit de sinal, 4 bits de expoente e 3 bits de mantissa (precisão) (intervalo $\pm 448$, com `0x7F`/`0xFF` reservados para `NaN`, *not-a-number*, e sem `Inf`, infinito), ao passo que ***E5M2*** troca um bit de mantissa por um intervalo de expoente mais amplo ($\pm 57344$). ***INT8***, ***INT4*** e ***INT2*** armazenam inteiros de 8, 4 ou 2 bits.
* **Quantização Simétrica vs. Assimétrica, *Scale* ($s$) e *Zero-Point* ($z$):** **Quantização simétrica** mapeia valores em ponto flutuante em torno de zero usando um único fator de **escala** $s$ (`round(x / s)`, limitado a $[-Q_{\max}, Q_{\max}]$). **Quantização assimétrica (afim)** adiciona um deslocamento ***zero-point*** $z$ (`round((x - z) / s)`) para que distribuições enviesadas (todas positivas ou todas negativas) aproveitem o intervalo inteiro completo $[0, 2^b - 1]$.
* **Quantização Estática vs. Dinâmica e Calibração:** **Quantização estática** pré-computa escalas fixas *offline* usando um pequeno **conjunto de calibração** (registrando `absmax`, o valor absoluto máximo, ou um percentil **ótimo em *MSE*** que minimiza o erro quadrático médio). **Quantização dinâmica** computa $s$ e $z$ *on-the-fly* em tempo de execução usando reduções rápidas em *warp* na GPU (`max`/`min` em paralelo entre 32 *threads*).
* **Granularidade de Escala (*Per-Tensor*, *Per-Head*, *Per-Token*, *Per-Channel*, Tamanho de Grupo $G_s$):** Define quais elementos compartilham uma escala $s$: ***per-tensor*** (um $s$ para toda a camada), ***per-head*** (um por cabeça *KV*), ***per-token*** (por linha ao longo de $d_{\text{head}}$ ou subgrupos $g$ de um único *token*), ou ***per-channel*** (por coluna ao longo de um grupo de $G_s$ *tokens* para um único canal de *feature*).
* ***Outliers*, *Attention Sinks*, Norma *L2*, *KIVI* e *KVQuant*:** ***Outliers*** são valores raros $10\times$–$100\times$ maiores que vizinhos típicos. ***Attention sink tokens*** (como o *token* 0) atraem pesos de atenção elevados e frequentemente possuem uma grande **norma *L2*** (magnitude global do vetor). ***KIVI*** e ***KVQuant*** são métodos de compressão de *KV* projetados em torno da descoberta de que *Keys* têm *outliers* persistentes *por canal*, enquanto *Values* têm picos *por token*.
* ***RoPE* (*Pre-RoPE* vs. *Post-RoPE*):** ***RoPE* (*Rotary Position Embeddings*)** rotaciona pares de canais de *Key* $(2i, 2i+1)$ por um ângulo dependente da posição $\theta_i(t)$ — oscilando rapidamente em **pares de alta frequência** e mudando lentamente em **pares de baixa frequência**. ***Pre-RoPE*** quantiza $K$ antes da rotação; ***Post-RoPE*** quantiza $K$ depois da rotação.
* ***Streaming Residual Buffer*:** Um pequeno *buffer* *FP16*/*BF16* não quantizado que retém os $r < G$ *tokens* de *decode* mais recentes até que $G$ *tokens* de *Key* se acumulem e possam ser quantizados juntos *per-channel*.
* ***Bit-Packing* e Transações de Memória Coalescidas:** Empacotar múltiplos inteiros pequenos em uma palavra `uint8` (dois *INT4*) ou `uint32` (oito *INT4*), organizados de forma que *threads* adjacentes da GPU leiam pedaços contíguos de 128 bits da memória (**transações coalescidas**).
* **Dequantização *On-the-Fly*, *SM*, *Shared Memory* (*SRAM*), Registradores, *PTX*, *ALU*, `lop3`, `fma` e *Online Softmax*:** Dentro de um ***SM* (*Streaming Multiprocessor*)** da GPU, *kernels* de atenção carregam *bytes* empacotados da *HBM* para a ***Shared Memory* (*SRAM*)** *on-chip* e **registradores** da *thread*, desempacotam-nos usando instruções de ***ALU*** (unidade lógico-aritmética) — como o *assembly* ***PTX*** de *Hopper* (**SM90**) / *Ada* (**SM89**) `cvt.rn.f16x2.e4m3x2`, `wgmma.mma_async` de *Hopper*, ou **`lop3`** (lógica bit a bit de 3 entradas) + **`fma`** (*fused multiply-add*) manipulando **bits de mantissa *FP16* *IEEE*** — e os incorporam ao ***online softmax*** (calculando probabilidades de atenção bloco a bloco sem materializar a matriz completa de pontuações).
* ***Register Pressure*, *Warp Occupancy*, *Needle-in-a-Haystack* e *Perplexity Delta*:** Usar registradores demais por *thread* (***register pressure***) reduz a ***warp occupancy*** (quantos *warps* um *SM* consegue manter ativos para esconder a latência da *HBM*). ***Perplexity delta*** mede o quanto a qualidade de predição do próximo *token* degrada, enquanto ***Needle-in-a-Haystack*** testa a recuperação exata de um fato oculto dentro de um contexto longo.

---

## 1. Por que Comprimir o *KV Cache*?

Mesmo com *Grouped-Query Attention* (*GQA*), o *KV cache* cresce linearmente com o *batch size* $B$ e o comprimento de sequência $S$:

$$\text{KV Bytes} = 2 \cdot L \cdot H_{\text{kv}} \cdot d_{\text{head}} \cdot S \cdot B \cdot b_{\text{elem}}$$

Onde $2$ contabiliza *Key* + *Value*, $L$ é a contagem de camadas, $H_{\text{kv}}$ é a contagem de cabeças *KV*, $d_{\text{head}}$ é a dimensão da cabeça e $b_{\text{elem}}$ são os *bytes* por elemento armazenado ($2$ para *FP16*/*BF16*, $1$ para *FP8*/*INT8*, $0.5$ para *INT4*).

### Impacto Exato na Pegada de Memória e Largura de Banda (Exemplo Resolvido: Llama-3.1-70B)

Parâmetros: $L = 80$, $H_{\text{kv}} = 8$ (*GQA* $8\times$), $d_{\text{head}} = 128$, contexto $S = 32{,}768$ *tokens*, *batch* $B = 32$:

| Precisão *KV* | Bits/Elem ($b_{\text{elem}}$) | Bytes / *Token* | *KV* Total ($B=32, S=32\text{K}$) | Leitura *KV* no *Decode* / Passo ($B=32, S=32\text{K}$) | Economia vs. *BF16* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***BF16* / *FP16*** | 16 bits ($2.0\text{ B}$) | $327{,}680\text{ B}$ ($320\text{ KiB}$) | **$320.0\text{ GiB}$** | $320.0\text{ GiB}$ | $1.0\times$ (*Baseline*) |
| ***FP8 E4M3* / *INT8*** | 8 bits ($1.0\text{ B}$) | $163{,}840\text{ B}$ ($160\text{ KiB}$) | **$160.0\text{ GiB}$** (+~1–3% meta de escala) | $160.0\text{ GiB}$ | **$\sim 2.0\times$** |
| ***INT4* (Grupo 128, *scale*+*zp* *FP16*)** | 4 bits ($0.5\text{ B}$ + meta) | $81{,}920\text{ B} + 5{,}120\text{ B}$ ($85\text{ KiB}$) | **$85.0\text{ GiB}$** ($4.25\text{ bits ef.}$) | $85.0\text{ GiB}$ | **$\sim 3.76\times$** |
| ***INT2* (Grupo 64, *scale*+*zp* *FP16*)** | 2 bits ($0.25\text{ B}$ + meta) | $40{,}960\text{ B} + 10{,}240\text{ B}$ ($50\text{ KiB}$) | **$50.0\text{ GiB}$** ($2.5\text{ bits ef.}$) | $50.0\text{ GiB}$ | **$\sim 6.40\times$** |

Como o *decode* é estritamente limitado por largura de banda da *HBM*, comprimir *KV* de *BF16* para *FP8* ou *INT4* não apenas permite *batches* ($B$) ou contextos ($S$) $2\times$–$3.8\times$ maiores; em contextos longos onde leituras do *KV cache* dominam as leituras de pesos, isso **acelera diretamente a *Inter-Token Latency* (*ITL*) do *decode*** ao cortar o tráfego da *HBM* pela metade (ou por $3.8\times$).

---

## 2. Formatos Numéricos e Granularidades de Escala

### 2.1 Tipos de Dados Candidatos

1. ***FP8 E4M3* (`1 sinal, 4 expoente, 3 mantissa`):**
   Intervalo dinâmico $\pm 448$ (sem `Inf`; `0x7F`/`0xFF` reservados para `NaN`), precisão varia suavemente com a magnitude (espaçamento logarítmico). Ideal para tensores *Key*/*Value* cujas magnitudes variam em $10\times$–$50\times$ entre *tokens* ou canais, pois valores pequenos retêm 3 bits de precisão de mantissa enquanto *outliers* grandes cabem sem *clipping* severo. (*FP8* ***E5M2*** tem intervalo mais amplo $\pm 57344$, mas apenas 2 bits de mantissa — grosso demais para pontuações sensíveis de atenção *KV*; *E4M3* é o padrão para *KV cache*.)
2. **Inteiro Uniforme Simétrico / Assimétrico (*INT8* / *INT4*):**
   * **Quantização Simétrica (usada para *INT8* / *FP8*):**
     $$q = \text{clamp}\left(\text{round}\left(\frac{x}{s}\right), -Q_{\max}, Q_{\max}\right), \quad s = \frac{\max(|X|)}{Q_{\max}}, \quad \hat{x} = q \cdot s$$
     Para *INT8*, $Q_{\max} = 127$. Rápida (`x_fp = q * s`), requer apenas 1 escala $s$ *FP16*/*FP32* por grupo.
   * **Quantização Assimétrica (Afim) (essencial para *INT4*):**
     $$q = \text{clamp}\left(\text{round}\left(\frac{x - z}{s}\right), 0, 2^b - 1\right), \quad s = \frac{\max(X) - \min(X)}{2^b - 1}, \quad z = \min(X), \quad \hat{x} = q \cdot s + z$$
     (Alternativamente, *zero-point* inteiro $z_{\text{int}} = \text{round}(-\min(X)/s)$.) A quantização assimétrica evita desperdiçar metade dos 16 compartimentos discretos de *INT4* quando a distribuição de um canal é fortemente enviesada para positivo ou negativo (comum em canais de *Key*!).

### 2.2 Escalonamento Estático vs. Dinâmico

* **Quantização Estática (`k_scale`, `v_scale` calibrados *offline*):**
  Usando um conjunto de calibração (ex.: 512 amostras do Pile/WikiText), registra `absmax` corrente por camada ou por cabeça (ou percentil ótimo em *MSE*, ex.: $99.9\%$) para pré-computar escalas *FP32* fixas `k_scale[L, H_kv]`, `v_scale[L, H_kv]`.
  * *Prós:* Zero *overhead* de redução (`max/min`) em tempo de execução durante a escrita; funciona perfeitamente com escalonamento *per-tensor*/*per-head* de `FP8 E4M3` no vLLM (`--kv-cache-dtype fp8`).
  * *Contras:* Não consegue se adaptar a *prompts* fora da distribuição ou picos acentuados *per-token*/*per-channel* sem *clipping* excessivo. Falha muito mal em *INT4*!
* **Quantização Dinâmica (Cálculo *Online* de Escala):**
  Computa `s` (e `z`) *on-the-fly* durante a escrita no *KV cache* sobre cada vetor/*tile* à medida que os *tokens* são produzidos.
  * *Prós:* Acompanha o intervalo dinâmico exato de cada *token*/canal em tempo de execução; obrigatória para *INT4* e *INT8* de alta acurácia.
  * *Contras:* Requer redução *online* (`warp reduce max/min`) e armazenamento extra de metadados na *VRAM* para escalas/*zero-points*.

### 2.3 Hierarquia de Granularidade de Escala

Seja um tensor de *KV cache* para uma camada com formato `[H_kv, S, d_head]`. Em termos de PyTorch, a granularidade de escala determina sobre qual eixo (`dim`) você reduz ao computar `amax` ou `min`/`max`:

1. ***Per-Tensor*:** 1 escala escalar `s` para todas as cabeças, *tokens* e canais na camada (`X.abs().max()`). (Metadados mais rápidos, pior acurácia se qualquer cabeça/canal tiver *outliers*.)
2. ***Per-Head*:** `[H_kv]` escalas (1 escala por cabeça *KV*, reduzindo sobre `(S, d_head)`). Usado pela quantização estática *FP8* de *KV* no vLLM (`k_scale`, `v_scale` por camada/cabeça).
3. ***Per-Token* (Por linha ao longo de `d_head`, ou *Group-wise* ao longo de `d_head`):**
   Escala computada através dos $d_{\text{head}}$ (ou subgrupo $g=64/128$) canais de um *único* *token* $t$ (`X.abs().amax(dim=-1)`), resultando em formato `[H_kv, S, d_head / g]`. Captura mudanças de amplitude *token-to-token* imediatamente conforme cada novo *token* chega!
4. ***Per-Channel* (Por coluna ao longo da sequência `S`, ou *Group-wise* ao longo de `S`):**
   Escala computada através de uma janela de *tokens* $G_s$ (ex.: $G_s = 32$ ou $64$ *tokens*) para um *único* canal de *feature* $d \in [0, d_{\text{head}}-1]$ (`X.view(..., S // G_s, G_s, d_head).abs().amax(dim=-2)`), resultando em formato `[H_kv, S / G_s, d_head]`.

---

## 3. Por que *Keys* e *Values* Têm Geometrias de *Outliers* Ortogonais

O *profiling* empírico nas famílias Llama, Mistral, Qwen e Gemma revela uma assimetria estrutural marcante entre as matrizes $K$ e $V$ — descoberta e explorada pelo **KIVI** (Liu et al., 2024) e pelo **KVQuant** (Hooper et al., 2024):

### 3.1 Matriz *Key* ($K$): *Outliers* Afiados e Persistentes por Canal (e a Reviravolta do *RoPE*!)

Na atenção de *Transformers*, certas dimensões fixas de *feature* $d \in [0, d_{\text{head}}-1]$ da projeção *Key* carregam sistematicamente magnitudes $10\times$–$100\times$ maiores do que canais vizinhos ao longo de **quase todos os *tokens*** (atuando como vieses estruturais massivos ou âncoras de *sink-token* para o roteamento por produto escalar $QK^\top$).

* **Consequência para Quantização *Per-Token* de *Key*:**
  Se você quantizar vetores *Key* *per-token* (computando uma escala $s_t$ ao longo de todos os $d_{\text{head}} = 128$ canais do *token* $t$), um único canal *outlier* com magnitude $40.0$ força $s_t = 40.0 / 7.5 \approx 5.3$ em *INT4*. Todo canal normal em $[-0.5, 0.5]$ colapsa para **zero** (`round(0.3 / 5.3) = 0`), destruindo a precisão da atenção!
* **Consequência para Quantização *Per-Channel* de *Key*:**
  Se você quantizar *Key* *per-channel* (computando $s_d$ ao longo do eixo de sequência $S$ para o canal $d$), o canal *outlier* ganha sua própria escala grande $s_{d_{\text{out}}}$, enquanto canais normais mantêm escalas apertadas $s_{d_{\text{norm}}} \approx 0.05$, preservando resolução completa de 4 bits em todo lugar!

#### Quantização de *Key* *Pre-RoPE* vs. *Post-RoPE*

Existe uma interação sutil com ***Rotary Position Embeddings* (*RoPE*)**:
O *RoPE* pareia canais $(2i, 2i+1)$ e os rotaciona pelo ângulo dependente da posição do *token* $\theta_i(t) = t \cdot \text{base}^{-2i/d}$:

$$\begin{pmatrix} k'_{2i}(t) \\ k'_{2i+1}(t) \end{pmatrix} = \begin{pmatrix} \cos\theta_i(t) & -\sin\theta_i(t) \\ \sin\theta_i(t) & \cos\theta_i(t) \end{pmatrix} \begin{pmatrix} k_{2i}(t) \\ k_{2i+1}(t) \end{pmatrix}$$

1. **Antes do *RoPE* (*Pre-RoPE*):** O canal $2i$ pode ter um *outlier* constante massivo ($+40$) enquanto o canal $2i+1$ é minúsculo ($\pm 0.2$). A variância do canal *pre-RoPE* é estritamente estacionária ao longo de $S$. Entretanto, armazenar em *cache* *Keys* ***Pre-RoPE*** significa que o *kernel* de atenção precisa aplicar *RoPE* *on-the-fly* a todo bloco $K$ em *cache* durante cada passo de *decode* — adicionando computação trigonométrica e impedindo reuso direto do *PagedAttention* fusionado padrão!
2. **Depois do *RoPE* (*Post-RoPE*):** Rotacionar $(k_{2i}, k_{2i+1})$ mistura o *outlier* entre os dois canais pareados à medida que $\cos(t \cdot \omega_i)$ e $\sin(t \cdot \omega_i)$ oscilam ao longo de $t$!
   * **Pares de alta frequência ($i \approx 0$):** $\theta_0(t) = t\text{ rad}$ rotaciona rapidamente a cada *token*, de modo que o *outlier* oscila fortemente entre $-40$ e $+40$ dentro de uma janela curta de *tokens* — ainda gerenciável via **agrupamento simétrico/assimétrico *per-channel* sobre pequenos *chunks* de *tokens* ($G_s = 32$ ou $64$)** porque ambos os canais do par simplesmente adotam a envoltória $\sqrt{k_{2i}^2 + k_{2i+1}^2}$, embora o intervalo dinâmico dobre para o parceiro não *outlier*.
   * **Pares de baixa frequência ($i \approx d/2 - 1$):** $\theta_i(t)$ muda lentamente ao longo de milhares de *tokens*, de modo que os *outliers* de canal permanecem quase constantes dentro de um grupo de $64$ *tokens*.
   * **Nuance (*KVQuant* vs. *KIVI*):** O ***KVQuant*** quantiza explicitamente *Keys* ***pre-RoPE*** *per-channel* para isolar completamente o *outlier* não misturado (e funde o *RoPE* na dequantização), ao passo que o ***KIVI*** quantiza *Keys* ***post-RoPE*** *per-channel* ao longo de grupos residuais de tamanho $G$ (ex.: $G=32$) para evitar *overhead* de *RoPE* em tempo de execução enquanto ainda isola pares de canais dos outros 126 canais.

### 3.2 Matriz *Value* ($V$): Variância *Token-Wise*, *Outliers* de Canal Mínimos

Diferente de *Keys* — que são casadas via produtos escalares contra *Queries* e desenvolvem âncoras fixas de canal — *Values* representam cargas úteis de soma ponderada ($\sum \alpha_{ij} V_j$). Empiricamente:
* *Values* exibem **nenhum *outlier* persistente forte por canal**, **mas** exibem picos acentuados **de magnitude por *token*** (ex.: *attention sink token* $0$, pontuação ou *tokens* de entidades-chave têm norma *L2* global $5\times$–$15\times$ maior que *tokens* de preenchimento).
* **Estratégia Ótima:** Quantizar *Values* ***per-token*** (ao longo de `d_head` ou subgrupos de `d_head`). Além disso, como cada passo de *decode* produz imediatamente um vetor $V_t \in \mathbb{R}^{d_{\text{head}}}$ completo, a quantização *per-token* requer **zero espera** por *tokens* futuros!

---

## 4. Arquitetura Assimétrica de Quantização *K*/*V* (*KIVI* e *Streaming Residual Buffers*)

Juntando a física, chegamos ao **esquema assimétrico *K*/*V*** (exemplificado pelo ***KIVI***):

* ***Keys* (`K`):** Quantizadas ***per-channel*** ao longo de um grupo de $G$ *tokens* (ex.: $G = 32$ ou $64$).
  * *O Problema de Streaming:* Durante o *decode* autorregressivo, os *tokens* chegam **1 por vez** (formato `[H_kv, 1, d_head]`). Você não pode calcular uma escala *per-channel* `min`/`max` ao longo de $32$ *tokens* no eixo de sequência `S` quando apenas $1$ novo *token* existe!
  * *Solução — Buffer Residual Não Quantizado:* Mantenha um pequeno ***streaming residual buffer*** em *FP16*/*BF16* de capacidade $R = G$ *tokens* (guardando no máximo $31$ *tokens* não quantizados por sequência ativa — memória desprezível, $<0.1\%$ de um contexto $32\text{K}$!). Assim que o *buffer* residual acumula $G$ *tokens*, um *kernel* de passo empacota todos os $G$ *tokens* de *Key* juntos *per-channel* em *INT4*/*INT2* e os descarrega (*flush*) no *pool* *KV* comprimido, resetando o comprimento $r$ do *buffer* residual para $0$.
* ***Values* (`V`):** Quantizados ***per-token*** (ao longo de `d_head`, ou grupos de `d_head`). Como todos os $d_{\text{head}}$ elementos de $V_t$ ficam prontos imediatamente no *token* $t$, $V_t$ pode ser quantizado na hora (ou agrupado junto com o *flush* residual de $K$ para escalonamento uniforme de *kernels*).

### Fluxograma de Arquitetura: Eixos de *Outliers* e Granularidades Assimétricas

```mermaid
flowchart TD
    KV["Projeção KV da Camada l (Formato: H_kv x S x d_head)"] --> SplitK["Tensor Key K (Roteamento por Produto Escalar)"]
    KV --> SplitV["Tensor Value V (Soma Ponderada de Conteúdo)"]

    SplitK --> KPhysics["Eixo de Outlier: Índices Fixos de Canal d (picos 10x-100x, estacionário Pre-RoPE / pareado Post-RoPE)"]
    KPhysics --> KStrat{"Eixo de Quantização para K"}
    KStrat -->|"Errado: Per-Token"| KFail["Único canal outlier infla escala s_t -> canais normais colapsam para 0"]
    KStrat -->|"Ótimo: Per-Channel (Grupo G ao longo de S)"| KGood["Isola canais outliers; requer Buffer Residual FP16 (tamanho < G) durante decode"]

    SplitV --> VPhysics["Eixo de Outlier: Tokens Específicos t (Attention Sinks / Anchor Tokens)"]
    VPhysics --> VStrat{"Eixo de Quantização para V"}
    VStrat -->|"Errado: Per-Channel"| VFail["Token sink t=0 infla escala ao longo de toda a janela da sequência"]
    VStrat -->|"Ótimo: Per-Token (ao longo de d_head)"| VGood["Quantização instantânea na escrita (0 buffering residual necessário)"]
```

---

## 5. Mecânica de *Kernel*: *Quantize-on-Write* e *Dequantize-on-Attention*

Armazenar valores *KV* empacotados em *INT4* ou *FP8* economiza capacidade e largura de banda de *HBM*, **mas *Tensor Cores* da GPU na atenção padrão não conseguem multiplicar diretamente *Queries* *BF16* por *Keys* *INT4*** (especialmente com *zero-points* assimétricos/*per-channel*). Se uma implementação ingênua em PyTorch dequantizasse todo o tensor comprimido `[H_kv, S, d_head]` de volta para *BF16* na *HBM* antes de chamar `F.scaled_dot_product_attention`, ainda escreveria e releria o tensor *BF16* completo — destruindo os ganhos de largura de banda. Em vez disso, *kernels* fusionados de atenção precisam executar **dequantização *on-the-fly* em registradores/*SRAM*** logo antes do produto escalar.

### 5.1 *Layout* de Memória e *Bit-Packing* (*INT4*)

Em CUDA/*Triton*, dois elementos *INT4* são empacotados em um único *byte* `uint8` (ou oito elementos *INT4* em uma palavra `uint32`):

```c
// Empacotando 8 x inteiros de 4 bits sem sinal em uma palavra uint32 em registradores
uint32_t packed = (q0) | (q1 << 4) | (q2 << 8) | (q3 << 12)
                | (q4 << 16) | (q5 << 20) | (q6 << 24) | (q7 << 28);
```

Para o ***layout* de *Key* *per-channel*** dentro de um bloco *PagedAttention* de $B = 32$ *tokens* (`G = 32`), armazenar `[H_kv, d_head, B/8]` (`uint32`) em vez de `[H_kv, B, d_head/8]` garante transações de memória coalescidas de 128 bits quando as *threads* carregam todos os $32$ *tokens* de um grupo de canal simultaneamente.

### 5.2 *Overhead* de Dequantização Rápida em Registradores

Dentro de um *loop* de *tile* do *FlashAttention* / *PagedAttention*:
1. **Carregar *Tile* Comprimido:** O *warp* carrega pesos empacotados `uint8`/`uint32` + `scale` e `zero_point` *FP16* da *HBM*/*shared memory* para registradores (**2x–4x menos *bytes* transferidos da *HBM***).
2. **Desempacotar e Dequantizar em Registradores:**
   * **Para *FP8 E4M3* -> *BF16*/*FP16*:** Em *Hopper* (*SM90*) / *Ada* (*SM89*), a instrução *PTX* `cvt.rn.f16x2.e4m3x2` converte 2 valores *FP8* em `half2` em uma única instrução rápida de *ALU*, ou *Tensor Cores* *FP8* (`wgmma.mma_async` com `e4m3`) podem consumir *FP8* diretamente se $Q$ for convertido dinamicamente para *FP8*!
   * **Para *INT4* -> *FP16*:** Usar truques de manipulação de bits (ex.: truque de *magic-bias* `lop3` + `fma` do FasterTransformer / Marlin / FlashInfer, convertendo inteiros de 4 bits diretamente para bits de mantissa *IEEE FP16* sem travamentos de *cast* inteiro-para-float) custa ~2–4 instruções de *ALU* a cada 4 elementos:
     ```c
     // Dequantiza em registradores: x_fp16 = fma(q_fp16, scale_fp16, -zp_times_scale_fp16)
     ```
3. **Computar $QK^\top$ e $PV$:** Executa instruções padrão *MMA*/*FMA* em *FP16*/*BF16* em *SRAM*/registradores. Nunca materializa o tensor $K/V$ *FP16* dequantizado de volta para a *HBM*!

### 5.3 Diagrama de Sequência de Inferência Ponta a Ponta

```mermaid
sequenceDiagram
    participant Model as "Camada Transformer l"
    participant Resid as "Buffer Residual FP16 (cap G=32)"
    participant Quant as "Kernel KV Quantize"
    participant HBM as "Pool KV Paginado (INT4/FP8 + Escalas)"
    participant Attn as "Kernel de Atenção Fusionada (SRAM)"

    Note over Model,Attn: Passo A: Escrever K_t, V_t Recém-Computados
    Model->>Quant: Emite K_t, V_t (BF16) para tokens atuais de decode/chunk
    Quant->>HBM: Quantiza V_t Per-Token -> grava V_t empacotado + (s_v, z_v)
    Quant->>Resid: Anexa K_t ao Buffer Residual FP16 (len = r)
    alt Buffer Residual Cheio (r == 32)
        Resid->>Quant: Descarrega (flush) 32 tokens K
        Quant->>HBM: Quantiza K[0..31] Per-Channel -> grava K empacotado + (s_k, z_k)
        Resid->>Resid: Reseta r = 0
    end

    Note over Model,Attn: Passo B: Leitura de Atenção Fusionada & Dequantização On-the-Fly
    Model->>Attn: Passa Q_t (BF16) + Block Table
    loop Sobre Páginas KV Comprimidas na HBM
        Attn->>HBM: Carga Coalescida de K_page, V_page empacotados + (scales, zero_points)
        HBM-->>Attn: 2x-4x menos bytes da HBM para Shared Mem / Registradores
        Attn->>Attn: Bit-unpack & dequantização FMA de K, V em registradores (nunca grava FP16 na HBM)
        Attn->>Attn: Computa Q_t * K_hat^T -> online softmax -> acumula * V_hat
    end
    Attn->>HBM: Carrega minúsculo Buffer Residual FP16 K[0..r-1] diretamente (sem dequant)
    Attn->>Attn: Incorpora tokens residuais no acumulador de online softmax
    Attn-->>Model: Retorna Saída O_t (BF16)
```

### 5.4 Modos de Falha e Limites de *Overhead*

* ***Register Pressure* e Queda de *Occupancy*:** Desempacotar 8× valores *INT4* por `uint32` junto com `scale`, `zero_point` e acumuladores de atenção *FP32* aumenta a contagem de registradores por *thread*. Se a contagem de registradores exceder $64$–$128$ por *thread* em um *SM*, a *warp occupancy* cai — significando que você precisa manter os *tiles* dequantizados estreitos (ex.: `BLOCK_N = 32` ou `64`) para que a matemática fique oculta atrás da latência da *HBM*.
* ***Overhead* em Contexto Curto:** Quando $S$ é pequeno ($S < 512$) e $B = 1$, o tempo de leitura *KV* na *HBM* é minúsculo comparado às leituras dos pesos do modelo; a latência de *ALU* do *bit-unpacking* *INT4* pode na verdade tornar o *decode* ligeiramente *mais lento* que *BF16*, ao passo que ***FP8 E4M3*** em *Hopper*/*Ada* tem *overhead* de conversão próximo de zero e mantém paridade ou velocidade maior em todos os comprimentos.
* **Colapso de Precisão em *Needle-in-a-Haystack* / Raciocínio Matemático:** Quantização agressiva *INT4* *per-tensor* ou *INT2* não agrupada degrada recuperação exata de longo alcance e aritmética multi-dígito. A melhor prática é ***FP8 E4M3*** como padrão seguro (economia de $2\times$, *perplexity delta* $<0.1\%$) e ***INT4* agrupado estilo *KIVI* + *buffer* residual *FP16*** ao buscar $3.5\times+$ de compressão sob orçamentos apertados de *VRAM*.

---

## Navegação

* [← Anterior: *Chunked Prefill*](./02-hybrid-scheduling-chunked-prefill.md)
* [Visão Geral do Estágio 5](./README.md)
* [Próximo: Hierarquia de *Offloading* →](./04-offloading-hierarchy.md)
