# 01 — Representação Numérica

[← Índice do Estágio 6](./README.md) · **Próximo:** [02 — *Outliers* e Calibração →](./02-outliers-and-calibration.md)

---

*Large language models* armazenam bilhões de números e os movem repetidamente da memória lenta fora do *chip* para unidades rápidas de computação toda vez que geram uma palavra. Escolher como cada número é codificado em bits — e como grupos de números compartilham fatores de escala — determina tanto quanta memória um modelo precisa quanto quão precisamente ele preserva seu comportamento.

## Conceitos e Terminologia

Todos os termos técnicos, formatos numéricos e conceitos de hardware usados neste documento são definidos abaixo em ordem de dependência:

1. **Blocos Construtivos do Modelo e Termos de Inferência:**
   * **Pesos ($W$) e Ativações ($X$):** Pesos são os números fixos e aprendidos armazenados dentro de uma rede neural; ativações são os números temporários computados conforme o texto de entrada passa por cada camada.
   * ***Transformer* Denso:** Uma rede neural *Transformer* na qual todo parâmetro de peso participa de cada *forward pass* (em oposição a modelos *Mixture-of-Experts* esparsamente ativados).
   * ***Decode* Autorregressivo e *Batch-1 Decode*:** Gerar texto de saída um *token* (fragmento de palavra) por vez, onde cada novo *token* depende de todos os *tokens* anteriores. "*Batch-1*" significa servir uma única requisição de usuário por vez.
   * ***KV Cache* (*Key-Value Cache*):** Memória da GPU que armazena vetores intermediários de *Key* e *Value* de *tokens* anteriores para que não precisem ser recomputados a cada passo de *decode*.
   * ***Logits* e *Perplexity* (*PPL*):** *Logits* são as pontuações brutas e não normalizadas que um modelo gera para todo *token* em seu vocabulário antes de convertê-las em probabilidades. *Perplexity* é uma métrica padrão que mede quão incerto um modelo de linguagem está ao prever texto (menor é melhor).
   * **Quantização e Dequantização:** Quantização mapeia números de alta precisão (como 16 bits) para representações compactas de menor precisão (como 8 bits ou 4 bits) para economizar memória e largura de banda; dequantização converte-os de volta para números de maior precisão antes da aritmética.
   * **Ruído de Quantização (*Quantization Noise*):** O pequeno erro de arredondamento introduzido entre um número original e seu valor quantizado-e-dequantizado.
   * ***Activation Outliers*, `LayerNorm` e `RMSNorm`:** *Activation outliers* são uma fração minúscula de canais de *features* cujas magnitudes são $10\times$–$100\times$ maiores que canais típicos. `LayerNorm` e `RMSNorm` são camadas de normalização que reescalam ativações entre blocos *Transformer* para manter magnitudes estáveis.

2. **Memória da GPU e Hardware de Computação:**
   * ***VRAM* e *HBM* (*High Bandwidth Memory*):** A memória principal fora do *chip* da GPU (ex.: 80 GB em uma NVIDIA A100 ou H100) onde residem os pesos do modelo e o *KV Cache*.
   * ***On-Chip SRAM*, *Shared Memory* (`SMEM`) e Registradores:** Pequenos *pools* de memória ultrarrápida localizados diretamente dentro dos núcleos de computação da GPU, usados para estagiar dados imediatamente antes da execução matemática.
   * ***CUDA Core*:** Uma unidade aritmética programável de propósito geral em uma GPU NVIDIA usada para matemática *elementwise*, manipulação de bits e fluxo de controle.
   * ***Tensor Core* (`HMMA`, `IMMA`, `wgmma`) e `TMA`:** Unidades de hardware especializadas em multiplicação-acumulação matricial em GPUs NVIDIA. `HMMA` executa matemática matricial em ponto flutuante de 16 bits; `IMMA` executa matemática matricial inteira; `wgmma` (*Warp Group Matrix Multiply-Accumulate*) é a instrução assíncrona de *Tensor Core* da geração *Hopper*; `TMA` (*Tensor Memory Accelerator*) é o hardware *Hopper* que copia *tiles* multidimensionais de dados assincronamente entre *HBM* e *Shared Memory*.
   * ***Ampere*, *Hopper* e *Blackwell*:** Arquiteturas sucessivas de GPU de *data center* da NVIDIA (A100 = *Ampere*, H100 = *Hopper*, B200 = *Blackwell*).
   * ***MAC*, `FMA` (`fma.rn.f16`) e `LOP3`:** Uma *Multiply-Accumulate* (*MAC*) computa $a \times b + c$. `FMA` (*Fused Multiply-Add*) executa isso em uma instrução de hardware (`rn` = arredondamento para o par mais próximo). `LOP3` é uma instrução de tabela verdade bit a bit de 3 entradas usada para desempacotar inteiros de 4 bits dentro de registradores.
   * ***GEMM*, Dimensão de Redução ($K$) e Epílogo:** *General Matrix Multiply* ($Y = XW$), onde $X \in \mathbb{R}^{M \times K}$ e $W \in \mathbb{R}^{K \times N}$ são somados ao longo de sua dimensão interna compartilhada $K$ (a dimensão de redução). O epílogo é o passo final após o término da soma em $K$, onde fatores de escala são aplicados e resultados são gravados.
   * **`W4A16`, `W8A8` e `W4A4`:** Abreviação de precisão especificando a largura em bits de Peso (`W`) e Ativação (`A`) — por exemplo, `W4A16` usa pesos de 4 bits e ativações de 16 bits.

3. **Formatos Numéricos em Ponto Flutuante e em Nível de Bit:**
   * ***IEEE-754*, Sinal ($S$), Expoente ($E$), Mantissa ($M$) e Viés (*Bias* $B$):** *IEEE-754* é a especificação padrão para números binários em ponto flutuante. Um *float* divide seus bits em 1 bit de sinal $S$ (positivo/negativo), $E$ bits de expoente (escala de potência de dois, deslocada por um viés constante $B = 2^{E-1}-1$) e $M$ bits de mantissa/significando (precisão fracionária dentro dessa potência de dois).
   * ***Binade* e *ULP* (*Unit in the Last Place*):** Uma *binade* é o intervalo entre duas potências consecutivas de dois, $[2^k, 2^{k+1})$. *ULP* é o espaçamento entre dois números em ponto flutuante representáveis adjacentes nessa *binade*.
   * **Números Normais vs. Subnormais e *Gradual Underflow*:** Números normais têm um `1.` implícito antes da mantissa; números subnormais (quando os bits do expoente são todos zeros) substituem-no por `0.` para que valores próximos de zero encolham suavemente ("*gradual underflow*") em vez de caírem direto para zero.
   * **`Inf` e `NaN`:** Padrões especiais de bits em ponto flutuante representando Infinito ($\pm\infty$) e *Not-a-Number* (resultados inválidos).
   * **`FP32`, `FP16` e `BF16`:** Formatos padrão de ponto flutuante de 32 bits (`1|8|23`) e 16 bits. `FP16` (`1|5|10`) prioriza precisão; `BF16` (`1|8|7`, *Brain Float 16*) iguala o expoente de 8 bits do `FP32` para amplo intervalo dinâmico.
   * **`FP8` (`E4M3` e `E5M2`) e *OCP*:** Formatos de ponto flutuante de 8 bits padronizados por NVIDIA, ARM, Intel e pelo *Open Compute Project* (*OCP*). `E4M3` (4 bits de expoente, 3 de mantissa) favorece precisão para pesos e ativações do *forward pass*; `E5M2` (5 bits de expoente, 2 de mantissa) iguala o intervalo de expoente do `FP16` para tensores de alto intervalo dinâmico ou gradientes de treinamento.
   * **`FP4` (`E2M1`):** Um formato de ponto flutuante de 4 bits (1 sinal, 2 expoente, 1 bit de mantissa) codificando 16 valores finitos em $[-6.0, +6.0]$.
   * **`NF4` (*NormalFloat4*), *QLoRA*, `bitsandbytes` e *Double Quantization*:** Um formato de tabela de busca não uniforme de 4 bits introduzido no *QLoRA* (*Quantized Low-Rank Adaptation*, implementado na biblioteca `bitsandbytes`). Seus 16 valores são posicionados em quantis equiprováveis de uma distribuição normal padrão $\mathcal{N}(0,1)$ usando sua função de distribuição acumulada (*CDF* $\Phi$) e *CDF* inversa ($Q_X$). *Double Quantization* comprime ainda mais os próprios fatores de escala de grupo em `FP8` para reduzir a memória de metadados.
   * ***OCP Microscaling* (`MXFP4`, `MXFP8`, `E8M0`) e `NVFP4`:** Formatos com escala em bloco padronizados pelo *OCP* (v1.0) e acelerados nativamente na *Blackwell*. Cada 32 elementos ao longo de $K$ compartilham um fator de escala potência de dois de 8 bits no formato `E8M0` (0 bits de sinal, 8 de expoente, 0 de mantissa). `NVFP4` é a variante da NVIDIA de bloco de 16 elementos usando escalas `FP8 E4M3`.

4. **Formatos Inteiros, Granularidades de Escala e Algoritmos:**
   * **`INT8`, `INT4`, `UINT8`, `UINT4`:** Formatos inteiros com sinal (`INT`, centrados perto de zero via complemento de dois) e sem sinal (`UINT`, não negativos) de 8 bits e 4 bits.
   * **`DP4A` e `TensorRT`:** `DP4A` é uma instrução NVIDIA que executa um produto escalar inteiro de 8 bits com 4 elementos; `TensorRT` é o compilador de inferência de alto desempenho da NVIDIA.
   * **Escala ($s$) e *Zero-Point* ($z$):** Parâmetros que mapeiam inteiros $q$ para valores reais $\hat{x} = s \cdot (q - z)$, onde $s$ define o tamanho do passo e $z$ é o código inteiro que representa o `0.0` real.
   * **Quantização Simétrica vs. Assimétrica (Afim):** Quantização simétrica fixa $z = 0$ sobre $[-\alpha, +\alpha]$; quantização assimétrica permite $z \neq 0$ para que intervalos enviesados $[x_{\min}, x_{\max}]$ usem todos os códigos inteiros de forma eficiente.
   * **Escalonamento *Per-Tensor*, *Per-Channel*, *Per-Token* e *Group-Wise*:** Granularidades nas quais as escalas $s$ são compartilhadas: uma escala por matriz (*per-tensor*), uma por coluna de saída (*per-channel*), uma por linha de *token* de entrada (*per-token*), ou uma por fatia contígua de $g$ elementos ao longo de $K$ (*group-wise*, ex.: $g = 128, 64, 32$).
   * **`SmoothQuant`, `AWQ`, `GPTQ` e `DeepSeek-V3`:** `SmoothQuant`, `AWQ` e `GPTQ` são algoritmos de calibração pós-treinamento (detalhados no Doc 02) que preservam a acurácia sob quantização de poucos bits; `DeepSeek-V3` é um LLM *Mixture-of-Experts* de fronteira que usa *GEMMs* `FP8` *block-wise* `1x128`.

---

## 1. Por que a Representação em Nível de Bit Governa a Inferência de LLMs

No PyTorch, uma camada padrão `nn.Linear(K, N)` armazena seu tensor de pesos `W` em `torch.bfloat16` ou `torch.float16`, onde cada parâmetro consome **2 bytes**. Um *Transformer* denso de 70B parâmetros requer $70 \times 10^9 \times 2 = 140\text{ GB}$ apenas para pesos estáticos — disparando uma falha imediata de *out-of-memory* em uma única GPU H100/A100 de 80 GB antes de alocar um único *byte* de *KV Cache* ou ativações. Além disso, durante o *decode* autorregressivo *batch-1*, cada *token* gerado executa uma multiplicação vetor-matriz (`[1, K] @ [K, N]`): a GPU realiza apenas duas operações em ponto flutuante por peso, mas precisa transmitir toda a matriz de pesos da *HBM* (*VRAM*) lenta fora do *chip* para a *SRAM*/registradores *on-chip* a cada único *token*. Nesse regime, a latência de inferência é governada quase inteiramente por ***bytes* movidos da *HBM***, não pela velocidade aritmética.

Reduzir a representação dos pesos de 16 bits para 8 bits ou 4 bits corta a pegada estática de *VRAM* e o tráfego de *HBM* no *decode* em **2× a 4×**. Contudo, nem todas as codificações de 4 bits ou 8 bits alocam seus orçamentos de bits igualmente:

* **Formatos inteiros (`INT8`, `INT4`)** espaçam valores representáveis **uniformemente** ao longo de um intervalo linear (como `torch.linspace(-alpha, alpha, 2**b)`), maximizando a precisão perto das bordas externas de um intervalo limitado enquanto dependem de fatores de escala externos para alcance dinâmico.
* **Formatos em ponto flutuante (`FP8`, `FP4`, `MXFP4`)** dividem bits entre um **expoente** (intervalo dinâmico geométrico através de ordens de magnitude, agindo como um nível de *zoom* em potência de dois) e uma **mantissa/significando** (marcas de escala uniformemente espaçadas dentro de cada compartimento de expoente).
* **Formatos de quantis teóricos da informação (`NF4`)** posicionam níveis representáveis de maneira não uniforme nos quantis exatos de uma distribuição normal padrão $\mathcal{N}(0, 1)$, casando com a distribuição empírica em forma de sino de pesos de redes neurais treinadas para que regiões densas perto de zero recebam resolução mais fina do que caudas raras.

Escolher o formato de bit ou a granularidade de escala errados desloca o ruído de quantização para distorção catastrófica de *logits* ou força *fallbacks* caros em software que quebram os *pipelines* de hardware dos *Tensor Cores*.

---

## 2. Formatos em Ponto Flutuante de Baixa Precisão

Um formato em ponto flutuante codifica um número real usando notação científica na base 2: um **bit de sinal** $S$ define positivo ou negativo, um **expoente** $E$ seleciona o intervalo de potência de dois (chamado de *binade*, $[2^k, 2^{k+1})$) e uma **mantissa** $M$ subdivide esse intervalo em $2^M$ passos igualmente espaçados. Como o expoente é armazenado como um inteiro sem sinal $e_{\text{uint}}$, um **viés (*bias*)** constante $B = 2^{E-1} - 1$ é subtraído para que o formato possa representar tanto frações minúsculas (potências negativas de 2) quanto números grandes (potências positivas de 2).

Para uma codificação padrão estilo *IEEE* de $b$ bits em ponto flutuante com 1 bit de sinal $S$, $E$ bits de expoente (com viés $B = 2^{E-1} - 1$) e $M$ bits de mantissa ($b = 1 + E + M$):

* **Números normais** ($1 \le e_{\text{uint}} \le e_{\max}$):
  $$x = (-1)^S \cdot 2^{e_{\text{uint}} - B} \cdot \left(1 + \frac{m_{\text{uint}}}{2^M}\right)$$
  Aqui, o `1.` inicial é implícito — economizando um bit de armazenamento porque todo número binário normalizado começa com `1`.
* **Números subnormais** ($e_{\text{uint}} = 0$):
  $$x = (-1)^S \cdot 2^{1 - B} \cdot \left(0 + \frac{m_{\text{uint}}}{2^M}\right)$$
  Quando $e_{\text{uint}} = 0$, o dígito inicial implícito troca de `1.` para `0.` e o expoente permanece fixado em $2^{1-B}$. Subnormais fornecem ***gradual underflow*** até $2^{1 - B - M}$, preenchendo a lacuna em torno de zero uniformemente em vez de cair abruptamente do menor número normal direto para `0.0`.

### 2.1 `FP8`: `E4M3` vs. `E5M2` (*OFM* / *OCP* / Estilo *IEEE*)

Duas codificações de ponto flutuante de 8 bits padronizadas por NVIDIA/ARM/Intel (e posteriormente pelo *Open Compute Project FP8*) dividem os 7 bits não de sinal de maneira diferente:

| Propriedade | `FP8 E4M3` | `FP8 E5M2` | `FP16` (Referência) | `BF16` (Referência) |
| :--- | :---: | :---: | :---: | :---: |
| ***Bit Layout* (`S \| E \| M`)** | `1 \| 4 \| 3` | `1 \| 5 \| 2` | `1 \| 5 \| 10` | `1 \| 8 \| 7` |
| **Viés do Expoente ($B$)** | $7$ | $15$ | $15$ | $127$ |
| **Representação de Infinito** | **Nenhuma** | `S.11111.00` ($\pm\infty$) | Sim | Sim |
| **Representação de `NaN`** | `S.1111.111` (apenas 2 padrões de bits) | `S.11111.{01,10,11}` (6 padrões de bits) | Sim | Sim |
| **Valor Finito Máximo** | $\pm 448$ ($2^{8} \times 1.75$) | $\pm 57{,}344$ ($2^{15} \times 1.75$) | $\pm 65{,}504$ | $\pm 3.39 \times 10^{38}$ |
| **Menor Normal Positivo** | $2^{-6} = 0.015625$ | $2^{-14} \approx 6.10 \times 10^{-5}$ | $2^{-14}$ | $2^{-126}$ |
| **Menor Subnormal Positivo** | $2^{-9} \approx 0.001953$ | $2^{-16} \approx 1.53 \times 10^{-5}$ | $2^{-24}$ | $2^{-133}$ |
| **Precisão Relativa (*ULP* em 1.0)** | $2^{-3} = 0.125$ (8 passos/*binade*) | $2^{-2} = 0.25$ (4 passos/*binade*) | $2^{-10} \approx 9.77 \times 10^{-4}$ | $2^{-7} \approx 7.81 \times 10^{-3}$ |
| **Papel Primário na Inferência** | **Pesos e ativações** do *forward* | Tensores de **alto intervalo dinâmico** / gradientes | Referência / Acumulador | Referência / Acumulador |

#### Detalhe Crítico em Nível de Bit: Por que `E4M3` Descarta o Infinito

No padrão *IEEE-754*, reservar todo o expoente de bits todos-um (`e_uint == 1111_2 = 15`) para `Inf` e `NaN` desperdiçaria 16 das 256 codificações de 8 bits disponíveis (6,25% de todo o *codebook*). Como pesos e ativações de LLMs no *forward pass* são escalados para um intervalo limitado e nunca produzem legitimamente $\pm\infty$, o `FP8 E4M3` recupera `e_uint = 15` (`1111_2`) para números finitos (`m_uint = 000..110`), reservando **apenas** `S.1111.111` para `NaN`. Essa única decisão de projeto estende a magnitude máxima representável de $240$ para **$448$** ($2^{15-7} \times (1 + 6/8) = 256 \times 1.75 = 448$).

#### *Trade-Off* Entre Intervalo Dinâmico e Precisão

* **`E4M3`** possui **3 bits de mantissa** (8 valores uniformemente espaçados dentro de cada *binade* de potência de 2 $[2^k, 2^{k+1})$), produzindo metade do tamanho do passo de quantização ($\text{ULP} = 2^{-3} \cdot 2^k$) do `E5M2`, ao custo de um intervalo dinâmico menor ($[2^{-9}, 448] \approx 17.8$ *binades*). Para *forward passes* de inferência — onde escalonamento *per-tensor* ou *per-block* alinha picos dos tensores a $\sim 448$ — o `E4M3` supera estritamente o `E5M2` em *perplexity* e acurácia em tarefas *downstream*.
* **`E5M2`** compartilha o intervalo exato de expoente de 5 bits do `FP16` ($\sim 31.8$ *binades*, até $57{,}344$), permitindo conversão de expoente sem perdas a partir de `FP16` simplesmente truncando/arredondando a mantissa de 10 bits para 2 bits. Sua mantissa grossa de 2 bits (apenas 4 passos por potência de dois: $1.0, 1.25, 1.5, 1.75$) introduz maior ruído de arredondamento nos pesos, de modo que o `E5M2` é usado principalmente em gradientes de treinamento ou raros tensores de inferência com intervalo dinâmico extremo (ex.: *logits* de atenção não escalados ou certos *outliers* de *KV Cache*).

---

### 2.2 `FP4 E2M1`: Ponto Flutuante de 4 Bits

A 4 bits por elemento, existem apenas $2^4 = 16$ padrões de bits distintos: 1 bit de sinal, 2 bits de expoente (viés $B = 1$) e 1 bit de mantissa. Não existe nem `Inf` nem `NaN`; todos os 16 códigos representam valores finitos (com tanto `+0.0` quanto `-0.0`).

Sejam $S \in \{0, 1\}$, $e \in \{0, 1, 2, 3\}$, $m \in \{0, 1\}$:
* Se $e = 0$ (subnormal): $x = (-1)^S \cdot 2^{1 - 1} \cdot (0 + 0.5 \cdot m) = (-1)^S \cdot 0.5 \cdot m$
* Se $e \ge 1$ (normal): $x = (-1)^S \cdot 2^{e - 1} \cdot (1 + 0.5 \cdot m)$

O *codebook* completo e exato de 16 valores do `FP4 E2M1` é:

| Padrão de Bits (`S E1 E0 M0`) | `uint4` Sem Sinal | Expoente ($e$) | Mantissa ($m$) | Valor Exato |
| :---: | :---: | :---: | :---: | :---: |
| `0 00 0` | `0` | `0` (subnormal) | `0` | `+0.0` |
| `0 00 1` | `1` | `0` (subnormal) | `1` | `+0.5` |
| `0 01 0` | `2` | `1` ($2^0$) | `0` | `+1.0` |
| `0 01 1` | `3` | `1` ($2^0$) | `1` | `+1.5` |
| `0 10 0` | `4` | `2` ($2^1$) | `0` | `+2.0` |
| `0 10 1` | `5` | `2` ($2^1$) | `1` | `+3.0` |
| `0 11 0` | `6` | `3` ($2^2$) | `0` | `+4.0` |
| `0 11 1` | `7` | `3` ($2^2$) | `1` | `+6.0` |
| `1 00 0` .. `1 11 1` | `8..15` | Espelho de `0..7` | Espelho | `-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0` |

**Propriedade Estrutural Chave:** Observe os tamanhos dos passos: $0 \to 0.5 \to 1.0 \to 1.5 \to 2.0$ têm passo `0.5`, depois $2.0 \to 3.0 \to 4.0$ têm passo `1.0` e $4.0 \to 6.0$ salta `2.0`. Como o `E2M1` concentra 10 de seus 16 níveis dentro de $[-2.0, +2.0]$ enquanto preserva magnitude de pico $\pm 6.0$, ele casa com distribuições de pesos semelhantes à gaussiana muito melhor que o `INT4` uniforme quando combinado com escalonamento fino (como `MXFP4` ou `NVFP4` com tamanho de bloco 16/32).

---

### 2.3 `NF4` (*NormalFloat4*): Representação Ótima por Quantis em 4 Bits

Introduzido no ***QLoRA*** (Dettmers et al., 2023), o ***NormalFloat4* (`NF4`)** é um tipo de dado de 4 bits ótimo do ponto de vista da teoria da informação para pesos normalmente distribuídos com média zero $W \sim \mathcal{N}(0, \sigma^2)$.

#### Construção Matemática

Um tipo de dado de quantil de $k$ bits aloca massa de probabilidade igual ($1/2^k$) para cada compartimento de quantização sob a *CDF* normal padrão $\Phi(x)$ (equivalentemente *CDF* inversa / função quantil $Q_X(p) = \Phi^{-1}(p)$):

$$q_i = \frac{1}{2} \left( Q_X\left(\frac{i}{2^k + 1}\right) + Q_X\left(\frac{i + 1}{2^k + 1}\right) \right)$$

Contudo, uma grade simétrica de 16 níveis derivada diretamente de $2^4 = 16$ quantis não teria um **zero exato** (`0.0`), o que é crítico para pesos esparsos/preenchidos com *padding* e parâmetros nulos. O `NF4` resolve isso construindo uma divisão **assimétrica** positivo/negativo:
* **7 valores negativos** usando $2^{k-1} = 8$ quantis (produzindo 7 pontos médios negativos não nulos + 0),
* **8 valores positivos** usando $2^{k-1} + 1 = 9$ quantis (produzindo 8 pontos médios positivos não nulos + 0),
* Fundindo o `0.0` compartilhado e normalizando todo o *codebook* de 16 entradas pelo seu valor absoluto máximo para que todas as entradas fiquem estritamente em $[-1.0, +1.0]$.

O *codebook* exato resultante de 16 níveis do `NF4` (arredondado para 8 casas decimais conforme implementado no `bitsandbytes`) é:

```text
Codebook NF4 (índice 0..15):
[ -1.00000000, -0.69619280, -0.52507305, -0.39491749,
  -0.28444138, -0.18477343, -0.09105004,  0.00000000,
   0.07958030,  0.16093020,  0.24611230,  0.33791524,
   0.44070983,  0.56261700,  0.72295684,  1.00000000 ]
```

* **Quantização:** Normalize um bloco de pesos $W_b$ pelo seu máximo absoluto $s_b = \max(|W_b|)$ (assim como `w / w.abs().max()` mapeia um tensor PyTorch em $[-1, 1]$), depois mapeie cada valor normalizado $w / s_b \in [-1, 1]$ para o índice mais próximo $i \in \{0, \dots, 15\}$ na tabela `NF4`.
* **Dequantização:** Consulte `NF4_LUT[i]` em registradores/*shared memory* e multiplique por $s_b$.
* **Por que o `NF4` é apenas em software:** Diferente do `FP4 E2M1`, cujos valores seguem potências exatas de dois que multiplicadores de hardware podem decodificar com simples *bit-shifts*, as constantes irregulares em ponto flutuante do `NF4` (como `0.24611230`) não podem ser executadas diretamente por multiplicadores de *Tensor Cores* `FP4` em hardware. O `NF4` exige **dequantização por busca em tabela para `FP16`/`BF16`** antes do `HMMA`, tornando-o ideal para inferência `W4A16` *memory-bound* ou *fine-tuning* *QLoRA*, mas incompatível com matemática nativa `W4A4` em *Tensor Cores*.

---

### 2.4 Formatos *OCP Microscaling*: `MXFP4` e `MXFP8` (Expoentes de Bloco `E8M0`)

Padronizado pela ***Open Compute Project (OCP) Microscaling Formats (MX) Specification v1.0*** (AMD, Arm, Intel, Meta, Microsoft, NVIDIA, Qualcomm) e acelerado nativamente em hardware na **NVIDIA *Blackwell* (*Tensor Cores* de 5ª Geração)**, o *microscaling* preenche a lacuna entre escalonamento *per-tensor* grosso e escalas *group-wise* de alto *overhead* em software.

#### Arquitetura de Bloco

Um tensor *MX* particiona um vetor contíguo de **$k = 32$ elementos** ao longo da dimensão de redução ($K$) em um único **bloco *MX*** compartilhando um **fator de escala sem sinal de 8 bits** $X_{\text{scale}}$ no formato **`E8M0`**:

* **Formato de Escala `E8M0` (8 bits):**
  * **0 bits de sinal, 8 bits de expoente, 0 bits de mantissa** (viés = $127$, idêntico ao expoente `FP32` *IEEE*).
  * Codifica uma **potência exata de dois**:
    $$s = 2^{e_{\text{uint}} - 127}, \quad e_{\text{uint}} \in \{0, 1, \dots, 254\}$$
  * `e_uint = 255` (`11111111_2`) é reservado para `NaN` (se a escala do bloco for `NaN`, todos os 32 elementos no bloco avaliam para `NaN`).
  * Intervalo dinâmico de $s$: de $2^{-127} \approx 5.877 \times 10^{-39}$ até $2^{+127} \approx 1.701 \times 10^{38}$!

#### Bits Efetivos Exatos por Elemento e Vantagem de Hardware

| Formato | Tipo de Elemento | Tamanho do Bloco ($k$) | Formato da Escala Compartilhada | Bits por Elemento (Efetivos) | Memória vs. `BF16` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`MXFP8 (E4M3)`** | `FP8 E4M3` (8 bits) | 32 | `E8M0` (8 bits) | $8 + \frac{8}{32} = \mathbf{8.25}$ bits | Redução de $1.94\times$ |
| **`MXFP8 (E5M2)`** | `FP8 E5M2` (8 bits) | 32 | `E8M0` (8 bits) | $8 + \frac{8}{32} = \mathbf{8.25}$ bits | Redução de $1.94\times$ |
| **`MXFP4 (E2M1)`** | `FP4 E2M1` (4 bits) | 32 | `E8M0` (8 bits) | $4 + \frac{8}{32} = \mathbf{4.25}$ bits | Redução de $3.76\times$ |
| **`NVFP4` (Variante NVIDIA)** | `FP4 E2M1` (4 bits) | **16** | `FP8 E4M3` (8 bits) + `FP32` *per-tensor* | $4 + \frac{8}{16} = \mathbf{4.50}$ bits | Redução de $3.56\times$ |

Por que o *OCP MX* exige **`E8M0`** (escalas em potência de dois) em vez de escalas `FP16` ou `FP8`?
1. **Zero Multiplicação de Mantissa no *Loop* Interno:** Multiplicar um elemento `FP4`/`FP8` por $2^{e - 127}$ é uma **adição inteira de expoente** (*bit shift*) em vez de um multiplicador em ponto flutuante, encolhendo drasticamente a área de silício do *Tensor Core* e a energia por *MAC*.
2. **Escalonamento de Produto Escalar em Hardware:** Durante a multiplicação matricial $C_{mn} = \sum_{b=0}^{K/32 - 1} \left( s_A[m, b] \cdot s_W[b, n] \right) \sum_{i=0}^{31} \tilde{A}_{m, 32b+i} \tilde{W}_{32b+i, n}$, o *Tensor Core* acumula o produto escalar interno de 32 elementos em alta precisão, soma os dois expoentes `E8M0` $e_A + e_W - 254$ em lógica inteira e acumula através dos blocos diretamente em `FP32`!
3. **Seleção de Escala de Quantização (Regra *OCP*):** Dado o máximo do bloco $m_b = \max_{i \in [0, 31]} |x_i|$ e o máximo do formato $M_{\text{fmt}}$ (ex.: $6.0$ para `E2M1`, $448.0$ para `E4M3`), computa-se:
   $$e_{\text{uint}} = \left\lfloor \log_2(m_b) \right\rfloor - \left\lfloor \log_2(M_{\text{fmt}}) \right\rfloor + 127$$
   (limitado a $[0, 254]$). Observe o *trade-off*: como $s$ só pode variar por fatores de **2×**, o maior elemento em um bloco de 32 elementos pode utilizar tão pouco quanto $50\%$ do intervalo dinâmico do `FP4` (ex.: se $\max |x_i| = 6.1$, $s$ salta de $1$ para $2$, mapeando $6.1 \to 3.05$ e deixando `4.0` e `6.0` sem uso). É por isso que a NVIDIA introduziu o **`NVFP4`** com tamanho de bloco $k=16$ e escalas **`FP8 E4M3`** (que incluem uma mantissa de 3 bits) para preservar uma utilização mais justa do intervalo dinâmico a 4,50 bits efetivos/elemento.

---

## 3. Quantização Inteira Simétrica vs. Assimétrica (`INT8`, `INT4`)

A quantização inteira mapeia tensores reais $X \in \mathbb{R}$ em grades inteiras com ou sem sinal de $b$ bits $Q \in [q_{\min}, q_{\max}] \cap \mathbb{Z}$.

### 3.1 Quantização Simétrica

A quantização simétrica ancora o zero real $0.0$ estritamente ao zero inteiro ($z = 0$), mapeando um intervalo real simétrico $[-\alpha, +\alpha]$ em torno de zero.

* **Intervalo da Grade:**
  * Intervalo completo em complemento de dois: $[-2^{b-1}, 2^{b-1}-1]$ (ex.: `INT8`: $[-128, 127]$, `INT4`: $[-8, 7]$).
  * **Intervalo simétrico recortado (*clipped*)** (padrão no `TensorRT`, `SmoothQuant` e *kernels* `IMMA` / `DP4A` da NVIDIA): $[-(2^{b-1}-1), 2^{b-1}-1]$ (ex.: `INT8`: $[-127, 127]$, `INT4`: $[-7, 7]$), garantindo limiares de saturação positivos e negativos idênticos e evitando *overflow* assimétrico na negação (`-(-128)` estoura `int8`).
* **Cálculo da Escala:**
  $$\alpha = \max(|X|), \qquad s = \frac{\alpha}{2^{b-1} - 1}$$
* **Equações de Quantização e Dequantização:**
  $$q = \text{clamp}\!\left(\left\lfloor \frac{x}{s} \right\rceil, \, q_{\min}, \, q_{\max}\right), \qquad \hat{x} = s \cdot q$$
  onde $\lfloor \cdot \rceil$ denota arredondamento para o par mais próximo (*round-to-nearest-even*).

### 3.2 Quantização Assimétrica (Afim)

Quando as distribuições são fortemente enviesadas (por exemplo, ativações pós-ReLU em $[0, \alpha]$, ou pequenos grupos de pesos $g=32$ cujos mínimo/máximo não estão centrados em zero), a quantização simétrica desperdiça até **50% dos códigos inteiros**. A quantização assimétrica introduz um ***zero-point*** inteiro $z$:

* **Intervalo da Grade:**
  * Sem sinal: $[0, 2^b - 1]$ (`UINT8`: $[0, 255]$, `UINT4`: $[0, 15]$, amplamente usado nos *kernels* `W4A16` de `AWQ` e `GPTQ`).
  * Com sinal: $[-2^{b-1}, 2^{b-1}-1]$.
* **Equações de Escala e *Zero-Point*:**
  $$s = \frac{x_{\max} - x_{\min}}{q_{\max} - q_{\min}}, \qquad z = \text{clamp}\!\left(\left\lfloor q_{\min} - \frac{x_{\min}}{s} \right\rceil, \, q_{\min}, \, q_{\max}\right)$$
  (Na prática, $x_{\min}$ é limitado a $\le 0$ e $x_{\max} \ge 0$ para que o `0.0` exato seja sempre representável sem desvio de viés.)
* **Equações de Quantização e Dequantização:**
  $$q = \text{clamp}\!\left(\left\lfloor \frac{x}{s} \right\rceil + z, \, q_{\min}, \, q_{\max}\right), \qquad \hat{x} = s \cdot (q - z)$$

### 3.3 Por que Simétrica vs. Assimétrica Importa nos *Loops* Internos da *GEMM*

Considere uma multiplicação matricial $Y_{mn} = \sum_{k=1}^{K} \hat{X}_{mk} \hat{W}_{kn}$ usando inteiros quantizados:

$$\hat{Y}_{mn} = \sum_{k=1}^{K} s_x (Q_{x, mk} - z_x) \cdot s_w (Q_{w, kn} - z_w)$$

Expandir o produto gera **quatro termos**:

$$\hat{Y}_{mn} = s_x s_w \left( \underbrace{\sum_{k=1}^{K} Q_{x, mk} Q_{w, kn}}_{\text{GEMM Hardware INT8/INT4}} - \underbrace{z_w \sum_{k=1}^{K} Q_{x, mk}}_{\text{Soma de linhas de } X} - \underbrace{z_x \sum_{k=1}^{K} Q_{w, kn}}_{\text{Soma offline de col. de } W} + \underbrace{K \cdot z_x z_w}_{\text{Constante}} \right)$$

* **Se tanto pesos quanto ativações forem simétricos ($z_x = 0, z_w = 0$):** Todos os três termos de correção desaparecem! O hardware executa uma *MMA* inteira pura no *Tensor Core* e multiplica o acumulador `INT32` uma vez por $s_x s_w$ no epílogo.
* **Se pesos forem assimétricos ($z_w \neq 0$) em `W4A16`:** Como os pesos são dequantizados para `FP16` em registradores antes do `HMMA`, o *kernel* computa $\hat{w} = s_w \cdot q_w - (s_w z_w)$ usando uma única instrução `FMA` (`fma.rn.f16`) — ou ainda mais barato, incorpora $-s_w z_w$ no viés do `FMA` durante o desempacotamento de bits. Assim, `UINT4` assimétrico é quase **gratuito** para inferência *weight-only* `W4A16` enquanto oferece melhor precisão que `INT4` simétrico (16 níveis úteis vs. 15).

---

## 4. Granularidades de Escala

A granularidade na qual fatores de escala ($s$, e opcionalmente $z$) são compartilhados ao longo de um tensor de pesos $W \in \mathbb{R}^{K \times N}$ ou tensor de ativação $X \in \mathbb{R}^{M \times K}$ troca diretamente **memória de metadados + *overhead* de sincronização no *loop* interno** contra **erro de quantização**.

### 4.1 Escalonamento *Per-Tensor*

Um único escalar $s_W \in \mathbb{R}$ cobre toda a matriz $K \times N$.
* ***Overhead* de metadados:** $\approx 0$ *bytes* (32 bits no total).
* **Modo de falha:** Em LLMs, canais de saída $n \in [0, N)$ e canais de entrada $k \in [0, K)$ frequentemente abrangem faixas de magnitude $10\times\text{--}100\times$ diferentes. Um único canal grande de peso ou ativação força $s$ para cima para todos os milhões de outros parâmetros, colapsando canais pequenos para `0`.

### 4.2 Escalonamento *Per-Channel* (Pesos) e *Per-Token* (Ativações)

Como a multiplicação matricial reduz ao longo de $K$ ($Y_{mn} = \sum_{k=1}^{K} X_{mk} W_{kn}$), qualquer fator de escala que dependa **apenas dos índices que não são de redução** ($m$ para ativações $X$, $n$ para pesos $W$) pode ser fatorado completamente **para fora** do produto escalar na dimensão $K$ — análogo a computar `(Q_X @ Q_W)` primeiro no PyTorch e aplicar `s_X[:, None] * acc * s_W[None, :]` depois:

$$Y_{mn} = \sum_{k=1}^{K} \left(s_{X}[m] \, Q_{X}[m, k]\right) \left(Q_{W}[k, n] \, s_{W}[n]\right) = s_{X}[m] \, s_{W}[n] \sum_{k=1}^{K} Q_{X}[m, k] \, Q_{W}[k, n]$$

* **Pesos *per-channel*:** Uma escala por coluna de saída $n$ ($s_W \in \mathbb{R}^N$). *Overhead* desprezível: para `K=4096, N=4096`, $4096 \times 2\text{ bytes} = 8\text{ KB}$ vs. $8\text{ MB}$ (`INT4`) ou $16\text{ MB}$ (`INT8`), ou seja, **< 0,1% de *overhead***.
* **Ativações *per-token*:** Uma escala dinâmica por linha de *token* $m$ ($s_X \in \mathbb{R}^M$), computada *on-the-fly* durante o `RMSNorm`/`LayerNorm` precedente ou epílogo da ativação.
* **Limitação:** Ainda vulnerável se *outliers* ocorrerem ao longo da **dimensão de redução $K$** (que é exatamente onde residem os *activation outliers* emergentes!). Como $K$ é somado dentro do *loop* de multiplicação matricial do hardware, uma escala $s_X[k]$ indexada por $k$ não pode ser fatorada para fora do `matmul`.

### 4.3 Escalonamento *Group-Wise* (*Block-Wise* / *Sub-Channel*)

Para isolar variância ao longo da dimensão de redução $K$, cada coluna de $W$ é fatiada em grupos contíguos de tamanho $g$ (tipicamente $g = 128$, $g = 64$ ou $g = 32$):

$$Y_{mn} = \sum_{b=0}^{K/g - 1} s_{W}[b, n] \left( \sum_{i=0}^{g-1} X[m, bg + i] \cdot \left(Q_{W}[bg + i, n] - z_{W}[b, n]\right) \right)$$

Observe a consequência arquitetural: **você não pode mais puxar $s_W[b, n]$ para fora de todo o *loop* em $K$!**
* Em **`W4A16`**, a GPU dequantiza cada grupo de $g$ pesos em registradores usando $s_W[b, n]$ *antes* de alimentar a *MMA* do *Tensor Core* `FP16`.
* Em **`W8A8` / `FP8`**, *Tensor Cores* *Hopper* `wgmma` padrão exigem ou uma única escala *per-tensor*/*per-channel* fora do *loop* interno, OU promoção em software para *CUDA-Cores* a cada $g = 128$ passos (como usado na *GEMM* `FP8` *blockwise* `1x128` do DeepSeek-V3), OU *microscaling* nativo em hardware da *Blackwell* (`MXFP8`/`MXFP4` em $g = 32$).

#### Comparação Exata de Pegada de Memória (Pesos Lineares do Llama-3-70B)

Para $70 \times 10^9$ parâmetros (ignorando *embeddings*/*norms* para clareza) com escalas `FP16` (16 bits) e *zero-points* assimétricos `UINT4` (4 bits):

| Esquema de Quantização | Bits Úteis/Param | *Overhead* de Escala ($s$) | *Overhead* de *Zero-Point* ($z$) | Total de Bits/Param | *VRAM* Total de Pesos |
| :--- | :---: | :---: | :---: | :---: | :---: |
| ***Baseline* `FP16 / BF16`** | $16.0$ | $0$ | $0$ | **$16.000$** | **$140.0\text{ GB}$** |
| **`INT8` *Per-Channel*** | $8.0$ | $\sim 0.002$ | $0$ | **$8.002$** | **$70.0\text{ GB}$** |
| **`MXFP8` ($k=32$, `E8M0`)** | $8.0$ | $8/32 = 0.25$ | $0$ | **$8.250$** | **$72.2\text{ GB}$** |
| **`INT4` Sim (`g=128`, escala `FP16`)** | $4.0$ | $16/128 = 0.125$ | $0$ | **$4.125$** | **$36.1\text{ GB}$** |
| **`UINT4` Assim (`g=128`, `FP16` $s$, `UINT4` $z$)** | $4.0$ | $16/128 = 0.125$ | $4/128 = 0.03125$ | **$4.156$** | **$36.4\text{ GB}$** |
| **`MXFP4` ($k=32$, `E8M0`)** | $4.0$ | $8/32 = 0.25$ | $0$ | **$4.250$** | **$37.2\text{ GB}$** |
| **`INT4` Sim (`g=32`, escala `FP16`)** | $4.0$ | $16/32 = 0.50$ | $0$ | **$4.500$** | **$39.4\text{ GB}$** |
| **`NF4` (`g=64` + *QLoRA Double Quant*)** | $4.0$ | $8/64 + 32/(64 \cdot 256) \approx 0.127$ | $0$ | **$4.127$** | **$36.1\text{ GB}$** |

*(A Double Quantization do QLoRA quantiza as próprias escalas de grupo de 32 bits em `FP8` sobre grupos de 256 escalas, cortando o overhead de escala de `g=64` de `0.50` bits/param para `0.127` bits/param.)*

---

## 5. *Layouts* de Bits, Hierarquias de Escala e Fluxos de Escalonamento em Hardware vs. Software

### 5.1 *Layouts* de Bits e Hierarquias de Escala

```mermaid
flowchart TD
    subgraph BitLayouts["Codificações em Nível de Bit"]
        FP8_43["FP8 E4M3: 1 Sinal | 4 Exp (Bias 7) | 3 Mant (Max 448, Sem Inf)"]
        FP8_52["FP8 E5M2: 1 Sinal | 5 Exp (Bias 15) | 2 Mant (Max 57344, IEEE Inf/NaN)"]
        FP4_21["FP4 E2M1: 1 Sinal | 2 Exp (Bias 1) | 1 Mant (Max 6.0, 16 Níveis)"]
        NF4_QT["NF4: Índice 4-bit em LUT de Quantis Normal(0,1) (16 Níveis Não Uniformes)"]
        E8M0_SC["Escala MX E8M0: 0 Sinal | 8 Exp (Bias 127) | 0 Mant (Shift Puro 2^e)"]
    end

    subgraph Hierarchy["Hierarquia de Granularidade de Escala (Grossa para Fina)"]
        PT["Per-Tensor: 1 Escala por W(K,N) - Menor Metadado, Falha em Outliers"]
        PC["Per-Channel / Per-Token: s_X(M) * s_W(N) Fatorado Fora do Loop-K"]
        GW128["Group-Wise (g=128): K/128 Escalas por Canal - Dequant em Registrador via Software"]
        GW32["Block-Wise / MX (k=32): 1 Escala E8M0 por 32 Elementos - Hardware Blackwell"]
    end

    PT --> PC
    PC --> GW128
    GW128 --> GW32
    FP4_21 --> GW32
    NF4_QT --> GW128
    E8M0_SC --> GW32
    FP8_43 --> PC
    FP8_52 --> PT
```

### 5.2 Dequantização em Software *Group-Wise* (`W4A16`) vs. *Microscaling* em Hardware `MXFP4`

```mermaid
sequenceDiagram
    autonumber
    participant HBM as "Memória HBM da GPU"
    participant SMEM as "Shared Memory On-Chip"
    participant REG as "CUDA Core / Registradores"
    participant TC as "Unidade Tensor Core"

    Note over HBM,TC: Caminho A - W4A16 Group-Wise (ex.: INT4 g=128 + Escalas FP16 em Hopper/Ampere)
    HBM->>SMEM: Carregamento assíncrono de pesos INT4 empacotados e escalas de grupo FP16
    SMEM->>REG: Carrega uint32 (8x INT4) e escala FP16 s_w, zero-point z_w
    REG->>REG: Bit-shift/máscara e magic-bias LOP3 convertem INT4 para FP16
    REG->>REG: Dequantização FMA w_fp16 = s_w * (q - z_w) em registradores
    REG->>TC: Alimenta fragmentos de peso FP16 desempacotados + ativações FP16 para HMMA
    TC-->>REG: Acumula em registradores de saída FP32/FP16

    Note over HBM,TC: Caminho B - MXFP4 Nativo (FP4 E2M1 k=32 + Escala E8M0 na Blackwell)
    HBM->>SMEM: Carregamento assíncrono TMA de FP4 empacotado (k=32) + escala de bloco E8M0 (8 bits)
    SMEM->>TC: Transmite tiles de peso/ativação FP4 + metadados de escala E8M0 diretamente
    TC->>TC: Computa produto escalar FP4 de 32 elem nativamente dentro do Tensor Core
    TC->>TC: Soma expoentes E8M0 (e_A + e_W - 254) para escalar soma do bloco
    TC-->>REG: Acumula resultado escalado em bloco diretamente em registradores FP32
```

---

[← Índice do Estágio 6](./README.md) · **Próximo:** [02 — *Outliers* e Calibração →](./02-outliers-and-calibration.md)
