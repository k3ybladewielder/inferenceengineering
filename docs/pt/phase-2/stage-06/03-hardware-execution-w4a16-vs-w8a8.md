# 03 — Execução em Hardware: `W4A16` vs. `W8A8`

[← 02 — *Outliers* e Calibração](./02-outliers-and-calibration.md) · [Índice do Estágio 6](./README.md) · **Próximo:** [04 — Esparsidade e *Pruning* →](./04-sparsity-and-pruning.md)

---

Escolher entre quantização de 4 bits e 8 bits não é apenas um *trade-off* de acurácia — depende de a GPU estar gargalada por mover pesos do modelo da memória ou por fazer matemática. Este documento deriva o limiar exato de *batch size* em que a matemática nativa de 8 bits ultrapassa a compressão de pesos de 4 bits e explica como *kernels* especializados de GPU executam ambos próximos aos limites do hardware.

## Conceitos e Terminologia

Todos os termos técnicos, formatos numéricos, métricas *Roofline* e mecanismos de *kernel* de GPU usados neste documento são definidos abaixo em ordem de dependência:

1. **Regimes de Inferência e Sistemas de *Serving*:**
   * ***Prefill*, *Decode* e *Continuous Batching*:** *Prefill* processa todos os *tokens* do *prompt* em paralelo; *decode* gera um *token* de saída por passo por usuário ativo. *Continuous batching* empacota *tokens* de múltiplas requisições concorrentes em um único *batch* de multiplicação matricial de tamanho $B$.
   * **`vLLM`, `SGLang`, `TensorRT-LLM`, `DeepSeek-V3` e `MoE`:** *Serving engines* de LLM amplamente usados (`vLLM`, `SGLang`, `TensorRT-LLM`), e `DeepSeek-V3`, um modelo *Mixture-of-Experts* (`MoE`) de fronteira que roteia *tokens* para sub-redes especializadas.
   * ***GEMM*, Dimensão de Redução ($K$) e Epílogo:** *General Matrix Multiply* ($Y = XW$ para $X \in \mathbb{R}^{B \times K}, W \in \mathbb{R}^{K \times N}$) somando ao longo da dimensão interna $K$. O epílogo é o passo final após o término do *loop* em $K$, onde escalas são aplicadas e saídas são gravadas.

2. **Esquemas de Precisão e Operações de Quantização:**
   * **`FP32`, `FP16`, `BF16`, `FP8` (`E4M3`), `INT8`, `INT4`, `UINT4`, `FP4`, `MXFP8` e `MXFP4`:** Formatos numéricos em ponto flutuante e inteiros de 32, 16, 8 e 4 bits (`MXFP8`/`MXFP4` usam escalas de bloco em hardware de 32 elementos).
   * **`W4A16` vs. `W8A8`:** Esquemas de largura em bits de peso/ativação (`W4A16` = pesos de 4 bits, ativações de 16 bits; `W8A8` = pesos de 8 bits, ativações de 8 bits).
   * **Tamanho de Grupo ($g=128$), Escala ($s_X, s_W$), *Zero-Point* ($z_w$), `RMSNorm` e `SwiGLU`:** Escalonamento *group-wise* compartilha uma escala/*zero-point* a cada $g$ pesos ao longo de $K$; `RMSNorm` (normalização) e `SwiGLU` (ativação *MLP* com *gating*) são camadas *Transformer* imediatamente anteriores às projeções lineares.
   * **Dequantização vs. Quantização *Online* de Ativações (Estática vs. Dinâmica):** Dequantização desempacota pesos de 4 bits para `FP16`/`BF16` antes da matemática; quantização *online* de ativações converte ativações $X$ para 8 bits em tempo de execução usando uma escala fixa pré-calibrada (`static per-tensor`) ou uma escala computada por linha de *token* *on-the-fly* (`dynamic per-token`).

3. **Arquitetura da GPU e Modelo de Desempenho *Roofline*:**
   * **Largura de Banda da *HBM* ($BW$), *L2 Cache*, *Shared Memory* (`SMEM`) e Registradores:** A hierarquia de memória da GPU da memória principal fora do *chip* (*HBM*/*HBM3*) para a *L2 cache* *on-chip*, `SMEM` por bloco e registradores por *thread*.
   * ***FLOPs*, *TFLOPS*, *TOPS* e Computação de Pico ($P_{16}, P_8$):** Operações em ponto flutuante (*FLOPs*), trilhões de *FLOPs*/seg (*TFLOPS*) e trilhões de operações inteiras/seg (*TOPS*). $P_{16}$ e $P_8$ denotam o *throughput* de pico dos *Tensor Cores* de 16 bits e 8 bits.
   * ***Arithmetic Intensity* ($I$), *Ridge Point* ($I_{\text{ridge}}$) e Modelo *Roofline*:** *Arithmetic intensity* é *FLOPs* por *byte* movido da *HBM*. O *Ridge Point* ($P/BW$) separa a execução *memory-bound* da execução *compute-bound*; o modelo *Roofline* limita o tempo de *kernel* por $\max(\text{Tempo de Memória}, \text{Tempo de Computação})$.
   * ***Compute Knee* ($B_{\text{knee}}$) e *Crossover Batch Size* ($B^*$):** $B_{\text{knee}}$ é o *batch size* no qual um *kernel* atinge seu teto de computação; $B^*$ é o *batch size* no qual `W8A8` se torna mais rápido que `W4A16`.
   * **NVIDIA A100, H100 (*Hopper*) e B200 (*Blackwell*):** Arquiteturas sucessivas de GPU de *data center* da NVIDIA.

4. **Mecânicas de *Kernel* de GPU e Instruções de Baixo Nível:**
   * ***SM*, *Threadblock*, *Warp*, *Lane* e *Occupancy*:** Um *Streaming Multiprocessor* (*SM*) é um agrupamento independente de computação da GPU (132 na H100); um *threadblock* roda em um *SM*; um *warp* são 32 *threads* (cada *thread* é uma "*lane*") executando em passo síncrono; *occupancy* mede quão bem *warps* ativos mantêm os *SMs* ocupados.
   * **`cublasGemmEx` e *Marlin Kernel*:** `cublasGemmEx` é a chamada padrão da biblioteca de multiplicação matricial da NVIDIA. *Marlin* é um *kernel* `W4A16` fusionado que dequantiza pesos `INT4` dentro de registradores sem escrever tensores `FP16` temporários na *HBM*.
   * **Fragmentos de *Tensor Core*, `HMMA` (`m16n8k16`), `IMMA` (`m16n8k32`) e `wgmma`:** Instruções de multiplicação matricial em hardware: `HMMA` (ponto flutuante de 16 bits), `IMMA` (inteiro de 8 bits) e `wgmma` (*MMA* assíncrona de *warp-group* da *Hopper* lendo operandos direto da `SMEM`).
   * **`LDG.E.128`, `ld.shared.v4.u32`, `shfl.sync` (`__shfl_xor_sync`) e *Bank Conflicts*:** Leituras de memória vetorizadas de 128 bits (`LDG`/`ld.shared`), *shuffles* de registradores intra-*warp* (`shfl.sync`) e *bank conflicts* na `SMEM` (colisões de acesso que serializam *threads*).
   * ***ALU*, `I2F.F16.S32`, `LOP3.B32` *Magic-Bias* (`0x6400`), `HSUB2`, `HFMA2`, `half2` e `ULP`:** Unidades lógico-aritméticas (*ALU*) de *CUDA-core*; `I2F` é a instrução lenta de inteiro para *float*. `LOP3.B32` é uma instrução lógica bit a bit de 3 entradas que empacota *nibbles* `INT4` em `FP16` (`1024.0 + q` via hex `0x6400`, onde *ULP* = `1.0`), seguida por subtração `FP16` empacotada de 2 vias (`HSUB2`) e *fused multiply-add* (`HFMA2`) em registradores `half2`.
   * **`cp.async` *Double-Buffering*, `TMA` e *Split-K*:** Cópias assíncronas de *HBM* para `SMEM` (`cp.async` e o motor de hardware `TMA` da *Hopper*) que sobrepõem movimentação de dados à matemática; *Split-K* particiona a dimensão $K$ entre múltiplos *threadblocks* para que *batches* pequenos saturem todos os *SMs*.
   * **Acumulação Interna `FP22`:** *Tensor Cores* `FP8` da *Hopper* truncam mantissas intermediárias de produto escalar para 14 bits (`FP22`) dentro de cada passo, exigindo promoção periódica para `FP32` em *CUDA-cores* em reduções longas.

---

## 1. Dois Regimes, Dois Paradigmas de Quantização

Um único esquema de quantização não pode otimizar simultaneamente o ***decode* de *batch* baixo** e o ***prefill* de *batch* alto**. Para entender o porquê, examine como uma projeção linear $Y = X W$ ($X \in \mathbb{R}^{B \times K}$, $W \in \mathbb{R}^{K \times N}$, onde $B$ é o total de *tokens* no *batch* da *GEMM* — sejam *tokens* de *prompt* no *prefill* ou requisições concorrentes no *decode* com *continuous batching*) é mapeada no silício da GPU:

* **`W4A16` (Quantização *Weight-Only*):** Pesos são armazenados na *HBM* como inteiros/*floats* de 4 bits (`INT4`/`UINT4`/`FP4`), transmitidos para registradores *on-chip*, desempacotados e dequantizados ***on-the-fly*** para `FP16`/`BF16` usando *CUDA cores*, e multiplicados por ativações `FP16`/`BF16` dentro de ***Tensor Cores* de 16 bits** (`HMMA`).
  * **Benefício:** Reduz pela metade o tráfego de pesos da *HBM* em relação a 8 bits (`~0.5` B/param vs. `1.0` B/param) e quadruplica a redução em relação a `FP16`.
  * **Teto:** O *throughput* de computação permanece limitado ao **pico dos *Tensor Cores* `FP16`** (mais ciclos de *ALU* de dequantização em registradores).
* **`W8A8` (Quantização *Weight-Activation* `FP8` / `INT8`):** Tanto pesos quanto ativações são armazenados/quantizados para 8 bits (`FP8 E4M3` ou `INT8`) e alimentados diretamente em ***Tensor Cores* nativos de 8 bits** (`IMMA` / `FP8 wgmma`), que entregam **2× o pico de *FLOP/s* matemáticos** dos *Tensor Cores* `FP16`.
  * **Benefício:** Dobra o teto de computação dos *Tensor Cores* (ideal para *prefill* *compute-bound* e *decode* em *batch* grande).
  * **Piso:** Lê **2× mais *bytes* de peso** da *HBM* do que `W4A16` (`1.0` B/param vs. `~0.516` B/param).

---

## 2. Derivação *Roofline*: *Crossover Batch Size* $B^*$

Vamos derivar a partir dos primeiros princípios o *batch size* exato de *tokens* $B^*$ em que `W8A8` ultrapassa `W4A16` em uma GPU moderna de *data center*.

### 2.1 Especificações de Hardware de Referência

| Arquitetura de GPU | Largura de Banda *HBM* ($BW$) | Pico *Tensor Core* `FP16` ($P_{16}$) | Pico *Tensor Core* `FP8 / INT8` ($P_8$) | *Ridge Point* `FP16` ($I_{\text{ridge}, 16} = P_{16}/BW$) | *Ridge Point* `FP8/INT8` ($I_{\text{ridge}, 8} = P_8/BW$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **NVIDIA A100-80GB SXM** | $2.039\text{ TB/s}$ | $312\text{ TFLOPS}$ | $624\text{ TOPS}$ (`INT8`) | **$153.0\text{ FLOP/B}$** | **$306.0\text{ OP/B}$** |
| **NVIDIA H100 SXM5** | $3.350\text{ TB/s}$ | $989\text{ TFLOPS}$ | $1{,}979\text{ TFLOPS}$ (`FP8/INT8`) | **$295.2\text{ FLOP/B}$** | **$590.7\text{ FLOP/B}$** |
| **NVIDIA B200 SXM** | $8.000\text{ TB/s}$ | $2{,}250\text{ TFLOPS}$ | $4{,}500\text{ TFLOPS}$ (`FP8/INT8`) | **$281.3\text{ FLOP/B}$** | **$562.5\text{ FLOP/B}$** |

*(Todos os números de Tensor Cores são picos densos não esparsos; $P_8 = 2 P_{16}$.)*

### 2.2 Equações de *Arithmetic Intensity* e Tempo de Execução

Para $Y = X W$ com $X \in \mathbb{R}^{B \times K}$ e $W \in \mathbb{R}^{K \times N}$ (correspondendo a `torch.matmul(X, W)` no PyTorch), calcular cada um dos $B \times N$ elementos de saída requer $K$ multiplicações e $K$ adições:

$$\text{Total FLOPs} = 2 B K N$$

Para entender se essa multiplicação matricial é limitada pela largura de banda da memória *HBM* ou pela velocidade matemática do *Tensor Core*, contamos os *bytes* exatos transferidos da *HBM* para cada precisão (assumindo tamanho de grupo $g=128$ com escalas `FP16` para `W4A16`, e saída `BF16` $Y$ para ambos):

* **`W4A16` ($g=128$, `INT4` simétrico):**
  $$\text{Bytes}_{\text{W4A16}} = \underbrace{2 B K}_{X\text{ (FP16)}} + \underbrace{\left(0.5 + \frac{2}{128}\right) K N}_{W\text{ (0.5156 B/param)}} + \underbrace{2 B N}_{Y\text{ (FP16)}}$$
* **`W8A8` (`FP8` / `INT8`, escalas *per-token*/*per-channel*):**
  $$\text{Bytes}_{\text{W8A8}} = \underbrace{1 B K}_{X\text{ (8-bit)}} + \underbrace{1.0 K N}_{W\text{ (8-bit)}} + \underbrace{2 B N}_{Y\text{ (FP16/BF16)}} + \underbrace{4(B + N)}_{\text{escalas (desprezível)}}$$

Sob o modelo *Roofline* padrão, a GPU sobrepõe transferências de memória e aritmética, de modo que a latência ideal do *kernel* $T(B)$ é limitada pelo gargalo que levar mais tempo — tempo de memória *HBM* ou tempo de computação do *Tensor Core* (onde o ***Ridge Point*** $I_{\text{ridge}} = P / BW$ é a razão exata de *FLOPs-per-byte* onde ambos os tempos são iguais):

$$T_{\text{W4A16}}(B) = \max\!\left( \frac{\text{Bytes}_{\text{W4A16}}}{BW}, \; \frac{2 B K N}{P_{16}} \right), \qquad T_{\text{W8A8}}(B) = \max\!\left( \frac{\text{Bytes}_{\text{W8A8}}}{BW}, \; \frac{2 B K N}{P_{8}} \right)$$

### 2.3 Derivando o Cruzamento Exato $B^*$

Primeiro, observe o regime assintótico onde $B \ll K, N$ (dimensões típicas de LLMs $K, N \in [4096, 28672]$, logo $2BK$ e $2BN$ são minúsculos comparados a $KN$ quando $B < 500$):

1. **Em $B = 1$ (*Decode* de Requisição Única):**
   Ambos os *kernels* são estritamente limitados por largura de banda de memória:
   $$\frac{T_{\text{W8A8}}(1)}{T_{\text{W4A16}}(1)} \approx \frac{1.0 \, K N}{0.5156 \, K N} \approx \mathbf{1.94\times}$$
   **`W4A16` é quase 2× mais rápido que `W8A8`!**

2. ***Compute Knee* para `W4A16` ($B_{\text{knee, W4A16}}$):**
   `W4A16` faz a transição de *memory-bound* para *compute-bound* (teto do *Tensor Core* `FP16`) quando:
   $$\frac{2 B K N}{P_{16}} = \frac{0.5156 \, K N}{BW} \implies B_{\text{knee, W4A16}} = 0.2578 \cdot \frac{P_{16}}{BW} = 0.2578 \cdot I_{\text{ridge}, 16}$$
   * Na **H100**: $B_{\text{knee, W4A16}} \approx 0.2578 \times 295.2 \approx \mathbf{76\text{ tokens}}$.
   * Na **A100**: $B_{\text{knee, W4A16}} \approx 0.2578 \times 153.0 \approx \mathbf{39\text{ tokens}}$.

3. ***Compute Knee* para `W8A8` ($B_{\text{knee, W8A8}}$):**
   `W8A8` permanece *memory-bound* muito mais tempo porque lê ~2× mais *bytes* de peso E tem pico de computação 2× maior $P_8 = 2 P_{16}$:
   $$\frac{2 B K N}{2 P_{16}} = \frac{1.0 \, K N}{BW} \implies B_{\text{knee, W8A8}} = \frac{P_{16}}{BW} = I_{\text{ridge}, 16}$$
   * Na **H100**: $B_{\text{knee, W8A8}} \approx \mathbf{295\text{ tokens}}$.
   * Na **A100**: $B_{\text{knee, W8A8}} \approx \mathbf{153\text{ tokens}}$.

4. **O *Crossover Batch Size* $B^*$:**
   Entre $B_{\text{knee, W4A16}}$ e $B_{\text{knee, W8A8}}$, a latência de `W4A16` cresce linearmente ($\frac{2BKN}{P_{16}}$) enquanto a latência de `W8A8` ainda está plana no teto da *HBM* ($\frac{1.0 KN}{BW}$). Igualá-las produz o cruzamento exato:
   $$\frac{2 B^* K N}{P_{16}} = \frac{1.0 \, K N}{BW} \implies \boxed{B^* = \frac{P_{16}}{2 \cdot BW} = \frac{1}{2} I_{\text{ridge}, 16}}$$

   Substituindo números concretos de hardware (e refinando com *bytes* de ativação $X, Y$ para $K = N = 8192$):
   * **Fórmula refinada incluindo tráfego de $X, Y$:**
     $$\frac{2 B^* K N}{P_{16}} = \frac{K N + B^*(K + 2N)}{BW} \implies B^* = \frac{K N}{\frac{2 K N}{I_{\text{ridge}, 16}} - (K + 2N)}$$
   * **Na NVIDIA H100 SXM5 ($I_{\text{ridge}, 16} = 295.2$):**
     * Assintótico idealizado: $B^* \approx \frac{295.2}{2} \approx \mathbf{148\text{ tokens}}$.
     * Refinado ($K=N=8192$): $B^* \approx \mathbf{158\text{ tokens}}$.
     * Contabilizando o *overhead* de dequantização em registradores do `W4A16` (~10%–20% menor utilização alcançada de `HMMA` em $B$ médio) e o *overhead* de quantização dinâmica `FP8`: **o cruzamento empírico na H100 tipicamente cai em torno de $B^* \in [96, 160]$ *tokens***.
   * **Na NVIDIA A100-80GB ($I_{\text{ridge}, 16} = 153.0$):**
     * Assintótico idealizado: $B^* \approx \frac{153.0}{2} \approx \mathbf{76\text{ tokens}}$.

5. **Além de $B_{\text{knee, W8A8}}$ (*Prefill* e *Batches* Grandes, ex.: $B = 2048$):**
   Ambos os *kernels* são estritamente *compute-bound*:
   $$\frac{T_{\text{W4A16}}(B)}{T_{\text{W8A8}}(B)} = \frac{P_8}{P_{16}} = \mathbf{2.0\times}$$
   **`W8A8` é 2× mais rápido que `W4A16`!**

### 2.4 Comparação de Latência *Roofline* (`H100 SXM5`, $K=N=8192$)

```mermaid
xychart-beta
    title "Tempo de Execução na H100 vs Batch Size B (W4A16 vs W8A8, Menor é Melhor)"
    x-axis "Tokens no Batch B" ["1", "32", "76", "148", "295", "512", "1024"]
    y-axis "Tempo Relativo (Normalizado para B=1 W8A8 = 1.0)" 0 --> 4.0
    line [0.52, 0.52, 0.52, 1.00, 2.00, 3.47, 6.94]
    line [1.00, 1.00, 1.00, 1.00, 1.00, 1.74, 3.47]
```

*(Série 1 (subindo mais cedo): `W4A16 (Marlin)` atinge o teto de computação `FP16` em $B \approx 76$. Série 2 (plana por mais tempo): `W8A8 (FP8)` permanece memory-bound até $B \approx 295$. As curvas se cruzam em $B^* \approx 148$; além de $B = 295$, `W8A8` mantém uma vantagem permanente de 2.0× em velocidade.)*

---

## 3. Por Dentro da Dequantização em Registradores `W4A16`: O *Kernel* *Marlin*

Uma implementação ingênua em PyTorch de `W4A16` (`w_fp16 = dequantize(w_int4); y = x @ w_fp16`) desempacota pesos `INT4` em um tensor `FP16` temporário na *HBM* e então invoca `cublasGemmEx`. Isso é catastrófico para o desempenho: escrever $2KN$ *bytes* de pesos desempacotados na *HBM* e imediatamente ler $2KN$ *bytes* de volta **aumenta** o tráfego total da *HBM* para $4.5\text{ B/param}$ — mais do que o dobro do tráfego do `FP16` nativo!

*Engines* de produção `W4A16` (`vLLM`, `SGLang`, `TensorRT-LLM`) eliminam essa ida e volta à *HBM* usando ***kernels* fusionados de dequantização em registradores**, exemplificados pelo ***Marlin*** (Frantar et al., 2024), que desempacota pesos diretamente dentro dos registradores *on-chip* da GPU e alcança quase os ideais ~3,8×–3,9× de aceleração sobre `FP16` em *batches* pequenos.

### 3.1 Quatro Pilares Arquiteturais do *Marlin*

#### 1. Reempacotamento *Offline* de Pesos no *Layout* de Fragmento do *Tensor Core*
Pesos `INT4` *row-major* padrão forçam *threads* em um *warp* a desempacotar *nibbles* com *stride* e embaralhar valores entre *lanes* via *shared memory* antes de emitir `mma.sync.aligned.m16n8k16.row.col.f16`.
* **Solução do *Marlin*:** *Offline* no momento do carregamento do modelo, o *Marlin* permuta e intercala cada *tile* de peso `16 × 64` na **ordem exata de propriedade de registrador-*lane*** exigida pela instrução `HMMA` `m16n8k16` da NVIDIA!
* Quando uma *thread* executa uma leitura global/compartilhada vetorizada de `128-bit` (`LDG.E.128` / `ld.shared.v4.u32`), os 32 pesos `INT4` que ela recebe *já estão posicionados* para seus próprios registradores de operando da matriz `B` do `HMMA` — **zero *shuffles* intra-*warp* (`shfl.sync`) e zero *bank conflicts* na *shared memory***.

#### 2. Desempacotamento Bit a Bit em Registradores Sem `i2f` (Truque *Magic-Bias* `LOP3`)
Converter um valor `INT4` $q \in [0, 15]$ para `FP16` usando instruções de hardware padrão de inteiro para *float* (`I2F.F16.S32`) trava no *pipeline* limitado de conversão da GPU. Em vez disso, *kernels* rápidos `W4A16` (originários de Kim et al. / FasterTransformer / Marlin) exploram a **representação de bits *IEEE-754* `FP16`**:

Lembre-se de que `FP16` tem 1 bit de sinal, 5 bits de expoente (viés = 15) e 10 bits de mantissa. O número `1024.0` em `FP16` tem expoente $15 + 10 = 25$ (`11001_2`) e mantissa zero: hex **`0x6400`**. Seu *ULP* (valor do bit menos significativo da mantissa) é exatamente **$2^{10 - 10} = 1.0$**!

Portanto, colocar qualquer inteiro de 4 bits $q \in [0, 15]$ diretamente nos 4 bits mais baixos de `0x6400` produz o valor `FP16` exato $1024.0 + q$:
1. Extrai 2 pesos `UINT4` empacotados em um `uint32` para duas *lanes* de 16 bits de um registrador `half2` usando **`LOP3.B32`** (única instrução *LUT* bit a bit de 3 entradas combinando máscara + `OR` com constante mágica `0x64006400`):
   ```text
   // Entrada reg_u32 contém 8 pesos empacotados de 4 bits: [w7 w6 w5 w4 w3 w2 w1 w0]
   // Usar LOP3 (a & 0x000F000F) | 0x64006400 produz dois valores FP16: [1024 + w4, 1024 + w0]
   ```
2. Subtrai `1024.0` (ou `1024.0 + z_w` para fundir a remoção do *zero-point* assimétrico de graça!) via **`HSUB2`** (`sub.f16x2`), ou funde diretamente escala e *zero-point* em um único **`HFMA2`**:
   $$\hat{w} = s_w \cdot (1024 + q) - s_w \cdot (1024 + z_w)$$
3. Desempacota todos os 8 pesos `INT4` por `uint32` em 4 registradores `half2` (`8 × FP16`) em **~6–8 instruções rápidas de *ALU*/*FMA*** — e crucialmente, executa essas instruções `LOP3`/`HFMA2` nos *CUDA-cores* **concorrentemente** enquanto o *pipeline* do *Tensor Core* executa o *tile* `HMMA` anterior!

#### 3. *Double-Buffering* Assíncrono `cp.async` e *Prefetch* de Escala de Grupo
Usando cópias assíncronas *global-to-shared* da *Ampere*/*Hopper* (`cp.async.ca.shared.global`), o *Marlin* mantém um *buffer* circular multi-estágio na *Shared Memory* (`SMEM`), sobrepondo transmissão de pesos da *HBM* do *tile* $t+2$, desempacotamento `SMEM` $\to$ registradores do *tile* $t+1$ e matemática de *Tensor Core* `HMMA` do *tile* $t$.

#### 4. Redução Global *Split-K* para *Decode* em *Batch* Baixo
Em $B = 1 \dots 16$, uma *GEMM* `4096 × 4096` tem apenas $4096 / 64 = 64$ *tiles* de saída em $N$ — *threadblocks* insuficientes para saturar todos os `132` *SMs* de uma H100! O *Marlin* particiona a dimensão de redução $K$ entre múltiplos *threadblocks* (***Split-K***), permitindo que todos os 132 *SMs* transmitam fatias $K$ distintas da matriz de pesos concorrentemente e executem uma redução paralela determinística em *L2*/*SMEM* no epílogo.

---

## 4. Execução Nativa em *Tensor Cores* `W8A8` (`FP8` / `INT8`)

Quando o *batch size* $B > B^*$, o `W8A8` nativo elimina completamente a dequantização em registradores e desbloqueia **2× de *throughput* matemático nos *Tensor Cores***.

### 4.1 Fusão da Quantização de Ativações

Diferente dos pesos (quantizados *offline*), ativações $X$ precisam ser quantizadas para `FP8`/`INT8` ***online*** antes de entrar na *GEMM*:
* **Estática *per-tensor* (`FP8`/`INT8`):** Usa uma escala fixa $s_X$ calibrada *offline*; o epílogo precedente do `RMSNorm`/`SwiGLU` simplesmente multiplica por $1/s_X$ e emite `FP8`/`INT8` diretamente para a *HBM*. Zero lançamentos extras de *kernel*, zero sincronização de redução, erro de quantização ligeiramente maior em *outliers*.
* **Dinâmica *per-token* (`FP8`/`INT8`):** Um *kernel* fusionado de `RMSNorm`/`SwiGLU` calcula $\max_k |x_{m, k}|$ ao longo da linha oculta em registradores/*warp-shuffle* (`__shfl_xor_sync`), deriva $s_X[m] = \max_k |x_{m,k}| / M_{\text{fmt}}$, quantiza a linha e escreve tanto o tensor de ativação de 8 bits quanto o vetor de escalas `FP32` $s_X \in \mathbb{R}^M$ em uma **única passada pela *HBM***.

### 4.2 Nuances de Instruções de *Tensor Core* e Precisão de Acumulador

#### `INT8` (`IMMA` / `mma.sync.aligned.m16n8k32.s32.s8.s8.s32`)
* Multiplica `INT8 × INT8` nativamente e acumula somas exatas em registradores **`INT32`** (zero erro de arredondamento durante a redução em $K$!).
* No epílogo (após o *loop* completo em $K$ terminar), converte `INT32` $\to$ `FP32` e multiplica pela escala de produto externo $s_X[m] \cdot s_W[n]$, convertendo para `BF16`/`FP16`.

#### `FP8` (*Hopper* `wgmma.mma_async.m64nNk32.f32.e4m3.e4m3` + *TMA*)
* O ***Tensor Memory Accelerator* (*TMA*)** da *Hopper* copia *tiles* `FP8` de 8 bits da *HBM* diretamente para a *Shared Memory* de forma assíncrona sem gastar largura de banda de registradores.
* A *Warp-group MMA* (`wgmma`) lê operandos direto da `SMEM` (poupando pressão no arquivo de registradores!) e multiplica `E4M3 × E4M3` a **1979 *TFLOPS*** na H100.
* **Detalhe Importante do Silício *Hopper* (acumulação interna `FP22`):** Embora o registrador arquitetural de saída da `FP8 wgmma` da *Hopper* seja `FP32`, os acumuladores internos de produto escalar dos *Tensor Cores* `FP8` da *Hopper* da NVIDIA na verdade truncam mantissas intermediárias para **14 bits (`FP22`: 1 sinal, 8 exp, 13+1 bits de mantissa)** dentro de cada passo *MMA* de 32 elementos. Para `FP8` padrão *per-tensor*/*per-channel*, isso é benigno; contudo, para reduções longas sensíveis ou camadas *MoE* (ex.: DeepSeek-V3), os *kernels* promovem periodicamente acumuladores parciais `FP8` para **registradores `FP32` em *CUDA-cores*** a cada $K_{\text{block}} = 128$ elementos para realizar acumulação exata de escala de bloco em `FP32`. (*Tensor Cores* de 5ª Geração da *Blackwell* corrigem isso com acumulação `FP32` de precisão total e *microscaling* nativo de bloco `MXFP8`/`MXFP4`.)

---

## 5. Fluxogramas de Execução e Linhas do Tempo de *Kernels*

### 5.1 Dequantização em Registradores `W4A16` vs. *MMA* Nativo em *Tensor Cores* `W8A8`

```mermaid
flowchart LR
    subgraph W4A16["Caminho W4A16 (Ótimo para Decode, B < B*)"]
        H1["HBM: Pesos INT4 Empacotados (0.5B/param) + Escalas FP16 + X FP16"] --> S1["SMEM: Buffer de Tile cp.async"]
        S1 --> R1["Registradores CUDA Core: Máscara LOP3 + Magic Bias 0x6400 + HFMA2"]
        R1 --> T1["Tensor Core FP16 (HMMA): Pico 989 TFLOPS na H100"]
        T1 --> O1["HBM: Saída FP16/BF16 Y"]
    end

    subgraph W8A8["Caminho W8A8 / FP8 (Ótimo para Prefill & Batch Grande, B > B*)"]
        H2["HBM: Pesos FP8/INT8 (1.0B/param) + X Quantizado + Escalas"] --> S2["SMEM: Buffer de Tile TMA / cp.async"]
        S2 --> T2["Tensor Core Nativo 8-bit (wgmma/IMMA): Pico 1979 TFLOPS na H100"]
        T2 --> E2["Epílogo: Escala Acc FP32/INT32 por s_X[m] * s_W[n]"]
        E2 --> O2["HBM: Saída FP16/BF16 Y"]
    end
```

### 5.2 Linha do Tempo de *Pipeline* no Silício: *Marlin* `W4A16` vs. *Hopper* `FP8 W8A8`

```mermaid
sequenceDiagram
    autonumber
    participant HBM as "GPU HBM3 (3.35 TB/s)"
    participant SMEM as "Shared Memory (SMEM)"
    participant CUDA as "CUDA Core ALU / Registradores"
    participant TC as "Pipeline Tensor Core"

    Note over HBM,TC: Marlin W4A16 (Transmite 0.52 B/param -> Dequant -> HMMA)
    HBM->>SMEM: cp.async.128 carrega UINT32 reempacotado (8x INT4) + tile de escala FP16 k+1
    SMEM->>CUDA: Carrega UINT32 reempacotado direto no layout do operando B da MMA
    CUDA->>CUDA: Magic bias LOP3 0x6400 + HSUB2/HFMA2 desempacota 8x INT4 em 4x half2
    CUDA->>TC: Emite HMMA (m16n8k16) sobrepondo com ALU de dequant do próximo tile
    TC-->>CUDA: Acumula em registradores FP32 (redução Split-K no epílogo)

    Note over HBM,TC: Hopper FP8 W8A8 (Transmite 1.0 B/param -> wgmma Direta)
    HBM->>SMEM: TMA async bulk load de pesos FP8 (W) e ativações FP8 (X)
    SMEM->>TC: wgmma.mma_async lê tiles FP8 direto da SMEM (2x FLOP/s)
    TC-->>CUDA: Retorna tile acumulador FP32 após loop completo em K
    CUDA->>CUDA: Epílogo multiplica por s_X[m] * s_W[n] e converte para BF16
```

---

[← 02 — *Outliers* e Calibração](./02-outliers-and-calibration.md) · [Índice do Estágio 6](./README.md) · **Próximo:** [04 — Esparsidade e *Pruning* →](./04-sparsity-and-pruning.md)
