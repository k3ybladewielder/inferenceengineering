# 03 — Unidades de Computação: *CUDA Cores* vs. *Tensor Cores*

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [02 — Hierarquia de Memória da GPU](./02-gpu-memory-hierarchy.md) | Próximo: [04 — Ocupação e Arquiteturas Modernas](./04-occupancy-and-modern-architectures.md)

---

Este documento contrasta os dois motores aritméticos dentro de cada GPU NVIDIA — os *CUDA Cores* escalares e os *Tensor Cores* orientados a matrizes — e explica os formatos numéricos de baixa precisão que impulsionam a inferência moderna de *LLMs*. Entender como essas unidades processam dados e acumulam somas parciais é fundamental para maximizar o *throughput* sem sacrificar a acurácia do modelo.

## Conceitos e Terminologia Central

Cada termo técnico, sigla, unidade de hardware e formato numérico usado neste guia é definido abaixo em ordem de dependência:

* **SM (*Streaming Multiprocessor*), *SM Sub-Partition*, *Warp* e *Warpgroup*:** Um **SM** é um complexo de processamento independente dentro de uma GPU (dividido em 4 *SM Sub-Partitions*). Um *Warp* são 32 *threads* executando juntas; um *Warpgroup* (introduzido na Hopper) são 4 *warps* consecutivos (**128 *threads***) atuando como uma única unidade coletiva através de todas as 4 sub-partições.
* ***Thread Block* (CTA) e *Register File* / *Shared Memory* (SMEM):** Um **CTA (*Cooperative Thread Array*)** é um *Thread Block* rodando em um SM. O *Register File* é o armazenamento por SM mais rápido para valores de 32 bits; *Shared Memory* (SMEM) é memória *scratchpad* rápida em SRAM *on-chip* compartilhada por *threads* em um CTA.
* **ALU e *CUDA Core*:** Uma **ALU (*Arithmetic Logic Unit*)** realiza matemática básica e lógica. *CUDA Cores* são os *pipelines* de ALU escalar do SM, executando uma instrução por *thread* por ciclo (por exemplo, `FFMA`, **FMA / *Fused Multiply-Add***, computando $d = a \times b + c$).
* **FLOP, FLOP/s, TFLOPS, PFLOPS e MAC:** Um **FLOP** é uma única operação de ponto flutuante (um FMA conta como 2 FLOPs: uma multiplicação + uma soma). **TFLOPS** = $10^{12}$ FLOP/s; **PFLOPS** = $10^{15}$ FLOP/s. Um **MAC (*Multiply-Accumulate*)** é um par multiplicação-soma (2 FLOPs).
* **TDP (*Thermal Design Power*):** O calor/potência máxima sustentada (em Watts) que um chip foi projetado para dissipar, o que limita as frequências de *boost clock* sustentadas sob carga pesada.
* ***Tensor Core*, MMA e GEMM:** *Tensor Cores* são motores de hardware dedicados à matemática matricial que executam **MMA (*Matrix Multiply-Accumulate*)** — computando $D_{M \times N} = A_{M \times K} \times B_{K \times N} + C_{M \times N}$ ($2MNK$ FLOPs) em uma macro-instrução. **GEMM** é multiplicação densa matriz-matriz.
* **Gargalo de Von Neumann / *Register-File* e *Systolic Array*:** O **Gargalo de Von Neumann / *Register-File*** ocorre quando *cores* escalares gastam mais largura de banda buscando/escrevendo operandos de registradores do que fazendo matemática. *Tensor Cores* usam **arranjos de produto escalar no estilo sistólico** que carregam *tiles* de matrizes uma vez e os transmitem pelos multiplicadores, transformando $O(MK + KN)$ bytes lidos em $O(MNK)$ MACs.
* **Esparsidade Estruturada 2:4 (*2:4 Structured Sparsity*):** Um modo de aceleração em hardware onde pelo menos 2 em cada 4 pesos contíguos são zero, permitindo que *Tensor Cores* pulem zeros e dobrem o *throughput*.
* **Instruções Matriciais PTX (`mma.sync`, `ldmatrix`, `wgmma.mma_async`, `tcgen05.mma`) e TMEM:**
  * **`mma.sync`** (Ampere): MMA síncrona no nível de *warp* (32 *threads*) usando registradores de propósito geral, tipicamente carregados da SMEM via **`ldmatrix`** (uma carga matricial livre de *bank conflict*).
  * **`wgmma.mma_async`** (Hopper): MMA assíncrona no nível de *warpgroup* (128 *threads*) que lê a matriz $B$ (e opcionalmente $A$) diretamente da SMEM com *swizzle* através de um **descritor matricial de 64 bits (`smem_desc`)**, gerenciada com `wgmma.fence`, `wgmma.commit_group` e `wgmma.wait_group`.
  * **`tcgen05.mma` e TMEM (*Tensor Memory*)** (Blackwell): MMA de 5ª geração emitida por uma única *thread* usando **TMEM** — 256 KB de memória acumuladora matricial dedicada por SM separada do *register file* — e suportando **MMA cooperativa de 2 CTAs** entre SMs pareados.
* **Anatomia de Ponto Flutuante (Sinal, Expoente, Mantissa/*Significand*, *Bias*, *Subnormal*, *Binade*, `Inf`/`NaN`, ULP):**
  * Um número de ponto flutuante codifica $1$ bit de **Sinal ($S$)**, $E$ bits de **Expoente** (deslocados por um *Exponent Bias* $b$) e $M$ bits fracionários de **Mantissa (*significand*)**.
  * Números *subnormal* representam valores minúsculos próximos de zero com precisão reduzida; uma *binade* é um intervalo de potência de 2 $[2^k, 2^{k+1})$.
  * **`Inf` / `NaN`** são padrões especiais de bits para Infinito e *Not-a-Number*.
  * **ULP (*Unit in the Last Place*)** é a lacuna entre dois números representáveis adjacentes; *Swamping* (Absorção) acontece quando o ULP de uma grande soma corrente excede pequenos termos entrantes, arredondando-os para zero.
  * **Acumulação em Precisão Mista (*Mixed-Precision Accumulation*) e Epílogo:** Multiplicar entradas de baixa precisão e somar em **acumuladores FP32** de alta precisão, convertendo para baixo apenas no **epílogo** (passo final de saída).
* **Formatos de Baixa Precisão (`FP32`, `FP16`, `BF16`, `INT8`, `FP8 E4M3/E5M2`, `FP4 E2M1`, `MXFP4`, `NVFP4`, `W4A4`):**
  * **FP32** `(1,8,23)` e **FP16** `(1,5,10)` são *floats* IEEE de 32 bits e 16 bits; **BF16 (*Brain Float 16*)** `(1,8,7)` troca bits de mantissa pela ampla faixa dinâmica do FP32. **INT8** é inteiro de 8 bits.
  * **FP8 (`E4M3` e `E5M2`, padrão OFP8):** *floats* de 8 bits; `E4M3` omite `Inf` para precisão extra (ideal para inferência), enquanto `E5M2` mantém `Inf` e faixa mais ampla (para gradientes/*outliers*).
  * **FP4 (`E2M1`), MXFP4 e NVFP4:** *float* de 4 bits (`E2M1`) tem apenas 16 padrões de bits; *Microscaling* compartilha um fator de escala por bloco de elementos — **MXFP4** (padrão OCP: 32 elementos + escala potência-de-2 `E8M0` de 8 bits) e **NVFP4** (Blackwell: 16 elementos + escala `E4M3`). **W4A4** significa pesos de 4 bits e ativações de 4 bits.
* **Termos de Inferência de LLMs:** **Camadas Lineares de Transformer (`QKV`, `O`, `FFN`)**, **Ativações (`SiLU`, `GELU`)**, **`RMSNorm`**, **`Softmax` (`exp2`, `rcp`)**, **RoPE**, ***KV Cache***, ***Perplexity*** (uma métrica de qualidade de predição de texto; menor é melhor) e **DeepSeek-V3** (um modelo de pesos abertos cuja análise de treinamento/inferência destacou a largura intermediária de acumulação de ~14 bits do FP8 na Hopper).

---

## 1. *CUDA Cores* vs. *Tensor Cores*: Divisão Arquitetural

No PyTorch, uma camada Transformer executa dois tipos muito diferentes de matemática: multiplicações densas de matrizes (projeções `nn.Linear` para blocos `QKV`, `O` e `FFN`) e operações *elementwise* ou de redução (`SiLU`, `RMSNorm`, `Softmax`, `RoPE`). Dentro de cada *Streaming Multiprocessor* (SM), a NVIDIA fornece duas classes fundamentalmente distintas de hardware aritmético casadas a essas duas cargas de trabalho:

1. ***CUDA Cores* (*Pipelines* ALU Escalares — FP32, INT32, FP64):**
   Executam uma instrução escalar por *lane* de *thread* por ciclo — tipicamente **FMA (*Fused Multiply-Add*)** `FFMA`:
   $$d = a \times b + c \quad (2\text{ FLOPs por instrução})$$
   Usados para cálculo de endereços, controle de *loops*, ativações *elementwise* (`SiLU`, `GELU`), `RMSNorm`, `Softmax` (`exp2`, `rcp`), trigonometria de RoPE e *sampling*.
   * **Contagens na Hopper H100 SXM5:** $128$ *cores* FP32, $64$ *cores* INT32 e $64$ *cores* FP64 por SM ($16.896$ *cores* FP32 entre $132$ SMs).
   * **Pico FP32 da H100:** $132\text{ SMs} \times 128\text{ cores} \times 2\text{ FLOPs/ciclo} \times 1{,}98\text{ GHz} \approx \mathbf{67\text{ TFLOPS}}$.

2. ***Tensor Cores* (Unidades *Matrix Multiply-Accumulate* — MMA):**
   Motores matriciais de hardware dedicados que executam uma operação em bloco de **Matrix Multiply-Accumulate** em uma única macro-instrução:
   $$D_{M \times N} = A_{M \times K} \times B_{K \times N} + C_{M \times N} \quad (2MNK\text{ FLOPs})$$
   * **Contagens na Hopper H100 SXM5:** $4$ ***Tensor Cores* de 4ª Geração** por SM ($1$ por sub-partição de SM = $528$ *Tensor Cores* no total).
   * **Picos Densos da H100:** **$989\text{ TFLOPS}$** (FP16/BF16), **$1979\text{ TFLOPS}$** (FP8/INT8); **$2\times$** maior com esparsidade estruturada 2:4.
   * **Picos Densos da Blackwell B200 (*Tensor Cores* de 5ª Geração):** **$2250\text{ TFLOPS}$** (BF16/FP16), **$4500\text{ TFLOPS}$** (FP8), **$9000\text{ TFLOPS}$** (FP4/MXFP4).

### Por que *Tensor Cores* Entregam $15\times$–$30\times+$ Mais FLOPs que *CUDA Cores*

Uma pergunta natural é por que a NVIDIA não pode simplesmente adicionar $16\times$ mais *CUDA Cores* escalares em vez de construir *Tensor Cores* especializados. A resposta é o **Gargalo de Von Neumann / *Register-File***: um *CUDA Core* FP32 escalar ingênuo executando um GEMM de $16 \times 16 \times 16$ ($2 \times 16^3 = 8192$ FLOPs) precisa emitir $4096$ instruções `FFMA`, lendo $3 \times 4096 = 12.288$ operandos de registradores e escrevendo $4096$ resultados de volta para o *register file* — **saturando a largura de banda de emissão de instruções e as portas de leitura do *register file*** antes que a computação possa escalar. Em termos simples, os fios alimentando as ALUs escalares ficam sem largura de banda muito antes de o silício ficar sem transistores.

*Tensor Cores* quebram esse **Gargalo de Von Neumann / *Register-File*** através de *dataflow* espacial em hardware (árvores de produto escalar / caminhos de dados em arranjo de estilo sistólico):
1. **Reuso de Operandos em Hardware:** *Tiles* de matrizes $A_{M \times K}$ e $B_{K \times N}$ são carregados *uma vez* nos *buffers* internos de operandos do *Tensor Core* e transmitidos horizontalmente/verticalmente por um arranjo de árvores multiplicadoras-somadoras. Ler $O(MK + KN)$ bytes dispara $O(MNK)$ operações MAC.
2. ***Overhead* de Controle Reduzido:** Uma única instrução `wgmma` da Hopper (`m64n256k16`) dispara $2 \times 64 \times 256 \times 16 = \mathbf{524.288\text{ FLOPs}}$ a partir de **uma** busca/decodificação de instrução por um *warpgroup*!
3. **Escala da Área de Silício em Menor Largura de Bits:** Multiplicar duas mantissas de $b$ bits requer um arranjo multiplicador inteiro $O(b^2)$. Encolher FP32 (significando de 24 bits) $\to$ FP16 (11 bits) $\to$ FP8 (4 bits) $\to$ FP4 (2 bits) encolhe a área do multiplicador quadraticamente, empacotando $16\times$–$64\times$ mais MACs na mesma área de *die* e envelope de potência.

| Métrica (por SM por Ciclo de *Clock* na H100) | *CUDA Cores* FP32 | *Tensor Cores* FP16/BF16 (4ª Ger.) | *Tensor Cores* FP8 (4ª Ger.) |
| :--- | :---: | :---: | :---: |
| **Unidades por SM** | $128$ *cores* escalares | $4$ *Tensor Cores* | $4$ *Tensor Cores* |
| **Ops FMA / SM / Ciclo** | $128$ | $2.048$ ($512$ por TC) | $4.096$ ($1.024$ por TC) |
| **FLOPs / SM / Ciclo** | $256$ | $4.096$ | $8.192$ |
| **Razão por Ciclo vs. *CUDA Core* FP32** | $1\times$ | **$16\times$** | **$32\times$** |
| **Pico do Sistema H100 SXM5 (Denso)** | $67\text{ TFLOPS}$ | $989\text{ TFLOPS}$ ($14{,}8\times$) | $1.979\text{ TFLOPS}$ ($29{,}5\times$) |

*(Nota: A razão de pico do sistema é ligeiramente menor que $16\times$/$32\times$ porque o clock de boost sustentado dos Tensor Cores na H100 SXM5 é $\sim 1{,}83\text{ GHz}$ contra o clock máximo de $1{,}98\text{ GHz}$ em FP32 sob TDP).*

```mermaid
flowchart LR
    subgraph CUDA_PIPE["Pipeline FMA Escalar CUDA Core (1 Thread = 1 FMA Escalar)"]
        direction TB
        C_RF["Register File (Ler 3 x 32b por thread)"] --> C_DEC["Emitir FFMA (2 FLOPs/thread)"]
        C_DEC --> C_ALU["128 Unidades FMA Escalares / SM (256 FLOPs/ciclo/SM)"]
        C_ALU --> C_WB["Writeback no Register File (Todo Ciclo)"]
    end

    subgraph TC_PIPE["Pipeline MMA Tensor Core Hopper (Warpgroup = 128 Threads)"]
        direction TB
        T_SMEM["Shared Memory (Tiles A e B) + Registradores"] --> T_LD["1 Macro Instrução: wgmma.mma_async (m64n256k16)"]
        T_LD --> T_ARR["4 Arranjos Sistólicos Produto Escalar / SM (Transmitir A por N, B por M)"]
        T_ARR --> T_RED["Redução Produto Escalar Fusionada Multi-Termo (Acumuladores FP32)"]
        T_RED --> T_WB["Escrever Tile D nos Registradores (4096 FP16 ou 8192 FP8 FLOPs/ciclo/SM)"]
    end
```

---

## 2. Instruções Matriciais e *Layouts* de Operandos (`mma.sync`, `wgmma`, `tcgen05`)

A programação de *Tensor Cores* evoluiu ao longo de três gerações de instruções PTX:

### 1. MMA Síncrona em Nível de *Warp* da Ampere (`mma.sync`)
* **Escopo:** $1$ *Warp* ($32$ *threads*) executa sincronamente um pequeno *tile* como `mma.sync.aligned.m16n8k16.f32.f16.f16.f32`.
* ***Layout* de Operandos:** Todas as $32$ *threads* seguram cooperativamente fragmentos de $A$ ($16 \times 16$), $B$ ($16 \times 8$) e $C/D$ ($16 \times 8$) dentro de seus **registradores de propósito geral**.
  * A *thread* $t \in [0, 31]$ guarda elementos não contíguos específicos mapeados por `(groupID = t / 4, threadID_in_group = t % 4)`.
  * O software tipicamente usa `ldmatrix.sync.aligned.m8n8.x4.shared.b16` para carregar $4$ sub-*tiles* $8 \times 8$ da *Shared Memory* diretamente para o *layout* exato distribuído em registradores esperado por `mma.sync` sem *bank conflicts*.
* **Limitação:** Preparar tanto $A$ quanto $B$ da *Shared Memory* para os Registradores consome largura de banda massiva de registradores e capacidade do *register file*, limitando o tamanho do *tile* $N$ e deixando a ocupação faminta.

### 2. MMA Assíncrona em Nível de *Warpgroup* da Hopper (`wgmma.mma_async`)
* **Escopo:** $1$ ***Warpgroup*** = **$4$ *warps* consecutivos ($128$ *threads*)** trabalhando como uma única unidade coletiva através de todas as $4$ sub-partições do SM simultaneamente!
* **Operandos Diretos da *Shared Memory*:** `wgmma` lê a matriz $B$ (e opcionalmente a matriz $A$) **diretamente da *Shared Memory*** via descritores matriciais de 64 bits (`smem_desc`, especificando endereço base, *leading dimension* e modo de *swizzle*: `128B`, `64B`, `32B` ou `none`) — contornando completamente o *register file* para a matriz $B$!
* **Formas de *Tile*:** `m64nNk16` para FP16/BF16 (onde $N \in \{8, 16, \dots, 256\}$) e `m64nNk32` para FP8.
* ***Pipelining* Assíncrono:** `wgmma` executa assincronamente em segundo plano via grupos de hardware:
  ```text
  wgmma.fence.sync.aligned;                  // Garante visibilidade de escritas prévias em reg/SMEM
  wgmma.mma_async.sync.aligned.m64n128k16... // Emite multiplicação matricial assíncrona
  wgmma.commit_group.sync.aligned;           // Sela lote de ops wgmma emitidas
  wgmma.wait_group.sync.aligned 0;           // Espera até restarem <= 0 grupos em voo
  ```

### 3. MMA de 5ª Geração da Blackwell (`tcgen05.mma` + *Tensor Memory*)
* **TMEM (*Tensor Memory*):** A Blackwell adiciona **$256\text{ KB}$ de *Tensor Memory* dedicada por SM** separada do *register file* de propósito geral de $256\text{ KB}$. `tcgen05.mma` escreve acumuladores $D$ diretamente na TMEM e lê $A/B$ da SMEM ou TMEM, emitida por uma **única *thread*** (sem *overhead* de sincronização de *warpgroup* de 128 *threads*!) e suportando até **MMA cooperativa de 2 CTAs** entre SMs pareados em um *cluster*.

```mermaid
sequenceDiagram
    autonumber
    participant WG as "Warpgroup (4 Warps / 128 Threads)"
    participant RF as "Register File (Tile A + Acc D)"
    participant SMEM as "Shared Memory (Tile B com Swizzle)"
    participant TC as "4x Hopper Tensor Cores"

    Note over WG,TC: Executando wgmma.mma_async.m64n128k16 (entradas FP16, acum. FP32)
    WG->>RF: ldmatrix / carregar Fragmento A e Acumulador prévio C nos registradores
    WG->>WG: wgmma.fence.sync.aligned (ordenar visibilidade de registradores e SMEM)
    WG->>TC: Emitir wgmma.mma_async (passar handle RF para A/C e descritor SMEM para B)
    TC->>SMEM: Transmitir Tile B direto dos banks SMEM com swizzle (contornando RF)
    TC->>RF: Transmitir Tile A e Acumulador C do RF
    WG->>WG: wgmma.commit_group (warpgroup livre para sobrepor trabalho SFU/TMA)
    TC->>TC: Executar 262.144 FLOPs FP16 nos 4 Tensor Cores (acumulação interna FP32)
    WG->>WG: wgmma.wait_group 0 (drenar grupo antes de ler D)
    TC-->>RF: Escrever Acumulador D FP32 atualizado de volta nos Registradores do Warpgroup
```

---

## 3. Precisão de Acumulação e Sutilezas de Arredondamento em Hardware

Em camadas lineares de Transformer (`QKV`, `O`, `FFN`), um único neurônio de saída computa um produto escalar ao longo de dimensões ocultas $K$ que variam de $4096$ a $16384+$. Se você chamar `torch.matmul` em tensores `float16`, você pode assumir que o produto escalar inteiro acontece em aritmética de 16 bits. Na realidade, computar produtos escalares de comprimento $K$ inteiramente em baixa precisão causa falhas numéricas severas:

1. ***Swamping* (Absorção):** Números de ponto flutuante têm um número fixo de bits de precisão (mantissa). Conforme uma soma corrente cresce, a lacuna entre números representáveis adjacentes (**ULP**, *Unit in the Last Place*) alarga-se. Em FP16 (10 bits de mantissa, arredondamento unitário $\epsilon \approx 2^{-11} \approx 4{,}88 \times 10^{-4}$), uma vez que uma soma parcial corrente atinge $S = 2048$, seu ULP torna-se $2048 \times 2^{-10} = 2{,}0$. Qualquer produto subsequente $< 1{,}0$ arredonda completamente para zero e desaparece!
2. ***Overflow*:** FP16 satura em $\pm 65.504$; somar milhares de produtos positivos facilmente transborda para `Inf`/`NaN`.

**Solução de Hardware — Acumulação em Precisão Mista (*Mixed-Precision Accumulation*):**
*Tensor Cores* resolvem isso separando a precisão de armazenamento das entradas da precisão interna de somatório: eles multiplicam entradas de baixa precisão ($A_{\text{FP16/BF16/FP8}} \times B_{\text{FP16/BF16/FP8}}$) e acumulam em **acumuladores FP32** (significando de 24 bits, máx. $\sim 3{,}4 \times 10^{38}$), retornando $D$ em FP32 (que só sofre *downcast* para BF16/FP8 no epílogo após fusão de *bias*/residual/ativação).

> **Ressalva Importante de Acumulação FP8 na Hopper:** Embora o `wgmma` da Hopper para FP8 exponha uma saída acumuladora `f32` para o software, engenheiros de hardware (e *benchmarks* empíricos como o DeepSeek-V3) descobriram que a árvore somadora interna do produto escalar do *Tensor Core* FP8 da Hopper usa **largura intermediária de mantissa reduzida (~14 bits / precisão equivalente a ~FP22)** durante o passo de redução $K=32$ antes de promover para FP32! Ao longo de acumulações muito longas em $K$, isso introduz um sutil desvio de arredondamento de ~14 bits a menos que o software promova periodicamente somas parciais intermediárias para registradores verdadeiros FP32 dos *CUDA cores* a cada $K_{\text{block}} = 128$ elementos. Os *Tensor Cores* de 5ª geração da Blackwell restauram caminhos de acumulação de precisão total.

---

## 4. Formatos de Ponto Flutuante de Baixa Precisão (FP16, BF16, FP8, FP4)

Todo formato de ponto flutuante estilo IEEE codifica um valor usando $1$ bit de Sinal ($S$), $E$ bits de Expoente (com *bias* $b = 2^{E-1}-1$) e $M$ bits de Mantissa (fração):

$$\text{Valor Normal} = (-1)^S \times 2^{\text{exp} - b} \times \left(1 + \frac{\text{mant}}{2^M}\right)$$

| Formato | *Layout* `(S, E, M)` | *Bias* Exp | Valor Finito Máx. | Menor Normal | Precisão (Mantissa) | Papel Primário na Inferência de LLMs |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **FP32** | `(1, 8, 23)` | $127$ | $3{,}40 \times 10^{38}$ | $1{,}18 \times 10^{-38}$ | $\sim 7$ dígitos decimais | Acumuladores mestres, estatísticas de Softmax/LayerNorm, ângulos RoPE |
| **FP16** | `(1, 5, 10)` | $15$ | **$65.504$** | $6{,}10 \times 10^{-5}$ | $\sim 3{,}3$ dígitos decimais | Pesos/ativações legados (propensos a *overflow* sem escala) |
| **BF16** | `(1, 8, 7)` | $127$ | **$3{,}39 \times 10^{38}$** | $1{,}18 \times 10^{-38}$ | $\sim 2{,}4$ dígitos decimais | Pesos e ativações padrão de LLMs (faixa dinâmica FP32, 2x menor) |
| **FP8 E4M3** | `(1, 4, 3)` | $7$ | **$448$** (sem `Inf`) | $2^{-6} = 0{,}015625$ | $8$ passos por *binade* | **Pesos de *forward-pass*, ativações e *KV cache*** (maior precisão) |
| **FP8 E5M2** | `(1, 5, 2)` | $15$ | **$57.344$** (tem `Inf`) | $2^{-14} \approx 6{,}1 \times 10^{-5}$ | $4$ passos por *binade* | Gradientes e tensores com *outliers* extremos (faixa FP16, baixa precisão) |
| **FP4 (E2M1)** | `(1, 2, 1)` | $1$ | **$6{,}0$** (sem `Inf`/`NaN`) | $1{,}0$ (*subnormal* `0,5`) | $2$ passos por *binade* | Inferência *Weight-only* ou ***Block-Scaled* (MXFP4/NVFP4)** W4A4 |

### FP8: *Trade-offs* de Design E4M3 vs. E5M2
* **E4M3 (`1.4.3`):** Para recuperar faixa dinâmica extra apesar de ter apenas 4 bits de expoente, o padrão OFP8 **omite `Inf`** e reserva apenas o único código máximo `S.1111.111` para `NaN`. Consequentemente, `S.1111.110` representa $\pm 2^{(15-7)} \times (1 + 6/8) = \pm 256 \times 1{,}75 = \mathbf{\pm 448}$! Como a inferência de *LLM* não computa gradientes, evitar `Inf` e maximizar bits de mantissa ($3$ bits) torna **E4M3** o padrão universal para pesos FP8, ativações e *KV Cache* FP8.
* **E5M2 (`1.5.2`):** Segue as regras padrão IEEE de `Inf`/`NaN` (`exp = 31` reservado), rendendo faixa máxima de $\pm 57.344$ ao custo de apenas $2$ bits de mantissa (tamanho de passo de quantização relativo de $25\%$). Usado primariamente em gradientes de treinamento ou camadas raras com picos massivos de ativação.

### FP4 (E2M1) e *Microscaling* (MXFP4 / NVFP4)
Um valor bruto `E2M1` de 4 bits tem apenas $16$ padrões de bits no total — codificando estritamente as $8$ magnitudes positivas:
$$\{0,\; 0{,}5,\; 1{,}0,\; 1{,}5,\; 2{,}0,\; 3{,}0,\; 4{,}0,\; 6{,}0\}$$
e seus negativos. Em *LLMs*, matrizes de pesos e ativações frequentemente contêm alguns canais *"outlier"* grandes (ex.: magnitudes de $10$–$100$) ao lado de milhões de valores pequenos (em torno de $0{,}01$–$0{,}5$). Aplicar um único fator de escala por tensor para mapear uma matriz inteira `[4096, 4096]` em $[-6{,}0, +6{,}0]$ força a escala a acomodar o *outlier*, esmagando 99% dos pesos normais para `0` ou `0.5` e destruindo a *perplexity* do modelo.

O silício moderno resolve isso em hardware via ***Microscaling* (*Block-Scaled FP4*)**:
1. **MXFP4 (Padrão OCP *Microscaling*, *Tensor Core* de 5ª Geração da Blackwell):**
   * Agrupa cada **$32$ elementos FP4 consecutivos** ao longo da dimensão de redução $K$ com um **fator de escala `E8M0` compartilhado de 8 bits** (uma potência pura de dois $2^{e-127}$, 0 bits de mantissa).
   * Pegada efetiva de memória: $4 + \frac{8}{32} = \mathbf{4{,}25\text{ bits/elemento}}$.
2. **NVFP4 (*Microscaling* Proprietário NVIDIA Blackwell):**
   * Usa um **tamanho de bloco mais apertado de $16$ elementos** pareado com um **fator de escala FP8 `E4M3`** (permitindo escalonamento fracionário de grão fino em vez de potências brutas de 2), além de uma escala secundária FP32 por tensor.
   * Pegada efetiva de memória: $4 + \frac{8}{16} = \mathbf{4{,}5\text{ bits/elemento}}$.
   * O *Tensor Core* lê os valores FP4 e suas escalas de bloco diretamente em hardware, aplicando a escala *dentro* do *loop* interno de produto escalar em $K$ — entregando **$2\times$ o *throughput* do FP8 ($9\text{ PFLOPS}$ densos na B200)** e **$2\times$ compressão de largura de banda HBM** com acurácia próxima de BF16.

---

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [02 — Hierarquia de Memória da GPU](./02-gpu-memory-hierarchy.md) | Próximo: [04 — Ocupação e Arquiteturas Modernas](./04-occupancy-and-modern-architectures.md)
