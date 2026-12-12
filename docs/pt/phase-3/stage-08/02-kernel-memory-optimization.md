# 02 — Otimização de Memória em *Kernel*

[Anterior: Modelo de Programação *Triton*](./01-triton-programming-model.md) | [Índice do Estágio 8](./README.md) | [Próximo: *Operator Fusion* e *CUDA Graphs*](./03-operator-fusion-and-cuda-graphs.md)

---

Este guia explica como os dados se movem entre a memória *off-chip* de uma GPU e suas unidades de computação, e como escolhas de *layout* de memória determinam a velocidade da inferência de *Large Language Models* (*LLMs*). Cada unidade de hardware, camada de memória, instrução e termo de otimização usado abaixo é definido em ordem de dependência antes de seu primeiro uso.

## Conceitos e Terminologia Principais

### 1. Fundamentos de Computação e Execução em GPU
* **GPU e *SM* (*Streaming Multiprocessor*):** Uma GPU contém muitos motores de computação independentes chamados ***Streaming Multiprocessors* (*SMs*)** (ex.: 132 *SMs* em uma NVIDIA H100). Cada *SM* possui unidades aritméticas, *warp schedulers*, registradores e memória *on-chip*.
* ***Thread*, *Warp*, *SIMT* e *CTA* (*Thread Block*):** Uma ***thread*** é um único fluxo sequencial de instruções. Um ***warp*** são 32 *threads* executando a mesma instrução em passo travado (***SIMT* — *Single Instruction, Multiple Threads***). Múltiplos *warps* formam um ***Thread Block* / *CTA* (*Cooperative Thread Array*)** escalonado em um *SM*.
* ***Tensor Cores* e *MMA* (`mma.sync`, `FMA`, `ldmatrix`):** ***Tensor Cores*** são unidades de hardware especializadas do *SM* que realizam operações rápidas de *Matrix Multiply-Accumulate* (***MMA***, `mma.sync`), enquanto núcleos *CUDA* padrão realizam *Fused Multiply-Add* (***FMA***) escalar. `ldmatrix` é uma instrução em nível de *warp* que carrega *tiles* de matriz da memória *on-chip* para registradores dos *Tensor Cores*.
* **Formatos de Precisão (`FP32`, `FP16`, `BF16`, `FP8`, `INT8`, `uint4`):** `FP32` (4 bytes) é ponto flutuante de precisão simples padrão; `FP16` e `BF16` (2 bytes) são pontos flutuantes de meia precisão (`BF16` preserva a ampla faixa do *FP32*); `FP8` e `INT8` (1 byte) são formatos compactos de 8 bits. Em *CUDA C++*, `uint4` é um tipo vetor de 16 bytes (128 bits), e `__nv_bfloat162` / `float2` empacotam dois valores juntos.

### 2. Hierarquia de Memória da GPU e Física de Largura de Banda
* ***HBM* (*High Bandwidth Memory*, ex.: *HBM3*):** A grande memória principal *off-chip* da GPU (ex.: 80 GB, ~3.35 TB/s de largura de banda na H100), que possui uma longa latência de ida e volta de ~400–800 ciclos de *clock*.
* ***L2 Cache* e *L1 Cache*:** *Caches* gerenciados por hardware que armazenam dados da *HBM* acessados recentemente. ***L2*** é compartilhado entre todos os *SMs*; ***L1*** é pequeno e privado para cada *SM*.
* ***SRAM* (*Static Random-Access Memory*) / *Shared Memory* (`smem`):** Memória *on-chip* rápida e gerenciada pelo programador (~20–30 ciclos de latência, até 228 KB/*SM* na H100) fisicamente unificada com o *L1 cache*. Acessada via instruções `LDS` (*Load Shared*) e `STS` (*Store Shared*).
* ***Register File*, *Occupancy* e *Register Spilling* (`Local Memory`, `LDL`, `STL`, `lmem`):** **Registradores** são armazenamento *on-chip* de 0 ciclo privado para cada *thread* (65.536 registradores de 32 bits por *SM*, máx. 255/*thread*). ***Occupancy*** é a razão de *warps* ativos em um *SM* em relação ao seu máximo de hardware. Se um *kernel* exceder o limite de registradores por *thread* (ou limites definidos por `__launch_bounds__` / `-maxrregcount`), o compilador **`ptxas`** faz ***spill*** de variáveis para ***Local Memory* (`lmem`)** via instruções `LDL`/`STL` — que vivem fisicamente na lenta *HBM* *off-chip*.
* ***GEMM*, Intensidade Aritmética e *Ridge Point*:** ***GEMM*** é Multiplicação Geral de Matrizes ($C = A \times B$). **Intensidade Aritmética** são *FLOPs* (operações de ponto flutuante) realizados por byte transferido da memória. O ***Ridge Point*** ($\text{Compute de Pico} / \text{Bandwidth de Pico}$, ~295 *FLOPs*/Byte para *BF16* na H100) é o limiar que separa *kernels* *memory-bandwidth-bound* de *kernels* *compute-bound*.
* ***Decode* Autorregressivo, *KV Cache*, *PagedAttention*, *FlashDecoding* e *ITL* / *TPOT*:** Durante a geração de texto de *LLM* (***decode***), o modelo gera um *token* por vez, lendo pesos do modelo e vetores *Key*/*Value* em *cache* (***KV Cache***) de *tokens* passados. ***ITL* (*Inter-Token Latency*)** / ***TPOT* (*Time Per Output Token*)** mede o tempo por *token* gerado. ***PagedAttention*** armazena o *KV cache* em blocos de tamanho fixo; ***FlashDecoding*** divide a atenção sobre esses blocos entre *SMs*.

### 3. Transações de Memória, *Coalescing* e *Bank Conflicts*
* ***Cache Line* de 128B, Setor de Memória de 32B, *Stride* e *Coalescing*:** Controladores de memória buscam a *HBM* em **setores de 32 bytes** e ***cache lines* de 128 bytes**. ***Stride*** é o passo em elementos entre acessos consecutivos. Quando a ***Load/Store Unit* (*LSU*)** de um *warp* executa uma carga global (`LDG`) ou armazenamento (`STG`), o ***coalescing*** mescla endereços de *threads* adjacentes no número mínimo de setores de 32B / linhas de 128B.
* **Cargas Vetorizadas (`ld.global.v4.b32` / `LDG.E.128`), *MLP* e Fila *MIO*:** Uma **carga vetorizada de 128 bits** busca 16 bytes por *thread* em uma instrução, aumentando o ***Memory-Level Parallelism* (*MLP*)** (bytes em voo) enquanto consome menos *slots* na fila ***Memory Input/Output* (*MIO*)** da *LSU*. Ela exige alinhamento de endereço de 16 bytes (`addr % 16 == 0`), caso contrário o hardware lança `CUDA_ERROR_MISALIGNED_ADDRESS`.
* ***Tiling* 2D em *SRAM*:** Carregar pequenas submatrizes retangulares ($B_M \times B_K$, $B_K \times B_N$) da *HBM* para a *SRAM* uma única vez e reutilizá-las em muitas operações *MMA* para amplificar a intensidade aritmética.
* ***Bank Conflicts* de *Shared Memory* (32 Bancos) e *XOR Swizzling*:** A *SRAM* é dividida em **32 bancos independentes de 4 bytes**. Ler exatamente a mesma palavra faz *broadcast* limpo (***multicast***), e ler 32 bancos distintos leva 1 ciclo. Se $k$ *threads* lerem palavras *diferentes* no *mesmo* banco, o hardware as serializa em $k$ passagens (***$k$-way bank conflict***). ***XOR swizzling*** permuta coordenadas de coluna com um XOR bit a bit do índice de linha para eliminar conflitos mantendo alinhamento de 16 bytes.

### 4. Movimentação Assíncrona de Dados e *Pipelining*
* ***DMA* (*Direct Memory Access*), `cp.async`, `commit_group` e `wait_group`:** `cp.async` é uma instrução de cópia em hardware Ampere+ que transfere dados diretamente da *HBM*/*L2* para a *SRAM* (como um motor ***DMA***), contornando os registradores. *Batches* são rastreados com `cp.async.commit_group` e sincronizados com `cp.async.wait_group N`.
* ***TMA* (*Tensor Memory Accelerator*) e `mbarrier`:** Unidade de hardware dedicada do *Hopper* (`cp.async.bulk.tensor`) onde uma única *thread* transfere um *tile* multidimensional inteiro entre *HBM* e *SRAM* com checagem automática de fronteiras e *swizzling*, sinalizando conclusão via um objeto de hardware **`mbarrier`**.
* ***Software Pipelining* (`num_stages = S`):** Alocar um *ring buffer* circular de $S$ *slots* de *tile* na *SRAM* para que `cp.async`/*TMA* faça *prefetch* de *tiles* futuros da *HBM* concorrentemente enquanto os *Tensor Cores* computam no *tile* atual.

---

## 1. O Gargalo Físico de Memória da GPU na Inferência de *LLMs*

Em uma NVIDIA H100 SXM5, os *Tensor Cores* entregam **989 TFLOP/s** em *BF16*/*FP16*, enquanto a *HBM3* entrega **3.35 TB/s** (~$3.35 \times 10^{12}$ bytes/s). Dividir esses dois números produz um ***ridge point*** de $\sim 295\text{ FLOPs/Byte}$. Ainda assim, durante o *decode* autorregressivo de *LLMs* (`batch_size=1..16`), carregar pesos do modelo e tensores de *KV-cache* executa aproximadamente **1 a 16 *FLOPs* por byte movido** — duas ordens de grandeza abaixo do teto de computação.

Como o *decode* é fundamentalmente governado pelos bytes movidos pela interface *HBM*–*L2*–*SM*, mesmo uma pequena falha de *layout* de memória dentro de um *kernel* — um *stride* não coalescido, um *bank conflict* de 16 vias na *shared memory*, cargas escalares de 16 bits ou *register spilling* silencioso — traduz-se imediatamente em inflação linear da latência (*ITL* / *TPOT* mais alto) e gasto desperdiçado da frota de GPUs.

---

## 2. Leituras e Escritas Coalescidas em *HBM* (*Cache Lines* de 128B e Setores de 32B)

Controladores de memória de GPU não buscam palavras individuais de 2 bytes (`bf16`) ou 4 bytes (`fp32`) da *HBM*. O hardware executa transações de memória em unidades espaciais fixas:

* ***L1 Cache Line*:** **128 bytes**, alinhada a fronteiras de endereço virtual de 128 bytes (`addr & ~127`).
* **Setor de Memória *L2* / *HBM*:** **32 bytes** (4 setores por *cache line* de 128B). Em arquiteturas NVIDIA modernas (Volta até Blackwell), *misses* de L1 encaminham apenas os **setores de 32 bytes** tocados para L2/*HBM*, enquanto um acerto em *cache* L1 serve a linha completa de 128 bytes.

Quando um ***Warp*** (32 *threads* executando em *SIMT* travado) executa uma carga global (`LDG`) ou armazenamento (`STG`), a *Load/Store Unit* (*LSU*) inspeciona os 32 endereços virtuais gerados através de `lane_id = 0..31` e **coalesce** endereços que caem nos mesmos setores de 32B / *cache lines* de 128B no número mínimo de transações de memória. Em termos de PyTorch, iterar ao longo da dimensão mais interna contígua (`x[i, :]`, *stride* `1`) permite que o *warp* empacote 32 elementos adjacentes em uma única requisição de *cache-line*, enquanto indexar uma fatia de coluna com *stride* (`x[:, j]`, *stride* `4096`) força o controlador de memória a buscar 32 *cache lines* separadas e descartar 90%+ dos bytes transferidos.

### Comparação Quantitativa: Acesso *Coalesced* vs. *Strided*

Assuma que um *warp* carrega um valor ***FP32* (4 bytes)** por *thread* (128 bytes de dados úteis no total):

1. **Acesso *Coalesced* Ótimo (`stride = 1`):**
   * *Thread* $t \in [0, 31]$ lê `base + t * 4` (alinhado em 128B).
   * Todos os 32 endereços caem dentro de **1 única *cache line* de 128 bytes** (4 setores contíguos de 32B).
   * Total transferido = $128\text{ B}$. **Utilização do barramento = $128 / 128 = 100\%$**.

2. **Acesso *Coalesced* Desalinhado (deslocado em +4 bytes):**
   * *Thread* 0 lê `base + 4`, *Thread* 31 lê `base + 128`.
   * Abrange 2 *cache lines* (5 setores de 32B = $160\text{ B}$).
   * **Utilização do barramento = $128 / 160 = 80\%$**.

3. **Acesso *Strided* (Leitura *Column-Major* de Matriz *Row-Major*, `stride = 4096`):**
   * *Thread* $t$ lê `base + t * 4096 * 4`.
   * Cada *thread* individual atinge uma ***cache line* de 128B distinta** e um **setor de 32B distinto**.
   * O hardware emite **32 transações separadas de setor de 32B** = $32 \times 32\text{ B} = 1,024\text{ B}$ transferidos da *HBM* (ou $32 \times 128\text{ B} = 4,096\text{ B}$ se L1 alocar linhas completas!).
   * Dados úteis = $128\text{ B}$. **A largura de banda efetiva da *HBM* colapsa para $128 / 1,024 = 12.5\%$** (e para leituras *BF16* de 2 bytes, $64 / 1,024 = \mathbf{6.25\%}$ — uma **desaceleração de 16x**!).

### Modo de Falha na Inferência de *LLM*: *Layout* Transposto de *KV Cache*

Em *kernels* *PagedAttention* ou *FlashDecoding* customizados, se o *KV cache* for armazenado como `[num_blocks, block_size, num_kv_heads, head_dim]` vs. `[num_blocks, num_kv_heads, head_dim, block_size]`, escolher qual eixo tem `stride == 1` dita o *coalescing*. Durante a atenção $Q K^T$, os *warps* fazem produto escalar de um vetor de *query* com múltiplas *keys* de *tokens* através de `head_dim`. Se `head_dim` for a mais interna (`stride = 1`), 32 faixas leem elementos contíguos do vetor $K$ de um único *token* -> 100% *coalesced*. Inversamente, se `block_size` for a mais interna e um *warp* ler ao longo de `head_dim` sem estagiar pela *SRAM*, os acessos tornam-se *strided* e a largura de banda cai em 8x–16x.

---

## 3. *Tiling* Explícito em *SRAM* (*Shared Memory*)

Cada *Streaming Multiprocessor* (*SM*) da GPU contém uma ***SRAM* *on-chip* rápida e gerenciada pelo programador** (*Shared Memory*, fisicamente unificada com o *L1 data cache*):

* **NVIDIA A100:** 192 KB de L1/*SMEM* unificada por *SM* (até 164 KB configurável como *SMEM*).
* **NVIDIA H100:** 256 KB de L1/*SMEM* unificada por *SM* (até **228 KB** configurável como *SMEM*).
* **Latência e Largura de Banda:** A *SRAM* entrega ~20–30 ciclos de latência e uma largura de banda agregada *on-chip* excedendo **19–33 TB/s** através da GPU — aproximadamente **6x–10x mais rápida** que a *HBM3* (3.35 TB/s, ~400–800 ciclos de latência).

### Física do *Tiling*: Amplificando a Intensidade Aritmética

Suponha que computamos uma *GEMM* $C = A \times B$ onde $A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$ em *BF16* (2 bytes/elemento). Sem *tiling* em *SRAM*, computar cada elemento $C_{i,j}$ lê $K$ elementos de $A$ e $K$ elementos de $B$ diretamente da *HBM*:
$$\text{Total de leituras HBM} \approx M N (2K) \cdot 2\text{ B} \implies I_{\text{naive}} = \frac{2MNK}{4MNK} = 0.5\text{ FLOPs/Byte}$$

Com ***2D SRAM Tiling***, um *Thread Block* (*CTA*) explora o fato de que todo elemento em `A[i, k]` é reutilizado através das `N` colunas de `B` e todo elemento em `B[k, j]` é reutilizado através das `M` linhas de `A`. Em vez de transmitir `A` e `B` repetidamente da lenta *HBM*, o *CTA* carrega um pequeno *tile* $A_{\text{tile}} \in \mathbb{R}^{B_M \times B_K}$ e $B_{\text{tile}} \in \mathbb{R}^{B_K \times B_N}$ na rápida *Shared Memory* *on-chip* uma única vez, realiza todas as operações *MMA* de produto externo em registradores/*Tensor Cores* e acumula em $C_{\text{tile}} \in \mathbb{R}^{B_M \times B_N}$ residente em registradores:

* ***FLOPs* por passo $K$:** $2 \cdot B_M \cdot B_N \cdot B_K$
* **Bytes *HBM* carregados por passo $K$:** $(B_M B_K + B_K B_N) \cdot 2\text{ B}$
* **Intensidade Aritmética do *Tile*:**
  $$I_{\text{tiled}} = \frac{2 B_M B_N B_K}{2 B_K (B_M + B_N)} = \frac{B_M B_N}{B_M + B_N}\text{ FLOPs/Byte}$$

Para $B_M = 128, B_N = 128$, $I_{\text{tiled}} = \frac{16384}{256} = 64\text{ FLOPs/Byte}$ (amplificação de 128x sobre a execução ingênua), e para $B_M = 256, B_N = 256$ (ou operandos *FP8* de 1 byte), $I_{\text{tiled}}$ excede **256–512 *FLOPs*/Byte**, cruzando o *ridge point* dos *Tensor Cores* da H100!

---

## 4. *Bank Conflicts* de *Shared Memory* e *Layouts* com *XOR Swizzling*

Embora a *SRAM* seja ordens de grandeza mais rápida que a *HBM*, padrões de acesso mal estruturados dentro de um *warp* disparam ***Shared Memory Bank Conflicts***, degradando silenciosamente o *throughput* em até 32x.

### Arquitetura de Bancos em Hardware

A *Shared Memory* da NVIDIA é fisicamente organizada em **32 bancos de memória independentes**, cada um com **4 bytes (32 bits) de largura** — correspondendo às 32 *threads* de um *warp* para que, como um pedágio de 32 pistas, todas as 32 *threads* possam ler 32 valores separados de 4 bytes simultaneamente em um único ciclo de *clock*. Palavras sucessivas de 4 bytes são mapeadas em *round-robin* pelos bancos:
$$\text{bank\_id} = \left\lfloor \frac{\text{byte\_offset}}{4} \right\rfloor \bmod 32$$

Em um único ciclo, cada um dos 32 bancos pode atender **uma leitura ou escrita de 32 bits**:
* **Conflito 0-way (1 ciclo):** Todas as 32 *threads* em um *warp* acessam 32 bancos *distintos*, OU múltiplas *threads* leem a **exata mesma palavra de 32 bits** (***multicast/broadcast*** em hardware).
* ***$k$-way bank conflict* ($k$ ciclos):** $k$ *threads* no mesmo *warp* acessam palavras de 32 bits *diferentes* que por acaso caem no *mesmo* banco. O hardware serializa a instrução `LDS` / `STS` do *warp* em $k$ passagens sequenciais de *replay*!

*(Nota: Para `LDS.64` de 64 bits ou `LDS.128` / `ldmatrix` de 128 bits, o *warp* executa ao longo de 2 ou 4 fases de 16 ou 8 *threads*; conflitos são avaliados dentro de cada fase de transação de hardware.)*

### Modo de Falha Clássico: Conflito de Transposição com *Stride* 32

Suponha que um *CTA* armazene um *tile* `float32` de $32 \times 32$ `smem[32][32]` na *SRAM* (conceitualmente um *array* 2D NumPy/PyTorch na memória rápida *on-chip*):
* Acesso por linha `smem[row][lane_id]`: a *thread* `lane_id` acessa o banco `(row * 32 + lane_id) % 32 = lane_id` -> **32 bancos distintos -> 0 conflitos**, portanto todas as 32 *threads* terminam em 1 ciclo de *clock*.
* Acesso por coluna `smem[lane_id][col]`: a *thread* `lane_id` acessa o banco `(lane_id * 32 + col) % 32 = col` -> **TODAS as 32 *threads* atingem o banco `col` -> *bank conflict* de 32 vias (desaceleração de 32x!)**, porque o hardware tem que enfileirar e atender as 32 requisições uma após a outra.

### Correção 1 (Ingênua): *Row Padding* (`smem[32][33]`)
Adicionar 1 *float* de *padding* por linha desloca o banco de `col` em `+1` por linha, tornando as colunas livres de conflito. **Por que *kernels* de *LLM* em produção (*CUTLASS*, *FlashAttention*, *Triton*) evitam *padding*:**
1. Desperdiça capacidade de *SRAM* (reduzindo `num_stages` ou *occupancy*).
2. **Quebra o alinhamento de 16 bytes (128 bits)** em linhas ímpares (`33 * 4 = 132` bytes não é divisível por 16!), impedindo instruções vetorizadas `cp.async.cg.shared.global.L2::128B` (que exigem alinhamento de 16 bytes) e `ldmatrix` de *Tensor Core*!

### Correção 2 (Produção): *Layouts* com *XOR Swizzling*

O ***XOR Swizzling*** permuta a coordenada da coluna dentro de cada linha usando um XOR bit a bit com o índice da linha, preservando **100% de alinhamento vetorial de 16 bytes** e **zero bytes desperdiçados de *SRAM***, enquanto garante **0-way *bank conflicts*** tanto para leituras por linha (`cp.async` / `STS.128`) quanto por coluna / fragmentos matriciais (`ldmatrix`).

Considere um *tile* $8 \times 8$ de ***chunks* de 16 bytes (128 bits)** (onde cada *chunk* abrange 4 bancos consecutivos de 4 bytes, ex.: $8 \text{ elementos BF16} = 16\text{ B} = 4\text{ bancos}$, logo 8 *chunks* ao longo de uma linha = $64\text{ elementos BF16} = 128\text{ B} = 32\text{ bancos}$):

$$\text{phys\_chunk\_col} = \text{logical\_chunk\_col} \oplus (\text{row} \bmod 8)$$

Observe o que acontece nas linhas `0..7` para `logical_chunk_col = 0`:
* Linha 0: *chunk* físico `0 ^ 0 = 0` -> Bancos `0..3`
* Linha 1: *chunk* físico `0 ^ 1 = 1` -> Bancos `4..7`
* Linha 2: *chunk* físico `0 ^ 2 = 2` -> Bancos `8..11`
* ...
* Linha 7: *chunk* físico `0 ^ 7 = 7` -> Bancos `28..31`

Como $\oplus$ é uma **bijeção** em $\{0..7\}$ (uma permutação um-para-um reversível com zero memória extra ou divisão):
1. **`cp.async` por linha (escrita de 16 bytes ao longo de `logical_chunk_col = 0..7` para uma `row` fixa):** Todo `logical_chunk_col` mapeia para um `phys_chunk_col` distinto, abrangendo todos os 32 bancos de forma limpa -> **0 *bank conflicts***, alinhado em 16 bytes!
2. **Leitura por coluna / `ldmatrix` (8 *threads* lendo `row = 0..7` em `logical_chunk_col` fixo):** Cada linha mapeia para um *chunk* físico distinto (4 bancos cada) -> **0 *bank conflicts***!

```mermaid
flowchart TD
    subgraph HBM_Access["Acesso à Memória Global HBM (1 Warp = 32 Threads)"]
        C1["Coalesced: Thread i lê base + i*4B"] --> C2["1x Cache Line de 128B (4x Setores de 32B)"]
        C2 --> C3["100% Eficiência do Barramento HBM"]
        S1["Strided: Thread i lê base + i*4096*4B"] --> S2["32x Setores de 32B Distintos (1.024B Movidos)"]
        S2 --> S3["12.5% de Eficiência (Colapso de 8x na Largura de Banda)"]
    end

    subgraph SRAM_Swizzle["XOR Swizzling de 32 Bancos SRAM (Chunks de 16B em 8 Linhas)"]
        U1["Leitura de Coluna Sem Swizzle (row=0..7, chunk=0)"] --> U2["Todas as Linhas Mapeiam para Chunk 0 (Bancos 0..3)"]
        U2 --> U3["Bank Conflict 8-Way (Serializado 8x)"]
        X1["Com XOR Swizzle: phys_chunk = chunk XOR row"] --> X2["Linhas 0..7 Mapeiam para Chunks 0..7 (Bancos 0..31)"]
        X2 --> X3["Conflito 0-Way + Alinhado 16B para ldmatrix / cp.async"]
    end
```

---

## 5. Cargas Vetorizadas (`ld.global.v4.b32` / Cargas de 128 Bits)

Mesmo quando 32 *threads* leem memória contígua, emitir cargas escalares estreitas (`LDG.E.U16` para *BF16* ou `LDG.E.32` para *FP32*) limita o *throughput* por duas razões de hardware:
1. **Emissão de Instruções e Saturação da Fila *LSU*:** Um *warp scheduler* de *SM* só consegue emitir 1–2 instruções por ciclo, e a *Load/Store Unit* tem uma profundidade finita na fila *Memory Input/Output* (*MIO*). Carregar 4096 elementos *BF16* por *CTA* via cargas escalares de 16 bits exige 8x mais instruções e 8x mais *slots* de rastreamento no *scoreboard* do que cargas de 128 bits!
2. ***Memory-Level Parallelism* (*MLP*):** Uma única **carga vetorizada de 128 bits** (`ld.global.v4.b32`, ou `LDG.E.128` em *SASS*) carrega **16 bytes por *thread*** — isto é, **4 elementos *FP32***, **8 elementos *BF16*/*FP16*** ou **16 elementos *FP8*/*INT8*** — em uma única instrução. Ao longo de um *warp* de 32 *threads*, um `LDG.E.128` requisita $32 \times 16 = 512\text{ bytes}$ (4 *cache lines* completas de 128B) em voo simultaneamente.

### Padrão de Carga Vetorizada em *CUDA C++* e Regra de Alinhamento

```cpp
// Exige: reinterpret_cast<uintptr_t>(x) % 16 == 0 e N % 8 == 0
__global__ void scale_bf16_vec128(const __nv_bfloat16* __restrict__ x,
                                  __nv_bfloat16* __restrict__ y,
                                  float scale, int N) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 7 < N) {
        // Compila diretamente para LDG.E.128 (PTX: ld.global.v4.b32)
        uint4 vec = *reinterpret_cast<const uint4*>(x + idx);
        __nv_bfloat162* bf2 = reinterpret_cast<__nv_bfloat162*>(&vec);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bf2[i]);
            f.x *= scale;
            f.y *= scale;
            bf2[i] = __float22bfloat162_rn(f);
        }
        // Compila diretamente para STG.E.128 (PTX: st.global.v4.b32)
        *reinterpret_cast<uint4*>(y + idx) = vec;
    }
}
```

**Restrição Estrita de Alinhamento:** `ld.global.v4.b32` dispara uma exceção de hardware `CUDA_ERROR_MISALIGNED_ADDRESS` se o ponteiro não estiver alinhado em 16 bytes (`addr % 16 != 0`). Ao lidar com deslocamentos arbitrários de tensores (ex.: linhas fatiadas de *batch* onde `N` é ímpar), *kernels* de produção usam um prólogo escalar até a primeira fronteira de 16 bytes, um laço principal `uint4` e um epílogo escalar/predicado — ou contam com o compilador do *Triton*, que emite automaticamente `LDG.E.128` quando `BLOCK_N` e ponteiros base satisfazem o alinhamento, recuando para `LDG.E.64` / `LDG.E.32` quando necessário.

---

## 6. Pressão de Registradores e *Spilling* para *Local Memory*

Registradores são a camada de armazenamento mais rápida de uma GPU (**0 ciclo de latência de acesso** via codificação direta do operando na instrução, ~80+ TB/s de largura de banda agregada por GPU). No *Ampere* (A100) e *Hopper* (H100), cada *SM* abriga um ***Register File* de 256 KB** consistindo de **65.536 registradores de 32 bits**, compartilhados dinamicamente entre todos os *warps* ativos residentes naquele *SM*, com um teto arquitetural rígido de **255 registradores por *thread***.

### Matemática de *Occupancy* a partir da Pressão de Registradores

Suponha que um *kernel* compile para $R_{\text{thread}}$ registradores de 32 bits por *thread*, e cada *CTA* lance $W_{\text{CTA}}$ *warps* ($32 \cdot W_{\text{CTA}}$ *threads*). O hardware aloca registradores por *warp* (arredondado para cima até a granularidade de alocação, ex.: 256 registradores/*warp* no *Hopper*):

$$\text{Máximo de Warps Ativos por SM} = \left\lfloor \frac{65,536}{R_{\text{thread}} \times 32} \right\rfloor$$

* $R_{\text{thread}} = 32 \implies 65536 / 1024 = 64$ *warps*/*SM* (**100% de *occupancy* teórico** na H100).
* $R_{\text{thread}} = 64 \implies 65536 / 2048 = 32$ *warps*/*SM* (**50% de *occupancy***).
* $R_{\text{thread}} = 128 \implies 65536 / 4096 = 16$ *warps*/*SM* (**25% de *occupancy***).
* $R_{\text{thread}} = 255 \implies 65536 / 8192 = 8$ *warps*/*SM* (**12.5% de *occupancy***, máx. 1 *CTA* de 8 *warps*/*SM*).

### Assassino Silencioso de Desempenho: *Register Spilling* para *Local Memory*

O que acontece quando um *kernel* agressivamente desenrolado (*unrolled*) (ex.: um *tile* acumulador superdimensionado de *FlashAttention* `BLOCK_M=128, BLOCK_N=128` em *FP32*, que armazena 16.384 *floats* distribuídos entre as *threads* do *CTA*) requer **mais de 255 registradores por *thread*** (ou excede o limite forçado por `__launch_bounds__` / `-maxrregcount`)? O *register file* privado de cada *thread* é fisicamente limitado a 255 *slots* de 32 bits, então qualquer variável intermediária viva que não caiba precisa ser despejada.

O compilador `ptxas` faz ***spill*** das variáveis vivas excedentes para ***CUDA Local Memory* (instruções `LDL` / `STL`)**. Apesar do nome tranquilizador *"Local"*, a ***Local Memory* reside fisicamente na *HBM* *off-chip*** (em *cache* L1/L2, com endereçamento intercalado por *thread*)!

**Por que o *spilling* destrói a latência de inferência:**
1. Toda leitura/escrita de registrador que sofreu *spill* converte um operando de 0 ciclo em uma instrução de memória `LDL`/`STL`.
2. Se o conjunto de trabalho exceder o minúsculo *cache* L1/L2 ou disparar despejos, os *spills* geram **tráfego extra de leitura/escrita na *HBM***, roubando largura de banda diretamente dos pesos do modelo e do *KV cache*!
3. Você pode detectar *spilling* imediatamente em tempo de compilação via `nvcc --ptxas-options=-v` (`spill stores`, `spill loads` > 0 bytes) ou no *Triton* via `kernel.asm["ptx"]` / *Nsight Compute* (tráfego `lmem`).

---

## 7. *Prefetching* Assíncrono *Global-to-Shared* (`cp.async` e *Pipelining* Multiestágio)

Antes do *Ampere* (SM80), mover um *tile* da *HBM* para a *Shared Memory* exigia dois passos separados através do ***Register File***:
1. `LDG` (*HBM* -> Registradores) — consome registradores e trava o *warp* até a *HBM* responder.
2. `STS` (Registradores -> *SRAM*) — queima ciclos extras de emissão.

### *Bypass* de Hardware `cp.async` do *Ampere* e *TMA* do *Hopper*

O *Ampere* introduziu `cp.async` (`cp.async.ca.shared.global` / `cp.async.cg.shared.global`), permitindo que um *warp* dispare uma **cópia assíncrona direta estilo *DMA* `HBM -> L2 -> SRAM`**, contornando completamente o *Register File* do *SM*!

* **Zero pegada de registradores** para transferências de *tiles* em voo.
* **Execução não bloqueante:** O *warp* emite `cp.async` para o *tile* $k+1$, marca o *batch* com `cp.async.commit_group` e continua imediatamente executando matemática (`mma.sync` / `FMA`) no *tile* $k$ que já está na *SRAM*.
* **Espera seletiva:** `cp.async.wait_group N` pausa o *warp* apenas se mais de $N$ grupos assíncronos submetidos permanecerem inacabados (`wait_group 0` espera todos; `wait_group 1` espera até que todos exceto o 1 grupo mais recente tenham terminado).

No ***Hopper* (SM90)**, o ***Tensor Memory Accelerator* (*TMA*)** (`cp.async.bulk.tensor`) leva isso além: uma **única *thread*** em um *warpgroup* emite uma instrução de descritor *TMA* para transferir um *tile* multidimensional inteiro (até dezenas de KB) com limitação de fronteiras computada em hardware, *XOR swizzling* automático e sinalização de conclusão por `mbarrier` — liberando todas as outras *threads* para computar.

### Matemática de *Software Pipelining* Multiestágio (`num_stages = S`)

Para ocultar completamente a latência de ida e volta da *HBM* $L_{\text{HBM}}$ (em ciclos) atrás da duração da computação do *tile* $T_{\text{compute}}$ (ciclos por *K-tile*), alocamos um *ring buffer* circular de $S$ estágios na *Shared Memory*:

$$S \ge 1 + \left\lceil \frac{L_{\text{HBM}}}{T_{\text{compute}}} \right\rceil$$

* **Prólogo:** Emita `cp.async` para os estágios $0, 1, \dots, S-2$ à frente do laço principal.
* **Iteração em estado estacionário $k$:**
  1. `cp.async.wait_group (S - 2)` -> garante que o *tile* $k$ chegou no *buffer* de *SRAM* `k % S`.
  2. `__syncthreads()` -> garante que todos os *warps* vejam o *tile* $k$ antes de ler.
  3. Compute *Tensor Core MMA* no estágio `k % S` da *SRAM* **concorrentemente** enquanto o *DMA* de hardware transmite o *tile* $k + S - 1$ para o estágio `(k + S - 1) % S` da *SRAM*!

### Linha do Tempo de *Software Pipelining* *Double-Buffered* (`S = 2`) e Multiestágio

```mermaid
sequenceDiagram
    participant Warp as "Warp / Tensor Cores"
    participant SRAM as "SRAM Ring Buffer (Estágio 0, Estágio 1)"
    participant DMA as "Motor cp.async / TMA"
    participant HBM as "Memória Global HBM3"

    Note over Warp,HBM: "Prólogo: Prefetch do Tile 0 para o Estágio 0"
    Warp->>DMA: "cp.async(Tile 0 -> Estágio 0) + commit_group"
    DMA->>HBM: "Ler Tile 0 (DMA Assíncrono, contorna registradores)"
    Warp->>DMA: "cp.async.wait_group 0 + bar.sync"
    HBM-->>SRAM: "Tile 0 chega no Estágio 0"

    Note over Warp,HBM: "Estado Estacionário: Sobrepor Load(k+1) com Compute(k)"
    Warp->>DMA: "cp.async(Tile 1 -> Estágio 1) + commit_group"
    par "Execução Concorrente em Hardware"
        DMA->>HBM: "Ler Tile 1 da HBM para o Estágio 1 da SRAM"
    and
        Warp->>SRAM: "Carregar fragmentos do Tile 0 (ldmatrix) -> Executar MMA(Tile 0)"
    end
    Warp->>DMA: "cp.async.wait_group 0 + bar.sync"
    HBM-->>SRAM: "Tile 1 pronto no Estágio 1"

    Warp->>DMA: "cp.async(Tile 2 -> Estágio 0) + commit_group"
    par "Execução Concorrente em Hardware"
        DMA->>HBM: "Ler Tile 2 da HBM para o Estágio 0 da SRAM"
    and
        Warp->>SRAM: "Carregar fragmentos do Tile 1 -> Executar MMA(Tile 1)"
    end
```

---

## Navegação

* **Anterior:** [01 — Modelo de Programação *Triton*](./01-triton-programming-model.md)
* **Índice:** [Visão Geral do Estágio 8](./README.md)
* **Próximo:** [03 — *Operator Fusion* e *CUDA Graphs*](./03-operator-fusion-and-cuda-graphs.md)