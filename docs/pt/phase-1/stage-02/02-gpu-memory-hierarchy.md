# 02 — Hierarquia de Memória da GPU

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [01 — Hierarquia de Execução CUDA](./01-cuda-execution-hierarchy.md) | Próximo: [03 — Unidades de Computação: CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md)

---

Este documento mapeia cada nível de armazenamento dentro de uma GPU NVIDIA, desde registradores ultrarrápidos por *thread* até a *High Bandwidth Memory* fora do chip, e explica como o *layout* de dados e os padrões de acesso governam a largura de banda no mundo real. Dominar esses níveis é crítico porque o desempenho da inferência de *LLM* é frequentemente limitado pela rapidez com que os bytes se movem e não pela rapidez com que as unidades aritméticas computam.

## Conceitos e Terminologia Central

Cada termo técnico, sigla, componente de hardware e conceito de inferência usado neste guia é definido abaixo em ordem de dependência:

* **GPU, SM (*Streaming Multiprocessor*), *Thread*, *Warp* e CTA (*Thread Block*):** Uma **GPU** contém dezenas de complexos de processamento independentes chamados **SMs** (ex.: 132 SMs em uma H100). Uma *Thread* é um único fluxo de execução; um *Warp* é um grupo de hardware de 32 *threads* executando juntas; um **CTA (*Cooperative Thread Array*)**, ou *Thread Block*, é um grupo de *warps* rodando em um SM.
* **TFLOPS, TB/s e FMA:** **TFLOPS** significa trilhões de operações de ponto flutuante por segundo; **TB/s** significa terabytes por segundo. **FMA (*Fused Multiply-Add*)** é uma única instrução computando $a \times b + c$.
* ***CUDA Core*, *Tensor Core* e GEMM:** *CUDA Cores* são *pipelines* matemáticos escalares em um SM; *Tensor Cores* são unidades de hardware especializadas que multiplicam *tiles* inteiros de matrizes em uma instrução. **GEMM** (*General Matrix Multiply*) é a multiplicação densa matriz-matriz.
* **Tipos Numéricos (`float`, `float2`, `float4`, `double`, FP16):** **`float`** é ponto flutuante de 32 bits (4 bytes); **`float2`** e **`float4`** são vetores empacotados de *floats* de 64 bits (8 bytes) e 128 bits (16 bytes); **`double`** é ponto flutuante de 64 bits (8 bytes); **FP16** é ponto flutuante de meia precisão de 16 bits (2 bytes).
* **SRAM *On-Chip* vs. DRAM / HBM Fora do *Die* (HBM2e, HBM3, HBM3e):** **SRAM** (*Static Random-Access Memory*) é memória rápida construída diretamente no *die* de computação da GPU. **DRAM** (*Dynamic Random-Access Memory*) é memória fora do *die* mais densa e mais lenta. **HBM** (*High Bandwidth Memory* — gerações **HBM2e**, **HBM3**, **HBM3e**) empilha múltiplos *dies* DRAM verticalmente sobre um *silicon interposer* (uma ponte de silício de alta densidade) ao lado do *die* da GPU, conectados por fios verticais microscópicos chamados **TSVs (*Through-Silicon Vias*)**.
* ***Register File* (RF) e *Operand Collector*:** O *Register File* é o reservatório por SM de registradores de 32 bits (`R0..R254`, com `RZ` fixado em zero), o armazenamento *on-chip* mais rápido. Um *Operand Collector* é um *buffer* de *staging* em hardware que reúne valores de registradores-fonte ao longo de ciclos quando os operandos de uma instrução residem no mesmo *bank* físico de registradores.
* ***Local Memory* e *Register Spilling*:** *Local Memory* é armazenamento privado de transbordo por *thread* que reside fisicamente na **HBM fora do chip** (com cache em L1/L2), *não* em SRAM *on-chip*. Quando um *kernel* excede seu orçamento de registradores (definido por `__launch_bounds__` ou `-maxrregcount`) ou usa *arrays* locais indexados dinamicamente, o compilador faz *spill* de registradores para a *Local Memory* (instruções `LDL` / `STL`).
* ***Shared Memory* (SMEM), Cache de Dados L1, Cache L2 e *Carveout* Unificado:** Cada SM tem um reservatório SRAM unificado particionado dinamicamente (via `cudaFuncAttributePreferredSharedMemoryCarveout`) entre *Shared Memory* gerenciada pelo programador (**`__shared__`**, acessada via `LDS`/`STS`) e **Cache de Dados L1** gerenciada por hardware. A **Cache L2** é uma cache *on-chip* maior compartilhada entre todos os SMs através de uma *crossbar*, suportando *L2 Persistence* (`cudaAccessPolicyWindow` / `cudaAccessPropertyPersisting`) para fixar dados quentes. **DSMEM (*Distributed Shared Memory*)** permite que CTAs em um *Thread Block Cluster* da Hopper acessem a SMEM uns dos outros.
* ***Global Memory* e UVA (*Unified Virtual Addressing*):** *Global Memory* é o reservatório principal de HBM da GPU compartilhado por todos os SMs. **UVA** fornece um único espaço de endereços virtuais unificado entre a memória da CPU do *host* e a memória do *device* GPU.
* **Banco SRAM (*Bank*), *Bank Conflict*, *Broadcast* e *Multicast*:** A *Shared Memory* é dividida em **32 *banks* SRAM independentes de 4 bytes**. Um *Bank Conflict* ocorre quando duas ou mais *threads* em um *warp* acessam palavras *diferentes* de 4 bytes que mapeiam para o *mesmo bank*, forçando o hardware a serializar a requisição em $N$ fases de repetição (causando `stall_short_scoreboard`). Se múltiplas *threads* leem *exatamente a mesma* palavra de 4 bytes, o hardware realiza um *Broadcast* livre de conflito (todas as 32 *threads*) ou *Multicast* (um subconjunto de *threads*).
* ***Padding*, *XOR Swizzling*, CUTLASS, TMA, `cp.async` e `ldmatrix`:** Técnicas para evitar *bank conflicts* ao transpor ou dividir dados em *tiles*. *Padding* adiciona colunas fictícias; *XOR Swizzling* (`Swizzle<B, M, S>`, usado na biblioteca de álgebra linear **CUTLASS** da NVIDIA) permuta mapeamentos de *banks* usando XOR bit a bit mantendo as formas em potência de 2 exigidas pelo **TMA** (motor DMA *Tensor Memory Accelerator* da Hopper), **`cp.async`** (cópia assíncrona global-para-SMEM da Ampere) e **`ldmatrix`** (carga matricial livre de *bank conflict* da SMEM para registradores).
* ***Pseudo-Channels* e Ativação de Linha DRAM (`tRCD`, `tCAS`, `tRP`):** Cada *stack* HBM expõe um barramento largo dividido em *pseudo-channels* independentes. Ler a DRAM exige ativar uma linha (`tRCD`), ler a coluna (`tCAS`) e pré-carregar (`tRP`), levando centenas de ciclos de GPU.
* **LSU (*Load/Store Unit*), *Memory Coalescing*, *Cache Line* de 128B e Setor de 32B:** A **LSU** executa cargas globais (`LDG`) e escritas (`STG`). *Coalescing* mescla 32 endereços por *thread* em um *warp* no número mínimo de transações de memória. Caches L1/L2 usam ***cache lines* de 128 bytes** divididas em quatro **setores de 32 bytes**; em um *miss* (ou carga `.cg` que contorna a L1), apenas os setores de 32B tocados são buscados.
* **Termos de Inferência de LLMs e *Profiling*:** *KV Cache* armazena tensores *Key/Value* de *tokens* anteriores; *MoE* (*Mixture-of-Experts*) usa um roteador para selecionar sub-redes; **RMSNorm**, **RoPE** e **Desquantização Quantizada** são operações *elementwise*/normalização comuns; **FlashAttention** e **PagedAttention** mantêm matrizes de pontuação de atenção ($S = QK^T$) na SRAM/registradores para evitar idas e vindas à HBM. **`ptxas --verbose`** e **Nsight Compute (`ncu`)** (`l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`) diagnosticam *spills* e eficiência de setores.

---

## 1. Visão Geral dos Níveis de Memória: Capacidade, Largura de Banda e Latência

No PyTorch, chamar `tensor.cuda()` aloca memória na **HBM (*Global Memory*)** — por exemplo, os 80 GB de capacidade anunciados em uma H100. Contudo, as unidades aritméticas de uma GPU não conseguem operar diretamente na HBM. Cada elemento de `A` e `B` em `torch.matmul(A, B)` precisa viajar da HBM fora do chip, através da cache L2 compartilhada, para dentro da SRAM *on-chip* ou do *Register File* do SM, e voltar para fora novamente.

Isso torna uma GPU fundamentalmente um **motor de *throughput* faminto por largura de banda**. Enquanto uma NVIDIA H100 SXM5 entrega $989\text{ TFLOPS}$ (FP16) e uma H200 entrega $4{,}8\text{ TB/s}$ de largura de banda HBM3e, mover um único elemento de tensor da HBM para um *Tensor Core* custa aproximadamente **$100\times$ mais energia e $100\times$ mais latência** do que realizar um FMA em dados que já estão sentados em registradores ou *Shared Memory*. Otimizar a inferência de *LLM* portanto gira em torno de manter dados nos níveis de memória mais rápidos e próximos (Registradores e SMEM) e minimizar idas e vindas à HBM.

| Nível de Memória | Escopo | Localização | Capacidade Típica (A100 / H100 / B200) | Largura de Banda (Por SM ou Agregada) | Latência de Acesso |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***Register File* (RF)** | Privado por *thread* | SRAM no SM | **256 KB / SM** ($65.536 \times 32\text{-bit}$) | $\sim 128+$ TB/s agregados ($\sim 1+$ TB/s/SM) | $\sim 0$–$2$ ciclos (*operand collector*) |
| ***Shared Memory* (SRAM)** | Bloco / *Cluster* (`DSMEM`) | SRAM Unificada no SM | Até **164 KB** (A100) / **228 KB** (H100, B200) / SM | **128 B/ciclo/SM** ($\sim 30+$ TB/s agregados) | $\sim 20$–$30$ ciclos |
| **Cache de Dados L1** | Local do SM | SRAM Unificada no SM | Restante de **192 KB** (A100) / **256 KB** (H100, B200) | Compartilhada com SMEM (128 B/ciclo/SM) | $\sim 30$–$40$ ciclos |
| **Cache L2** | Todo o dispositivo (todos os SMs) | *Crossbar On-Die* Compartilhada | **40 MB** (A100) / **50 MB** (H100) / **126 MB** (B200) | $\sim 12$ TB/s (H100) | $\sim 150$–$250$ ciclos |
| ***Global Memory* (HBM3 / HBM3e)** | Todo o dispositivo + *Host* (UVA) | DRAM empilhada em 3D fora do *die* | **80 GB** (A100/H100) / **141 GB** (H200) / **192 GB** (B200) | **2,0** (A100) / **3,35** (H100) / **4,8** (H200) / **8,0 TB/s** (B200) | $\sim 350$–$500+$ ciclos ($\sim 200$–$400\text{ ns}$) |
| ***Local Memory*** | Privado por *thread* (*Spill*) | Fisicamente na **HBM** (cache em L1/L2) | Alocada na pilha por *thread* | Limitada pela HBM | $\sim 30$–$500$ ciclos |

```mermaid
flowchart TD
    subgraph SM0["Streaming Multiprocessor 0 (H100: 132 SMs no total)"]
        TC["Tensor Cores e CUDA Cores"]
        RF["Register File: 256 KB / SM (65.536 x regs 32-bit, ~0-2 ciclos)"]
        UNIFIED["Pool Unificado de 256 KB SRAM On-Chip"]
        SMEM["Shared Memory: até 228 KB (32 Banks x 4B/ciclo, ~25 ciclos)"]
        L1["Cache de Dados L1 + Cache de Textura (~32 ciclos)"]
        TC <-->|"Operand Collectors"| RF
        RF <-->|"LDS / STS / ldmatrix / wgmma"| SMEM
        RF <-->|"LDG / STG (Setores de 32B)"| L1
        UNIFIED --- SMEM
        UNIFIED --- L1
    end

    subgraph L2_TIER["Crossbar Compartilhada em Todo o Dispositivo"]
        L2["Cache L2: 50 MB (H100) / 126 MB (B200) (~200 ciclos, lines 128B / setores 32B)"]
    end

    subgraph HBM_TIER["Memória Empilhada em 3D Fora do Die (Interposer)"]
        HBM["Stacks HBM3 / HBM3e: 80-192 GB (3,35 - 8,0 TB/s, ~400 ciclos)"]
    end

    SMEM <-->|"TMA / cp.async (Contorna L1)"| L2
    L1 <-->|"Misses de Setores 32B"| L2
    L2 <-->|"Controladores de Memória (Pseudo-Channels 64-bit)"| HBM
```

---

## 2. Registradores por *Thread* e *Local Memory Spilling*

O ***Register File* (RF)** é o armazenamento *on-chip* mais rápido e maior por SM: **$65.536$ registradores de 32 bits ($256\text{ KB}$)** em Volta, Ampere, Ada, Hopper e Blackwell, dividido igualmente entre as 4 sub-partições do SM ($16.384$ registradores por sub-partição).

### Mecânica Arquitetural
* **Limite por *Thread*:** Uma *thread* individual pode endereçar no máximo **255 registradores de 32 bits** (`R0..R254`, com `RZ` fixado em zero). Guardar um ponteiro de 64 bits (`uint64_t`) ou `double` consome **2 registradores consecutivos de 32 bits** (`R4:R5`).
* **Granularidade de Alocação:** Registradores não são alocados byte a byte. Na Hopper/Ampere, registradores são alocados por *warp* em múltiplos de **256 registradores** (isto é, múltiplos de $8$ registradores por *thread* através de $32$ *threads*). Assim, usar $33$ registradores/*thread* arredonda para cima para $40$ registradores/*thread* no nível do *warp*!
* ***Register Bank Conflicts*:** Fisicamente, o *register file* possui *banks* (ex.: 2 ou 4 *banks* com portas de 128 bits/64 bits por sub-partição). Quando uma instrução como `FFMA R4, R0, R1, R2` precisa de 3 operandos-fonte em um único ciclo, um *Operand Collector* armazena operandos ao longo de ciclos caso múltiplos registradores-fonte residam no mesmo *bank* físico de RF. O compilador escalona atribuições de registradores para minimizar *RF bank conflicts*.

### *Local Memory* e *Register Spilling*
Quando um *kernel* usa *arrays* locais à *thread* que não podem ser indexados em tempo de compilação (indexação dinâmica como `float acc[8]; acc[i] = ...`, onde o compilador não consegue mapear `acc[i]` para um nome fixo de registrador) ou excede o orçamento de registradores (seja $> 255$ registradores ou limitado via `__launch_bounds__(maxThreadsPerBlock, minBlocksPerSm)` / `-maxrregcount=N`), o compilador faz ***spill* de registradores para a *Local Memory*** (instruções `LDL` / `STL`). Como registradores são compartimentos finitos de hardware *on-chip*, o *spilling* é o equivalente na GPU ao Python ficar sem RAM e fazer *swap* para disco — exceto que aqui, "disco" é a HBM fora do chip.

> **Aviso Crítico:** Memória "Local" é um escopo lógico, *não* uma memória física rápida! Ela reside na **HBM3/HBM3e fora do chip** (embora armazenada em cache em L1/L2). Em um *kernel* pesado em registradores como FlashAttention ou GEMM quantizado, um *register spilling* acidental injeta milhares de bytes extras de `STL`/`LDL` em L1/L2/HBM, destruindo tanto o *throughput* aritmético quanto a largura de banda de memória. Inspecione sempre `ptxas --verbose` (`used N registers, M bytes lmem`) ou Nsight Compute (`l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum`).

---

## 3. *Shared Memory* (SRAM), Particionamento L1 e *Bank Conflicts*

Cada SM contém um reservatório unificado de SRAM *on-chip* (**192 KB** na A100, **256 KB** na H100 e B200) compartilhado dinamicamente entre a **Cache de Dados L1** e a ***Shared Memory* (`__shared__`)** gerenciada pelo programador.

### Particionamento Unificado L1/SMEM
No lançamento do *kernel*, o CUDA configura a divisão via `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout_pct)`:
* Na **H100 (256 KB no total)**: Alocações suportadas de *Shared Memory* por CTA chegam a até **228 KB** (os 28 KB restantes servem à cache L1/TMA/metadados reservados). *Carveouts* válidos de SMEM incluem `0`, `8`, `16`, `32`, `64`, `100`, `132`, `164`, `196`, `228` KB.
* Escolher um *tile* de SMEM maior (ex.: 164 KB para *tiles* $Q/K/V$ em *double-buffer* do FlashAttention-3) encolhe a cache L1 para 92 KB — o que é ótimo quando o reuso de dados é gerenciado explicitamente na SRAM em vez de depender de *caching* em L1 por hardware.

### Arquitetura de 32 *Banks* e Matemática de *Bank Conflict*
Para entregar 128 bytes por ciclo para 32 *threads* simultaneamente sem construir uma célula de memória impossivelmente cara de 32 portas, a *Shared Memory* é fisicamente organizada em **32 *banks* SRAM independentes**, cada um com **4 bytes (32 bits) de largura** e capaz de atender uma leitura ou escrita de 32 bits por ciclo de *clock* (exatamente como 32 caixas de pagamento separados em um supermercado). Palavras sucessivas de 32 bits mapeiam em *round-robin* pelos 32 *banks*:

$$\text{bank\_id}(\text{byte\_addr}) = \left\lfloor \frac{\text{byte\_addr}}{4} \right\rfloor \bmod 32$$

A largura de banda total de SMEM livre de conflitos por SM é:

$$32 \text{ banks} \times 4 \text{ bytes/ciclo} = \mathbf{128\text{ bytes/ciclo por SM}}$$

A $1{,}83\text{ GHz}$ em uma H100 (132 SMs), a largura de banda agregada de SMEM pelo chip ultrapassa **$30{,}9\text{ TB/s}$** ($\sim 9{,}2\times$ maior que a HBM3!).

#### Regras de Conflito vs. *Broadcast* vs. *Multicast*
Quando um *warp* emite uma instrução de *Shared Memory* (`LDS` / `STS`):
1. **Livre de Conflito (1 transação):** Toda *thread* ativa acessa um *bank* **diferente** (ex.: `smem[tid]` $\to$ *thread* $i$ atinge *bank* $i$).
2. ***Broadcast* (1 transação, 0 penalidade):** Múltiplas *threads* leem **exatamente o mesmo endereço de palavra de 4 bytes** (ex.: todas as 32 *threads* leem `smem[0]`). O *bank* atende a palavra uma vez e a transmite pela *crossbar* para todas as *lanes* requisitantes. (Um subconjunto de *threads* lendo a mesma palavra é um *multicast*, também livre de conflito).
3. ***Bank Conflict* de $N$ Vias ($N$ transações serializadas):** Duas ou mais *threads* acessam **palavras diferentes de 4 bytes** que mapeiam para o **mesmo *bank*** (ex.: `smem[tid * 2]` onde a *thread* $0$ atinge `palavra 0 -> bank 0` e a *thread* $16$ atinge `palavra 32 -> bank 0`). O hardware divide a requisição do *warp* em $N$ fases de repetição livres de conflito, dividindo a largura de banda efetiva da SMEM por $N$ e aumentando `stall_short_scoreboard`.
   * **Pior Caso (conflito de 32 vias):** Salto (*stride*) de $32$ *floats* ($128$ bytes): `smem[tid * 32]`. Todas as $32$ *threads* atingem o Bank $0$ em $32$ linhas distintas $\to$ **serialização de $32\times$**!

#### Acessos Largos (`LDS.64` / `LDS.128`)
Quando *threads* carregam vetores de 64 bits (`float2`) ou 128 bits (`float4`) da SMEM, o hardware divide o *warp* em **duas fases de 16 *threads*** (`LDS.64`) ou **quatro fases de 8 *threads*** (`LDS.128`), porque $16 \times 8\text{ B} = 128\text{ B}$ (largura total de 32 *banks*) e $8 \times 16\text{ B} = 128\text{ B}$. Um *bank conflict* ocorre apenas se duas *threads* *dentro da mesma fase* colidirem no mesmo *bank*.

### Eliminando *Bank Conflicts*: *Padding* vs. *XOR Swizzling*
Considere transpor ou ler colunas de um *tile* `float` de $32 \times 32$ `tile[row][col]` na *Shared Memory*:
* **Ingênuo (`tile[32][32]`):** Acesso por linha `tile[0][tid]` é livre de conflitos, mas acesso por coluna `tile[tid][0]` atinge `word_idx = tid * 32` $\to$ ***bank conflict* de 32 vias**.
* ***Padding* (`tile[32][33]`):** Adicionar 1 coluna fictícia desloca o *stride* da linha para $33$ palavras. Agora `tile[tid][0]` atinge `(tid * 33) % 32 = tid` $\to$ **0 *bank conflicts*!** Desvantagem: desperdiça ~3% de SRAM e quebra o alinhamento de 128 bits para `TMA` / `cp.async.cg`.
* ***XOR Swizzling* (CUTLASS / FlashAttention `Swizzle<B, M, S>`):** Mantém uma forma limpa em potência de 2 (`32 x 32` ou `64 x 64` FP16) exigida por TMA e `ldmatrix`, e faz XOR dos bits superiores da linha nos bits de *bank* da coluna:
  $$\text{phys\_col} = \text{col} \oplus (\text{row} \bmod 8)$$
  Cada linha permuta seu mapeamento de *banks* de forma limpa, garantindo **0 *bank conflicts*** tanto nas escritas por linha (vindas da HBM/TMA) quanto nas leituras por coluna/*tile* (para dentro dos *Tensor Cores*) com zero SRAM desperdiçada.

---

## 4. Persistência na Cache L2 e Física de HBM3 / HBM3e

### Cache L2 em Todo o Dispositivo
Diferente da L1 (privada por SM), a **Cache L2** é coerente e compartilhada entre **todos os SMs** via uma *crossbar on-chip* (dividida em duas partições na Ampere/Hopper conectadas por uma ponte interna na velocidade do NVLink):
* **Capacidades:** **40 MB** (A100), **50 MB** (H100/H200), **126 MB** (B200).
* **Controle de Residência da Cache L2 (Ampere+):** Usando `cudaStreamSetAttribute` com `cudaAccessPolicyWindow`, *kernels* podem designar uma região quente de memória (ex.: uma pequena tabela de *embeddings*, pesos do roteador MoE ou páginas ativas de prefixo KV) como `cudaAccessPropertyPersisting` (até ~30 MB na H100), impedindo que leituras em *streaming* de matrizes de pesos massivas despejem metadados quentes da L2.

### Arquitetura HBM3 e HBM3e
A *High Bandwidth Memory* (HBM) atinge terabytes/segundo substituindo longas trilhas de *PCB* fora do chip (GDDR) por ***dies* DRAM empilhados em 3D** ligados diretamente sobre um *silicon interposer* bem ao lado do *die* de computação da GPU via **TSVs (*Through-Silicon Vias*)**:

| GPU | Tecnologia de Memória | *Stacks* Ativos | Largura Total do Barramento | *Clock* / Velocidade por Pino | Largura de Banda de Pico | Capacidade |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **A100 SXM4 (80GB)** | HBM2e | $5$ *stacks* | $5120\text{-bit}$ | $3{,}2\text{ Gbps/pino}$ | **$2{,}039\text{ TB/s}$** | $80\text{ GB}$ |
| **H100 SXM5** | HBM3 | $5$ *stacks* | $5120\text{-bit}$ | $5{,}24\text{ Gbps/pino}$ | **$3{,}35\text{ TB/s}$** | $80\text{ GB}$ |
| **H200 SXM** | HBM3e | $6$ *stacks* | $6144\text{-bit}$ | $6{,}25\text{ Gbps/pino}$ | **$4{,}80\text{ TB/s}$** | $141\text{ GB}$ |
| **B200 SXM** | HBM3e | $8$ *stacks* | $8192\text{-bit}$ | $8{,}00\text{ Gbps/pino}$ | **$8{,}00\text{ TB/s}$** | $192\text{ GB}$ |

**Fórmula da Largura de Banda de Pico:**

$$\text{BW}_{\text{peak}} = \frac{\text{Largura do Barramento (bits)}}{8} \times \text{Taxa de Dados (Transferências/seg/pino)}$$

Para H100: $(5120 / 8) \times 5{,}24 \times 10^9 \approx 3{,}35\text{ TB/s}$. Para B200: $(8192 / 8) \times 8{,}0 \times 10^9 = 8{,}192 \approx 8{,}0\text{ TB/s}$ (efetivo após calibração de protocolo/*clock*).

Cada *stack* HBM3 expõe uma **interface de 1024 bits** dividida em **16 *pseudo-channels* independentes de 64 bits** (ou 32 *pseudo-channels* de 32 bits na HBM3). Como a ativação de linha da DRAM (`tRCD` + `tCAS` + `tRP`) leva dezenas de nanossegundos ($\sim 100$–$400+$ ciclos de GPU incluindo travessia da *crossbar*), uma única *thread* esperando pela HBM trava indefinidamente. A largura de banda da HBM só é saturada quando milhares de requisições concorrentes de 32 bytes mantêm todos os $5 \times 16 = 80+$ *pseudo-channels* continuamente em *pipeline*.

---

## 5. *Coalescing* de Acesso à Memória e Transações de 32B / 128B

No PyTorch, você ouve frequentemente que chamar `.contiguous()` antes de um *kernel* ou evitar visões `.transpose()` não contíguas torna operações drasticamente mais rápidas. A razão física é o ***memory coalescing***.

Quando um *warp* de 32 *threads* executa uma carga de memória global (`LDG`) ou escrita (`STG`), a *Load/Store Unit* (LSU) dentro do SM inspeciona todos os 32 endereços por *thread* e faz ***coalesce*** (mescla) deles no número mínimo de transações de memória em hardware. Se 32 *threads* leem 32 *floats* adjacentes de 4 bytes (`x[0]` até `x[31]`), o hardware busca um único bloco de 128 bytes em uma viagem. Se essas 32 *threads* leem elementos espaçados longe uns dos outros (ex.: descendo uma coluna de um tensor *row-major*), o hardware precisa emitir 32 buscas de memória separadas, desperdiçando a maior parte dos bytes transferidos em cada viagem.

### *Cache Lines* de 128 Bytes vs. Setores de 32 Bytes
GPUs NVIDIA modernas (Volta até Blackwell) organizam caches L1 e L2 com ***cache lines* de 128 bytes** subdivididas em **quatro setores de 32 bytes**:
* **Comportamento da Cache L1:** A alocação de *tag* é de 128 bytes, **a busca de setor é de 32 bytes**. Em um *L1 miss* (ou carga `.cg` sem *caching* que contorna a L1), o SM solicita apenas os **setores específicos de 32 bytes** tocados pelo *warp* da L2/HBM! (Kepler/Maxwell legadas buscavam *lines* cheias de 128B mesmo em *misses* esparsos; Volta+ usa setores de 32B).
* **Granularidade de Rajada DRAM / L2:** Controladores HBM3 atendem setores de **32 bytes** (correspondendo a uma rajada de *pseudo-channel* de 64 bits de 4 batidas $\times$ 8 bytes = 32 bytes).

### Cenários Quantitativos de *Coalescing* (Carga de `float` de 32 bits = 4 Bytes/*Thread* = 128 Bytes/*Warp*)

1. **Caso A — *Unit-Stride* Alinhado (*Coalescing* Ótimo):**
   `val = A[tid]` onde `A` é alinhado a 128 bytes (`addr = base + 4 * tid`).
   * Endereços cobrem `[base, base + 127]`: **1 *cache line* (4 setores contíguos de 32B)**.
   * Bytes transferidos da L2/HBM: **$128\text{ B}$**. Bytes úteis: **$128\text{ B}$**.
   * **Eficiência de Barramento: $100\%$** ($1$ transação *coalesced*).

2. **Caso B — *Unit-Stride* Desalinhado:**
   `val = A[tid + 1]` onde `A` é alinhado a 128 bytes (`addr = base + 4 + 4 * tid`).
   * Endereços cobrem `[base + 4, base + 131]`: cruza uma fronteira de 128B para os primeiros 4 bytes do 5º setor!
   * Setores buscados: **$5 \times 32\text{ B} = 160\text{ B}$** transferidos para $128\text{ B}$ de dados úteis.
   * **Eficiência de Barramento: $128 / 160 = 80\%$**.

3. **Caso C — Acesso *Strided* (`stride = 32` *floats* = 128B):**
   Lendo uma coluna de uma matriz `[N, 32]` *row-major*: `val = M[tid * 32]`.
   * *Thread* $0$ lê `base + 0`; *Thread* $1$ lê `base + 128`; ... *Thread* $31$ lê `base + 3968`.
   * Cada *thread* atinge um **setor de 32 bytes distinto**!
   * Setores buscados: **$32 \times 32\text{ B} = 1024\text{ B}$** transferidos para apenas $128\text{ B}$ de dados úteis.
   * **Eficiência de Barramento: $128 / 1024 = 12{,}5\%$** (**$8\times$ de largura de banda HBM desperdiçada!**).

4. **Caso D — Cargas *Coalesced* Vetorizadas (`float4` / `LDG.E.128`):**
   Cada *thread* carrega $16\text{ B}$ (`float4`): $32 \times 16\text{ B} = 512\text{ B}$ por *warp* = **16 setores contíguos de 32B** (4 *cache lines*).
   * A eficiência de barramento permanece em **$100\%$**, enquanto a contagem de busca/emissão de instruções e a pressão na fila da LSU caem em **$4\times$** — vital em *kernels* *memory-bound* de RMSNorm, RoPE e desquantização quantizada.

```mermaid
sequenceDiagram
    autonumber
    participant Warp as "Warp (32 Threads)"
    participant LSU as "SM Load/Store Unit + L1"
    participant L2 as "Cache L2 e HBM3 (Setores de 32B)"
    participant SMEM as "Shared Memory (32 Banks x 4B)"

    Note over Warp,L2: Cenário 1: Carga Global Coalesced Unit-Stride (float A[tid])
    Warp->>LSU: LDG.E.32 para addr = base + 4*tid (alinhado a 128B)
    LSU->>LSU: Coalesce 32 endereços em 1 line (4 x setores de 32B)
    LSU->>L2: Requisitar 4 Setores (128B no total)
    L2-->>LSU: Retornar 128B (100 pct Eficiência de Barramento)
    LSU-->>Warp: Escrever 32 registradores

    Note over Warp,L2: Cenário 2: Carga Global Strided (float M[tid * 32])
    Warp->>LSU: LDG.E.32 para stride = 128B por thread
    LSU->>LSU: Falha no coalescing - 32 setores de 32B disjuntos
    LSU->>L2: Emitir 32 Requisições de Setor 32B separadas (1024B no total)
    L2-->>LSU: Retornar 1024B para 128B de dados úteis (12,5 pct Eficiência)
    LSU-->>Warp: Escrever 32 registradores (8x largura de banda HBM desperdiçada)

    Note over Warp,SMEM: Cenário 3: Bank Conflict de 2 Vias na Shared Memory (smem[tid * 2])
    Warp->>SMEM: LDS.32 addr = tid * 8 bytes (bank = (tid * 2) mod 32)
    Note over SMEM: Thread 0 e Thread 16 colidem no Bank 0 (linhas diferentes)
    SMEM-->>Warp: Fase de Replay 1 (Threads 0..15 atendidas, 16..31 travadas)
    SMEM-->>Warp: Fase de Replay 2 (Threads 16..31 atendidas, 2x latência)
```

---

## 6. Impacto Direto na Inferência de LLMs

* ***Layout* do *KV Cache* e *Coalescing*:** No PyTorch, a forma e ordenação de dimensões de um tensor (`[num_blocks, num_heads, head_dim, block_size]` vs. `[num_blocks, num_heads, block_size, head_dim]`) ditam quais elementos são fisicamente adjacentes na HBM. Colocar `head_dim = 128` como a dimensão mais interna (*stride-1*) garante que, quando um *warp* de 32 *threads* carrega o vetor *key/value* de um *token*, todas as 32 *threads* leiam endereços contíguos em uma única transação *coalesced* de 128/256 bytes. Colocar `block_size` como a dimensão mais interna força as *threads* lendo ao longo de `head_dim` a saltar por `block_size` elementos, transformando uma leitura *coalesced* em um espalhamento *strided* que joga fora $87{,}5\%$ da largura de banda HBM3e.
* **PagedAttention / FlashAttention:** A atenção padrão do PyTorch (`softmax(Q @ K.T) @ V`) materializa a matriz de pontuação de atenção $O(N^2)$ $S = QK^T$ na HBM, exigindo enormes escritas e leituras de memória. O FlashAttention evita escrever $S$ na HBM completamente — dividindo $Q, K, V$ em *tiles* na *Shared Memory* e mantendo os acumuladores correntes de *softmax* em **Registradores**, cortando o tráfego HBM em $5\times$–$20\times$ e mudando a atenção de *HBM-bound* para *Tensor-Core-bound*.

---

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [01 — Hierarquia de Execução CUDA](./01-cuda-execution-hierarchy.md) | Próximo: [03 — Unidades de Computação: CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md)
