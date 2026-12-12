# 01 — Hierarquia de Execução CUDA

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Próximo: [02 — Hierarquia de Memória da GPU](./02-gpu-memory-hierarchy.md)

---

Este documento explica como GPUs NVIDIA organizam e escalonam milhares de tarefas paralelas, desde o código que o programador escreve até o hardware de silício que o executa. Compreender essa hierarquia é essencial para diagnosticar por que a inferência de *Large Language Models* (*LLM*) trava ou deixa o hardware ocioso.

## Conceitos e Terminologia Central

Cada termo técnico, sigla, unidade de hardware e conceito de inferência usado neste guia é definido abaixo em ordem de dependência:

* **GPU (*Graphics Processing Unit*) e *Kernel*:** Uma **GPU** é um processador contendo milhares de *lanes* aritméticas simples projetadas para executar o mesmo programa sobre muitos elementos de dados simultaneamente. Um *kernel* é uma função escrita para executar em paralelo através de milhares de trabalhadores da GPU.
* ***Host* vs. *Device*:** O *host* é a CPU e sua memória principal do sistema (RAM); o *device* é a GPU e sua própria memória dedicada.
* **CUDA (*Compute Unified Device Architecture*) e CUDA C++:** Plataforma de computação paralela da NVIDIA e extensão da linguagem C++ usada para escrever, compilar e lançar *kernels* de GPU.
* **PTX ISA, `nvcc`, `ptxas` e SASS:** Uma **ISA** (*Instruction Set Architecture*) é o conjunto formal de instruções que um processador entende. **PTX** (*Parallel Thread Execution*) é a linguagem *assembly* virtual independente de hardware da NVIDIA. O compilador **`nvcc`** traduz CUDA C++ para PTX, e o montador **`ptxas`** compila PTX para **SASS** (*Streaming Assembler*), as instruções binárias reais de máquina executadas por um chip de GPU específico.
* ***Compute Capability* (`cc`):** Um número de versão (como `cc 9.0` para Hopper H100 ou `cc 7.0` para Volta) que identifica a geração de hardware e os recursos suportados por uma GPU NVIDIA.
* **SM (*Streaming Multiprocessor*) e GPC (*Graphics Processing Cluster*):** Um **SM** é um complexo de processamento independente e autocontido dentro de uma GPU (por exemplo, uma GPU H100 tem 132 SMs). Um **GPC** é um grupo de hardware de nível superior que agrupa múltiplos SMs juntos no chip de silício.
* **Registrador e *Register File*:** Um **registrador** é o compartimento de armazenamento *on-chip* mais rápido e menor, guardando um único valor de 32 bits diretamente dentro de um SM. O *Register File* é o reservatório de todos os registradores de 32 bits dentro de um SM (65.536 registradores por SM na H100).
* **SRAM, *Shared Memory* (SMEM), Cache L1/L2 e *Instruction Cache* (*I-cache*):** **SRAM** (*Static Random-Access Memory*) é memória ultrarrápida construída diretamente no silício do processador. Cada SM tem um reservatório SRAM compartilhado entre *Shared Memory* (**SMEM**, memória *scratchpad* rápida gerenciada explicitamente pelo programador) e a **Cache de Dados L1** (cache gerenciada por hardware para leituras recentes de dados). A **Cache L2** é uma cache *on-chip* maior compartilhada entre *todos* os SMs. A *Instruction Cache* (*I-cache*) armazena instruções SASS buscadas recentemente dentro de cada SM.
* ***Global Memory*, *Local Memory* e HBM3 (*High Bandwidth Memory 3*):** *Global Memory* é o reservatório principal de memória de grande capacidade da GPU acessível por todos os SMs, construído fisicamente com **HBM3** fora do chip (chips de memória empilhados em 3D). *Local Memory* é memória privada de transbordo por *thread* que também é armazenada fisicamente na HBM3 fora do chip (com cache em L1/L2).
* ***Thread*, *Thread Block* (CTA), *Grid* e *Stream*:**
  * Uma *Thread* é a menor unidade de execução: uma sequência independente de instruções com seu próprio índice de *thread* e registradores privados.
  * Um *Thread Block* — formalmente chamado de **CTA (*Cooperative Thread Array*)** em PTX — é um grupo de *threads* (até 1.024) que rodam juntas em um único SM e podem compartilhar SMEM e sincronizar.
  * Um *Grid* é a coleção inteira de *Thread Blocks* lançados por uma única chamada de *kernel* (`kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>`).
  * Uma *Stream* é uma fila ordenada de comandos da GPU (*kernels* e cópias de memória) que rodam sequencialmente uns em relação aos outros.
* ***Thread Block Cluster* e *Cooperative Grid Launch*:** Um *Thread Block Cluster* (Hopper+) é um grupo de CTAs com garantia de execução simultânea em SMs vizinhos para que possam coordenar diretamente. Um *cooperative grid launch* (`cudaLaunchCooperativeKernel`) é um modo especial de lançamento que permite que todos os CTAs em um *grid* sincronizem globalmente.
* ***GigaThread Engine*:** O distribuidor global de trabalho em hardware da GPU que atribui *Thread Blocks* (CTAs) de um *Grid* aos SMs com recursos livres suficientes.
* ***Warp*, *Lane* e *SM Sub-Partition*:** Um *Warp* é um grupo de hardware de **32 *threads* consecutivas** que executam juntas dentro de um SM. Cada posição de *thread* ($0 \dots 31$) dentro de um *warp* é uma *Lane*. Cada SM é dividido em 4 *SM Sub-Partitions* (*Processing Blocks*), cada uma com seu próprio *Warp Scheduler* (hardware que escolhe qual *warp* roda a seguir) e *Dispatch Unit* (hardware que envia a instrução para os *pipes* de execução).
* ***Program Counter* (PC), SIMD e SIMT:** Um *Program Counter* (*PC*) rastreia o endereço de memória da próxima instrução a executar. **SIMD** (*Single Instruction, Multiple Data*, usado em registradores vetoriais de CPU como `__m512`) empacota múltiplos escalares em um registrador vetorial largo sob um PC. **SIMT** (*Single Instruction, Multiple Thread*, usado em GPUs) permite aos programadores escrever código escalar para uma única *thread* enquanto o hardware agrupa 32 *threads* em um *warp* compartilhando busca e decodificação de instruções.
* **ALU, *CUDA Core*, FP32, INT32, *Tensor Core*, SFU, LSU e Fila MIO:**
  * **ALU** (*Arithmetic Logic Unit*) / *CUDA Core*: Circuitos de hardware que realizam matemática escalar e lógica (ex.: **FP32** = ponto flutuante de 32 bits; **INT32** = inteiro de 32 bits; `FFMA` = *fused multiply-add*; `FADD` = soma *float*; `ISETP` = comparação inteira; `BRA` = desvio).
  * *Tensor Core*: Uma unidade de hardware especializada em multiplicação de matrizes no SM.
  * **SFU (*Special Function Unit*):** Hardware dedicado à matemática transcendental como `exp2` (exponencial na base 2) e `rsqrt` (raiz quadrada recíproca).
  * **LSU (*Load/Store Unit*) e Fila MIO (*Memory Input/Output*):** A **LSU** executa leituras/escritas de memória (`LDG` = *load global*, `LDS` = *load shared*, `STS` = *store shared*, `ldmatrix` = carregar *tile* de matriz da SMEM). **MIO** é a fila FIFO (*first-in, first-out*) de hardware que alimenta SMEM, memória constante/textura e a SFU.
* ***Active Mask*, *Warp Divergence*, *Predication* e *Independent Thread Scheduling* (ITS):**
  * ***Active Mask* (`__activemask()`):** Uma *bitmask* de 32 bits mostrando quais das 32 *lanes* em um *warp* estão habilitadas para a instrução atual.
  * ***Warp Divergence*:** Ocorre quando *threads* no mesmo *warp* tomam caminhos diferentes em um desvio `if/else`.
  * ***Predication*:** Uma técnica sem desvios (*branchless*) onde cada *lane* define um registrador de predicado de 1 bit (`P0`) e executa ambos os caminhos suprimindo a escrita nos registradores nas *lanes* inativas.
  * **ITS (*Independent Thread Scheduling*):** Introduzido na Volta (`cc >= 7.0`), o ITS dá a cada *lane* seu próprio PC e pilha de chamadas para que *threads* divergidas possam intercalar e usar travas intra-*warp* (`atomicCAS` = *atomic compare-and-swap*) sem travar em *deadlock*, coordenadas via *Convergence Barriers* (`BSSY`/`BSYNC`) e primitivas *warp-sync* (`__shfl_sync`, `__ballot_sync`, `__shfl_down_sync`, `__reduce_add_sync`).
* **Barreiras de Hardware (`__syncthreads()`, `bar.sync`, `mbarrier`):** Pontos de sincronização onde *threads* em um CTA pausam até que todas as *threads* participantes (ou cópias assíncronas de memória, para a `mbarrier` da Hopper) terminem.
* ***Occupancy*, ILP, IPC, *Scoreboard* e Dependência RAW:**
  * ***SM Occupancy*:** A razão entre *warps* residentes em um SM e a capacidade máxima de *warps* do SM.
  * **ILP (*Instruction-Level Parallelism*):** Executar múltiplas instruções independentes do mesmo *warp* sem esperar umas pelas outras (frequentemente aumentada via desenrolamento de *loops* `#pragma unroll`).
  * **IPC (*Instructions Per Cycle*):** Número médio de instruções emitidas por ciclo de *clock*.
  * ***Scoreboard* e Dependência RAW (*Read-After-Write*):** Um *scoreboard* de hardware rastreia instruções em voo; uma dependência **RAW** ocorre quando uma instrução precisa esperar uma instrução anterior terminar de escrever um registrador antes de lê-lo.
* **Nsight Compute (`ncu`) e Contadores de *Stall*:** **`ncu`** é o *profiler* *offline* de *kernels* da NVIDIA, que relata razões exatas de *stall* de *warp* por ciclo (`stall_long_scoreboard`, `stall_short_scoreboard`, `stall_wait`, `stall_barrier`, `stall_math_pipe_throttle`, `stall_mio_throttle`, `stall_drain`, `stall_no_instruction`, `stall_not_selected`).
* **Termos de Inferência de LLMs e Movimentação de Dados:**
  * ***Prefill* vs. *Decode*:** *Prefill* processa todos os *tokens* do *prompt* de entrada em paralelo (pesado em computação); *Decode* gera um *token* de saída por vez (pesado em largura de banda de memória).
  * ***Continuous Batching* / *Ragged Batches*:** Empacotar dinamicamente requisições de comprimentos de *prompt* variados em um único *batch* da GPU.
  * **FlashAttention / FlashDecoding / PagedAttention (*split-K*):** Algoritmos de atenção em *tiles* que mantêm dados intermediários na SRAM e dividem sequências longas entre CTAs (*split-K*) para reduzir tráfego na HBM e *tail latency*.
  * **Quantização (FP8 / FP4), *Softmax* e FLOP/s:** **Quantização** armazena números em precisão menor (`FP8` de 8 bits, `FP4` de 4 bits) para cortar tráfego de memória; *Softmax* converte pontuações brutas em probabilidades; **FLOP/s** é operações de ponto flutuante por segundo.
  * **`cp.async`, TMA (*Tensor Memory Accelerator*) e WMMA:** Mecanismos assíncronos de cópia em hardware (`cp.async` na Ampere, `TMA` na Hopper) que movem *tiles* da HBM/L2 para a SMEM sem travar *threads*; **WMMA** refere-se às operações *Warp Matrix Multiply-Accumulate* dos *Tensor Cores*.
  * ***Warp Specialization*:** Atribuir *warps* produtores (carregando dados) e *warps* consumidores (executando matemática) dentro do mesmo CTA.

---

## 1. Abstração de Software vs. Topologia de Hardware

Quando você chama `y = x + 1` ou `torch.matmul(A, B)` em um tensor de GPU no PyTorch, o interpretador Python não itera sobre os elementos por conta própria. Em vez disso, o PyTorch despacha um *kernel CUDA* compilado para a GPU. Dentro desse *kernel*, o programador escreve lógica para um único trabalhador (*Thread*), e lança milhões de cópias desse trabalhador simultaneamente.

Para garantir que exatamente o mesmo *kernel* compilado rode sem modificações tanto em uma GPU de *laptop* com 28 SMs quanto em uma GPU H100 de *datacenter* com 132 SMs, o CUDA desacopla o paralelismo algorítmico das contagens físicas de *cores* por meio de uma hierarquia de software em três níveis — *Grid*, *Thread Block (CTA)* e *Thread*. O hardware da GPU mapeia dinamicamente essas unidades de software para *Streaming Multiprocessors* (*SMs*), *SM Sub-Partitions* e *Warps* em tempo de execução:

| Conceito de Software | Mapeamento de Hardware | Restrições Arquiteturais (Hopper H100 / cc 9.0) |
| :--- | :--- | :--- |
| ***Grid*** | GPU inteira (através de todos os GPCs e SMs) | Dimensões máx. do *grid*: $(2^{31}-1, 65535, 65535)$ blocos |
| ***Thread Block* (CTA)** | Atribuído a um único **SM** (roda até completar naquele SM) | Máx. $1024$ *threads*/bloco; máx. $32$ blocos residentes/SM |
| ***Warp*** (32 *threads*) | Atribuído a uma única ***SM Sub-Partition*** (*Warp Scheduler*) | Largura fixa de hardware de $32$ *threads*; máx. $64$ *warps* residentes/SM |
| ***Thread*** | Uma ***Lane*** ($0 \dots 31$) dentro de um *Warp* | Máx. $255$ registradores de 32 bits por *thread* |

> **Nota sobre CTA (*Cooperative Thread Array*):** Na terminologia da PTX ISA da NVIDIA, um *Thread Block* é formalmente chamado de **CTA**. Todas as *threads* dentro de um CTA podem sincronizar via barreiras rápidas de hardware (`__syncthreads()` / `bar.sync`) e compartilhar *Shared Memory* (SRAM) de baixa latência *on-chip*. *Threads* em CTAs *diferentes* não podem sincronizar com segurança entre si durante um *kernel* via travas em memória global sem risco de *deadlock*, a menos que usem *Thread Block Clusters* da Hopper ou lançamentos de *grid* cooperativos (`cudaLaunchCooperativeKernel`).

### Mapeamento *Grid* $\to$ *Block* $\to$ *Warp* $\to$ *Thread* nos SMs

Para mapear essa hierarquia para um modelo mental do PyTorch: se um `torch.Tensor` de forma `[M, N]` vive na *Global Memory* (HBM) fora do chip, um *kernel* de multiplicação de matrizes divide o tensor de saída em *tiles* `[B_m, B_n]`. Cada *Thread Block* (CTA) computa um *tile* de saída, usando a *Shared Memory* (SMEM) *on-chip* como um *array* local rápido de rascunho para preparar *tiles* de entrada, e **Registradores** como variáveis escalares privadas para acumular somas parciais. A coleção inteira de CTAs cobrindo todos os *tiles* forma o *Grid*.

Quando um *kernel* é lançado via `kernel<<<gridDim, blockDim, sharedMemBytes, stream>>>(...)`, a *GigaThread Engine* (o distribuidor global de trabalho em hardware da GPU) percorre os CTAs do *Grid* e os atribui a SMs que tenham recursos de hardware livres suficientes em quatro dimensões:
1. ***Slots* de *Warp*** ($\lceil \text{threads\_per\_block} / 32 \rceil$ *warps* disponíveis).
2. ***Slots* de Bloco** (1 *slot* de CTA disponível).
3. **Registradores** (total de registradores necessários pelo bloco disponíveis no *register file* de 65.536 registradores do SM).
4. ***Shared Memory*** (bytes dinâmicos + estáticos de SMEM disponíveis no reservatório unificado L1/SMEM do SM).

Uma vez que um CTA é colocado em um SM, ele **nunca migra** para outro SM — ele executa até o fim naquele SM enquanto retém seus registradores e SMEM alocados. Dentro do SM, o CTA é imediatamente particionado em *warps* de 32 *threads* consecutivas, indexadas linearmente por `linear_tid`:

$$\text{linear\_tid} = t_x + t_y \cdot B_x + t_z \cdot (B_x \cdot B_y)$$

$$\text{warp\_id} = \left\lfloor \frac{\text{linear\_tid}}{32} \right\rfloor, \qquad \text{lane\_id} = \text{linear\_tid} \bmod 32$$

Se `threads_per_block` não for múltiplo de $32$ (por exemplo, $100$ *threads*), o SM ainda aloca $\lceil 100 / 32 \rceil = 4$ *warps* ($128$ *lanes* de hardware), e as *lanes* $4 \dots 31$ do *warp* final são permanentemente mascaradas (`inactive`), desperdiçando *slots* de computação. **Regra prática:** configure sempre `blockDim.x` (ou total de *threads* por bloco) como múltiplo de $32$ — idealmente $128$, $256$ ou $512$.

```mermaid
flowchart TD
    G["Grid do Kernel (ex: 1056 Thread Blocks / CTAs)"] --> GTE["GigaThread Engine (Distribuidor Global de Trabalho)"]
    GTE -->|"Atribui CTAs com base em Warps, Regs e SMEM livres"| SM0["SM 0 (1 de 132 SMs na H100)"]
    GTE -->|"Round-Robin / Balanceado"| SM1["SM 1 .. SM 131"]

    subgraph SM_Detail["Dentro do SM 0 (Máx. 64 Warps Residentes / 2048 Threads)"]
        CTA0["CTA Residente A (256 threads = 8 Warps)"]
        CTA1["CTA Residente B (256 threads = 8 Warps)"]
        SP0["Sub-Partition 0: Warp Scheduler 0 + Dispatch"]
        SP1["Sub-Partition 1: Warp Scheduler 1 + Dispatch"]
        SP2["Sub-Partition 2: Warp Scheduler 2 + Dispatch"]
        SP3["Sub-Partition 3: Warp Scheduler 3 + Dispatch"]

        CTA0 -->|"Warps 0, 4"| SP0
        CTA0 -->|"Warps 1, 5"| SP1
        CTA0 -->|"Warps 2, 6"| SP2
        CTA0 -->|"Warps 3, 7"| SP3
        CTA1 -->|"Distribuído entre Sub-Partitions"| SP0
        CTA1 -->|"Distribuído entre Sub-Partitions"| SP1
    end

    SM0 --> SM_Detail
    SP0 --> W0["Warp 0: 32 Threads (Lanes 0..31) Executando em SIMT"]
```

### Implicações Físicas para Inferência de LLMs

* ***Wave Quantization*:** Uma NVIDIA H100 SXM5 tem **132 SMs**. Pense em cada rodada de CTAs concorrentes pela GPU como uma "onda" (*wave*). Se um *kernel* de *decode* lança um *grid* de $133$ CTAs onde cada CTA preenche um SM inteiro (por exemplo, 1 CTA/SM), os primeiros $132$ CTAs rodam concorrentemente na **Onda 1**, e o último $1$ CTA executa sozinho na **Onda 2** enquanto $131$ SMs ($99{,}2\%$ da GPU) ficam ociosos. A latência quase dobra para $0{,}75\%$ de trabalho extra! No PyTorch/TensorRT-LLM, é por isso que escolher *batch sizes*, divisões *tensor-parallel* ou tamanhos de *tile* que produzem contagens de *grid* próximas de múltiplos de $132$ (ex.: $132, 264, 528$) pode gerar quedas repentinas em degrau na latência.
* ***Tail Latency* em *Batches* de Comprimento Variável:** Como um *Grid* não termina até que seu CTA mais lento termine, trabalho desbalanceado entre CTAs causa *tail latency* severa. Em *ragged continuous batching*, se o CTA $k$ processa um *prompt* de comprimento $4096$ enquanto outros CTAs processam *prompts* de comprimento $128$, o CTA mais longo prende seu *slot* de SM e atrasa a conclusão do *kernel* (a menos que o trabalho seja dividido em *tiles* por pedaços da sequência, como no *FlashDecoding* / *PagedAttention split-K*).

---

## 2. Modelo de Execução SIMT

Um *core* de CPU tradicional é otimizado para **baixa latência em uma única *thread***: ele gasta a grande maioria de sua área de silício em caches grandes, preditores de desvio e *buffers* de execução *out-of-order* para que um fluxo de instruções rode o mais rápido possível. Uma GPU faz o *trade-off* arquitetural oposto para ***throughput* paralelo massivo**: ela remove a lógica pesada de controle por *thread* e compartilha uma única unidade de busca e decodificação de instruções entre 32 *threads*.

CPUs executam **SIMD** (*Single Instruction, Multiple Data*): o software empacota explicitamente $8$ ou $16$ escalares em um registrador vetorial largo (`__m512`, conceitualmente semelhante a um minúsculo vetor NumPy de comprimento fixo) e executa uma instrução vetorial sob um *program counter* (PC). GPUs executam **SIMT** (*Single Instruction, Multiple Thread*): o software é escrito na perspectiva de uma *única thread escalar* com seu próprio índice de *thread* (`threadIdx.x`), registradores e fluxo de controle, enquanto o hardware agrupa dinamicamente $32$ *threads* em um *Warp* que compartilha largura de banda de busca/decodificação de instruções.

Propriedades arquiteturais-chave do SIMT:
1. **Lógica de Controle Amortizada:** Apenas $1$ unidade de busca, decodificação e checagem de dependência de instrução é necessária para cada $32$ *lanes* de execução, dedicando muito mais área de silício a ALUs e *Tensor Cores* em vez de preditores de desvio ou *reorder buffers out-of-order*.
2. **Registradores Privados por *Thread*, Fluxo de Instrução Compartilhado:** Cada *lane* $i \in [0, 31]$ tem registradores privados de 32 bits (`R0`, `R1`, ...), então `ADD R2, R0, R1` executa $32$ adições independentes em $32$ conjuntos distintos de registradores em um ciclo de emissão.
3. ***Active Mask* de 32 bits:** A cada ciclo, um *warp* carrega uma *bitmask* de 32 bits (`active_mask`, consultável em CUDA C++ via `__activemask()`) indicando quais das $32$ *threads* estão habilitadas para a instrução emitida.

---

## 3. *Warp Divergence*, *Active Masks* e *Independent Thread Scheduling*

### Pilha SIMT Pré-Volta vs. *Independent Thread Scheduling* Volta+

Em Python ou C++ na CPU, duas *threads* executando um desvio `if/else` rodam independentemente em *cores* separados. Dentro de um *warp* de GPU, contudo, todas as $32$ *threads* compartilham um único *slot* de emissão de instrução por ciclo. Quando *threads* dentro de um único *warp* avaliam um desvio dependente de dados (`if (cond) { A } else { B }`) de forma diferente — por exemplo, `if (x[tid] > 0)` onde metade dos elementos é positiva e metade é negativa — ocorre ***warp divergence***. Como o *warp* só pode emitir um fluxo de instruções por vez, o hardware precisa mascarar as *lanes* inativas e serializar os dois caminhos.

* **Pré-Volta (Kepler, Maxwell, Pascal — cc $\le 6.x$):** Todas as $32$ *threads* em um *warp* compartilhavam um **único *Program Counter* (PC)** e uma **Pilha de Divergência SIMT** em hardware contendo `(reconvergence_PC, active_mask)`. Ao divergir, o hardware empilhava o caminho `else`, rodava o caminho `if` completamente até o ponto imediato de reconvergência *post-dominator*, depois desempilhava e rodava o caminho `else`. Consequentemente, *threads* em desvios diferentes **nunca podiam intercalar** — se uma *thread* girasse em um *loop* `while (atomicCAS(...))` esperando outra *thread* no *mesmo warp* liberar uma trava, a GPU entrava em ***deadlock***.
* **Volta e Mais Recentes (Volta, Turing, Ampere, Ada, Hopper, Blackwell — cc $\ge 7.0$):** A NVIDIA introduziu o *Independent Thread Scheduling* (**ITS**). O hardware mantém um **PC por *thread* e pilha de chamadas/estado por *thread*** para todas as $32$ *lanes*.
  * O *warp scheduler* pode intercalar a execução de subgrupos divergidos em granularidade de instrução sub-*warp* (garantindo progresso para travas/*mutexes* intra-*warp*).
  * Como as *threads* podem sair do *lockstep*, a **programação *warp-synchronous* implícita** (assumir que as *threads* $0..31$ estão sempre no mesmo PC sem barreiras) é ilegal em cc $\ge 7.0$. Primitivas como `__shfl_sync(mask, ...)` e `__ballot_sync(mask, ...)` exigem uma `mask` explícita e realizam reconvergência em hardware via instruções de Barreira de Convergência (**`BSSY` / `BSYNC`**) emitidas pelo `ptxas`.

### *Predication* vs. Penalidades de Serialização de Divergência

O compilador CUDA (`nvcc` / `ptxas`) escolhe entre duas estratégias de geração de código para desvios divergentes:

1. **Execução Predicada (Mascaramento Sem Desvio):**
   Para corpos de desvio curtos (tipicamente $\le 4$–$8$ instruções sem *loops* aninhados ou barreiras de memória), `ptxas` evita desviar completamente. Ele computa um **registrador de predicado** de 1 bit por *thread* (`P0`) e marca instruções com `@P0` ou `@!P0`:
   ```text
   ISETP.GT.AND P0, PT, R2, 0, PT   ; P0 = (R2 > 0) por lane
   @P0  FFMA R4, R2, R3, R4         ; Executado pelo warp; lanes com !P0 suprimem escrita no registrador
   @!P0 FADD R4, R2, 1.0            ; Executado pelo warp; lanes com P0 suprimem escrita no registrador
   ```
   * **Custo:** Total de ciclos = $|\text{if}| + |\text{else}|$ instruções, zero *overhead* de desvio/reconvergência, nenhuma disrupção na *instruction-cache*. Mesmo se $100\%$ das *lanes* tomarem `P0`, a instrução `@!P0` ainda consome um *slot* de emissão.

2. **Desvio Divergente e Serialização:**
   Para corpos de desvio grandes ou *loops* com contagens de iteração diferentes por *lane*, o compilador emite instruções de desvio condicional (`@P0 BRA`). O hardware executa o subgrupo ativo para o Caminho A (`mask = 0x0000FFFF`) enquanto as *lanes* do Caminho B ficam mascaradas, depois troca para o Caminho B (`mask = 0xFFFF0000`) enquanto as *lanes* do Caminho A ficam mascaradas.
   * **Penalidade de Serialização no Pior Caso:** Em um `switch (threadIdx.x % 32)` de 32 vias onde cada *lane* executa um caminho de código distinto de comprimento $L$, o *warp* precisa emitir $32 \times L$ ciclos de instrução utilizando apenas $1/32 = 3{,}125\%$ de suas *lanes* de execução — um **colapso de *throughput* de $32\times$**.
   * **Divergência de Contagem de Iterações de *Loop* na Inferência de LLMs:** Suponha que um *warp* processe $32$ *tokens* em um *kernel* esparso/*ragged* onde $31$ *tokens* terminam após $10$ iterações e $1$ *token* itera $1000$ vezes. Todos os $32$ *slots* de *lane* permanecem ocupados no SM por $1000$ iterações com eficiência de $1/32$!

### Mitigação Prática em *Kernels* de LLMs

* **Fluxo de Controle Uniforme no *Warp*:** Garanta que condições de desvio dependam apenas de `warp_id` ou `blockIdx` em vez de `lane_id` (ex.: mascaramento de atenção causal em **granularidade de *tile*** — pulando *tiles* inteiros $64 \times 64$ de *key/value* acima da diagonal no FlashAttention em vez de desviar por *thread*).
* **Primitivas no Nível de *Warp*:** Substitua reduções em *shared memory* intra-*warp* por `__shfl_down_sync(0xffffffff, val, offset)` ou `__reduce_add_sync` (cc $8.0+$) para que todas as $32$ *threads* sigam fluxo de controle idêntico.

---

## 4. Troca de Contexto com *Overhead* Zero e Escalonamento de *Warps*

Em uma CPU, trocar da *Thread* A para a *Thread* B é caro: o sistema operacional precisa fazer *trap* para o modo *kernel*, salvar dezenas de registradores na memória principal (RAM) e carregar o estado da *Thread* B — custando centenas a milhares de nanossegundos. Para ocultar a latência de memória sem trocar *threads*, CPUs dependem de caches massivas de múltiplos megabytes.

GPUs adotam a abordagem oposta: elas usam caches minúsculas e em vez disso mantêm **dezenas de *warps* residentes simultaneamente em cada SM**, executando **troca de contexto de *warp* com *overhead* zero em cada único ciclo de *clock***. Sempre que o Warp 0 trava esperando dados da HBM (~400 ciclos de distância), o SM imediatamente emite uma instrução do Warp 1 logo no próximo pulso de *clock*, mantendo as unidades aritméticas ocupadas enquanto a requisição de memória do Warp 0 viaja pelo chip.

### Por que a Troca de Contexto Custa Zero Ciclos

O *register file* do SM (**256 KB = 65.536 registradores $\times$ 32 bits por SM**) é **estaticamente particionado** entre todos os *warps* residentes no momento do lançamento do CTA. Pense nisso como pré-alocar uma mesa dedicada e permanentemente cabeada para cada *warp* residente em vez de compartilhar uma mesa e empacotar/desempacotar caixas a cada troca. Como os registradores, predicados e PCs de cada *warp* residente ficam fisicamente cabeados dentro do silício do SM por todo o tempo de vida do CTA:
* Trocar do Warp $3$ para o Warp $17$ exige **zero cópias de memória** e **zero salvamentos de registradores**.
* O *warp scheduler* simplesmente aciona um multiplexador selecionando o PC do Warp $17$ e o *offset* base do *bank* de registradores logo na próxima borda de *clock*.

### Por Dentro de uma *SM Sub-Partition* (Ampere / Hopper / Blackwell)

Cada SM é dividido em **4 *SM Sub-Partitions* idênticas** (*Processing Blocks*). Cada sub-partição abriga:
* **1 *Warp Scheduler*** + **1 *Dispatch Unit*** (capaz de emitir $1$ instrução por ciclo de *clock* de um *warp* elegível — ou $2$ instruções independentes em arquiteturas *dual-issue* como Turing/Ampere sob regras estritas, embora o *throughput* primário em Hopper/Ampere seja $1$ instrução de *warp* por sub-partição por ciclo = $4$ instruções de *warp*/SM/ciclo).
* Um grupo de até $16$ *warps* residentes (já que $64\text{ warps/SM} \div 4\text{ sub-partições} = 16\text{ warps/sub-partição}$).
* Unidades de execução dedicadas: 32 *CUDA cores* FP32 (na Hopper), 16 *cores* INT32, 1 *Tensor Core*, acesso a Load/Store/SFU.

A cada ciclo de *clock*, cada *Warp Scheduler* avalia seus $\le 16$ *warps* atribuídos em dois estágios:
1. **Filtragem de *Stall* (Ativo $\to$ Elegível):** Um *warp* é *Ativo* se pertence a um CTA residente. Ele se torna *Elegível* apenas se sua próxima instrução tiver todos os operandos-fonte prontos, nenhuma barreira pendente e seu *pipe* de execução alvo não estiver congestionado.
2. **Política de Escalonamento (Elegível $\to$ Emitido):** Do grupo de *warps* elegíveis, o escalonador seleciona um *warp* usando uma heurística de prioridade em hardware — tipicamente **GTO (*Greedy Then Oldest*)** ou **LRR (*Loose Round Robin*)**:
   * **GTO:** Continuar emitindo instruções do *mesmo warp* até que ele trave (maximizando *Instruction-Level Parallelism* e localidade na cache L1), e então trocar para o *warp* pronto mais antigo.

```mermaid
sequenceDiagram
    autonumber
    participant WS as "Warp Scheduler (Sub-Partition 0)"
    participant W0 as "Warp 0 (Active Mask 0xFFFFFFFF)"
    participant W1 as "Warp 1 (Active Mask 0xFFFFFFFF)"
    participant Pipe as "Pipelines de ALU / Memória"

    Note over WS,Pipe: Ciclos 0-1: Troca de Contexto com Overhead Zero em Stall de Memória
    WS->>W0: Selecionar Warp 0 (política GTO), emitir LDG.E.128 R4, [addr]
    W0->>Pipe: Despachar Leitura Global na HBM (~400 ciclos de latência)
    Note over W0: Warp 0 marcado STALLED (stall_long_scoreboard)
    WS->>W1: Ciclo 1: Troca em 0 ciclos para Warp 1 Elegível
    WS->>W1: Emitir FFMA R8, R2, R3, R8
    W1->>Pipe: Executar no Pipe FP32

    Note over WS,Pipe: Ciclos 2-5: Desvio Divergente e Serialização dentro do Warp 1
    WS->>W1: Emitir ISETP + BRA Divergente (16 lanes True, 16 lanes False)
    W1->>Pipe: Caminho A executado (Mask 0x0000FFFF, 50 pct lanes ociosas)
    WS->>W1: Trocar subgrupo de PC dentro do Warp 1 (ITS)
    W1->>Pipe: Caminho B executado (Mask 0xFFFF0000, 50 pct lanes ociosas)
    WS->>W1: Executar Barreira de Reconvergência BSYNC (Mask restaurada 0xFFFFFFFF)

    Note over WS,Pipe: Ciclo 400+: Dados Chegam da HBM3
    Pipe-->>W0: LDG escreve R4, scoreboard limpo
    Note over W0: Warp 0 transiciona de STALLED para ELIGIBLE
    WS->>W0: Retomar Warp 0 imediatamente com overhead 0 de restauração
```

---

## 5. Razões de *Stall* de *Warp* em Hardware (Taxonomia do Nsight Compute)

Quando um *Warp Scheduler* não consegue emitir uma instrução porque **zero** de seus *warps* está elegível, o SM incorre em um **ciclo de *stall* não ocultado**, reduzindo diretamente os FLOP/s ou largura de banda de memória alcançados. Ferramentas de *profiling* (`ncu` / Nsight Compute) categorizam a razão exata pela qual cada *warp* não foi emitido a cada ciclo:

| Razão de *Stall* (Contador `ncu`) | Condição Subjacente de Hardware | Causa Típica na Inferência de LLMs e Remediação |
| :--- | :--- | :--- |
| **`stall_long_scoreboard`** | Esperando uma leitura da ***Global/Local Memory*** (L1 *miss* $\to$ L2/HBM3) ou *pipe* de textura. | ***Stall* dominante no *Decode*.** Correção: aumentar *occupancy*/ILP, vetorizar cargas (`float4`), usar `cp.async` / *prefetching* TMA da Hopper ou quantizar pesos (FP8/FP4) para reduzir bytes buscados. |
| **`stall_short_scoreboard`** | Esperando ***Shared Memory* (SRAM)**, *Special Function Unit* (`SFU` como `exp2`/`rsqrt`) ou retorno de *Tensor Core* / fila MIO. | *Bank conflicts* na SMEM, ou longas cadeias de `exp2f` em *Softmax* não fusionado. Correção: preencher/*swizzle* *tiles* na SMEM, sobrepor `SFU` com `FFMA` ou `MMA`. |
| **`stall_wait` (Dependência de Execução)** | Esperando risco de *pipeline* de latência fixa (ex.: dependência RAW na latência de ~4 ciclos de `FFMA` FP32). | Baixo ILP dentro do *loop* interno. Correção: desenrolar *loops* (`#pragma unroll`) e manter 2–4 acumuladores independentes por *thread*. |
| **`stall_barrier`** | O *warp* chegou a `__syncthreads()` (`bar.sync`) ou `mbarrier` e espera por *warps* mais lentos no mesmo CTA. | Desbalanceamento de carga entre *warps* (ex.: apenas o Warp 0 carrega dados ou comprimentos de desvio irregulares). Correção: usar `mbarrier` assíncrona produtor-consumidor (*warp specialization*) em vez de barreiras grossas para todo o CTA. |
| **`stall_math_pipe_throttle`** | O *warp* está pronto, mas a unidade matemática alvo (FP32, *Tensor Core*, SFU) está com fila de entrada cheia. | **Indicador saudável** quando *Tensor Cores* estão saturados (*Prefill compute-bound*). Se na `SFU`, reduza transcendentais (ex.: aproximações rápidas). |
| **`stall_mio_throttle`** | A fila FIFO *Memory Input/Output* (`MIO`) alimentando *Shared Memory* / Constante / Textura / SFU está cheia. | Emitir cargas/escritas de SMEM estreitas de 32 bits em excesso em sequência. Correção: alargar para `LDS.128` / `STS.128` de 128 bits ou `ldmatrix`. |
| **`stall_drain`** | O *warp* executou `EXIT` e espera escritas globais pendentes ou escritas assíncronas TMA/WMMA completarem. | Cauda de fim de *kernel*; geralmente benigno a menos que os *kernels* sejam minúsculos. |
| **`stall_no_instruction`** | *Miss* na *Instruction cache* (`I-cache`); buscando *opcodes* SASS da L2/HBM. | *Loops* desenrolados em excesso inflando o binário SASS além da L1 I-cache (~12–32 KB/SM). Correção: moderar fatores de `#pragma unroll`. |
| **`stall_not_selected`** | O *warp* **ESTÁ Elegível**, mas o escalonador escolheu outro *warp* elegível neste ciclo. | **Estado ideal!** Prova que existe concorrência suficiente para ocultar completamente a latência de hardware. |

### Interpretando Razões de *Stall*
Se um *kernel* mostra **60% `stall_not_selected`** e **30% `stall_math_pipe_throttle`**, a sub-partição do SM está emitindo a quase 100% de IPC e os *pipes* de computação estão saturados. Por outro lado, se **75% dos ciclos são `stall_long_scoreboard`** com **0% `stall_not_selected`**, cada *warp* na sub-partição está simultaneamente bloqueado esperando a HBM — o que significa que você precisa ou ocultar essa latência com maior ILP/*occupancy*/*prefetching* ou reduzir os bytes transferidos por FLOP.

---

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Próximo: [02 — Hierarquia de Memória da GPU](./02-gpu-memory-hierarchy.md)
