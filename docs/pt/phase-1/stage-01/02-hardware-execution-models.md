# 02 — Modelos de Execução de Hardware

[Anterior: 01 — Hierarquia de Memória e Barramentos](./01-memory-hierarchy-and-buses.md) | [Índice do Estágio 1](./README.md) | [Próximo: 03 — Internals do Linux para E/S e Memória](./03-linux-internals-for-io-and-memory.md)

---

Este documento compara como CPUs, GPUs e aceleradores de IA dedicados (NPUs/TPUs) gastam sua área de chip e eletricidade para executar programas — explicando por que cada processador se destaca em uma etapa diferente da inferência de IA. Cada termo de hardware, execução de instruções e inferência de IA usado abaixo é definido primeiro em linguagem clara.

## Conceitos e Terminologia Central

### 1. Orçamentos de Silício, Métricas e Blocos de Memória
* ***Silicon Die*, Transistores e *TDP*:** Um chip processador é construído sobre um quadrado de silício (um *die*) contendo bilhões de interruptores microscópicos (**transistores**). *TDP* (*Thermal Design Power*) é o calor máximo (em **Watts**) que o sistema de resfriamento deve dissipar, limitando quanta energia e área de chip ($\text{mm}^2$) os arquitetos podem gastar.
* **Ciclo de *Clock*, *FLOP/s* e *TOPS*:** Processadores executam passos a cada pulso de um *clock* interno (**ciclo de *clock***). *FLOP/s* mede Operações de Ponto Flutuante por segundo (taxa de matemática decimal), enquanto *TOPS* mede Tera (trilhões) de Operações inteiras/de baixa precisão por segundo.
* **SRAM *On-Die*, Caches (L1/L2/L3), *Register File* e *Scratchpad*:** **SRAM** é memória rápida construída diretamente no *die* do processador. Processadores a utilizam de três formas: *Register Files* (armazenamento minúsculo e ultrarrápido que guarda os números exatos atualmente sendo calculados), **Caches de Hardware (L1/L2/L3)** (cópias automáticas da memória principal usada recentemente) e *Scratchpad SRAM* (memória *on-die* gerenciada explicitamente por software/compiladores em vez de hardware).
* **HBM3 / HBM3e (*High Bandwidth Memory*) e *Shared Memory*:** **HBM** é DRAM de alta velocidade empilhada verticalmente ao lado de um *die* de GPU (entregando terabytes por segundo de largura de banda). Dentro de cada bloco de computação da GPU, *Shared Memory* é um pequeno reservatório de SRAM *on-die* rápida compartilhada entre *threads* cooperantes.
* **ALUs, MACs, *Tensor Cores*, MMA e *Processing Elements* (PEs):** **ALUs** (*Arithmetic Logic Units*) são os circuitos que realizam matemática básica. Um **MAC** (*Multiply-Accumulate*) computa $a \times b + c$ em um único passo. *Tensor Cores* (e **MMA**, unidades *Matrix Multiply-Accumulate*) são circuitos especializados de GPU que multiplicam blocos (*tiles*) inteiros de matrizes por ciclo. Em chips dedicados de IA, cada nó matemático simples é chamado de *Processing Element* (*PE*).
* **Formatos de Dados (FP32, FP16, BF16, INT8, INT32):** **FP32** (4 bytes), **FP16** (2 bytes) e **BF16** (2 bytes, ampla faixa de expoente) são formatos decimais de ponto flutuante. **INT8** (1 byte) e **INT32** (4 bytes) são formatos inteiros exatos; INT32 é frequentemente usado para acumular somas parciais sem perda por arredondamento.

### 2. Execução de Instruções e Paralelismo na CPU
* ***Instruction Fetch*, *Decode*, *Program Counter* (PC) e $\mu$ops:** Todo programa é uma lista de instruções de máquina armazenadas na memória. O *Program Counter* (*PC*) rastreia qual instrução é a próxima. A CPU busca (*fetch*) uma instrução, decodifica (*decode*) o que ela significa e — em arquiteturas complexas como **x86-64** (instruções variáveis de 1–15 bytes) — quebra-a em **micro-operações ($\mu$ops)** internas mais simples, guardando-as em um *Decoded Stream Buffer* (*DSB* / *$\mu$op cache*). **ARM64 (`AArch64`)** usa instruções fixas de 4 bytes, tornando a decodificação mais simples.
* **Predição de Desvio (TAGE, BTB) e Execução Especulativa:** Programas encontram frequentemente decisões `if/else` (**desvios condicionais** / *conditional branches*). Em vez de esperar para ver qual caminho um `if` toma, a CPU usa preditores de hardware — como um preditor **TAGE** e um *Branch Target Buffer* (*BTB*) — para adivinhar o resultado e **executar especulativamente** adiante. Se o palpite estiver errado (*misprediction*), a CPU descarta o trabalho especulativo e reinicia, desperdiçando 15–20 ciclos de *clock*.
* **Execução *Out-of-Order* (OoO), ILP, ROB e *Register Renaming* (RAT / PRF / GPRs):** Para encontrar *Instruction-Level Parallelism* (*ILP*) dentro de uma única *thread*, CPUs modernas executam instruções **Fora de Ordem (*Out of Order* / OoO)** assim que suas entradas ficam prontas, em vez de parar atrás de uma leitura lenta de memória. Um *Reorder Buffer* (*ROB*) e *Reservation Stations* guardam centenas de $\mu$ops em voo e garantem que elas ainda terminem (*retire*) na ordem original do programa para que erros (*precise exceptions*) se comportem de forma limpa. O *Register Renaming* usa uma *Register Alias Table* (*RAT*) para mapear *General-Purpose Registers* (*GPRs*) visíveis ao software sobre um *Physical Register File* (*PRF*) muito maior, eliminando falsos conflitos de nome **WAR** (*Write-After-Read*) e **WAW** (*Write-After-Write*). Uma *Load/Store Queue* realiza desambiguação de memória (*memory disambiguation*) para que leituras posteriores possam ultrapassar com segurança escritas anteriores não relacionadas.
* **MIMD (*Multiple Instruction, Multiple Data*):** Uma CPU *multi-core* executa **MIMD** — cada *core* tem seu próprio PC e executa uma *thread* de SO e fluxo de instruções completamente independentes.
* **SIMD (*Single Instruction, Multiple Data*):** Dentro de um único *core*, **SIMD** empacota múltiplos números (*lanes*) em registradores vetoriais largos (como `YMM` de 256 bits no **AVX2**, `ZMM` de 512 bits no **AVX-512**, *tiles* 2D `TMM` no **Intel AMX**, registradores `V` de 128 bits no **ARM NEON** ou **ARM SVE/SVE2** escalável, além de instruções de produto escalar de IA **VNNI**) e realiza exatamente a mesma matemática em todas as *lanes* com uma instrução. *Predicate bitmasks* / *opmasks* (`k0-k7`) permitem que o SIMD ligue ou desligue *lanes* individuais para elementos finais (*tail elements*) ou lógica `if/else`.

### 3. Execução em GPU e Paralelismo SIMT
* ***Streaming Multiprocessor* (SM) e *CUDA Cores*:** Uma GPU é construída com dezenas de blocos de computação idênticos chamados *Streaming Multiprocessors* (*SMs*), cada um recheado de unidades matemáticas escalares simples (*CUDA Cores*), *Tensor Cores* e um *register file* massivo.
* **SIMT (*Single Instruction, Multiple Threads*), *Warp* / *Wavefront* e *Lockstep*:** No **SIMT**, programadores escrevem código como se fosse para uma única *thread*, e o hardware da GPU agrupa **32 *threads* em um *Warp*** (NVIDIA) ou **64 *threads* em um *Wavefront*** (AMD) que compartilham uma unidade de busca de instrução e executam em *lockstep* (ou via *Independent Thread Scheduling* com PCs por *thread*, ainda agendadas juntas).
* ***Active Execution Mask* e *Warp Divergence*:** Se *threads* dentro do mesmo *warp* tomam lados diferentes de um `if/else`, ocorre *warp divergence*: a GPU usa uma *Active Execution Mask* de 32 bits para executar o Caminho A com as *threads* do Caminho B desligadas, depois inverte a máscara para executar o Caminho B, antes de **reconvergir** (por exemplo, em um *post-dominator* ou `__syncwarp()`).
* ***Thread Oversubscription*, *Scoreboarding* e *Zero-Cycle Context Switch*:** Em vez de usar caches gigantes para evitar leituras lentas da HBM (`LDG.E`), uma GPU mantém dezenas de *warps* residentes em cada SM ao mesmo tempo (*oversubscription*), segurando todos os seus registradores vivos *on-chip*. Um *scoreboard* de hardware rastreia quais *warps* estão esperando por memória; quando o Warp 0 trava, o escalonador de *warps* (*warp scheduler*) troca para o Warp 1 pronto em **0 ciclos de *clock*** (aplicando a **Lei de Little** para ocultar latência de memória com *warps* paralelos).

### 4. NPUs, *Systolic Arrays* e Arquiteturas *Dataflow*
* **O Gargalo de Von Neumann:** CPUs e GPUs tradicionais gastam 10x–30x mais energia buscando instruções e lendo/escrevendo *register files* centrais do que fazendo matemática de verdade.
* **NPU / TPU e *Systolic Array*:** *NPUs* (*Neural Processing Units*) — como Google **TPUs** (com sua **MXU**, *Matrix Multiply Unit*), **AWS Inferentia/Trainium**, **Apple Neural Engine**, **Groq TSP** e **Cerebras** — conectam milhares de PEs em um *2D Systolic Array* onde os dados fluem diretamente de vizinho para vizinho a cada pulso de *clock*, amortizando a busca de instrução ao longo de toda uma operação matricial.
* ***Dataflow* (*Weight-Stationary* vs. *Output-Stationary*):** *Dataflow* descreve como os elementos da matriz se movem através do arranjo. Em *Weight-Stationary* (*WS*), os pesos permanecem fixos nos registradores dos PEs enquanto ativações fluem pelas linhas e somas parciais (`psum`) descem em cascata pelas colunas (exigindo uma inclinação triangular / *wavefront* nas entradas). Em *Output-Stationary* (*OS*), cada PE acumula um elemento de saída no lugar enquanto pesos e ativações fluem passando por ele.
* **VLIW, DMA, *Static Shapes*, *Sharding* e *Tail Latency*:** Chips espaciais dedicados usam escalonamento de compilador **VLIW** (*Very Long Instruction Word*) e **DMA** (*Direct Memory Access*) gerenciado por software para mover tensores deterministicamente com *tail latency* de *zero-jitter* (sem picos imprevisíveis), desde que as dimensões dos tensores sejam conhecidas antecipadamente (*static tensor shapes*) e caibam entre chips (*multi-chip sharding*).

### 5. Matemática de Matrizes e Termos de Inferência de LLMs
* **GEMM vs. GEMV:** **GEMM** é *General Matrix-Matrix Multiplication* ($C = A \times B$, multiplicando uma matriz $M \times K$ por uma matriz $K \times N$, onde $d_{\text{model}}$ é frequentemente a dimensão interna $K$). **GEMV** é *General Matrix-Vector Multiplication* ($M = 1$, multiplicando um único vetor por uma matriz de pesos).
* **Pipeline de Inferência de LLM (HTTP/gRPC, BPE, FSM, *Prefill*, *Decode*, *Continuous Batching*, *MoE*):** Requisições de usuários chegam via **HTTP/gRPC**, são divididas em IDs de *tokens* via *tokenization* **BPE** (*Byte-Pair Encoding*) e podem usar máscaras gramaticais de **FSM** (*Finite State Machine*) para restringir saídas válidas. O *Prefill* processa todos os *tokens* do *prompt* de uma vez ($M = \text{comprimento do prompt}$, ideal para GEMM). O *Autoregressive Decode* gera um *token* por passo até o **`EOS_ID`** (*End-Of-Sequence*) e faz o *sample* do próximo *token*; em `batch_size = 1` ($M = 1$), torna-se um GEMV pesado em memória, a menos que o *Continuous Batching* empacote muitas requisições juntas. Modelos *MoE* (*Mixture of Experts*) roteiam cada *token* dinamicamente para diferentes sub-redes.

---

## 1. O *Trade-Off* Fundamental do Silício: Latência vs. *Throughput*

Todo processador tem um **orçamento fixo de transistores e energia** (por exemplo, ~80–208 bilhões de transistores dentro de um envelope de ~300–700 W de TDP). Arquitetos precisam decidir como gastar esse espaço de silício entre três consumidores concorrentes:

1. **Lógica de Controle:** Busca/decodificação de instruções, preditores de desvio, escalonadores *out-of-order* (OoO), *reorder buffers* e despachantes de *warps*/*threads*.
2. **SRAM / Caches *On-Die*:** Caches L1/L2/L3, *register files* e *scratchpad SRAMs*.
3. **Unidades Lógicas Aritméticas (ALUs):** Unidades escalares inteiras/FP, *lanes* vetoriais SIMD, *Tensor Cores* ou *Systolic Processing Elements* (PEs).

Essa única escolha de alocação produz três filosofias de execução fundamentalmente distintas, cada uma combinando com uma parte diferente de uma *stack* de serviço de *LLM*:

* **CPU (MIMD + SIMD Otimizado para Latência):** Gasta **~50–70%** da área do *die* em caches L1/L2/L3 gigantes e lógica de controle OoO/especulativa complexa, deixando **~15–25%** para ALUs. Objetivo: fazer *uma* *thread* imprevisível e cheia de desvios (como *parsing* HTTP, *tokenization* BPE ou escalonamento de *continuous batching*) terminar o mais rápido possível.
* **GPU (SIMT Otimizado para *Throughput*):** Remove preditores de desvio e escalonadores OoO, encolhe a cache por *thread* e dedica **~75–85%** da área do *die* a milhares de ALUs/*Tensor Cores* e *register files* massivos. Objetivo: maximizar operações agregadas por segundo através de *dezenas de milhares* de *threads* paralelas (como projeções `X @ W` e *kernels* de atenção).
* **NPU / TPU (*Dataflow* / *Systolic Array*):** Elimina busca/decodificação de instrução por operação e tráfego de *register-file* de propósito geral para álgebra linear densa, conectando ALUs em uma grade espacial apoiada por SRAM gerenciada por software. Objetivo: alcançar máximo **FLOP/s por Watt** e **FLOP/s por $\text{mm}^2$** em *static tensor shapes*.

```mermaid
flowchart LR
    subgraph CPU["Filosofia do Die de CPU (Otimizada para Latência)"]
        direction TB
        C_Ctrl["Controle Complexo (Fetch/Decode, TAGE Branch Pred, OoO ROB, RAT)"]
        C_Cache["Cache Multi-Nível Massiva (L1 64KB + L2 2MB + L3 32-384MB)"]
        C_ALU["Poucos Cores SIMD Largos (AVX-512 / NEON)"]
        C_Ctrl --> C_ALU
        C_Cache <--> C_ALU
    end

    subgraph GPU["Filosofia do SM de GPU (Otimizada para Throughput)"]
        direction TB
        G_Warp["Warp Schedulers Simples In-Order (4 por SM, Troca em 0 Ciclos)"]
        G_RF["Register File Massivo (256 KB/SM) + Pequena Shared SRAM/L1"]
        G_ALU["CUDA Cores Densos + Tensor Cores (Milhares por Die)"]
        G_Warp --> G_ALU
        G_RF <--> G_ALU
    end

    subgraph NPU["Filosofia de NPU / TPU (Dataflow Espacial)"]
        direction TB
        N_DMA["DMA Gerenciado por Software + Controle VLIW"]
        N_SRAM["Grande SRAM On-Chip para Vetores/Pesos (Dezenas de MB)"]
        N_Sys["2D Systolic Array (ex: 128x128 = 16.384 PEs, Fios de Vizinho Mais Próximo)"]
        N_DMA --> N_SRAM --> N_Sys
    end
```

---

## 2. Modelo de Execução da CPU: MIMD, *Out-of-Order* e SIMD

Uma CPU de servidor *multi-core* implementa **MIMD (*Multiple Instruction, Multiple Data*)** através de seus *cores* — cada um dos 32–192 *cores* roda um *Program Counter* (PC), *thread* de SO e fluxo de instruções independentes — aumentado por *pipelines* vetoriais **SIMD (*Single Instruction, Multiple Data*)** dentro de cada *core*.

### 2.1 *Instruction Fetch*, *Decode* e Micro-Ops ($\mu$ops)

1. ***Fetch* e Decodificação de Comprimento Variável:** Em x86-64, instruções variam de **1 a 15 bytes**. Encontrar fronteiras de instruções é inerentemente sequencial e caro; *cores* modernos armazenam micro-operações ($\mu$ops) já decodificadas em um *Decoded Stream Buffer* (*DSB* / *$\mu$op cache*) (tipicamente 1,5K–4K $\mu$ops) para contornar os decodificadores x86 complexos em *loops* quentes. ARM64 (`AArch64`) usa instruções fixas de 32 bits, permitindo decodificadores paralelos mais largos e simples com menor consumo de energia.
2. **Predição de Desvio e Execução Especulativa:** Cerca de 1 em cada 5–7 instruções em código de propósito geral (como *parsers* JSON, *tokenizers* BPE ou escalonadores de requisições) é um desvio condicional. Em vez de travar o *pipeline* de 15–20 estágios, a CPU consulta um preditor **TAGE (*TAgged GEometric history length*)** + *Branch Target Buffer* (*BTB*) (~97–99% de precisão) e busca/executa especulativamente pelo caminho previsto.
   * **Penalidade de *Misprediction*:** Se o resultado do desvio diferir da previsão, a CPU precisa esvaziar (*flush*) todo o *pipeline* especulativo e o *Reorder Buffer*, perdendo **15–20 ciclos de *clock*** (~4–6 ns) de trabalho.

### 2.2 Motor de Execução *Out-of-Order* (OoO)

Em código sequencial, uma leitura lenta na memória não significa que as próximas 50 instruções dependam dela. Por exemplo, se seu código computa `a = x[0] + 1` e depois `b = y[0] * 2`, `b` tem zero dependência de dados em relação a `a` — se `x[0]` falhar na cache L1 e levar 85 ns para chegar da DDR5, um *core* *in-order* ingênuo ficaria ocioso por ~300 ciclos mesmo se `y[0]` já estiver na L1.

Para extrair *Instruction-Level Parallelism* (*ILP*) de uma única *thread* sequencial, CPUs modernas rodam um motor **Out-of-Order (OoO)**:
* ***Register Renaming* (RAT $\rightarrow$ *Physical Register File*):** O software tem apenas ~16 nomes de registradores arquiteturais (como `rax`, `rbx`), então compiladores reutilizam constantemente os mesmos nomes para variáveis não relacionadas. Se a instrução 2 escreve em `rax` enquanto a instrução 1 ainda está esperando para ler um valor antigo de `rax`, um *core* ingênuo teria que esperar. O hardware elimina esses falsos conflitos de nome **WAR (*Write-After-Read*)** e **WAW (*Write-After-Write*)** mapeando os 16 nomes de software para **200–300+ registradores físicos** através da *Register Alias Table* (*RAT*).
* ***Reorder Buffer* (ROB) e *Reservation Stations* (*Scheduler*):** Mantém **250–600+ $\mu$ops em voo**. Mesmo se a instrução `i` travar por 300 ciclos esperando uma carga de L3/DDR5, instruções independentes `i+1 ... i+200` executam fora de ordem assim que suas entradas ficam prontas. O ROB guarda seus resultados e os retira (*retires*) estritamente na ordem original do programa para que exceções (como um *segfault* ou divisão por zero) sempre apareçam na linha exata que as causou.
* ***Memory Disambiguation* (*Load/Store Queue*):** Rastreia cargas e escritas especulativas em voo para que leituras posteriores possam executar com segurança à frente de escritas anteriores para endereços de memória diferentes.

### 2.3 *Lanes* Vetoriais SIMD (AVX-512 / AMX / NEON)

Dentro de um único *core*, **SIMD** executa uma instrução através de múltiplos elementos de dados contíguos empacotados em registradores vetoriais largos — este é o motor de hardware por trás de operações vetorizadas de NumPy e PyTorch na CPU (`c = a + b` em *arrays* contíguos em vez de um laço `for` em Python):

| Arquitetura | Largura do Vetor | *Lanes* FP32 | *Lanes* BF16 / FP16 | *Lanes* INT8 | Instruções-Chave de Inferência |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **x86 AVX2** | 256 bits (16 `YMM`) | 8 | 16 (conversão) | 32 | `VFMADD231PS` |
| **x86 AVX-512** | 512 bits (32 `ZMM`) | 16 | 32 (`AVX512_BF16`) | 64 (`VNNI`) | `VDPBF16PS`, `VPDPBUSD`, *opmasks* `k0-k7` |
| **Intel AMX** | *Tiles* 2D (8x `TMM` 1KB) | — | MACs 16x32 $\times$ 32x16 | MACs 16x64 $\times$ 64x16 | `TDPBF16PS`, `TDPBSSD` (2048 ops INT8/ciclo/*core*) |
| **ARM NEON** | 128 bits (32 regs `V`) | 4 | 8 (`FP16`/`BF16`) | 16 (`SDOT`) | `VFMLA`, `BFMMLA`, `SDOT` |
| **ARM SVE / SVE2** | 128–2048 bits (escalável) | 4–64 | 8–128 | 16–256 | *Loops* predicados agnósticos ao comprimento do vetor |

**Mascaramento de *Lanes* Vetoriais:** AVX-512 (`k0–k7`) e ARM SVE usam *predicate bitmasks* para habilitar/desabilitar condicionalmente *lanes* individuais para elementos finais (*tail elements*) ou `if/else` dentro de *loops* sem desviar. No entanto, SIMD tem apenas **1 ponteiro de instrução** — o programador/compilador precisa vetorizar explicitamente os *loops*, alinhar/reunir (*gather*) as *lanes* e tratar o restante final (*tail cleanup*).

---

## 3. Modelo de Execução da GPU: SIMT e *Oversubscription* Massivo de *Threads*

Uma GPU é organizada em dezenas ou centenas de *Streaming Multiprocessors* (*SMs*) (por exemplo, 132 SMs na NVIDIA H100). Cada SM abandona a execução OoO, predição de desvio e caches profundas em favor de **SIMT (*Single Instruction, Multiple Threads*)**.

### 3.1 SIMT vs. SIMD: *Lockstep* de *Warp* e Mascaramento de Divergência

Em SIMD de CPU, o *programador* ou compilador empacota explicitamente 16 *floats* em um registrador `__m512` dentro de 1 *thread*. No **SIMT** de GPU, o *programador* escreve código de aparência escalar para **1 *thread* lógica** (por exemplo, computando um único elemento de saída `idx = threadIdx.x + blockIdx.x * blockDim.x` em um *kernel* CUDA), e o hardware agrupa automaticamente **32 *threads* consecutivas em um *Warp*** (NVIDIA) ou **64 *threads* em um *Wavefront*** (AMD RDNA/CDNA):

* **Estado Individual, *Fetch* Compartilhado:** Cada *thread* em um *warp* tem seus próprios registradores privados de 32 bits e estado de predicado, enquanto todas as 32 *threads* compartilham uma única unidade de busca/decodificação de instrução e executam a **mesma instrução em *lockstep*** (ou via *Independent Thread Scheduling* em arquiteturas Volta+, onde cada *thread* mantém seu próprio PC e pilha de chamadas, ainda escalonada em granularidade de *warp*).
* ***Active Execution Mask* (32 bits):** Todo *warp* mantém uma máscara ativa de 32 bits. Suponha que um *kernel* execute:
  ```cuda
  if (token_id == EOS_ID) {
      finish_sequence(); // Caminho A
  } else {
      sample_next();     // Caminho B
  }
  ```
  Se 4 *threads* atingirem `EOS_ID` e 28 *threads* não (*warp divergence*):
  1. O escalonador de *warps* define `ActiveMask = 0b...` para as 4 *threads* no Caminho A; as outras 28 *lanes* executam **mascaradas/desligadas (ociosas)**, queimando *slots* de execução.
  2. Em seguida, o escalonador inverte a máscara para as 28 *threads* no Caminho B; as primeiras 4 *lanes* ficam ociosas.
  3. A execução **reconverge** após o desvio (no *post-dominator* ou `__syncwarp()`).
  * **Custo:** O tempo total de execução do *warp* torna-se $T_{\text{Caminho A}} + T_{\text{Caminho B}}$, reduzindo a eficiência SIMD efetiva para $1/k$ em desvios divergentes de $k$ vias!

### 3.2 Ocultação de Latência: *Oversubscription* Massivo vs. *Caching*

Uma leitura global da memória HBM3/HBM3e leva **~350–500 ciclos de *clock*** em uma GPU. Por que uma GPU não sofre paradas catastróficas tendo apenas ~128–256 KB de L1/*Shared Memory* por SM?

Por causa da **troca de contexto em hardware de zero ciclo entre *warps* em *oversubscription***:

* ***Register File* Enorme *On-Chip*:** Um SM de NVIDIA H100 tem **256 KB (65.536 registradores $\times$ 32 bits)** e até **64 *warps* residentes (2.048 *threads*)** por SM. Todos os 64 *warps* mantêm todo o seu contexto arquitetural *vivo nos registradores de hardware simultaneamente* — não há ***stack spilling* nem penalidade de troca de contexto do SO**.
* ***Scoreboarding* e Troca de *Warp* em Zero Ciclos:** Cada SM tem 4 escalonadores de *warps* (*warp schedulers*). Em cada único ciclo de *clock*, cada escalonador inspeciona seu grupo de *warps* atribuídos (até 16 *warps*):
  * Se o Warp 0 emitiu uma carga da HBM (`LDG.E`) e está travado esperando ~400 ciclos pelos dados, seu *scoreboard* marca o Warp 0 como *não pronto*.
  * Naquele **ciclo de *clock* imediatamente seguinte (*overhead* de 0 ciclos)**, o escalonador emite uma instrução do Warp 1 pronto, depois do Warp 2, depois do Warp 3, etc.
* **Lei de Little Aplicada aos *Warps*:** Para ocultar completamente uma latência de HBM de 400 ciclos com instruções ALU de 4 ciclos entre 4 escalonadores de *warps*, o SM precisa de *warps* independentes (e *Instruction-Level Parallelism*) suficientes em voo para que, quando o escalonador retornar ao Warp 0, sua carga de memória de 400 ciclos já tenha retornado.
* **Contraste *Caching* vs. *Oversubscription*:**
  * **Estratégia da CPU:** Evitar que o *miss* aconteça usando 100+ MB de cache L3; se um *miss* ocorrer, usar um ROB OoO caro para olhar ~200 instruções à frente dentro de *uma* *thread*.
  * **Estratégia da GPU:** Aceitar o *miss* de 400 ciclos, eliminar o ROB OoO e intercalar **dezenas de *warps* independentes** para que as ALUs fiquem 100% ocupadas enquanto os *misses* são resolvidos em segundo plano.

---

## 4. Modelo de Execução de NPU / TPU: *Systolic Arrays* e *Dataflow* Dedicado

Mesmo em uma GPU, toda instrução escalar ou vetorial ainda paga um imposto energético de **busca de instrução + decodificação + leitura do *register-file* + escrita no *register-file*** ("gargalo de von Neumann"). Toda vez que um *CUDA core* computa `c = a * b + c`, ele precisa ler `a`, `b` e `c` de um grande *register file* central em SRAM e escrever o novo `c` de volta — mover operandos pelos fios do *register-file* custa **~10x–30x mais energia** do que o próprio MAC em FP16!

***Neural Processing Units* (NPUs)** — como Google TPUs (MXU), AWS Inferentia/Trainium, Apple Neural Engine ou aceleradores espaciais como Groq TSP — atacam esse *overhead* de energia e área usando *2D Systolic Arrays* e ***dataflow* dedicado**, passando operandos diretamente de unidade matemática para unidade matemática como em uma corrente de baldes sem tocar um *register file* central entre cada *multiply-add*.

### 4.1 Anatomia de um *Systolic Array*

Um *systolic array* (por exemplo, MXU de $128 \times 128$ do Google TPU v4/v5e = **16.384 MACs**, ou TPU v1 de $256 \times 256$ = **65.536 MACs**) é uma grade 2D de *Processing Elements* (*PEs*) simples conectados estritamente aos seus vizinhos ortogonais mais próximos (Norte/Sul, Leste/Oeste):
* **Sem fluxo de instrução por PE:** Uma única instrução matricial de granularidade grossa (`MatMul` sobre um *tile* de $128 \times 128$) conduz 16.384 PEs por centenas de ciclos — amortizando o *overhead* de busca/decodificação em **>10.000x**.
* **Reuso de dados em fios locais:** Operandos entram nas bordas do arranjo vindos de *buffers* SRAM *on-chip* e são **bombeados ritmicamente de PE para PE** a cada pulso de *clock* (análogo ao sangue bombeado pelo coração — daí *systolic*), sem nunca retornar valores intermediários a um *register file* central.

### 4.2 Regimes de *Dataflow*: *Weight-Stationary* vs. *Output-Stationary*

A forma como matrizes $C = A \times B$ ($M \times K$ vezes $K \times N$) são mapeadas sobre o arranjo $R \times C$ de PEs define o *dataflow*:

1. ***Dataflow Weight-Stationary* (WS)** *(usado na MXU do Google TPU)*:
   * **Mecanismo:** O *tile* de pesos $W$ ($K \times N$) é pré-carregado nos registradores locais dos PEs e **mantido estacionário**. Vetores de ativação (linhas de $A$) fluem da esquerda para a direita pelas linhas; somas parciais (`psum`) fluem de cima para baixo pelas colunas, acumulando $psum_{\text{out}} = psum_{\text{in}} + a \times w$.
   * **Temporização Inclinada (*Wavefront*):** Para garantir que somas parciais cheguem a cada PE no ciclo de *clock* exato que seu elemento de ativação correspondente, as entradas na linha $r$ são atrasadas em $r$ ciclos de *clock* (inclinação triangular).
   * ***Trade-off*:** Zero movimento de pesos durante os $M$ passos de ativação! Ideal quando $M$ (*batch size* ou comprimento do *prompt* de *prefill*) é grande o suficiente ($M \ge R$) para amortizar os ciclos de pré-carregamento dos pesos. **Fraqueza:** Se $M=1$ (*decode* de *LLM* de requisição única), apenas 1 vetor de ativação entra enquanto o *tile* de pesos foi carregado para 1 único uso — a latência de carregamento de pesos domina e a utilização do arranjo colapsa!

2. ***Dataflow Output-Stationary* (OS)** *(comum em NPUs de borda/móveis e certos motores GEMM)*:
   * **Mecanismo:** Cada PE detém um elemento de saída $C_{i,j}$ em um registrador acumulador dedicado de alta precisão (FP32/INT32) **mantido estacionário**. Elementos de ativação $A_{i,k}$ fluem horizontalmente e elementos de peso $B_{k,j}$ fluem verticalmente através da grade; após $K$ ciclos, o $C_{i,j}$ concluído é drenado para fora.
   * ***Trade-off*:** Elimina a movimentação de somas parciais largas de 32 bits entre PEs a cada ciclo (reduzindo energia nos fios e tráfego de precisão do acumulador), maximizando o reuso quando $K$ (dimensão interna de redução, ex. $d_{\text{model}} = 4096$ ou $8192$) é grande.

3. ***Dataflow* Espacial Dedicado / Escalonado pelo Compilador** *(ex. Groq TSP, Cerebras)*:
   * Elimina caches de hardware, árbitros dinâmicos e controladores DRAM em favor de SRAM *on-chip* massiva (centenas de MB) e **roteamento espacial/VLIW determinístico**. O compilador sabe estaticamente o ciclo exato em que cada byte chega a cada ALU, entregando ***tail latency* de *zero-jitter*** — ao custo de *static tensor shapes* estritos e *multi-chip sharding* caso os pesos excedam a SRAM *on-chip*.

---

## 5. Comparação de Linha do Tempo de Execução: CPU vs. GPU vs. NPU

O diagrama abaixo traça como cada arquitetura lida com sua carga de trabalho característica: um passo de controle/memória imprevisível na CPU, um *kernel* paralelo travado em HBM na GPU e uma onda sistólica *Weight-Stationary* inclinada de $2 \times 2$ na NPU.

```mermaid
sequenceDiagram
    autonumber
    participant CPU as "Core da CPU (OoO + L1/L3)"
    participant GPU_S as "GPU Warp Scheduler"
    participant GPU_W0 as "GPU Warp 0"
    participant GPU_W1 as "GPU Warp 1"
    participant NPU_PE as "Grade Sistólica NPU (WS)"

    Note over CPU: Execução Otimizada para Latência (Single Thread)
    CPU->>CPU: Fetch/Decode + Predição de Desvio TAGE
    CPU->>CPU: Carregar X -> Miss L1/L3 (~85 ns de stall no ROB)
    CPU->>CPU: OoO executa ops independentes i+1..i+40 enquanto espera
    CPU->>CPU: X chega -> retire em ordem

    Note over GPU_S,GPU_W1: Execução Otimizada para Throughput (Oversubscription de 0 Ciclos)
    GPU_S->>GPU_W0: Ciclo 1 - Emitir LDG da HBM (trava ~400 ciclos)
    GPU_S->>GPU_W1: Ciclo 2 - Troca em 0 ciclos, emitir Tensor Core MMA
    GPU_S->>GPU_W1: Ciclos 3..N - Manter ALUs saturadas com 64 warps
    GPU_W0-->>GPU_S: Ciclo 401 - Scoreboard marca Warp 0 como Pronto

    Note over NPU_PE: Dataflow Sistólico Weight-Stationary (Zero Busca de Instr por MAC)
    NPU_PE->>NPU_PE: Pré-carregar Tile de Pesos W nos registradores dos PEs (estacionário)
    NPU_PE->>NPU_PE: Ciclo t - Enviar A[0,0] para PE(0,0), computar psum
    NPU_PE->>NPU_PE: Ciclo t+1 - Encaminhar A[0,0] Leste para PE(0,1), psum Sul para PE(1,0)
    NPU_PE->>NPU_PE: Ciclo t+K - Drenar linha de saída concluída C[0,*] para SRAM
```

---

## 6. Resumo Comparativo e Mapeamento de Cargas de Trabalho de Inferência de LLMs

| Dimensão | CPU (MIMD + SIMD) | GPU (SIMT) | NPU / *Systolic Array* |
| :--- | :--- | :--- | :--- |
| **Objetivo Primário de Otimização** | Latência mínima de *thread* única | *Throughput* paralelo máximo | Máximo de TOPS/Watt em *matmuls* densos e estáticos |
| **Mecanismo de Ocultação de Latência** | Caches L1/L2/L3 grandes + ROB OoO | *Oversubscription* massivo de *threads*/*warps* (troca em 0 ciclos) | *Prefetch* em SRAM escalonado por compilador + *pipelining* espacial |
| **Tratamento de Desvios (*Branches*)** | Preditor TAGE em hardware (~15–20 ciclos de *mispredict*) | Máscaras de *warp* predicadas (serializa caminhos divergentes) | Fraco/ausente; exige formas estáticas ou *fallback* para o *host* |
| **Papel Ideal na Inferência de LLMs** | *Parsing* HTTP/gRPC, *tokenization* BPE, escalonador de *continuous batching*, mascaramento gramatical FSM | **GEMM de *Prefill*** (*Tensor Cores*) e **GEMV de *Decode*** (alta largura de banda HBM + paralelismo de *warps*) | ***Prefill* de alto *batch*** e **GEMM denso de forma fixa**; sofre no *decode* $M=1$ sem *weight streaming*/*batching* |
| **Modo de Falha Típico** | Fica faminta em *matmuls* densos de Transformer (gargalo de computação e largura de banda DDR5) | *Warp divergence* em roteamento MoE irregular / *sampling*; grades minúsculas ($M=1$) subutilizam os SMs | Subutilização severa do arranjo quando $M \ll \text{ArrayDim}$ (ex.: 1 linha ativa em um arranjo $128 \times 128$ = $0{,}78\%$ de utilização de MACs) |

### Implicação Concreta na Inferência de LLMs: Por que Arranjos $128 \times 128$ Odeiam *Decode* com `batch=1`
Durante o *Prefill* de um *prompt* de 2.048 *tokens* ($M = 2048$), um *systolic array Weight-Stationary* de $128 \times 128$ (ou unidade MMA de *Tensor Core*) processa $16$ *tiles* completos de $128$ linhas em sequência contínua, mantendo todos os **16.384 PEs ativos simultaneamente** (~90%+ de utilização de computação).

Durante o *Autoregressive Decode* com `batch_size = 1` ($M = 1$):
* Apenas **1 vetor de ativação** flui por cada *tile* de pesos!
* Em um arranjo *Weight-Stationary* de $128 \times 128$, você gasta 128 ciclos carregando pesos e apenas **1 ciclo** transmitindo o vetor do *token* — a menos que você agrupe em *batch* $B \ge 64\text{--}128$ requisições de *decode* concorrentes juntas (transformando o GEMV de volta em GEMM, que é a motivação central por trás do *Continuous Batching* no Estágio 4) ou dependa de **HBM3e de alta largura de banda + *warps* SIMT da GPU** para transmitir pesos diretamente para registradores CUDA/*Tensor*.

---

## Navegação

* **Anterior:** [01 — Hierarquia de Memória e Barramentos](./01-memory-hierarchy-and-buses.md)
* **Subir:** [Índice do Estágio 1](./README.md)
* **Próximo:** [03 — Internals do Linux para E/S e Memória](./03-linux-internals-for-io-and-memory.md)
