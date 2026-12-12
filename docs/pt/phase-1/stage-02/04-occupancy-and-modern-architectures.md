# 04 — Ocupação e Arquiteturas Modernas (Hopper e Blackwell)

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [03 — Unidades de Computação: CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md) | Próximo: [05 — Telemetria de Hardware](./05-hardware-telemetry.md)

---

Este documento explica quantas tarefas paralelas podem residir em uma unidade de processamento de GPU ao mesmo tempo — e por que saturar GPUs modernas depende de ocultar a latência do *pipeline* em vez de maximizar a ocupação. Em seguida, detalha as inovações de hardware nas arquiteturas Hopper e Blackwell da NVIDIA construídas especificamente para inferência de Transformers em larga escala.

## Conceitos e Terminologia Central

Cada termo técnico, sigla, unidade de hardware e conceito de inferência usado neste guia é definido abaixo em ordem de dependência:

* **SM (*Streaming Multiprocessor*), GPC (*Graphics Processing Cluster*), *Warp*, *Warpgroup* e CTA:** Um **SM** é um complexo de processamento independente na GPU; um **GPC** é um agrupamento em hardware de múltiplos SMs. Um *Warp* são 32 *threads* executando juntas; um *Warpgroup* (Hopper+) são 4 *warps* consecutivos (128 *threads*). Um **CTA (*Cooperative Thread Array*)**, ou *Thread Block*, é um grupo de *warps* escalonado para um único SM pela *GigaThread Engine* (distribuidor global de trabalho).
* ***Register File*, *Shared Memory* (SMEM), Cache L1/L2, *Local Memory* e HBM3/HBM3e:** Cada SM tem um *Register File* de 256 KB (65.536 registradores de 32 bits) e um reservatório SRAM unificado dividido entre **SMEM** (*scratchpad* gerenciada pelo programador) e **Cache L1**. *Local Memory* é armazenamento de *spill* de registradores fisicamente na **HBM3/HBM3e** fora do chip (*High Bandwidth Memory*). A **Cache L2** é compartilhada entre todos os SMs.
* ***SM Occupancy* (Teórica vs. Alcançada):** *Theoretical Occupancy* é a razão entre *warps* residentes por SM e o máximo de hardware do SM (64 *warps*/SM na Ampere/Hopper/Blackwell, 48 na Ada Lovelace), limitada por *slots* de bloco, *slots* de *warp*, registradores e SMEM. *Achieved Occupancy* é a ocupação real média no tempo medida via contadores de hardware (**DCGM `sm_occupancy`** ou **Nsight Compute `sm__warps_active.avg.pct_of_peak_sustained_active`**).
* ***Wave Quantization* / *Tail Effect* e *Barrier Skew* (`__syncthreads()`):** *Wave Quantization* ocorre quando o número de CTAs não é múltiplo exato da capacidade de SMs, deixando a maioria dos SMs ociosa na onda parcial final. *Barrier Skew* ocorre quando *warps* rápidos esperam em `__syncthreads()` pelo *warp* mais lento do CTA, mantendo SMEM/registradores travados.
* **Lei de Little ($L = \lambda \times W$), ILP e Cargas Vetorizadas (`float4` / `LDG.E.128`):** A **Lei de Little** afirma que a concorrência necessária ($L$) é igual ao *throughput* ($\lambda$) multiplicado pela latência do *pipeline* ($W$). **ILP (*Instruction-Level Parallelism*)** — emitir múltiplas operações independentes por *thread*, como quatro cargas de 128 bits `float4` (`LDG.E.128`) — permite que menos *warps* ocultem a latência da HBM.
* ***Compute Capability* (`cc`), Nó de Processo (`TSMC 4N`/`4NP`) e *Reticle Limit*:** *Compute Capability* identifica a geração de hardware da GPU (`9.0` = Hopper, `10.0` = Blackwell). **TSMC 4N/4NP** são nós de fabricação de semicondutores. O *Reticle Limit* (~$858\text{ mm}^2$) é a área física máxima de um único *silicon die* que o equipamento de litografia consegue imprimir em uma exposição.
* **TMA (*Tensor Memory Accelerator*), DMA e `CUtensorMap`:** **DMA (*Direct Memory Access*)** é hardware que copia memória autonomamente sem prender *threads* de computação. O **TMA** da Hopper é um motor DMA por SM: uma única *thread* passa um descritor *Tensor Map* de 64 bytes (**`CUtensorMap`**) e o TMA copia *tiles* de até 5D entre HBM/L2 e SMEM, lidando com recorte de bordas, ***XOR swizzling*** (prevenção de *bank conflicts*) e ***TMA Multicast*** entre *clusters*.
* **`cp.async` vs. `mbarrier`:** **`cp.async`** (Ampere) é uma cópia assíncrona global-para-SMEM por *thread*; **`mbarrier`** (Hopper) é uma barreira assíncrona em hardware na SMEM que rastreia *transaction bytes* esperados e inverte a fase automaticamente quando o TMA termina.
* ***Warp Specialization* e Realocação Dinâmica de Registradores (`setmaxnreg`):** Atribuir *warps* produtores (carregamento de dados via TMA) e *warps* consumidores (matemática `wgmma.mma_async`) dentro de um CTA, usando `setmaxnreg.dec.sync` / `setmaxnreg.inc.sync` para transferir orçamento de registradores dos produtores para os consumidores.
* ***Thread Block Cluster* e DSMEM (*Distributed Shared Memory*):** Um *Cluster* da Hopper co-escalona 2–16 CTAs simultaneamente dentro de um GPC sobre uma rede SM-para-SM, permitindo que leiam, escrevam e realizem atômicas diretamente na SMEM uns dos outros via **DSMEM** (`mapa.shared::cluster`).
* ***Transformer Engine* (rastreamento de `amax`) e NVLink 4.0:** O *Transformer Engine* rastreia máximos absolutos por tensor (`amax`) para escalar dinamicamente tensores FP8 (`E4M3`/`E5M2`). **NVLink 4.0** é uma interconexão bidirecional GPU-para-GPU de 900 GB/s usada para coletivas **`AllReduce`** de *Tensor Parallelism* (**TP**).
* ***Chiplet Dual-Die* da Blackwell, NV-HBI, NCCL, Kubernetes e NUMA:** Para contornar o *reticle limit*, a Blackwell une dois *dies* de computação sobre **NV-HBI (*NVIDIA High-Bandwidth Interface*)**, uma ponte de silício coerente em cache de 10 TB/s. Para CUDA, **NCCL** (*NVIDIA Collective Communications Library*) e **Kubernetes** (orquestrador de contêineres), a B200 aparece como uma única GPU unificada sem divisão **NUMA** (*Non-Uniform Memory Access*).
* ***Tensor Cores* de 5ª Geração, TMEM, `tcgen05.mma` e MXFP4 / NVFP4:** A Blackwell adiciona 256 KB/SM de **TMEM (*Tensor Memory*)** para acumuladores matriciais, **`tcgen05.mma`** emitida por *thread* única (incluindo MMA cooperativa de 2 CTAs) e **FP4 *Microscaled* nativo (`MXFP4`/`NVFP4`)** entregando até 9 PFLOPS densos (18 PFLOPS esparsos).
* **NVLink 5.0, NVL72, *Expert Parallelism* de MoE (`AllToAll`), NVLink-C2C e Descompressão em Hardware:** **NVLink 5.0** fornece 1,8 TB/s bidirecionais por GPU (escalando para *racks* **NVL72** de 72 GPUs para roteamento `AllToAll` de *Mixture-of-Experts* **MoE**). **NVLink-C2C** é um enlace coerente de 900 GB/s entre GPUs Blackwell e uma **CPU ARM Grace** (memória `LPDDR5X`) para *offloading* de *KV-cache*. O ***Hardware Decompression Engine*** descompacta **LZ4, Snappy e Deflate** a 800 GB/s para *checkpoints* e *pipelines* de **RAG** (*Retrieval-Augmented Generation*).
* **Exemplos de *Kernels* de LLMs:** **CUTLASS 3.x** (biblioteca de *templates* da NVIDIA), **FlashAttention-3**, **Split-K GEMM**, **LayerNorm**, *Prefill* e *Decode*.

---

## 1. *Occupancy* do SM: Teoria, Limitadores e Realidade

Um SM oculta a latência de ~400 ciclos da leitura da HBM trocando instantaneamente para outro *warp* residente sempre que o *warp* atual trava. ***SM Occupancy*** mede quão cheio está esse "banco de espera" de *warps* — especificamente, a razão entre *warps* ativos residentes em um SM e o número máximo arquitetural de *warps* residentes suportado por aquele SM:

$$\text{Ocupação Teórica} = \frac{\text{Warps Residentes por SM}}{\text{Máx. Warps por SM}}$$

Em Ampere (A100), Hopper (H100/H200) e Blackwell (B200), o máximo é **$64$ *warps* ($2048$ *threads*) por SM** (em Ada Lovelace L40S / cc 8.9, o máximo é **$48$ *warps* / $1536$ *threads***).

### Limitadores de Recursos de Hardware (*Occupancy* Teórica)

Quando a *GigaThread Engine* escalona *Thread Blocks* (CTAs) em um SM, o número máximo de CTAs que podem co-residir simultaneamente em um SM é o **mínimo** de quatro restrições independentes de hardware:

$$\text{CTAs/SM} = \min\!\left(\text{Máx CTAs/SM},\; \left\lfloor \frac{\text{Máx Warps/SM}}{\text{Warps/CTA}} \right\rfloor,\; \left\lfloor \frac{\text{Regs/SM}}{\text{Regs/CTA}} \right\rfloor,\; \left\lfloor \frac{\text{SMEM/SM}}{\text{SMEM/CTA}} \right\rfloor\right)$$

Limites concretos da Hopper (H100) por SM:
1. **Limite de *Slots* de Bloco:** Máx. **$32$ CTAs/SM**. (Um CTA minúsculo de 1 *warp* ainda fica limitado a $32$ *warps*/SM $= 50\%$ de *occupancy* porque os *slots* de bloco acabam em $32$!).
2. **Limite de *Slots* de *Warp*:** Máx. **$64$ *warps*/SM** (ex.: se `blockDim = 256` = $8$ *warps*, máx. $8$ CTAs/SM).
3. **Limite do *Register File*:** **$65.536$ registradores de 32 bits/SM**.
   * *Exemplo Trabalhado:* Suponha que um *kernel* FlashAttention use $256$ *threads*/CTA ($8$ *warps*) e compile para $96$ registradores/*thread*.
   * Registradores por *warp* = $96 \times 32 = 3072$ (alinhado à granularidade de 256 regs $\to 3072$).
   * Registradores por CTA = $8 \times 3072 = 24.576$ registradores.
   * $\lfloor 65536 / 24576 \rfloor = \mathbf{2\text{ CTAs/SM}} \implies 16\text{ warps/SM} \implies \mathbf{25\%\text{ de Ocupação Teórica}}$.
   * *Efeito Penhasco (Cliff Effect):* Usar apenas **$129$ registradores/*thread*** faz o uso do CTA saltar para $8 \times (136 \times 32) = 34.816$ registradores $\implies$ apenas **$1\text{ CTA/SM}$ ($12{,}5\%$ de *occupancy*)**!
4. **Limite de *Shared Memory*:** Máx. **$228\text{ KB}$ ($233.472\text{ B}$) SMEM/SM** na H100.
   * *Exemplo Trabalhado:* Um *kernel* CUTLASS GEMM aloca **$120\text{ KB}$** de SMEM por CTA para *tiles* $A/B$ em *double-buffer* multi-estágio. Mesmo usando apenas $16$ registradores/*thread*, $\lfloor 228 / 120 \rfloor = \mathbf{1\text{ CTA/SM}}$.

### *Occupancy* Teórica vs. Alcançada

***Achieved Occupancy*** (medida empiricamente via contadores de hardware, ex.: DCGM `sm_occupancy` ou Nsight Compute `sm__warps_active.avg.pct_of_peak_sustained_active`) é estritamente $\le$ Ocupação Teórica devido à dinâmica de tempo de execução:
1. ***Wave Quantization* / *Tail Effect*:** Se um *grid* lança $150$ CTAs em $132$ SMs (com capacidade de $1$ CTA/SM), a Onda 1 atinge $100\%$ da ocupação teórica em todos os $132$ SMs, enquanto a Onda 2 roda $18$ CTAs em $18$ SMs e deixa $114$ SMs completamente vazios ($0\%$ de ocupação), puxando a ocupação alcançada média no tempo para $\sim 57\%$ da teórica!
2. ***Barrier Skew* Intra-CTA (`__syncthreads()`):** *Warps* que atingem `exit` ou esperam em barreiras permanecem residentes — mantendo SMEM/registradores travados — até o *warp* mais lento do CTA terminar.
3. **Tamanho Pequeno de *Grid*:** *Decode* com `batch_size = 1` com cabeças KV não divididas pode lançar apenas $32$ CTAs em $132$ SMs ($\le 24\%$ de cobertura de SM independentemente do tamanho do bloco).

---

## 2. Por que 100% de *Occupancy* NÃO é Necessária: Lei de Little para Ocultação de Latência

Um mito persistente na programação CUDA é que maior *occupancy* sempre equivale a maior desempenho. Na realidade, ***occupancy* é apenas um meio para ocultar a latência do *pipeline***, governado pela **Lei de Little** — o mesmo princípio da teoria de filas usado em redes e bancos de dados:

$$L = \lambda \times W$$

Onde:
* $L$ = **concorrência** necessária (operações ou bytes em voo por SM) para manter o *pipeline* de hardware 100% ocupado,
* $\lambda$ = **taxa de emissão / *throughput* de pico** do hardware por SM,
* $W$ = **latência do *pipeline*** de hardware (ciclos).

Pense em uma rodovia com ida e volta de 400 ciclos: uma vez que carros suficientes ($L$) estejam na estrada para manter a cabine de pedágio ($\lambda$) ocupada em cada único ciclo, adicionar mais carros não aumenta o *throughput* — apenas causa congestionamento. Em um SM, empurrar a *occupancy* para $100\%$ encolhe os registradores e a *Shared Memory* disponíveis por *thread*, forçando *tiles* menores ou *spills* de registradores. Em vez disso, *kernels* de *LLM* de ponta miram a *occupancy mínima* necessária para satisfazer a Lei de Little, dedicando todos os registradores e SRAM restantes a *tiles* matriciais maiores.

### Prova Quantitativa 1: Tensor Core GEMM *Compute-Bound* (H100)
* A latência de um *pipe* `wgmma` é de $\sim 16$–$32$ ciclos, e cada sub-partição tem $1$ *Tensor Core* capaz de aceitar $1$ macro-instrução a cada poucos ciclos.
* Com apenas **$1$ *warpgroup* ($4$ *warps* = $6{,}25\%$ de *occupancy*)** emitindo instruções `wgmma` independentes em sequência contínua (ou **$2$ *warpgroups* = $8$ *warps* = $12{,}5\%$ de *occupancy***), o *pipeline* do *Tensor Core* fica $100\%$ saturado!
* *Kernels* CUTLASS / FlashAttention-3 de alto desempenho miram deliberadamente **$25\%$–$50\%$ de *occupancy*** ($16$–$32$ *warps*/SM) para que cada *thread* possa manter grandes *tiles* acumuladores FP32 de $64 \times 128$ em **registradores** (até $200+$ registradores/*thread*) e *buffers* profundos de *pipeline* multi-estágio na *Shared Memory* (até $228\text{ KB}$/SM) sem fazer *spill* para *Local Memory*.

### Prova Quantitativa 2: *Decode* *Memory-Bandwidth-Bound* (H100)
* Largura de Banda de Pico HBM3 da H100 = $3{,}35\text{ TB/s}$ entre $132$ SMs $\implies \mathbf{25{,}38\text{ GB/s por SM}}$.
* No *clock* de $1{,}83\text{ GHz}$, $\lambda = \frac{25{,}38\text{ GB/s}}{1{,}83\text{ GHz}} \approx \mathbf{13{,}9\text{ bytes/ciclo por SM}}$.
* Latência de ida e volta da HBM3 $W \approx 400\text{ ns} \approx \mathbf{732\text{ ciclos}}$.
* Pela Lei de Little, bytes necessários em voo por SM para saturar completamente a HBM3:
  $$L = 13{,}9\text{ B/ciclo} \times 732\text{ ciclos} \approx \mathbf{10{,}17\text{ KB por SM}}$$
* Se cada *warp* emite uma única carga vetorizada `float4` (`LDG.E.128`), $1$ *warp* coloca $32 \times 16\text{ B} = \mathbf{512\text{ bytes}}$ em voo. Assim, $10.170 / 512 \approx \mathbf{20\text{ warps/SM}}$ (**$31{,}25\%$ de *occupancy***) satura a HBM3! Melhor ainda, se cada *thread* emite **$4$ cargas `float4` independentes** antes de computar (**ILP = 4** via *loop unrolling*), apenas **$5$–$8$ *warps*/SM ($\sim 12{,}5\%$ de *occupancy*)** mantêm $10+\text{ KB}$ em voo por SM!

---

## 3. Arquitetura NVIDIA Hopper (H100 / H200)

Hopper (*Compute Capability* `9.0`, TSMC 4N, $80\text{B}$ transistores) introduziu quatro primitivas de hardware especificamente projetadas para quebrar gargalos de *prefill*/*decode* de Transformers:

### 1. TMA (*Tensor Memory Accelerator*)
Antes da Hopper (`cp.async` da Ampere), toda *thread* em um *warp* precisava calcular seu próprio *offset* de ponteiro global 1D, verificar condições de contorno do tensor (`if (row < M && col < N)`) e emitir instruções individuais `cp.async.cg` de 16 bytes — queimando registradores, ciclos de ALU e *slots* de emissão da LSU.

O **TMA** da Hopper é um **motor DMA de hardware dedicado dentro de cada SM**:
* **Emissão por *Thread* Única:** Uma **única *thread*** (*thread* líder de um *warp* produtor) executa `cp.async.bulk.tensor.2d.shared::cluster.global` passando apenas um descritor ***Tensor Map* (`CUtensorMap`)** de 64 bytes e coordenadas $(x, y, z, \dots)$ (tensores de até 5D).
* **Execução Autônoma em Hardware:** O TMA calcula autonomamente todos os *strides* multidimensionais, recorta elementos fora dos limites para zero, aplica ***swizzling* na *Shared Memory*** (`128B`/`64B`/`32B`) em tempo real para evitar *bank conflicts* e copia um *tile* inteiro (ex.: $64 \times 128$ FP16 = $16\text{ KB}$) diretamente da HBM/L2 para a *Shared Memory* com **zero consumo de registradores**!
* ***TMA Multicast*:** Dentro de um *Thread Block Cluster*, uma única leitura TMA da HBM/L2 pode fazer ***multicast*** de *tiles* de matriz idênticos (ex.: *tile* de pesos $B$ reutilizado através de linhas do *batch*) para a *Shared Memory* de *múltiplos SMs simultaneamente*, cortando o tráfego de leitura L2/HBM.
* **Barreiras Assíncronas (`mbarrier`):** Em vez de bloquear um CTA inteiro com `__syncthreads()`, o TMA incrementa *transaction bytes* em hardware em um objeto `mbarrier` na *Shared Memory* e limpa a fase da barreira automaticamente assim que a contagem exata de bytes aterrissa na SRAM.

### 2. *Warp Specialization* (*Dataflow* Produtor-Consumidor)
Combinando TMA + `mbarrier` + `wgmma`, *kernels* da Hopper (ex.: **FlashAttention-3**, **CUTLASS 3.x**) desacoplam *warps* dentro de um CTA em papéis especializados:
* ***Warpgroup* Produtor (1 *warp* / 1 *warpgroup*):** Emite continuamente cargas TMA em um *ring buffer* circular na *Shared Memory* (`Stages 0..3`) e libera orçamento de registradores via `setmaxnreg.dec.sync` (reduzindo para ex. $24$–$40$ regs/*thread*!).
* ***Warpgroup(s)* Consumidor(es) (1–2 *warpgroups*):** Reivindicam os registradores liberados via `setmaxnreg.inc.sync` (até $232$–$240$ regs/*thread*!), esperam na `mbarrier`, executam `wgmma.mma_async` diretamente nos *tiles* da SMEM e sobrepõem matemática de *Softmax*/epílogo com a próxima carga TMA.

### 3. *Thread Block Clusters* e *Distributed Shared Memory* (DSMEM)
Hopper insere um novo nível na hierarquia CUDA entre *Grid* e *Block*: o ***Thread Block Cluster*** (tipicamente $2, 4, 8,$ até $16$ CTAs).
* O hardware garante que todos os CTAs em um *Cluster* executam **simultaneamente** em SMs dentro do mesmo **GPC (*Graphics Processing Cluster*)**, conectados por uma **rede SM-para-SM** dedicada.
* *Threads* no CTA $0$ podem ler, escrever e realizar atômicas em hardware diretamente dentro da *Shared Memory* do CTA $1$ via **DSMEM** (`mapa.shared::cluster`) sem nunca tocar L2 ou HBM! Crucial para reduções entre SMs (ex.: epílogos de Split-K GEMM, LayerNorm ou reduções FlashAttention em anel).

### 4. *Transformer Engine* e NVLink 4.0
* ***Transformer Engine*:** Sistema de hardware/software (rastreamento histórico de `amax` + fatores de escala dinâmicos) habilitando execução contínua em FP8 (`E4M3`/`E5M2`) com *fallback*/reescalonamento automático por camada.
* **NVLink 4.0:** $18$ enlaces por H100 SXM5 $\times$ $50\text{ GB/s}$ bidirecionais = **$900\text{ GB/s}$** de interconexão GPU-para-GPU (450 GB/s em cada direção), essencial para `AllReduce` de *Tensor Parallel* com baixa latência durante o *decode*.

---

## 4. Arquitetura NVIDIA Blackwell (B200 / GB200)

Máquinas modernas de litografia só conseguem imprimir um único chip de silício até o ***reticle limit*** ($\sim 858\text{ mm}^2$). A Hopper H100 já está bem nesse teto físico, o que significa que a NVIDIA não podia mais simplesmente fazer um *die* monolítico maior para dobrar computação e *stacks* HBM. Blackwell (*Compute Capability* `10.0`, TSMC 4NP, $208\text{B}$ transistores) ultrapassa os limites de *reticle* de *die* único através de uma **arquitetura *chiplet dual-die* coerente**:

### 1. *Chiplet Dual-Die* e NV-HBI de 10 TB/s
* **Solução para o *Reticle Limit*:** Blackwell une **dois *dies* de computação de *reticle* completo** lado a lado sobre uma ponte *silicon interposer* ultradensa chamada **NV-HBI (*NVIDIA High-Bandwidth Interface*)**.
* **Interconexão Coerente de 10 TB/s:** NV-HBI fornece **$10\text{ TB/s}$** de largura de banda chip-para-chip — excedendo os $8{,}0\text{ TB/s}$ de largura de banda HBM3e — mantendo total **coerência de cache através da cache L2 unificada de 126 MB**. Para o software CUDA, Kubernetes e NCCL, a B200 aparece como **uma única GPU monolítica** (zero gerenciamento NUMA por programador necessário entre os dois *dies*).

### 2. *Tensor Cores* de 5ª Geração, TMEM e MXFP4/NVFP4 Nativo
* **FP4 *Microscaled* Nativo (MXFP4 / NVFP4):** Suporte de hardware para FP4 escalado por bloco (`E2M1` + fatores de escala `E4M3` por 16 ou `E8M0` por 32) diretamente dentro do *pipeline* do *Tensor Core*, entregando **$9\text{ PFLOPS}$ densos ($18\text{ PFLOPS}$ esparsos)** por B200 — $4{,}5\times$ o pico denso FP8 da Hopper ($1{,}98\text{ PFLOPS}$).
* **TMEM (*Tensor Memory* — 256 KB/SM):** Memória acumuladora matricial dedicada separada dos registradores de propósito geral, removendo a pressão de registradores durante *tiles* MMA massivos de $128 \times 256$ e habilitando **`tcgen05.mma` cooperativa de 2 CTAs** onde dois SMs compartilham operandos sobre DSMEM.

### 3. NVLink 5.0, NVLink-C2C e Motor de Descompressão (*Decompression Engine*)
* **NVLink 5.0:** $18$ enlaces $\times$ $100\text{ GB/s}$ = **$1{,}8\text{ TB/s}$** bidirecionais por GPU ($2\times$ Hopper), escalando para domínios NVLink de 72 GPUs (**NVL72**) provendo malha agregada de $130\text{ TB/s}$ para *Expert Parallelism* massivo de MoE (`AllToAll`).
* **NVLink-C2C (Grace Blackwell GB200):** Enlace chip-para-chip coerente de **$900\text{ GB/s}$** bidirecionais conectando duas GPUs Blackwell a uma **CPU ARM Grace** NVIDIA (com até $480\text{ GB}$ LPDDR5X). Permite que SMs Blackwell acessem a memória da CPU em alta largura de banda sobre endereçamento virtual unificado — transformando *KV cache* com *CPU-offload* e *streaming* de pesos no *cold-start*.
* ***Hardware Decompression Engine*:** Unidade de silício dedicada descomprimindo formatos LZ4, Snappy e Deflate a até **$800\text{ GB/s}$** diretamente para HBM/L2, acelerando carregamento de *checkpoints* e *pipelines* de dados KV/RAG comprimidos.

```mermaid
flowchart TD
    subgraph B200["NVIDIA Blackwell B200 (Dispositivo CUDA Único Unificado, 208B Transistores)"]
        direction LR
        subgraph DIE0["Compute Die 0 (4 Stacks HBM3e = 96 GB, 4 TB/s)"]
            SM_D0["SMs (256KB RF + 256KB TMEM + 256KB L1/SMEM + TMA + TC 5ª Ger.)"]
            L2_D0["Fatia de Cache L2 de 63 MB"]
            SM_D0 <--> L2_D0
        end

        NVHBI["Ponte NV-HBI: Interconexão Coerente Chip-a-Chip de 10 TB/s"]

        subgraph DIE1["Compute Die 1 (4 Stacks HBM3e = 96 GB, 4 TB/s)"]
            SM_D1["SMs (256KB RF + 256KB TMEM + 256KB L1/SMEM + TMA + TC 5ª Ger.)"]
            L2_D1["Fatia de Cache L2 de 63 MB"]
            SM_D1 <--> L2_D1
        end

        L2_D0 <-->|"Cache-Coherent"| NVHBI
        NVHBI <-->|"Cache-Coherent"| L2_D1
    end

    DECOMP["Hardware Decompression Engine (800 GB/s LZ4/Snappy/Deflate)"] --> B200
    NVL5["Malha Switch NVLink 5.0 (1,8 TB/s Bidir / GPU, até NVL72)"] <--> B200
    C2C["NVLink-C2C (900 GB/s Coerente para Grace CPU LPDDR5X na GB200)"] <--> B200
```

---

## 5. `cp.async` (Ampere) vs. Movimentação de Dados *Warp-Specialized* com TMA da Hopper

```mermaid
sequenceDiagram
    autonumber
    participant Prod as "Warp Produtor (32 Threads)"
    participant Cons as "Warpgroup Consumidor (128 Threads)"
    participant TMA as "DMA em Hardware TMA da Hopper"
    participant SMEM as "Shared Memory + mbarrier"
    participant TC as "Tensor Cores (wgmma)"

    Note over Prod,TC: Padrão Legado Ampere (Todos os Warps Fazem Matemática de Endereço + cp.async)
    Cons->>Cons: Toda thread calcula ponteiros globais 1D e checa limites
    Cons->>SMEM: 128 threads emitem instruções cp.async de 16B (alta carga RF/ALU)
    Cons->>Cons: cp.async.wait_group + __syncthreads() (todo o CTA trava)

    Note over Prod,TC: Padrão Hopper Warp-Specialized TMA + wgmma (Sobreposição Zero-Stall)
    Prod->>Prod: setmaxnreg.dec (libera registradores para Consumidor)
    Cons->>Cons: setmaxnreg.inc (expande registradores acumuladores)
    Prod->>TMA: Única thread emite 1 cópia 2D TMA + mbarrier.expect_tx(16KB)
    TMA->>SMEM: DMA autônomo copia + faz swizzle do Tile K+1 direto para SMEM Estágio 1
    Note over Cons,TC: Concorrentemente no Estágio 0 (Zero espera pelo DMA do Estágio 1)
    Cons->>TC: Emitir wgmma.mma_async no descritor SMEM do Estágio 0
    TMA-->>SMEM: Tile K+1 concluído -> hardware inverte Fase 0 da mbarrier
    Cons->>SMEM: Esperar na Fase 0 da mbarrier (retorna imediatamente se já pronto)
    Cons->>TC: Emitir wgmma imediatamente no Estágio 1 enquanto TMA busca Estágio 2
```

---

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [03 — Unidades de Computação: CUDA Cores vs. Tensor Cores](./03-compute-units-cuda-vs-tensor-cores.md) | Próximo: [05 — Telemetria de Hardware](./05-hardware-telemetry.md)
