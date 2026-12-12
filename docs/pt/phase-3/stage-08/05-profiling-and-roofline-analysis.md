# 05 — *Profiling* e Análise *Roofline*

[Anterior: Algoritmos Exatos de Atenção](./04-exact-attention-algorithms-flashattention.md) | [Índice do Estágio 8](./README.md)

---

Este guia explica como medir a eficiência de hardware de um *kernel* de GPU usando as ferramentas de *profiling* da NVIDIA e o **Modelo *Roofline***, transformando gargalos de desempenho de adivinhações em correções exatas de engenharia. Cada ferramenta de *profiling*, contador de hardware, métrica de *stall* e termo *Roofline* usado abaixo é definido em ordem de dependência antes de seu primeiro uso.

## Conceitos e Terminologia Principais

### 1. Ferramentas de *Profiling* e Medição em Hardware
* ***Nsight Systems* (`nsys`) vs. *Nsight Compute* (`ncu`):** **`nsys`** é um *profiler* de linha do tempo em nível de sistema (microssegundos a segundos) para *threads* de CPU, intervalos de lançamento de *kernels*, *CUDA Streams* e transferências *PCIe*/*NVLink*. **`ncu`** é um *profiler* microarquitetural de *kernel* único que inspeciona contadores de hardware dentro da GPU.
* ***PMU* (*Hardware Performance Monitoring Unit*), Multiplexação de Contadores e *Kernel Replay*:** ***PMUs*** são contadores físicos de eventos dentro de cada ***SM* (*Streaming Multiprocessor*)**, *cache* e controlador de memória. Como um *SM* possui apenas 8–32 *slots* físicos de contadores, `ncu` coleta centenas de métricas via ***Kernel Replay***: ele tira um *snapshot* da memória da GPU, reexecuta o *kernel* 15–45+ vezes com diferentes grupos de contadores e restaura a memória entre passagens.

### 2. Execução em GPU, Camadas de Memória e Instruções
* ***Warp*, *CTA* (*Thread Block*), *Warp Scheduler* e *PC* (*Program Counter*):** Um ***warp*** são 32 *threads* executando juntas; um ***CTA*** é um *thread block* em um *SM*. A cada ciclo, o ***Warp Scheduler*** de um *SM* verifica o ***PC*** (endereço da instrução atual) de cada *warp* e escolhe um *warp* **elegível** (pronto) para emitir, ou registra por que ele está **travado** (*stalled*).
* **Camadas de Memória da GPU (`HBM/DRAM`, `L2`, `L1/TEX`, `SRAM`, `Local Memory`):** ***HBM/DRAM*** *off-chip* (~3.35 TB/s, ~500 ciclos de latência), ***L2 Cache*** compartilhado (~12 TB/s), ***L1/TEX Cache* e *Shared Memory* (*SRAM*)** por *SM* (~30+ TB/s, ~25 ciclos, 32 bancos) e ***Local Memory* (`lmem`)** (*HBM* *off-chip* usada quando registradores da *thread* sofrem *spill*).
* ***Pipelines* de Computação do *SM* (`Tensor Pipe`, `FP32 FMA`, `INT32`, `SFU / XU`, `LSU`):** ***Tensor Cores*** (`HMMA`/`GMMA`) executam matemática matricial; ***FP32 `FMA`*** e ***INT32*** executam matemática escalar de ponto flutuante/inteiro; ***SFU / XU*** (*Special Function Unit*) executa `exp2f` (`MUFU.EX2`) e raiz quadrada recíproca (`RSQ`); ***LSU*** (*Load/Store Unit*) cuida de operações de memória.
* **Instruções e Técnicas Principais (`LDG.E.128`, `LDL`/`STL`, `LDS`, `ldmatrix`, `SHFL`, `S2R`, `cp.async`, `TMA`, `bar.sync`, `mbarrier`, `XOR Swizzling`):** Carga global de 128 bits (`LDG.E.128`), carga/armazenamento de *register spill* (`LDL`/`STL`), carga de *shared memory* (`LDS`, `ldmatrix`), *warp shuffle* (`SHFL`), leitura de registrador especial (`S2R`), *DMA* assíncrono *HBM*-para-*SRAM* (`cp.async`, ***TMA*** do *Hopper*), barreiras (`bar.sync`, `mbarrier`) e ***XOR swizzling*** livre de *bank conflicts*.

### 3. *SpeedOfLight*, *Warp Stalls*, *Occupancy* e Efeitos de Onda
* ***SpeedOfLight* (`SOL`), `Compute (SM) %` e `Memory %`:** O resumo de topo do `ncu` mostrando a utilização de pico do *kernel* através dos *pipelines* de computação do *SM* (`sm__throughput...`) e subsistemas de memória (`gpu__compute_memory_throughput...`).
* **Motivos Críticos de *Warp Stall* (`Warp State Statistics`):**
  * **`stall_long_scoreboard`:** O *warp* está esperando por uma carga lenta fora do *SM* (`LDG` para L2/*HBM*, ou *register spill* `LDL`).
  * **`stall_math_pipe_throttle`:** Os operandos estão prontos, mas a unidade matemática alvo (*Tensor Core*, *FP32* ou *SFU*) está 100% ocupada.
  * **`stall_barrier`:** O *warp* está esperando em `__syncthreads()` / `bar.sync` / `mbarrier` pelos *warps* irmãos em seu *CTA*.
  * **`stall_short_scoreboard`:** O *warp* está esperando por uma operação rápida local ao *SM* (`LDS`/`ldmatrix`, acerto em L1, `SHFL`, `S2R`), frequentemente elevada por *bank conflicts* de *SRAM*.
* ***Occupancy* Teórico vs. Alcançado, Lei de *Little* e *ILP*:** ***Occupancy* teórico** é a fração máxima de *slots* de *warp* do *SM* que a pegada de *CTA*/registrador/*SRAM* de um *kernel* permite; ***occupancy* alcançado** (`sm__warps_active...`) é a fração ativa média no tempo. Pela **Lei de *Little*** ($\text{Concorrência} = \text{Largura de Banda} \times \text{Latência}$), *kernels* com alto ***ILP* (*Instruction-Level Parallelism*)** e `LDG.E.128` saturam a *HBM* com apenas 25–50% de *occupancy*.
* ***Wave Quantization*, *Persistent Kernels* e *Split-K*:** Lançar um *grid* de *CTAs* que não é múltiplo da contagem de *SMs* da GPU (ex.: 133 *CTAs* em 132 *SMs*) deixa *SMs* ociosos na onda final (***tail effect***). ***Persistent Kernels*** (1 *CTA*/*SM* puxando de uma fila de trabalho) e ***Split-K*** (dividindo redução matricial entre *CTAs*) eliminam ondas de cauda.

### 4. Modelo *Roofline* e Regimes de Inferência de *LLM*
* **Modelo *Roofline*, Intensidade Aritmética ($I$), *Ridge Point* ($I^*$) e *Roofline* Hierárquico:** Plota $I = \text{FLOPs} / \text{Bytes}$ contra o desempenho $P = \min(P_{\text{peak}}, \text{BW}_{\text{peak}} \times I)$ em um gráfico log-log. O ***Ridge Point*** ($I^* = P_{\text{peak}} / \text{BW}_{\text{peak}}$) separa a inclinação *memory-bound* do platô *compute-bound*. O ***Roofline* Hierárquico** plota tetos separados para *HBM* (`dram__bytes.sum`), L2 (`lts__t_bytes.sum`) e L1/*SMEM* (`l1tex__t_bytes.sum`) usando contadores *SASS* de *FLOPs* (`FADD`, `FMUL`, `FFMA`, `TensorOps`) e `gpu__time_duration.sum`.
* **Regimes de *LLM* e Correções (`Prefill GEMM`, `Decode GEMV`, `W4A16`/`FP8`, `2:4 Sparsity`, `Operator Fusion`, `Split-Q`, `FA-3 Ping-Pong`):** ***Prefill GEMM*** é *compute-bound*; ***Decode GEMV*** é *HBM-bound*. **Quantização *W4A16*/*FP8*** e ***Operator Fusion*** elevam $I$; ***2:4 Sparsity*** dobra o pico dos *Tensor Cores* via poda estruturada de 50%; ***Split-Q*** e ***FlashAttention-3 Ping-Pong*** cortam barreiras e sobrepõem *WGMMA* com *SFU Softmax*.

---

## 1. Mecânica do NVIDIA *Nsight Compute* (`ncu --set full`)

Ao otimizar um *pipeline* de inferência de *LLM*, o `torch.profiler` embutido do PyTorch mostra apenas nomes de operadores e durações totais de *kernels* — ele não consegue dizer *por que* um *kernel* está lento dentro da GPU. Para isso, você usa duas ferramentas complementares da NVIDIA em escalas de tempo diferentes:
* ***Nsight Systems* (`nsys`):** *Profiler* de linha do tempo em nível de sistema (microssegundos a segundos). Captura *threads* Python/C++ da CPU, chamadas de lançamento do *driver* *CUDA*, concorrência de *streams*, transferências *PCIe*/*NVLink* e intervalos de lançamento entre *kernels* — ideal para diagnosticar oportunidades de *CUDA Graph* e travamentos de sincronização *host-device*.
* ***Nsight Compute* (`ncu`):** *Profiler* microarquitetural de *kernel* único. Intercepta *kernels* *CUDA* individuais e consulta as ***Hardware Performance Monitoring Units* (*PMUs*)** da GPU dentro de cada *SM*, *cache* L1/*TEX*, fatia L2 e controlador *HBM* para reportar contagens exatas de ciclos, distribuições de *warp stall*, *bank conflicts* e utilização no *Roofline*.

### Invocação CLI em Produção

Nunca faça *profiling* de um laço inteiro de geração autorregressiva de 100 *tokens* com `--set full` — cada *kernel* analisado sofre *replay* dezenas de vezes. Isole a invocação exata do *kernel* alvo após o *warmup*:

```bash
# Fazer profiling de 1 lançamento de um kernel Triton/CUDA específico após pular iterações de warmup
ncu --set full \
    --kernel-name "regex:fused_add_rmsnorm.*" \
    --launch-skip 5 \
    --launch-count 1 \
    --target-processes all \
    -o rmsnorm_profile \
    python bench_kernel.py
```

* `--set full`: Coleta todas as seções embutidas de métricas (`SpeedOfLight`, `SpeedOfLight_RooflineChart`, `MemoryWorkloadAnalysis`, `ComputeWorkloadAnalysis`, `SchedulerStats`, `WarpStateStats`, `Occupancy`, `SourceCounters`).
* **Exportando resumo CSV/CLI sem interface gráfica:** `ncu --import rmsnorm_profile.ncu-rep --page details` ou `--csv --metrics ...`.

### Por que o `ncu` Reexecuta *Kernels*: Multiplexação de Contadores *PMU* de Hardware

Um *SM* NVIDIA contém apenas um número pequeno e fixo de registradores físicos de contadores *PMU* (tipicamente 8–32 contadores de eventos de hardware ativos simultaneamente por passagem). Ainda assim, `--set full` coleta **centenas de métricas distintas de hardware** (setores *DRAM* lidos/escritos, taxa de acerto L2, ciclos do *pipe* dos *Tensor Cores*, 15+ motivos de *warp stall*, *bank conflicts* de *shared memory*).

Para medir todas elas sem interferência, o `ncu` usa ***Kernel Replay*** (padrão):
1. Antes de lançar o *kernel* alvo, o `ncu` tira um *snapshot* de todas as páginas mutáveis de memória do dispositivo GPU tocadas (ou potencialmente tocadas) pelo *kernel* para um *buffer* de salvamento (ou *RAM* *pinned*/*host*).
2. O `ncu` lança o *kernel* na Passagem 1 com o Grupo 1 de *PMU* armado, lê os contadores, **restaura a memória mutada da GPU** para o estado exato pré-*kernel* e relança na Passagem 2 com o Grupo 2 de *PMU* armado — repetindo **15 a 45+ passagens de *replay***.
3. **Ressalva Crítica:** **Não** leia carimbos de tempo *wall-clock* de uma captura `ncu` como latência ponta a ponta de *serving*; o `ncu` serializa *streams* e injeta *overhead* de *replay*. Entretanto, as **contagens de ciclos de *SM* por passagem (`gpc__cycles_elapsed`), porcentagens de *throughput* e *FLOPs*/Bytes do *Roofline*** são medições físicas exatas de hardware!

```mermaid
sequenceDiagram
    participant CLI as "ncu CLI / Daemon do Profiler"
    participant Target as "Processo Alvo CUDA"
    participant Mem as "Gerenciador de Snapshot de Memória da GPU"
    participant PMU as "PMUs de Hardware de SM e Memória"

    CLI->>Target: "Interceptar cuLaunchKernel(target_kernel)"
    Target->>Mem: "Salvar estado mutável da memória do dispositivo GPU (Pré-Kernel)"
    loop "Passagem k = 1 .. N (tipicamente 15 a 45 passagens)"
        CLI->>PMU: "Configurar contadores PMU para o Grupo de Métricas k"
        CLI->>Target: "Reexecutar target_kernel deterministicamente"
        Target->>PMU: "Executar nos SMs / L2 / HBM e incrementar contadores"
        PMU-->>CLI: "Ler valores brutos dos contadores de hardware para Passagem k"
        CLI->>Mem: "Restaurar estado da memória da GPU para snapshot Pré-Kernel"
    end
    CLI->>Target: "Retomar execução normal (Kernel Replay concluído)"
    CLI->>CLI: "Sintetizar SOL %, Warp Stalls, Roofline no arquivo .ncu-rep"
```

---

## 2. Lendo o *SpeedOfLight* (`SOL`): *Throughput* de Memória vs. Computação

O primeiro painel em qualquer relatório `ncu` é o ***GPU Speed Of Light Throughput* (*SOL*)**, reportando duas porcentagens resumidas em relação ao pico sustentado de hardware da GPU alvo:

1. **`Compute (SM) Throughput [%]`** (`sm__throughput.avg.pct_of_peak_sustained_elapsed`):
   A utilização máxima através de todos os *pipelines* de execução do *SM* (*Tensor Core* `HMMA`/`GMMA`, *FP32* `FMA`, *INT32*, *SFU* `XU`, emissão *Load/Store*).
2. **`Memory Throughput [%]`** (`gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed`):
   A utilização máxima através de todas as camadas do subsistema de memória da GPU (`DRAM/HBM Bandwidth %`, `L2 Cache Throughput %` e `L1/TEX / Shared Memory Throughput %`).

### Interpretando os Quatro Quadrantes do *SOL*

| `Compute (SM) %` | `Memory %` | Regime Físico | *Kernel* Típico de *LLM* e Ação Diagnóstica |
| --- | --- | --- | --- |
| **Baixo (< 50%)** | **Alto (> 75%)** | ***Memory-Bound*** | *Decode GEMV*, *RMSNorm*, *RoPE*, *Softmax*. Inspecione `Memory Workload Analysis` para checar se ***DRAM/HBM*** está saturada (ótimo para *streaming*!) vs. ***L1/SMEM*** (*bank conflicts*!) vs. ***L2***. |
| **Alto (> 75%)** | **Baixo (< 60%)** | ***Compute-Bound*** | *Prefill GEMM* de *batch* grande, *FlashAttention-3*. Cheque `Compute Workload Analysis` -> verifique se ***Tensor Pipe*** é o limitador ativo, e não *FP32*/*SFU* (estrangulamento de `exp2f`). |
| **Alto (> 75%)** | **Alto (> 75%)** | **Balanceado / *Ridge-Point*** | *GEMM* de *batch* médio ótimo ou Atenção pesadamente com *tiling*. Próximo ao máximo teórico de hardware. |
| **Baixo (< 50%)** | **Baixo (< 50%)** | ***Latency / Stall-Bound*!** | *Grid* pequeno / subutilização de ondas nos *SMs*, `__syncthreads()` excessivo, travamentos de memória serializada não coalescida ou *register spilling*. **Não adivinhe — inspecione `Warp State Statistics` imediatamente.** |

---

## 3. Motivos de *Warp Stall* (`Warp State Statistics`)

A cada ciclo de *clock*, um *SM Warp Scheduler* inspeciona todos os *warps* residentes alocados em sua partição. Um *warp* está **Elegível** (todos os operandos de entrada estão prontos em registradores para que possa emitir uma instrução imediatamente), **Emitido** (*Issued*, escolhido pelo escalonador para este ciclo de *clock*) ou **Travado** (*Stalled*, bloqueado esperando por memória, hardware matemático ou uma barreira). O *Nsight Compute* amostra motivos de *stall* por *PC* (*Program Counter*) via `smsp__pcsamp_warps_issue_stalled_*` e reporta ciclos médios por instrução gastos em cada estado de *stall*.

Entender os **quatro motivos críticos de *stall*** transforma a otimização de *kernels* de adivinhação em engenharia determinística:

### 1. `stall_long_scoreboard` (*Long-Scoreboard* / Espera de Memória Global)
* **Significado em Hardware:** O *warp* tentou executar uma instrução cujo registrador fonte ainda está esperando o retorno de uma **carga de memória fora do *SM* de latência variável** (`LDG` atingindo L2 ou *HBM*, ou um *register spill* `LDL` da *Local Memory*).
* **Causas Raiz em *Kernels* de *LLM*:**
  * Cargas globais síncronas sem *prefetching* multiestágio `cp.async` / *TMA* (`num_stages = 1`).
  * Baixo *occupancy* (poucos *warps* ativos por *SM* para cobrir ~400–800 ciclos de latência de *HBM*).
  * Leituras não coalescidas (*replays* de setor de 32x esticando o tempo de retorno) ou *register spilling* (`LDL`/`STL`).
* **Correções Concretas:** Habilite *software pipelining* multiestágio (`num_stages = 3..4`), use cargas vetorizadas de 128 bits (`LDG.E.128`) com `stride = 1` coalescido, reduza a contagem de registradores abaixo de 255 para eliminar *spills*, ou aumente `num_warps` / *CTAs* ativos por *SM*.

### 2. `stall_math_pipe_throttle` (*Pipeline* de Execução Saturado)
* **Significado em Hardware:** A próxima instrução do *warp* está pronta (todos os operandos em registradores), **mas a unidade de execução matemática alvo já está 100% ocupada** atendendo instruções de *warps* anteriores.
* **Nuance Crítica (Estrangulamento Bom vs. Ruim):**
  * **Estrangulamento Saudável:** Se os *Tensor Cores* (`HMMA` / `GMMA`) estão em 85–95% de utilização em um *kernel* de *GEMM* ou *FlashAttention*, `stall_math_pipe_throttle` alto significa que você **saturou com sucesso o silício de computação**!
  * **Estrangulamento Patológico:** Em *kernels* de atenção ou ativação, se `stall_math_pipe_throttle` for causado pela ***SFU* / *XU* (`MUFU.EX2`, `RSQ`)** ou pelo ***pipe* *FP32*** enquanto os *Tensor Cores* ficam ociosos, suas operações não-*matmul* (ex.: `exp()` do *Softmax*, reescalonamento *FP32* ou aritmética de endereço `int64`) estão gargalando o *kernel*!
* **Correções Concretas (quando patológico):** Use `exp2f` em vez de `expf`, isole divisões invariantes (`1/sqrt(d)`), adie a divisão do *Softmax* para o epílogo (*FA-2*), sobreponha *SFU* com *WGMMA* entre *warpgroups* (*FA-3 Ping-Pong*) ou mantenha deslocamentos internos em `int32`.

### 3. `stall_barrier` (Espera de Sincronização de *CTA*)
* **Significado em Hardware:** O *warp* alcançou uma barreira de *thread-block* (`__syncthreads()`, `bar.sync`, ou espera de `mbarrier` do *Hopper*) e está ocioso até que *warps* irmãos no mesmo *CTA* cheguem.
* **Causas Raiz:**
  * Desbalanceamento de trabalho entre *warps* (ex.: no *FlashAttention* causal, o *Warp* 0 atinge a máscara causal cedo e termina enquanto o *Warp* 3 processa *K-tiles* completos).
  * Barreiras demais dentro de laços internos (ex.: reduções em *SMEM* entre *warps* em cada passo em vez de *Split-Q* ou *warp shuffles*).
  * Incompatibilidade de taxa Produtor-Consumidor em *kernels* *warp-specialized* (*warps* *Producer TMA* ultrapassam *Consumers* ou vice-versa).
* **Correções Concretas:** Substitua reduções `__syncthreads()` em todo o *CTA* por `__shfl_xor_sync` intra-*warp*, mude de *Split-K* para *Split-Q* entre *warps* (eliminando barreiras) ou reequilibre as proporções de *warpgroups* Produtor/Consumidor.

### 4. `stall_short_scoreboard` (Espera de *Shared Memory* / Latência Curta)
* **Significado em Hardware:** O *warp* está esperando por uma **operação local ao *SM* de latência fixa/curta** — principalmente uma carga de *Shared Memory* (`LDS`, `ldmatrix`), acerto no *L1 cache*, *warp shuffle* (`SHFL`) ou leitura de registrador especial (`S2R`).
* **Causas Raiz:**
  * ***Bank Conflicts* de *Shared Memory*!** Um *bank conflict* de 16 ou 32 vias estica uma carga de *SRAM* de ~25 ciclos para 400+ ciclos, disfarçando-se como um pico enorme de `stall_short_scoreboard`!
  * Falta de intercalação de instruções (emitir `LDS` imediatamente seguido na próxima instrução por `FMA`/`MMA` naquele registrador, expondo a latência de 20–30 ciclos da *SRAM*).
* **Correções Concretas:** Aplique ***XOR swizzling*** aos *layouts* de *SRAM* (verifique via `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` no `ncu` caindo para 0) e desenrole/intercale matemática independente entre `ldmatrix` e `mma`.

---

## 4. *Occupancy* vs. Ocultação de Latência e *Wave Quantization*

### *Occupancy* Teórico vs. Alcançado

* ***Occupancy* Teórico:** A porcentagem máxima de *slots* de *warp* de hardware por *SM* (ex.: 64 *warps*/*SM* no *Hopper* H100 / *Ampere* A100; 48 *warps*/*SM* no GA102/Ada) que *podem* residir concorrentemente dada a pegada de recursos do *kernel*:
  $$\text{Occupancy}_{\text{theo}} = \frac{\min\left(W_{\max}, \; C_{\max} \cdot W_{\text{CTA}}, \; \left\lfloor \frac{\text{SMEM}_{\max}}{\text{SMEM}_{\text{CTA}}} \right\rfloor \cdot W_{\text{CTA}}, \; \left\lfloor \frac{R_{\max}}{R_{\text{thread}} \cdot 32} \right\rfloor\right)}{W_{\max}}$$
* ***Occupancy* Alcançado (`sm__warps_active.avg.pct_of_peak_sustained_active`):** Os *warps* ativos reais em média no tempo observados durante a execução. Mesmo com 100% de *occupancy* teórico, o *occupancy* alcançado despenca se o *grid* for pequeno demais ou sofrer de desbalanceamento de cauda.

### Desmascarando o Mito de "100% de *Occupancy*" (Lei de *Little*)

Um equívoco generalizado na otimização de GPU é que maximizar o *occupancy* para 100% maximiza a velocidade. **Na realidade, *kernels* *GEMM* e *FlashAttention-3* de mais alto desempenho rodam rotineiramente entre 25% e 50% de *occupancy* (16–32 *warps*/*SM*)!**

Pela **Lei de *Little*** aplicada ao *pipeline* de memória de um *SM* (análoga a manter requisições de E/S assíncronas concorrentes suficientes abertas para saturar um *link* de rede de alta latência), os bytes (ou requisições independentes) em voo necessários para saturar a largura de banda da *HBM* são:
$$\text{Concorrência Necessária} = \text{Bandwidth}_{\text{SM}} \times \text{Latency}_{\text{HBM}}$$

Considere um *SM* da H100:
* Largura de banda *HBM3* total da GPU = $3,350\text{ GB/s}$ entre $132\text{ SMs} \implies \approx 25.4\text{ GB/s por SM}$.
* A um *clock* de *SM* de $1.83\text{ GHz}$, isso dá $\approx \mathbf{13.9\text{ bytes/ciclo por SM}}$.
* Com $L_{\text{HBM}} \approx 500\text{ ciclos}$, cada *SM* precisa de **$13.9 \times 500 \approx 6,950\text{ bytes}$ (~54 *cache lines*)** em voo simultaneamente para ocultar completamente a latência da *HBM*.
* Se um *kernel* alcançar concorrência via ***Instruction-Level Parallelism* (*ILP*)** e **cargas vetorizadas de 128 bits (`LDG.E.128`)**: um único *warp* de 32 *threads* emitindo um `LDG.E.128` coloca $32 \times 16 = 512\text{ bytes}$ em voo! Apenas **14 *warps* por *SM* (~22% de *occupancy*)** — ou até **4–8 *warps*** emitindo 2–4 *prefetches* independentes via `cp.async` — saturam todo o *pipe* da *HBM*!
* Enquanto isso, forçar 100% de *occupancy* limita registradores a 32/*thread*, encolhendo tamanhos de *tile* ($B_M, B_N$), cortando a Intensidade Aritmética e causando *register spills*.

### *Wave Quantization* (Efeitos de Cauda)

Uma NVIDIA H100 SXM5 possui **132 *SMs***. Suponha que um *kernel* lance $G$ *CTAs* onde 1 *CTA* cabe por *SM*:
* Lançar $G = 132$ *CTAs* executa em **1 onda completa** (**100% de utilização de *SM***).
* Lançar $G = 133$ *CTAs* força **2 ondas**: a Onda 1 executa 132 *CTAs*; a Onda 2 executa **1 único *CTA* enquanto 131 *SMs* ficam completamente ociosos!** A utilização média de *SM* despenca para $133 / (2 \times 132) = \mathbf{50.4\%}$ — quase uma **penalidade de latência de 2x** por 1 bloco extra!

É por isso que *kernels* *Triton*/*CUDA* de produção ajustam `BLOCK_M`/`BLOCK_N` ou usam ***Persistent Kernels*** (lançando exatamente `132` *CTAs* trabalhadores que puxam *tiles* dinamicamente de uma fila atômica de trabalho) e ***Split-K*** para garantir que o tamanho total do *grid* seja um múltiplo inteiro da contagem de *SMs*.

---

## 5. Plotagem Empírica no *Roofline* e Tetos Hierárquicos

O **Modelo *Roofline*** (Williams et al., 2009) plota a **Intensidade Aritmética** empírica de um *kernel* ($I$, eixo x) contra o **Desempenho Atingível** ($P$, eixo y) em uma **escala log-log**, limitado pelos tetos físicos de silício da GPU. Fisicamente, o tempo total de execução do *kernel* é limitado pelo mais lento de dois recursos: $T_{\min} = \max(\text{FLOPs} / P_{\text{peak}}, \; \text{Bytes} / \text{BW}_{\text{peak}})$. Dividir $\text{FLOPs}$ por $T_{\min}$ produz a equação do *Roofline* abaixo:

### Equações Exatas do *Roofline* e Números Concretos da H100

1. **Intensidade Aritmética ($I$):**
   $$I = \frac{\text{Total de FLOPs Úteis}}{\text{Total de Bytes Transferidos (na camada } \tau\text{)}} \quad \left[\frac{\text{FLOPs}}{\text{Byte}}\right]$$
2. **Teto de Desempenho Atingível ($P_{\text{roof}}(I)$):**
   $$P_{\text{roof}}(I) = \min\left(P_{\text{peak}}, \; \text{BW}_{\text{peak}} \times I\right)$$
3. ***Ridge Point* ($I^*$):** A intensidade crítica que separa a **inclinação *Memory-Bound*** do **platô *Compute-Bound***:
   $$I^* = \frac{P_{\text{peak}}}{\text{BW}_{\text{peak}}}$$

Para uma **NVIDIA H100 SXM5** ($3.35\text{ TB/s}$ *HBM3*, $\sim 12\text{ TB/s}$ de largura de banda sustentada de L2):

| Unidade de Computação / Precisão | Computação de Pico ($P_{\text{peak}}$) | *Ridge Point* *HBM3* ($I^*_{\text{HBM}}$) | *Ridge Point* L2 ($I^*_{\text{L2}}$) |
| --- | --- | --- | --- |
| ***FP32 CUDA Cores*** | $67\text{ TFLOP/s}$ | $67 / 3.35 = \mathbf{20.0\text{ FLOP/B}}$ | $67 / 12 \approx \mathbf{5.6\text{ FLOP/B}}$ |
| ***FP16 / BF16 Tensor Cores*** | $989\text{ TFLOP/s}$ | $989 / 3.35 = \mathbf{295.2\text{ FLOP/B}}$ | $989 / 12 \approx \mathbf{82.4\text{ FLOP/B}}$ |
| ***FP8 Tensor Cores*** | $1,979\text{ TFLOP/s}$ | $1,979 / 3.35 = \mathbf{590.7\text{ FLOP/B}}$ | $1,979 / 12 \approx \mathbf{164.9\text{ FLOP/B}}$ |

### *Roofline* Hierárquico (*HBM* + L2 + L1/*SMEM*)

Um único *Roofline* de *HBM* pode enganar engenheiros quando um *kernel* exibe alto reuso no *L2 cache* (ex.: lendo uma pequena matriz de pesos entre muitos *tokens*, ou *FlashDecoding* lendo *queries* compartilhadas). Se você dividir *FLOPs* apenas por `dram__bytes.sum`, um *kernel* pode parecer **acima** do *Roofline* da *HBM* — o que é fisicamente possível porque aqueles bytes foram servidos pelo ***L2 Cache* mais rápido (~12 TB/s)** ou pela **L1/*SMEM* (~30+ TB/s)**!

Portanto, `--section SpeedOfLight_RooflineChart` (e `HierarchicalRoofline`) do *Nsight Compute* plota **três tetos aninhados de largura de banda** no mesmo gráfico usando Intensidades Aritméticas específicas de camada:
* $I_{\text{HBM}} = \text{FLOPs} / \text{HBM Bytes}$ (`dram__bytes.sum`) vs. Teto *HBM3* ($3.35\text{ TB/s}$).
* $I_{\text{L2}} = \text{FLOPs} / \text{L2 Bytes}$ (`lts__t_bytes.sum`) vs. Teto L2 ($\sim 12\text{ TB/s}$).
* $I_{\text{L1}} = \text{FLOPs} / \text{L1/SMEM Bytes}$ (`l1tex__t_bytes.sum`) vs. Teto L1/*SMEM* ($\sim 30+\text{ TB/s}$).

Se $P_{\text{achieved}}$ ficar muito abaixo do **teto da *HBM*** em $I_{\text{HBM}} < I^*$, você tem ineficiência de *HBM* (leituras não coalescidas, *stalls*, baixo *occupancy* de onda). Se $I_{\text{HBM}}$ ficar sobre o teto da *HBM*, a **única** maneira de ir mais rápido é mover-se para a direita ao longo do eixo x (aumentar $I$ via **quantização *W4A16*/*FP8*** ou ***operator fusion***!).

### Gráfico Log-Log do *Roofline* Hierárquico da H100 (Pico *BF16 Tensor Core*)

*(Eixos plotados em escala $\log_{10}$: o eixo x mostra a Intensidade Aritmética $I \in [0.25, 4096]$ FLOPs/Byte; o eixo y mostra $\log_{10}(\text{GFLOP/s})$ onde $3.0 = 1\text{ TFLOP/s}$, $4.0 = 10\text{ TFLOP/s}$, $5.0 = 100\text{ TFLOP/s}$, $6.0 = 1,000\text{ TFLOP/s}$.)*

```mermaid
xychart-beta
    title "H100 SXM5 Hierarchical Roofline (BF16: 989 TFLOP/s Peak, 3.35 TB/s HBM3, 12 TB/s L2)"
    x-axis ["0.25", "1", "4", "16", "64", "256", "1024", "4096"]
    y-axis "Log10 Performance (GFLOP/s)" 2.8 --> 6.2
    line [2.92, 3.53, 4.13, 4.73, 5.33, 5.93, 6.00, 6.00]
    line [3.48, 4.08, 4.68, 5.28, 5.89, 6.00, 6.00, 6.00]
```

*Linha inferior = Teto HBM3 ($3.35\text{ TB/s}$, Ridge em $I^* = 295\text{ FLOP/B}$, Decode GEMV BF16 fica perto de $I \approx 1..8$, Prefill GEMM / FA-3 fica em $I \ge 300$). Linha superior = Teto L2 Cache ($\sim 12\text{ TB/s}$, Ridge em $I^* = 82\text{ FLOP/B}$).*

### Extraindo Coordenadas do *Roofline* pelo *Nsight Compute*

```bash
# Coletar FLOPs exatos e bytes de DRAM/L2 para plotagem empírica no Roofline
ncu --metrics \
  sm__sass_thread_inst_executed_op_fadd_pred_on.sum,\
  sm__sass_thread_inst_executed_op_fmul_pred_on.sum,\
  sm__sass_thread_inst_executed_op_ffma_pred_on.sum,\
  sm__ops_path_tensor_src_bf16_dst_fp32.sum,\
  dram__bytes.sum,\
  lts__t_bytes.sum,\
  gpu__time_duration.sum \
  --csv python bench_kernel.py > roofline_raw.csv
```

A partir da saída CSV:
$$\text{Total de FLOPs} = \text{FADD} + \text{FMUL} + 2 \cdot \text{FFMA} + \text{TensorOps}$$
$$I_{\text{HBM}} = \frac{\text{Total de FLOPs}}{\text{dram\_\_bytes.sum}}, \qquad P_{\text{empirical}} = \frac{\text{Total de FLOPs}}{\text{gpu\_\_time\_duration.sum (segundos)} \times 10^{9}}\text{ [GFLOP/s]}$$

---

## 6. Fluxo de Decisão de Diagnóstico de Gargalos Ponta a Ponta

```mermaid
flowchart TD
    Start["Executar ncu --set full -> Checar SOL Throughput %"] --> CheckQuadrant{"Compute % vs Memory %"}

    CheckQuadrant -->|"Memory > 75%, Compute < 50%"| MemBound["Regime Memory-Bound (À Esquerda do Ridge Point)"]
    MemBound --> CheckTier{"Qual Camada Saturada? (HBM vs L2 vs L1/SMEM)"}
    CheckTier -->|"DRAM/HBM Saturada"| OptHBM["Streaming Ótimo: Fusionar Ops, Quantizar (W4A16/FP8) para Elevar Intensidade I"]
    CheckTier -->|"L1/SMEM Saturada"| OptSMEM["Checar Bank Conflicts -> Aplicar XOR Swizzling"]
    CheckTier -->|"Baixa Eficiência de Setor (< 50%)"| OptCoal["Acesso Não Coalescido -> Corrigir Alinhamento Stride-1 e Usar LDG.E.128"]

    CheckQuadrant -->|"Compute > 75%, Memory < 60%"| CompBound["Regime Compute-Bound (À Direita do Ridge Point)"]
    CompBound --> CheckPipe{"Checar Utilização de Pipe e stall_math_pipe_throttle"}
    CheckPipe -->|"Tensor Pipe Saturado"| OptDone["Próximo ao Pico do Silício (Usar FP8 / 2:4 Sparsity para Elevar Teto)"]
    CheckPipe -->|"SFU / FP32 Pipe Saturado"| OptSFU["Cortar FLOPs Não-Matmul: exp2f, Softmax Adiado, FA-3 Ping-Pong"]

    CheckQuadrant -->|"Ambos < 50% (Latency / Stall-Bound)"| LatBound["Regime Latency-Bound (Abaixo de Ambos os Tetos!)"]
    LatBound --> CheckStall{"Inspecionar Principal Motivo de Warp Stall"}
    CheckStall -->|"stall_long_scoreboard"| FixLong["Adicionar Estágios cp.async/TMA, Corrigir Register Spills (LDL/STL), Elevar Occupancy"]
    CheckStall -->|"stall_short_scoreboard"| FixShort["Corrigir Bank Conflicts SRAM (XOR Swizzle), Intercalar Matemática Independente"]
    CheckStall -->|"stall_barrier"| FixBar["Substituir bar.sync por Warp Shuffles, Balancear Causal Tiles / Warpgroups"]
    CheckStall -->|"Baixo Achieved Occupancy / Wave Tail"| FixGrid["Ajustar BLOCK_SIZE / Split-K / Persistent Kernel para Múltiplo de SMs"]
```

---

## Navegação

* **Anterior:** [04 — Algoritmos Exatos de Atenção (*FlashAttention*)](./04-exact-attention-algorithms-flashattention.md)
* **Índice:** [Visão Geral do Estágio 8](./README.md)
* **Currículo:** [Syllabus Completo](../../syllabus.md)