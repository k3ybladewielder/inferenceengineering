# 05 — Telemetria de Hardware (`nvidia-smi` e DCGM)

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [04 — Ocupação e Arquiteturas Modernas](./04-occupancy-and-modern-architectures.md)

---

Este documento explica como medir o que uma GPU está realmente fazendo em produção, por que métricas superficiais comuns podem ser profundamente enganosas e como diagnosticar gargalos de serviço de *LLMs* a partir de contadores de hardware. Dominar essas camadas de telemetria evita desperdício de capacidade de GPU e *autoscaling* mal configurado.

## Conceitos e Terminologia Central

Cada termo técnico, sigla, contador de hardware e conceito de inferência usado neste guia é definido abaixo em ordem de dependência:

* **Camadas de Telemetria e Monitoramento (`nvidia-smi`, NVML, DCGM, `ncu`):**
  * **NVML (*NVIDIA Management Library*) e `nvidia-smi`:** Uma API leve do *driver* e CLI (`nvidia-smi dmon`) que consulta o estado grosso de SO/*driver*, como temperatura, energia, *clocks* e se há um *kernel* presente.
  * **DCGM (*Data Center GPU Manager*) e `nv-hostengine`:** O *daemon* de telemetria em produção da NVIDIA (`nv-hostengine`) e CLI (`dcgmi dmon`) que amostra contadores reais de atividade do silício com baixo *overhead* (~0,2%–1%), frequentemente exportados para o **Prometheus** (um sistema de monitoramento de séries temporais *open-source*).
  * **Nsight Compute (`ncu`):** Um *profiler* *offline* de *kernels* que reexecuta *kernels* para inspecionar *stalls* de *warp*, taxas de acerto de cache e comportamento de ***Roofline*** (teto de computação vs. largura de banda de memória) — lento demais ($10\times$–$50\times$ de desaceleração) para tráfego ao vivo.
* **PMC (*Performance Monitoring Counter*) / PMU e IOCTL de *Driver*:** Contadores de hardware dedicados dentro de SMs, L2, HBM e NVLink — coletivamente a **PMU (*Performance Monitoring Unit*)** — que o DCGM lê e zera via uma chamada de sistema **IOCTL** (*Input/Output Control*) do SO para o *driver* da GPU.
* **`GPU-Util` (`sm`) vs. Campos de *Profiling* do DCGM (`DCP` / `DCGM_FI_PROF_*`):** `GPU-Util` mede apenas a porcentagem de tempo em que *pelo menos um* *kernel* está ativo na GPU (mesmo uma única *thread*!). A utilização real do silício exige contadores de *Profiling* do DCGM (`DCP`):
  * **`sm_active`:** Fração de ciclos em que $\ge 1$ *warp* está residente em um SM, na média entre todos os SMs.
  * **`sm_occupancy`:** Fração do total de *slots* de *warp* (ex.: 64/SM) ocupados entre todos os SMs e ciclos.
  * **`tensor_active`:** Fração de ciclos em que os *pipes* matriciais dos *Tensor Cores* estão ativos.
  * **`dram_active`:** Fração dos ciclos teóricos de pico do barramento de leitura/escrita da HBM ativamente transferindo dados.
  * **`fp16/fp32/fp64_active`:** Fração de ciclos em que *pipes* ALU escalares dos *CUDA Cores* (não-Tensor) estão ativos.
* ***PCIe Root Complex*, H2D e P2P NVLink:** **PCIe** (*Peripheral Component Interconnect Express*) é o barramento da placa-mãe conectando CPU e GPUs; **H2D** significa cópia de memória *Host-to-Device*; **P2P (*Peer-to-Peer*) NVLink** é a interconexão direta GPU-para-GPU de alta velocidade contornando o PCIe.
* **TDP, *Clocks* (`pclk`, `mclk`), Temperaturas (`gtemp`, `mtemp`) e *Throttling* (`nvmlClocksThrottleReasons`):** **TDP** (*Thermal Design Power*) é o orçamento máximo de potência (700 W na H100 SXM5). `pclk` é o *clock* do processador SM; `mclk` é o *clock* da memória HBM; `gtemp`/`mtemp` são as temperaturas da GPU e da HBM. ***Clock Throttling*** reduz automaticamente os *clocks* no limite de potência (`SwPowerCap`), superaquecimento (`HwThermalSlowdown`) ou sinais de emergência de **PSU** (*Power Supply Unit*) externa (`HwPowerBrakeSlowdown`), enquanto `SyncBoost` / `ApplicationsClocksSetting` (`nvidia-smi -ac`) trava os *clocks* manualmente.
* **ECC, SECDED, SBE/DBE, `Xid`, *Row Remapping* e RMA:** **ECC (*Error-Correcting Code*)** protege a HBM3/HBM3e contra inversões de bits usando **SECDED (*Single Error Correction, Double Error Detection*)**. Um **SBE** (*Single-Bit Error*) é corrigido automaticamente; um **DBE** (*Double-Bit Error*) é incorrigível e dispara erros fatais de *driver* **`Xid`**. ***Row Remapping*** aposenta permanentemente linhas HBM defeituosas no *reset* da GPU; se as reservas de hardware acabarem, a GPU exige **RMA** (substituição de hardware).
* **Termos de Inferência de LLMs e Sistemas:**
  * ***Prefill* vs. *Decode*, *Chunked Prefill* e Desagregação P/D:** *Prefill* processa *tokens* de *prompt* em paralelo (**GEMM**: multiplicação densa matriz-matriz, *compute-bound*); *Decode* gera um *token* por passo (**GEMV**: multiplicação matriz-vetor em baixo *batch size*, *memory-bandwidth-bound*). *Chunked Prefill* mistura pedaços de *prefill* com *decode*; **Desagregação P/D** separa *prefill* e *decode* em GPUs diferentes.
  * **TTFT e ITL:** **TTFT** (*Time To First Token*) é a latência de *prefill*; **ITL** (*Inter-Token Latency*) é o tempo entre *tokens* consecutivos de *decode*.
  * ***Continuous Batching*, *Speculative Decoding* e W4A16:** *Continuous Batching* empacota requisições ativas dinamicamente; *Speculative Decoding* verifica múltiplos *tokens* rascunho em um passo; **W4A16** usa pesos de 4 bits com ativações de 16 bits.
  * ***CUDA Graphs*, Python GIL, *Operator Fusion* e Coletivas NCCL:** *CUDA Graphs* reexecutam sequências gravadas de *kernels* com *overhead* mínimo de CPU; o **Python GIL** (*Global Interpreter Lock*) pode engargalar o despacho no lado da CPU; *Operator Fusion* funde pequenos *kernels*; **NCCL** executa **`AllReduce`** (para *Tensor Parallelism* / **TP**) e **`AllToAll`** (para *MoE Expert Parallelism* / **EP**).
  * **Motores de Serviço e *Kernels*:** **vLLM / SGLang** (*frameworks* de serviço de *LLM*), **FlashAttention**, **RoPE**, **Softmax** e **desperdício de *Local Memory* / setor de 32B** (cobertos no Doc 02).

---

## 1. Camadas de Telemetria: NVML (`nvidia-smi`) vs. Contadores de *Profiling* do DCGM

Quando um serviço PyTorch ou vLLM roda devagar, o primeiro instinto costuma ser rodar `nvidia-smi`. No entanto, `nvidia-smi` consulta apenas o estado de alto nível do *driver* no SO — ele não enxerga dentro dos SMs, *Tensor Cores* ou barramentos HBM. Diagnosticar gargalos de serviço de *LLMs* em produção exige distinguir **métricas grossas de presença no SO/*driver*** de **Contadores de Monitoramento de Desempenho (PMCs) no silício com precisão de ciclo**:

| Ferramenta / Camada | Mecanismo Subjacente | *Overhead* | Sinais-Chave | Pontos Cegos |
| :--- | :--- | :--- | :--- | :--- |
| **`nvidia-smi dmon`** | NVML (*NVIDIA Management Library*) consultando estado do *driver* | Desprezível ($\ll 0{,}1\%$) | `sm` (`GPU-Util`), `mem`, `pwr`, `gtemp`, `mtemp`, `pclk`, `mclk`, `fb`, `rxpci`, `txpci`, `sbecc`, `dbecc` | `GPU-Util` mede *presença de kernel*, NÃO saturação de SM ou Tensor; não distingue saturação de *Prefill* vs. *Decode*. |
| **DCGM (`dcgmi dmon`)** | PMCs em hardware (*Performance Monitoring Unit* dentro de SMs, L2, HBM, NVLink) | Muito baixo ($\sim 0{,}2$–$1\%$ em amostragem de 100ms–1s) | `sm_active`, `sm_occupancy`, `tensor_active`, `dram_active`, `fp16/fp32`, `nvlink_tx/rx`, `throttle_reasons` | Agrega ao longo da janela de amostragem (ex.: 100ms–1s); mistura *kernels* se *prefill* e *decode* rodarem seguidos dentro de uma amostra. |
| **Nsight Compute (`ncu`)** | Replay completo de PMCs de hardware por lançamento de *kernel* | Alto ($10\times$–$50\times$ de desaceleração durante captura) | Razões de *stall* de *warp* por *kernel*, taxas de acerto L1/L2, *bank conflicts*, *Roofline* FLOPs/Byte | Apenas depuração *offline* de *kernels*; nunca rodar em tráfego vivo de produção. |

---

## 2. A Armadilha do `GPU-Util` no `nvidia-smi`

Rodar `nvidia-smi dmon -s pucvmet -d 1` produz uma tabela ao vivo:

```text
# gpu    pwr  gtemp  mtemp     sm    mem    enc    dec   mclk   pclk     fb   rxpci  txpci  sbecc  dbecc
# Idx      W      C      C      %      %      %      %    MHz    MHz     MB    MB/s   MB/s    err    err
    0    310     54     60    100     42      0      0   2619   1830  74210     120     45      0      0
```

**Por que `sm = 100%` (`GPU-Util`) é Perigoso para Engenheiros de *LLM*:**
Na NVML, `GPU-Util` (coluna `sm` no `dmon`) **não** mede quantos dos 132 SMs ou 528 *Tensor Cores* da GPU estão realizando trabalho útil. Ele é definido estritamente como uma verificação binária de presença temporal:

$$\text{GPU-Util} = \frac{\text{Tempo durante janela de amostra com } \ge 1 \text{ kernel ativo na GPU}}{\text{Duração total da janela de amostra}} \times 100\%$$

* **Exemplo Patológico:** Suponha que você lance um *loop* de *decode* Python não otimizado executando um *kernel* com `gridDim = 1, blockDim = 1` ($1$ única *thread* em $1$ de $132$ SMs — **$0{,}0004\%$ da capacidade da GPU!**) continuamente em um laço `while`. `nvidia-smi` relatará orgulhosamente **`GPU-Util = 100%`**!
* Por outro lado, em *Decode* real de *LLM* com `batch_size = 1`, *kernels memory-bound* mantêm pelo menos um *kernel* ativo na GPU $98\%$ do tempo (`GPU-Util = 98%`) enquanto *Tensor Cores* ficam $97\%$ ociosos e o consumo de energia paira em $280\text{ W}$ de um TDP de $700\text{ W}$!
* Da mesma forma, `mem` (`DCGM_FI_DEV_MEM_COPY_UTIL`) relata a porcentagem de tempo em que ocorreu uma transação de leitura/escrita de memória — **não** a porcentagem da largura de banda de pico em TB/s!

**Nunca faça *autoscaling* nem reivindique eficiência de computação usando `GPU-Util` do `nvidia-smi`.** Use contadores de *profiling* em hardware do DCGM (campos `DCP`) em seu lugar.

---

## 3. Definições Exatas das Métricas de *Profiling* do DCGM (`dcgmi dmon`)

Para enxergar o que o silício está realmente fazendo, o *Data Center GPU Manager* (DCGM) lê **Contadores de Monitoramento de Desempenho (PMCs)** em hardware — circuitos dedicados de contagem de ciclos ligados diretamente nos SMs, *Tensor Cores*, controladores de memória HBM e portas NVLink — via chamadas IOCTL de baixo *overhead* ao *driver* do SO. O DCGM expõe a atividade real do silício através de **IDs de Campo de *Profiling*** (`1001+`), amostrados via `dcgmi dmon -e 1001,1002,1003,1004,1005,1009,1010,1011,1012 -d 500`:

| Nome da Métrica | ID de Campo DCGM e Símbolo | Fórmula Exata em Hardware | Significado Físico e Faixa Diagnóstica |
| :--- | :--- | :--- | :--- |
| **`sm_active`** | `1002` (`DCGM_FI_PROF_SM_ACTIVE`) | $\frac{\sum_{i=1}^{N_{\text{SM}}} \text{Ciclos}(\ge 1 \text{ warp residente no SM}_i)}{N_{\text{SM}} \times \text{Total de Ciclos Decorridos}}$ | **Cobertura Espacial e Temporal dos SMs.** $< 0{,}5$ indica tamanhos de *grid* minúsculos (*batch size* baixo, *wave quantization*) ou lacunas de lançamento de *kernel* na CPU/Python entre *kernels*. |
| **`sm_occupancy`** | `1003` (`DCGM_FI_PROF_SM_OCCUPANCY`) | $\frac{\sum_{i=1}^{N_{\text{SM}}} \text{Soma de Warps Residentes no SM}_i}{N_{\text{SM}} \times \text{Máx Warps/SM} \times \text{Total de Ciclos Decorridos}}$ | **Utilização de *Slots* de *Warp*** (normalizada para ex. $64$ *warps*/SM). Baixa *occupancy* ($0{,}20$–$0{,}40$) é **saudável** para FlashAttention/GEMM pesados em registradores, mas ruim se pareada com `stall_long_scoreboard` em *kernels elementwise* simples. |
| **`tensor_active`** | `1004` (`DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`) | $\frac{\sum_{i=1}^{N_{\text{SM}}} \text{Ciclos com Pipe Tensor Core Ativo no SM}_i}{N_{\text{SM}} \times \text{Total de Ciclos Decorridos}}$ | **Saturação de Computação dos *Tensor Cores*.** $> 0{,}60$–$0{,}85$ = *Prefill Compute-Bound* / GEMM grande. $< 0{,}15$ durante *Decode* = *Memory-Bandwidth-Bound* ou *overhead* não-MMA. |
| **`dram_active`** | `1005` (`DCGM_FI_PROF_DRAM_ACTIVE`) | $\frac{\text{Ciclos Ativos de Barramento Leitura+Escrita HBM}}{\text{Ciclos Teóricos de Pico dos Pinos de Dados HBM}}$ | **Utilização Real de Largura de Banda HBM.** `0,80` na H100 $= 0{,}80 \times 3{,}35\text{ TB/s} \approx 2{,}68\text{ TB/s}$ sustentados! $> 0{,}65$ com baixo `tensor_active` = *Decode Memory-Bandwidth-Bound*. |
| **`fp16/fp32/fp64_active`** | `1006`–`1008` | Razão de ciclos em que *pipes* ALU escalares dos *CUDA Cores* não-Tensor (`FP32`/`FP16`/`FP64`) executam instruções | `fp32_active` alto ($>0{,}30$) junto a `tensor_active` baixo sinaliza *Softmax* não fusionado pesado, RoPE, desquantização ou *fallback* escalar! |
| **`pcie_tx` / `pcie_rx`** | `1009` / `1010` (`DCGM_FI_PROF_PCIE_*_BYTES`) | Bytes/seg transmitidos/recebidos através do *PCIe Root Complex* | Picos durante carregamento de pesos H2D, *offloading* de *KV-cache* na CPU ou ausência de P2P NVLink (caindo para PCIe). |
| **`nvlink_tx` / `nvlink_rx`** | `1011` / `1012` (`DCGM_FI_PROF_NVLINK_*_BYTES`) | Bytes/seg transmitidos/recebidos através de todas as *lanes* NVLink ativas | Mede a saturação da malha de *Tensor Parallelism* (`AllReduce`) e *MoE Expert Parallelism* (`AllToAll`) (teto H100: $450\text{ GB/s}$ uni / $900\text{ GB/s}$ bi). |

> **Detalhe Importante de Normalização:** Note que `sm_active` é $1{,}0$ se *mesmo 1 warp* estiver ativo em todo SM, enquanto `sm_occupancy` só é $1{,}0$ se todos os $64$ *slots* de *warp* estiverem ocupados em todo SM por 100% dos ciclos decorridos. Portanto, **`sm_occupancy` $\le$ `sm_active`** sempre vale!

---

## 4. *Throttling*, *Clocks* e Contadores de Confiabilidade ECC

Contadores de silício não significam nada se os *clocks* estiverem secretamente limitados ou a HBM estiver repetindo silenciosamente erros de bits:

### 1. *Throttling* Térmico e de Potência (`DCGM_FI_DEV_CLOCK_THROTTLE_REASONS`)
Uma H100 SXM5 opera em até **$700\text{ W}$ TDP** ($1830$–$1980\text{ MHz}$ de *boost clock* de SM) e sofre *throttling* por volta de **$83$–$85^\circ\text{C}$** de temperatura de GPU (`gtemp`) ou **$95^\circ\text{C}$** de temperatura de junção HBM (`mtemp`). *Flags* principais de *bitmask* (`nvmlClocksThrottleReasons`):
* **`SwPowerCap` (`0x0004`):** Escalonamento dinâmico normal de frequência ao atingir o limite de potência de $700\text{ W}$ durante *Prefill* denso FP8/BF16. Se `pclk` cair bruscamente abaixo do *boost* nominal, compare o limite de potência (`nvidia-smi -q -d POWER`) contra o TDP máximo.
* **`HwThermalSlowdown` (`0x0040`):** **Alerta Crítico de Data Center.** Falha de ventilador/resfriamento líquido ou fluxo de ar bloqueado fez o silício exceder o limite térmico, cortando os *clocks* em $30\%$–$50\%$ e disparando picos de TTFT/ITL em todo o grupo TP!
* **`HwPowerBrakeSlowdown` (`0x0080`):** Prateleira de energia/PSU externa acionou um sinal de freio de potência de emergência; *clocks* travam na frequência mínima segura.
* **`SyncBoost` (`0x0010`) / `ApplicationsClocksSetting`:** *Clocks* travados manualmente via `nvidia-smi -ac` (frequentemente usado em *benchmarking* para evitar variância por deriva térmica).

### 2. Contadores de Erro ECC (Saúde da HBM3/HBM3e)
HBM3/HBM3e implementa **SECDED (*Single Error Correction, Double Error Detection*)** mais ECC *on-die*:
* **SBE (`DCGM_FI_DEV_ECC_SBE_VOL_TOTAL` / `AGG_TOTAL`):** O hardware corrige automaticamente inversões de bit único com latência desprezível. Um aumento súbito na taxa de SBE (ex.: $>100$/hora em um *stack* HBM específico) é um indicador precoce de falha iminente de hardware da HBM.
* **DBE (`DCGM_FI_DEV_ECC_DBE_VOL_TOTAL`):** **Erro de Bit Duplo Incorrigível.** Corrompe imediatamente a memória de tensores ou dispara uma exceção fatal CUDA (`Xid 48` / `Xid 63` / `Xid 95`). GPUs modernas Ampere/Hopper/Blackwell acionam ***Row Remapping*** (`DCGM_FI_DEV_ROW_REMAP_PENDING`) no próximo *reset* da GPU para aposentar permanentemente a linha HBM defeituosa; se as linhas remapeadas esgotarem as reservas de hardware, a GPU precisa ser drenada e enviada para RMA.

---

## 5. Diagnosticando Cargas de Trabalho de Inferência de LLMs a Partir de Assinaturas de Telemetria

Ao correlacionar `sm_active`, `sm_occupancy`, `tensor_active`, `dram_active`, `nvlink_tx/rx` e `power`, todo gargalo de *LLM* produz uma assinatura de hardware inconfundível:

| Regime da Carga de Trabalho | `sm_active` | `sm_occupancy` | `tensor_active` | `dram_active` | `nvlink_tx/rx` | Causa Raiz e Remediação Acionável |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. *Compute-Bound* (*Prefill* Saudável)** | $0{,}95$–$1{,}00$ | $0{,}25$–$0{,}60$ | **$0{,}65$–$0{,}90$** | $0{,}20$–$0{,}50$ | Baixo–Médio | ***Prefill* Ótimo.** *Tensor Cores* saturados; potência próxima ao TDP ($650$–$700\text{ W}$). Para ir mais rápido: quantize para FP8/FP4 ($2\times$ FLOPs) ou adicione GPUs. |
| **2. *Memory-BW-Bound* (*Decode* Saudável)** | $0{,}85$–$0{,}99$ | $0{,}30$–$0{,}70$ | **$0{,}02$–$0{,}15$** | **$0{,}70$–$0{,}92$** | Baixo–Médio | **Física Clássica de *Decode* GEMV.** Barramento HBM3/e saturado transmitindo pesos e *KV cache*. Correção: aumentar *batch size* (*Continuous Batching*), quantizar pesos/KV (W4A16/FP8) ou *Speculative Decoding*. |
| **3. *Launch* / CPU / *GIL-Bound*** | **$0{,}10$–$0{,}45$** | $0{,}05$–$0{,}25$ | $< 0{,}05$ | $< 0{,}20$ | Baixo | **GPU Faminta!** *Kernels* minúsculos sem *batch*, *overhead* de Python ou pontos de sincronização `.cpu()` no *host* causando lacunas vazias entre *kernels*. Correção: ***CUDA Graphs***, fusão de operadores, *tokenizer* em C++/Rust. |
| **4. *Interconnect-Bound* (TP / MoE EP)** | $0{,}40$–$0{,}75$ | $0{,}20$–$0{,}50$ | $0{,}15$–$0{,}40$ | $0{,}20$–$0{,}45$ | **Perto do Teto** | SMs ociosos dentro de barreiras NCCL `AllReduce` / `AllToAll`. Correção: reduzir grau de TP para NVLink intra-nó, sobrepor comunicação/computação ou usar coletivas FP8/INT8. |
| **5. *Stall* de *Uncoalesced* / *Register-Spill*** | $0{,}90$–$0{,}99$ | **$0{,}08$–$0{,}18$** | $< 0{,}10$ | $0{,}50$–$0{,}80$ | Baixo | Alto `dram_active` alcançado com *baixo throughput útil* devido a desperdício *strided* de setores 32B ou *spills* de registradores na *Local Memory*. Correção: auditar *kernel* no `ncu`, transpor *layouts* de tensores, cortar pressão de registradores. |
| **6. *Throttling* Térmico / de Potência** | Alto | Normal | Cai $20$–$40\%$ | Cai $20$–$40\%$ | Normal | `pclk` travado abaixo do *boost*; `throttle_reasons` relata `HwThermalSlowdown`. Correção: inspecionar resfriamento do *rack* / circuito líquido / curva de ventoinhas imediatamente. |

```mermaid
flowchart TD
    START["Coletar Telemetria DCGM (janela 100ms-1s): sm_active, tensor_active, dram_active, nvlink, throttle"] --> THR{"Checar Clocks e Flags de Throttle?"}
    THR -->|"HwThermalSlowdown ou HwPowerBrake"| ACT_THR["Hardware Throttling: Corrigir Resfriamento do Rack / PSU / Power Cap"]
    THR -->|"Clocks Nominais"| SMA{"sm_active > 0,70?"}

    SMA -->|"Não (< 0,70)"| NVL{"nvlink_tx/rx Perto do Teto da Malha?"}
    NVL -->|"Sim"| ACT_NVL["Interconnect-Bound (TP AllReduce / MoE AllToAll): Reduzir Grau de TP ou Sobrepor Comm"]
    NVL -->|"Não"| ACT_CPU["Launch / CPU / Tail-Bound: Habilitar CUDA Graphs, Fusionar Kernels, Split-K, Corrigir Python GIL"]

    SMA -->|"Sim (>= 0,70)"| TENS{"tensor_active > 0,55?"}
    TENS -->|"Sim"| ACT_COMP["Compute-Bound (Prefill Saudável): Quantizar FP8/FP4 ou Escalar Horizontalmente"]
    TENS -->|"Não (< 0,55)"| DRAM{"dram_active > 0,65?"}
    DRAM -->|"Sim"| ACT_MEM["Memory-BW-Bound (Decode): Aumentar Batch Size, Pesos+KV W4A16/FP8, Speculative Decoding"]
    DRAM -->|"Não"| ACT_LAT["Stall de Latência / Dependência / Bank-Conflict: Inspecionar Warp Stalls no Nsight Compute (ncu)"]
```

---

## 6. Sequência de Amostragem DCGM Entre *Prefill* e *Decode*

Em motores de serviço de *LLMs* em produção (vLLM / SGLang), uma única GPU alterna rapidamente entre *batches* de ***Prefill* *compute-bound*** e passos de ***Decode* *memory-bandwidth-bound*** (ou os mistura via *Chunked Prefill*). Entender como o DCGM amostra os PMCs de hardware explica por que intervalos de amostragem sub-segundo (ex.: `100 ms`) ou métricas desagregadas por fase são críticos:

```mermaid
sequenceDiagram
    autonumber
    participant Engine as "Motor de Serviço (vLLM / SGLang)"
    participant GPU as "Silício H100 (132 SMs + Contadores PMU)"
    participant HostD as "nv-hostengine (Daemon DCGM)"
    participant Prom as "Prometheus / dcgmi dmon"

    Note over Engine,GPU: t = 0ms a 80ms: Fase de Prefill (prompt de 4096 tokens, GEMM Denso)
    Engine->>GPU: Lançar FlashAttention + Kernels FP8 GEMM
    GPU->>GPU: PMU em hardware incrementa contadores Tensor Pipe e SM Active (tensor_active=0,82, dram_active=0,35)

    Note over Engine,GPU: t = 80ms a 200ms: Fase de Decode (Batch=16, 12x Passos GEMV de 10ms)
    Engine->>GPU: Reexecutar CUDA Graph para Passos de Decode
    GPU->>GPU: PMU em hardware incrementa contadores de pinos HBM DRAM (dram_active=0,84, tensor_active=0,07)

    Note over HostD,Prom: t = 200ms: Pulso de Amostra de Profiling DCGM
    Prom->>HostD: Consultar campos DCGM_FI_PROF_* (janela de 200ms)
    HostD->>GPU: Ler e Zerar Acumuladores PMU de Hardware via Driver IOCTL
    GPU-->>HostD: Retornar contagens delta (40 pct Prefill + 60 pct Decode misturados)
    HostD-->>Prom: Emitir sm_active=0,94, tensor_active=0,37, dram_active=0,64
    Note over Prom: Nota: Janelas grossas de 1s misturam Prefill e Decode - use ticks de 50-100ms ou desagregação P/D para sinais puros
```

### Referência Prática de CLI para Inspeção ao Vivo

```bash
# 1. Inspecionar métricas de profiling DCGM disponíveis na GPU 0
dcgmi dmon -l

# 2. Transmitir contadores reais de hardware em resolução de 500ms (SM Active, Occupancy, Tensor, DRAM, PCIe, NVLink)
dcgmi dmon -i 0 -e 1002,1003,1004,1005,1009,1010,1011,1012 -d 500

# 3. Checar velocidades de clock, consumo de energia, razões de throttling térmico e erros ECC
dcgmi dmon -i 0 -e 100,101,112,140,150,155,310,311 -d 1000
# (100=SM Clock, 101=Mem Clock, 112=Throttle Reasons, 140=Temp, 150=Power, 155=Total Energy, 310/311=SBE/DBE)
```

---

[Índice do Estágio 2](./README.md) | [Syllabus Completo](../../syllabus.md) | Anterior: [04 — Ocupação e Arquiteturas Modernas](./04-occupancy-and-modern-architectures.md)
