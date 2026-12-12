# 04 — Engenharia de Sistemas *MoE* Distribuídos

> **Navegação:** [Ant.: 03 — Transporte de Estado *KV*](./03-kv-state-transport.md) | [Índice do Estágio 9](./README.md) | **Próximo:** [05 — Dimensionamento de *Cluster* e Razão *P*/*D*](./05-cluster-sizing-and-pd-ratio.md)

Modelos modernos de IA de fronteira economizam computação ativando apenas uma pequena fração dos pesos de sua rede neural para cada palavra que processam, espalhando sub-redes especializadas por dezenas de GPUs. Este documento explica como GPUs roteiam *tokens* pela rede até essas sub-redes sem travar em CPUs lentas, picos desiguais de tráfego ou núcleos de computação ociosos.

---

## Conceitos e Terminologia Principais

Cada detalhe de arquitetura de modelo, técnica de *kernel* de GPU e primitiva de rede usada neste documento é definido abaixo em ordem de dependência:

### 1. *Mixture-of-Experts* (*MoE*) e Paralelismo
* ***Mixture-of-Experts* (*MoE*), *Routed Experts* ($E$) e *Gating Top-$K$*:** Em vez de uma rede *feed-forward* (*FFN*) gigante por camada, uma camada *MoE* tem $E$ ***routed experts*** menores (ex.: 256). Uma pequena ***gating network*** (`Softmax(W_g x_i)`) pontua cada *token* $x_i$ e ativa apenas os *top-$k$* *experts* (ex.: $k=8$), mantendo a matemática por *token* (***FLOPs***) baixa apesar das contagens enormes de parâmetros totais.
* ***FFN SwiGLU* (`Gate + Up` $\to$ `SiLU` $\to$ `Down`) e *Residual Connection*:** Cada *expert* é um bloco de rede neural que aplica projeções lineares `Gate` e `Up`, uma ativação `SiLU` e uma projeção `Down`. Uma ***residual connection*** soma a entrada original da camada diretamente à sua saída.
* ***Data Parallelism* (*DP*), *Tensor Parallelism* (*TP*) e *Expert Parallelism* (*EP*, $N_{\text{EP}}$):** ***DP*** executa *batches* independentes de atenção em GPUs diferentes; ***TP*** divide matrizes entre GPUs; ***EP*** faz *sharding* dos $E$ *experts* entre $N_{\text{EP}}$ GPUs ($E / N_{\text{EP}}$ *experts* por GPU) porque 256+ *experts* excedem a ***HBM*** (*High Bandwidth Memory*) de um único servidor.
* ***FP8*, *BF16*, *FP32* e Fatores de Escala (*Scale Factors*):** ***FP8*** (1 byte/número) corta pela metade o tamanho do *token* em comparação ao ***BF16*** (2 bytes/número) usando pequenos **fatores de escala** por bloco; somas ponderadas finais frequentemente usam ***FP32*** (4 bytes) ou *BF16* para precisão numérica.

### 2. Comunicação `All-to-All` e *Kernels DeepEP*
* ***Dispatch* e *Combine* `All-to-All`:** Como os *top-$k$* *experts* de um *token* podem morar em qualquer GPU, o ***Dispatch*** envia cada *token* pela rede até as GPUs que hospedam seus *experts* escolhidos, e o ***Combine*** devolve as saídas dos *experts* à GPU de origem para o somatório ponderado.
* **Por que `ncclAlltoAll` / `ncclAlltoAllv` Trava:** A biblioteca coletiva padrão da NVIDIA (***NCCL***) fornece `ncclAlltoAllv` para trocas de tamanho variável, mas exige que a CPU *host* conheça antecipadamente as contagens exatas de *tokens* dos pares — forçando uma `AllGather` extra + travamento de sincronização `cudaMemcpy` GPU-para-CPU antes que a comunicação possa começar.
* ***DeepEP*, *Node-Limited Routing*, *NVLink* e *RDMA*:** ***DeepEP*** (*DeepSeek Expert Parallelism*) substitui a *NCCL* por dois *kernels* nativos de GPU. No *Prefill*, ele explora ***node-limited routing*** (limitando cada *token* a no máximo $M$ nós servidores) para enviar **no máximo 1 cópia** por nó alvo sobre ***RDMA*** inter-nó (transferências de rede diretas *NIC*-para-memória), e então faz *broadcast* localmente dentro do nó sobre o ultrarrápido ***NVLink***.
* ***IBGDA* (*InfiniBand GPUDirect Async*), *NVSHMEM*, `RDMA Put`, *WQE*, *Doorbell* e *PCIe MMIO*:** No *Decode* de baixa latência, o *DeepEP* usa ***IBGDA*** via ***NVSHMEM***: ***SMs*** (*Streaming Multiprocessors*) da GPU escrevem descritores de trabalho *RDMA* (***WQEs***) e tocam o ***Doorbell*** da *NIC* diretamente via ***PCIe MMIO*** (*Memory-Mapped I/O*), contornando completamente a CPU *host* para escrever *tokens* diretamente na memória da GPU remota (`RDMA Put`).

### 3. Assimetria de Carga, *Capacity Factor* e *Kernels Dropless*
* ***Auxiliary Load-Balancing Loss*, *Zipfian Skew* e *Straggler*:** O treinamento usa uma *auxiliary load-balancing loss* para encorajar uso uniforme dos *experts*, mas o tráfego real de inferência exibe ***Zipfian skew*** (alguns *experts* "quentes" recebem a maioria dos *tokens* — ex.: código ou *boilerplate* JSON). Como `All-to-All Combine` é uma barreira síncrona, todas as GPUs esperam pela GPU ***straggler*** (retardatária) mais lenta.
* ***Capacity Factor* ($CF$), Descarte de *Tokens* e Desperdício de *Padding*:** Sistemas *MoE* iniciais limitavam o *buffer* de cada *expert* a $CF \times \text{carga média}$. Um $CF$ pequeno **descarta** silenciosamente *tokens* excedentes (corrompendo saídas da inferência); um $CF$ grande **preenche (*pads*)** tensores com zeros (desperdiçando *HBM*, largura de banda de rede e *FLOPs*).
* ***Dropless MoE*, *MegaBlocks*, `cub::DeviceScan::ExclusiveSum` e *Grouped GEMM*:** ***Dropless MoE*** (ex.: *MegaBlocks*) evita descartes e *padding*. Uma soma de prefixo rápida em GPU (`ExclusiveSum`) computa deslocamentos contíguos para empacotar *tokens* por ID de *expert* local (`gather`/`scatter`), e um único *kernel* persistente de ***Grouped GEMM*** (em ***CUTLASS*** ou ***Triton***) executa multiplicações matriciais de altura variável `(M_e, N, K)` entre *SMs*, arredondando `M_e` apenas para cima até o múltiplo de *tile* dos ***Tensor Cores***.

### 4. Replicação de *Experts* e Sobreposição Computação/Comunicação
* ***EPLB* (*Expert Parallelism Load Balancer*), *Logical Experts* ($E$) vs. *Physical Slots* ($S > E$), *EMA* e *LPT Bin Packing*:** ***EPLB*** elimina *stragglers* sem descartar *tokens* provisionando ***physical expert slots*** extras ($S > E$), rastreando *hot experts* via uma ***EMA* (*Exponential Moving Average*)** das contagens de *tokens*, replicando *hot experts* entre GPUs e balanceando *slots* via empacotamento ***LPT* (*Longest-Processing-Time-First*)**.
* ***MFU* e *Dual-Microbatch Ping-Pong* (*Two-Batch Overlap* / *TBO*):** A ***MFU* (*Model FLOPs Utilization*)** cai quando *Tensor Cores* ficam ociosos durante `All-to-All`. O ***TBO*** divide um *batch* em *Micro-Batch* A e B entre **`ComputeStream`** e **`CommStream`** para que um *micro-batch* compute Atenção/*GEMM* enquanto o outro transfere pela rede.
* ***CUDA Green Contexts*, `sm_count`, `CUDA_DEVICE_MAX_CONNECTIONS` e `cudaStreamWaitEvent`:** ***CUDA Green Contexts*** (ou limites explícitos de *grid* `sm_count`) reservam *SMs* dedicados para `CommStream` para que a *GEMM* não deixe a comunicação faminta. Definir `CUDA_DEVICE_MAX_CONNECTIONS >= 8` impede que o *CUDA* serialize `ComputeStream` e `CommStream` em uma única fila de hardware, enquanto `cudaStreamWaitEvent` as sincroniza na GPU.

---

## 1. *Expert Parallelism* e Mecânica do `All-to-All`

Arquiteturas *Mixture-of-Experts* (*MoE*) de fronteira — como DeepSeek-V3 (671B parâmetros totais, 37B ativos, 256 *routed experts*, *top-$k$* = 8), Qwen3-235B-A22B e Mixtral-8x22B — desacoplam a capacidade do modelo (contagem total de parâmetros) dos *FLOPs* por *token*. Contudo, rodar 671B parâmetros em *FP8* (~671 GB apenas de pesos, antes de *KV Cache* e ativações) excede a *HBM* de um único servidor de 8x H100 (640 GB no total), exigindo implantação multi-nó.

Enquanto a Atenção pode usar *Data Parallelism* (*DP*) ou *Tensor Parallelism* (*TP*), replicar 256 *experts* em todo nó desperdiça *HBM* massiva e força *GEMVs* estreitas *memory-bound* durante o *Decode*. O ***Expert Parallelism* (*EP*)** faz *sharding* dos $E$ *routed experts* entre $N_{\text{EP}}$ GPUs ($E / N_{\text{EP}}$ *experts* por GPU). Diferentemente de um *MLP* denso em PyTorch onde cada *token* em `x` (`[T_local, H]`) multiplica contra os mesmos pesos locais, o *EP* transforma o bloco *FFN* em um **problema dinâmico de roteamento distribuído `All-to-All` dependente dos dados**: cada *token* precisa viajar pela rede até a GPU específica que armazena seus *experts* escolhidos, executar a *FFN* lá e retornar.

Em uma camada *MoE* com $E$ *routed experts* distribuídos entre $N_{\text{EP}}$ GPUs (tipicamente $N_{\text{EP}} = 16, 32, 64$, ou até $320$ em implantações de grande escala), cada GPU processa um *batch* local de $T_{\text{local}}$ *tokens* de seu grupo de Atenção/*DP*.

### O Ciclo de Execução Distribuída de *MoE* em 4 Estágios

1. ***Gating* / Roteamento *Top-$K$*:**
   Cada GPU computa *logits* de *gating* $s_i = \text{Softmax}(W_g x_i)$ e seleciona os *top-$k$* IDs de *experts* $\{e_{i,1}, \dots, e_{i,k}\}$ e pesos $\{g_{i,1}, \dots, g_{i,k}\}$ para todo *token* local $x_i \in \mathbb{R}^H$.
2. **`All-to-All` *Dispatch*:**
   Cada GPU espalha seus $T_{\text{local}}$ *tokens* para as GPUs remotas que hospedam os *experts* selecionados.
   * **Volume de Tráfego:** Sem deduplicação, cada *token* de tamanho $H \cdot b_{\text{dtype}}$ bytes é enviado até $k$ vezes — rendendo $T_{\text{local}} \cdot k \cdot H \cdot b_{\text{dtype}}$ bytes transmitidos por GPU por camada. (A quantização *FP8* dos *hidden states* *antes* do *Dispatch* corta esse volume no fio em **50%** em relação ao *BF16*: ex., $H=7168 \implies 7\text{ KB/token}$ em *FP8* + ~128 B de fatores de escala).
3. ***Grouped GEMM* Local (*FFN* dos *Experts*):**
   Cada GPU executa *SwiGLU FFN* (`Gate + Up` $\to$ `SiLU` $\to$ `Down`) sobre todos os *tokens* recebidos para cada um de seus $E / N_{\text{EP}}$ *experts* locais.
4. **`All-to-All` *Combine*:**
   Cada GPU envia os vetores de saída computados dos *experts* de volta à GPU de origem, que executa a redução ponderada:
   $$y_i = \sum_{j=1}^{k} g_{i,j} \cdot \text{Expert}_{e_{i,j}}(x_i)$$

### Por que o `ncclAlltoAll` Padrão Falha e Como *Kernels* Estilo *DeepEP* Resolvem Isso

Usar `ncclAlltoAll` / `ncclAlltoAllv` genérico (o *backend* por trás de `torch.distributed.all_to_all`) para inferência *MoE* introduz gargalos incapacitantes:
* **Travamento de Sincronização de Metadados:** No *MoE*, o número de *tokens* roteados para cada GPU par varia dinamicamente a cada passo. `ncclAlltoAllv` exige que a CPU *host* conheça `sendcounts`/`recvcounts` exatos antecipadamente — forçando uma `AllGather` extra + travamento de sincronização `cudaMemcpy` GPU-para-CPU (equivalente a chamar `.cpu()` em PyTorch a cada camada) antes mesmo de `AlltoAll` poder ser lançado!
* **Falta de Deduplicação em Nível de Nó:** Se 3 dos *top-8* *experts* de um *token* moram no Nó 4, um `AlltoAll` ingênuo em nível de *token* envia 3 cópias idênticas daquele *token* pela lenta malha *InfiniBand* até o Nó 4.
* **Latência de Lançamento pelo *Host* e Anel:** O lançamento de *kernel* da *NCCL* + *threads proxy* no *host* adicionam ~15–30 µs por coletiva, intoleráveis durante o *Decode* (onde $60\text{ camadas} \times 2\text{ coletivas} = 120$ barreiras queimariam 3.6+ ms apenas em *jitter* de lançamento).

O ***DeepEP* (*DeepSeek Expert Parallelism*)** substitui a *NCCL* por dois *kernels* de comunicação nativos de GPU construídos sob medida:

1. ***Kernel* de Alto *Throughput* (*Prefill* e *Batch* Grande):**
   * **Roteamento Hierárquico em Dois Níveis (*NVLink* + *RDMA*):** Em vez de enviar $k$ cópias pelo *InfiniBand*, uma GPU envia **no máximo 1 cópia** do *token* $x_i$ via *RDMA* para cada **nó** alvo distinto (o DeepSeek-V3 impõe *node-limited routing*, limitando cada *token* a no máximo $M = 4$ nós dentre 8+ nós!). Assim que a cópia única chega à GPU receptora do nó alvo, o ***NVLink* (450–900 GB/s)** faz *broadcast* localmente para todas as GPUs pares naquele nó que hospedam os outros *experts* selecionados. Isso reduz a largura de banda *RDMA* inter-nó em **$2\times\text{–}4\times$**.
   * **Zero Sincronização no *Host*:** Contagens de *tokens* são trocadas via atômicas *RDMA* assimétricas diretamente na memória da GPU sem envolvimento da CPU.

2. ***Kernel* de Baixa Latência (*Decode*, *Batch* Pequeno):**
   * Usa ***IBGDA* (*InfiniBand GPUDirect Async*)** via *NVSHMEM*: os *SMs* da GPU constroem *WQEs* *RDMA* e tocam *doorbells* das *NICs* ConnectX **diretamente a partir de *threads CUDA*** via *PCIe MMIO*, contornando completamente a CPU *host*!
   * Escreve *tokens* quantizados em *FP8* diretamente em *slots* de recebimento pré-alocados assimétricos por *expert* em GPUs remotas (`RDMA Put` + incremento de contador atômico), eliminando cópias intermediárias de *staging* e alcançando **~150–200 µs** de latência `All-to-All` ponta a ponta através de 32–64 GPUs.
   * **Quantização / Precisão no *Combine*:** O *Combine* retorna vetores *BF16* (ou acumulados em *FP32*) para preservar a precisão numérica durante a soma ponderada final.

---

## 2. Desbalanceamento de Carga de *Experts* e Física dos *Stragglers*

Como o `All-to-All Combine` é uma **barreira síncrona**, toda GPU no grupo *EP* precisa esperar até que a GPU mais lenta termine suas *Expert GEMMs* locais:

$$T_{\text{MoE\_step}} = T_{\text{dispatch}} + \max_{r \in \{0 \dots N_{\text{EP}}-1\}} T_{\text{GEMM}}(r) + T_{\text{combine}}$$

Em teoria, a *loss* auxiliar de balanceamento de carga durante o treinamento encoraja roteamento uniforme ($\bar{n} = \frac{k \cdot T}{E}$ *tokens* por *expert*). No **tráfego real de inferência**, o roteamento exibe severa **assimetria *Zipfian* de cauda pesada**:
* **Agrupamento por Domínio e *Token*:** Repositórios de código, esquemas JSON, *prompts* multilíngues ou *boilerplate* repetitivo acionam *experts* especializados específicos repetidamente. Um único *batch* de 256 requisições pode enviar 40% dos *tokens* para apenas 10% dos *experts*.
* **Amplificação de *Straggler*:**
  * No ***Prefill*** ($T_{\text{global}} = 32,768$, $E = 256$, $k=8 \implies$ média de $1,024$ *tokens*/*expert*): Se uma GPU "quente" receber $4\times$ a carga média ($4,096$ *tokens* em seus *experts* locais enquanto pares recebem $600$), aquelas $N_{\text{EP}}-1$ GPUs pares ficam **75% ociosas** esperando na barreira *Combine*.
  * No ***Decode*** ($B = 64$ por GPU): Uma GPU segurando *experts* frios pode receber $0\text{–}2$ *tokens* (puramente *memory-bandwidth-bound* em leituras de pesos, carregando apenas 1–2 *experts* da *HBM*), enquanto uma GPU segurando múltiplos *experts* quentes recebe *tokens* atingindo **todos** os seus *experts* locais, forçando leituras completas da *HBM* de toda matriz local de *expert* e inflando o *ITL* em $2\times\text{–}3\times$.

---

## 3. *Capacity Factor*: Descarte de *Tokens* vs. *Kernels Dropless* (*MegaBlocks*)

Historicamente, o treinamento *MoE* distribuído (*GShard*, *Switch Transformer*) limitava a variância de *stragglers* usando um ***Capacity Factor* ($CF$)** estático:

$$\text{Capacity}_{\text{expert}} = \left\lceil CF \cdot \frac{k \cdot T_{\text{global}}}{E} \right\rceil$$

### Por que o *Capacity Factor* Fixo Falha na Inferência em Produção

* **Descarte de *Tokens* ($CF = 1.0\text{–}1.25$):** Quaisquer *tokens* roteados para o *expert* $e$ além de $\text{Capacity}_{\text{expert}}$ são silenciosamente **descartados** (sua saída de *expert* é zerada, passando apenas a conexão residual). Embora isso limite o tempo máximo de *GEMM* e permita tensores estáticos de formato fixo, descartar *tokens* durante a inferência causa **degradação não determinística de acurácia** (a saída de uma requisição muda dependendo de quais *prompts* de outros *tenants* por acaso compartilham o *batch*!). Em raciocínio e geração de código, descartar até mesmo 2% dos *tokens* pode corromper sintaxe ou derivações matemáticas.
* **Desperdício de *Padding* ($CF \ge 2.0$):** Definir $CF$ alto o suficiente para evitar descartes força todo tensor de *expert* a ser preenchido com zeros até $\text{Capacity}_{\text{expert}}$, desperdiçando $2\times$ capacidade de *HBM*, $2\times$ volume de transferência *PCIe*/*IB* e $2\times$ *FLOPs* de *Tensor Core* multiplicando zeros.

### *Kernels MoE Dropless* (*MegaBlocks* e *Grouped GEMM*)

Em PyTorch ingênuo, executar *batches* de *experts* de tamanho variável exige preencher cada *expert* para um tensor 3D fixo `[E_local, Capacity, H]` (desperdiçando *FLOPs* e *HBM*) ou rodar um laço Python `for e in range(E_local)` de pequenas chamadas `torch.matmul` (incorrendo em pesado *overhead* de lançamento de *kernel*). *Inference engines* de produção eliminam ambos os problemas usando **execução *MoE Dropless***:

1. **Permutação por Soma de Prefixos (`gather` / `scatter`):**
   Dadas contagens dinâmicas de *tokens* por *expert* $[c_0, c_1, \dots, c_{E_{\text{local}}-1}]$, um `cub::DeviceScan::ExclusiveSum` rápido na GPU computa deslocamentos iniciais contíguos exatos `offsets[e]`. Os *tokens* são permutados na *HBM* para um *buffer* denso empacotado com **zero *padding*** ordenado por ID local de *expert*.
2. ***Grouped GEMM* de Comprimento Variável (*MegaBlocks* / *CUTLASS* `GroupedGemm` / *Triton*):**
   Em vez de lançar $E_{\text{local}}$ pequenos *kernels GEMM* separados (o que incorre em enorme *overhead* de lançamento) ou preencher para formatos uniformes, um **único *kernel* persistente de *Grouped GEMM*** agenda números variáveis de *tiles* de *thread-block* `(M_e, N, K)` pelos *SMs* da GPU — onde `M_e = c_e` é a contagem exata de *tokens* do *expert* $e$ arredondada para cima apenas até o múltiplo de *tile* dos *Tensor Cores* (ex.: 16 ou 64)!
   * **Zero *tokens* descartados** (equivalência matemática exata à inferência sem *batching*).
   * **Zero comunicação inter-nó desperdiçada** (apenas *tokens* efetivamente roteados atravessam a malha).
   * **Compromisso:** *Buffers* de saída precisam ser dimensionados para acumulação local de pior caso (ou limitados dinamicamente pelo *batch* local total $\sum c_e \le k \cdot T_{\text{global}}$), e assimetrias extremas de carga ainda criam *stragglers* — o que deve ser resolvido via **Replicação de *Experts***.

---

## 4. Replicação Redundante de *Hot Experts* (*EPLB*)

Para eliminar *stragglers* *sem* descartar *tokens*, sistemas como o DeepSeek-V3 implantam o ***EPLB* (*Expert Parallelism Load Balancer*)** — desacoplando ***logical experts*** ($E$) de ***physical expert slots*** ($S > E$), muito parecido com replicar um *shard* quente entre múltiplos servidores em um banco de dados distribuído:

### Como o *EPLB* Funciona

1. ***Slots* Físicos Superprovisionados:**
   Suponha que um modelo tenha $E = 256$ *experts* lógicos distribuídos entre $N_{\text{EP}} = 64$ GPUs. Em vez de colocar estritamente $256 / 64 = 4$ *experts* por GPU, alocamos **$S = 320$ *slots* físicos** (5 *slots* por GPU = 25% de capacidade redundante).
2. **Telemetria de Carga de Trabalho (Rastreamento de Carga via *EMA*):**
   O *serving engine* rastreia uma Média Móvel Exponencial (*EMA*) das contagens de *tokens* $w_e$ roteados para cada *expert* lógico $e \in [0, 255]$ ao longo de uma janela deslizante (ex.: a cada 100–1.000 passos ou minutos).
3. **Alocação de Réplicas Redundantes:**
   *Hot experts* recebem múltiplas réplicas físicas proporcionais à sua carga. Por exemplo, se o *Expert* `e=17` recebe $4\times$ o tráfego médio, o *EPLB* aloca **4 réplicas físicas** de `e=17` entre 4 GPUs/nós diferentes, reduzindo a carga por réplica para $1\times$.
4. **Empacotamento Hierárquico (*Nível de Nó* $\to$ *Nível de GPU*):**
   O *EPLB* resolve um problema de particionamento balanceado em dois estágios:
   * *Estágio 1 (Inter-Nó):* Empacota grupos de *experts* lógicos nos nós para que o tráfego total do nó fique balanceado e *experts* co-ativados permaneçam colocalizados para explorar o roteamento limitado por nó.
   * *Estágio 2 (Intra-Nó):* Replica os *experts* mais quentes dentro/entre nós e atribui *slots* físicos a GPUs individuais usando empacotamento guloso *Longest-Processing-Time-First* (*LPT*) para que cada GPU tenha contagem esperada de *tokens* quase idêntica $\sum_{s \in \text{GPU}_r} \mathbb{E}[c_s]$.
5. **Seleção de Réplica Durante o *Dispatch*:**
   Quando um *token* roteia para o *expert* lógico `e=17`, o *kernel* de *Dispatch* escolhe deterministicamente (por afinidade de *rank* da GPU de origem — preferindo uma réplica intra-nó se existir uma! — ou *round-robin*/módulo de *hash* `num_replicas`) uma das réplicas físicas, balanceando tanto a **carga de computação** quanto o **tráfego *RDMA* inter-nó**.

```mermaid
flowchart TD
    Tokens["Batch de Tokens Entrante (GPU Local)"] --> Gate["Router / Gate Top-K (Seleciona Experts Lógicos)"]
    Gate --> EPLBMap["Seletor de Réplica EPLB (Afinidade / Round-Robin sobre Slots Físicos)"]
    
    subgraph Telemetry["Laço de Controle EPLB (EMA Assíncrona)"]
        Stats["Contadores de Tokens por Expert"] --> Planner["Empacotador Guloso Hierárquico + Alocador de Réplicas"]
        Planner -.->|"Sincronização Periódica de Pesos / Remapeamento de Slots"| EPLBMap
    end

    EPLBMap -->|"Lógico e=17 (Quente) dividido em 4 Réplicas"| Dispatch["DeepEP All-to-All Dispatch (NVLink + IBGDA RDMA)"]

    subgraph EPCluster["Cluster EP (Slots Físicos de Expert S > E)"]
        subgraph GPU0["GPU 0"]
            S0["Slot 0: Expert 17 (Réplica A)"]
            S1["Slot 1: Expert 42"]
        end
        subgraph GPU1["GPU 1"]
            S2["Slot 2: Expert 17 (Réplica B)"]
            S3["Slot 3: Expert 99"]
        end
        subgraph GPUN["GPU N"]
            S4["Slot 4: Expert 17 (Réplica C)"]
            S5["Slot 5: Expert 201"]
        end
    end

    Dispatch --> GPU0
    Dispatch --> GPU1
    Dispatch --> GPUN

    GPU0 --> GEMM0["Grouped GEMM Dropless"]
    GPU1 --> GEMM1["Grouped GEMM Dropless"]
    GPUN --> GEMMN["Grouped GEMM Dropless"]

    GEMM0 --> Combine["DeepEP All-to-All Combine (Soma Ponderada)"]
    GEMM1 --> Combine
    GEMMN --> Combine
    Combine --> Out["Hidden States de Saída da Camada"]
```

---

## 5. Sobreposição Computação / Comunicação: *Ping-Pong* de *Dual-Microbatch*

Mesmo com *DeepEP* e *EPLB*, `All-to-All Dispatch` e `All-to-All Combine` sobre uma malha inter-nó levam tempo real significativo (~30–50% de um passo de camada fora de *pipeline*). Na execução sequencial ingênua:

```text
[ Atenção ] -> [ AllToAll Dispatch (Tensor Cores OCIOSOS!) ] -> [ Expert GEMM ] -> [ AllToAll Combine (Tensor Cores OCIOSOS!) ]
```

Durante tanto o `Dispatch` quanto o `Combine`, **100% dos *Tensor Cores* ficam ociosos**, derrubando a *Model FLOPs Utilization* (*MFU*).

### *Pipeline Ping-Pong* de *Dual-Microbatch* (*Two-Batch Overlap* / *TBO*)

Como pioneiro no **DeepSeek-V3** (e adotado no *TBO* do *SGLang*/*vLLM*), o *batch* entrante de *tokens* `[B, H]` é dividido ao longo da dimensão de *batch*/sequência em **dois *micro-batches* independentes: *Micro-Batch* A e *Micro-Batch* B (`[B/2, H]` cada)**, executados concorrentemente através de duas *CUDA streams* (`ComputeStream` e `CommStream`) para que a *NIC* transfira um *micro-batch* enquanto os *Tensor Cores* computam no outro:

1. **Estágio 1 (Início de *Prefill*/*Decode*):** `ComputeStream` executa **Atenção** para o *Micro-Batch* A.
2. **Estágio 2 (*Ping*):** `CommStream` lança **`All-to-All Dispatch` para o *Micro-Batch* A** sobre *NVLink*/*RDMA* **simultaneamente enquanto** `ComputeStream` executa **Atenção para o *Micro-Batch* B**.
3. **Estágio 3 (*Pong*):** Assim que o *Dispatch* de A chega, `ComputeStream` executa ***Expert Grouped GEMM* para o *Micro-Batch* A** **simultaneamente enquanto** `CommStream` lança **`All-to-All Dispatch` para o *Micro-Batch* B**.
4. **Estágio 4 (Estado Estacionário do *Pipeline*):** `CommStream` lança **`All-to-All Combine` para o *Micro-Batch* A** (mais Atenção da Camada $l+1$ para A assim que combinado) **simultaneamente enquanto** `ComputeStream` executa ***Expert Grouped GEMM* para o *Micro-Batch* B**!

### Restrições de Hardware para Sobreposição Verdadeira

* **Particionamento de *SM* (Evitando Inanição de *Kernel*):** *Kernels* de comunicação *DeepEP* ainda exigem um pequeno número de *SMs* da GPU (tipicamente 16–24 *SMs* de 132 em uma H100) para executar empacotamento *FP8*, cópias *NVLink* e acionamento de *doorbell RDMA*. Se a *Grouped GEMM* concorrente pegar todos os 132 *SMs*, o *kernel* de comunicação trava esperando por *slots* de *SM* — destruindo a sobreposição! *Engines* de produção limitam o *occupancy* de *SM* da *GEMM* (via ***CUDA Green Contexts*** ou limites explícitos de *grid* `sm_count` no *CUTLASS*/*Triton*, ex.: reservando 20 *SMs* para `CommStream` e 112 *SMs* para `ComputeStream`).
* **Prevenção de Serialização de *Stream* (`CUDA_DEVICE_MAX_CONNECTIONS`):** Definir `CUDA_DEVICE_MAX_CONNECTIONS=1` (usado no treinamento para preservar ordem estrita de `AllReduce`) serializa *CUDA streams* separadas em uma única fila de trabalho de hardware, **quebrando a sobreposição**. A inferência desagregada/*MoE* exige filas multi-conexão (`>= 8`) ou eventos *CUDA* explícitos (`cudaStreamWaitEvent`) entre `ComputeStream` e `CommStream`.
* **Compromisso Peso vs. Ativação de Atenção-Antes-do-*MoE*:** Dividir em dois *micro-batches* reduz pela metade a dimensão $M$ da *GEMM* por *micro-batch*; portanto, o *TBO* melhora o *throughput* durante o ***Prefill*** e o ***Decode* de *batch* grande** ($B \ge 64$), onde dividir $M$ ao meio ainda mantém os *Tensor Cores* saturados, enquanto em *batch sizes* minúsculos ($B \le 8$) prefere-se `IBGDA` de baixa latência em *batch* único para evitar dobrar as leituras de pesos da *GEMM* na *HBM*!

```mermaid
sequenceDiagram
    autonumber
    participant Comp as "ComputeStream (112 SMs: Tensor Cores)"
    participant Comm as "CommStream (20 SMs: DeepEP NVLink + IBGDA)"
    participant Net as "Malha de Interconexão (NVSwitch + IB RDMA)"

    Note over Comp,Net: Execução da Camada l com Ping-Pong de Dual-Microbatch
    Comp->>Comp: MicroBatch A: Atenção + Gate (Camada l)
    
    par Slot de Sobreposição 1: Dispatch A enquanto Computa Attn B
        Comp->>Comp: MicroBatch B: Atenção + Gate (Camada l)
    and
        Comp-->>Comm: Sinalizar A pronto para Dispatch
        Comm->>Net: MicroBatch A: AllToAll Dispatch
    end

    par Slot de Sobreposição 2: Expert GEMM A enquanto Faz Dispatch B
        Net-->>Comp: Tokens do MicroBatch A chegaram
        Comp->>Comp: MicroBatch A: Grouped GEMM Dropless (Experts)
    and
        Comp-->>Comm: Sinalizar B pronto para Dispatch
        Comm->>Net: MicroBatch B: AllToAll Dispatch
    end

    par Slot de Sobreposição 3: Combine A enquanto Computa Expert GEMM B
        Comp-->>Comm: Sinalizar saídas de expert de A prontas
        Comm->>Net: MicroBatch A: AllToAll Combine
    and
        Net-->>Comp: Tokens do MicroBatch B chegaram
        Comp->>Comp: MicroBatch B: Grouped GEMM Dropless (Experts)
    end

    par Slot de Sobreposição 4: Attn Camada l+1 de A enquanto Faz Combine B
        Net-->>Comp: MicroBatch A combinado -> Atenção Camada l+1
        Comp->>Comp: MicroBatch A: Atenção + Gate (Camada l+1)
    and
        Comp-->>Comm: Sinalizar saídas de expert de B prontas
        Comm->>Net: MicroBatch B: AllToAll Combine
    end
```

---

> **Navegação:** [Ant.: 03 — Transporte de Estado *KV*](./03-kv-state-transport.md) | [Índice do Estágio 9](./README.md) | **Próximo:** [05 — Dimensionamento de *Cluster* e Razão *P*/*D*](./05-cluster-sizing-and-pd-ratio.md)