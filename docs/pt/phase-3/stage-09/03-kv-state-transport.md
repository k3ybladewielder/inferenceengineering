# 03 — Transporte de Estado *KV*

> **Navegação:** [Ant.: 02 — Arquitetura Desagregada *Prefill*/*Decode*](./02-disaggregated-prefill-decode-architecture.md) | [Índice do Estágio 9](./README.md) | **Próximo:** [04 — Engenharia de Sistemas *MoE* Distribuídos](./04-distributed-moe-systems-engineering.md)

Quando o processamento do *prompt* (*Prefill*) e a geração de *tokens* (*Decode*) rodam em servidores separados, o estado intermediário de atenção computado durante o *Prefill* precisa ser movido pela rede antes que o *Decode* possa gerar o segundo *token*. Este documento explica a matemática, o software de transporte, as técnicas de *pipelining* e os *layouts* de memória da GPU necessários para mover gigabytes de estado em milissegundos.

---

## Conceitos e Terminologia Principais

Cada parâmetro de modelo, primitiva de rede e mecanismo de memória de GPU usado neste documento é definido abaixo em ordem de dependência:

### 1. Fundamentos de Estado do Modelo e da Atenção
* ***Prefill*, *Decode*, *TTFT* e *KV Cache*:** O *Prefill* processa todos os *tokens* do *prompt* em paralelo e emite o primeiro *token* (concluindo o ***TTFT***, *Time to First Token*). O *Decode* gera *tokens* subsequentes um a um. O ***KV (Key-Value) Cache*** armazena os vetores de atenção *Key* e *Value* de todos os *tokens* processados para que o *Decode* não os recompute.
* **Componentes da Camada *Transformer* ($L_{\text{layers}}$, *QKV Proj*, *RoPE*, *FlashAttention*, *FFN*/*MLP*):** Um *LLM* empilha $L_{\text{layers}}$ camadas *Transformer*. Cada camada computa vetores *Query*, *Key* e *Value* (***QKV Projection***), aplica rotação posicional (***RoPE***, *Rotary Position Embedding*) a $Q$ e $K$, computa atenção (***FlashAttention***) e termina com uma rede *feed-forward* (***FFN*/*MLP***: projeções `Gate + Up + Down`, que consome ~65–75% das operações matemáticas ou ***FLOPs*** da camada).
* ***GQA* (*Grouped-Query Attention*) e *MLA* (*Multi-Head Latent Attention*):** ***GQA*** reduz o tamanho do *KV cache* compartilhando $n_{\text{kv\_heads}}$ cabeças *Key*/*Value* (cada uma de dimensão $d_{\text{head}}$) entre múltiplas cabeças *Query*. ***MLA*** (usado no DeepSeek-V3) comprime *Keys* e *Values* em um único vetor latente compacto de tamanho $d_c + d_R$ por *token*.
* ***BF16* / *FP16* vs. *FP8*:** ***BF16*/*FP16*** armazenam cada número em 2 bytes; ***FP8*** usa 1 byte, cortando pela metade a memória de *KV cache* e os bytes de rede.

### 2. Barramentos de Hardware, Malhas e Primitivas *RDMA*
* ***NIC*, *400G NDR*, *100GbE* e *Multi-Rail Striping*:** Uma ***NIC*** é o adaptador de rede de um servidor (ex.: *InfiniBand* ***NDR*** de 400 Gbps a ~48 GB/s de velocidade efetiva, ou Ethernet de 100 Gbps ***100GbE***). ***Multi-rail striping*** divide uma grande transferência através de todas as 8 *NICs* em um servidor de 8 GPUs em paralelo (~384 GB/s agregados).
* ***PCIe*, *BAR1*, `MaxReadReqSize`, *QPI*/*UPI*, *NVMe-oF*, *CXL* e *SRAM*:** ***PCIe*** é o barramento da placa-mãe ligando CPUs, GPUs e *NICs*; ***BAR1*** é a janela de endereço *PCIe* expondo a *HBM* da GPU para a *NIC*; **`MaxReadReqSize`** é um limite de hardware *PCIe* sobre tamanhos de transação única de leitura. ***QPI*/*UPI*** são *links* inter-soquete de CPU (cruzá-los desacelera transferências *PCIe*). ***NVMe-oF*** (*NVMe over Fabrics*) e ***CXL*** conectam *SSDs*/*DRAM* remotos; ***SRAM*** é memória rápida *on-chip* (usada dentro da *NIC* para armazenar traduções de endereço em *cache*).
* ***RDMA*, `libibverbs`, `ibv_reg_mr`, `ibv_reg_dmabuf_mr`, `nvidia-peermem`, `dma-buf` e *MTT*:** ***RDMA*** permite que uma *NIC* leia/escreva memória remota diretamente, contornando o *kernel* do SO. **`libibverbs`** é a biblioteca *RDMA* do Linux. O **registro de memória** (`ibv_reg_mr` ou o moderno `ibv_reg_dmabuf_mr` via `nvidia-peermem`/`dma-buf`) fixa páginas de GPU e escreve seus endereços físicos *BAR1* na ***MTT* (*Memory Translation Table*)** da *NIC*, retornando **`lkey`** (chave de acesso local) e **`rkey`** (chave de acesso remota).
* ***WQE*, *SQ*, `ibv_post_send`, *Doorbell Batching*, `ibv_sge` e `max_sge`:** O software submete ***WQEs* (*Work Queue Elements*)** para uma ***Send Queue* (*SQ*)** via `ibv_post_send` e toca o ***Doorbell*** da *NIC*. ***Doorbell batching*** encadeia muitos *WQEs* e toca o *doorbell* uma única vez. Um **`ibv_sge` (*Scatter-Gather Element*)** permite que um *WQE* descreva até `max_sge` *chunks* de memória não contíguos.
* **Verbos *One-Sided* (`RDMA_WRITE`, `RDMA_WRITE_WITH_IMM`, `RDMA_READ`):** `RDMA_WRITE` empurra dados para um endereço virtual remoto (`remote_va`) usando `rkey` com zero envolvimento da CPU remota (`WITH_IMM` adiciona uma *flag* de notificação de 32 bits). `RDMA_READ` puxa dados de um par remoto.

### 3. *Middleware* de Transporte e *Pipelining* em GPU
* ***NCCL* / `PyNccl`:** A biblioteca de comunicação coletiva da NVIDIA; ela assume um grupo fixo de GPUs onde a falha de um nó derruba o comunicador.
* ***NIXL*, *UCX* (`UCT`, `UCP`, `rc_mlx5`, `dc_mlx5`, `cuda_ipc`, `gdr_copy`, `RNDV`) e *Mooncake TE*:** ***NIXL*** (*NVIDIA Inference Transfer Library*) fornece agentes ponto a ponto dinâmicos (`nixlAgent`) e listas de transferência assíncronas (`nixlXferDescList`) sobre *backends* plugáveis como ***UCX***, ***GPUDirect RDMA***, ***GPUDirect Storage* (*GDS*)** e ***NVSHMEM*** (*RDMA* iniciado pela GPU). O ***UCX*** divide-se em **`UCT`** (transportes de hardware: `rc_mlx5` *Reliable Connected*, `dc_mlx5` *Dynamically Connected* para evitar $O(N^2)$ *Queue Pairs*, `cuda_ipc` *NVLink*, `gdr_copy` mapeamento *BAR*) e **`UCP`** (escolhe cópia *inline* ***Eager*** para $<8\text{ KB}$ ou ***Rendezvous `RNDV`*** *zero-copy* para tensores em massa). ***Mooncake TE*** é um motor de transferência C++ *RDMA*/*NVMe-oF* com roteamento *multi-rail* consciente de topologia.
* ***CUDA Streams* e Eventos (`ComputeStream`, `TransferStream`, `cudaEventRecord`, `cudaStreamWaitEvent`):** ***CUDA Streams*** são filas independentes de operações da GPU. Gravar um `cudaEventRecord` na `ComputeStream` e esperar por ele via `cudaStreamWaitEvent` na `TransferStream` sincroniza transferências de dados com a computação inteiramente na GPU sem bloquear a CPU *host*.

### 4. *Layouts* *PagedAttention*, *TP Resharding* e *CUDA VMM*
* ***PagedAttention*, *Layouts* *NHD* vs. *HND* e *Kernel* de *Staging* *Triton*/*CUDA*:** ***PagedAttention*** armazena o *KV cache* em blocos virtuais de tamanho fixo (`block_size` *tokens*). O *layout* ***NHD*** (`[num_blocks, 2, num_layers, ...]`) espalha os dados de cada camada através de milhares de blocos; o *layout* ***HND*** (`[num_layers, 2, num_blocks, ...]`) agrupa blocos por camada primeiro. Um ***kernel* leve *Triton*/*CUDA*** pode empacotar blocos espalhados em um ***staging buffer* contíguo** na GPU em ~15–20 µs para que o *RDMA* envie uma única escrita em massa.
* ***Tensor Parallelism* Assimétrico ($TP_P \neq TP_D$) e Deduplicação de Cabeças *GQA*:** O *Prefill* frequentemente usa mais GPUs por instância ($TP_P = 8$) que o *Decode* ($TP_D = 4$). O transporte deve mapear as cabeças *KV* de cada GPU de *Prefill* nas fatias certas de cabeça no *Decode* — e quando $TP_P > n_{\text{kv\_heads}}$, pular o envio de cópias duplicadas de cabeças *KV* mantidas em *ranks* ímpares.
* ***CUDA VMM* (`cudaMalloc`, `cuMemCreate`, `cuMemMap`, Granularidade de 2 MB) e *Static KV Arena*:** Em vez de registrar memória por requisição, os *engines* alocam uma única ***Static KV Arena*** na inicialização usando *CUDA Virtual Memory Management* (`cuMemCreate` com páginas físicas de 2 MB + `cuMemMap`) e a registram uma única vez, rendendo **0 µs** de *overhead* de registro por requisição e prevenindo *cache misses* na *MTT* da *NIC*.

---

## 1. Matemática de Volume do *KV Cache* e Orçamento de Largura de Banda da Malha

A separação física de *Prefill* e *Decode* introduz uma etapa obrigatória de movimentação de dados entre computar as representações do *prompt* e gerar o segundo *token*: o **Transporte de Estado *KV***. Se implementado ingenuamente (*TCP* *host-staged*, transferência não em *pipeline* do contexto completo, `ibv_reg_mr` dinâmico por requisição ou 100.000 pequenas escritas *RDMA* não contíguas), o transporte de *KV* adiciona centenas de milissegundos ao *TTFT* e destrói os benefícios da desagregação.

Para um *Transformer* padrão *Grouped-Query Attention* (*GQA*), o *KV cache* para um *prompt* de comprimento $S$ *tokens* corresponde a um tensor PyTorch de formato `[L_layers, 2, S, n_kv_heads, d_head]`. Seu volume total em bytes é:

$$\text{Bytes}_{\text{KV}}(S) = 2 \times L_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times S \times b_{\text{dtype}}$$

Onde o fator $2$ contabiliza $K$ e $V$, e $b_{\text{dtype}}$ é $2\text{ bytes}$ para *FP16*/*BF16* ou $1\text{ byte}$ para *FP8*. Por exemplo, no Llama-3.1-70B ($L_{\text{layers}} = 80$, $n_{\text{kv\_heads}} = 8$, $d_{\text{head}} = 128$) em *BF16*, cada *token* consome $2 \times 80 \times 8 \times 128 \times 2 = 327,680\text{ bytes} = 320\text{ KB}$, de modo que um *prompt* de 32k *tokens* gera **10.0 GB** de estado *KV* que precisa cruzar a rede.

### Exemplos Concretos de Dimensionamento (*BF16* vs. *FP8*)

| Modelo | $L_{\text{layers}}$ | $n_{\text{kv\_heads}}$ | $d_{\text{head}}$ | Bytes *KV* / *Token* (*BF16*) | *KV* em $S=8\text{k}$ | *KV* em $S=32\text{k}$ | Transferência Sem *Pipeline* @ 400G (1 *NIC*, 48 GB/s) | *Multi-Rail* em *Pipeline* @ 8x 400G (384 GB/s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Llama-3.1-8B** | 32 | 8 | 128 | 128 KB | 1.0 GB | 4.0 GB | 83 ms ($32\text{k}$) | ~10.4 ms ($32\text{k}$) |
| **Llama-3.1-70B** | 80 | 8 | 128 | **320 KB** | **2.5 GB** | **10.0 GB** | **208 ms** ($32\text{k}$) | **~26.0 ms** ($32\text{k}$) |
| **Llama-3.1-405B** | 126 | 8 | 128 | 504 KB | 3.94 GB | 15.75 GB | 328 ms ($32\text{k}$) | ~41.0 ms ($32\text{k}$) |
| **DeepSeek-V3 (*MLA*)** | 61 | $d_c + d_R = 576$ *(latente)* | — | **~70 KB** *(BF16)* | **547 MB** | **2.19 GB** | **45.6 ms** ($32\text{k}$) | **~5.7 ms** ($32\text{k}$) |

*Insight de Engenharia:* Mesmo com 8x trilhos *InfiniBand NDR* de 400G (384 GB/s agregados), uma transferência não em *pipeline* de 10 GB de *KV* para o Llama-3.1-70B em contexto de 32k leva **26 ms** (e **208 ms** sobre uma única *NIC* de 400G — ou **833 ms** sobre *100GbE*!). Isso torna ***multi-rail striping***, **quantização *FP8* de *KV*** e **sobreposição computação/comunicação por camada** obrigatórios.

---

## 2. Pilhas de *Middleware* de Transporte: *NIXL*, *UCX* e *Mooncake TE*

O treinamento distribuído padrão em PyTorch depende de `torch.distributed` com o *backend* ***NCCL***, que é projetado para operações coletivas simétricas (`AllReduce`, `AllGather`) sobre um grupo de mundo (*world group*) fixo de GPUs. Em um *cluster* de *serving* desagregado, entretanto, *pools* de *Prefill* e *Decode* escalam independentemente e nós podem falhar ou fazer *autoscale* dinamicamente — se um nó cair de um comunicador *NCCL*, o comunicador inteiro aborta e precisa ser reconstruído. Os *inference engines* de produção, portanto, evitam tanto o *boilerplate* bruto de `libibverbs` quanto os grupos de mundo rígidos da *NCCL*, preferindo abstrações especializadas de transporte ponto a ponto:

### 1. *NVIDIA NIXL* (*NVIDIA Inference Transfer Library*)
Projetada especificamente como o plano de dados unificado para inferência desagregada (*NVIDIA Dynamo*, *vLLM*, *TensorRT-LLM*):
* **Abstração Ponto a Ponto Unificada:** Diferentemente da *NCCL* (que exige inicialização coletiva de grupo de mundo onde a falha de um único nó derruba o comunicador), a *NIXL* usa **agentes ponto a ponto assimétricos e dinâmicos** (`nixlAgent`). Nós entram/saem dinamicamente sem barreiras globais.
* ***Plugins* de *Backend* Heterogêneos:** Expõe uma única API de descritores não bloqueante (`nixlXferDescList`) sobre *backends* plugáveis:
  * ***UCX* / *Libfabric*** para *GPUDirect RDMA* sobre *InfiniBand* e *RoCEv2*.
  * ***NVLink* / *NVSHMEM*** para cópias com semântica de memória intra-nó ou no GB200 NVL72.
  * ***GPUDirect Storage* (*GDS*) / *POSIX* / *S3*** para *offloading* hierárquico de *KV* para *NVMe SSDs* ou armazenamento de objetos.
* **Modelo de *Handle* Assíncrono:** `createXferReq` -> `postXferReq` -> *polling* não bloqueante `getXferStatus`, permitindo sobreposição perfeita com *CUDA streams*.

### 2. *UCX* (*Unified Communication X*)
Um *framework* de transporte *HPC* maduro usado por baixo dos panos pela *NIXL*, *vLLM* (conectores `PyNccl`/UCX) e *SGLang*:
* **Arquitetura em Camadas:**
  * `UCT` (*Transport Layer*): *Drivers* diretos de hardware (`rc_mlx5` *IB* *Reliable Connected*, `dc_mlx5` *IB* *Dynamically Connected* para escala massiva de *cluster* sem $O(N^2)$ *QPs*, `cuda_ipc` *NVLink*, `gdr_copy` mapeamento *PCIe BAR* de baixa latência).
  * `UCP` (*Protocol Layer*): Seleciona automaticamente ***Eager Protocol*** (cópia *inline* para metadados minúsculos $< 8\text{ KB}$) vs. ***Rendezvous* (`RNDV`) *Protocol*** (`RDMA_WRITE`/`RDMA_READ` *zero-copy* para tensores *KV* em massa) e gerencia *multi-rail striping* entre múltiplas *NICs*.

### 3. *Mooncake Transfer Engine* (*TE*)
Motor C++ *open-source* construído diretamente sobre `libibverbs`, *NVMe-oF* e *CXL*/*DRAM* para a arquitetura *Mooncake* da Kimi:
* ***Scatter-Gather* Não Contíguo em *Batch*:** Otimizado para transferir centenas de blocos *PagedAttention* descontínuos em uma única chamada via ***doorbell batching*** em hardware (encadeando *WQEs* na *SQ* e tocando o *doorbell* da *NIC* uma única vez).
* **Roteamento *Multi-Rail* Consciente da Topologia:** Vincula automaticamente *buffers* de memória da GPU à sua *NIC* local no *PCIe* (evitando penalidades inter-soquete *QPI*/*UPI*) e balanceia o tráfego *KV* entre *NICs* saudáveis com *failover* automático se um trilho degradar.

---

## 3. Modelos de Transferência *Push* vs. *Pull*

*Engines* desagregados escolhem entre duas direções fundamentais de transferência *RDMA*: ***Push*** (onde o *Prefill* escreve diretamente na *HBM* pré-alocada do *Decode* assim que cada camada termina) e ***Pull*** (onde o *Prefill* estagia blocos *KV* em um *buffer* local ou compartilhado e o *Decode* os busca apenas quando está pronto para admitir a requisição):

### Modelo *Push* (`IBV_WR_RDMA_WRITE` Iniciado pelo *Prefill*)
1. O *Decode* pré-aloca blocos *KV* de destino e envia `(rkey, dest_VAs[])` para o *Prefill*.
2. Conforme o *Prefill* computa tensores *KV*, o *Prefill* os empurra diretamente para a *HBM* do *Decode* via `RDMA_WRITE` (com notificação `IMM` após conclusão).

* **Vantagens:**
  * **Habilita *Streaming* por Camada:** O *Prefill* pode transmitir os blocos *KV* da camada $l$ imediatamente após o término da atenção da camada $l$ — sobrepondo a transferência de rede com a computação de *prefill* das camadas $l+1 \dots L-1$.
  * **Zero Travamento de Computação no *Decode*:** GPUs de *Decode* não desperdiçam ciclos de *SM*/CPU emitindo leituras; *tokens* simplesmente se materializam na *HBM* do *Decode* via *DMA* da *NIC*.
* **Desvantagens:**
  * **Admissão Acoplada:** O *Prefill* precisa saber *qual* instância de *Decode* e *quais* *VAs* físicos de blocos escrever *antes* de o *prefill* começar (ou fazer *buffer* localmente até ser atribuído).
  * **Risco de *Head-of-Line* no *Prefill*:** Se o nó *Decode* alvo travar ou perder um *link* no meio do *prefill*, as filas *TX* do *Prefill* congestionam.

### Modelo *Pull* (`IBV_WR_RDMA_READ` Iniciado pelo *Decode*)
1. O *Prefill* escreve blocos *KV* computados em um *buffer* local registrado (ou faz *offload* para um *Mooncake Store* distribuído em *CPU*/*NVMe*) e publica metadados `(rkey, src_VAs[])` para o *Router*/*Index*.
2. Quando um nó de *Decode* está pronto para admitir a requisição em seu *batch*, o *Decode* emite `RDMA_READ` para puxar os blocos *KV* para sua *HBM* local.

* **Vantagens:**
  * **Desacoplamento Temporal Estrito:** O *Prefill* termina, opcionalmente estagia o *KV* em *host DRAM* barata/*Mooncake Store* e libera imediatamente a *HBM* da GPU para o próximo *prompt* — mesmo que todas as GPUs de *Decode* estejam temporariamente saturadas.
  * **Reuso Nativo de Prefixo por Múltiplos Consumidores:** Múltiplas réplicas de *Decode* podem fazer `RDMA_READ` de blocos *KV* compartilhados de *system-prompt* a partir de um *cache* central em *DRAM* sem coordenar destinos de *push*.
* **Desvantagens:**
  * **Sobreposição por Camada Mais Difícil:** O *Decode* não consegue facilmente começar a puxar a camada $l$ a menos que o *Prefill* sinalize explicitamente a prontidão por camada via memória compartilhada/*flags* atômicas.
  * **Latência de Protocolo Maior:** `RDMA_READ` exige uma ida e volta completa na rede (`Read Request` $\to$ `Read Response`) e consome créditos remotos de conclusão de leitura *PCIe* (tipicamente mais lento/mais sensível ao `MaxReadReqSize` do *PCIe* do que `RDMA_WRITE`s postados).

---

## 4. *Streaming* de *KV* em *Pipeline* por Camada

Em uma camada *Transformer* padrão $l$, as projeções de atenção computam $K_l$ e $V_l$ **antes** que o *FlashAttention* termine, e **muito antes** que a pesada *FFN*/*MLP* da camada (projeções `Gate + Up + Down`, que consomem ~65–75% dos *FLOPs* da camada!) comece.

O ***pipelining* por camada** explora essa estrutura intra-camada para ocultar ~95–99% da latência de transferência *KV* atrás da computação de *Prefill*. Por padrão, o PyTorch executa todas as operações sequencialmente em uma única *CUDA stream*; ao dividir computação e transferências de rede em duas *CUDA streams* independentes sincronizadas com eventos no lado da GPU, a *NIC* começa a transmitir os tensores *KV* da camada $l$ enquanto os *Tensor Cores* da GPU seguem imediatamente para a pesada *MLP* da camada $l$:

1. **Arquitetura *Dual-Stream*:** O *Prefill* executa computações de camada na `ComputeStream` e transferências na `TransferStream` (ou um *poller* *RDMA* dedicado na CPU / *kernel* *NVSHMEM* iniciado pela GPU).
2. **Sinalização por Camada:** Imediatamente após o *kernel* de escrita de $K_l, V_l$ (e *RoPE* em $K_l$) concluir na `ComputeStream`, o *engine* grava um leve `cudaEventRecord(kv_ready[l], ComputeStream)`.
3. **Execução Concorrente:** A `TransferStream` espera por `kv_ready[l]` (via `cudaStreamWaitEvent`, zero bloqueio da CPU!) e dispara a `RDMA_WRITE` / *NIXL* não bloqueante para os blocos *KV* da camada $l$ enquanto a `ComputeStream` prossegue ininterruptamente com a projeção de saída da Atenção, *MLP* da camada $l$ e camadas $l+1 \dots L-1$.
4. **Latência Exposta no Caminho Crítico:**
   Seja $T_{\text{comp}}(l)$ o tempo de computação de uma camada (*MLP* + próxima Atenção) e $T_{\text{comm}}(l) = \frac{\text{Bytes}_{\text{KV}}(l)}{\text{BW}_{\text{eff}}}$ o tempo de transferência *RDMA* da fatia *KV* de uma camada. A latência de rede exposta adicionada ao *TTFT* é:

   $$T_{\text{exposed\_kv}} = \sum_{l=0}^{L-2} \max\!\Big(0,\; T_{\text{comm}}(l) - T_{\text{comp}}(l)\Big) + T_{\text{comm}}(L-1)$$

   *Checagem Numérica (Llama-3.1-70B, $S=16,384$, TP=8 em H100 + 8x 400G IB):*
   * Tempo total de computação do *prefill* $\approx 450\text{ ms} \implies T_{\text{comp}}(l) \approx 5.6\text{ ms/camada}$.
   * Tamanho total do *KV* $= 5.0\text{ GB} \implies 64\text{ MB/camada}$. Sobre 8x *NICs* de 400G (384 GB/s), $T_{\text{comm}}(l) \approx 0.17\text{ ms/camada} \ll 5.6\text{ ms/camada}$!
   * Mesmo sobre uma *única* *NIC* de 400G (48 GB/s), $T_{\text{comm}}(l) \approx 1.33\text{ ms/camada} < 5.6\text{ ms/camada}$!
   * **Resultado:** As camadas $0 \dots 78$ ficam **100% ocultas** ($T_{\text{exposed}} = 0$), e apenas a camada final $L-1$ ($0.17\text{ ms}$ a $1.33\text{ ms}$) fica no caminho crítico do *TTFT* — cortando o *overhead* de transporte exposto de **104 ms para apenas 1.3 ms**!

```mermaid
sequenceDiagram
    autonumber
    participant Comp as "Prefill ComputeStream (GPU)"
    participant Evt as "CUDA Event / Poller"
    participant Trans as "TransferStream / NIC ConnectX"
    participant Dec as "Decode GPU HBM"

    Note over Comp,Dec: Execução da Camada 0
    Comp->>Comp: Camada 0 QKV Proj + RoPE -> Escrever K_0, V_0 na HBM
    Comp->>Evt: cudaEventRecord(kv_ready[0])
    par Cauda de Computação da Camada 0 + Camada 1
        Comp->>Comp: Camada 0 Attention + O_Proj + MLP (5.6 ms)
        Comp->>Comp: Camada 1 QKV Proj + RoPE -> Escrever K_1, V_1
    and Transferência de Rede da Camada 0 (0.2 - 1.3 ms)
        Evt-->>Trans: Disparar RDMA_WRITE(K_0, V_0)
        Trans->>Dec: DMA P2P PCIe Zero-Copy -> Fio IB -> Decode HBM[Camada 0]
    end

    Note over Comp,Dec: Estado Estacionário do Pipeline (Camadas 1 a L-2 Totalmente Ocultas)
    Comp->>Evt: cudaEventRecord(kv_ready[1])
    Evt-->>Trans: RDMA_WRITE Assíncrono(K_1, V_1) enquanto executa MLP Camada 1 + Camada 2

    Note over Comp,Dec: Camada Final L-1
    Comp->>Comp: Camada L-1 QKV + Attn + MLP + LM Head -> Emitir t1 (TTFT!)
    Comp->>Evt: cudaEventRecord(kv_ready[L-1])
    Evt-->>Trans: RDMA_WRITE_WITH_IMM(K_(L-1), V_(L-1), imm=req_done)
    Trans->>Dec: Entregar camada final + flag de conclusão (apenas ~1.3 ms exposto)
```

---

## 5. *Scatter-Gather* de Blocos Paginados vs. *Layout* Contíguo e *TP Resharding*

Transferir *KV caches* em produção raramente é um único `memcpy` contíguo. Duas complexidades estruturais surgem: **fragmentação do *PagedAttention*** e ***Tensor Parallelism* assimétrico ($TP_P \neq TP_D$)**.

### Problema A: *Layout* de Memória do *PagedAttention* e Explosão de *Scatter-Gather*

*Inference engines* alocam *KV cache* em páginas virtuais de tamanho fixo (ex.: `block_size = 16` *tokens*). Existem dois *layouts* físicos comuns de tensor:

1. ***NHD* (*Block-First* / Intercalado):** `[num_blocks, 2, num_layers, num_kv_heads_local, block_size, head_dim]`
   * Em *NHD*, a fatia *KV* de uma única camada para um *prompt* de 32k *tokens* (`2,048` blocos) está **espalhada por 2.048 ilhas de memória não contíguas**, e mesmo dentro de um bloco, a camada $l$ é separada da camada $l+1$ por *strides* minúsculos.
   * Emitir `80 camadas * 2 (K,V) * 2,048 blocos = 327,680` *Work Requests RDMA* separados (`ibv_post_send`) por requisição estoura as profundidades das *Send Queues* em hardware (tipicamente 1K–16K *WQEs*) e trava nos limites de processamento de *WQE* da *NIC* (~10–50M *WQEs*/s -> ~6–30 ms de puro gargalo de *WQE*!).
2. ***HND* / *Layout* *Layer-First*:** `[num_layers, 2, num_blocks, num_kv_heads_local, block_size, head_dim]`
   * Agrupar por `[layer, K/V]` mantém todos os blocos da camada $l$ dentro de uma fatia contígua do *pool* de blocos, permitindo que blocos contíguos (que ocorrem frequentemente durante o *prefill* de um único *prompt*!) sejam coalescidos em **1–16 grandes segmentos *SGE* (`ibv_sge`)** por camada.

#### *Scatter-Gather* (`ibv_sge`) vs. *Staging Buffer* Contíguo em GPU
Quando blocos são não contíguos (ex.: alocação fragmentada de prefixos ou *layout* *NHD*):
* ***Scatter-Gather* em Hardware (`ibv_sge`):** Um único *WQE* aceita um *array* de ponteiros `sge_list[]` (até `max_sge` $\approx 16\text{–}30$ entradas por *WQE* na ConnectX-7). Funciona bem quando a fragmentação é baixa (sequências de IDs de blocos consecutivos), eliminando cópias extras na GPU.
* ***Kernel* de *Staging Gather/Pack* em GPU (Preferido para Alta Fragmentação ou Transposição de *Layout*):** Um *kernel* leve em *Triton*/*CUDA* reúne blocos *PagedAttention* espalhados da camada $l$ em um ***staging buffer* contíguo na GPU** pré-alocado (anel *ping-pong* de `64 MB`). Como a largura de banda da *HBM3*/*HBM3e* é de **3.35–4.8 TB/s**, empacotar 64 MB dentro da *HBM* da GPU leva apenas **~15–20 µs** — enquanto colapsa 2.048 escritas *RDMA* espalhadas em **1 única `RDMA_WRITE` em massa** na velocidade total do fio de 48 GB/s! O *Decode* executa o *kernel* *scatter* inverso na chegada (ou escreve diretamente se pré-transposto).

### Problema B: *Tensor Parallelism* Assimétrico ($TP_P \neq TP_D$) e *Resharding* de *GQA*

Em *clusters* desagregados, o *Prefill* frequentemente roda em $TP_P = 8$ enquanto o *Decode* roda em $TP_D = 4$ ou $TP_D = 2$ (ou até $TP_D = 8$ com um *layout* de cabeça/página diferente). Considere um modelo com **$n_{\text{kv\_heads}} = 8$** (como o Llama-3.1-70B):

* **Caso 1: Agregação de Cabeças ($TP_P = 8 \to TP_D = 4$)**
  * No *Prefill* ($TP_P=8$), cada GPU detém $8 / 8 = 1$ cabeça *KV* (`head_0` em P_GPU0, `head_1` em P_GPU1, etc.).
  * No *Decode* ($TP_D=4$), cada GPU detém $8 / 4 = 2$ cabeças *KV* (`head_0, head_1` em D_GPU0; `head_2, head_3` em D_GPU1, etc.).
  * **Mapeamento de Transporte:** Tanto `P_GPU0` quanto `P_GPU1` transferem sua única cabeça para **deslocamentos distintos de fatia de cabeça** dentro do *buffer* alvo de `D_GPU0`!
  * **Requisito Crucial de *Layout*:** Para que `P_GPU0` e `P_GPU1` escrevam diretamente nos blocos de `D_GPU0` sem uma cópia intermediária, `num_kv_heads_local` deve ser uma dimensão externa relativa a `(block_size, head_dim)` — isto é, `[layer, 2, head_local, block_id, block_size, head_dim]` ou `[layer, 2, block_id, head_local, block_size, head_dim]` onde `P_GPU0` escreve no deslocamento de *stride* `head=0` e `P_GPU1` escreve no deslocamento de *stride* `head=1`. Se `block_id` for externa e `head_local` for interna, `P_GPU0` e `P_GPU1` intercalam dentro de cada bloco, fazendo com que *RDMA* direto sem *scatter*/transposição do lado do *Decode* exija 1 *WQE* por bloco — portanto uma transposição de *staging* na GPU é imensamente mais rápida.

* **Caso 2: Deduplicação de Cabeças *GQA* ($TP_P > n_{\text{kv\_heads}}$, ex.: $TP_P = 8, n_{\text{kv\_heads}} = 4 \to TP_D = 4$)**
  * Quando $TP_P = 8$ e $n_{\text{kv\_heads}} = 4$, as GPUs de *Prefill* `(0,1)`, `(2,3)`, `(4,5)`, `(6,7)` detêm **cópias replicadas idênticas** das cabeças *KV* `0, 1, 2, 3`.
  * Uma camada de transporte ingênua transfere todos os 8 *shards* — desperdiçando **50% da largura de banda *RDMA***!
  * Um transporte consciente de topologia (*NIXL* / *Mooncake*) designa **apenas os *ranks* pares** (`P_GPU0, P_GPU2, P_GPU4, P_GPU6`) como emissores — cortando os bytes de transporte *KV* pela metade com zero computação extra!

```mermaid
flowchart TD
    subgraph PrefillPool["Nó Prefill (TP_P = 8, 1 Cabeça KV por GPU, Layout Paginado NHD)"]
        P0["P_GPU 0: Cabeça KV 0 (Páginas Espalhadas)"] --> Pack0["Kernel GPU Pack/Transpose -> Buffer Contíguo por Camada"]
        P1["P_GPU 1: Cabeça KV 1 (Páginas Espalhadas)"] --> Pack1["Kernel GPU Pack/Transpose -> Buffer Contíguo por Camada"]
        P2["P_GPU 2..7: Cabeças KV 2..7"] --> PackN["Kernels GPU Pack/Transpose"]
    end

    subgraph Transport["NIXL / Mooncake GPUDirect RDMA Multi-Rail"]
        Pack0 -->|"RDMA Write (Trilho 0 -> Fatia Cabeça 0 de D_GPU0)"| Rail0["Switch IB Trilho 0"]
        Pack1 -->|"RDMA Write (Trilho 1 -> Fatia Cabeça 1 de D_GPU0)"| Rail1["Switch IB Trilho 1"]
        PackN -->|"RDMA Writes -> D_GPU1..3"| RailN["Switches IB Trilhos 2..7"]
    end

    subgraph DecodePool["Nó Decode (TP_D = 4, 2 Cabeças KV por GPU)"]
        Rail0 -->|"Escrita BAR1 Direta para Staging / Cabeça 0"| D0["D_GPU 0: Monta Cabeças 0 e 1 em Blocos PagedAttention"]
        Rail1 -->|"Escrita BAR1 Direta para Staging / Cabeça 1"| D0
        RailN -->|"Escritas BAR1 Diretas"| D1["D_GPU 1..3: Montam Cabeças 2..7 em Blocos PagedAttention"]
    end
```

---

## 6. *Overhead* de Registro de Memória (`ibv_reg_mr`) e Mitigação

No PyTorch, chamar `torch.empty(...)` normalmente pega memória rapidamente do alocador interno de *cache* do PyTorch. Com *RDMA*, entretanto, uma *NIC* não pode fazer *DMA* com segurança de um tensor recém-alocado até que suas páginas virtuais sejam fixadas na memória física e mapeadas na tabela de tradução em hardware da *NIC* via `ibv_reg_mr()`. Chamar `ibv_reg_mr()` na memória da GPU é **proibitivamente caro no caminho quente da inferência**:

1. **Armadilha de *Kernel* e Fixação de Páginas:** Entra no *kernel* do Linux, trava faixas de endereços virtuais, consulta `nvidia-peermem` / `dma-buf` por mapeamentos físicos *BAR1* através de todas as páginas de GPU de 2 MB / 64 KB.
2. **Programação da *MTT* da *NIC*:** Envia comandos *PCIe* para escrever milhares de entradas da *Memory Translation Table* na *SRAM*/*cache* embarcada da *NIC* ConnectX.
3. **Custo de Latência:** Registrar um único *buffer* de 100 MB leva **~500 µs a 5 ms** (e registrar 100 tensores separados de 1 MB pode exceder **50 ms**), serializando completamente a execução de requisições.

### Mitigações em Produção

1. **Pré-Registro da *Static KV Arena* (Obrigatório):**
   * Na inicialização do *engine*, aloque todo o *pool* de *KV Cache* como uma **única arena virtual contígua** (ex.: 60 GB via `cudaMalloc` ou `cuMemCreate` + `cuMemMap`) mais um pequeno *pool* fixo de ***Staging Buffers* alinhados contiguamente** (ex.: $4 \times 128\text{ MB}$).
   * Chame `ibv_reg_dmabuf_mr()` (ou `ibv_reg_mr()` via `registerMem` da *NIXL*) **uma vez na inicialização**, mantendo em *cache* o par resultante `(lkey, rkey)` por todo o tempo de vida do processo.
   * ***Overhead* de Registro por Requisição:** **0 µs**. Todo ID de bloco *PagedAttention* `b` simplesmente mapeia para `base_va + b * block_bytes` usando o mesmo par pré-registrado `rkey`/`lkey`.
2. **Páginas Grandes / Alocações Físicas Contíguas de 2 MB:**
   * Usar *CUDA VMM* (`cuMemCreate` com granularidade física de 2 MB) minimiza o número de entradas *MTT* em *cache* na *NIC* ConnectX — prevenindo ***MTT cache misses*** dentro do hardware da *NIC* ao fazer *scatter* aleatório através de uma arena *KV* de 100 GB.
3. ***Caching* de *Handles* de Memória de Pares (Troca Única de `rkey`):**
   * Em vez de trocar metadados `rkey` por requisição, agentes de *Prefill* e *Decode* trocam seus descritores estáticos de arena `(base_va, rkey, block_stride)` uma vez durante o *handshake* do *cluster*. Mensagens de controle por requisição carregam apenas *arrays* compactos de **Block IDs** inteiros (ex.: `[104, 105, 819, ...]`), mantendo *RPCs* de controle abaixo de 1–2 KB.

---

> **Navegação:** [Ant.: 02 — Arquitetura Desagregada *Prefill*/*Decode*](./02-disaggregated-prefill-decode-architecture.md) | [Índice do Estágio 9](./README.md) | **Próximo:** [04 — Engenharia de Sistemas *MoE* Distribuídos](./04-distributed-moe-systems-engineering.md)