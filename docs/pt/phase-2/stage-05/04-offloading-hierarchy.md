# 04 — Hierarquia de *Offloading*: Movimentação Assíncrona Entre *VRAM*, *Pinned RAM* e *NVMe*

[← Anterior: Quantização de *KV*](./03-state-compression-kv-quantization.md) · [Visão Geral do Estágio 5](./README.md) · [Próximo: Políticas de Gerenciamento e *Eviction* →](./05-management-policies-eviction.md)

---

Mesmo com compressão e paginação, a memória interna de uma GPU enche rapidamente quando centenas de usuários fazem pausas entre turnos em conversas longas. Esta lição explica como servidores de inferência movem dados inativos do *KV cache* entre a RAM do sistema e unidades de estado sólido em segundo plano sem pausar a geração ativa de *tokens*.

## Conceitos e Terminologia

* **Camada 1 (*Tier 1*: *GPU HBM3* / *VRAM*), Camada 2 (*Tier 2*: *Host DDR5 DRAM*) e Camada 3 (*Tier 3*: *NVMe SSD* / *RAID-0*):** Uma hierarquia de armazenamento em três níveis: ***Tier 1*** é a memória interna ultrarrápida da GPU (***HBM3* / *HBM3e* / *VRAM***); ***Tier 2*** é a memória principal da CPU do servidor (***Host DDR5 DRAM***); ***Tier 3*** é o armazenamento *flash* não volátil ***NVMe SSD*** (frequentemente distribuído em *striping* por múltiplas unidades como ***RAID-0*** para maior velocidade).
* ***PagedAttention*, *GQA*, *FP8*, *TP=2*, *Decode* e *ITL*:** ***PagedAttention*** armazena o *KV cache* em blocos de tamanho fixo; ***GQA*** compartilha cabeças *KV* entre cabeças de *query*; ***FP8*** armazena números em 1 *byte*; ***TP=2*** divide um modelo entre 2 GPUs. ***Decode*** gera um *token* por passo, e ***ITL* (*Inter-Token Latency*)** é o atraso entre *tokens* consecutivos.
* ***PCIe* (*Gen4*/*Gen5 x16*), *PCIe TLP* e *NVLink-C2C*:** ***PCIe*** é o barramento de expansão que conecta CPU, RAM, unidades *NVMe* e GPUs (os dados trafegam em pacotes com cabeçalhos ***TLP*, *Transaction Layer Packet***). ***NVLink-C2C*** é uma interconexão direta *chip-to-chip* muito mais rápida usada em sistemas NVIDIA Grace-Hopper.
* ***DMA* (*Direct Memory Access*) e *Copy Engines* (*H2D* / *D2H*):** ***DMA*** permite que controladores de hardware transfiram dados diretamente entre *pools* de memória sem a CPU copiar *bytes* um a um. GPUs possuem ***Copy Engines* (*CE*)** dedicados que movem dados ***H2D* (*Host-to-Device*, RAM da CPU $\to$ *VRAM* da GPU)** e ***D2H* (*Device-to-Host*, *VRAM* da GPU $\to$ RAM da CPU)** simultaneamente (***full duplex***) sem usar os núcleos de computação da GPU (***SMs***).
* ***Pageable Memory* vs. *Pinned (Page-Locked) Memory* (`malloc`, `cudaHostAlloc`, `cudaHostRegister`):** Alocações normais de CPU (`malloc` / `new`) usam **memória virtual *pageable***, o que significa que o *kernel* Linux pode mover ou fazer ***swap*** de suas páginas físicas de RAM a qualquer momento. Como o *DMA* da GPU não pode mirar com segurança em páginas que se movem, chamar `cudaMemcpyAsync` em memória *pageable* força o *driver* a bloquear e copiar através de um ***staging (bounce) buffer*** temporário. ***Pinned (page-locked) memory*** — alocada via **`cudaHostAlloc`** ou registrada via **`cudaHostRegister`** (ex.: sobre um *buffer* `mmap`) — trava páginas físicas na RAM para que o *DMA* execute assincronamente na velocidade máxima do *PCIe*.
* ***NUMA*, *PCIe Root Complex* e Links entre *Sockets* (*UPI* / *Infinity Fabric*):** Em servidores multi-CPU, cada *socket* de CPU possui sua própria RAM local (***NUMA node***) e ***PCIe Root Complex*** (o *hub* que conecta as GPUs próximas). Alocar *pinned RAM* no *socket* de CPU errado força toda transferência *DMA* a passar por *links* mais lentos entre *sockets* (***UPI*** na Intel, ***Infinity Fabric*** na AMD); ferramentas como `nvidia-smi topo -m` e `numa_alloc_onnode` / `mbind` garantem que GPU e RAM fiquem no mesmo *NUMA node*.
* ***CUDA Streams*, `cudaEvent_t` e *RAW Hazard*:** Uma ***CUDA stream*** é uma fila independente de trabalho na GPU (`compute_stream` para matemática, `d2h_stream` para despejo/*spill*, `h2d_stream` para *prefetching*; `cudaStreamNonBlocking` evita sincronizações globais indesejadas). Diferente de `cudaDeviceSynchronize()` ou `cudaStreamSynchronize()` (que travam a CPU), cercas (**fences**) com **`cudaEvent_t`** — via **`cudaEventRecord`**, **`cudaStreamWaitEvent`** e **`cudaEventQuery`** — impõem ordenação diretamente na GPU para que um ***RAW (Read-After-Write) hazard*** (sobrescrever ou ler um bloco no meio da transferência) nunca ocorra.
* ***Scatter-Gather*, `cudaMemcpyBatchAsync` e Agrupamento *Layer-Major*:** Copiar separadamente o minúsculo bloco de $32\text{ KiB}$ de cada camada desperdiça tempo em lançamentos de *driver* e cabeçalhos *PCIe*. Empacotar blocos espalhados em um *buffer* contíguo da GPU primeiro (ou agrupar todas as $L$ camadas de um bloco juntas, ***layer-major***) transforma muitas cópias minúsculas em uma única grande transferência de múltiplos *megabytes*.
* ***POSIX I/O*, *OS Page Cache*, *Syscall* e `O_DIRECT`:** Chamadas de arquivo padrão (`read`/`write`/`pread`/`pwrite`) são ***syscalls*** (a CPU alterna para o *kernel* do SO) que copiam dados através do ***OS Page Cache*** (desperdiçando RAM e CPU). Abrir arquivos com **`O_DIRECT`** ignora o *OS Page Cache* para *DMA* direto de *NVMe* para RAM em espaço de usuário, desde que *buffers* e deslocamentos estejam alinhados ao tamanho de bloco do SSD ($512\text{ B}$ ou $4\text{ KiB}$).
* **Linux `io_uring` (*SQ*, *CQ*, `IORING_SETUP_SQPOLL`):** Uma interface assíncrona de E/S de alta velocidade do Linux que usa dois *ring buffers* compartilhados sem travas — uma ***Submission Queue* (*SQ*)** de requisições (***SQEs***) e uma ***Completion Queue* (*CQ*)** — com *buffers* *pinned* pré-registrados (`IORING_REGISTER_BUFFERS`) e *polling* opcional no *kernel* (`IORING_SETUP_SQPOLL`) para saturar unidades *NVMe* com *syscalls* mínimas (`io_uring_enter()`).
* ***GPUDirect Storage* (*GDS* / `cuFile`), *BAR1 P2P* e *ACS*/*IOMMU*:** ***GDS*** (`libcufile`: `cuFileRead`/`cuFileWrite`/`cuFileReadAsync`) permite que uma unidade *NVMe* faça *DMA* diretamente para a memória da GPU (***BAR1 P2P***) via um ***PCIe switch***, pulando inteiramente a RAM da CPU — a menos que ***ACS* (*Access Control Services*)** da placa-mãe ou tradução ***IOMMU*** forcem o tráfego de volta através do *CPU root complex*.
* ***Predictive Prefetching* e *Double-Buffering* (*Ping-Pong*):** ***Request-level prefetch*** começa a carregar o *KV cache* de uma sessão que retorna a partir da RAM/*NVMe* enquanto a requisição ainda está aguardando na fila. ***Layer-by-layer pipelined prefetch*** usa dois *slots* alternantes na *VRAM* (***double-buffered* / *ping-pong***) para carregar o *KV* da Camada $l+1$ enquanto computa a Camada $l$.

---

## 1. A Barreira de Largura de Banda e Capacidade: Por que Três Camadas de Memória?

Mesmo com *PagedAttention*, *GQA* e quantização *FP8*, a capacidade de *HBM* da GPU permanece fundamentalmente escassa em relação a sessões agênticas *multi-tenant*:

* Uma NVIDIA H100 de 80 GB aloca ~$70\text{ GB}$ para pesos *FP8* (para um modelo 70B) ou ~$40\text{ GB}$ por GPU em *TP*=2, deixando $30\text{–}40\text{ GB}$ para blocos *KV*.
* Uma única sessão de 128K *tokens* no Llama-3.1-70B em *FP8* consome $160\text{ KiB/token} \times 131{,}072 \approx \mathbf{20.0\text{ GiB}}$. Apenas **duas** sessões de usuários ociosos esperando pelo próximo turno do chat esgotam o *pool* de *KV* de uma GPU inteira!
* Recomputar $128\text{K}$ *tokens* no turno seguinte queima $\sim 18\text{ segundos}$ de tempo dos *Tensor Cores*; mantê-los na *VRAM* leva a concorrência à falência.

A solução é uma **malha hierárquica de memória *KV* em 3 camadas** abrangendo ***GPU HBM* (Tier 1)**, ***Pinned Host DRAM* (Tier 2)** e **Armazenamento *NVMe SSD* (Tier 3)**.

### Comparação da Física de Hardware

| Camada | Mídia | Capacidade Típica (por Nó) | Largura de Banda de Pico | Latência de Acesso Aleatório | Largura de Banda Relativa vs. *HBM3* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***Tier 1*** | *GPU HBM3* / *HBM3e* | $80\text{–}192\text{ GB/GPU}$ | **$3.35\text{–}8.0\text{ TB/s}$** | $\sim 100\text{ ns}$ | $1\times$ |
| ***Tier 2*** | *Host DDR5 DRAM* (via *PCIe Gen4/5 x16*) | $512\text{ GB–}4\text{ TB}$ | *PCIe 4.0 x16*: **$\sim 25\text{–}28\text{ GB/s}$** ef.<br>*PCIe 5.0 x16*: **$\sim 52\text{–}58\text{ GB/s}$** ef.<br>(*NVLink-C2C* Grace-Hopper: $\sim 450\text{ GB/s}$) | $\sim 1\text{–}3\ \mu\text{s}$ (*setup* de *DMA*) | **$\sim 60\times\text{–}250\times$ mais lenta** |
| ***Tier 3*** | *Array* *Enterprise NVMe SSD* (*RAID-0* / *Gen5*) | $4\text{–}64\text{ TB}$ | *NVMe Gen4* único: $\sim 7\text{ GB/s}$<br>4× *Gen5 RAID-0*: **$\sim 28\text{–}50\text{ GB/s}$** | $\sim 10\text{–}80\ \mu\text{s}$ | **$\sim 100\times\text{–}500\times$ mais lenta** |

### A Consequência Matemática Central: Sobreposição Computação–Transferência É Obrigatória

Suponha que façamos *swap* de um *KV cache* de $20\text{ GiB}$ de forma síncrona sobre *PCIe Gen4 x16* ($\sim 25\text{ GB/s}$ efetivos):
$$t_{\text{sync\_swap}} = \frac{20\text{ GiB}}{25\text{ GB/s}} \approx 859\text{ ms}$$
Se a *compute stream* da GPU bloquear por $859\text{ ms}$ enquanto `cudaMemcpy` transfere blocos *KV*, o *ITL* do *decode* dispara $30\times$!

Ainda mais crítico, observe o **ponto de cruzamento (*crossover point*)** entre **Recarregamento de *KV*** vs. **Recomputação de *KV***:
* **Tempo de recarregamento por *token*** (Llama-3.1-70B *FP8*: $160\text{ KiB/token}$) sobre *PCIe Gen5 x16* ($55\text{ GB/s}$):
  $$t_{\text{reload/tok}} = \frac{160\text{ KiB}}{55\text{ GB/s}} \approx 2.9\ \mu\text{s/token} \implies 32\text{K tokens em } \sim 95\text{ ms}$$
* **Tempo de recomputação por *token*** (*Tensor Cores* *FP8* da H100 a $1{,}200\text{ TFLOPS}$ ef.):
  $$t_{\text{recomp/tok}} \approx \frac{2 \times 70\times 10^9}{1.2\times 10^{15}} \approx 117\ \mu\text{s/token} \implies 32\text{K tokens em } \sim 3{,}830\text{ ms}$$

Fazer *offloading*/recarregamento sobre *PCIe* é **$\sim 40\times$ mais rápido do que recomputar** para modelos 70B — **desde que** as transferências aconteçam **assincronamente em segundo plano** sem travar a *compute stream* ativa! (Observação: para modelos muito pequenos como 1B–3B densos sem compressão *GQA*, a recomputação pode se aproximar da velocidade de recarregamento no *PCIe*; políticas sensíveis a custo ponderam essa razão exata.)

---

## 2. *Tier 1* ↔ *Tier 2*: Mecânica de *VRAM* e *Pinned Host RAM*

### 2.1 Por que Memória *Pageable* no *Host* Mata a Sobreposição Assíncrona (`malloc` vs. `cudaHostAlloc`)

Alocações padrão no *host* (`malloc` / `new` / tensores de CPU padrão do PyTorch como `torch.empty(...)`) residem em **memória virtual *pageable***. O *kernel* Linux pode paginá-las para o *swap* em disco ou migrar seus *frames* físicos de RAM a qualquer momento, e suas páginas físicas na RAM ficam espalhadas.

Se você chamar `cudaMemcpyAsync(dst_gpu, src_pageable_cpu, ..., stream)` (ou `cpu_tensor.to('cuda', non_blocking=True)` sem `pin_memory=True`):
1. O **controlador *DMA* do *Copy Engine* (*CE*)** da GPU não pode ler/escrever endereços virtuais *pageable* diretamente com segurança porque páginas físicas poderiam se mover no meio do *DMA*.
2. Portanto, o *driver* CUDA silenciosamente **bloqueia a *thread* da CPU**, aloca um ***pinned staging buffer* temporário**, executa um `memcpy` na CPU para dentro do *staging buffer*, executa *DMA* do *staging* para a GPU e só então retorna — destruindo tanto o *throughput* do *PCIe* (cópia extra na memória da CPU) quanto a assincronicidade da *stream*!

Para alcançar *DMA* verdadeiro com zero cópia de CPU e não bloqueante na velocidade total de linha do *PCIe* (exatamente como `pin_memory=True` no PyTorch para *DataLoaders*), os *pools* de *KV* no *host* do *Tier 2* **precisam** ser alocados como **memória *page-locked* (*pinned*)**:
```cpp
// Aloca pool KV pinned de 64 GiB no host (travado na DRAM física, acessível por DMA)
cudaHostAlloc(&host_kv_pool, 64ULL << 30, cudaHostAllocDefault);
// Ou registra um buffer existente mapeado via mmap / alinhado:
cudaHostRegister(ptr, size, cudaHostRegisterDefault);
```

> [!WARNING]
> **Armadilha de Topologia *NUMA* e *PCIe Root Complex*:** Em servidores *dual-socket* (ex.: 2× AMD EPYC / Intel Xeon CPUs), as GPUs 0–3 conectam-se ao *NUMA Node* 0 enquanto as GPUs 4–7 conectam-se ao *NUMA Node* 1. Se um *pool* *KV* *pinned* de *Tier 2* para a GPU 0 for alocado no *NUMA Node* 1, toda transferência *DMA* atravessa o *link* entre *sockets* *UPI*/*Infinity Fabric* — cortando a largura de banda pela metade e adicionando latência. Vincule sempre a alocação do *pool pinned* (`numa_alloc_onnode` / `mbind` + `cudaHostRegister`) ao ***NUMA node* exato correspondente ao *PCIe Root Complex* da GPU** (`nvidia-smi topo -m`).

### 2.2 Execução *Dual-Stream* e Sincronização com `cudaEvent`

O hardware da GPU contém **motores de execução independentes**:
* ***SM Compute Engine*:** Executa *GEMMs*, *RoPE*, *Softmax*, Atenção.
* ***Copy Engines* (*CE* — tipicamente 1 motor *DMA* *H2D* e 1 *D2H* em A100/H100):** Executam transferências *PCIe* independentemente em *full duplex* (*Host-to-Device* e *Device-to-Host* simultâneos!) sem consumir *warps* de *SM*.

Para sobrepor o despejo (*spill*) de *KV* (*D2H*) e o *prefetching* (*H2D*) com *forward passes* ativos, o *engine* cria ***CUDA streams* dedicadas não bloqueantes** (`cudaStreamNonBlocking`, análogas a filas `torch.cuda.Stream()` separadas que rodam independentemente da *stream* padrão do PyTorch):
* `compute_stream`: Executa as camadas do *Transformer* $0 \dots L-1$ e a amostragem.
* `d2h_stream` (*Spill stream*): Copia blocos da *VRAM* inativos/passíveis de *eviction* → *Pinned Host RAM*.
* `h2d_stream` (*Prefetch stream*): Copia blocos previstos/escalonados da *Host RAM* → *VRAM*.

#### Regras Exatas de Sincronização (`cudaEvent_t`)

Nunca use `cudaDeviceSynchronize()` ou `cudaStreamSynchronize()` (os equivalentes C++ de `torch.cuda.synchronize()`) no *hot path* — isso trava o escalonador Python/C++ no *host* e drena o *pipeline* da GPU. Em vez disso, imponha arestas de dependência granulares do lado da GPU usando **`cudaEventRecord`** e **`cudaStreamWaitEvent`** (assim como `event.record(stream)` e `other_stream.wait_event(event)` no PyTorch):

1. **Segurança do *Spill* (*RAW Hazard* — Não Sobrescreva Antes da Cópia Terminar):**
   * Suponha que o bloco `B_phys` terminou de ser escrito em `compute_stream`. Registre `ev_compute_done` em `compute_stream`.
   * `d2h_stream` executa `cudaStreamWaitEvent(d2h_stream, ev_compute_done, 0)`, então lança `cudaMemcpyAsync(host_dst, vram_src, block_bytes, cudaMemcpyDeviceToHost, d2h_stream)` e depois registra `ev_spill_done`.
   * **Invariante Crucial:** O alocador de *VRAM* **não pode realocar `B_phys`** para outra requisição até que `cudaEventQuery(ev_spill_done) == cudaSuccess`! Caso contrário, um novo *prefill* sobrescreve `B_phys` no meio do *DMA*, corrompendo o bloco despejado.
2. **Prontidão do *Prefetch* (Não Leia Antes do Carregamento Terminar):**
   * `h2d_stream` lança `cudaMemcpyAsync(vram_dst, host_src, block_bytes, cudaMemcpyHostToDevice, h2d_stream)` e registra `ev_prefetch_done`.
   * Antes de lançar a atenção (seja para a requisição inteira ou **camada por camada**), `compute_stream` chama `cudaStreamWaitEvent(compute_stream, ev_prefetch_done, 0)`.

### 2.3 Granularidade da Transferência: *Layout* Contíguo vs. *Overhead* de *Scatter-Gather*

Um único bloco do *PagedAttention* para 1 camada (ex.: $B=16$ *tokens*, $H_{\text{kv}}=8$, $d_{\text{head}}=128$, *FP8*, *K*+*V*) tem:
$$16 \times 8 \times 128 \times 2 \times 1\text{ B} = 32\text{ KiB}$$
Emitir $80$ chamadas separadas de `cudaMemcpyAsync` de $32\text{ KiB}$ por bloco ao longo de $80$ camadas incorre em enorme ***overhead* de lançamento de *driver* CUDA + cabeçalho *PCIe TLP*** (~$5\text{–}10\ \mu\text{s}$ por chamada $\implies 400\text{–}800\ \mu\text{s}$ de *overhead* de CPU por bloco, alcançando $<10\%$ da largura de banda *PCIe*!).

*Engines* de *offload* em produção (ex.: **LMCache**, **Mooncake**, **vLLM CPU Offload / KVCache-Connector**) eliminam transferências minúsculas por meio de duas técnicas:
1. ***Batching* / `cudaMemcpyBatchAsync` / *Kernel* de Cópia *Scatter-Gather*:** Empacota múltiplos blocos paginados não contíguos na GPU em um ***staging buffer* contíguo** na *VRAM* via um *kernel* rápido de *gather* HBM-para-HBM na GPU ($3.35\text{ TB/s}$, leva microssegundos), e então executa **uma grande `cudaMemcpyAsync` de múltiplos *megabytes*** pelo *PCIe*!
2. **Agrupamento de Blocos *Layer-Major*:** Armazena um bloco lógico de $B$ *tokens* ao longo de todas as $L$ camadas contiguamente ao fazer *offloading* (ex.: $80 \times 32\text{ KiB} = 2.56\text{ MiB}$ por *chunk* de transferência), saturando *PCIe Gen5 x16* a $>90\%$ de eficiência.

---

## 3. *Tier 2* ↔ *Tier 3* e *Tier 1* ↔ *Tier 3*: Mecânica de Armazenamento *NVMe SSD*

Quando a *Pinned Host RAM* enche — ou ao persistir *KV caches* de sessões/*corpora* de longa duração por múltiplos dias entre reinicializações do servidor — blocos *KV* transbordam para ***NVMe SSDs***. Chamadas POSIX tradicionais com *buffer* `read()` / `write()` são catastroficamente lentas para *KV caches* de LLMs porque passam pelo ***Page Cache* do SO** (consumindo o dobro de RAM, disparando travas de *kernel* e causando paradas de `memcpy` na CPU). Em vez disso, *engines* de inferência usam três caminhos de E/S sem *page-cache*:

### 3.1 POSIX `O_DIRECT` + *Buffers* Alinhados
* Abrir o dispositivo de bloco ou arquivo *NVMe* com `O_DIRECT` contorna completamente o *OS Page Cache* do Linux, permitindo *DMA* diretamente entre o controlador *NVMe* e a memória em espaço de usuário.
* **Restrição de Alinhamento:** Ponteiro do *buffer*, deslocamento no arquivo e comprimento da transferência precisam estar alinhados ao tamanho físico de bloco do SSD (tipicamente $512\text{ B}$ ou $4\text{ KiB}$). Como blocos *KV* são potências de 2 ($32\text{ KiB}$–$4\text{ MiB}$), o alinhamento é naturalmente satisfeito.

### 3.2 Linux `io_uring` (E/S Assíncrona em *Ring-Buffer* Livre de *Syscalls*)
`pread`/`pwrite` padrão exigem 1 *syscall* bloqueante por *chunk*. O **`io_uring`** estabelece dois *ring buffers* sem travas compartilhados entre o espaço de usuário e o *kernel* Linux:
* ***Submission Queue* (*SQ*):** O *worker* de *offload* de *KV* empurra centenas de *SQEs* `IORING_OP_READ` / `IORING_OP_WRITE` (`O_DIRECT` + *buffers* fixos pré-travados com `IORING_REGISTER_BUFFERS`!) com uma única *syscall* `io_uring_enter()` — ou zero *syscalls* quando `IORING_SETUP_SQPOLL` está habilitado.
* ***Completion Queue* (*CQ*):** O *worker* consulta operações *DMA* *NVMe* concluídas de forma assíncrona.
* **Por que importa:** Um único núcleo de CPU conduzindo `io_uring` consegue saturar $4$–$8\times$ unidades *NVMe Gen5* ($>50\text{ GB/s}$) com $<15\%$ de utilização de CPU, mantendo os despejos *Tier 2* ↔ *Tier 3* completamente desacoplados do escalonador de inferência Python/C++.

### 3.3 NVIDIA *GPUDirect Storage* (*GDS* / `cuFile`) — *NVMe* ↔ *VRAM* Direto
Normalmente, mover um bloco *KV* do SSD *NVMe* para a *VRAM* da GPU exige **duas travessias pelo *PCIe*** através de um *bounce buffer* na CPU:
$$\text{NVMe} \xrightarrow{\text{DMA PCIe}} \text{Bounce Buffer na Host RAM} \xrightarrow{\text{DMA PCIe}} \text{VRAM da GPU}$$
O ***GPUDirect Storage* (*GDS*)** via `libcufile` (`cuFileRead` / `cuFileWrite` / `cuFileReadAsync`) configura o motor *DMA* do controlador *NVMe* para mirar **diretamente em endereços de memória *BAR1 P2P* da GPU**, eliminando a *Host DRAM* e o envolvimento da CPU:
$$\text{NVMe} \xrightarrow{\text{DMA PCIe P2P Direto (ou PCIe Switch)}} \text{VRAM da GPU}$$

* **Quando o *GDS* brilha:** Em sistemas DGX/HGX com *switches PCIe* ligando unidades *NVMe* diretamente às GPUs no mesmo *root complex*, o *GDS* reduz pela metade a pressão de largura de banda na memória do *host* e corta a latência de recarregamento em $30\text{–}50\%$.
* **Quando `io_uring` Estagiado no *Host* + *Pinned RAM* vence:** Se o bloco *KV* também for compartilhado entre múltiplas requisições na RAM do *Tier 2*, ou se a topologia da placa-mãe não tiver caminhos diretos por *switch PCIe P2P* (forçando o tráfego através do *CPU root complex* de qualquer jeito, onde *P2P* pode sofrer penalidades de *ACS*/*IOMMU*), estagiar através de um *cache* em *pinned RAM* de *Tier 2* via `io_uring` + `cudaMemcpyAsync` frequentemente empata ou vence o *GDS*, dando ainda uma camada gratuita de acertos no *Tier 2*!

---

## 4. Estratégias de *Prefetching* e Sobreposição: Escondendo a Taxa do *PCIe*

Para evitar que o usuário espere pela latência de recarregamento *PCIe*/*NVMe* durante a geração interativa, os *engines* empregam **dois níveis de *prefetching* preditivo**:

1. ***Prefetch* de Turno em Nível de Requisição (*Lookahead* na Fila / Despertar de Sessão):**
   Quando uma requisição HTTP chega (ou entra no *API gateway* / fila de espera do escalonador) com `session_id` ou *hashes* de prefixo correspondentes residindo na RAM do *Tier 2* / *NVMe* do *Tier 3*, o escalonador **enfileira imediatamente o *prefetch* *H2D*** em `h2d_stream` enquanto a requisição ainda está na *tokenization* / fila de espera atrás do *batch* atual! Quando a requisição entra no *batch* ativo $20$–$100\text{ ms}$ depois, seu prefixo *KV* já está residente na *VRAM*.
2. ***Prefetch* em *Pipeline* Camada por Camada (*Streaming* Intra-Passo):**
   Para contextos ultralongos ($128\text{K}$+) que não cabem inteiramente na *VRAM* de forma simultânea, a computação para a Camada $l$ leva $t_{\text{layer}}$ enquanto a cópia *H2D* carrega os blocos *KV* da Camada $l+1$ em um ***slot* de *staging* na *VRAM* com *double-buffering* (*ping-pong*)**:
   * Enquanto `compute_stream` executa a Atenção na Camada $l$ (*Buffer* A), `h2d_stream` transfere o *KV* da Camada $l+1$ para o *Buffer* B.
   * `compute_stream` aguarda `ev_layer_l_plus_1`, troca os *buffers* e prossegue sem travar!

---

## 5. Diagramas de Arquitetura e Execução

### 5.1 Arquitetura de *Offloading* em 3 Camadas

```mermaid
flowchart LR
    subgraph GPU["Tier 1: GPU HBM3 (3.35 - 8 TB/s, 80 - 192 GB)"]
        ActiveKV["Pool KV Paginado Ativo (VRAM)"]
        StagingGPU["Buffer Contíguo Gather/Scatter"]
        CE["Copy Engines (DMA H2D / D2H)"]
        SM["SM Compute Engine (compute_stream)"]
        ActiveKV <-->|"HBM BW"| StagingGPU
        StagingGPU <--> CE
        ActiveKV <--> SM
    end

    subgraph Host["Tier 2: Pinned Host DDR5 RAM (PCIe Gen4/5: 25 - 58 GB/s)"]
        PinnedPool["Pool KV Page-Locked no Host (cudaHostAlloc, NUMA-local)"]
        RingBuf["Buffers Fixos de E/S io_uring"]
        PinnedPool <--> RingBuf
    end

    subgraph Storage["Tier 3: Array Enterprise NVMe SSD (7 - 50 GB/s)"]
        NVMe["Namespace NVMe (O_DIRECT / cuFile)"]
    end

    CE <-->|"cudaMemcpyAsync (d2h_stream / h2d_stream + cudaEvent)"| PinnedPool
    RingBuf <-->|"Linux io_uring + O_DIRECT (Zero Page Cache)"| NVMe
    GPU <-->|"GPUDirect Storage (cuFileReadAsync DMA P2P)"| NVMe
```

### 5.2 Despejo e *Prefetch* Assíncronos *Dual-Stream* Sobrepondo o *Decode*

```mermaid
sequenceDiagram
    participant Sched as "Escalonador do Engine"
    participant Comp as "GPU compute_stream (Decode)"
    participant D2H as "GPU d2h_stream (Spill)"
    participant H2D as "GPU h2d_stream (Prefetch)"
    participant Host as "Pinned Host RAM / NVMe"

    Note over Sched,Host: Iteração t: Decode Ativo roda concorrentemente com Spill + Prefetch do Próximo Turno
    Sched->>Comp: Lança Passo de Decode t para Batch Ativo (B=64)
    Sched->>D2H: Faz spill de blocos da Sessão Ociosa X (VRAM -> Host)
    D2H->>Comp: cudaStreamWaitEvent(ev_X_last_write_done)
    D2H->>Host: cudaMemcpyAsync(D2H, blocos da Sessão X)
    D2H->>D2H: cudaEventRecord(ev_spill_X_done)

    Note over Sched,H2D: Novo Turno Chega para Sessão Y (residindo na Host RAM)
    Sched->>H2D: Inicia Prefetch para Sessão Y enquanto Passo t executa
    H2D->>Host: cudaMemcpyAsync(H2D, Sessão Y -> slots VRAM livres)
    H2D->>H2D: cudaEventRecord(ev_prefetch_Y_done)

    Comp-->>Sched: Passo t termina (~30ms) - ZERO travamento por Spill ou Prefetch!
    D2H-->>Sched: cudaEventQuery(ev_spill_X_done) == Success -> Marca blocos VRAM da Sessão X como Evictable/Livres

    Note over Sched,Comp: Iteração t+1: Sessão Y Entra no Batch Ativo
    Sched->>Comp: cudaStreamWaitEvent(comp, ev_prefetch_Y_done)
    Sched->>Comp: Lança Batch Misto (B=64 Decode + Delta Prefill da Sessão Y)
```

---

## Navegação

* [← Anterior: Quantização de *KV Cache*](./03-state-compression-kv-quantization.md)
* [Visão Geral do Estágio 5](./README.md)
* [Próximo: Políticas de Gerenciamento e *Eviction* →](./05-management-policies-eviction.md)
