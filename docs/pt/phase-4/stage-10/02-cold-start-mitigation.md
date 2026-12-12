# 02. Mitigação de *Cold Start*

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: *Autoscaling* Orientado a Métricas de Inferência](./01-inference-metric-driven-autoscaling.md) | **Tópico 02 de 05** | [Próximo: Orquestração *Spot* e Resiliência →](./03-spot-orchestration-and-resilience.md)

---

Quando o tráfego dispara, um *autoscaler* cria novos contêineres de servidores de IA, mas esses servidores não conseguem atender requisições de usuários até que seu ambiente de software, arquivos de modelo de vários gigabytes e otimizações de GPU terminem de carregar. Esse atraso de inicialização — chamado de ***cold start*** — pode levar de 3 a 8 minutos por padrão, o que é lento demais para aplicações em tempo real; este capítulo explica como comprimir *cold starts* para 10–25 segundos.

## Conceitos e Terminologia Fundamentais

Cada termo técnico, mecanismo de hardware e ferramenta de software referenciado neste documento é definido abaixo em ordem de dependência:

### A. *Cold Start*, Hardware e Fundamentos do *Runtime* de GPU
* ***Cold Start* / *Time-to-Ready*:** O tempo total decorrido desde a solicitação de um novo *pod* de inferência até ele passar em sua verificação `/health/ready` e poder servir seu primeiro *token*.
* ***BF16* (*Brain Float 16*):** Um formato numérico de ponto flutuante de 16 bits (2 bytes) amplamente usado para pesos de *LLMs* porque preserva uma ampla faixa numérica. Um modelo de 70B parâmetros em *BF16* ocupa ~140 GB.
* ***VM* (*Virtual Machine*), *BIOS* e *PCIe BAR1*:** Uma instância de servidor em nuvem (*VM*), seu *firmware* de inicialização de baixo nível (*BIOS*) e ***PCIe BAR1* (*Base Address Register 1*)** — a janela de endereços mapeada em memória através da qual a CPU e outros dispositivos *PCIe* conseguem endereçar a *VRAM* da GPU.
* ***NVMe* (*Non-Volatile Memory Express*) e *RAID-0* (`mdadm`):** Armazenamento SSD de alta velocidade conectado diretamente via *PCIe*. ***RAID-0*** (configurado via `mdadm` do Linux) distribui (*stripes*) dados entre múltiplas unidades *NVMe* em paralelo para que suas velocidades de leitura se somem (ex.: 8 unidades entregando >40 GB/s).
* ***NIC* (*Network Interface Card*):** O adaptador de rede de hardware que conecta um servidor à rede (tipicamente 100–400 Gbps em nós de GPU).
* ***DaemonSet* e `nvidia-device-plugin`:** Um *DaemonSet* do Kubernetes executa automaticamente uma cópia de um *pod* em cada nó do *cluster*. O *DaemonSet* **`nvidia-device-plugin`** descobre GPUs físicas e as registra junto ao `kubelet` como recursos alocáveis `nvidia.com/gpu`.
* ***CUDA Runtime* (`cuInit()`, `cudaMalloc`, `cudaMemcpyAsync`), *cuDNN* e *NCCL*:** Bibliotecas NVIDIA de baixo nível: `cuInit()` inicializa o *driver* da GPU, `cudaMalloc` aloca *VRAM* da GPU, `cudaMemcpyAsync` copia dados assincronamente, ***cuDNN*** acelera primitivas de redes neurais e ***NCCL*** coordena a comunicação multi-GPU (ex.: *handshakes* de *all-gather* sobre *NVLink*) para particionamento (*sharding*) em ***Tensor Parallel* (*TP*)** entre GPUs.

### B. Imagens de Contêiner, *Lazy Pulling* e Sistemas de Arquivos Linux
* **Imagem de Contêiner *OCI* (`.tar.gz`), `containerd`, `runc` e `execve()`:** Imagens padrão de contêiner (*OCI*) empacotam arquivos como ***tarballs* comprimidos com *gzip* (`.tar.gz`)**. `containerd` baixa e desempacota as imagens, `runc` inicia o contêiner e `execve()` é a chamada de sistema Linux que inicia o processo Python.
* ***Gzip* / *Zlib* / Janela Deslizante *LZ77* e Requisições *HTTP `Range`*:** A compressão padrão `gzip`/`zlib` usa um **dicionário deslizante *LZ77*** contínuo do byte 0 até o fim, forçando descompressão sequencial desde o início antes de ler qualquer byte posterior. **Requisições *HTTP `Range`*** permitem baixar fatias específicas de bytes de um arquivo remoto sem baixar o arquivo inteiro.
* ***Digest SHA-256* e *Cosign* / *Notary*:** Um *hash* criptográfico (*SHA-256*) que identifica unicamente uma camada de contêiner, usado por ferramentas de assinatura (*Cosign*, *Notary*) para verificar a autenticidade da imagem.
* **`dlopen()`, `site-packages`, *syscalls* `stat` e *IOPS*:** `dlopen()` carrega bibliotecas compartilhadas C/CUDA compiladas (arquivos `.so` como `libtorch_cuda.so`) no Python; `site-packages` armazena bibliotecas Python; *syscalls* `stat` inspecionam metadados de arquivos; ***IOPS*** mede Operações de Entrada/Saída por Segundo em disco.
* ***FUSE*, `overlayfs`, *VFS* e *Page Fault*:** *VFS* é a camada de Sistema de Arquivos Virtual (*Virtual File System*) do *kernel* Linux. ***FUSE* (*Filesystem in Userspace*)** roteia leituras de arquivos (`/dev/fuse`) para um *daemon* em espaço de usuário em vez de código do *kernel*. **`overlayfs`** empilha camadas somente-leitura da imagem sob uma camada gravável do contêiner. Uma ***page fault*** ocorre quando um programa acessa uma página de memória/arquivo ainda não carregada na RAM, acionando o SO para buscá-la.
* ***eStargz* (`stargz-snapshotter`, `stargzify`, `ctr-remote image optimize`):** *Extended Seekable Tar.gz* — reconstrói camadas de contêiner para que cada arquivo/bloco de 4 MB seja um *stream* *gzip* independente com um **índice JSON *TOC* (*Table of Contents*)** ao final, permitindo *pulls* preguiçosos (*lazy*) via *HTTP `Range`* através de *FUSE* (ao custo de alterar o *digest* *SHA-256* da camada).
* ***AWS SOCI* (`soci-snapshotter`, *OCI Referrers*, `inflate()`):** *Seekable OCI* — cria um **Índice *SOCI*** externo (armazenado como um artefato *OCI Referrers*) registrando ***checkpoints zlib*** a cada 1–4 MB para que `inflate()` possa retomar a descompressão no meio do *stream* sem modificar o `.tar.gz` original nem quebrar assinaturas *SHA-256*.
* ***Nydus* (*RAFS v6*), *OverlayBD*, *EROFS*, `fscache` / `cachefilesd` e *SquashFS* (`.sqsh`):** Formatos avançados de imagem (*Nydus*, *OverlayBD*) e sistemas de arquivos somente-leitura do *kernel* Linux (*EROFS*, *SquashFS*). Pareados com *caching* do *kernel* (`fscache`/`cachefilesd`), *EROFS* e *SquashFS* servem blocos de imagem na velocidade nativa do *kernel* com **zero trocas de contexto para espaço de usuário *FUSE***.

### C. Memória do *Host*, *Streaming* de Pesos do Modelo e *GPUDirect Storage*
* **`.safetensors`, `torch.load`, `pickle` e `mmap`:** `.safetensors` é um formato de arquivo de tensores rápido e seguro com um cabeçalho JSON mapeando deslocamentos (*offsets*) de bytes dos tensores; `torch.load` depende da serialização `pickle` mais lenta do Python; `mmap` mapeia um arquivo em disco diretamente no espaço de endereçamento virtual de um processo.
* **Sistema de Arquivos *POSIX*, *BIO Buffer*, *OS Page Cache*, `kswapd` e *cgroup OOM-Kill*:** A E/S padrão de arquivos Linux copia dados através de *buffers* de bloco do *kernel* (*BIO*) e do ***OS Page Cache*** (RAM usada pelo Linux para fazer *cache* de arquivos em disco). Se um modelo de 140 GB enche a RAM do *host*, o *daemon* **`kswapd`** do *kernel* sofre *thrashing* recuperando páginas, ou o ***cgroup OOM-Kill*** do Linux encerra o *pod* porque `ContainerMemoryUsage` inclui o *page cache*.
* **Armazenamento Efêmero (*Ephemeral Storage*), `hostPath` e *LRU Cache*:** *Ephemeral storage* é espaço temporário em disco local apagado quando um *pod* morre. Um volume **`hostPath`** monta um diretório persistente do nó (como um *cache NVMe* local gerenciado por uma política de despejo ***LRU* — *Least Recently Used***) diretamente dentro do *pod*.
* **Memória *Pinned* do *Host* (`cudaHostAlloc`), *DMA*, *H2D* e `O_DIRECT`:** *Pinned memory* é RAM de CPU travada em página (*page-locked*) que o SO não pode mover para *swap* em disco, necessária para ***DMA* (*Direct Memory Access*)** — transferências de hardware da RAM/dispositivos direto para a *VRAM* da GPU (***H2D***, *Host-to-Device*) sem cópia pela CPU. **`O_DIRECT`** é uma *flag* de abertura de arquivo que contorna completamente o *OS Page Cache*.
* ***GPUDirect Storage* (*GDS* / `cuFile`, `nvidia-fs`, `libcufile`):** Um caminho direto de *DMA* do armazenamento *NVMe* para a *VRAM* da GPU contornando a CPU e a RAM do *host*, habilitado pelo *driver* de *kernel* `nvidia-fs` e por `cuFileRead()` / `cuFileBufRegister()`. Também funciona sobre ***NVMe-oF/RDMA*** (*NVMe over Fabrics*).
  * ***PRP/SGL* e *TLP*:** Listas de memória *scatter-gather* *NVMe* (*PRP/SGL*) e ***Transaction Layer Packets* (*TLPs*)** do *PCIe* transportando dados pelo barramento.
  * ***PCIe Switch*, *Root Complex*, *ACS* e *IOMMU* (`iommu=pt`):** Um ***PCIe switch*** conecta GPUs e unidades *NVMe* localmente na placa-mãe; o ***Root Complex*** é a ponte *PCIe* da CPU. ***ACS* (*Access Control Services*)** força o tráfego ponto a ponto a passar pelo *Root Complex*; desabilitar *ACS* e configurar a ***IOMMU*** (*I/O Memory Management Unit*) em *passthrough* (`iommu=pt`) mantém o *DMA* *NVMe*-para-GPU na velocidade total do *switch* local.
* ***Object Storage* (*S3* / *GCS* / *MinIO*), *AWS CRT*, *Run:ai Model Streamer* e *CoreWeave Tensorizer*:** Armazenamentos de objetos na nuvem (*S3*/*GCS*/*MinIO*). ***Run:ai Model Streamer*** usa *workers* C++ *multithreaded* do *AWS CRT* para transmitir faixas de bytes do *S3* para um pequeno *ring buffer* fixo em memória *pinned* e direto para a *VRAM* da GPU. ***CoreWeave Tensorizer*** converte pesos para um formato binário alinhado **`.tensors`** que transmite diretamente para *buffers* da GPU (opcionalmente comprimido com *LZ4*/*Zstd* e descomprimido na GPU via **`nvCOMP`**).

### D. *Caching* de *Warmup* e *Pools* em Espera
* **Compilação *JIT*, *Triton*, `torch.compile` / `torch_inductor`, *PTX*, `sm_90` e `.engine` do *TensorRT-LLM*:** Compiladores ***JIT* (*Just-In-Time*)** (`Triton`, `torch.compile`/`torch_inductor`) traduzem código Python/de grafo para *assembly* de GPU NVIDIA ***PTX*** para uma arquitetura alvo de GPU (ex.: `sm_90` para H100) na primeira execução. Arquivos **`.engine` do *TensorRT-LLM*** são compilados antecipadamente (*ahead-of-time*). Limitar **`--cuda-graph-sizes`** restringe quantos *CUDA graphs* de tamanhos de *batch* são capturados na inicialização.
* ***Balloon* / *Pause Pods* (`PriorityClass`, `/pause`):** *Pods* fictícios de prioridade ultrabaixa que mantêm uma GPU ociosa (`0%` de computação) em um nó aquecido com pesos em *cache*; quando um *pod* de inferência real de alta prioridade chega, o `kube-scheduler` despeja o *pod balloon* em <1 segundo.
* **`cuda-checkpoint`, *CRIU* e `sleep(level=1/2)` do *vLLM*:** Ferramentas que fazem *snapshot* ou suspendem um processo ativo de inferência em GPU — descarregando o estado *CUDA*/pesos para a RAM do *host* ou liberando *VRAM* — e o restauram em 2–4 segundos sem reinicializar Python ou *CUDA*.

---

## 1. Decompondo a Linha do Tempo de *Cold Start* de um *Pod* de *LLM*

Uma política de *autoscaling* com malha de reação de 10 segundos é funcionalmente inútil se uma réplica de GPU recém-escalonada exige 5 minutos para servir seu primeiro *token*. Ao contrário de binários *stateless* em Go/Rust (contêiner de 50 MB, inicialização < 500 ms), um *pod* de inferência de *LLM* carrega dois artefatos massivos — uma **imagem de contêiner CUDA/PyTorch de 10–25 GB** e **15–400 GB de pesos de modelo** — além de compilação *runtime* com estado na GPU.

Para um modelo **Llama-3.1-70B-Instruct (BF16, ~140 GB de pesos)** não otimizado executando em um nó 2× H100 PCIe/SXM, a decomposição sequencial do *cold start* é a seguinte:

| Fase | Operações Executadas | Latência Não Otimizada | Gargalo Principal |
| :--- | :--- | :--- | :--- |
| **1. Provisionamento de Nó** | *Boot* via API de VM em nuvem, enumeração *PCIe* de GPUs, *boot* Linux, registro de `nvidia-device-plugin` e `kubelet` | **45 – 120 s** | Plano de controle da nuvem, mapeamento *BIOS*/*PCIe BAR*, inicialização de *DaemonSet* |
| **2. *Pull* da Imagem de Contêiner** | Baixar camadas *OCI* `.tar.gz` de 15–20 GB (`cuda`, `cudnn`, `nccl`, `torch`, `vllm`) + descompressão *gzip single-threaded* e *untar* em disco | **40 – 120 s** | Formato *gzip* sequencial força download completo antes de `execve()`; *IOPS* de disco |
| **3. Inicialização Python / *CUDA*** | Início do interpretador Python, `dlopen()` de `libtorch_cuda.so` / `libcudnn.so` (milhares de símbolos), `cuInit()`, *bootstrap* de anel *NCCL*/*NVLink* | **5 – 15 s** | *Syscalls* de metadados/`stat` em `site-packages`, *handshake* *all-gather* do *NCCL* |
| **4. Download dos Pesos do Modelo** | Download de 140 GB de arquivos `.safetensors` do *S3* / *Hugging Face Hub* para armazenamento efêmero / *page cache* do *pod* | **70 – 140 s** | *Streams* HTTP únicos/de baixa concorrência, *throttling* de *NAT gateway* / *S3*, amplificação de escrita em disco |
| **5. Carga CPU-para-GPU** | Abertura de `safetensors` -> leitura via *page cache* do SO -> fatiamento de *shards* de tensores em RAM da CPU -> cópia para memória *pinned* -> *DMA* *PCIe* *H2D* (`cudaMemcpy`) | **15 – 45 s** | *Thrashing* de *page cache* (140 GB de pesos podem dar *OOM* em um *host* de 128 GB!), cópias redundantes de memória, contenção *PCIe H2D* |
| **6. *Warmup* e Captura de *Graph*** | Alocação do bloco *KV* do *PagedAttention*, compilação *JIT* de *kernels* *Triton* / `torch.compile`, captura de *CUDA Graphs* para tamanhos de *batch* `[1..512]` | **15 – 45 s** | Latência de CPU do compilador *JIT* + verificação síncrona de *replay* de *CUDA Graph* |
| ***Cold Start* Total** | ***Time-to-Ready* Ponta a Ponta** | **190 – 485 s (3,2 – 8,1 min)** | **E/S puramente sequencial + cópias redundantes** |

Para tornar o *autoscaling* via *KEDA* e a recuperação *Spot* viáveis sob *SLOs* em tempo real, o *cold start* deve ser comprimido de **~300 segundos para 10–25 segundos** atacando cada estágio concorrentemente.

---

## 2. Imagens de Contêiner Otimizadas: *Lazy Pulling* e Sistemas de Arquivos Somente-Leitura

Em um *notebook* PyTorch típico, `import torch` e `AutoModelForCausalLM.from_pretrained(...)` parecem simples chamadas de função, mas dentro de um nó GPU recém-provisionado no Kubernetes, cada camada do contêiner e cada gigabyte de pesos do modelo precisa atravessar fisicamente a rede, o disco e o barramento *PCIe* antes que o primeiro *token* possa ser servido.

### 2.1 Por que Imagens *OCI* `.tar.gz` Padrão Travam a Inicialização de Contêineres

Imagens de contêiner *OCI* padrão armazenam camadas do sistema de arquivos como ***tarballs* comprimidos com *gzip* (`.tar.gz`)**. Como o `gzip` padrão usa uma janela deslizante contínua de compressão *LZ77* ao longo de todo o *stream*, **o acesso aleatório é impossível**: para ler o deslocamento de byte `5,000,000,000` (ex.: `vllm/_C.abi3.so`), o `containerd` precisa baixar e descomprimir sequencialmente cada byte anterior desde o deslocamento `0`.

Contudo, o *profiling* empírico de um contêiner típico de 16 GB do *vLLM* (`nvidia/cuda:12.4-devel` + PyTorch + vLLM) mostra que **apenas ~1,5 a 2,5 GB (~10–15%) dos arquivos são efetivamente lidos durante a inicialização e o *serving* do contêiner** (o restante são cabeçalhos estáticos, bibliotecas estáticas `.a`, exemplos *CUDA* não utilizados, documentação e arquivos de localização). Baixar e desempacotar 16 GB para usar 2 GB desperdiça 85% do tempo de rede e disco.

### 2.2 *eStargz* (*Extended Seekable Tar.gz*)

O ***eStargz*** (usado pelo `stargz-snapshotter` do `containerd`) reestrutura o *tarball* da camada no momento do *build*:
1. Cada arquivo (ou bloco dentro de arquivos grandes, tipicamente **blocos de 4 MB**) é comprimido como um ***stream gzip* independente** concatenado em sequência (o que permanece 100% compatível com `gunzip` padrão e *runtimes OCI* legados!).
2. Um **índice JSON *TOC* (*Table of Contents*)** é anexado como entrada final, mapeando cada caminho de arquivo e deslocamento de bloco para sua faixa exata de bytes no *blob* comprimido.
3. Na inicialização do *pod*, `stargz-snapshotter` baixa *apenas* o pequeno rodapé *TOC* via uma requisição *HTTP `Range`*, monta a camada via *FUSE* (`overlayfs` sobre *FUSE*) e invoca imediatamente `runc` / `execve()`.
4. Sempre que `import torch` do Python emite `open()`/`read()` em um arquivo `.so`, o *FUSE* intercepta a *page fault*, busca aquele bloco exato de 4 MB via *HTTP `Range`*, descomprime-o em memória e opcionalmente executa *prefetching* em segundo plano usando rastros de acesso gravados da carga de trabalho (`ctr-remote image optimize`).

***Trade-off*:** O *eStargz* exige reconstruir/reconverter imagens (`stargzify`), o que altera os *digests SHA-256* das camadas *OCI* e quebra cadeias de assinatura a menos que sejam assinadas novamente.

### 2.3 *AWS SOCI* (*Seekable OCI*)

O ***SOCI*** resolve o problema de mutação de *digest* do *eStargz* **desacoplando o índice de busca da imagem do contêiner**:
1. A imagem `.tar.gz` original permanece completamente intocada (preservando os *digests SHA-256* originais e as assinaturas *Cosign*/*Notary*).
2. Um construtor fora de banda (`soci create`) varre a camada `.tar.gz` e emite um **Índice *SOCI* (artefato *OCI Referrers*)** contendo ***checkpoints zlib*** em intervalos fixos de extensão (ex.: a cada 1–4 MB). Cada *checkpoint* armazena o estado exato de 32 KB do dicionário deslizante *LZ77* necessário para retomar `inflate()` no meio do *stream* sem ler a partir do byte 0.
3. O `soci-snapshotter` baixa o minúsculo índice *SOCI* (~alguns MB), monta a camada remota via *FUSE* e decodifica apenas as extensões tocadas por `python3 -m vllm.entrypoints.openai.api_server`.
* **Impacto Medido:** O tempo de inicialização de contêiner para uma imagem PyTorch/*vLLM* de 15 GB cai de **60–110 s** para **4–9 s**.

### 2.4 *SquashFS*, *EROFS* e *Nydus* (Eliminando o *Overhead* de *FUSE*)

O *lazy pulling* baseado em *FUSE* introduz uma troca de contexto para espaço de usuário (`kernel VFS -> /dev/fuse -> daemon userspace -> kernel`) em leituras de página de 4 KB fora de *cache*. Para `dlopen()` carregando centenas de arquivos `.so`, isso adiciona *jitter* sutil de CPU:
* ***Nydus* (*RAFS v6*) / *OverlayBD*:** Armazena *blobs* de imagem em blocos fragmentados endereçados por conteúdo (suportando deduplicação entre imagens entre versões de `libtorch`) e monta via ***Linux Kernel EROFS*** (*Enhanced Read-Only File System*) sobre `fscache` / `cachefilesd` (Linux 5.19+). Uma vez que um bloco entra em página, as leituras executam na **velocidade nativa do *page cache* do *kernel* com zero trocas de contexto *FUSE***.
* ***Overlays SquashFS* no *Boot* do Nó:** Pré-empacotar o ambiente de *runtime* em um único arquivo `.sqsh` mantido em *cache* no *NVMe* local e montado em *loop* (`mount -t squashfs`) reduz a extração do *runtime* para **< 100 ms** com zero dependência de rede.

---

## 3. Contornando o *Page Cache* do *Host*: *Streaming* Paralelo Direto para a *VRAM*

Otimizar a imagem do contêiner ainda deixa o elefante na sala: **carregar 70–140 GB de pesos do modelo**.

### 3.1 O Gargalo Tradicional de 4 Cópias no *Page Cache* do *Host*

Quando um *pod* executa `huggingface-cli download` ou `safetensors.safe_open()` sobre um sistema de arquivos *POSIX* padrão:
1. **Cópia 1 (Rede/Disco -> *Socket* do *Kernel*/*BIO Buffer*):** Bytes chegam da *NIC* ou do *NVMe* para o espaço do *kernel*.
2. **Cópia 2 (*Kernel* -> Espaço de Usuário -> *Page Cache* do *Kernel*):** `python` grava pesos em disco (`/tmp` ou *EBS*), duplicando-os no ***OS Page Cache*** do Linux. Em um nó com 128 GB de RAM no *host* carregando um modelo de 140 GB, o *page cache* preenche 100% da RAM do *host*, acionando recuperação agressiva de páginas pelo `kswapd` ou até ***cgroup OOM-Kills*** (`ContainerMemoryUsage` contabiliza o *page cache* cobrado do *cgroup* do *pod*, mesmo que seu processo Python em si mantenha apenas uma pequena referência!).
3. **Cópia 3 (*Page Cache* -> *Staging Buffer Pinned*):** O `safetensors` do PyTorch lê tensores para a memória da CPU, fatia *shards* de *Tensor Parallel* (*TP*) e copia para memória *pinned* do *host* *CUDA* (`cudaHostAlloc`).
4. **Cópia 4 (RAM *Pinned* do *Host* -> *HBM* da GPU):** O motor *DMA* do *PCIe* executa `cudaMemcpyAsync` para a *VRAM* da GPU.

Esse *pipeline* sequencial e poluidor da RAM do *host* limita a velocidade efetiva de carga a **0,5–2,0 GB/s** mesmo em nós equipados com *NICs* de 100–400 Gbps e arranjos *NVMe* Gen4/Gen5.

### 3.2 *NVIDIA GPUDirect Storage* (*GDS* / `cuFile`)

O ***GPUDirect Storage* (*GDS*)** estabelece um caminho direto de *DMA* entre o **armazenamento *NVMe* (*SSDs PCIe* locais ou armazenamento *NVMe-oF*/*RDMA*)** e a ***VRAM* da GPU**, contornando completamente a CPU e o *page cache* da *DRAM* do *host*.

**Mecânica de Hardware e *Kernel*:**
* Exige o módulo de *kernel* Linux `nvidia-fs` e `libcufile` (`cuFileRead()`).
* A alocação alvo na GPU (`cudaMalloc`) é registrada via `cuFileBufRegister()`, travando suas páginas físicas e expondo-as através da **abertura *BAR1* *PCIe*** da GPU (ou endereços *DMA* ponto a ponto).
* Quando `cuFileRead()` é chamado em um arquivo aberto com `O_DIRECT` (exigindo deslocamentos de arquivo e tamanhos de transferência alinhados a 4 KB):
  1. O *driver NVMe* programa a **lista *scatter-gather PRP/SGL*** do controlador *NVMe* diretamente com os endereços físicos de barramento *BAR1* da GPU.
  2. A unidade *NVMe* empurra *TLPs* (*Transaction Layer Packets*) diretamente através do *PCIe switch* (P2P) ou *PCIe Root Complex* da CPU direto para a *HBM* da GPU.
  3. **Zero *DRAM* do *host* é consumida**, e a utilização de CPU durante uma carga de 30 GB/s fica abaixo de 5%.
* **Ressalva de Topologia (*ACS* e *Root Complex*):** Se a unidade *NVMe* e a GPU estiverem sob o **mesmo *PCIe switch*** (comum em placas-base HGX 8× H100 com *switches PCIe*) e o ***ACS* (*Access Control Services*)** estiver desabilitado (`setpci` ou configuração de *BIOS*), o tráfego permanece estritamente no *switch PCIe* local na **velocidade P2P Gen5 total (~50–64 GB/s por link x16)**. Se forçado a passar pelo *Root Complex* da CPU com *IOMMU* estrita habilitada, o *throughput* pode degradar em 30–50% (`iommu=pt` é recomendado).

### 3.3 *Run:ai Model Streamer* e *CoreWeave Tensorizer*

Quando os pesos residem em ***Object Storage* (*S3* / *GCS* / *MinIO*)** em vez de *NVMe* local, o *GDS* não consegue falar HTTP/TLS diretamente com o *S3*. O ***Run:ai Model Streamer*** e o ***Tensorizer*** resolvem isso transmitindo diretamente do *S3* para a *VRAM* da GPU com zero escritas em disco:

#### *Run:ai Model Streamer*
* Escrito em C++ de alto desempenho com *workers* *multithreaded* *AWS CRT* / *S3 Range-GET* (ex.: 16–64 conexões HTTP paralelas por nó).
* Aloca um **anel de tamanho fixo de *buffers pinned* de *host CUDA*** (ex.: 2 GB no total — nunca 140 GB!) ou *buffers* de salto *GDS*.
* Conforme faixas de bytes do *S3* para arquivos `.safetensors` chegam fora de ordem nos *slots* do anel *pinned*, *threads worker* analisam o cabeçalho JSON do *safetensors* uma vez, extraem as fatias exatas de tensores particionados em *TP* em tempo real e enfileiram `cudaMemcpyAsync` em um *stream* de cópia *CUDA* dedicado e não bloqueante enquanto liberam simultaneamente o *slot* do anel para o próximo bloco do *S3*.
* **Resultado:** Saturação completa de uma *NIC* de nuvem de 100–200 Gbps (**10–22 GB/s sustentados**) com **zero uso de disco local** e **< 2 GB de pegada na RAM do *host***.

#### *CoreWeave Tensorizer*
* Pré-converte *checkpoints* `.safetensors`/PyTorch do Hugging Face *offline* em um **formato binário plano customizado `.tensors`** alinhado às fronteiras de página de memória da GPU, armazenando metadados dos tensores (`dtype`, `shape`, deslocamento de byte) em um cabeçalho minúsculo e compacto.
* **Vantagem-Chave:** Sem `pickle` em Python, sem *overhead* de *parsing* JSON por tensor, e suporta **desserialização direta por *stream* de bytes em *buffers* pré-alocados `torch.empty(..., device='cuda')`** (ou blocos comprimidos *LZ4*/*Zstd* descomprimidos diretamente na GPU via `nvCOMP`).
* ***Throughput*:** Satura **25+ GB/s** a partir de *endpoints S3*/*NVMe* de alto *throughput* — carregando um modelo de 70 GB *FP8* em **~3 segundos**.

| Mecanismo de Carga | Escrita em Disco Exigida? | Impacto no *Page Cache* do *Host* | *Throughput* Máximo Realista (100GbE / *NVMe* Gen4) | Tempo de Carga de Modelo 70 GB |
| :--- | :--- | :--- | :--- | :--- |
| **Download HF Ingênuo + `torch.load`** | Sim (70+ GB) | Severo (70–140 GB RAM) | ~0,8 – 1,5 GB/s | **45 – 90 s** |
| **`mmap` Local de `safetensors`** | Sim (pré-baixado) | Alto (páginas com *fault* ficam na RAM) | ~3 – 6 GB/s (limitado por *H2D*) | **12 – 23 s** |
| ***Run:ai Model Streamer* (*S3* -> GPU)** | **Não** | **Zero** (~2 GB anel *pinned* fixo) | **10 – 20 GB/s** (limitado pela *NIC*) | **3,5 – 7 s** |
| ***Tensorizer* (*NVMe*/HTTP -> GPU)** | Opcional | **Zero** (*stream* direto em *buffer*) | **12 – 25 GB/s** | **2,8 – 6 s** |
| ***GPUDirect Storage* (`cuFile` + *RAID-0 NVMe*)** | Pré-em *cache* no *NVMe* | **Zero** (*DMA* contorna CPU/RAM) | **25 – 50 GB/s** | **1,5 – 3 s** |

---

## 4. *Caches* Locais em *DaemonSet NVMe*, *Caching* de *JIT* e *Pools* em Espera

### 4.1 *Cache* Efêmero Local em *DaemonSet NVMe*

Instâncias de GPU topo de linha vêm acompanhadas de discos *scratch NVMe* locais massivos (ex.: AWS `p5.48xlarge` traz **8 × 3,84 TB SSDs *NVMe***; em *RAID-0* via `mdadm`, isso entrega **30+ TB a > 40 GB/s de *throughput* de leitura**). Puxar 140 GB do *S3* toda vez que um *pod* reinicia ou escala para fora desperdiça custos de *GET* no *S3*, largura de banda entre *AZs*/*NAT* e 10+ segundos por inicialização.

**Arquitetura:**
1. Implante um ***DaemonSet* de *Cache* no Nível de Nó** privilegiado (`model-cache-sync`) em cada nó de GPU.
2. No *boot* do nó, o *DaemonSet* formata/monta o arranjo *RAID-0 NVMe* local em `/mnt/nvme-models` e mantém um ***cache* endereçado por conteúdo *LRU*** (`sha256` ou `model_id@revision`).
3. *Pods* de inferência montam `/mnt/nvme-models` via `hostPath` (`readOnly: true`).
4. Quando o *KEDA* escalona um novo *pod* em um nó existente (ou um nó aquecido), os pesos já residem no *NVMe* local e são transmitidos para a *VRAM* via `cuFile`/*GDS* ou `O_DIRECT` em **1,5–4 segundos**. Se ocorrer um *cache miss*, o *pod* transmite do *S3* via *Run:ai Model Streamer* enquanto opcionalmente grava em segundo plano (*write-through* assíncrono) no *NVMe* para futuros *pods*.

### 4.2 Eliminando Travamentos de *Warmup* e *JIT* (*CUDA Graphs* + *Cache* *Triton*)

Mesmo depois de os pesos chegarem à *VRAM*, o *warmup* não cacheado da *engine* pode adicionar **15–45 segundos**:
* **Persistência de *Cache* *Triton* / `torch.compile`:** Monte ou embuta `~/.triton/cache` e `/root/.cache/torch_inductor` (indexados por arquitetura de GPU, ex.: `sm_90` para H100, e versão de *CUDA*/*Triton*) dentro da imagem de contêiner ou *cache NVMe*. Elimina 10–30 s de compilação *PTX* na primeira inferência.
* ***Caching* de Planos do *TensorRT-LLM*:** Arquivos `.engine` compilados antecipadamente incluem *kernels* fundidos ajustados para a topologia exata de *TP*/*PP* e *SKU* de GPU — pulando o *JIT* inteiramente.
* **Limitando a Captura de *CUDA Graphs*:** Por padrão, o *vLLM* captura *CUDA graphs* para ~35–50 tamanhos discretos de *batch* (`[1, 2, 4, 8, 16, ..., 512]`), consumindo 10–20 s e ~1–2 GB de *VRAM*. Restringir `--cuda-graph-sizes` (ou `compilation_config.cudagraph_capture_sizes`) a incrementos operacionais (ex.: `[1, 2, 4, 8, 16, 32, 64, 128]`) reduz o tempo de captura em >60% com *overhead* de *padding* desprezível.

### 4.3 *Pools* em Espera Pré-Aquecidos (*Balloon Pods* e *Checkpointing* de Memória)

Quando até 25 segundos de provisionamento de nó são lentos demais (ex.: *SLOs* estritos de 500 ms *P99 TTFT* sob rajadas súbitas de 10×):

1. ***Balloon* / *Pause Pods* no Kubernetes (Preempção por `PriorityClass`):**
   * Execute *pods* fictícios de prioridade ultrabaixa (`priorityClassName: gpu-standby-balloon`, prioridade `-10`) segurando `nvidia.com/gpu: 1` (executando `/pause`, consumindo 0% de computação da GPU) junto ao *DaemonSet NVMe* mantendo pesos do modelo em *cache* no disco.
   * Quando o tráfego dispara e o *KEDA* cria um *pod* de inferência de alta prioridade (`priority: 1000`), o `kube-scheduler` **despeja instantaneamente** o *pod balloon* (< 1 s) e vincula o *pod* de inferência a um **nó já inicializado, com *driver* pronto e *NVMe* aquecido**! Enquanto isso, o *Karpenter* provisiona assincronamente um nó substituto para o *pod balloon* despejado.
   * *Trade-off de custo:* Você paga pela capacidade de GPU em espera, então *pools balloon* são dimensionados estritamente para absorver **uma onda de *scale-out*** (ex.: 1–2 nós em espera) e não o tráfego de pico.

2. **Suspensão de Memória de GPU / *Checkpoint-Restore* (`cuda-checkpoint` + *CRIU*):**
   * *Engines* recentes (`sleep(level=1/2)` do *vLLM*) e o utilitário `cuda-checkpoint` da NVIDIA permitem suspender um *pod* de inferência totalmente inicializado — descarregando o estado do *driver CUDA* e os pesos da *VRAM* para a *DRAM* do *host* (Nível 1) ou descartando pesos enquanto mantêm Python/*CUDA*/*NCCL*/*CUDA-Graphs* vivos (Nível 2) — liberando a GPU para trabalhos em *batch*/treinamento e, depois, **restaurando o processo ativo na GPU em 2–4 segundos** sem reinicialização de Python/*CUDA*/*NCCL*.

---

## 5. Comparação de Otimização de *Cold Start* e Linha do Tempo de *Streaming*

### 5.1 *Cold Start* Sequencial Tradicional vs. *Cold Start* por *Streaming* Otimizado

```mermaid
flowchart LR
    subgraph TRAD["Cold Start Tradicional (190 - 485s)"]
        T1["1. Boot VM Nuvem + Driver (60s)"] --> T2["2. Pull e Untar Imagem 16GB (80s)"]
        T2 --> T3["3. Init Python + CUDA (10s)"]
        T3 --> T4["4. Download S3 140GB para Disco (90s)"]
        T4 --> T5["5. Page Cache -> Pinned -> GPU (30s)"]
        T5 --> T6["6. JIT + Captura CUDA Graph (30s)"]
    end

    subgraph OPT["Cold Start por Streaming Otimizado (12 - 22s)"]
        O1["0. Nó Balloon Pronto + NVMe Quente (0s)"] --> O2["1. Lazy Pull SOCI / EROFS (4s)"]
        O2 --> O3["2. Python + NCCL Pré-aquecido (5s)"]
        O3 --> O4["3. Stream GDS / Tensorizer para VRAM (3s)"]
        O4 --> O5["4. Triton Cacheado + CUDA Graphs Ajustados (4s)"]
    end
```

### 5.2 Sequência Paralela de *Streaming* de *Checkpoint* *S3* / *NVMe* -> *VRAM* da GPU

```mermaid
sequenceDiagram
    participant Kube as "Kubelet + SOCI"
    participant Pod as "Processo vLLM Engine"
    participant NVMe as "NVMe Local / Workers S3 Range"
    participant Ring as "Pinned Ring Buffer ou GDS"
    participant GPU as "GPU HBM (TP Rank 0 e 1)"

    Kube->>Pod: "Montar Camada SOCI via EROFS/FUSE + iniciar python (<4s)"
    Pod->>Pod: "cuInit() + Init NCCL + Reservar Bloco PagedAttention"
    Pod->>NVMe: "Abrir índice safetensors/tensors (analisar offsets de bytes TP shard)"

    par Busca Paralela de Chunks (32 Threads / O_DIRECT)
        NVMe->>Ring: "Buscar Chunk N (fatias de peso TP0/TP1, zero escrita em disco)"
        Ring->>GPU: "DMA cudaMemcpyAsync / cuFileRead direto na VRAM da GPU"
        NVMe->>Ring: "Buscar Chunk N+1 concorrentemente no próximo slot do anel"
    end

    Note over Pod,GPU: "E/S de Rede/NVMe sobrepõe 100% ao DMA PCIe H2D (15-40 GB/s)"
    Pod->>GPU: "Carregar PTX Triton cacheado + capturar CUDA Graphs ajustados (4s)"
    Pod-->>Kube: "HTTP /health/ready -> 200 OK (Startup Total do Pod ~12-18s)"
```

---

## 6. Principais Lições de Engenharia

* **Nunca construa imagens pesadas sem *lazy pulling*:** Converta contêineres de inferência com ***AWS SOCI*** (preservando *digest*) ou ***Nydus*/*EROFS*** para que o `kubelet` busque apenas os ~15% de arquivos necessários para iniciar Python e *CUDA*.
* **Nunca grave pesos de modelo no armazenamento efêmero do contêiner:** Gravar 140 GB através do *OS page cache* do Linux causa *OOMs* de *cgroup*, gargalos de *IOPS* em disco e latência dobrada. Use ***Run:ai Model Streamer*** ou ***Tensorizer*** a partir do *S3*, ou ***GPUDirect Storage* (`cuFile`)** a partir de *NVMe* local em *RAID-0*.
* **Faça *cache* tanto de pesos quanto de *kernels* compilados:** Combine um ***DaemonSet NVMe* no nível de nó** com ***caches* persistentes de *Triton*/*Inductor*** e `--cuda-graph-sizes` limitado.
* **Alinhe o tempo de *cold start* à tolerância do *SLO*:** Use ***Balloon Pods*** quando *scale-out* abaixo de 15s for obrigatório; confie em *streaming* otimizado (~15–25 s) para *pools* elásticos de rajada *Spot*.

---

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | **Tópico 02 de 05** | [Próximo: Orquestração *Spot* e Resiliência →](./03-spot-orchestration-and-resilience.md)
