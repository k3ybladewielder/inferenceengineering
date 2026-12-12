# 03 — *Internals* do Linux para E/S e Memória

[Anterior: 02 — Modelos de Execução de Hardware](./02-hardware-execution-models.md) | [Índice do Estágio 1](./README.md) | [Próximo: 04 — C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md)

---

Este documento explica como o sistema operacional Linux mapeia endereços de memória de programas para a RAM física, move arquivos grandes de modelos de unidades de estado sólido para a memória da GPU e gerencia *layouts* de servidores *multi-socket*. Cada termo de sistema operacional, hardware e serviço de IA usado abaixo é definido primeiro em linguagem clara.

## Conceitos e Terminologia Central

### 1. Fundamentos do Sistema Operacional e Memória Virtual
* ***User Space*, *Kernel Space* e *Syscalls*:** Programas como Python ou PyTorch rodam em *User Space* isolado, onde não podem tocar o hardware diretamente. O ***Kernel* do Linux** roda em *Kernel Space* privilegiado e gerencia RAM, armazenamento e dispositivos. Sempre que um programa precisa de memória ou E/S de disco, ele faz uma ***System Call* (*Syscall*)** — uma transferência controlada para o *kernel*.
* **Endereço Virtual (VA) vs. Endereço Físico (PA) e *Page Frames*:** Todo processo em execução enxerga seu próprio espaço de **Endereços Virtuais (VA)** privado e contíguo, mesmo que seus dados reais estejam espalhados por chips físicos de **RAM DDR5** em **Endereços Físicos (PAs)**. A memória é dividida em blocos de tamanho fixo chamados **páginas** (tamanho padrão: **4 KB**); os compartimentos físicos correspondentes na RAM são *physical page frames* (rastreados no *kernel* por `struct page`).
* ***Page Tables* (PGD, PUD, PMD, PTE, `CR3`) e *Page Table Walker* (PTW):** Para traduzir um VA de 48 bits (ou 57 bits) para um PA, o Linux mantém uma árvore de 4 níveis (ou 5 níveis) de tabelas de consulta na RAM: **PGD** (*Page Global Directory*, cujo endereço reside no registrador da CPU **`CR3`**) $\rightarrow$ **PUD** (*Page Upper Directory*) $\rightarrow$ **PMD** (*Page Middle Directory*) $\rightarrow$ **PTE** (*Page Table Entry*). Os 12 bits mais baixos do VA são o *Page Offset* (posição dentro da página de 4 KB). Cada PTE tem um *Present Bit* (`1` se na RAM, `0` se não). Quando uma tradução é necessária, o *Page Table Walker* (*PTW*) de hardware da CPU percorre essa árvore.
* **TLB (*Translation Lookaside Buffer*), *TLB Reach* e *TLB Thrashing*:** Percorrer 4 níveis de *page table* na DDR5 é lento, então cada *core* da CPU armazena em cache traduções recentes VA$\rightarrow$PA dentro de uma minúscula cache de hardware chamada **TLB** (**L1 dTLB** para consultas rápidas de dados junto à cache L1 **VIPT**, e uma **L2 STLB**, *Shared TLB*, maior). *TLB Reach* é a RAM total coberta por todas as entradas da TLB ($\text{entradas} \times \text{tamanho da página}$). Quando a memória ativa de um programa excede o *TLB Reach*, ele sofre *TLB thrashing* (caminhadas lentas constantes pelas *page tables*).
* ***Huge Pages* (THP e `hugetlbfs`):** Usar páginas de **2 MB** ou **1 GB** em vez de 4 KB encerra a caminhada pela *page table* mais cedo, multiplicando o *TLB Reach* por 512x a 262.144x. **THP** (*Transparent Huge Pages*) permite que o *kernel* promova páginas de 4 KB para 2 MB automaticamente, embora o modo **`always`** possa disparar *stalls* de *memory compaction* (reorganizando RAM fragmentada), enquanto **`madvise`** (`MADV_HUGEPAGE`) aplica seletivamente. **`hugetlbfs`** (`vm.nr_hugepages` / `MAP_HUGETLB`) pré-reserva páginas gigantes permanentes no *boot* (comum em redes de alta velocidade como **DPDK**).
* ***Demand Paging*, VMA e *Page Faults* (*Minor* vs. *Major*):** Quando um programa solicita memória (`malloc()`) ou mapeia um arquivo, o Linux usa *demand paging*: ele apenas registra uma *Virtual Memory Area* (**VMA** / `vm_area_struct`) e atribui zero RAM física até que a primeira leitura/escrita toque um endereço, disparando um *Page Fault*:
  * ***Minor (Soft) Page Fault*:** A página *já está* na RAM (por exemplo, uma *zero page* nova, uma página compartilhada *Copy-on-Write* ou uma página de arquivo já no *Page Cache*); o *kernel* apenas vincula a PTE (~1–3 $\mu$s).
  * ***Major (Hard) Page Fault*:** A página *não está* na RAM (está em um **SSD NVMe** ou *swap* de disco). O *kernel* precisa emitir E/S de disco, colocar a *thread* em **Sono Ininterruptível (estado `D`)**, fazer *context-switch* para outra *thread* e acordá-la após a leitura terminar (~50–200+ $\mu$s).

### 2. E/S de Armazenamento no Linux, *Page Cache* e Caminhos *Zero-Copy*
* ***Linux Page Cache* e `read()` Bufferizado:** RAM DDR5 não utilizada é usada automaticamente pelo Linux como um *Page Cache* para arquivos de disco lidos recentemente. Uma *syscall* **`read()`** padrão faz DMA dos dados do SSD NVMe para o *Page Cache* do *kernel*, e então a CPU executa **`copy_to_user()`** (`memcpy`) para copiá-los novamente para o *buffer* em *user space* do programa — dobrando o uso de RAM.
* **`mmap()` (*Memory-Mapped Files*) e `madvise()`:** **`mmap()`** (por exemplo, com `PROT_READ`, `MAP_SHARED`) mapeia os *frames* do *Page Cache* do *kernel* *diretamente* no espaço de Endereço Virtual do processo, eliminando `copy_to_user()` e permitindo que múltiplos processos trabalhadores compartilhem uma única cópia física na RAM. Programas dão dicas de padrões de acesso usando **`madvise()`**: `MADV_SEQUENTIAL` (dobra o *readahead* até `read_ahead_kb`), `MADV_WILLNEED` (dispara *readahead* assíncrono antecipadamente) e `MADV_DONTNEED` (libera mapeamento/cache).
* **`O_DIRECT`, `io_uring` e *GPUDirect Storage* (GDS):** **`O_DIRECT`** contorna completamente o *Linux Page Cache*, transferindo dados direto entre o NVMe e um *buffer* de usuário alinhado. **`io_uring`** é uma interface moderna de E/S assíncrona do Linux usando *ring buffers* compartilhados livres de travas (*lock-free*) de submissão/conclusão (e *kernel polling* opcional **`IORING_SETUP_SQPOLL`**) para evitar *overhead* de *syscall* por E/S. ***GPUDirect Storage* (GDS / `cuFileRead`)** usa **DMA** PCIe para mover dados direto de SSDs NVMe para a **HBM/VRAM** da GPU sem tocar a CPU ou a RAM DDR5 do *host*.

### 3. DMA, *Pinned Memory* e Risco de OOM
* **DMA (*Direct Memory Access*), IOMMU e IOVA:** **DMA** permite que dispositivos de hardware (como um SSD NVMe ou uma *GPU Copy Engine*) leiam/escrevam diretamente na RAM do *host* sem envolvimento da CPU. Como o hardware de DMA usa endereços físicos de barramento (ou **IOVAs**, *I/O Virtual Addresses*, traduzidos pela **IOMMU** de hardware), ele não consegue lidar com *page faults* do Linux.
* **Memória *Pageable* vs. *Pinned* (`mlock`, `cudaHostAlloc`, `cudaHostRegister`):** RAM normal de usuário é *pageable* — o **`kswapd`** do *kernel* ou o balanceador NUMA pode movê-la ou fazer *swap* dela a qualquer microssegundo. *Pinned (page-locked) memory* (travada via **`mlock()`** do Linux, `cudaHostAlloc`, `cudaHostRegister` ou `pin_memory=True` no PyTorch, limitada por `ulimit -l`) força os *frames* físicos a permanecerem fixos na RAM para que a GPU possa fazer DMA diretamente na velocidade total do PCIe (**H2D** = *Host-to-Device*, **D2H** = *Device-to-Host*). Um `cudaMemcpy` não *pinned* força o *CUDA Driver* a copiar através de um *pinned staging buffer* interno, travando chamadas assíncronas **`cudaMemcpyAsync`** em uma *CUDA stream*.
* **RAM `Unevictable`, *Slab Allocator* e *OOM Killer*:** *Pinned memory* é marcada como **`Unevictable`** em `/proc/meminfo`. Travar RAM demais deixa famintos o *slab allocator* do Linux (cache de objetos do *kernel*) e o *Page Cache*, disparando o **Linux OOM (*Out-Of-Memory*) *Killer*** para encerrar processos.

### 4. Servidores *Multi-Socket* e Topologia NUMA
* **NUMA (*Non-Uniform Memory Access*), *Socket* e NPS4:** Em servidores *dual-socket* (duas CPUs físicas) ou CPUs particionadas como **NPS4** (*4 NUMA Nodes Per Socket*), cada nó tem sua própria memória DDR5 local e seu próprio *Root Complex* PCIe. Alcançar memória em *outro* nó atravessa um barramento entre *sockets* (**UPI** na Intel, **xGMI / Infinity Fabric** na AMD), dobrando a latência e cortando a largura de banda.
* **`numactl`, `nvidia-smi topo -m` e Política *First-Touch*:** Ferramentas como `numactl` e `nvidia-smi topo -m` mostram quais CPUs e GPUs compartilham um nó NUMA. A política *first-touch* do Linux aloca uma página física em qualquer nó NUMA que execute a *thread* que *primeiro escreve* (`memset`) nela — a menos que seja sobrescrita por `numactl`, `mbind()` ou `numa_alloc_onnode()`. (`numabalancing` é um *daemon* do *kernel* que migra páginas *pageable* entre nós.)

### 5. Termos de Inferência de LLMs e *Checkpoints*
* ***Checkpoints* (`.bin`/`.pt` `pickle` vs. `safetensors`):** Arquivos legados `.bin`/`.pt` do PyTorch usam **`pickle`** do Python (desserialização sequencial de objetos). **`safetensors`** armazena um pequeno cabeçalho **JSON UTF-8** (mapeando nomes de tensores, tipos de dados como **BF16**, formatos e *byte offsets*) seguido por bytes brutos alinhados dos tensores em **little-endian**, permitindo abertura instantânea em `<1 ms` via `mmap()` (`safe_open`).
* ***Tensor Parallelism* (TP), *KV Cache* e LoRA:** *Tensor Parallelism* divide um modelo grande entre múltiplas GPUs (cada GPU é um *Rank*, segurando um *shard* de coluna/linha). *KV Cache* armazena tensores *Key/Value* de atenção passados durante a geração (que podem ser despejados para RAM do *host* ou NVMe). **LoRA (*Low-Rank Adaptation*)** troca pequenos arquivos de pesos adaptadores sobre um modelo base congelado.

---

## 1. Memória Virtual, *Page Tables* Multi-Nível e Mecânica da TLB

Todo processo em *user space* no Linux (incluindo Python, PyTorch e *workers* do vLLM) opera dentro de um espaço isolado de **Endereços Virtuais (VA)**. Se dois processos Python alocarem um tensor no endereço virtual `0x7f00_1000_0000`, eles nunca sobrescrevem um ao outro porque o *kernel* do Linux e o hardware da CPU traduzem transparentemente os endereços virtuais de cada processo para **Endereços Físicos (PAs)** separados na RAM DDR5. Essa abstração também permite que um processo veja um tensor de 100 GB como um único intervalo de endereços contíguo mesmo quando seus *page frames* físicos de 4 KB subjacentes estão espalhados pela RAM. Em x86-64, o hardware padrão usa **paginação de 4 níveis** (endereços virtuais de 48 bits = 256 TB endereçáveis) ou **paginação de 5 níveis** (VA de 57 bits = 128 PB).

### 1.1 Anatomia de uma Caminhada pela *Page Table* de 4 Níveis (Páginas Base de 4 KB)

Pense na tradução de virtual para físico como uma árvore de 4 níveis de *arrays* de consulta de 512 entradas armazenados na RAM do sistema. Um endereço virtual de 48 bits é particionado em cinco campos:

$$\text{VA}[47:0] = [\underbrace{\text{PGD}}_{9\text{b}} \mid \underbrace{\text{PUD}}_{9\text{b}} \mid \underbrace{\text{PMD}}_{9\text{b}} \mid \underbrace{\text{PTE}}_{9\text{b}} \mid \underbrace{\text{Page Offset}}_{12\text{b}}]$$

* Os bits `[11:0]` ($2^{12} = 4.096$ bytes) indexam dentro de um ***page frame* físico de 4 KB**.
* Os bits `[47:12]` selecionam 1 de 512 entradas ($2^9 = 512 \times 8\text{B} = 4\text{ KB}$) em cada um dos quatro níveis da *page table*: **PGD** (*Page Global Directory*, apontado pelo registrador da CPU `CR3`) $\rightarrow$ **PUD** (*Page Upper Directory*) $\rightarrow$ **PMD** (*Page Middle Directory*) $\rightarrow$ **PTE** (*Page Table Entry*).
* **Custo de um *TLB Miss*:** Se a tradução não estiver em cache, o *Page Table Walker* (PTW) de hardware precisa realizar **4 leituras sequenciais dependentes na DDR5** antes mesmo que a leitura real do dado possa começar — custando **~100–350 ns** por *miss*!

### 1.2 *TLB Reach* e *Huge Pages* (2 MB / 1 GB)

Para evitar caminhadas de 4 passos pelas *page tables* a cada carga/escrita, cada *core* de CPU embute uma **TLB (*Translation Lookaside Buffer*)**:
* **L1 dTLB:** ~64 entradas para páginas de 4 KB (~4 ciclos, acessada em paralelo com a L1d VIPT).
* **L2 STLB (*Shared TLB*):** ~1.536–2.048 entradas (~8–12 ciclos).

Com **páginas padrão de 4 KB**, uma STLB de 2.048 entradas tem um *TLB Reach* total de:
$$2.048 \times 4\text{ KB} = \mathbf{8\text{ MB}}$$

Para um *runtime* de *LLM* segurando um **modelo de 70 GB** ou **32 GB de *KV-cache*/*buffers pinned* do *host*** na RAM, 8 MB de *TLB reach* cobrem **0,01%–0,02%** do conjunto de trabalho — causando *TLB thrashing* quase contínuo!

***Huge Pages*** resolvem isso encerrando a caminhada pela *page table* mais cedo:
* ***Huge Page* de 2 MB:** Para no nível **PMD** (caminhada de 3 níveis; *offset* de 21 bits). **O *TLB Reach* salta 512x** (ex.: 1.024 entradas na STLB = **2 GB**).
* ***Huge Page* de 1 GB:** Para no nível **PUD** (caminhada de 2 níveis; *offset* de 30 bits). **O *TLB Reach* salta 262.144x** (mesmo uma minúscula TLB de 32 entradas de 1 GB cobre **32 GB**).

#### THP vs. `hugetlbfs` em Produção
1. **THP (*Transparent Huge Pages*):** O *kernel* promove automaticamente alocações contíguas de 4 KB para páginas de 2 MB (`/sys/kernel/mm/transparent_hugepage/enabled`).
   * *Perigo (modo `always`):* Quando a memória está fragmentada, a alocação síncrona de THP dispara *stalls* diretos de compactação de memória (**picos de latência de 10–100+ ms** no *loop* de serviço!). Usar o modo `madvise` (`echo madvise > .../enabled`) + `madvise(addr, len, MADV_HUGEPAGE)` explícito entrega os ganhos de TLB das *huge pages* em arenas de modelo/KV sem *stalls* imprevisíveis de compactação em alocações pequenas.
2. **`hugetlbfs` Explícito (`vm.nr_hugepages` / `MAP_HUGETLB`):** Pré-reserva páginas de 2 MB ou 1 GB no momento do *boot*. As páginas são **permanentemente *pinned*** (nunca sofrem *swap*, zero *stalls* de compactação, cobertura de TLB garantida), amplamente usado em DPDK, arenas de serviço de alta frequência e *pools* dedicados de DMA *pinned*.

### 1.3 *Page Faults*: *Minor* vs. *Major*

O Linux usa *demand paging*: `malloc()` ou `mmap()` apenas cria uma *Virtual Memory Area* (`vm_area_struct` / VMA) nos metadados do *kernel* — zero RAM física é atribuída até que a primeira instrução da CPU toque um endereço:

* ***Minor (Soft) Page Fault* (~1–3 $\mu$s):** A página já está na RAM (por exemplo, uma página anônima zerada recém-criada de `malloc`, uma página *Copy-on-Write* ou uma página de arquivo já residente no *Linux Page Cache*). O *kernel* aloca/vincula uma `struct page`, atualiza a PTE, invalida entradas obsoletas da TLB e retoma a instrução — **sem E/S de disco**.
* ***Major (Hard) Page Fault* (~50–200+ $\mu$s):** A página *não está* na RAM (precisa ser buscada do NVMe ou *swap*). O *kernel* emite uma requisição assíncrona de E/S de bloco, coloca a *thread* em sono (`D` / sono ininterruptível), faz *context-switch* para outra *thread* e acorda a *thread* apenas quando o DMA do NVMe conclui. **Um *loop* sofrendo *major page faults* frios trava completamente em cada fronteira de 4 KB/*readahead*.**

---

## 2. Diagrama de Tradução Virtual-para-Físico e Topologia NUMA

```mermaid
flowchart TD
    VA["Endereço Virtual (VA de 48 bits)"] --> TLB{"L1 dTLB / L2 STLB Hit?"}
    TLB -->|"Hit (~1-3 ns)"| PA["Endereço Físico (PA)"]
    TLB -->|"Miss"| PTW["Hardware Page Table Walker (CR3)"]
    PTW -->|"Página 4 KB (caminhada 4 níveis)"| P4["PGD -> PUD -> PMD -> PTE (~100-300 ns)"]
    PTW -->|"Huge Page 2 MB (caminhada 3 níveis)"| P2["PGD -> PUD -> PMD (512x TLB Reach)"]
    P4 --> Fault{"PTE Present Bit = 1?"}
    P2 --> Fault
    Fault -->|"Sim"| PA
    Fault -->|"Não (Minor Fault)"| PC["Vincular Page Cache / Zero Page (~2 us)"]
    Fault -->|"Não (Major Fault)"| NVME["Leitura Síncrona NVMe (~50-150 us)"]
    PC --> PA
    NVME --> PA

    PA --> NUMA{"Memória Local do Socket?"}
    NUMA -->|"Nó Local 0"| DDR0["Nó 0 DDR5 (~80 ns, ~400 GB/s)"]
    NUMA -->|"Nó Remoto 1"| UPI["UPI / xGMI Entre Sockets (~180 ns, ~64-128 GB/s)"]
    UPI --> DDR1["Nó 1 DDR5"]
```

---

## 3. *Linux Page Cache*, `mmap` e E/S *Zero-Copy*

### 3.1 Caminho Padrão `read()` Bufferizado (2 Cópias + 2x RAM)

Quando um programa Python ou C++ chama o `read(fd, buf, size)` padrão (como `open(path, "rb").read()` ou o legado `torch.load()` sem `mmap=True`):
1. O controlador NVMe faz DMA dos blocos da *NAND flash* para o *Page Cache* do *kernel* (frames `struct page` gerenciados pelo Linux na DDR5 não utilizada).
2. A CPU executa `copy_to_user()`, copiando bytes do *Page Cache* do *kernel* para o *buffer* `buf` no *heap* em *user space*.
* **Custo:** Dobra o consumo de memória (carregar um modelo de 140 GB consome 140 GB no *Page Cache* *mais* 140 GB no *heap* do processo), satura a largura de banda de memória da CPU durante o `memcpy` e incorre em transições de *syscall* a cada bloco.

### 3.2 `mmap()` (*Memory-Mapped Files*)

Chamar `mmap(NULL, file_size, PROT_READ, MAP_SHARED, fd, 0)` mapeia as páginas do *Page Cache* do *kernel* referentes ao arquivo diretamente no espaço de endereços virtuais do processo — permitindo que Python/PyTorch leiam o arquivo como se fosse um *array* em memória sem copiar um único byte:
* **Zero `copy_to_user()` na CPU:** O *user space* lê diretamente exatamente dos mesmos *frames* físicos da DDR5 populados pelo DMA do NVMe.
* **Compartilhamento Entre Processos:** Se 4 processos trabalhadores de *Tensor Parallelism* fazem `mmap` do mesmo arquivo de modelo de 140 GB, o Linux mapeia as *page tables* de todos os 4 processos para **1 cópia física compartilhada** no *Page Cache* (economizando 420 GB de RAM do *host*!).
* **Controlando *Readahead* e Despejo via `madvise`:**
  * `madvise(ptr, len, MADV_SEQUENTIAL)`: Dobra a janela de *readahead* assíncrono do *kernel* (até `read_ahead_kb`, tipicamente 128 KB–4 MB) e descarta agressivamente páginas atrás do cursor.
  * `madvise(ptr, len, MADV_WILLNEED)`: Dispara assincronamente *readahead* não bloqueante do *kernel* para o *Page Cache* *antes* que o trabalhador alcance esses *offsets*, convertendo futuros *major page faults* em *minor faults*.
  * `madvise(ptr, len, MADV_DONTNEED)`: Desmapeia imediatamente as PTEs (para páginas anônimas privadas) ou sinaliza liberação do *Page Cache* quando os pesos terminaram o *upload* para a VRAM da GPU, evitando OOM no *host*.

### 3.3 Por que `mmap` Acelera o Carregamento de `safetensors`

*Checkpoints* legados `.bin` / `.pt` do PyTorch encapsulam pesos dentro de fluxos **`pickle`** do Python:
* Carregar `.bin` exige executar sequencialmente *opcodes* `pickle` em Python, alocar *buffers* separados no *heap* por tensor, ler via E/S bufferizada (causando cópias na CPU) e reconstruir tensores um por um — tornando impossível o fatiamento preguiçoso (*lazy slicing*) ou o compartilhamento *zero-copy*.

Em contraste, **`safetensors`** usa um *layout* binário intencionalmente amigável ao `mmap`:
```text
[ 8 bytes: uint64 little-endian header_length N ]
[ N bytes: metadados JSON UTF-8 { "layer.0.weight": {"dtype": "BF16", "shape": [4096, 4096], "data_offsets": [0, 33554432]}, ... } ]
[ Payloads brutos, contíguos e alinhados em little-endian dos bytes dos tensores ]
```
1. **Abertura Instantânea (<1 ms):** `safe_open(..., framework="pt")` simplesmente chama `mmap()` e analisa o pequeno cabeçalho JSON (algumas centenas de KB). Zero bytes de tensor são lidos antecipadamente.
2. ***Sharding* Seletivo de *Tensor Parallel*:** O *Rank* $k$ em um grupo de *Tensor Parallel* toca apenas a fatia exata de bytes `[start:end]` para seu *shard* de coluna/linha; *shards* não tocados nunca disparam *major page faults* nem desperdiçam RAM/E/S de disco!
3. **Recarregamentos em Cache Quente na Velocidade da DRAM:** Quando um trabalhador de inferência reinicia ou troca *checkpoints* LoRA/modelo já quentes no *Linux Page Cache*, `mmap` mapeia páginas existentes via *minor faults* (~1–3 $\mu$s por 2 MB/4 KB) e alimenta `cudaMemcpy` na largura de banda da DDR5 em vez da velocidade do NVMe.
4. **Ressalva Importante:** Em um *Page Cache* *frio*, ler `mmap` aleatoriamente entre *threads* pode disparar *major page faults* síncronos de 4 KB–128 KB; além disso, memória `mmap` é ***pageable*** — então chamar `cudaMemcpy` diretamente sobre um ponteiro `mmap` ainda força o *driver* CUDA a quicar através de um *pinned staging buffer* interno, a menos que seja registrada (`cudaHostRegister`) ou copiada via *pools pinned*.

### 3.4 Além do `mmap`: `O_DIRECT`, `io_uring` e *GPUDirect Storage* (GDS)

| Mecanismo | Usa *Page Cache*? | Cópia de Dados na CPU? | Melhor Caso de Uso na Inferência |
| :--- | :--- | :--- | :--- |
| **`read()`** | Sim | Sim (`copy_to_user`) | Arquivos pequenos de configuração/*tokenizer* |
| **`mmap()`** | Sim | **Não** (mapeamento compartilhado) | Carregamento de `safetensors`, compartilhamento de pesos entre múltiplos *workers*, reinícios quentes |
| **`O_DIRECT`** | **Não** (DMA direto para *buffer* de usuário alinhado) | **Não** | Modelos gigantes ou *spilling* de *KV-cache* em SSD onde o conjunto de trabalho > RAM do *Host* (evita que o *Page Cache* despeje memória ativa e dispare OOM) |
| **`io_uring`** | Opcional (`O_DIRECT` ou bufferizado) | Depende | *Spilling*/*prefetching* assíncrono de *KV-cache* em NVMe com alta QD via *ring buffers* compartilhados *lock-free* (zero *overhead* de *syscall* por E/S com `IORING_SETUP_SQPOLL`) |
| ***GPUDirect Storage* (GDS / `cuFileRead`)** | **Não** | **Não** (contorna CPU e RAM do *Host*) | DMA direto NVMe $\leftrightarrow$ *Switch*/RC PCIe $\leftrightarrow$ HBM da GPU para *offloading* de KV em escala extrema ou *cold starts* rápidos sem queimar largura de banda DDR5 |

---

## 4. *Pinned Memory* (`mlock`, `cudaHostAlloc`, `cudaHostRegister`) e Física do DMA

### 4.1 Por que Motores DMA Exigem Páginas Físicas *Pinned*

Motores *Direct Memory Access* (DMA) PCIe dentro de GPUs (*Copy Engines*) e controladores NVMe operam sobre **endereços físicos de barramento** (ou mapeamentos IOVA $\rightarrow$ *frame* físico traduzidos pela IOMMU). Eles **não** percorrem *page tables* de processos da CPU, nem conseguem pausar uma rajada PCIe para tratar um *page fault* do Linux!

Normalmente, o Linux trata a memória em *user space* (`malloc`, `mmap` padrão) como ***pageable***: o *kernel* é livre a qualquer microssegundo para:
* Fazer *swap* de páginas para o disco (`kswapd`),
* Migrar páginas entre nós NUMA (`numabalancing`), ou
* Compactar/realocar *frames* físicos para *huge pages*.

Se um motor DMA da GPU recebesse o endereço físico de um *buffer pageable* e o Linux migrasse aquela página no meio da transferência, a GPU leria silenciosamente lixo ou sobrescreveria a memória de outro processo!

### 4.2 `cudaMemcpy` *Pageable* vs. `cudaHostAlloc` *Pinned*

No PyTorch, essa distinção de hardware é controlada por `pin_memory=True` (por exemplo, no `DataLoader` ou `tensor.pin_memory()`) pareado com `tensor.to("cuda", non_blocking=True)`:

1. **Ponteiro *Pageable* do *Host* (`pin_memory=False`):**
   * Como o *buffer* do usuário não é *pinned*, o *driver* CUDA precisa alocar um ***pinned staging buffer* interno** (anel de pequenos blocos de ~4–16 MB), fazer a **CPU copiar** os dados do *buffer pageable* para o *pinned staging buffer* e *só então* acionar a *GPU DMA Copy Engine*.
   * **Penalidade:** Queima 100% de um ou mais *cores* de CPU fazendo `memcpy`, limita o *throughput* H2D/D2H em torno de **~10–16 GB/s** mesmo no PCIe Gen5 e **força `cudaMemcpyAsync` (e `non_blocking=True`) a se comportar de forma síncrona** até a cópia de *staging*!

2. ***Pinned Host Memory* (`cudaHostAlloc` / `cudaHostRegister` / `torch.empty(..., pin_memory=True)`):**
   * Chama `mlock()` do Linux (travando páginas virtuais em *frames* físicos de RAM não sujeitos a *swap* e não migráveis) e programa as *page tables* do *driver* da GPU / IOMMU uma vez no momento da alocação.
   * **Ganho:** A *GPU Copy Engine* faz DMA **diretamente** dos *frames* físicos da DDR5 na taxa total do fio (**~26 GB/s no Gen4 x16, ~54 GB/s no Gen5 x16**) com **zero envolvimento de cópia da CPU**, e `cudaMemcpyAsync` em uma *CUDA stream* dedicada não padrão verdadeiramente se sobrepõe aos *kernels* de computação da GPU!

> **Modo de Falha Operacional (*Over-Pinning*):** `mlock()` / `cudaHostAlloc()` remove RAM do conjunto recuperável do Linux (`Unevictable` em `/proc/meminfo`). Travar 80% da RAM do sistema para *offloading* de *KV-cache* deixa margem insuficiente para caches do SO, *slab allocators* e processos trabalhadores — disparando encerramento súbito pelo ***OOM Killer*** ou *swap thrashing* severo na memória restante. Verifique os limites via `ulimit -l`.

---

## 5. `read()` Padrão + `cudaMemcpy()` *Pageable* vs. `mmap` + DMA *Pinned*

```mermaid
sequenceDiagram
    autonumber
    participant App as "Processo de Inferência"
    participant K as "Kernel Linux / Page Cache"
    participant NVMe as "SSD NVMe"
    participant Driver as "Driver CUDA"
    participant GPU as "GPU Copy Engine + HBM"

    Note over App,GPU: Caminho A - read() Padrão + cudaMemcpy() Pageable (4 Transferências, Pesado na CPU)
    App->>K: read(fd, malloc_buf, 64MB)
    K->>NVMe: DMA para o Page Cache do Kernel
    NVMe-->>K: 64MB chega no Page Cache
    K->>App: CPU copy_to_user() para malloc_buf (Dobra a RAM)
    App->>Driver: cudaMemcpy(d_ptr, malloc_buf, 64MB)
    Driver->>K: CPU memcpy malloc_buf -> Pinned Staging Buffer do Driver
    Driver->>GPU: Acionar DMA da GPU do Staging Buffer (~12-16 GB/s)

    Note over App,GPU: Caminho B - mmap() + Registro Pinned + DMA Assíncrono (Zero Cópia na CPU)
    App->>K: mmap(fd) + madvise(MADV_WILLNEED)
    K->>NVMe: Readahead Assíncrono DMA para o Page Cache
    NVMe-->>K: Páginas residentes (mapeadas zero-copy no VA do App)
    App->>Driver: cudaHostRegister(mapped_ptr) / mlock()
    Driver->>K: Travar páginas físicas + mapear IOMMU
    App->>GPU: cudaMemcpyAsync(d_ptr, mapped_ptr, 64MB, stream)
    GPU->>K: DMA PCIe direto dos frames do Page Cache (~26-54 GB/s)
```

*(Nota: Para modelos que excedem a RAM ou *offloading* de *throughput* extremo, `cudaHostRegister` sobre `mmap` pode esbarrar em restrições do *kernel* em certas combinações de sistema de arquivos/*kernel*; o padrão de produção mais comum é ou `mmap` $\rightarrow$ *pool* de *staging pinned* reutilizável $\rightarrow$ `cudaMemcpyAsync`, `O_DIRECT` diretamente em um *buffer* `cudaHostAlloc`, ou *GPUDirect Storage* `cuFileRead` contornando a RAM do *Host* inteiramente.)*

---

## 6. Topologia NUMA e Penalidades Entre *Sockets*

Servidores *dual-socket* modernos (e processadores *single-socket* AMD EPYC de alta contagem de *cores* configurados em **NPS4** — *4 NUMA Nodes Per Socket*) são máquinas **NUMA (*Non-Uniform Memory Access*)**. Cada *socket*/*die* da CPU abriga seus próprios canais de memória DDR5 locais e suas próprias *lanes* de *PCIe Root Complex*.

### 6.1 Gargalos de Interconexão Entre *Sockets* (UPI / xGMI)

* **Acesso Local (CPU0 $\rightarrow$ DDR5 no Nó 0):** latência de ~70–90 ns, largura de banda de ~350–460 GB/s.
* **Acesso Remoto (CPU0 $\rightarrow$ DDR5 no Nó 1 via Intel UPI ou AMD Infinity Fabric xGMI):** latência de ~140–220 ns (**penalidade de ~2x**), e a largura de banda colapsa para **~64–128 GB/s** compartilhados entre todo o tráfego entre *sockets*.
* **Incompatibilidade GPU-para-NUMA:** Se `GPU 0` está fisicamente conectada às *lanes* PCIe do *Socket* 0, mas o processo de inferência aloca seus *buffers* de *host* `pin_memory=True` na DDR5 do *Socket* 1, toda transferência DMA PCIe H2D/D2H precisa cruzar **DDR5 do *Socket* 1 $\rightarrow$ UPI/xGMI $\rightarrow$ *Root Complex* do *Socket* 0 $\rightarrow$ PCIe $\rightarrow$ GPU 0** — cortando a largura de banda efetiva de H2D em **30%–50%** e poluindo os enlaces entre *sockets*!

### 6.2 Inspecionando e Impondo Afinidade NUMA

Sempre verifique a topologia física antes de fixar trabalhadores em nós multi-GPU / *multi-socket*:

```bash
# 1. Inspecionar nós NUMA, listas de cores de CPU e matriz de distâncias
numactl --hardware

# 2. Inspecionar qual GPU PCIe pertence a qual nó NUMA
nvidia-smi topo -m
cat /sys/bus/pci/devices/0000:c1:00.0/numa_node
```

**Vinculando um trabalhador ao nó NUMA local de sua GPU:**
```bash
# Rodar worker para GPU 0 estritamente nas CPUs do Nó NUMA 0 e DDR5 do Nó 0
CUDA_VISIBLE_DEVICES=0 numactl --cpunodebind=0 --membind=0 python serve.py
```

### 6.3 A Armadilha de Alocação *"First-Touch"* do Linux

Mesmo quando `numactl` não está restringindo a memória, o Linux aloca páginas físicas em qualquer nó NUMA que execute a *thread* que **primeiro escreve (gera *fault*) na página** (*first-touch policy*):
* **Bug Clássico:** A *Thread* 0 (no Nó NUMA 0) aloca e inicializa com zeros um *buffer* de *offload* KV de 32 GB (`memset` ou `torch.zeros`), fixando todos os 32 GB nos controladores de memória do Nó 0. Mais tarde, *threads* trabalhadoras no Nó 1 leem/escrevem nesse *buffer* e sofrem silenciosamente penalidades remotas de UPI/xGMI por todo o tempo de vida do servidor!
* **Correção:** Inicialize/toque a memória dentro da *thread* trabalhadora exata (ou processo vinculado ao NUMA) que será dona dela, ou imponha o posicionamento explicitamente via `mbind()` / `numa_alloc_onnode()`.

---

## Navegação

* **Anterior:** [02 — Modelos de Execução de Hardware](./02-hardware-execution-models.md)
* **Subir:** [Índice do Estágio 1](./README.md)
* **Próximo:** [04 — C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md)
