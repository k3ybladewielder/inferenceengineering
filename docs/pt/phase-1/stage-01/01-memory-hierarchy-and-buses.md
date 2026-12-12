# 01 — Hierarquia de Memória e Barramentos

[Índice do Estágio 1](./README.md) | [Próximo: 02 — Modelos de Execução de Hardware](./02-hardware-execution-models.md)

---

Este documento explica por que mover dados — e não realizar contas matemáticas — é o gargalo primário em servidores modernos, e traça o caminho físico exato que os dados percorrem do armazenamento de longo prazo até as unidades matemáticas do processador. Antes de mergulhar nos números do hardware, a seção abaixo define cada termo de hardware, sistema operacional e inferência de IA utilizado ao longo deste guia.

## Conceitos e Terminologia Central

### 1. Blocos Básicos de Computação e Silício
* ***Silicon Die* e Transistores:** Chips de computador modernos são gravados em minúsculos quadrados planos de silício chamados *dies*. Cada *die* contém bilhões de interruptores eletrônicos microscópicos chamados **transistores**. A **Lei de Moore** observou que a contagem de transistores dobra aproximadamente a cada dois anos, enquanto a **escala de Dennard** (*Dennard scaling*) historicamente significava que esses transistores menores também consumiam proporcionalmente menos energia (uma tendência que praticamente acabou, tornando a energia por operação crítica).
* **Ciclo de *Clock* e Frequência de *Clock* (GHz):** Processadores marcham ao ritmo de um metrônomo eletrônico interno. Um pulso desse metrônomo é um **ciclo de *clock*** (*clock cycle*). Um processador de 4,0 GHz pulsa 4 bilhões de vezes por segundo, o que significa que cada ciclo de *clock* dura **0,25 nanossegundos (ns)** (1 ns = um bilionésimo de segundo; 1 **$\mu$s** = um microssegundo = 1.000 ns). A energia é medida em **picojoules (pJ)** ($10^{-12}$ J) e **microjoules ($\mu$J)** ($10^{-6}$ J).
* ***Package Pins*, *PCB* e Integridade de Sinal:** Para se comunicar com a memória externa ou outros chips, sinais elétricos devem sair do *silicon die* através de pinos metálicos do encapsulamento (*package pins*) e viajar por trilhas de cobre na **Placa de Circuito Impresso (*PCB*)** — tipicamente feita de material **dielétrico FR-4** de fibra de vidro. Enviar sinais para fora do chip é fisicamente limitado por **capacitância** elétrica, **integridade de sinal** (ruído/distorção em altas velocidades), contagem de pinos e a velocidade da eletricidade no cobre (~15 cm por nanossegundo).
* **CPU (*Central Processing Unit*) e *Cores*:** O cérebro de propósito geral de um servidor, construído para executar sistemas operacionais e lógicas de controle complexas rapidamente. Uma CPU de servidor moderna contém dezenas de unidades de processamento independentes chamadas *cores*, alojadas dentro de um *socket* físico do chip (frequentemente subdividido internamente em *chiplets* menores chamados *CCDs*, ou *Core Complex Dies*).
* **ALU (*Arithmetic Logic Unit*):** O circuito eletrônico dentro de um *core* do processador que efetivamente executa operações matemáticas (adição, multiplicação) e lógicas.
* **MAC (*Multiply-Accumulate*):** Uma única operação matemática combinada ($a \times b + c$) que constitui o bloco fundamental das redes neurais.
* **GPU (*Graphics Processing Unit*) e *Tensor Cores*:** Um chip acelerador especializado contendo milhares de *cores* matemáticos simples projetados para matemática massivamente paralela. GPUs de IA modernas também incluem *Tensor Cores*, que são unidades de hardware dedicadas que multiplicam matrizes pequenas inteiras em um único ciclo de *clock*.
* **Formatos Numéricos (FP32, FP16, BF16):** Computadores armazenam números decimais em formatos binários de ponto flutuante. **FP32** (Precisão Simples de 32 bits) usa 4 bytes por número. **FP16** (Meia Precisão de 16 bits) e **BF16** (*Brain Float 16*, que troca precisão decimal por uma faixa de expoente mais ampla) usam 2 bytes por número, reduzindo pela metade o tráfego de memória e dobrando o *throughput* matemático para cargas de trabalho de IA.

### 2. Memória do Processador e Mecânica de Cache
* **Hierarquia de Memória:** Como memória rápida é cara e fisicamente minúscula, computadores empilham múltiplos níveis (*tiers*) de memória — desde armazenamento minúsculo e ultrarrápido logo ao lado das ALUs até armazenamento enorme e mais lento mais distante.
* **Registradores (*GPRs*, *PRF*, *AVX-512 ZMM*):** O nível de armazenamento mais rápido e menor dentro de um *core* de CPU, guardando os números imediatos em que uma ALU está trabalhando naquele momento. **Registradores Arquiteturais** (como 16–32 *General-Purpose Registers* / *GPRs* e registradores vetoriais largos de 512 bits *AVX-512 ZMM*) são os nomes visíveis ao software, enquanto o hardware os mapeia de forma transparente para um conjunto maior de entradas do *Physical Register File* (*PRF*) via *hardware register renaming*.
* **SRAM vs. DRAM:** **SRAM** (*Static Random-Access Memory*) usa 6 transistores por bit; é extremamente rápida e vive diretamente no *silicon die* da CPU/GPU, mas ocupa muita área do chip. **DRAM** (*Dynamic Random-Access Memory*) usa 1 transistor + 1 minúsculo capacitor por bit; é muito mais densa e barata, por isso serve como RAM principal do sistema em pentes externos (*DIMMs*), ao custo de um tempo de acesso muito maior.
* **Cache (L1i, L1d, L2, L3 / LLC):** Pequenos reservatórios de SRAM *on-die* que mantêm automaticamente cópias de dados recentemente usados da DRAM para que a CPU não precise esperar por leituras lentas fora do chip. A **Cache L1** é dividida em **L1i** (instruções) e **L1d** (dados) por *core*. A **Cache L2** é uma cache privada maior por *core*. A **Cache L3** (também chamada de **LLC**, *Last-Level Cache*) é um grande reservatório compartilhado entre múltiplos *cores* (às vezes empilhada verticalmente usando *3D V-Cache*).
* **Localidade Temporal e Espacial:** Caches funcionam porque programas exibem **localidade temporal** (se você lê um byte agora, provavelmente o lerá novamente em breve) e **localidade espacial** (se você lê um byte no endereço $X$, provavelmente lerá os endereços vizinhos $X+1, X+2$ em breve).
* ***Cache Line* (Bloco Alinhado de 64 Bytes):** Caches não rastreiam bytes individuais. Em vez disso, o hardware busca e armazena dados em blocos fixos de **64 bytes** chamados *cache lines*.
* **Cache *Set-Associative*, *Tag*, *Set Index* e *Byte Offset*:** Uma cache organiza suas *lines* de 64 bytes em conjuntos (*sets*) (por exemplo, uma cache *8-way set-associative* comporta 8 *lines* por conjunto). Para buscar um endereço de memória, o hardware divide o endereço em três partes: o *Byte Offset* (qual dos 64 bytes dentro da *line* é desejado), o *Set Index* (qual conjunto verificar) e a *Tag* (os bits superiores do endereço usados para verificar uma correspondência).
* **Memória Virtual, Páginas, TLB e VIPT:** Sistemas operacionais fornecem a cada programa um espaço isolado de **endereços virtuais**, dividido em blocos de tamanho fixo chamados **páginas** (tipicamente 4 KB ou 2 MB), e os traduzem para **endereços físicos** reais no hardware. Uma **TLB** (*Translation Lookaside Buffer*) é uma minúscula cache de hardware de traduções recentes de virtual para físico. **VIPT** (*Virtually Indexed, Physically Tagged*) é um truque em que a L1d usa os bits do endereço virtual para escolher o conjunto da cache *ao mesmo tempo* em que a TLB consulta a *tag* física, ocultando o atraso de tradução.
* ***Line Fill Buffer* (*LFB* / *MSHR*):** Uma pequena fila de hardware dentro de um *core* de CPU que rastreia *cache misses* pendentes aguardando a chegada de dados dos níveis inferiores de memória.
* ***Hardware Prefetcher* e *Pointer Chasing*:** Um *hardware prefetcher* observa padrões de acesso à memória (como fluxos sequenciais ou saltos fixos) e busca especulativamente futuras *cache lines* antes de a CPU pedi-las. *Pointer chasing* (seguir endereços de memória espalhados aleatoriamente pela RAM, como em listas encadeadas ou grafos de objetos Python) é imprevisível e derrota os *prefetchers*.
* **Coerência de Cache (MESI / MOESI), RFO e *False Sharing*:** Como cada *core* tem sua própria cache L1/L2 privada, o hardware executa um **protocolo de coerência** (como **MESI** ou **MOESI**) para garantir que todos os *cores* vejam uma visão consistente da memória. Antes que o Core 0 possa modificar um único byte, ele precisa reivindicar a posse exclusiva de toda a *cache line* de 64 bytes via **RFO** (*Read-For-Ownership*), invalidando cópias em outros *cores*. *False sharing* ocorre quando dois *cores* modificam variáveis *diferentes* que por acaso residem dentro da *mesma* *cache line* de 64 bytes, forçando a *line* a quicar de um lado para o outro entre os *cores*.
* ***Non-Temporal Stores* e *Write-Combining (WC) Buffers*:** Escritas normais na memória primeiro carregam a *cache line* alvo para L1/L2, despejando dados úteis. Instruções de *non-temporal store* (`MOVNTDQ` / `VMOVNTDQ`) contornam as caches completamente, acumulando escritas em um *Write-Combining (WC) buffer* e descarregando *lines* inteiras de 64 bytes direto para a RAM.

### 3. Memória Principal do Sistema (DDR5) e Servidores Multi-Socket
* **DDR5 (*Double Data Rate 5*) e MT/s:** O padrão atual de servidores para RAM principal do sistema. *Double Data Rate* transfere dados tanto na borda de subida quanto na de descida de um sinal de *clock*, então **DDR5-4800** roda um *clock* de 2.400 MHz para atingir 4.800 **MT/s** (*Megatransfers per second*). Módulos de servidor incluem bits de **ECC** (*Error-Correcting Code*) para detectar e corrigir inversões de bits (*bit flips*).
* **Controlador de Memória Integrado (*IMC*) e *STREAM Triad*:** O *IMC* (*Integrated Memory Controller*) é o circuito no *die* da CPU que conversa com os *DIMMs* DDR5. *STREAM Triad* é um *benchmark* padrão usado para medir a largura de banda de memória *real sustentada* (em oposição ao pico teórico).
* **Organização Interna da DRAM (*Channel*, *Rank*, *Bank Group*, *Bank*, *Row*, *Column*):** Um subsistema DDR5 é dividido em canais (*channels*) paralelos (e subcanais de 32 bits). Dentro de cada chip, a memória é organizada em *ranks*, *bank groups* e *banks*, onde cada *bank* é uma grade 2D de linhas (*rows*, também chamadas de páginas DRAM, com 8–16 KB de largura) e colunas (*columns*). Ler uma linha a copia para amplificadores de detecção (*sense amplifiers*, o *row buffer*). Um *row-buffer hit* lê diretamente da linha aberta (**`CAS` / `tCL`**); um *row-buffer miss* precisa fechar a linha antiga (**`PRECHARGE` / `tRP`**) e abrir a nova (**`ACTIVATE` / `tRCD`**) antes de ler, atravessando o *PHY* físico e a lógica *uncore* (lógica do chip fora dos *cores*).
* **NUMA (*Non-Uniform Memory Access*) e UPI / xGMI:** Em servidores *dual-socket* (duas CPUs físicas em uma placa-mãe), cada CPU tem sua própria RAM DDR5 conectada diretamente (**NUMA Local**). Acessar RAM conectada à *outra* CPU (**NUMA Remoto**) exige atravessar uma interconexão entre *sockets* — chamada **UPI** (*Ultra Path Interconnect*) na Intel ou **xGMI** (*Infinity Fabric*) na AMD — dobrando a latência e cortando drasticamente a largura de banda.
* **HBM / HBM3e (*High Bandwidth Memory*):** Um tipo especializado de DRAM empilhada verticalmente em camadas 3D logo ao lado de um *die* de GPU, oferecendo barramentos massivamente paralelos (3–5+ TB/s) em comparação à DDR5 (~400 GB/s).

### 4. Barramentos, PCIe, DMA e Armazenamento NVMe
* **PCIe (*Peripheral Component Interconnect Express*):** O barramento de expansão serial de alta velocidade que conecta o *Root Complex (RC)* da CPU a dispositivos acoplados como GPUs, *NICs* (*Network Interface Cards*) e SSDs. Cada enlace consiste em pares de fios bidirecionais chamados *lanes* (por exemplo, **x4** = 4 *lanes*, **x16** = 16 *lanes*). As gerações (**Gen3, Gen4, Gen5, Gen6**) dobram a velocidade por *lane* a cada salto, medida em **GT/s** (*Gigatransfers per second*).
* **Codificação de Linha (`8b/10b`, `128b/130b`, PAM4/FLIT):** Fios físicos precisam de transições frequentes de voltagem para manter os *clocks* do transmissor e do receptor sincronizados. Gen3–Gen5 usam codificação **`128b/130b`** (2 bits de sincronização adicionados a cada 128 bits de dados). A Gen6 muda para **PAM4** (sinalização de voltagem em 4 níveis) e quadros **FLIT** fixos protegidos por **CRC** (detecção de erros) e **FEC** (*Forward Error Correction*).
* **TLP, DLLP, MPS e MRRS:** No PCIe, dados trafegam dentro de pacotes: *TLPs* (*Transaction Layer Packets*) carregam o *payload* além de cabeçalhos, números de sequência e *checksums* **LCRC**; *DLLPs* (*Data Link Layer Packets*) lidam com confirmações de enlace (**ACKs**) e controle de fluxo. **MPS** (*Max Payload Size*) limita quantos bytes de *payload* cabem em um único TLP, enquanto **MRRS** (*Max Read Request Size*) limita quantos dados uma única requisição de leitura pode pedir. Cada 4 bytes de cabeçalho é chamado de **DWORD**.
* **MMIO, DMA e H2D / D2H:** **MMIO** (*Memory-Mapped I/O*) permite à CPU enviar pequenos comandos de controle a um dispositivo escrevendo em endereços físicos especiais (medido em **RTT**, *Round-Trip Time*). Para grandes volumes de dados, **DMA** (*Direct Memory Access*) permite que a *Copy Engine* de uma GPU ou o controlador de armazenamento mova gigabytes diretamente entre a RAM e o dispositivo sem a CPU copiar cada byte. Mover dados da RAM da CPU para a memória da GPU é **H2D** (*Host-to-Device*); mover de volta é **D2H** (*Device-to-Host*). *Pinned memory* é RAM do *host* travada no lugar para que o hardware de DMA possa ler/escrever com segurança diretamente nela, habilitando transferências assíncronas (`cudaMemcpyAsync`) em vez do `cudaMemcpy` não *pinned* mais lento.
* **SSD NVMe e *NAND Flash*:** **NVMe** (*Non-Volatile Memory Express*) é um protocolo de armazenamento rápido construído diretamente sobre PCIe, substituindo interfaces de disco antigas **SATA/AHCI**. Um **SSD** (*Solid-State Drive*) armazena dados em células de *NAND flash* — **SLC** rápida (1 bit/célula, frequentemente usada como cache de escrita), **TLC** padrão (3 bits/célula) ou **QLC** densa (4 bits/célula) — protegidas por **LDPC ECC**. Dados são endereçados em **LBAs** (*Logical Block Addresses*) de 4 KB usando *Submission Queue Entries* (*SQEs*), *Completion Queue Entries* (*CQEs*) e interrupções **MSI-X**. *Queue Depth* (*QD*) é quantas requisições de E/S estão em voo ao mesmo tempo, e **IOPS** é operações de E/S por segundo. **RAID-0** distribui os dados em faixas (*stripes*) entre múltiplos SSDs para multiplicar a largura de banda.
* ***Linux Page Cache*:** RAM DDR5 não utilizada do *host* que o *kernel* do Linux usa automaticamente para armazenar em cache blocos de arquivos recentemente lidos do SSD.

### 5. Leis de Desempenho e Termos de Inferência de LLMs
* **Latência vs. *Throughput*/Largura de Banda e Lei de Little:** **Latência ($L$)** é quanto tempo uma operação leva; **largura de banda ($B$)** é quantos bytes por segundo fluem por um duto. A **Lei de Little** ($\text{Concorrência} = B \times L$) prova quantos bytes precisam estar simultaneamente "em voo" para manter um duto de alta largura de banda 100% cheio.
* **LLM (*Large Language Model*), *Tokens*, Pesos e *Logits*:** Um *LLM* gera texto um *token* (pedaço de palavra) por vez usando bilhões de parâmetros numéricos aprendidos chamados **pesos** (*weights*). A cada passo, o modelo produz *logits* (pontuações brutas de probabilidade não normalizadas sobre todo o vocabulário de *tokens*). A decodificação restrita por gramática (*grammar-constrained decoding*) aplica uma *vocabulary bitmask* para zerar *tokens* inválidos (por exemplo, para impor JSON válido).
* ***Prefill*, *Decode* e *TTFT*:** Processar o *prompt* de entrada do usuário em paralelo é *Prefill*; gerar *tokens* de saída um a um é *Decode*. *TTFT* (*Time To First Token*) é quanto tempo o usuário espera antes de ver o primeiro *token* gerado, uma métrica chave de **SLA** (*Service-Level Agreement*).
* ***KV Cache*, *GQA* e `head_dim`:** Durante a geração, *LLMs* armazenam em cache tensores intermediários de atenção *Key* e *Value* (*KV*) de *tokens* passados para que não precisem ser recomputados. *GQA* (*Grouped-Query Attention*) reduz o tamanho do *KV Cache* compartilhando cabeças KV entre cabeças de *query* (cada uma de dimensão `head_dim`).
* ***MoE* (*Mixture of Experts*):** Uma arquitetura de *LLM* onde cada *token* ativa apenas um pequeno subconjunto de sub-redes especializadas ("especialistas" / *experts*) em vez de todos os pesos do modelo.
* **KEDA e Ray Serve:** Ferramentas de *autoscaling* distribuído/Kubernetes que sobem novos *pods* de inferência em GPU sob demanda — onde a velocidade de *cold-start* é governada pelo tempo de carregamento de pesos do SSD e do PCIe.

---

## 1. Primeiros Princípios: Por que a Memória Domina a Computação

No PyTorch, escrever `y = x @ W` ou chamar `model.to("cuda")` parece uma única operação uniforme. Por baixo dos panos, entretanto, o hardware moderno de servidores é radicalmente assimétrico: **realizar aritmética é extraordinariamente barato e rápido, enquanto mover números até as unidades aritméticas é lento e consome muita energia**.

Unidades Lógicas Aritméticas (ALUs) e *Tensor Cores* de GPU vivem diretamente dentro do *silicon die* e escalam com a densidade de transistores (Lei de Moore). Em contraste, mover sinais elétricos *para fora* do *silicon die* — através de *package pins* microscópicos, ao longo de trilhas de cobre em uma *Printed Circuit Board* (*PCB*) de fibra de vidro e através de conectores de borda PCIe — é restringido por capacitância elétrica, integridade de sinal (ruído de alta frequência), contagem limitada de pinos e a velocidade física da eletricidade no cobre (~$15\text{ cm/ns}$ em dielétrico FR-4 de *PCB*).

Consequentemente, **o movimento de dados custa ordens de grandeza mais tempo e energia do que a aritmética**:

* Um único *Multiply-Accumulate* em FP16 (MAC, $a \times b + c$) em silício de 5nm–7nm consome **~0,2–0,9 pJ** e completa em **1 ciclo de *clock*** (~0,25–0,5 ns).
* Ler esse operando da DRAM DDR5 fora do chip (RAM do sistema) consome **~300–600 pJ** e leva **70–100 ns** (equivalente a ~300–400 ciclos de *clock* de CPU nos quais a unidade matemática ficaria ociosa).
* Buscá-lo de um SSD NVMe consome **microjoules** (milhões de picojoules) e leva **10–80 $\mu$s** (~50.000–300.000 ciclos de *clock* de CPU).

Para preencher essa lacuna de 5 ordens de grandeza entre a velocidade de computação e a latência de armazenamento, arquiteturas de computadores implementam uma rigorosa **hierarquia de memória**: uma pirâmide de níveis de memória progressivamente maiores e mais lentos. Essa hierarquia só funciona porque programas reais exibem **localidade temporal** (se seu código lê um elemento de tensor ou contador de *loop* agora, provavelmente o lerá novamente em breve) e **localidade espacial** (se seu código lê `tensor[i]`, provavelmente lerá `tensor[i+1]` em seguida). O hardware explora ambos os padrões automaticamente mantendo dados usados recentemente e seus vizinhos em minúsculas e ultrarrápidas **caches SRAM** *on-chip* logo ao lado das ALUs.

---

## 2. Anatomia Quantitativa da Hierarquia de Memória

A tabela abaixo apresenta métricas concretas de hardware representativas de plataformas modernas de servidores (por exemplo, servidores *dual-socket* AMD EPYC Genoa/Turin ou Intel Xeon Emerald/Granite Rapids pareados com GPUs e unidades NVMe PCIe Gen4/Gen5). Ao ler de cima para baixo, observe o *trade-off* fundamental: **a capacidade cresce em 9+ ordens de grandeza (de kilobytes para terabytes), enquanto a latência piora em 5 ordens de grandeza (de sub-nanossegundo para dezenas de microssegundos) e a largura de banda encolhe**.

Observe também a coluna mais à direita, **Gerenciamento / Unidade de Transferência**. Em Python ou PyTorch, você pensa em termos de um único `float32` (4 bytes) ou uma fatia arbitrária de tensor. O hardware nunca move 4 bytes por vez através de barramentos fora do chip — ele move blocos de tamanho fixo (*cache lines* de 64 bytes, páginas do SO de 4 KB ou rajadas de 128 KB de SSD) para amortizar o *overhead* de controle.

| Nível (*Tier*) | Capacidade Típica | Latência de Acesso (Ciclos / Tempo Real) | Largura de Banda Sustentada | Gerenciamento / Unidade de Transferência |
| :--- | :--- | :--- | :--- | :--- |
| **Registradores Arquiteturais da CPU** | ~1–4 KB (16–32 GPRs + 32 AVX-512 ZMMs = ~2,2 KB; apoiados por ~200–300+ entradas físicas de PRF) | 0–1 ciclo (~0,2–0,3 ns @ 3,5–4,5 GHz) | >20–50 TB/s agregados entre *cores* | Compilador / *Hardware Register Renaming*; 4–64 bytes |
| **Cache L1 (L1i + L1d)** | 32–64 KB por *core* (I/D separados) | 3–5 ciclos (~0,8–1,4 ns) | ~200–400 GB/s por *core* | Hardware; ***cache line* de 64 bytes** |
| **Cache L2** | 512 KB – 2 MB por *core* (privada) | 12–16 ciclos (~3,5–5 ns) | ~100–200 GB/s por *core* | Hardware; *cache line* de 64 bytes |
| **Cache L3 (LLC)** | 32 MB – 384+ MB (compartilhada por CCD/*socket*; até >1 GB com *3D V-Cache*) | 40–80 ciclos (~12–25 ns) | ~400–1.200+ GB/s agregados | Hardware (interconexão *ring*/*mesh*); *cache line* de 64 bytes |
| **RAM do Sistema DDR5 (NUMA Local)** | 128 GB – 4+ TB por *socket* | ~250–350 ciclos (**70–100 ns**; ~14–20 ns *row-hit*, ~100+ ns *row-miss*) | **~300–460 GB/s** (8–12 canais DDR5-4800/5600) | Controlador de Memória de Hardware + Páginas do SO (4 KB / 2 MB) |
| **RAM do Sistema DDR5 (NUMA Remoto)** | Capacidade do *socket* remoto | ~450–750 ciclos (**140–220 ns**) | **~64–128 GB/s** (limitada por UPI / xGMI) | Interconexão entre *sockets* |
| **Barramento PCIe Gen4 x16** | Interconexão (*Root Complex* da CPU $\leftrightarrow$ GPU/NIC) | ~0,8–1,5 $\mu$s RTT (descritor MMIO/DMA) | **31,51 GB/s** teórico (~25–28 GB/s DMA sustentado) | Pacotes TLP (MPS de 128B–512B) |
| **Barramento PCIe Gen5 x16** | Interconexão (*Root Complex* da CPU $\leftrightarrow$ GPU/NIC) | ~0,7–1,2 $\mu$s RTT | **63,02 GB/s** teórico (~50–56 GB/s DMA sustentado) | Pacotes TLP (MPS de 128B–512B) |
| **SSD NVMe (PCIe Gen4 / Gen5 x4)** | 1 TB – 61+ TB por unidade | **10–80 $\mu$s** (cache SLC ~10 $\mu$s; leitura TLC NAND ~25–75 $\mu$s) | **~7 GB/s** (Gen4 x4) / **~14 GB/s** (Gen5 x4) | Blocos lógicos (LBA) de 4 KB, rajadas sequenciais de 128 KB–1 MB |

```mermaid
flowchart TD
    CPU["Unidades de Execução do Core da CPU (clock de 0,25 ns)"]
    REG["Registradores Arquiteturais e Físicos (~2 KB, 0-1 ciclo, >20 TB/s)"]
    L1["Cache L1d / L1i (32-64 KB/core, ~1 ns, ~300 GB/s/core)"]
    L2["Cache Privada L2 (1-2 MB/core, ~4 ns, ~150 GB/s/core)"]
    L3["Last-Level Cache Compartilhada L3 (32-384 MB, ~15 ns, ~800 GB/s)"]
    MC["Integrated Memory Controller (IMC)"]
    DDR5["RAM Local DDR5 (8-12 ch, 70-100 ns, 300-460 GB/s)"]
    NUMA["DDR5 do Socket Remoto via UPI / xGMI (140-220 ns, 64-128 GB/s)"]
    RC["PCIe Root Complex (Gen4/Gen5)"]
    NVME["SSD NVMe x4 (10-80 us, 7-14 GB/s)"]
    GPU["GPU via PCIe x16 (Gen4 ~26 GB/s, Gen5 ~54 GB/s) -> HBM3e (3-5 TB/s)"]

    CPU --> REG
    REG --> L1
    L1 --> L2
    L2 --> L3
    L3 --> MC
    MC --> DDR5
    MC -.->|"Salto Entre Sockets"| NUMA
    L3 --> RC
    RC --> NVME
    RC --> GPU
```

---

## 3. Caches da CPU e Mecânica de *Cache Lines* de 64 Bytes

Quando seu código lê um único `float32` de 4 bytes de um *array* NumPy ou tensor PyTorch na CPU, a CPU **não** busca 4 bytes da RAM. Rastrear bytes individuais em caches de hardware exigiria mais memória para metadados de endereço (*tags*) do que para os números em si. Em vez disso, CPUs x86-64 e ARM64 de servidor gerenciam a memória cache em blocos fixos de **64 bytes** chamados *cache lines* (nota: a série Apple Silicon M usa *cache lines* de 128 bytes). Uma *cache line* de 64 bytes comporta 16 valores `float32` ou 32 valores `bf16` de uma vez — motivo pelo qual iterar de forma contígua ao longo da última dimensão de um tensor *row-major* (`x[i, :]`) é drasticamente mais rápido do que saltar por uma coluna (`x[:, j]`).

### 3.1 Decomposição de Endereço Físico

Para descobrir se um endereço de memória solicitado já está na cache L1d sem varrer cada compartimento um a um, o hardware divide todo endereço físico de 64 bits em três campos de bits. Para uma *cache line* de 64 bytes, os 6 bits mais baixos especificam o deslocamento de byte (*byte offset*) dentro da linha ($2^6 = 64$):

$$\text{Endereço Físico} = [\underbrace{\text{Tag}}_{\text{bits superiores restantes}} \mid \underbrace{\text{Set Index}}_{\log_2(\text{Conjuntos})\text{ bits}} \mid \underbrace{\text{Byte Offset}}_{6\text{ bits}}]$$

Considere uma clássica **cache L1d de 32 KB, *8-way set-associative*** com *lines* de 64 bytes (o que significa que a cache é dividida em conjuntos, e cada conjunto comporta 8 *cache lines* candidatas):
* Total de *lines*: $\frac{32.768}{64} = 512$ *lines*.
* Número de conjuntos: $\frac{512}{8\text{-way}} = 64$ conjuntos $\implies 6$ bits para o *Set Index* (bits 6–11).
* Bits de *offset*: 6 bits (bits 0–5).
* Observe que os bits 0–11 ($6 + 6 = 12$ bits = 4 KB) cabem inteiramente dentro de uma **página de memória virtual de 4 KB**! Como a tradução de endereço virtual para físico só altera os bits superiores do número da página (bits 12 em diante) e deixa os bits `[11:0]` intactos, a L1d pode ser **VIPT (*Virtually Indexed, Physically Tagged*)**: o hardware indexa os conjuntos da L1 usando os bits de endereço virtual `[11:6]` *em paralelo* com a consulta à TLB para a *tag* física `[47:12]`, ocultando o atraso de tradução em um *L1 hit*.

### 3.2 O que Acontece em um *Cache Miss*

Quando a *tag* do endereço solicitado não é encontrada em L1d, L2 ou L3, ocorre um *cache miss* e o hardware aciona uma sequência de recuperação em múltiplos passos:

1. **Preenchimento *Coalesced* (*Critical-Word-First*):** Se um *core* lê 4 bytes no *offset* 24 e falha em L1/L2/L3, o controlador de memória busca o **bloco inteiro alinhado de 64 bytes** (`addr & ~0x3F`). A DDR5 transfere em rajada 64 bytes por transação (na DDR5, cada subcanal tem 32 bits + 8 bits de ECC de largura com um comprimento de rajada de 16, resultando em $32\text{ bits} \times 16 / 8 = 64\text{ bytes}$ por subcanal independente!). A palavra de 8 bytes solicitada é encaminhada imediatamente para o *core* (*critical word first*) para que a instrução parada possa continuar, enquanto os 56 bytes restantes populam o *Line Fill Buffer* (LFB).
2. **Penalidade de Utilização Espacial:** Como todo *miss* transfere 64 bytes independentemente de quantos bytes você usa, o *layout* de memória dita a largura de banda efetiva. Se um *scheduler* mal estruturado varre um *array* de *structs* de 128 bytes lendo apenas uma única *flag* `status` de 4 bytes por *struct*, **96,875% da largura de banda de DRAM buscada é desperdiçada** ($4 / 64$ bytes usados, ou $4 / 128$ se espaçado). Essa é a razão de hardware pela qual *layouts* **Structure-of-Arrays (SoA)** — armazenar cada campo em seu próprio *array* contíguo, exatamente como *DataFrames* colunares ou tensores PyTorch — superam *layouts* **Array-of-Structures (AoS)**.
3. ***Hardware Prefetchers*:** *Prefetchers* de fluxo (*stream*) e salto (*stride*) dentro de cada *core* observam *misses* consecutivos em L1/L2 (por exemplo, `addr`, `addr+64`, `addr+128`) e emitem leituras de DRAM especulativamente *adiante* da execução do programa, ocultando a latência de 80 ns. Em contraste, *pointer chasing* — seguir endereços de memória espalhados pelo *heap*, como percorrer uma `list` de `dict`s em Python, uma lista encadeada ou uma árvore desbalanceada — é imprevisível e derrota os *hardware prefetchers*, expondo a latência completa de ~80–100 ns da DRAM a cada salto.
4. **Protocolo de Coerência (MESI / MOESI):** As caches privadas L1/L2 de cada *core* mantêm uma única visão consistente da memória entre todos os *cores* em **granularidade de 64 bytes**. Uma escrita em um único byte no Core 0 requer invalidar toda aquela *line* de 64 bytes nos Cores 1–63 via **RFO (*Read-For-Ownership*)**, causando picos severos de latência se *threads* compartilharem variáveis adjacentes (*false sharing*, detalhado em [04 — C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md)).
5. ***Non-Temporal Stores*:** Ao copiar gigabytes de pesos de modelo ou zerar grandes *buffers* que a CPU não lerá novamente em breve, escritas normais poluem as caches L1/L2/L3 (um RFO primeiro puxa a antiga *line* de 64B da RAM para a cache só para sobrescrevê-la, despejando dados quentes). Instruções *non-temporal* (`MOVNTDQ` / `VMOVNTDQ`) contornam completamente as caches, armazenando escritas em *Write-Combining (WC) buffers* e descarregando *lines* cheias de 64B direto para a RAM.

---

## 4. Física da RAM DDR5 e Cálculos de Largura de Banda

A DDR5 (*Double Data Rate 5*) transfere dados tanto na borda de subida quanto na de descida do *clock*. A velocidade anunciada — por exemplo, **DDR5-4800** ou **DDR5-6400** — é medida em **MT/s (*Megatransfers per second*)**, não em MHz (o *clock* de E/S real é a metade: 2400 MHz ou 3200 MHz).

### 4.1 Fórmula da Largura de Banda de Pico Teórica

Cada canal DIMM DDR5 apresenta um **barramento de dados de 64 bits (8 bytes)** (internamente dividido em dois subcanais independentes de 32 bits, melhorando a concorrência para requisições de *cache lines* de 64 bytes):

$$\text{Largura de Banda de Pico} = \text{Taxa de Transferência (MT/s)} \times 8\text{ bytes/canal} \times N_{\text{canais}}$$

Configurações concretas de servidor:
* **Canal único DDR5-4800:** $4{,}8 \times 10^9 \times 8\text{ B} = \mathbf{38{,}4\text{ GB/s}}$.
* **Intel Xeon de 8 canais (DDR5-5600):** $5{,}6 \times 10^9 \times 8 \times 8 = \mathbf{358{,}4\text{ GB/s}}$ teóricos (~270–300 GB/s sustentados no *STREAM Triad*).
* **AMD EPYC Genoa de 12 canais (DDR5-4800):** $4{,}8 \times 10^9 \times 8 \times 12 = \mathbf{460{,}8\text{ GB/s}}$ teóricos (~360–390 GB/s sustentados).

### 4.2 Mecânica de *Row-Buffer* da DRAM (Por que o Acesso Aleatório é Lento)

Diferente da SRAM (que age como uma tabela de consulta plana), a DRAM armazena cada bit em um capacitor microscópico que descarrega ligeiramente ao ser lido. Para ler uma única *cache line* de 64 bytes, o controlador de memória precisa primeiro copiar uma **linha inteira de 8–16 KB** para uma fileira de *sense amplifiers* (chamada de *row buffer*), que amplifica as minúsculas voltagens dos capacitores em 0s e 1s limpos.

Um chip de DRAM é portanto organizado hierarquicamente em **Canais $\rightarrow$ *Ranks* $\rightarrow$ *Bank Groups* $\rightarrow$ *Banks* $\rightarrow$ Linhas 2D (*Pages*, tipicamente 8–16 KB) $\times$ Colunas**. Dependendo de a linha alvo já estar aberta nos *sense amplifiers*, uma leitura toma dois caminhos muito diferentes:
1. ***Row-Buffer Hit*:** A linha alvo já está aberta nos *sense amplifiers* do *bank* (típico durante varreduras sequenciais de tensores). Apenas `CAS` (*Column Address Strobe*, `tCL`) é necessário para selecionar a coluna: **~14–20 ns**.
2. ***Row-Buffer Miss* (Fechada/Conflito):** Uma linha diferente está aberta no momento. O controlador de memória precisa primeiro escrever a linha antiga de volta para seus capacitores (`PRECHARGE`, `tRP`), abrir a nova linha para dentro dos *sense amplifiers* (`ACTIVATE`, `tRCD`) e então ler a coluna (`tCL`): **~45–60 ns** internos da DRAM + enfileiramento no controlador de memória + travessia de *PHY*/*uncore* = **70–100 ns** observados por um *core* de CPU.

---

## 5. Largura de Banda PCIe Gen4 / Gen5 e *Overhead* de Protocolo

Quando você chama `tensor.to("cuda")` no PyTorch, o tensor viaja da RAM DDR5 do sistema, através do *Root Complex (RC)* da CPU, atravessa o *slot* **PCIe (*Peripheral Component Interconnect Express*)** na placa-mãe e entra na memória da GPU. O PCIe é uma **interconexão serial ponto a ponto *full-duplex***: em vez de enviar 64 bits lado a lado em paralelo (o que sofre com desvios de temporização entre fios em altas velocidades), o PCIe envia bits serialmente a velocidades multi-gigahertz sobre $N$ pares de fios bidirecionais independentes chamados *lanes* (x1, x4, x8, x16).

### 5.1 GT/s, *Overhead* de Codificação (`128b/130b`) e Largura de Banda Bruta do Enlace

A velocidade bruta de sinalização é expressa em **GT/s (*Gigatransfers per second*)** — o número de bits brutos transmitidos por *lane* por segundo, *incluindo* o *overhead* de codificação de linha da camada física. Como o PCIe não envia um fio de *clock* separado junto aos fios de dados, o receptor precisa extrair a temporização do *clock* diretamente das transições de voltagem no próprio fluxo de dados; longas sequências de `0`s ou `1`s idênticos fariam o *clock* do receptor derivar. A codificação de linha garante transições frequentes:

* **PCIe Gen1 / Gen2** usavam codificação `8b/10b` (20% de *overhead*: 10 bits enviados para 8 bits de *payload*).
* **PCIe Gen3, Gen4 e Gen5** usam codificação **`128b/130b`**: cada 128 bits de *payload* recebem um cabeçalho de sincronização de 2 bits (`01` para Bloco de Dados, `10` para *Ordered Set*) para garantir recuperação de *clock* e balanço DC.
  $$\text{Eficiência da Codificação de Linha} = \frac{128}{130} \approx \mathbf{98{,}46\%} \quad (\text{1,538\% de overhead})$$
* *(Nota: o PCIe Gen6 muda para sinalização PAM4 a 64 GT/s com FLITs fixos de 256 bytes carregando 242B de payload + 6B de TLP/DLP + 8B de CRC/FEC, ~94,5% de eficiência de FLIT, rendendo ~121 GB/s unidirecional em x16.)*

Largura de banda bruta exata de *payload* unidirecional por *lane* e por *slot* x16:

| Geração PCIe | Taxa de Sinalização | Codificação | Unidirecional / *Lane* | Unidirecional x16 Teórico | *Payload* DMA Sustentado Típico em x16 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **PCIe Gen3** | 8,0 GT/s | 128b/130b | $0{,}985\text{ GB/s}$ | $15{,}75\text{ GB/s}$ | ~12–13 GB/s |
| **PCIe Gen4** | 16,0 GT/s | 128b/130b | $1{,}969\text{ GB/s}$ | **$31{,}51\text{ GB/s}$** | **~25–28 GB/s** |
| **PCIe Gen5** | 32,0 GT/s | 128b/130b | $3{,}938\text{ GB/s}$ | **$63{,}02\text{ GB/s}$** | **~50–56 GB/s** |

Verificação do cálculo para PCIe Gen5 x16:
$$\text{BW}_{\text{Gen5 x16}} = 16\text{ lanes} \times \frac{32 \times 10^9\text{ bits/s}}{8\text{ bits/byte}} \times \frac{128}{130} = 64 \times 0{,}984615 = \mathbf{63{,}015\text{ GB/s}}$$

### 5.2 Por que a Largura de Banda Real de DMA é ~85–88% da Teórica

Mesmo após a codificação `128b/130b`, o PCIe transmite dados encapsulados em *TLPs* (*Transaction Layer Packets*) e *DLLPs* (*Data Link Layer Packets*):
* Cada TLP adiciona **12–16 bytes de cabeçalho TLP** (3–4 DWORDs para endereçamento de 32/64 bits) + **2 bytes de Número de Sequência** + **4 bytes de LCRC** + **2 bytes de enquadramento (*framing*)** = **20–24 bytes de *overhead* de pacote**.
* ***Max Payload Size* (MPS):** Negociado durante a enumeração da BIOS/SO entre *Root Complex* e GPU/NVMe (comumente **256 bytes** ou **512 bytes**, às vezes limitado a 128B em plataformas mal configuradas!).
  * Com `MPS = 256B` e 24B de *overhead* de pacote: $\frac{256}{256 + 24} = 91{,}4\%$. Combinado com `128b/130b` ($0{,}9846$), a eficiência de pico no fio é $0{,}914 \times 0{,}9846 = 90{,}0\% \implies 64 \times 0{,}90 = 57{,}6\text{ GB/s}$, e DLLPs de ACK de controle de fluxo + tempo de retorno do *root complex* reduzem o *throughput* sustentado para **~50–56 GB/s**.
  * Com `MPS = 128B` (uma má configuração oculta comum de BIOS): $\frac{128}{128 + 24} = 84{,}2\%$ antes de DLLPs/retorno, cortando silenciosamente a largura de banda H2D real para ~45 GB/s na Gen5 ou ~21 GB/s na Gen4.
* **Topologia de *PCIe Switch* / *Root Complex*:** Se duas GPUs ou uma unidade NVMe e uma GPU compartilham a mesma porta *upstream* de um *PCIe switch* ou enlace do *Root Complex*, o tráfego concorrente disputa as mesmas *lanes*. Você pode inspecionar a velocidade negociada do enlace, a largura e o MPS via:
  ```bash
  sudo lspci -vvv -s 0000:c1:00.0 | grep -E "LnkCap:|LnkSta:|MaxPayload|MaxReadReq"
  ```

---

## 6. Física do Armazenamento NVMe

O NVMe (*Non-Volatile Memory Express*) acopla-se diretamente às *lanes* PCIe (tipicamente **PCIe x4**, ocasionalmente x8 em placas *add-in* corporativas), substituindo a fila única de 32 comandos do legado SATA/AHCI por até **64.000 filas de submissão/conclusão**, cada uma suportando **64.000 comandos** em *ring buffers* livres de travas (*lock-free*) mapeados diretamente aos *cores* da CPU.

* **Teto de Largura de Banda:**
  * PCIe Gen4 x4 NVMe: Teórico de $7{,}88\text{ GB/s}$, leitura sequencial real de **~7,0–7,4 GB/s**.
  * PCIe Gen5 x4 NVMe: Teórico de $15{,}75\text{ GB/s}$, leitura sequencial real de **~13,8–14,5 GB/s**.
* **Perfil de Latência:**
  * A leitura de célula *NAND flash* + decodificação ECC (LDPC) leva **~25–75 $\mu$s** para TLC NAND (e >100 $\mu$s para QLC); *buffers* de escrita SLC do controlador retornam escritas em **~10–15 $\mu$s**.
  * **Sensibilidade à *Queue Depth* (QD):** Em QD=1 com leituras aleatórias de 4 KB, uma unidade de 50 $\mu$s entrega apenas $\frac{1}{50\times 10^{-6}} = 20.000\text{ IOPS} \approx \mathbf{80\text{ MB/s}}$ — menos de 1% de sua especificação de 14 GB/s! Atingir o pico de largura de banda sequencial exige tamanhos de E/S grandes (128 KB–1 MB) e filas assíncronas profundas.

---

## 7. Latência de Acesso vs. *Throughput* e Lei de Little

Engenheiros frequentemente confundem **latência** (tempo para uma operação completar, $L$) e ***throughput*/largura de banda** (taxa de bytes transferidos por segundo, $B$). Um sistema pode ter latência terrível e largura de banda massiva simultaneamente: um caminhão de carga cheio de unidades NVMe descendo a rodovia tem uma latência de 10 horas, mas entrega petabytes por dia.

A **Lei de Little** fornece a ponte matemática exata ligando largura de banda, latência e a **concorrência (bytes em voo)** necessária para saturar qualquer enlace de hardware:

$$\text{Concorrência (Bytes em Voo)} = \text{Largura de Banda (Bytes/s)} \times \text{Latência (s)}$$

Para atingir 100% da largura de banda de um barramento ou nível de memória, o requisitante precisa manter pelo menos $B \times L$ bytes simultaneamente pendentes (*pipelined*) nas filas de hardware. Se seu código emite uma leitura, espera ela terminar e só então emite a próxima leitura (execução síncrona), a largura de banda colapsa para $\frac{\text{Tamanho da Requisição}}{L}$ independentemente da largura do barramento — a mesma razão pela qual `DataLoader(num_workers=0)` no PyTorch deixa a GPU faminta enquanto `num_workers=8` com `pin_memory=True` mantém o *pipeline* cheio.

### Cálculos Concretos da Lei de Little

1. **Por que 1 *Core* de CPU Não Consegue Saturar a DDR5:**
   * Suponha que uma DDR5 de 12 canais entregue $B = 400\text{ GB/s}$ a $L = 90\text{ ns}$:
     $$\text{Bytes em Voo} = 400 \times 10^9\text{ B/s} \times 90 \times 10^{-9}\text{ s} = \mathbf{36.000\text{ bytes}} = \mathbf{562{,}5\text{ cache lines (64B)}}$$
   * Um único *core* x86 moderno possui tipicamente apenas **10 a 16 *Line Fill Buffers* (LFBs / MSHRs)** rastreando *cache misses* pendentes. Mesmo que todos os 16 LFBs estejam saturados simultaneamente, a largura de banda máxima de DDR5 de um *core* é limitada por:
     $$B_{\text{1 core}} \le \frac{16 \times 64\text{ bytes}}{90\text{ ns}} = \frac{1024\text{ B}}{90 \times 10^{-9}\text{ s}} \approx \mathbf{11{,}4\text{ GB/s}}$$
   * **Conclusão:** Você precisa de **~35+ *cores* ativos** (ou *hardware prefetchers* + fluxos não bloqueantes entre *cores*) para saturar um subsistema DDR5 de 400 GB/s!

2. **Saturando NVMe PCIe Gen5 x4:**
   * $B = 14\text{ GB/s}$, $L = 60\text{ }\mu\text{s}$:
     $$\text{Bytes em Voo} = 14 \times 10^9 \times 60 \times 10^{-6} = \mathbf{840\text{ KB}}$$
   * Com leituras de 4 KB, você precisa de uma *Queue Depth* de $\frac{840\text{ KB}}{4\text{ KB}} = \mathbf{210\text{ E/Ss concorrentes}}$. Com leituras sequenciais de 128 KB, você precisa de apenas $\text{QD} \ge \mathbf{7}$.

3. **Saturando DMA de GPU PCIe Gen5 x16:**
   * $B = 55\text{ GB/s}$, $L = 1{,}2\text{ }\mu\text{s}$:
     $$\text{Bytes em Voo} = 55 \times 10^9 \times 1{,}2 \times 10^{-6} = \mathbf{66\text{ KB}}$$
   * Pequenas transferências por *token* (por exemplo, enviar um ID de *token* de 4 bytes ou uma fatia de ativação de 4 KB via `cudaMemcpy` síncrono) nunca preenchem o *pipeline* de 66 KB — elas são **100% limitadas por latência** (*latency-bound*, ~1–5 $\mu$s por chamada independentemente de Gen4 vs. Gen5). Transferências em bloco (>1–4 MB) são **limitadas por largura de banda** (*bandwidth-bound*).

---

## 8. Linha do Tempo de Execução: *Cache Hit* vs. *DDR5 Miss* vs. Transferência NVMe-para-GPU

O diagrama de sequência abaixo contrasta as interações exatas de hardware em três regimes: um *hit* em L1d (~1 ns), um *miss* para a DDR5 local (~85 ns) e um carregamento frio (*cold load*) de pesos do NVMe para a GPU (~100 $\mu$s+ por bloco).

```mermaid
sequenceDiagram
    autonumber
    participant Core as "Core da CPU"
    participant L1 as "Cache L1d (VIPT)"
    participant L3 as "Cache Compartilhada L3"
    participant IMC as "Controlador de Memória DDR5"
    participant RC as "PCIe Root Complex"
    participant NVMe as "SSD NVMe"
    participant GPU as "GPU Copy Engine"

    Note over Core,L1: Caso 1 - Hit na Cache L1d (~1 ns)
    Core->>L1: Ler 8B (índice VIPT + checagem de tag TLB)
    L1-->>Core: Retorna palavra em 4 ciclos (~1 ns)

    Note over Core,IMC: Caso 2 - Miss em L1/L2/L3 para DDR5 (~85 ns)
    Core->>L1: Ler 8B (Miss, aloca entrada no LFB)
    L1->>L3: Buscar cache line de 64B (Miss, ~15 ns)
    L3->>IMC: Emitir requisição de leitura de 64B
    IMC->>IMC: PRECHARGE + ACTIVATE + CAS (~55 ns)
    IMC-->>L1: Transmitir line de 64B (critical word first)
    L1-->>Core: Desbloquear instrução parada (~85 ns no total)

    Note over Core,GPU: Caso 3 - Cold Load de Pesos do NVMe para VRAM da GPU
    Core->>RC: Submeter SQE de leitura NVMe via MMIO doorbell
    RC->>NVMe: Requisição de leitura PCIe TLP
    NVMe->>NVMe: Ler NAND flash + LDPC ECC (25-75 us)
    NVMe->>RC: Escrita DMA de blocos de 128 KB na Page Cache DDR5 do Host
    RC-->>Core: Interrupção de conclusão MSI-X / Poll CQE
    Core->>GPU: Enfileirar descritor DMA H2D cudaMemcpyAsync
    GPU->>RC: Emitir TLPs de leitura de memória PCIe (MRRS=512B-4KB)
    RC->>IMC: Buscar linhas da RAM Pinned do Host
    IMC-->>GPU: Transmitir conclusões TLP a ~26-54 GB/s para a HBM
```

---

## 9. Implicações Diretas na Inferência de LLMs

### 9.1 Carregamento de Pesos do Modelo e *Cold Starts* de *Autoscaling*
Considere implantar um modelo **Llama-3 70B** em BF16 (**140 GB** de pesos):
* **De um Único NVMe PCIe Gen4 x4 (7,0 GB/s):** Piso físico mínimo = $\frac{140\text{ GB}}{7{,}0\text{ GB/s}} = \mathbf{20{,}0\text{ segundos}}$ apenas para leituras de disco (antes da desserialização de tensores ou cópias H2D!).
* **De RAID-0 4x Gen5 NVMe (~50 GB/s) ou *Linux Page Cache* Quente:** A leitura de disco cai para **0–2,8 segundos**.
* **Via PCIe Gen4 x16 para a GPU (~26 GB/s) vs. Gen5 x16 (~54 GB/s):** A transferência H2D leva **5,4 segundos** na Gen4 contra **2,6 segundos** na Gen5 — assumindo que *pinned memory* seja usada (`cudaMemcpy` não *pinned* estagna em torno de ~10–14 GB/s, inflando o H2D para **10–14 segundos**).
* Para *pods* de GPU *serverless*/com *autoscaling* (KEDA / Ray Serve), a geração do PCIe, o *striping* de NVMe e o cache quente no *host* ditam diretamente se o SLA de *cold-start* será de 5 segundos ou 45 segundos.

### 9.2 Transferências H2D / D2H no *KV-Cache Offloading* e *MoE*
Suponha que um motor de serviço de contexto longo faça *offload* de blocos do *KV Cache* para um modelo 70B com GQA (8 cabeças KV, 80 camadas, `head_dim=128`, BF16 $\implies$ **327,68 KB por *token***):
* Fazer *offload* ou restaurar um **contexto de 32.768 *tokens*** move $32.768 \times 327{,}68\text{ KB} = \mathbf{10{,}74\text{ GB}}$.
* Via **PCIe Gen4 x16 (~26 GB/s)**: leva **413 ms** (quase meio segundo de TTFT!).
* Via **PCIe Gen5 x16 (~54 GB/s)**: leva **199 ms**.
* Se o motor usar acidentalmente *buffers* não *pinned* no *host* ou sofrer saltos entre nós NUMA (*cross-NUMA*), a largura de banda efetiva cai para **~10 GB/s**, transformando essa restauração em **1,07 segundos** e parando o *loop* de *decode* da GPU se não houver sobreposição em uma *stream* de cópia assíncrona CUDA.
* Da mesma forma, ***MoE* com *CPU-offloading*** (transmitindo especialistas ativos da DDR5 para a GPU a cada *token*) é estritamente limitado pela largura de banda do PCIe: transmitir apenas 10 GB de pesos de especialistas ativos por *token* via PCIe Gen5 x16 limita a velocidade de *decode* a **<5,4 *tokens*/s** ($\sim 185\text{ ms/token}$), completamente independente de quão rápidos sejam os *Tensor Cores* da GPU.

### 9.3 *Hot Paths* no Lado da CPU (*Tokenization*, *Scheduling*, Processamento de *Logits*)
O *loop* de controle em Python/C++/Rust de um motor de inferência roda continuamente entre iterações da GPU:
* O mascaramento de vocabulário (por exemplo, *bitmask*/*logits* de um vocabulário de 128.256 *tokens* em FP32 = **512 KB** por requisição) cabe confortavelmente dentro da **cache L2/L3** de um único *core* (512 KB–32 MB) se armazenado de forma contígua.
* Contudo, um decodificador restrito por gramática mal projetado que persegue árvores de ponteiros espalhadas por >50 MB de objetos no *heap* cai fora da L3 em ***misses* de DDR5 de 80–100 ns**, multiplicando a latência da CPU por passo em 10x–50x e criando bolhas na linha do tempo da GPU.

---

## Navegação

* **Subir:** [Índice do Estágio 1](./README.md)
* **Próximo:** [02 — Modelos de Execução de Hardware](./02-hardware-execution-models.md)
