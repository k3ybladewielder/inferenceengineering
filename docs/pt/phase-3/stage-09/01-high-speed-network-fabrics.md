# 01 — Malhas de Rede de Alta Velocidade

> **Navegação:** [Índice do Estágio 9](./README.md) | **Próximo:** [02 — Arquitetura Desagregada *Prefill*/*Decode*](./02-disaggregated-prefill-decode-architecture.md)

Executar grandes modelos de IA através de muitos processadores gráficos exige mover quantidades enormes de dados entre chips e servidores em velocidades de microssegundos. Este documento explica as interconexões físicas, os protocolos de rede sem perdas (*lossless*) e os mecanismos de software *zero-copy* que mantêm a inferência multi-GPU rápida e previsível.

---

## Conceitos e Terminologia Principais

Cada componente de hardware, protocolo de rede e primitiva de software usado neste documento é definido abaixo em ordem de dependência:

### 1. Inferência de *LLM* e Métricas de Latência
* ***LLM* (*Large Language Model*) e Inferência:** Um modelo de IA treinado para prever texto um pedaço por vez; *inferência* é executar o modelo treinado para responder a *prompts* de usuários.
* ***Token*:** Uma pequena unidade de texto (aproximadamente três quartos de uma palavra em inglês) processada ou gerada pelo modelo.
* **Camada *Transformer*, Dimensão Oculta ($H$) e Tensor de Ativação:** *LLMs* modernos empilham dezenas de *camadas Transformer* idênticas (ex.: 80 camadas). Dentro de cada camada, todo *token* é representado como um vetor de $H$ números, e um *batch* desses vetores forma um *tensor de ativação* passado de uma operação para a próxima.
* ***FP16* (Ponto Flutuante de 16 bits):** Um formato numérico compacto usando 2 bytes por valor (metade do tamanho de *floats* padrão de 32 bits) para acelerar a matemática de IA e cortar o tráfego de memória/rede.
* ***Prefill* e *Decode* (Geração Autorregressiva):** A inferência tem duas fases. O *Prefill* processa todos os *tokens* do *prompt* de entrada do usuário em paralelo. O *Decode* então gera a saída um *token* por vez, alimentando cada *token* recém-criado de volta como entrada para o próximo passo (*autorregressivo*).
* ***KV Cache* (*Key-Value Cache*):** Vetores intermediários de atenção (*Keys* e *Values*) computados para cada *token* anterior e salvos na memória para que o modelo não precise recomputá-los a cada passo de *Decode*.
* ***TTFT*, *ITL*, *SLO* e *P99*:** ***TTFT* (*Time to First Token*)** é o atraso desde o envio de um *prompt* até a chegada do primeiro *token* de saída. ***ITL* (*Inter-Token Latency*)** é o atraso entre *tokens* consecutivos de saída durante o *Decode*. Um ***SLO* (*Service Level Objective*)** é uma meta estrita de latência, comumente medida no ***P99*** (o 99º percentil — significando que 99% das requisições devem terminar mais rápido que a meta).

### 2. Computação em GPU, Memória e Execução Multi-GPU
* **GPU, *SM*, *Tensor Core* e *HBM*:** Uma **GPU (*Graphics Processing Unit*)** executa milhares de operações em paralelo através de unidades de computação chamadas ***SMs* (*Streaming Multiprocessors*)**. Dentro de cada *SM*, ***Tensor Cores*** são circuitos especializados para multiplicação matricial rápida. ***HBM* (*High Bandwidth Memory*)** é memória empilhada ultrarrápida empacotada diretamente ao lado do chip da GPU.
* ***Compute-Bound* vs. *Memory-Bound* vs. *Communication-Bound*:** Uma carga de trabalho é *compute-bound* quando a velocidade aritmética limita o desempenho, *memory-bound* quando ler/escrever na *HBM* limita o desempenho, e *communication-bound* quando mover dados entre GPUs ou servidores limita o desempenho.
* ***Tensor Parallelism* (*TP*) e *Mixture-of-Experts* (*MoE*):** ***TP*** divide as matrizes de pesos de cada camada entre múltiplas GPUs para que computem partes de cada camada em paralelo. ***MoE*** roteia cada *token* para apenas algumas sub-redes especializadas ("*experts*") distribuídas entre diferentes GPUs.
* **Coletivas (`AllReduce`, `ReduceScatter`, `AllGather`, `AllToAll`):** Operações coordenadas de comunicação multi-GPU. `AllReduce` soma tensores parciais de cada GPU e devolve o total idêntico para todas as GPUs (frequentemente implementado como `ReduceScatter` — somando e dividindo *chunks* — seguido por `AllGather`, que coleta todos os *chunks*). `AllToAll` troca fatias distintas de dados entre cada par de GPUs.
* ***Disaggregated Prefill/Decode*:** Separar as fases de *Prefill* e *Decode* em *pools* diferentes de GPUs para que não interfiram entre si, transferindo o *KV Cache* computado do *pool* de *Prefill* para o *pool* de *Decode* pela rede.

### 3. Barramentos de Hardware, *PCIe* e Malhas Intra-Nó de GPU
* ***PCIe* (*Peripheral Component Interconnect Express*, *Gen5 x16*):** O barramento padrão de expansão de placa-mãe conectando CPUs, GPUs e placas de rede. Um *slot* *Gen5 x16* fornece 16 trilhas de alta velocidade (64 GB/s em cada direção, ou 128 GB/s bidirecionais).
* ***CPU Root Complex*, *NUMA*, *UPI*/*xGMI* e *IOMMU*:** O ***Root Complex*** é o bloco de hardware da CPU que gerencia o tráfego *PCIe*. Servidores multi-soquete usam ***NUMA* (*Non-Uniform Memory Access*)**, onde cada soquete de CPU tem ***Host DRAM* (*DDR5*)** local e conecta-se a outros soquetes sobre *links* ***UPI*** (Intel) ou ***xGMI*** (AMD). A ***IOMMU*** traduz endereços de memória de dispositivos em endereços físicos de *RAM*.
* ***TLP*, *BAR* / *BAR1*, *MMIO* e *ACS*:** Dispositivos *PCIe* comunicam-se usando ***TLPs* (*Transaction Layer Packets*)**. Uma GPU expõe sua *HBM* a outros dispositivos *PCIe* por meio de uma janela de memória chamada ***BAR1* (*Base Address Register 1*)**. ***MMIO* (*Memory-Mapped I/O*)** permite que o software escreva em registradores de controle de hardware como se fossem endereços normais de memória. ***ACS* (*Access Control Services*)** é um recurso de isolamento *PCIe* que força pacotes *peer-to-peer* de dispositivos a subirem até o *CPU Root Complex* para checagens de segurança — o que pode desacelerar severamente transferências GPU-para-*NIC* se deixado ativado.
* ***NVLink* (4.0 / 5.0) e *NVSwitch* (Gen3 / Gen4):** A interconexão proprietária de alta velocidade GPU-para-GPU da NVIDIA (muito mais rápida que *PCIe*). ***NVSwitch*** é um chip *switch* dedicado dentro de um servidor ou *rack* que conecta todas as GPUs diretamente entre si.
* **GB200 NVL72 e `NVLink C2C`:** Um sistema em escala de *rack* ligando 72 GPUs Blackwell através de chips *NVSwitch Gen4* em um único espaço de endereçamento de memória compartilhado, usando `NVLink C2C` (*chip-to-chip*) para conectar CPUs Grace e GPUs Blackwell.
* ***SHARP* (*Scalable Hierarchical Aggregation and Reduction Protocol*):** Lógica em hardware embutida dentro dos chips *NVSwitch* que soma tensores `AllReduce` em voo dentro do *switch*, cortando o tráfego de *link* pela metade.

### 4. Camada Física de Rede e Topologias de *Data Center*
* ***NIC* (*Network Interface Card*) e *Switch ASIC*:** Uma ***NIC*** é o adaptador de hardware (ex.: NVIDIA ConnectX) que conecta um servidor a uma rede. Um ***Switch ASIC*** é o chip de silício customizado dentro de um *switch* de rede que encaminha pacotes na velocidade do fio (*wire speed*).
* ***SerDes*, *PAM4*, *Line Rate*, *FEC* e *Goodput*:** ***SerDes*** (*Serializer/Deserializer*) converte dados paralelos *on-chip* em sinais seriais de alta velocidade sobre cobre ou fibra. ***PAM4*** codifica 2 bits por pulso elétrico/óptico. ***Line rate*** é a taxa física bruta de bits; ***FEC* (*Forward Error Correction*)** adiciona bits redundantes para que erros de bit sejam corrigidos sem reenviar pacotes; ***goodput*** é a taxa real utilizável de dados de aplicação restante após *FEC* e cabeçalhos de pacote.
* **Topologia *Leaf*/*Spine*, Topologia *Rail-Optimized*, *Bisection Bandwidth* e *Oversubscription*:** Grandes *clusters* usam duas camadas de *switches*: *switches* ***Leaf*** conectam-se diretamente aos servidores, e *switches* ***Spine*** interconectam os *switches* *Leaf*. Em uma **topologia *rail-optimized***, a *NIC* $i$ de cada servidor de 8 GPUs conecta-se ao *Leaf Switch* $i$ (*"Rail $i$"*), de modo que a GPU $i$ no Nó A conversa com a GPU $i$ no Nó B em um único salto de *switch* sem tocar os *switches* *Spine*. ***Bisection bandwidth*** é a largura de banda total através da divisão de pior caso de uma rede; ***oversubscription*** significa que *uplinks* do *Spine* têm menos largura de banda total que *downlinks* dos servidores.

### 5. Protocolos *Lossy* vs. *Lossless* (*TCP/IP*, *InfiniBand*, *RoCEv2*)
* ***TCP/IP*, *Sockets POSIX* (`send`/`recv`), *Syscall*, `sk_buff`, Interrupção e *DMA*:** ***TCP/IP*** é a pilha de rede padrão do sistema operacional. Aplicações usando ***sockets POSIX*** (`send`/`recv`) precisam fazer armadilha (*trap*) no *kernel* do SO (***syscall***), copiar dados para estruturas **`sk_buff`** do *kernel* e lidar com **interrupções** de CPU. ***DMA* (*Direct Memory Access*)** é a capacidade de hardware que permite que uma *NIC* leia ou escreva na memória diretamente sem a CPU copiar bytes.
* ***InfiniBand* (*IB* — *HDR*, *NDR*, *XDR*), *Virtual Lanes* (*VL*) e Controle de Fluxo Baseado em Créditos (`FCP`, `FCCL`, `CT`):** ***InfiniBand*** é uma malha de alto desempenho *lossless* (*HDR* = 200 Gbps, *NDR* = 400 Gbps, *XDR* = 800 Gbps). Os *links* são divididos em canais lógicos independentes chamados ***Virtual Lanes* (*VLs*)**. O **controle de fluxo baseado em créditos** previne estouro de *buffer*: o receptor anuncia créditos de *buffer* de 64 bytes disponíveis (`FCCL`) via ***Flow Control Packets* (`FCP`)** da camada de enlace, e o emissor rastreia créditos transmitidos (`CT`) e pausa antes de estourar o receptor.
* ***RoCEv2* (*RDMA over Converged Ethernet v2*), *UDP/IP*, *CoS*, *DSCP/TC*, *Go-Back-N*, *BDP* e *RTT*:** ***RoCEv2*** encapsula pacotes de transporte *InfiniBand* dentro de quadros Ethernet ***UDP/IP*** padrão (porta UDP 4791) para que o *RDMA* possa rodar em *switches* Ethernet. ***CoS*** (*Class of Service*) e ***DSCP/TC*** (*Traffic Class*) marcam pacotes por prioridade. A Ethernet padrão é *lossy* — se o *buffer* de um *switch* estourar, pacotes caem e *NICs* ConnectX disparam recuperação ***Go-Back-N***, descartando e reenviando janelas inteiras de pacotes em voo. ***RTT* (*Round-Trip Time*)** é o tempo para um sinal ir até o receptor e voltar; ***BDP* (*Bandwidth-Delay Product*)** é $\text{taxa do link} \times \text{RTT}$ (a quantidade de dados "em voo" no fio).
* ***PFC* (*Priority Flow Control* — IEEE 802.1Qbb), `XOFF`/`XON`, *HoL Blocking* e *PFC Deadlock*:** ***PFC*** torna a Ethernet *lossless* por fila de prioridade enviando um quadro `PAUSE` quando o *buffer* de um *switch* excede uma marca d'água **`XOFF`** (retomando abaixo de **`XON`**). Se um receptor lento pausar uma porta de *switch*, essa pausa pode cascatear para trás e travar fluxos saudáveis não relacionados (***Head-of-Line* / *HoL Blocking***), ou formar um congelamento cíclico (***PFC Deadlock***).
* ***ECN*, *WRED*, *DCQCN*, *CNP* e Fluxos *Elephant* vs. *Mice*:** ***ECN* (*Explicit Congestion Notification*)** permite que *switches* marquem cabeçalhos IP (`CE = 11`) quando filas crescem entre `K_min` e `K_max` (usando ***WRED***, *Weighted Random Early Detection*) *antes* que *buffers* estourem. O ***DCQCN*** usa essas marcas: a *NIC* receptora envia um ***CNP* (*Congestion Notification Packet*)** de volta à *NIC* emissora, que reduz sua taxa de transmissão em hardware antes que o *PFC* dispare. **Fluxos *Elephant*** são transferências em massa enormes (como *KV caches*), enquanto **fluxos *Mice*** são mensagens minúsculas críticas em latência.

### 6. Verbos *RDMA*, *Kernel-Bypass* e *GPUDirect RDMA*
* ***RDMA* (*Remote Direct Memory Access*) e *Kernel-Bypass*:** Um mecanismo que permite que a *NIC* de um servidor leia ou escreva diretamente na memória de outro servidor, contornando o *kernel* do SO (***kernel-bypass***) e a CPU remota em cada transferência.
* **`libibverbs`, *PD*, `ibv_reg_mr`, `ibv_reg_dmabuf_mr`, `mlock`/`pin_user_pages`, *MTT*, `lkey` e `rkey`:** `libibverbs` é a biblioteca padrão em C do Linux para *RDMA*. Um ***PD* (*Protection Domain*)** isola os recursos *RDMA* de um processo. O **registro de memória** (`ibv_reg_mr` ou `ibv_reg_dmabuf_mr`) fixa páginas de memória virtual na *RAM* física (`mlock` / `pin_user_pages`) para que o SO não possa movê-las, escreve o mapeamento virtual-para-físico na ***MTT* (*Memory Translation Table*)** da *NIC* e retorna uma **`lkey`** (autorizando *DMA* local da *NIC*) e uma **`rkey`** (compartilhada com pares remotos para autorizar acesso *RDMA* remoto).
* ***QP* (*SQ*, *RQ*), *CQ*, *WQE*, *CQE*, `ibv_post_send`, `ibv_post_recv`, `ibv_poll_cq`, *Doorbell* e *UAR*:** Um ***Queue Pair* (*QP*)** pareia um *ring buffer* de ***Send Queue* (*SQ*)** e ***Receive Queue* (*RQ*)**, e uma ***Completion Queue* (*CQ*)** registra operações finalizadas. O software escreve um ***WQE* (*Work Queue Element*)** descrevendo uma transferência na *SQ* (`ibv_post_send`) e toca o ***Doorbell*** da *NIC* via uma escrita *MMIO* na ***UAR* (*User Access Region*)**. A *NIC* executa a transferência *DMA* e escreve um ***CQE* (*Completion Queue Element*)** na *CQ*, que a aplicação verifica via `ibv_poll_cq`.
* **Verbos *One-Sided* vs. *Two-Sided* (`IBV_WR_SEND`, `RDMA_WRITE`, `RDMA_WRITE_WITH_IMM`, `RDMA_READ`) e *IBGDA*:** O `IBV_WR_SEND` *two-sided* consome um *buffer* de recebimento pré-postado (`ibv_post_recv`) no alvo. Os verbos *one-sided* `RDMA_WRITE` e `RDMA_READ` escrevem ou leem de um endereço remoto usando `rkey` com **zero envolvimento da CPU remota**; `RDMA_WRITE_WITH_IMM` adiciona um valor imediato de 32 bits entregue à *CQ* do alvo. ***IBGDA* (*InfiniBand GPUDirect Async*)** permite que *threads* de GPU construam *WQEs* e toquem *doorbells* da *NIC* diretamente sem a CPU *host*.
* ***GPUDirect RDMA* (*GDR*), *Host-Staged Bouncing*, `cudaMalloc`, `cudaMemcpy`, `nvidia-peermem` e `dma-buf`:** Sem *GDR*, transferir memória de GPU pela rede exige ***host-staged bouncing*** (`cudaMemcpy` da *HBM* da GPU para *Host DRAM*, depois *DMA* da *NIC*, e o inverso no receptor). O ***GDR*** usa `nvidia-peermem` ou `dma-buf` do Linux para expor os endereços *PCIe BAR1* da GPU para a *NIC*, para que a *NIC* faça *DMA* diretamente de e para a *HBM* da GPU.

---

## 1. Física das Interconexões e Sensibilidade de *LLMs*

Na inferência PyTorch em GPU única, a velocidade de execução é governada por quão rápido a GPU consegue multiplicar matrizes (*compute-bound* durante o *Prefill*) ou transmitir pesos do modelo da *HBM* para os *Tensor Cores* (*memory-bound* durante o *Decode*). A inferência distribuída de *LLMs* muda esse gargalo completamente: ela transforma a execução em GPU em um **problema de sistemas *communication-bound***.

Considere o que acontece em um modelo PyTorch usando *Tensor Parallelism* (`TP=8`) entre 8 GPUs. Cada camada *Transformer* divide suas matrizes de pesos de atenção e *MLP* entre as 8 GPUs, logo cada GPU computa um tensor parcial de saída de formato `[B, H]`. Antes que qualquer GPU possa executar o próximo *LayerNorm* ou conexão residual, todas as 8 GPUs devem somar seus tensores parciais `[B, H]` via uma coletiva `AllReduce` — uma barreira rígida de sincronização. Com 2 barreiras `AllReduce` por camada *Transformer*, um modelo de 80 camadas executa **160 barreiras de sincronização por *token* gerado**. Da mesma forma, modelos *Mixture-of-Experts* (*MoE*) executam duas coletivas `AllToAll` por camada para rotear *tokens* para *experts* em GPUs remotas, e *clusters* desagregados de *Prefill*/*Decode* precisam transferir mais de 10 GB de *KV Cache* entre servidores em milissegundos. Em todos os três casos, a interconexão de rede — e não o *Tensor Core* — dita o *Time to First Token* (*TTFT*) e a *Inter-Token Latency* (*ITL*).

Toda transferência de rede através de uma malha incorre em três componentes aditivos de latência:

$$T_{\text{transfer}}(B) = T_{\text{sw\_ctrl}} + T_{\text{wire}} + T_{\text{serialization}} = T_{\text{sw\_ctrl}} + \sum_{\text{hops}} t_{\text{hop}} + \frac{B}{\text{BW}_{\text{effective}}}$$

Onde:
* $T_{\text{sw\_ctrl}}$: *Overhead* de pilha de software, *driver* de *kernel* e submissão de *doorbell* — análogo ao *overhead* de despacho Python-para-C++ ao lançar muitos *kernels* *CUDA* minúsculos, exceto que aqui é o tempo gasto entregando um *buffer* para o hardware de rede (~10–40 µs para *sockets* *TCP/IP* do Linux; ~0.8–2.0 µs para verbos *RDMA* em espaço de usuário; ~0.1–0.5 µs para *load*/*store* iniciado pela GPU ou *IBGDA*).
* $t_{\text{hop}}$: Atraso físico de propagação (~5 ns/metro conforme pulsos de luz ou elétricos viajam por fibra/cobre) mais latência de *cut-through* do *Switch ASIC* (~100–250 ns por salto de *switch* *InfiniBand*; ~300–600 ns por salto de *switch* Ethernet para inspecionar cabeçalhos de pacotes e encaminhá-los).
* $\text{BW}_{\text{effective}}$: Largura de banda de serialização — a taxa física de linha multiplicada pela eficiência do protocolo (após subtrair bits de correção de erro *FEC*, cabeçalhos de enquadramento de pacotes e *overhead* *PCIe*). Empurrar $B$ bytes para o fio leva $B / \text{BW}_{\text{effective}}$ segundos.

### Por que *TCP/IP* Padrão Falha na Inferência Distribuída

Considere um passo de *Decode* autorregressivo em um modelo de 80 camadas com dimensão oculta $H = 8192$ em *batch size* $B = 32$ em *FP16* ($2\text{ bytes}$). Cada `AllReduce` troca um tensor de ativação de formato `[32, 8192]` contendo $32 \times 8192 \times 2 = 524,288\text{ bytes} = 512\text{ KB}$. Usando um algoritmo `ReduceScatter` + `AllGather` em anel, cada GPU efetivamente envia e recebe $\approx 2 \times 512\text{ KB}$ por barreira. Ao longo de 160 barreiras `AllReduce` por *token*:
* Sobre ***NVLink 4.0*** (450 GB/s unidirecional, <1 µs de latência): $160 \times (\sim 1.5\,\mu\text{s} + \frac{2 \times 512\text{ KB}}{450\text{ GB/s}}) \approx 0.6\text{ ms}$ de comunicação total por *token* gerado.
* Sobre ***TCP/IP 100GbE*** (~12 GB/s, ~25 µs de latência de *socket* de *kernel*, *jitter* de cópia da CPU): $160 \times (\sim 25\,\mu\text{s} + 85\,\mu\text{s}) \approx 17.6\text{ ms}$ — e com *jitter* *P99* de congestionamento/retransmissão *TCP*, a comunicação sozinha já excede um *SLO* inteiro de 30 ms de *ITL* antes mesmo de qualquer matemática matricial na GPU ser contada.

---

## 2. Malhas Intra-Nó: *NVLink* e *NVSwitch*

Dentro de um único servidor de GPU (ou domínio coerente em escala de *rack*), *NVLink* e *NVSwitch* da NVIDIA substituem o *PCIe* para comunicação GPU-para-GPU. O *PCIe* padrão é um barramento de placa-mãe de propósito geral projetado para conectar uma CPU a *SSDs*, placas de rede e GPUs; sua largura de banda unidirecional de 64 GB/s (*Gen5 x16*) é estreita demais para 160 barreiras `AllReduce` por *token*, e rotear tráfego GPU-para-GPU através de uma árvore *PCIe* introduz contenção. O *NVLink* resolve isso dando a cada GPU *links* seriais ponto a ponto dedicados de alta velocidade que contornam completamente a CPU e o barramento *PCIe*.

### Arquitetura em Nível de *Link* e Gerações

| Geração da Malha | Arquitetura da GPU | *Links* por GPU | Largura de Banda por *Link* (Bidirecional) | Largura de Banda Unidirecional Agregada / GPU | Largura de Banda Bidirecional Agregada / GPU | Silício de Comutação e Escala de Domínio |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| ***PCIe Gen5 x16*** *(Linha de Base)* | *Link* *host* H100 / B200 | 1 *slot* (16 trilhas) | 128 GB/s (64 GB/s cada direção) | 64 GB/s | 128 GB/s | *PCIe Switch* / *CPU Root Complex* |
| ***NVLink 4.0*** | *Hopper* (H100 / H200) | 18 *links* | 50 GB/s (25 GB/s cada direção) | **450 GB/s** | **900 GB/s** | ***NVSwitch Gen3*** (8 GPUs/nó, 7.2 TB/s agreg.) |
| ***NVLink 5.0*** | *Blackwell* (B200 / GB200) | 18 *links* | 100 GB/s (50 GB/s cada direção) | **900 GB/s** | **1,800 GB/s** | ***NVSwitch Gen4*** (até 72 GPUs em GB200 NVL72, 130 TB/s agreg.) |

### Topologia *All-to-All* do *NVSwitch* e *SHARP*

Em uma placa-base HGX H100 de 8 GPUs, as GPUs **não** são conectadas diretamente em uma malha ponto a ponto (o que dividiria os 18 *links* de forma desigual entre 7 pares, dando apenas ~2–3 *links* entre qualquer par de GPUs). Em vez disso, todos os 18 *links* *NVLink 4.0* de cada GPU conectam-se a **4 *ASICs NVSwitch Gen3*** (4–5 *links* por GPU para cada *switch*), criando uma malha *crossbar* não bloqueante:
1. ***Bisection Bandwidth* Não Bloqueante:** Qualquer GPU pode se comunicar com qualquer outra GPU a **450 GB/s unidirecional (900 GB/s bidirecional)** completos simultaneamente — rendendo 3.6 TB/s unidirecionais (7.2 TB/s bidirecionais) de *bisection bandwidth* através do domínio de 8 GPUs. Em termos de PyTorch, `torch.distributed.all_gather` ou `all_to_all` entre 8 GPUs experimenta largura de banda uniforme e livre de contenção, independentemente de qual GPU conversa com qual.
2. **Redução na Rede (*SHARP* — *Scalable Hierarchical Aggregation and Reduction Protocol*):** Em um `AllReduce` padrão baseado em anel (`ReduceScatter` + `AllGather`), cada GPU precisa enviar seu tensor parcial e depois receber os *chunks* somados, o que significa que cada byte atravessa a interconexão aproximadamente duas vezes. O *NVSwitch Gen3* e o *Gen4* eliminam essa segunda passagem embutindo unidades lógicas aritméticas (*ALUs*) diretamente dentro do silício do *switch*. Para `AllReduce` do *Tensor Parallelism*, cada GPU envia seu tensor parcial `[B, H]` uma vez para o *NVSwitch*; o *switch* soma os vetores em voo conforme os pacotes chegam e faz *multicast* do tensor final somado de volta — cortando o tráfego pelos *links* pela metade e reduzindo a latência da coletiva em ~30–40%.
3. ***NVLink 5.0* e Domínios Coerentes em Escala de *Rack* (GB200 NVL72):** O *Blackwell* dobra a sinalização *SerDes* por trilha para 200G *PAM4* (100 GB/s bidirecional por porta *NVLink 5.0*, **1,800 GB/s** por GPU). Em um *rack* NVL72, 18 bandejas de computação (72 GPUs B200) conectam-se via cartuchos de *backplane* passivo de cobre a 9 bandejas *NVSwitch*. Toda GPU compartilha um espaço de endereçamento de memória unificado (`NVLink C2C` + semântica de *load*/*store* GPU-para-GPU), de modo que um *kernel* *CUDA* na GPU 0 pode ler ou escrever diretamente um tensor na *HBM* da GPU 71 usando ponteiros de memória padrão — habilitando **TP=72 ou EP=72** completamente dentro da malha *NVLink* sem jamais empacotar dados em pacotes de rede *InfiniBand* ou Ethernet.

---

## 3. Malhas *Lossless* Inter-Nó: *InfiniBand* (*NDR* e *XDR*)

Uma vez que o paralelismo de modelo, o *Expert Parallelism* de *MoE* ou o transporte de *KV Cache* desagregado cruza fronteiras de servidor (além do nó de 8 GPUs ou *rack* NVL72 de 72 GPUs), o tráfego move-se para uma malha de rede comutada externa. O ***InfiniBand* (*IB*)** é construído desde a base como uma malha *lossless*, descarregada em hardware, projetada especificamente para computação de alto desempenho em vez de tráfego geral de escritório/internet.

### Taxas de Linha e Topologias de Servidor Multi-Trilho (*Multi-Rail*)

| Geração *InfiniBand* | Modulação e Largura de Trilha | *Line Rate* Bruto | *Goodput* Efetivo (após 256b/257b e cabeçalhos) | *NIC* Típica | Agregado do Nó de 8 GPUs (1 *NIC*/GPU) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***HDR*** | 4x 50G *PAM4* | 200 Gbps (25 GB/s) | ~23.5 GB/s | ConnectX-6 | 1.6 Tbps (200 GB/s) |
| ***NDR*** | 4x 100G *PAM4* | **400 Gbps (50 GB/s)** | **~46–48 GB/s** | ConnectX-7 | **3.2 Tbps (~380 GB/s)** |
| ***XDR*** | 4x 200G *PAM4* | **800 Gbps (100 GB/s)** | **~93–96 GB/s** | ConnectX-8 | **6.4 Tbps (~760 GB/s)** |

**Topologia *Rail-Optimized*:** Em *clusters* multi-nó de GPU, um servidor de 8 GPUs tem 8 *NICs*, onde a *NIC* $i$ compartilha um *switch* *PCIe Gen5* local com a GPU $i$. Se todas as 8 *NICs* se conectassem a um único *switch* *top-of-rack*, o tráfego inter-nó entre a GPU 0 no Nó A e a GPU 0 no Nó B competiria com todas as outras GPUs e frequentemente atravessaria *switches* *Spine* de camada superior. Em vez disso, em uma topologia *rail-optimized*, a *NIC* $i$ de cada servidor conecta-se ao ***Leaf Switch* $i$ (*Rail $i$*)**. Como resultado, transferências de mesmo *rank* — como envios estágio-a-estágio do *Pipeline Parallelism*, `AllReduce` entre nós no *rank* $i$ ou transferências de *KV cache* da GPU de *Prefill* $i$ para a GPU de *Decode* $i$ — atravessam **apenas um único *Leaf switch*** (1 salto, ~200 ns de latência de *switch*, zero *oversubscription* de *spine*). Tráfego entre *ranks* distintos ($i \to j$, como `AllToAll` de *MoE*) ou roteia pelos *switches* *Spine* ou permanece dentro do nó via *NVLink* antes de sair pelo trilho alvo.

### Controle de Fluxo Baseado em Créditos (Garantia *Lossless*)

Redes Ethernet padrão lidam com congestionamento deixando *buffers* de *switch* encherem e descartando silenciosamente pacotes em excesso, contando com o SO do emissor para notar o pacote faltante milissegundos depois e retransmiti-lo — um mecanismo que funciona bem para navegação na web, mas causa picos severos de latência de cauda quando 8 GPUs estão esperando por um `AllReduce` sincronizado. O *InfiniBand* **nunca descarta pacotes por estouro de *buffer***. Em vez disso, cada *link* físico é dividido em canais lógicos independentes (***Virtual Lanes*, *VLs***, ex.: VL0–VL7) que executam **controle de fluxo baseado em créditos** em hardware na Camada de Enlace de Dados:

1. **Alocação de Créditos de *Buffer*:** A porta do *switch* ou *NIC* a jusante divide seu *buffer* RX de entrada (*ingress*) para uma dada *VL* em **unidades de crédito** de 64 bytes. Suponha que o *buffer* RX armazene $C_{\text{max}} = 2048$ créditos ($128\text{ KB}$).
2. **Anúncio de `FCCL`:** Conforme o receptor drena pacotes do seu *buffer* RX, ele envia continuamente minúsculos ***Flow Control Packets* (`FCP`)** na camada de enlace a montante contendo `FCCL` (*Flow Control Credit Limit* = créditos acumulados processados + *buffer* disponível).
3. **Controle de Transmissão (*Gating*):** O emissor a montante mantém `CT` (*Credits Transmitted*). Antes de transmitir um pacote de $k$ unidades de 64 bytes, o hardware checa:
   $$CT + k \le FCCL$$
   Se a checagem falhar (significando que o *buffer* do receptor não tem espaço livre suficiente), a camada de enlace a montante **pausa a transmissão** naquela *VL* por microssegundos até que novas atualizações de `FCCL` cheguem — sem afetar outras *Virtual Lanes*.
4. **Por que Isso Importa para a Inferência:** Zero descartes de *buffer* significam zero retransmissões baseadas em *timeout*. No *RoCEv2* ou *TCP*, um único pacote *RDMA* de 4 KB descartado dispara um travamento de recuperação *Go-Back-N* (tipicamente 50–500 µs, ou milissegundos se um temporizador de hardware disparar), causando picos catastróficos de *ITL* *P99* entre GPUs sincronizadas esperando em uma barreira coletiva.

---

## 4. Malhas Ethernet Convergentes: *RoCEv2* e Ajuste de Congestionamento

Embora o *InfiniBand* entregue desempenho *lossless* determinístico pronto para uso, muitos provedores de nuvem e empresas padronizam em *switches* Ethernet por custo, diversidade de fornecedores e familiaridade operacional. O ***RoCEv2* (*RDMA over Converged Ethernet v2*)** preenche essa lacuna encapsulando a camada de transporte *InfiniBand* dentro de pacotes *UDP/IP* padrão (`UDP destination port 4791`), permitindo *RDMA* sobre *switches* Ethernet *spine-leaf* L3 comuns:

```text
+-------------+-----------+-----------+----------------------+-------------+------+-----+
| Ethernet L2 |  IPv4/L3  | UDP (L4)  |  IB BTH / RETH / Imm |  Payload    | ICRC | FCS |
|  (14-18 B)  |  (20 B)   |  (8 B)    |     (12 - 28 B)      | (até 4KB)   |(4 B) |(4 B)|
+-------------+-----------+-----------+----------------------+-------------+------+-----+
```

Como a Ethernet padrão é inerentemente ***lossy*** (*switches* descartam pacotes quando filas de saída enchem), rodar *RoCEv2* sem ajuste colapsa o desempenho: *NICs* ConnectX recorrem por padrão à retransmissão ***Go-Back-N*** na perda de pacotes, descartando janelas inteiras de pacotes em voo mesmo que apenas um único pacote de 4 KB tenha sido perdido. Alcançar latência de cauda estilo *InfiniBand* no *RoCEv2* requer ajuste estritamente coordenado de ***PFC* + *ECN* + *DCQCN*** — combinando um freio de emergência (*PFC*) com um controle de cruzeiro adaptativo (*ECN* + *DCQCN*).

### 1. *PFC* (*Priority Flow Control* — IEEE 802.1Qbb)

O *PFC* fornece ausência de perdas em nível de *link* por Classe de Tráfego (fila *CoS*, tipicamente Fila 3 ou 4 reservada para *RDMA*), agindo como um freio de emergência quando o *buffer* de um *switch* está prestes a estourar:
* Cada porta de entrada (*ingress*) do *switch* mantém uma marca d'água `XOFF` e uma marca d'água `XON` dentro de seu *pool* de *buffer* compartilhado.
* Quando a profundidade da fila excede `XOFF`, o *switch* transmite um quadro Ethernet ***PFC PAUSE*** a montante especificando os quanta de pausa (até 65.535 *bit-times*) apenas para aquela prioridade *CoS* específica — deixando filas *TCP*/*SSH*/controle sem pausa. Uma vez que a fila drene abaixo de `XON`, a transmissão é retomada.
* **Requisito de Dimensionamento de Folga (*Headroom*):** `Buffer_Size - XOFF` deve exceder o ***Bandwidth-Delay Product* (*BDP*)** do *link* mais o tempo de reação do *pipeline* do *switch*/*NIC* para que bytes em voo já no fio quando `PAUSE` é enviado não estourem o *buffer*. A 400 Gbps através de um *link* de fibra de 100 m (~500 ns *RTT* + ~300 ns reação do *ASIC* = ~800 ns), os bytes em voo são $50\text{ GB/s} \times 800\text{ ns} = 40\text{ KB}$, exigindo ~100–150 KB de *headroom* por porta.
* **Modos de Falha do *PFC*:** Como o *PFC* paralisa *todos* os fluxos em uma fila de prioridade em uma dada porta, depender dele durante o tráfego normal causa severos danos colaterais:
  * ***Head-of-Line* (*HoL*) *Blocking* / Propagação de Congestionamento:** Um receptor lento (ex.: uma GPU de *Decode* travada) pausa sua porta no *leaf switch*; o *leaf switch* enche e pausa a porta do *spine*; o *spine* pausa nós de *Prefill* saudáveis e não relacionados compartilhando aquela fila *CoS*.
  * ***PFC Deadlock*:** Dependências cíclicas de *buffer* através de laços *spine-leaf* congelam permanentemente todo o tráfego naquela classe de prioridade.

### 2. *ECN* (*Explicit Congestion Notification*) e *DCQCN*

Para impedir que o *PFC* dispare durante a operação normal, o ***DCQCN* (*Data Center Quantized Congestion Notification*)** estrangula emissores *proativamente* usando *ECN* — agindo como controle de cruzeiro adaptativo antes que o *buffer* alcance `XOFF`:

```text
Profundidade da Fila de Ingress/Egress do Switch:
0 --------[ K_min ]--------[ K_max ]--------[ PFC_XOFF ]--------[ Buffer Drop ]
             |                |                   |
        Marcação ECN      Marcação 100%       PAUSE Rígido
        Probabilística         ECN          (Último Recurso)
```

1. **Marcação no *Switch* (*WRED* + *ECN*):** Quando a ocupação da fila de saída fica entre `K_min` e `K_max`, o *switch* marca aleatoriamente o campo *ECN* do cabeçalho IP para `CE = 11` (*Congestion Experienced*) com probabilidade escalando linearmente até `P_max` (tipicamente 10–20%); acima de `K_max`, 100% dos pacotes são marcados. Crucialmente, `K_max < PFC_XOFF` para que a sinalização de congestionamento ocorra bem antes de qualquer quadro de pausa ser necessário!
2. **Notificação do Receptor (*CNP*):** Quando a *NIC* de destino vê `CE = 11`, ela gera um ***CNP* (*Congestion Notification Packet*)** de volta para a *NIC* de origem (limitado em taxa a um *CNP* por fluxo a cada ex. 50 µs para evitar tempestades de controle).
3. **Limitação de Taxa em Hardware na *NIC* Emissora:** O hardware da *NIC* de origem corta imediatamente a taxa de injeção do *Queue Pair* multiplicativamente (redução ponderada por $\alpha$) e recupera gradualmente a taxa via um temporizador interno + contador de bytes (*Additive Increase*) — tudo em hardware na *NIC* sem acordar a CPU.
4. **Imperativo de Ajuste para Inferência de *LLM*:** Transferências desagregadas de *KV cache* são *fluxos elephant* (rajadas de 100 MB–10 GB a 400 Gbps que saturam facilmente *buffers* de *switch*), enquanto `AllToAll` de *MoE* e metadados de controle são *fluxos mice* (mensagens minúsculas e críticas em latência). Uma implantação adequada de *RoCEv2* separa controle *RDMA*/coletivas pequenas em um *DSCP*/*TC* distinto das transferências em massa de *KV*, ou configura limiares agressivos de `K_min`/`K_max` (~5–15% do *buffer*) para que o *DCQCN* convirja antes que pausas *PFC* cascateiem e travem fluxos *mice*.

---

## 5. Verbos *RDMA* e *Kernel-Bypass* *Zero-Copy* (`libibverbs`)

Na rede padrão Python/PyTorch sobre *sockets POSIX* (`send`/`recv`), toda transferência faz armadilha no *kernel* do SO via *syscall*, copia os bytes do tensor através de estruturas `sk_buff` do *kernel*, atravessa a pilha *TCP/IP* executada na CPU (computando *checksums* e gerenciando janelas de congestionamento), adquire *locks* de *socket* e dispara interrupções de hardware na CPU receptora. O ***RDMA*** elimina todo esse imposto de software separando o **Plano de Controle** (configuração lenta, mediada pelo *kernel*) do **Plano de Dados** (execução rápida, acesso 100% em espaço de usuário ao hardware).

### Caminho de Controle (Configurado Uma Vez, Não por Requisição)

1. **`ibv_open_device` / `ibv_alloc_pd`:** Abre a *NIC* ConnectX e aloca um *Protection Domain* (`PD`) isolando recursos para este processo.
2. **`ibv_reg_mr` (Registro de Memória):** Fixa páginas de memória virtual (`mlock` / `pin_user_pages`) para que o gerenciador de memória virtual do SO não possa fazer *swap* ou realocá-las enquanto a *NIC* as lê, programa a tradução de endereço virtual-para-físico na ***MTT* (*Memory Translation Table*)** da *NIC* e retorna:
   * `lkey` (*Local Key*): Autoriza a *NIC* local a ler/escrever via *DMA* neste *buffer*.
   * `rkey` (*Remote Key*): Compartilhada *out-of-band* com pares remotos para autorizar acesso *RDMA* *one-sided*.
3. **`ibv_create_cq` e `ibv_create_qp`:** Aloca *ring buffers* mapeados em memória na *RAM* de espaço de usuário (ou memória da GPU) que tanto a aplicação quanto o hardware da *NIC* podem ler/escrever diretamente:
   * ***SQ* (*Send Queue*)** e ***RQ* (*Receive Queue*)** formando um ***Queue Pair* (`QP`)**.
   * ***CQ* (*Completion Queue*)** onde a *NIC* escreve entradas de status de conclusão.

### Caminho de Dados (*Kernel Bypass* *Zero-Copy*)

Uma vez que o `QP` transiciona para `IBV_QPS_RTS` (*Ready to Send*), o *kernel* do SO **nunca é invocado** durante transferências de dados — semelhante a como uma *CUDA stream* pré-alocada permite que o PyTorch enfileire trabalho de GPU assincronamente sem intervenção do SO:

1. A aplicação em espaço de usuário (ou *thread* da GPU via *IBGDA*) constrói um ***WQE* (*Work Queue Element*)** — um pequeno descritor especificando `[opcode, local_addr, length, lkey, remote_addr, rkey]` — diretamente no *ring buffer* da *SQ*.
2. A aplicação chama `ibv_post_send()`, que escreve o *WQE* e toca o ***Doorbell*** da *NIC* via uma única escrita *PCIe MMIO* não cacheada na página *BAR* `UAR` (*User Access Region*) da *NIC* — notificando o hardware da *NIC* de que há novo trabalho pronto.
3. O motor de *DMA* em hardware da *NIC* lê o *WQE*, busca a carga útil do tensor diretamente da memória via `lkey`, empacota-a e transmite-a no fio.
4. Ao receber o `ACK` de hardware, a *NIC* faz *DMA* de um ***CQE* (*Completion Queue Element*)** de 64 bytes para a `CQ`. A aplicação faz *polling* de `ibv_poll_cq()` em espaço de usuário com zero interrupções do SO.

### Verbos *One-Sided* vs. *Two-Sided*

| *Opcode* do Verbo (`ibv_post_send`) | Semântica | Envolvimento da CPU Alvo | Caso de Uso Primário na Inferência |
| :--- | :--- | :--- | :--- |
| **`IBV_WR_SEND`** | *Two-sided*: consome um *WQE* pré-postado da `RQ` do alvo. | Alvo deve pré-postar `ibv_post_recv` e fazer *poll* da `CQ`. | Mensagens de controle, troca de metadados (`rkey` / listas de blocos). |
| **`IBV_WR_RDMA_WRITE`** | *One-sided*: escreve diretamente no endereço virtual remoto usando `rkey`. | **Zero** (CPU/GPU alvo completamente alheia até fazer *poll* de *flag*). | *Streaming* de blocos de *KV cache*; *dispatch* de *tokens* *DeepEP*/*NVSHMEM*. |
| **`IBV_WR_RDMA_WRITE_WITH_IMM`** | Escrita *one-sided* + entrega um valor `imm_data` de 32 bits na `CQ` do alvo (consome 1 entrada da `RQ`). | Mínimo (alvo faz *poll* da `CQ` para saber *qual* camada/requisição concluiu). | Notificações de conclusão de transferência de *KV* por camada. |
| **`IBV_WR_RDMA_READ`** | *One-sided*: puxa dados de endereço remoto usando `rkey` para *buffer* local. | **Zero** no lado remoto. | Recuperação de *KV cache* baseada em *pull* do *Mooncake* / *staging* de *Prefill*. |

---

## 6. *GPUDirect RDMA* (*GDR*)

Mesmo com *RDMA* *kernel-bypass*, uma transferência PyTorch multi-nó ingênua ainda bate em uma parede se a *NIC* só conseguir acessar a *RAM* da CPU *Host*. Sem *GPUDirect RDMA*, enviar um tensor da GPU 0 no Nó A para a GPU 0 no Nó B exige ***host-staged bouncing***:
1. `cudaMemcpyDeviceToHost` copia o tensor da *HBM* da GPU através do barramento *PCIe* para a *Host DRAM* *pinned*.
2. A *NIC* do Nó A faz *DMA* do tensor da *Host DRAM* de volta através do *PCIe* e para fora no fio da rede.
3. A *NIC* do Nó B faz *DMA* do tensor entrante através do *PCIe* para a *Host DRAM* do Nó B.
4. `cudaMemcpyHostToDevice` copia da *Host DRAM* do Nó B através do *PCIe* para a *HBM* da GPU do Nó B.

Isso desperdiça **2x idas e vindas *PCIe***, satura a escassa largura de banda da memória *DDR5* do *host* (apenas ~200–400 GB/s compartilhados entre todas as 8 GPUs e CPUs) e injeta coerência de *cache* da CPU *host* e latência de sincronização `cudaMemcpy`.

### Mecânica de Hardware do *GPUDirect RDMA*

O ***GPUDirect RDMA*** elimina completamente a *Host DRAM* do caminho de dados permitindo que o motor *PCIe DMA* da *NIC* ConnectX leia e escreva diretamente na ***HBM* da GPU** através da abertura ***BAR1* (*Base Address Register 1*)** *PCIe* da GPU — uma janela de endereços do barramento *PCIe* mapeada diretamente para a *HBM* da GPU:

1. **Mapeamento de Memória (`nvidia-peermem` ou `dma-buf` do Linux):** Quando `ibv_reg_mr` (ou `ibv_reg_dmabuf_mr` em *kernels* Linux modernos $\ge 5.12$ sem `nvidia-peermem` fora da árvore) é chamado em um ponteiro `cudaMalloc` (como um `torch.Tensor.data_ptr()`), o *driver* de *kernel* NVIDIA expõe os endereços físicos de barramento *PCIe BAR1* que respaldam aquelas páginas de *HBM* da GPU para o *driver* central *InfiniBand*, que os programa na *MTT* da *NIC*.
2. **Topologia *PCIe Peer-to-Peer* (*P2P*) (Detalhe Crítico de Hardware):**
   * **Ótima (*PCIe Switch* Único):** A GPU $i$ e a *NIC* $i$ ficam abaixo do **mesmo *PCIe Gen5 Switch*** (ex.: Broadcom PEX89000). Quando a *NIC* $i$ emite um *TLP* de Leitura/Escrita de Memória *PCIe* mirando o endereço *BAR1* da GPU $i$, o *PCIe Switch* roteia o *TLP* diretamente entre suas portas a jusante — **nunca tocando o *CPU Root Complex* ou a *Host DRAM***. Largura de banda *P2P* *PCIe Gen5* completa de ~55–60 GB/s é alcançada com ~1.5 µs de latência.
   * **Subótima (*Root Complex* / Entre Soquetes):** Se a *NIC* e a GPU ficarem em *CPU PCIe Root Complexes* diferentes (ou soquetes *NUMA* diferentes), os *TLPs* *P2P* precisam atravessar o *CPU Root Complex* e a malha inter-soquete *UPI*/*xGMI*. Muitos servidores de CPU degradam o *throughput* *P2P* em 30–70% entre *Root Complexes*, e o ***PCIe ACS* (*Access Control Services*)** deve ser desabilitado na *BIOS*/*kernel* (`pci=realloc`, `setpci`) — caso contrário o *ACS* força cada *TLP P2P* a subir até o *CPU Root Complex* para checagens da *IOMMU*, aleijando silenciosamente a largura de banda do *GDR*.


```mermaid
flowchart TD
    subgraph HostStaged["Caminho TCP/IP Host-Staged (4 Saltos PCIe/Memória + Kernel)"]
        direction TB
        HA_GPU["Nó A: GPU 0 HBM"] -->|"1. cudaMemcpy D2H (PCIe)"| HA_RAM["Nó A: Host DRAM + Kernel sk_buff"]
        HA_RAM -->|"2. Pilha TCP da CPU + NIC DMA (PCIe)"| HA_NIC["Nó A: NIC"]
        HA_NIC -->|"3. Fio Ethernet / TCP"| HB_NIC["Nó B: NIC"]
        HB_NIC -->|"4. NIC DMA + Kernel sk_buff (PCIe)"| HB_RAM["Nó B: Host DRAM"]
        HB_RAM -->|"5. cudaMemcpy H2D (PCIe)"| HB_GPU["Nó B: GPU 0 HBM"]
    end

    subgraph GDRPath["Caminho GPUDirect RDMA (P2P Direto via PCIe Switch, Zero Cópia no Host)"]
        direction TB
        GA_GPU["Nó A: GPU 0 HBM (Mapeada em BAR1)"] <-->|"1. DMA P2P Direto via PCIe Switch"| GA_NIC["Nó A: NIC ConnectX (MTT -> BAR1)"]
        GA_NIC -->|"2. Fio Lossless IB / RoCEv2 (RDMA Write)"| GB_NIC["Nó B: NIC ConnectX (MTT -> BAR1)"]
        GB_NIC <-->|"3. DMA P2P Direto via PCIe Switch"| GB_GPU["Nó B: GPU 0 HBM (Mapeada em BAR1)"]
    end
```

### Rastro Ponta a Ponta de uma Escrita *GPUDirect RDMA*

A sequência a seguir traça um `IBV_WR_RDMA_WRITE_WITH_IMM` *zero-copy* transferindo um tensor de *KV cache* diretamente da *HBM* da GPU 0 no Nó A para a *HBM* da GPU 0 no Nó B:

```mermaid
sequenceDiagram
    autonumber
    participant GPUA as "Nó A GPU 0 HBM"
    participant CPUA as "Nó A Processo User-Space"
    participant NICA as "Nó A NIC ConnectX"
    participant Fabric as "Switch IB / RoCEv2"
    participant NICB as "Nó B NIC ConnectX"
    participant CPUB as "Nó B Processo User-Space"
    participant GPUB as "Nó B GPU 0 HBM"

    Note over GPUA,GPUB: Configuração do Plano de Controle (Executada Uma Vez na Inicialização do Engine)
    CPUB->>GPUB: cudaMalloc(kv_arena)
    CPUB->>NICB: ibv_reg_dmabuf_mr(kv_arena) -> retorna rkey e mapeamento BAR1 MTT
    CPUB->>CPUA: Trocar metadados (remote_va, rkey, qpn) via TCP/gRPC
    CPUA->>GPUA: cudaMalloc(kv_src)
    CPUA->>NICA: ibv_reg_dmabuf_mr(kv_src) -> retorna lkey e mapeamento BAR1 MTT
    CPUB->>NICB: ibv_post_recv() para capturar notificação imediata de 32 bits

    Note over GPUA,GPUB: Caminho Quente de Dados (Zero Chamadas de Kernel, Zero Cópias em Host DRAM)
    CPUA->>NICA: ibv_post_send(IBV_WR_RDMA_WRITE_WITH_IMM, lkey, remote_va, rkey, imm=layer_id)
    CPUA->>NICA: Escrever WQE na SQ + Tocar Doorbell via PCIe MMIO BAR
    NICA->>GPUA: Leitura DMA P2P via PCIe Switch diretamente da abertura BAR1 HBM
    GPUA-->>NICA: Retornar TLPs da carga útil do tensor
    NICA->>Fabric: Transmitir pacotes RDMA Write (IB BTH + RETH + Payload)
    Fabric->>NICB: Encaminhamento cut-through (baseado em créditos ou marcado com ECN)
    NICB->>GPUB: Escrita DMA P2P via PCIe Switch diretamente para BAR1 HBM do Nó B
    NICB->>CPUB: Escrever CQE com imm_data=layer_id na CQ do Nó B
    NICB->>Fabric: Enviar pacote hardware RDMA ACK
    Fabric->>NICA: Entregar ACK
    NICA->>CPUA: Escrever Send CQE na CQ do Nó A
    CPUB->>NICB: ibv_poll_cq() detecta layer_id completo -> desbloquear kernel de Decode
```

---

> **Navegação:** [Índice do Estágio 9](./README.md) | **Próximo:** [02 — Arquitetura Desagregada *Prefill*/*Decode*](./02-disaggregated-prefill-decode-architecture.md)