# 05. Comunicação Coletiva (*NCCL*)

[Anterior: Paralelismo Especializado (*EP* e *SP*)](./04-specialized-parallelism-ep-and-sp.md) | [Índice do Estágio 7](./README.md) | [Syllabus Completo](../../syllabus.md)

Dividir um modelo entre múltiplas GPUs significa que esses chips precisam trocar constantemente resultados parciais por fios e *switches*. Este guia detalha a física da comunicação GPU-para-GPU, a movimentação exata de dados de cada operação coletiva e por que a fiação do hardware dita qual estratégia de paralelismo funciona em produção.

---

## Conceitos e Terminologia Principais

Cada componente de hardware, protocolo de rede e primitiva de comunicação coletiva referenciada neste documento é definida abaixo em ordem de dependência:

* ***Rank* ($N$ *Ranks*), Tensor, *BF16*, *HBM* e *SM*:** Um ***rank*** é um processo de GPU individual em um grupo de $N$ GPUs participantes. Um **tensor** é um *array* multidimensional de números (aqui armazenado em ***BF16***, 2 bytes por número). ***HBM*** (*High-Bandwidth Memory*) é a memória rápida no pacote da GPU; um ***SM*** (*Streaming Multiprocessor*) é um *cluster* de núcleos de computação da GPU.
* ***Prefill*, *Decode* e *ITL*:** O ***Prefill*** processa o *prompt* em paralelo (movendo grandes tensores na escala de megabytes); o ***Decode*** gera um *token* por vez (movendo tensores minúsculos na escala de kilobytes); ***ITL*** (*Inter-Token Latency*) é o tempo real entre *tokens* consecutivos gerados.
* ***Egress*, *Ingress* e Largura de Banda Unidirecional vs. Bidirecional:** ***Egress*** são dados saindo de uma GPU; ***ingress*** são dados chegando a uma GPU. **Largura de banda unidirecional** ($BW_{\text{link}}$, em GB/s) é a taxa de transferência em uma direção; **largura de banda bidirecional** é envio + recebimento combinados.
* **Modelo de Desempenho de *Hockney* $\alpha\text{--}\beta$ ($\alpha_{\text{lat}}, k_{\text{steps}}, V_{\text{link}}$):** Modela o tempo de comunicação como $k_{\text{steps}} \cdot \alpha_{\text{lat}} + V_{\text{link}} / BW_{\text{link}}$, separando mensagens pequenas ***latency-bound*** (governadas pela latência de *handshake* por salto $\alpha_{\text{lat}}$ e pela contagem sequencial de passos $k_{\text{steps}}$) de mensagens grandes ***bandwidth-bound*** (governadas pelos bytes transmitidos $V_{\text{link}}$ divididos por $BW_{\text{link}}$).
* ***NCCL* e Primitivas Coletivas (`ReduceScatter`, `AllGather`, `AllReduce`, `AllToAll`, `Broadcast`):** A ***NCCL*** (*NVIDIA Collective Communications Library*) coordena trocas de dados multi-GPU:
  * **`ReduceScatter`**: Soma tensores elemento a elemento entre todos os $N$ *ranks* e deixa cada *rank* $r$ apenas com sua fatia única reduzida de $1/N$.
  * **`AllGather`**: Coleta fatias únicas de $1/N$ de todos os *ranks* para que cada *rank* mantenha o tensor completo concatenado.
  * **`AllReduce`**: Soma tensores entre todos os $N$ *ranks* e entrega a cada *rank* a soma completa (*Ring* `AllReduce` ótimo em largura de banda = `ReduceScatter` + `AllGather`).
  * **`AllToAll` (e `AllToAllv`)**: Troca personalizada onde cada *rank* envia um *chunk* distinto para cada outro *rank* (`AllToAllv` suporta tamanhos de *chunk* variáveis), com zero matemática de redução.
  * **`Broadcast`**: Copia um tensor de um *rank* raiz para todos os outros $N-1$ *ranks*.
* ***Algorithm Bandwidth* (`algbw`) vs. *Bus Bandwidth* (`busbw`):** **`algbw`** ($S / t$) divide o tamanho do tensor pelo tempo decorrido; **`busbw`** escala `algbw` por $2\frac{N-1}{N}$ (para `AllReduce`) para refletir os bytes reais movidos no *link*, permitindo comparação justa contra a largura de banda bruta do hardware.
* ***Full Bisection Bandwidth*, *Root Complex* e *NUMA* (*QPI*/*UPI*):** ***Full bisection bandwidth*** significa que qualquer metade das GPUs pode conversar com a outra metade simultaneamente na velocidade total do *link*. Um ***PCIe root complex*** conecta *slots* *PCIe* da placa-mãe a uma CPU; ***NUMA*** (*Non-Uniform Memory Access*) sobre ***QPI*/*UPI*** refere-se a *links* mais lentos entre soquetes ligando duas CPUs em uma mesma placa de servidor.
* **Algoritmos *NCCL* (*Ring*, *Double Binary Tree*, *NVLS* / *SHARP*):** ***Ring*** passa *chunks* sequencialmente ao redor de um laço ($2(N-1)$ passos para `AllReduce`), ótimo para mensagens grandes. ***Double Binary Tree*** usa duas árvores geradoras complementares ($2\log_2 N$ passos), ótimo para mensagens pequenas e *clusters* multi-nó. ***NVLS* (*NVLink SHARP*)** usa ***ALUs*** (*Arithmetic Logic Units*) ***SHARP*** (*Scalable Hierarchical Aggregation and Reduction Protocol*) dentro de ***ASICs* *NVSwitch*** (*chips* de *switch* customizados) para somar vetores em voo e fazer ***multicast*** (envio simultâneo um-para-muitos) do resultado em 1 salto.
* **`AllReduce` *P2P* *Oneshot* / *Twoshot* e `cudaIpcMemHandle`:** *Kernels* de GPU customizados (em vLLM / TRT-LLM) que contornam a *NCCL* para tensores minúsculos de *decode* mapeando *buffers* de pares via **`cudaIpcMemHandle`** (*CUDA Inter-Process Communication*) para que um único *kernel* de *SM* leia pares diretamente sobre *NVLink*.
* **Protocolos *NCCL* (*LL*, *LL128*, *Simple*):** ***LL*** (*Low Latency*) empacota 4B de dados + 4B de *flag* de *polling* em escritas atômicas de 8B (50% de eficiência do *link*, menor latência); ***LL128*** empacota 120B de dados + 8B de *flag* em pacotes de 128B (93.75% de eficiência); ***Simple*** envia *chunks* completos com uma ***memory fence*** separada (barreira de ordenação) para ~100% de eficiência em tensores grandes.
* **Malhas de Interconexão (*PCIe*, *NVLink*, *InfiniBand NDR*, *GPUDirect RDMA*, *RoCEv2*):** ***PCIe Gen4/Gen5 x16*** são trilhas padrão de placa-mãe. ***NVLink 4.0/5.0 + NVSwitch*** são malhas ultrarrápidas intra-nó entre GPUs (dentro de servidores SXM/HGX/DGX, até 72 GPUs no Blackwell NVL72). ***InfiniBand* (*IB*) *NDR* (400 Gbps)** usa ***GPUDirect RDMA*** para que uma ***NIC*** (*Network Interface Card*) leia/escreva na *HBM* da GPU diretamente entre nós. ***RoCEv2* (400 GbE)** é *RDMA* sobre Ethernet, sensível a ***ECN*** (*Explicit Congestion Notification*) e ***PFC*** (*Priority Flow Control*) sob rajadas de `AllToAll`.
* **Estratégias de Paralelismo (*TP*, *PP*, *DP*, *EP*, *SP*):** ***TP*** (*Tensor Parallelism*), ***PP*** (*Pipeline Parallelism*), ***DP*** (*Data Parallelism*), ***EP*** (*Expert Parallelism*) e ***SP*** (*Sequence Parallelism*) são os padrões de divisão de modelos multi-GPU abordados nos Tópicos 3–4.

---

## 1. A Física das Coletivas Distribuídas: Modelo de *Hockney*

Toda operação coletiva entre $N$ GPUs movendo um tensor de tamanho $S$ bytes é limitada por dois parâmetros físicos fundamentais (o **modelo de desempenho de *Hockney* $\alpha\text{--}\beta$**):
$$T_{\text{comm}}(S, N) = k_{\text{steps}}(N) \cdot \alpha_{\text{lat}} + \frac{V_{\text{link}}(S, N)}{BW_{\text{link}}}$$
onde:
* **$\alpha_{\text{lat}}$ (Latência por salto):** Lançamento de *kernel* + sincronização + propagação no fio + latência de *handshake* de protocolo ($\sim 1\text{--}3\,\mu\text{s}$ sobre *NVLink*, $\sim 5\text{--}15\,\mu\text{s}$ sobre *PCIe* ou *InfiniBand RDMA*).
* **$BW_{\text{link}}$ (Largura de banda unidirecional por GPU):** Largura de banda efetiva de carga útil por *rank* ($25\text{--}50\text{ GB/s}$ *PCIe*, $450\text{ GB/s}$ *NVLink 4.0*, $50\text{ GB/s}$ *IB NDR*).
* **$k_{\text{steps}}(N)$:** Número de passos sequenciais de comunicação (governa o ***decode* *latency-bound* de mensagens pequenas**, ex.: $S = 16\text{ KB}$).
* **$V_{\text{link}}(S, N)$:** Total de bytes transmitidos por cada GPU sobre seu *link* de *egress* (governa o ***prefill* / `AllToAll` *bandwidth-bound* de mensagens grandes**, ex.: $S = 128\text{ MB}$).

Entender a divisão exata entre coletivas ***latency-bound* ($S \to \text{KB}$)** e ***bandwidth-bound* ($S \to \text{MB}$)** explica quase todos os gargalos de *serving* distribuído de *LLMs*. Assim como baixar uma resposta JSON de 1 KB de uma API é dominado pelo tempo de ida e volta de *handshake* da rede ($\alpha_{\text{lat}}$) enquanto baixar um *dataset* de 10 GB é dominado pela velocidade do *link* ($BW_{\text{link}}$), um minúsculo `AllReduce` de *decode* de $16\text{ KB}$ gasta quase todo o seu tempo em $k_{\text{steps}} \cdot \alpha_{\text{lat}}$, enquanto um `AllReduce` de *prefill* de $128\text{ MB}$ gasta quase todo o seu tempo em $V_{\text{link}} / BW_{\text{link}}$. Pense em enviar uma carta de página única versus despachar um contêiner de carga de 10 toneladas: o tempo de entrega da carta é dominado pelo manuseio postal fixo e saltos de roteamento ($k_{\text{steps}} \cdot \alpha_{\text{lat}}$), enquanto o tempo do contêiner é dominado pela capacidade da rodovia ($V_{\text{link}} / BW_{\text{link}}$). No PyTorch `torch.distributed`, chamar `dist.all_reduce` durante o *decode* move um tensor minúsculo de `16 KB` (uma carta), enquanto chamá-lo durante um *prefill* de contexto longo move dezenas de megabytes (um contêiner de carga).

---

## 2. Primitivas *NCCL* e Fórmulas Exatas de Movimentação de Dados

Seja $N$ o número de *ranks* participantes e $S$ o tamanho em bytes do tensor (especificamente, o tamanho do tensor de entrada completo em cada *rank* para `AllReduce`/`ReduceScatter`/`Broadcast`/`AllToAll`, ou o tamanho do tensor de saída completo *reconstruído* para `AllGather`).

### 2.1 `ReduceScatter`
* **Semântica:** Pense em `ReduceScatter` como `sum(tensors, dim=0)` seguido de `torch.chunk(..., N)[rank]`. Cada *rank* $r$ começa com um *buffer* de tamanho $S$ bytes particionado em $N$ *chunks* de tamanho $S / N$. Ele soma elemento a elemento entre todos os *ranks*, deixando **apenas o *chunk* $r$** de tamanho $S / N$ (reduzido) no *rank* $r$.
* **Movimentação de Dados em *Ring* Ótimo:**
  Em um anel lógico de $N$ GPUs, são necessários $N - 1$ passos sequenciais de anel; em cada passo, toda GPU envia um *chunk* de tamanho $S / N$ bytes para seu vizinho à direita e acumula o *chunk* recebido de seu vizinho à esquerda.
  $$V_{\text{ReduceScatter}} = (N - 1) \cdot \frac{S}{N} = \mathbf{\frac{N - 1}{N} S \text{ bytes}}$$

### 2.2 `AllGather`
* **Semântica:** Pense em `AllGather` como `torch.cat([shard_0, ..., shard_{N-1}])` replicado em toda GPU. Cada *rank* $r$ começa com um *shard* único de tamanho $S / N$ bytes. Após a coletiva, cada *rank* mantém o *buffer* concatenado completo de tamanho $S$ bytes.
* **Movimentação de Dados em *Ring* Ótimo:**
  Leva $N - 1$ passos de anel; cada passo encaminha um *chunk* de tamanho $S / N$ bytes ao redor do anel sem redução.
  $$V_{\text{AllGather}} = (N - 1) \cdot \frac{S}{N} = \mathbf{\frac{N - 1}{N} S \text{ bytes}}$$

### 2.3 `AllReduce`
* **Semântica:** Cada *rank* $r$ começa com um *buffer* de tamanho $S$ bytes. Após a coletiva, cada *rank* mantém a redução elemento a elemento (ex.: `SUM`) de todos os $N$ *buffers*, também de tamanho $S$ bytes.
* **Movimentação de Dados em *Ring* Ótimo (`ReduceScatter` + `AllGather`):**
  Um *Ring* `AllReduce` ótimo em largura de banda executa **1 fase `ReduceScatter`** ($N-1$ passos) seguida imediatamente por **1 fase `AllGather`** ($N-1$ passos), totalizando $2(N - 1)$ passos:
  $$V_{\text{AllReduce}} = \frac{N - 1}{N} S + \frac{N - 1}{N} S = \mathbf{2 \frac{N - 1}{N} S \text{ bytes}}$$
  Conforme $N$ cresce, o tráfego por GPU se aproxima de $2S$ bytes independentemente de $N$ — tornando o *Ring* `AllReduce` **ótimo em largura de banda**!
  * ***Bus Bandwidth* (`busbw`) vs. *Algorithm Bandwidth* (`algbw`):** *Benchmarks* da *NCCL* reportam $\text{algbw} = S / t$ e $\text{busbw} = \text{algbw} \cdot 2\frac{N-1}{N}$. Apenas `busbw` deve ser comparado contra a largura de banda bruta do *link* de hardware!

### 2.4 `AllToAll` (e `AllToAllv`)
* **Semântica:** Troca personalizada todos-para-todos. Cada *rank* $r$ começa com $S$ bytes divididos em $N$ *chunks* distintos $[X_{r,0}, \dots, X_{r,N-1}]$ de tamanho $S/N$ cada, e envia o *chunk* $X_{r, j}$ exclusivamente para o *rank* $j$.
* **Movimentação Exata de Dados:**
  O *rank* $r$ mantém sua própria fatia local $X_{r,r}$ ($S/N$ bytes) na memória local e transmite as $N - 1$ fatias restantes pela malha:
  $$V_{\text{AllToAll}} = \mathbf{\frac{N - 1}{N} S \text{ bytes}}$$
  *Ressalva Crucial:* Diferentemente do `AllReduce`, o `AllToAll` realiza **zero redução na rede** e exige ***full bisection bandwidth***! Se $N$ GPUs compartilham um *switch* gargalado ou *PCIe root complex*, o `AllToAll` sofre congestionamento severo porque $N(N-1)$ fluxos cruzam a malha simultaneamente.

### 2.5 `Broadcast`
* **Semântica:** Um *rank* raiz detém $S$ bytes e os replica identicamente para todos os outros $N - 1$ *ranks*.
* **Movimentação de Dados e Latência:**
  * Envio linear/estrela ingênuo a partir da raiz custa $(N-1)S$ bytes de *egress* na raiz (gargalo catastrófico).
  * ***Broadcast* em Árvore / Anel em *Pipeline*:** Fazer *pipelining* de $K$ *chunks* sobre um anel ou árvore binária move $\approx S + \frac{N-1}{K} S \to \mathbf{S \text{ bytes}}$ por *link* em $O(\log N)$ passos de latência (árvore) ou $N-1$ passos de *pipeline* (anel).

### 2.6 Tabela Resumo das Primitivas *NCCL*

| Primitiva | Entrada por *Rank* | Saída por *Rank* | Bytes Enviados por GPU ($V_{\text{link}}$) | Passos Sequenciais (*Ring* / *Tree*) | Papel Primário na Inferência de *LLMs* |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`ReduceScatter`** | $S$ | $S / N$ | $\frac{N-1}{N} S$ | $N - 1$ (*Ring*) | Fim da *Row-Parallel Linear* no *Megatron Sequence Parallelism* |
| **`AllGather`** | $S / N$ | $S$ | $\frac{N-1}{N} S$ | $N - 1$ (*Ring*) | Início da *Col-Parallel Linear* no *SP*; *gather* de metadados *MoE* |
| **`AllReduce`** | $S$ | $S$ | $2 \frac{N-1}{N} S$ | $2(N-1)$ (*Ring*) / $2\log_2 N$ (*Tree*) | Sincronização de *TP* após Atenção $W_O$ e *MLP* $W_2$ |
| **`AllToAll`** | $S$ | $S$ | $\frac{N-1}{N} S$ (uniforme) | $N - 1$ (*P2P* Direto / Malha) | *Dispatch*/*combine* de *Expert Parallelism* *MoE*; *Ulysses SP* |
| **`Broadcast`** | $S$ (raiz) | $S$ (todos) | $\sim S$ (em *pipeline*) | $O(\log_2 N)$ (*Tree*) | Distribuição de pesos, metadados de controle, sincronização de amostragem do *rank-0* |

---

## 3. Algoritmos e Protocolos *NCCL*: *Ring* vs. *Tree* vs. *NVLS*

A *NCCL* seleciona dinamicamente tanto um **Algoritmo** (agendamento de topologia) quanto um **Protocolo** (modo de sincronização/*buffering*) com base no tamanho do tensor em bytes $S$, na contagem de *ranks* $N$ e no hardware *NVSwitch*/*IB* detectado.

### 3.1 Algoritmos: *Ring* vs. *Tree* vs. *NVLS* (*NVLink SHARP*)

1. **Algoritmo *Ring*:**
   * **Mecanismo:** $N$ GPUs dispostas em um anel unidirecional/bidirecional.
   * **Passos de Latência:** $2(N - 1)$ para `AllReduce` (cresce **linearmente** com $N$: $14$ saltos para $N=8$, $126$ saltos para $N=64$!).
   * **Largura de Banda:** Ótima $2\frac{N-1}{N} S$ bytes por GPU.
   * **Melhor Regime:** **Mensagens grandes ($S \ge \text{vários MB}$)** onde a largura de banda domina a latência (ex.: `AllReduce` de *Prefill* de contexto longo).

2. **Algoritmo *Double Binary Tree*:**
   * **Mecanismo:** Constrói duas árvores geradoras complementares (para que nós folha da Árvore 1 sejam nós internos da Árvore 2, mantendo todos os *links* de GPU ocupados) com uma passagem `Reduce` subindo até a raiz seguida por uma passagem `Broadcast` descendo.
   * **Passos de Latência:** **$2 \log_2 N$** (cresce **logaritmicamente** com $N$: apenas $6$ saltos para $N=8$, $12$ saltos para $N=64$!).
   * **Largura de Banda:** Ligeiramente menos balanceada por *link* em $N$ pequeno do que *Ring*, embora assintoticamente $2S$.
   * **Melhor Regime:** **Mensagens pequenas a médias ($S \le 256\text{ KB}$)** e ***clusters* multi-nó**, onde a latência $O(\log N)$ vence a contagem de saltos $O(N)$ do *Ring*!

3. ***NVLS* (*NVLink SHARP* — Redução em Hardware Dentro do *Switch*):**
   * **Disponibilidade:** Nós Hopper/Blackwell HGX/DGX equipados com ***NVSwitch* 3.0 / 4.0** (que incluem *ALUs* aritméticas ***SHARP*** embutidas diretamente dentro dos *ASICs* do *NVSwitch*).
   * **Mecanismo:** Em vez de as GPUs passarem *chunks* ao redor de um anel ou árvore por software:
     1. Toda GPU envia seus $S$ bytes **diretamente de uma só vez** para dentro da malha *NVSwitch* (`Multicast` / `Reduce` para o *switch*).
     2. O ***ASIC* de hardware *NVSwitch* soma todos os $N$ vetores em voo** dentro do silício do *switch*.
     3. O *NVSwitch* faz ***multicast*** do resultado exato reduzido de $S$ bytes de volta para todas as $N$ GPUs simultaneamente!
   * **Movimentação de Dados:** O tráfego de *link* por GPU cai de $2\frac{N-1}{N}S$ ($\approx 1.75S$ em $N=8$) para **$1\times S$ *egress* + $1\times S$ *ingress*** (largura de banda algorítmica efetiva quase **2x maior** e **latência de 1 salto**!).
   * ***Oneshot* / *Twoshot AllReduce* Customizado (vLLM / TRT-LLM):** Para tensores minúsculos de *decode* ($S \le 256\text{ KB}$) mesmo sem *NVLS*, os *inference engines* contornam a *NCCL* completamente e executam ***kernels* `AllReduce` *P2P* Direto sobre *NVLink*** customizados (cada GPU lê os *buffers* de todos os pares via `cudaIpcMemHandle` / instruções de carga/armazenamento *NVLink* em um **único *kernel* de *SM***, eliminando a latência de saltos de anel para $\sim 1.5\text{--}3\,\mu\text{s}$!).

### 3.2 Protocolos de Transporte *NCCL*: *LL* vs. *LL128* vs. *Simple*

| Protocolo *NCCL* | Mecanismo de Sincronização | Utilização Efetiva do *Link* | Latência por Salto | Selecionado Para |
| :--- | :--- | :---: | :---: | :--- |
| ***LL* (*Low Latency*)** | Embute 4 bytes de dados + 4 bytes de *flag* juntos em escritas atômicas de 8 bytes (*polling* de *flag*, zero barreiras de memória) | **50%** (metade dos bits são *flags* de sincronização) | Mais Baixa ($\sim 1\,\mu\text{s}$) | Tensores minúsculos de *decode* ($S \lesssim 32\text{ KB}$) |
| ***LL128* (*Low Latency 128B*)** | Usa pacotes de linha de *cache* *NVLink*/*PCIe* de 128 bytes (120B carga útil + 8B *flag*) | **93.75%** ($15/16$) | Muito Baixa ($\sim 1.5\text{--}2\,\mu\text{s}$) | Tensores pequenos a médios sobre *NVLink* ($32\text{ KB} \text{--} 1\text{ MB}$) |
| ***Simple*** | Transferência de *chunk* completo + *memory fence* separada / notificação de *flag* | **~100%** | Mais Alta ($\sim 4\text{--}10\,\mu\text{s}$) | Transferências grandes de *prefill* / pesos ($S \ge 1\text{ MB}$) |

---

## 4. Impacto da Topologia de Interconexão na Latência *ITL* por *Token*

### 4.1 Especificações de Malhas de Hardware

| Malha de Interconexão | Escopo | Largura de Banda Unidirecional (por GPU) | Latência Típica ($\alpha_{\text{lat}}$) | Notas |
| :--- | :--- | :---: | :---: | :--- |
| ***PCIe Gen4 x16*** | Intra-nó (roteado via CPU / *switch* *PCIe*) | $31.5\text{ GB/s}$ ($\sim 25\text{ GB/s}$ efet.) | $10\text{--}20\,\mu\text{s}$ | Frequentemente cruza *NUMA*/*root complex* de CPU se *P2P* desabilitado |
| ***PCIe Gen5 x16*** | Intra-nó | $63.0\text{ GB/s}$ ($\sim 52\text{ GB/s}$ efet.) | $8\text{--}15\,\mu\text{s}$ | Alta penalidade de saltos `AllReduce`; fraco para *decode* $\text{TP}=8$ |
| ***NVLink 4.0 + NVSwitch* (H100 SXM)** | Intra-nó (8 GPUs todos-para-todos) | **$450\text{ GB/s}$** ($900\text{ GB/s}$ bidir.) | **$1\text{--}3\,\mu\text{s}$** | Biseção total não bloqueante + *NVLS* *SHARP* em hardware |
| ***NVLink 5.0 + NVSwitch* (B200)** | Intra-nó (até 72 GPUs NVL72) | **$900\text{ GB/s}$** ($1.8\text{ TB/s}$ bidir.) | **$1\text{--}2\,\mu\text{s}$** | Estende domínio único *TP*/*EP* por 72 GPUs Blackwell |
| ***InfiniBand NDR* (400 Gbps)** | Inter-nó (*GPUDirect RDMA*) | **$50\text{ GB/s}$** | **$5\text{--}15\,\mu\text{s}$** (saltos *NIC* + *switch*) | Essencial para *PP* multi-nó, *Ring Attn* e *EP* amplo |
| ***RoCEv2* (400 GbE)** | Inter-nó (Ethernet *RDMA*) | $50\text{ GB/s}$ | $10\text{--}30\,\mu\text{s}$ | Sensível a congestionamento *ECN*/*PFC* sob rajadas `AllToAll` |

### 4.2 Cálculo Quantitativo: Por que *TP* Sobre *PCIe*/*IB* Destrói o *ITL* de *Decode*

Considere servir o **Llama-3-70B** ($L = 80$ camadas, $d = 8192$, *BF16*) em *batch size* $B = 1$ entre $\text{TP} = 8$ GPUs:
* **Carga útil por `AllReduce`:** $S = B \cdot d \cdot 2\text{ bytes} = 1 \cdot 8192 \cdot 2 = \mathbf{16\text{ KB}}$. Isto é minúsculo — menor que um único *cache* L1 de CPU!
* **Número de barreiras `AllReduce` por *token* gerado:** $2 \times L = \mathbf{160}$ (uma após `O_proj` da Atenção, uma após `Down_proj` do *MLP* em cada uma das 80 camadas).
* **Tempo de leitura de pesos *HBM* por *token* (linha de base computação/*HBM* em 8x H100):**
  Cada GPU lê $140\text{ GB} / 8 = 17.5\text{ GB}$ a $3.35\text{ TB/s} \implies T_{\text{compute+HBM}} \approx \mathbf{5.2\text{ ms}}$. Como $S = 16\text{ KB}$ é tão pequeno, o tempo de transferência de largura de banda é desprezível; o tempo total de comunicação é dominado quase inteiramente pela **latência de ida e volta da rede** ($\alpha_{\text{lat}}$) repetida 160 vezes por *token*.

Agora avalie o *overhead* de `AllReduce` em três topologias (assumindo 160 barreiras):

1. **8x H100 SXM (*NVLink 4.0* + *Oneshot*/*NVLS* Customizado):**
   * Latência por `AllReduce` $\approx 3\text{--}5\,\mu\text{s}$ (em $16\text{ KB}$, o tempo de largura de banda $\frac{16\text{ KB}}{450\text{ GB/s}} = 0.035\,\mu\text{s}$ é desprezível — **100% *latency-bound*!**).
   * *Overhead* total de comunicação *TP* por *token*: $160 \times 4\,\mu\text{s} \approx \mathbf{0.64\text{ ms}}$ ($\sim 11\%$ de *overhead*).
   * ***ITL* Total:** $5.2 + 0.64 \approx \mathbf{5.84\text{ ms}}$ ($\sim 171\text{ tokens/s}$).

2. **8x H100 *PCIe Gen5* (Sem *NVLink*, *Ring* sobre *Switches PCIe*/*Root Complex*):**
   * O *Ring* `AllReduce` padrão da *NCCL* requer $2(N-1) = 14$ saltos sequenciais! A $\sim 10\,\mu\text{s}$ por salto *PCIe* (ou $25\,\mu\text{s}$ atravessando saltos *NUMA QPI/UPI* entre soquetes de CPU):
   * Latência por `AllReduce` $\approx 40\text{--}120\,\mu\text{s}$ (*Tree* reduz saltos para $6$, ainda $\sim 35\text{--}70\,\mu\text{s}$).
   * *Overhead* total de comunicação *TP* por *token*: $160 \times 60\,\mu\text{s} \approx \mathbf{9.6\text{ ms}}$ (até $20\text{ ms}$ através de *NUMA* de duplo soquete!).
   * ***ITL* Total:** $5.2 + 9.6 = \mathbf{14.8\text{ ms}}$ (a comunicação consome **65% de cada *token***, apagando completamente os ganhos de latência multi-GPU — nós *PCIe* devem preferir ***PP*** ou ***TP*=2/4 dentro do mesmo *root complex***!).

3. **8 GPUs Entre 2 Nós Sobre *InfiniBand NDR* (*TP*=8 Inter-Nó):**
   * Mesmo com *Tree* `AllReduce` via *GPUDirect RDMA*, saltos de *switch IB* inter-nó + travessias *PCIe*-para-*NIC* adicionam $\sim 25\text{--}50\,\mu\text{s}$ por `AllReduce`.
   * $160 \times 35\,\mu\text{s} \approx \mathbf{5.6\text{ ms}}$ de parada pura de rede por *token* (dobrando o *ITL*), e pior sob *jitter* de rede/latência de cauda.
   * **Regra Prática de Produção:** Nunca estenda ***TP*** através de fronteiras de nó (a menos que use domínios *NVLink* em escala de *rack* como GB200 NVL72). Mantenha ***TP* estritamente dentro de domínios *NVLink*/*NVSwitch***, e escale **entre nós** usando ***Pipeline Parallelism* (*PP*)**, ***Data Parallelism* (*DP*)**, ***Ring Attention*** ou ***MoE Expert Parallelism* (*EP*) sobreposto**.

---

## 5. Transformações Coletivas e Diagramas de Execução em Anel

### 5.1 Comparando `AllReduce` (`ReduceScatter` + `AllGather`) e `AllToAll`

```mermaid
flowchart TD
    subgraph AR ["AllReduce via ReduceScatter + AllGather (4 GPUs, Tamanho do Tensor S)"]
        AR_In["Estado Inicial: Toda GPU r detém vetor parcial completo [A_r, B_r, C_r, D_r] (S bytes)"]
        AR_RS["Fase 1: ReduceScatter (Move (N-1)/N * S bytes) -> Cada GPU detém 1/4 da soma reduzida"]
        AR_Mid["GPU 0: Sum(A) | GPU 1: Sum(B) | GPU 2: Sum(C) | GPU 3: Sum(D)"]
        AR_AG["Fase 2: AllGather (Move (N-1)/N * S bytes) -> Faz broadcast de cada 1/4 de soma para todas"]
        AR_Out["Estado Final: Toda GPU detém [Sum(A), Sum(B), Sum(C), Sum(D)] completo (2*(N-1)/N * S total)"]
        AR_In --> AR_RS --> AR_Mid --> AR_AG --> AR_Out
    end

    subgraph A2A ["Troca Personalizada AllToAll (4 GPUs, Tamanho do Tensor S)"]
        A2A_In["Estado Inicial: GPU r detém chunks destinados a cada par [X_r0, X_r1, X_r2, X_r3]"]
        A2A_Ex["Troca Direta Única (Move (N-1)/N * S bytes, Zero Matemática de Redução)"]
        A2A_Out["Estado Final: GPU j detém [X_0j, X_1j, X_2j, X_3j] (Transposta de Ranks x Chunks)"]
        A2A_In --> A2A_Ex --> A2A_Out
    end
```

### 5.2 Execução Passo a Passo do *Ring* `AllReduce` entre 4 GPUs

```mermaid
sequenceDiagram
    participant G0 as "GPU 0"
    participant G1 as "GPU 1"
    participant G2 as "GPU 2"
    participant G3 as "GPU 3"

    Note over G0,G3: Buffers Iniciais Particionados em 4 Chunks [c0, c1, c2, c3] de tamanho S/4 cada
    Note over G0,G3: Fase 1 - ReduceScatter (N - 1 = 3 Passos de Anel)

    par Passo RS 1 (Enviar chunk r, Acumular no chunk (r-1) mod 4)
        G0->>G1: Enviar c0(0)
        G1->>G2: Enviar c1(1)
        G2->>G3: Enviar c2(2)
        G3->>G0: Enviar c3(3)
    end
    Note over G0,G3: GPUs somam chunk recebido ao chunk local (ex.: GPU 1 agora tem c0(0+1))

    par Passo RS 2 (Encaminhar chunk recém-acumulado)
        G0->>G1: Enviar c3(3+0)
        G1->>G2: Enviar c0(0+1)
        G2->>G3: Enviar c1(1+2)
        G3->>G0: Enviar c2(2+3)
    end

    par Passo RS 3 (Acumulação final completa 1 soma inteira por GPU)
        G0->>G1: Enviar c2(2+3+0)
        G1->>G2: Enviar c3(3+0+1)
        G2->>G3: Enviar c0(0+1+2)
        G3->>G0: Enviar c1(1+2+3)
    end
    Note over G0,G3: Somas Completas Possuídas: GPU 0 tem Sum(c1), GPU 1 tem Sum(c2), GPU 2 tem Sum(c3), GPU 3 tem Sum(c0)

    Note over G0,G3: Fase 2 - AllGather (N - 1 = 3 Passos de Anel, Apenas Cópia)
    par Passo AG 1
        G0->>G1: Enviar Sum(c1)
        G1->>G2: Enviar Sum(c2)
        G2->>G3: Enviar Sum(c3)
        G3->>G0: Enviar Sum(c0)
    end
    par Passo AG 2
        G0->>G1: Enviar Sum(c0)
        G1->>G2: Enviar Sum(c1)
        G2->>G3: Enviar Sum(c2)
        G3->>G0: Enviar Sum(c3)
    end
    par Passo AG 3
        G0->>G1: Enviar Sum(c3)
        G1->>G2: Enviar Sum(c0)
        G2->>G3: Enviar Sum(c1)
        G3->>G0: Enviar Sum(c2)
    end
    Note over G0,G3: Toda GPU agora detém [Sum(c0), Sum(c1), Sum(c2), Sum(c3)] completo | Total = 2*(3/4)*S = 1.5*S bytes/GPU
```

---

[Anterior: Paralelismo Especializado (*EP* e *SP*)](./04-specialized-parallelism-ep-and-sp.md) | [Índice do Estágio 7](./README.md) | [Syllabus Completo](../../syllabus.md)