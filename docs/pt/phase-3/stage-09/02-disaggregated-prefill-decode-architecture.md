# 02 — Arquitetura Desagregada (Desagregação *Prefill*/*Decode*)

> **Navegação:** [Ant.: 01 — Malhas de Rede de Alta Velocidade](./01-high-speed-network-fabrics.md) | [Índice do Estágio 9](./README.md) | **Próximo:** [03 — Transporte de Estado *KV*](./03-kv-state-transport.md)

Servir *large language models* de forma eficiente é difícil porque processar o *prompt* de um usuário e gerar a resposta impõem demandas completamente opostas ao hardware de GPU. Este documento explica por que rodar ambas as etapas nas mesmas GPUs causa picos de latência e desperdício de hardware, e como separá-las em *pools* dedicados resolve o problema.

---

## Conceitos e Terminologia Principais

Cada conceito de inferência, métrica de hardware e termo de sistemas distribuídos usado neste documento é definido abaixo em ordem de dependência:

### 1. *Serving* de *LLM* e Ciclo de Vida da Requisição
* ***Token*, *Prompt* ($L_{\text{in}}$), Saída ($L_{\text{out}}$), `EOS` e `max_tokens`:** Um *token* é um pequeno pedaço de texto. Um usuário envia um *prompt* de comprimento $L_{\text{in}}$ *tokens*, e o modelo gera $L_{\text{out}}$ *tokens* de saída até emitir um *token* especial de parada (**`EOS`**, *End of Sequence*) ou atingir o limite **`max_tokens`**.
* ***Prefill* vs. *Decode* (Autorregressivo) e Colocalização (*Co-Location*):** O *Prefill* processa todos os $L_{\text{in}}$ *tokens* do *prompt* em paralelo para produzir o primeiro *token* de saída ($t_1$). O *Decode* então gera um *token* de saída por passo, alimentando cada novo *token* de volta como entrada para o próximo passo (*autorregressivo*). **Colocalização** (*co-location*) significa rodar tanto o *Prefill* quanto o *Decode* exatamente nas mesmas GPUs.
* ***KV Cache* (*Key-Value Cache*):** Vetores intermediários de atenção (*Keys* e *Values*) computados para cada *token* processado e salvos na memória da GPU para que o *Decode* não recompute o *prompt* a cada passo.
* ***LM Head* e *Logits*:** Ao final de um *forward pass*, a ***LM Head*** projeta o vetor oculto final em pontuações do vocabulário chamadas ***logits***, das quais o próximo *token* é amostrado.
* ***Continuous Batching* e *Head-of-Line Blocking*:** Os primeiros *serving engines* (**vLLM**, **TensorRT-LLM**, **TGI**) usavam *batches* estáticos, onde requisições curtas esperavam requisições longas terminarem (*head-of-line blocking*). O ***Continuous Batching*** (agendamento em nível de iteração) adiciona requisições recém-chegadas e remove as finalizadas a cada passo individual de *token*.
* ***Chunked Prefill* (`max_num_batched_tokens`):** Uma técnica de agendamento (ex.: *Sarathi-Serve*) que divide um *prompt* longo em *chunks* menores limitados por `max_num_batched_tokens` e mistura um *chunk* em cada passo de *Decode* para limitar travamentos em passo único.

### 2. *Roofline* de Computação, *SKUs* de Hardware e *SLOs* de Latência
* ***GEMM*, *GEMV*, Intensidade Aritmética e Perfil *Roofline*:** ***GEMM*** (*General Matrix-Matrix Multiply*, usada no *Prefill*) executa muitas operações matemáticas por byte lido da memória (**alta intensidade aritmética**, $\text{FLOPs}/\text{Byte}$), tornando-a limitada pela velocidade de computação dos ***Tensor Cores*** (`TFLOP/s`). ***GEMV*** (*Matrix-Vector* / *Skinny GEMM*, usada no *Decode*) executa pouquíssimas operações por byte carregado (**baixa intensidade aritmética**), tornando-a limitada pela velocidade de transferência (`TB/s`) e capacidade (`GB`) da ***HBM* (*High Bandwidth Memory*)**. Um **perfil *Roofline*** plota essa transição entre execução *memory-bound* e *compute-bound*.
* ***FP8* / *FP4*, *HBM3* / *HBM3e*, *GDDR6*, *VRAM* e *KV OOM*:** ***FP8*** e ***FP4*** são formatos compactos de ponto flutuante de 8 bits e 4 bits que reduzem o uso de memória e elevam o *throughput* dos *Tensor Cores*. ***VRAM*** (*Video RAM*) é a memória da GPU — implementada como ***HBM3/HBM3e*** empilhada ultrarrápida em GPUs `H100`/`H200`/`B200`/`MI300X`, ou ***GDDR6*** mais barata em GPUs `L40S`. ***KV OOM*** (*Out of Memory*) ocorre quando *KV caches* ativos esgotam a *VRAM* disponível.
* ***TTFT*, *ITL*, *TPOT*, *SLO*, *Goodput* e *MFU*:** ***TTFT* (*Time to First Token*)** é a latência do *prompt* até o primeiro *token*; ***ITL* (*Inter-Token Latency*)** e ***TPOT* (*Time Per Output Token*)** medem o atraso entre *tokens* de saída consecutivos. Um ***SLO* (*Service Level Objective*)** é um limite alvo de latência (ex.: *P99 ITL* $\le 30\text{ ms}$). ***Goodput*** é o máximo de requisições por segundo (***RPS***) que satisfaz *ambos* os *SLOs* de *TTFT* e *ITL*. ***MFU* (*Model FLOPs Utilization*)** é a fração alcançada dos *FLOP/s* teóricos de pico da GPU.
* **Paralelismo: *TP*, *PP*, *DP* e `AllReduce`:** ***Tensor Parallelism* (*TP*)** divide as matrizes de pesos de cada camada entre GPUs, exigindo barreiras de sincronização `AllReduce` a cada camada. ***Pipeline Parallelism* (*PP*)** coloca camadas diferentes em GPUs diferentes. ***Data Parallelism* (*DP*)** executa réplicas independentes do modelo em GPUs separadas.
* ***RAG* (*Retrieval-Augmented Generation*):** Um padrão de carga de trabalho que injeta documentos longos recuperados nos *prompts*, criando $L_{\text{in}}$ muito alto em relação a $L_{\text{out}}$.

### 3. Desagregação, Armazenamento *KV* e Controle Distribuído
* **Desagregação *Prefill*/*Decode* (*P/D*):** Dividir um *cluster* de inferência em um ***Prefill Pool*** otimizado para computação e um ***Decode Pool*** otimizado para largura de banda/capacidade de memória, conectados por uma malha de rede de alta velocidade. Sistemas marcantes incluem ***DistServe***, ***Splitwise***, ***Mooncake*** e ***NVIDIA Dynamo + NIXL***.
* ***NIXL*, *UCX*, *GPUDirect RDMA*, *GPUDirect Storage* (*GDS*), *POSIX*, `rkey` e `remote_va`:** ***NIXL*** (*NVIDIA Inference Transfer Library*) é uma API assíncrona de movimentação de dados unificando ***UCX*** (um *framework* de transporte *HPC*), ***GPUDirect RDMA*** (transferências de rede diretas GPU-para-GPU contornando a *RAM* do *host*), ***NVLink*** (interconexão GPU intra-nó de alta velocidade), ***GPUDirect Storage*** (transferências diretas *NVMe SSD*-para-GPU) e E/S de arquivos ***POSIX***. Uma **`rkey`** (*remote key*) e um **`remote_va`** (*remote virtual address*) *RDMA* autorizam uma GPU/*NIC* remota a escrever diretamente em memória pré-alocada.
* ***PagedAttention*, *Prefix Cache*, *Radix Tree* e *LRU*:** ***PagedAttention*** divide o *KV cache* em blocos não contíguos de tamanho fixo (ex.: 16 ou 64 *tokens*). Um ***Prefix Cache*** armazena e reutiliza blocos *KV* para prefixos repetidos de *prompt* (ex.: *system prompts*), indexados via uma ***Radix Tree*** (uma *prefix trie*) e despejados usando ordenação ***LRU* (*Least Recently Used*)**.
* ***HTTP/gRPC*, *SSE*, *RPC*, Controle de Admissão, *TTL Lease* e *XID*:** Clientes conectam-se via ***HTTP/gRPC*** e recebem *tokens* em *streaming* via ***SSE* (*Server-Sent Events*)**. Nós internos coordenam-se via ***RPCs* (*Remote Procedure Calls*)** leves. O **Controle de Admissão** (*Admission Control*) reserva blocos *KV* de destino antes de o *Prefill* começar; um ***TTL* (*Time-To-Live*) *lease*** recupera automaticamente blocos órfãos se um trabalhador de *Prefill* travar (ex.: via um erro fatal de hardware NVIDIA ***XID*** na GPU).

---

## 1. A Patologia da Colocalização: Física da Interferência *TTFT* vs. *ITL*

Nos *serving engines* tradicionais de *LLM* (vLLM inicial, TensorRT-LLM, TGI), ***Prefill*** e ***Decode*** executam **colocalizados** exatamente nas mesmas instâncias de GPU. Embora o *Continuous Batching* elimine o *head-of-line blocking* de requisições no nível do *batch* — permitindo que requisições recém-chegadas entrem a cada passo de *token* em vez de esperar um *batch* inteiro terminar — colocalizar dois regimes físicos fundamentalmente opostos no mesmo silício cria severas violações de *SLO*, baixa utilização de hardware e compromissos rígidos de paralelismo. A **Desagregação *Prefill*/*Decode* (*P/D*)** separa fisicamente o *cluster* de *serving* em dois *pools* especializados — um ***Prefill Pool*** e um ***Decode Pool*** — conectados por uma malha de transporte de *KV Cache* de alta velocidade.

Em termos de PyTorch, toda requisição de *LLM* consiste em duas fases computacionais sequenciais com perfis *Roofline* opostos:

| Fase | Operação Dominante | Intensidade Aritmética ($\text{FLOPs}/\text{Byte}$) | Gargalo de Hardware | Métrica Primária de *SLO* |
| :--- | :--- | :--- | :--- | :--- |
| ***Prefill*** | Multiplicação Matriz-Matriz Grande (*GEMM*) sobre $L_{\text{in}}$ *tokens* | Alta ($\propto L_{\text{in}}$, frequentemente $> 200\text{ FLOP/B}$) | **Computação dos *Tensor Cores* (`TFLOP/s`)** | ***TTFT*** (*Time to First Token*) |
| ***Decode*** | Matriz-Vetor / *Skinny GEMM* (*GEMV*) + *streaming* de *KV Cache* | Baixa ($\approx B$ para pesos, $\approx 1$ para *KV cache*) | **Largura de Banda *HBM* (`TB/s`) e Capacidade (`GB`)** | ***ITL* / *TPOT*** (*Inter-Token Latency*) |

Durante o ***Prefill***, você multiplica uma matriz de ativação de entrada de formato `[L_in, H]` (para um *prompt* de 4.096 *tokens*) por uma matriz de pesos `[H, D]`. Uma vez que a GPU carrega um *tile* de pesos da *HBM* para a *SRAM* *on-chip*, ela reutiliza esses pesos através de todos os 4.096 *tokens* — produzindo alta intensidade aritmética (centenas de *FLOPs* por byte carregado) e saturando os *Tensor Cores*. Durante o ***Decode***, você processa apenas 1 novo *token* por sequência ativa: `[B, H] @ [H, D]`. Mesmo em *batch size* $B=64$, a GPU precisa carregar os pesos inteiros do modelo da *HBM* para fazer apenas 64 multiplicações-adições por peso, além de transmitir todo o *KV cache* de todas as 64 sequências da *HBM* apenas para computar um único passo de atenção. Isso torna o *Decode* estritamente ***HBM-bandwidth-bound***.

### Por que a Colocalização Quebra Sob Tráfego de Produção

#### 1. Rajadas de *Prefill* Travam *Decodes* em Andamento (Picos de *ITL*)
Em um escalonador em nível de iteração sem desagregação, sempre que um novo *prompt* de comprimento $L_{\text{in}} = 4,096$ chega, o *engine* precisa escolher entre:
* **Agendamento com Prioridade ao *Prefill* (padrão do vLLM):** Pausar todas as 64 requisições de *decode* em andamento por uma iteração para rodar o *forward pass* de *prefill* de 4.096 *tokens*. Em um nó de 8x H100 rodando Llama-3.1-70B *FP8*, um passo puro de *decode* em $B=64$ leva **~22 ms**, enquanto um *forward pass* de *prefill* de 4.096 *tokens* leva **~140 ms**. Cada um desses 64 usuários ativos em *streaming* experimenta um **congelamento de geração de 140 ms** — estilhaçando um *SLO* de *P99 ITL* de 30 ms.
* ***Chunked Prefill* (*Sarathi-Serve*):** Divide o *prompt* de 4.096 *tokens* em *chunks* menores (ex.: `max_num_batched_tokens = 512`) pegando carona nos passos de *decode*. Embora isso limite o travamento de pior caso em um único passo, acoplar um *chunk* de *prefill* de 512 *tokens* a um *batch* de *decode* de 64 *tokens* *ainda* desloca a iteração de *GEMV* *memory-bound* (~22 ms) para *GEMM* pesada em computação (~45–55 ms) por 8 passos consecutivos! Assim, o ***chunked prefill* troca picos catastróficos de *ITL* por inflação crônica de *ITL* e *TTFT* degradado** (já que o *prompt* agora espera através de 8 ciclos de *decode*).

#### 2. Paralelismo Assimétrico e Incompatibilidade de Silício
A colocalização força uma única estratégia estática de paralelismo $(TP, PP)$ e um único *SKU* de GPU para ambas as fases, embora elas queiram configurações opostas:
* **Incompatibilidade de *Tensor Parallelism* (*TP*):** O *Prefill* quer ***TP* alto** (ex.: $TP = 8$ dentro de um domínio *NVLink*) para dividir *GEMMs* de *prompt* pelo máximo de *Tensor Cores* e minimizar o *TTFT* de requisição única. Inversamente, o *Decode* em *batch sizes* moderados sofre retornos decrescentes com *TP* alto porque 160 barreiras `AllReduce` por *token* adicionam latência de interconexão e duplicam *overhead* de lançamento de *kernel* — o *Decode* frequentemente alcança mais ***tokens*/s por dólar** com *TP* menor ($TP = 2$ ou $TP = 4$) + mais *Data Parallelism* ou *Pipeline Parallelism*.
* **Incompatibilidade de *SKU* de Hardware:**
  * ***Prefill Pool*:** Precisa de densidade extrema de *Tensor Cores* *FP8*/*FP4* (`H100 SXM` a 1,979 *FP8 TFLOP/s*, `B200` a 9,000 *FP8 TFLOP/s*) e exige pouquíssima *VRAM* de *KV* porque o estado *KV* do *prompt* é transiente — mantido apenas o tempo suficiente para transferir para o *Decode*!
  * ***Decode Pool*:** Precisa de **capacidade massiva de *HBM*** e **largura de banda de *HBM* por dólar** para comportar enormes *KV caches* concorrentes ($B \in [64, 512]$) sem atingir *KV OOM* (`H200` com 141 GB *HBM3e* @ 4.8 TB/s, `L40S` com 48 GB *GDDR6* a ~1/3 do custo por hora da H100 para modelos menores/quantizados, ou `MI300X` com 192 GB *HBM3* @ 5.3 TB/s).

#### 3. Falha de Escala Acoplada
Quando comprimentos de *prompt* dobram subitamente (ex.: uma rajada de *uploads* de documentos *RAG*), um *cluster* colocalizado não consegue escalar *FLOP/s* de *Prefill* independentemente sem também pagar por memória/instâncias ociosas de *Decode*, e vice-versa quando ocorrem rajadas de geração de saída longa.

---

## 2. Desagregação Física e Arquiteturas Marcantes

Desagregar *Prefill* e *Decode* desacopla o grafo de *serving* em *pools* especializados coordenados por um plano de controle leve (para roteamento e reservas de memória) e um plano de transporte de *KV* *RDMA* de alto *throughput* (para mover tensores *KV* computados diretamente entre *HBMs* de GPUs).

| Arquitetura | Inovação Central | Transporte de *KV* e Camadas de Armazenamento | Estratégia de Agendamento e Paralelismo |
| :--- | :--- | :--- | :--- |
| ***DistServe*** *(OSDI '24)* | Primeira formalização de desagregação *P/D* otimizando ***Goodput*** (máx. *RPS* satisfazendo *SLOs* de *TTFT* e *ITL*). | Transferência direta de *KV* GPU-para-GPU sobre *NVLink* (intra-nó) ou *InfiniBand RDMA* (inter-nó). | Busca independentemente $(TP_P, PP_P)$ ótimos para *Prefill* e $(TP_D, PP_D)$ para *Decode*; posiciona *P* e *D* para evitar saturação de *KV* inter-nó. |
| ***Splitwise*** *(ISCA '24)* | Orquestração heterogênea de *cluster* misturando *pools* ***Prompt* (H100)**, ***Token* (A100/L40S)** e ***Mixed*** de transbordo. | **Transferência de *KV* em *pipeline* camada por camada** sobrepondo computação *MLP*/próxima camada do *prefill* com transmissão *RDMA*. | Roteia dinamicamente tráfego excedente para um pequeno *pool* misto quando a demanda *P/D* muda bruscamente. |
| ***Mooncake*** *(Kimi / FAST '25)* | **Arquitetura centrada em *KVCache***: trata um *pool* distribuído de *KV cache* em todo o *cluster* como o substrato primário de agendamento. | ***Mooncake Transfer Engine* (*TE*)** sobre *RDMA* multi-*NIC*, *CPU DRAM* e *NVMe SSDs* (`Mooncake Store`). | O escalonador ***Conductor*** checa o reuso global de prefixo *KV* primeiro, roteia *prefill* apenas para *cache misses* e executa **rejeição antecipada** antes do *prefill* se o *SLO* de *Decode* não puder ser atendido. |
| ***NVIDIA Dynamo + NIXL*** | Sistema operacional modular de inferência em produção combinando ***Smart Router***, ***Planner*** e biblioteca de transporte ***NIXL***. | ***NIXL*** abstrai *UCX*, *GPUDirect RDMA*, *NVLink*, *GPUDirect Storage* e *POSIX* sob uma API assíncrona. | ***KV-aware Radix Router*** direciona requisições para nós *Prefill*/*Decode* com maior sobreposição de prefixo quente; *Planner* alterna dinamicamente papéis de nós entre *P* e *D*. |

### Padrão de Atribuição Heterogênea de Hardware

Em implantações desagregadas em produção para um modelo *FP8* de 70B–405B:
* ***Prefill Pool*:** Nós `8x H100 SXM` ou `8x B200` configurados em `TP=8`, pequena reserva de *KV cache* (apenas ~15–20% da *VRAM* necessária para *chunks* de *prefill* em voo + prefixos quentes de *system-prompt*), *MFU* máxima dos *Tensor Cores* (~55–70%).
* ***Decode Pool*:** Nós `8x H200 SXM` (141 GB *HBM3e*/GPU) configurados em `TP=4` (duas instâncias independentes de *Decode* por nó) ou nós `L40S` para modelos quantizados de 8B–70B, alocando ~70–75% da *VRAM* para blocos de *KV Cache* *PagedAttention* para suportar *batch sizes* massivos ($B = 128\text{–}512$) e alta retenção de prefixos.

---

## 3. Topologia de *Cluster* Desagregado e Ciclo de Vida da Requisição

```mermaid
flowchart TD
    Client["Aplicação Cliente (HTTP / gRPC SSE)"] --> Gateway["API Gateway e Smart Router"]
    
    subgraph ControlPlane["Plano de Controle e Índice Global de Prefixos"]
        Gateway <-->|"Consultar Hashes de Blocos (Radix Tree)"| PrefixIdx["Índice Global de Prefix Cache KV"]
        Planner["Dynamic Pool Planner (Telemetria e Autoscaling)"] -.->|"Métricas e Controle de Papel"| Gateway
    end

    Gateway -->|"1. Despachar Prompt + Faixa de Prefix Miss"| PPool
    Gateway -->|"2. Pré-Reservar Blocos KV (Admission Control)"| DPool

    subgraph PPool["Prefill Pool (Otimizado para Computação: H100 / B200, Alto TP)"]
        P1["Instância Prefill 1 (TP=8, Alto TFLOP/s)"]
        P2["Instância Prefill 2 (TP=8, Alto TFLOP/s)"]
    end

    subgraph Fabric["Plano de Transporte de Estado KV (InfiniBand NDR/XDR ou RoCEv2 + NIXL)"]
        RDMA["GPUDirect RDMA / Stream KV por Camada"]
        MKStore["Camada Distribuída de Offload KV (CPU DRAM / NVMe Mooncake Store)"]
    end

    PPool -->|"3. Transmitir Blocos KV Computados + Primeiro Token t1"| RDMA
    RDMA -->|"4. Escrita Zero-Copy em HBM Pré-Alocada"| DPool
    PPool <-->|"Leitura Opcional de Prefixo / Offload Assíncrono"| MKStore
    MKStore <-->|"Puxar Blocos de Prefixo em Cache"| DPool

    subgraph DPool["Decode Pool (Otimizado para BW de Memória / Capacidade: H200 / L40S)"]
        D1["Instância Decode 1 (Alta Capacidade HBM, Batch B)"]
        D2["Instância Decode 2 (Alta Capacidade HBM, Batch B)"]
    end

    DPool -->|"5. Transmitir Tokens t2...tK via SSE"| Gateway
    Gateway -->|"6. Resposta em Streaming"| Client
```

### Ciclo de Vida da Requisição Ponta a Ponta Passo a Passo

Entender a **fronteira exata do índice de *token*** entre *Prefill* e *Decode* previne *bugs* sutis de *off-by-one* e computação duplicada:

1. **Admissão e Consulta ao *Prefix Cache* (*Smart Router*):**
   * O cliente envia os *tokens* do *prompt* $X = [x_1, x_2, \dots, x_{L_{\text{in}}}]$.
   * O *Router* calcula *hashes* dos *chunks* do *prompt* (ex.: blocos de 16 ou 64 *tokens*) e consulta o **Índice Global de Prefixos *KV*** (*Radix Tree*). Suponha que os *tokens* $[x_1 \dots x_k]$ já existam na *VRAM* da Instância de *Decode* $D_2$ (ou *Mooncake Store*).
   * O *Router* seleciona:
     * **Instância de *Decode* ($D_2$):** Com base na afinidade de acerto de prefixo, contagem de blocos *KV* livres $\ge \lceil (L_{\text{in}} + L_{\text{max\_out}}) / \text{block\_size} \rceil$ e folga atual de *batch* sob o *SLO* de *ITL*.
     * **Instância de *Prefill* ($P_1$):** Com base na menor fila pendente de *tokens* de *prefill* ($Q_P$) e acerto local de prefixo.
2. **Pré-Alocação / Reserva de *KV*:**
   * O *Router* (ou $P_1$) envia um *RPC* leve de metadados para $D_2$ reservando os *slots* exatos de blocos *KV* de destino para os *tokens* $[x_{k+1} \dots x_{L_{\text{in}}}]$ (mais *slots* iniciais de *decode*) e recebe os descritores de destino *RDMA* de $D_2$ (`remote_va`, `rkey`).
   * *Por que reservar antes do prefill?* Se $D_2$ estiver sem memória *KV*, rejeitar ou rerrotear **antes** que $P_1$ queime *FLOPs* dos *Tensor Cores* evita computação desperdiçada (o princípio de rejeição antecipada do *Mooncake*).
3. **Execução do *Prefill* e Geração do Primeiro *Token* ($t_1$):**
   * $P_1$ executa o *forward pass* através dos *tokens* de sufixo não cacheados $[x_{k+1} \dots x_{L_{\text{in}}}]$, produzindo tensores *KV* $K_l, V_l$ para cada camada $l \in [0, L-1]$.
   * Na camada final para a posição $L_{\text{in}}$, $P_1$ projeta *logits* pela *LM Head* (`[d_model, vocab_size]`) e amostra o **primeiro *token* de saída $t_1$**.
   * *Nota Crítica:* Os próprios vetores *KV* de $t_1$ **ainda não foram computados** (porque $t_1$ acabou de ser amostrado da *saída* da posição $L_{\text{in}}$, e não alimentado como *token* de *entrada*)! $P_1$ envia imediatamente $t_1$ de volta ao Cliente/*Router* (concluindo o ***TTFT***) e garante que o *KV* para $[x_1 \dots x_{L_{\text{in}}}]$ seja transferido para $D_2$.
4. **Transferência de Estado *KV* (`P1 -> D2`):**
   * Sobre *GPUDirect RDMA* (frequentemente em *pipeline* camada por camada durante o passo 3), $P_1$ escreve os blocos *KV* para $[x_{k+1} \dots x_{L_{\text{in}}}]$ diretamente nas páginas de *HBM* reservadas de $D_2$, seguidos por um sinal de conclusão *RDMA* / notificação de dados imediatos contendo `request_id` e o ID do *token* amostrado $t_1$.
5. **Admissão no *Decode* e Laço Autorregressivo:**
   * $D_2$ acorda a requisição em seu escalonador de *Continuous Batching* na próxima fronteira de iteração.
   * No **primeiro passo de *decode*** de $D_2$, $D_2$ alimenta o *token* $t_1$ como entrada na posição $L_{\text{in}} + 1$, dá atenção sobre o *KV cache* transferido $[x_1 \dots x_{L_{\text{in}}}]$, armazena o par *KV* recém-computado de $t_1$ e amostra o *token* **$t_2$**.
   * Passos subsequentes produzem $t_3, \dots, t_K$ em cadência estável de *ITL* até `EOS` ou `max_tokens`.
6. **Conclusão e Retenção de *KV*:**
   * Após a conclusão, $D_2$ retém os blocos *KV* do *prompt* em seu ***LRU Prefix Cache* local** (e opcionalmente faz *offload* assíncrono para o *Mooncake CPU/NVMe Store*) antes de reciclar os blocos para requisições futuras.

```mermaid
sequenceDiagram
    autonumber
    participant Client as "Cliente"
    participant Router as "Smart Router"
    participant Prefill as "Instância Prefill (P1)"
    participant RDMA as "Transporte NIXL / RDMA"
    participant Decode as "Instância Decode (D2)"

    Client->>Router: POST /v1/chat/completions (Prompt X[1..L_in])
    Router->>Router: Hash dos blocos do prompt e consulta ao Índice Global de Prefixos
    Router->>Decode: Reservar blocos KV para sufixo + saída (retorna rkey, VAs dos blocos)
    Decode-->>Router: ACK de Reserva (lease_id, descritores de destino)
    Router->>Prefill: Agendar Prefill(X[k+1..L_in], request_id, descritores_destino)
    
    loop Para camadas l = 0 até L-1 (Sobreposição em Pipeline)
        Prefill->>Prefill: Computar Atenção K_l, V_l e MLP para camada l
        Prefill->>RDMA: GPUDirect RDMA_WRITE Assíncrono (KV Camada l -> Decode HBM)
    end

    Prefill->>Prefill: LM Head + Amostrar primeiro token t1 na pos L_in
    Prefill-->>Router: Emitir t1 imediatamente (fronteira de TTFT)
    Router-->>Client: Chunk SSE: token t1
    RDMA->>Decode: RDMA_WRITE_WITH_IMM (camada final completa + metadados de t1)
    
    Decode->>Decode: Admitir requisição no Laço de Decode Continuous Batching
    loop Passos de Decode i = 2 até K (Meta ITL <= 30 ms)
        Decode->>Decode: Forward pass em t_(i-1) atendendo sobre KV[1..L_in+i-2] -> amostrar t_i
        Decode-->>Router: Transmitir token t_i
        Router-->>Client: Chunk SSE: token t_i
    end
    Decode->>Decode: Requisição EOS -> mover blocos KV para Prefix LRU / Free List
```

---

## 4. Modos de Falha e Casos de Borda em Produção

Desagregar o estado entre dois *pools* de nós introduz modos de falha de sistemas distribuídos ausentes no *serving* de nó único:

### 1. *KV OOM* no *Decode* e *Deadlock* de *Backpressure*
* **Sintoma:** O *Prefill* termina de computar tensores *KV* e bloqueia esperando que uma instância de *Decode* aceite a transferência; enquanto isso, instâncias de *Decode* estão 100% cheias com sequências ativas esperando para terminar a geração, fazendo a *VRAM* da GPU de *Prefill* encher com *KV caches* encalhados.
* **Mitigação:**
  * **Pré-Alocação com *Leases* de *Timeout*:** Nunca inicie o *Prefill* até que o *Decode* confirme a reserva de blocos.
  * **Preempção de *KV* / *Fallback* de *Offload* para CPU:** Se o *Decode* atingir 98% da capacidade *KV* devido a gerações de saída inesperadamente longas, o *Decode* despeja blocos de *prefix cache* de menor prioridade ou pausa/troca uma requisição de *decode* de baixa prioridade para a *CPU DRAM* via *PCIe* em vez de travar transferências *RDMA* entrantes.
  * **Rejeição Antecipada (*Early Rejection*):** Rejeite chegadas excedentes no *Router* com HTTP `429 / 503` quando a saturação projetada de memória do *Decode* exceder um limiar de segurança (ex.: 90%).

### 2. Reservas Órfãs (Queda do *Prefill* Após Reserva)
* **Sintoma:** O *Decode* reserva 2.000 blocos *KV* para uma requisição de 32k *tokens*, e então o trabalhador de *Prefill* sofre *OOM* ou um *reset* de GPU *XID* antes de concluir a transferência *RDMA*. Esses 2.000 blocos vazam permanentemente no *Decode*.
* **Mitigação:** Toda reserva de *KV* carrega um ***TTL lease*** estrito (ex.: `max(5s, 2 * estimated_prefill_time)`). Se a notificação de conclusão *RDMA* não chegar antes do vencimento do *lease*, o gerenciador de blocos do *Decode* recupera automaticamente os blocos reservados.

### 3. *Timeout* de Transferência *RDMA* / Erro de *QP* no Meio do *Stream*
* **Sintoma:** Uma oscilação de *link*, *timeout* de pausa *PFC* ou preempção de nó *Decode* quebra um *Queue Pair* *RDMA* ativo enquanto a camada 42 de 80 está em voo.
* **Mitigação:**
  * **Nova Tentativa pelo Lado do *Prefill* para *Decode* Par:** Se o *Prefill* ainda mantiver os blocos *KV* computados em um anel local de *staging* de vida curta, o *Router* seleciona uma instância de *Decode* reserva saudável $D_3$ e reexecuta a transferência *KV* sem recomputar o *Prefill*.
  * **Recomputação *Stateless* do *Prefill*:** Se o *Prefill* já despejou os blocos, o *Router* repete transparentemente a requisição em outro par `(Prefill, Decode)` (antes de emitir $t_1$ ao cliente).

### 4. Coerência de *Prefix Cache* e *Caching* Assimétrico
* **Sintoma:** O *Decode* $D_2$ detém um prefixo quente `[x_1 .. x_k]` na *VRAM*, mas o *Prefill* $P_1$ **não** o possui. Para computar a atenção de `[x_{k+1} .. x_{L_in}]`, $P_1$ precisa do *KV cache* de `[x_1 .. x_k]`!
* **Mitigação (3 Padrões Arquiteturais):**
  1. **Puxar Prefixo do *Decode*/*Mooncake* para o *Prefill*:** $P_1$ faz `RDMA_READ` dos blocos *KV* de prefixo em *cache* de $D_2$ (ou *Mooncake Store*) antes de rodar a atenção no sufixo (eficiente apenas quando $k \gg L_{\text{in}} - k$ e a largura de banda da rede é alta).
  2. **Armazenamento Distribuído Compartilhado de *KV*:** Tanto $P$ quanto $D$ puxam/empurram blocos de prefixo para um armazenamento central *RDMA* em *DRAM*/*NVMe* (*Mooncake*).
  3. **Recomputação Apenas do Prefixo no *Prefill* vs. Roteamento Seletivo:** Se $k$ for pequeno em relação ao custo de transferência na rede, recomputar $k$ em $P_1$ a 1.979 TFLOP/s pode ser mais rápido do que buscar pela rede; para prefixos massivos ($k > 8,192$), o *Router* usa ***Prefix-Aware Sticky Routing*** ou puxa do *Mooncake Store*.

---

> **Navegação:** [Ant.: 01 — Malhas de Rede de Alta Velocidade](./01-high-speed-network-fabrics.md) | [Índice do Estágio 9](./README.md) | **Próximo:** [03 — Transporte de Estado *KV*](./03-kv-state-transport.md)