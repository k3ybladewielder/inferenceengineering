# 01 — Escalonamento Dinâmico e *Continuous Batching*

[Visão Geral do Estágio 4](./README.md) | [Próximo: 02 — Gerenciamento Paginado de Memória e *PagedAttention*](./02-paged-memory-management-pagedattention.md)

---

Servidores modernos de modelos de linguagem lidam com milhares de requisições de usuários que chegam de forma imprevisível e produzem respostas de comprimentos drasticamente diferentes. Este módulo explica como os sistemas de *serving* agrupam essas requisições em hardware gráfico sem desperdiçar memória nem deixar processadores rápidos ociosos.

## Conceitos e Terminologia

Todos os termos técnicos, unidades de hardware e mecanismos de escalonamento usados neste módulo são definidos abaixo em ordem de dependência:

* ***Token* e Vocabulário:** Um ***token*** é a unidade básica de texto (uma palavra, subpalavra ou sinal de pontuação) mapeada para um ID inteiro no dicionário do modelo (**vocabulário**).
* ***Forward Pass* e Geração Autorregressiva:** Um ***forward pass*** é uma execução completa das camadas da rede neural dos *tokens* de entrada até as probabilidades de saída. A inferência **autorregressiva** em *Transformers* gera texto um *token* por vez, realimentando cada novo *token* produzido para prever o próximo.
* **Tensor:** Um *array* multidimensional de números (por exemplo, um vetor 1D, matriz 2D ou *array* 3D `[batch, sequence, hidden_dim]`) processado pela GPU.
* ***FP16* / *BF16*:** Formatos de número em ponto flutuante de 16 bits (*Half Precision* e *Brain Float 16*). Cada número ocupa **2 bytes** de memória e é o padrão para armazenar pesos e ativações do modelo.
* ***FLOP*, *FLOPs* e *TFLOP/s*:** Um ***FLOP*** é uma única operação aritmética em ponto flutuante (como multiplicar ou somar dois números decimais). ***FLOPs*** é a contagem total de operações, e ***TFLOP/s*** corresponde a trilhões de operações por segundo.
* ***HBM* (*High Bandwidth Memory*) / *VRAM*:** Memória de alta velocidade (*Video RAM*, por exemplo, *HBM3* em uma NVIDIA H100 SXM) montada diretamente no pacote da GPU para armazenar pesos do modelo, ativações intermediárias e o estado de atenção em *cache*.
* ***Tensor Cores*:** Unidades de hardware especializadas em matemática matricial dentro de GPUs modernas que executam multiplicações de matrizes muito mais rápido do que núcleos de propósito geral.
* ***GEMM* vs. *GEMV*:** ***GEMM*** (*General Matrix-Matrix Multiplication*) multiplica duas matrizes 2D; ***GEMV*** (*General Matrix-Vector Multiplication*) multiplica uma matriz 2D por um único vetor 1D.
* ***Arithmetic Intensity* ($I$), *Ridge Point* e *Memory-Bound* vs. *Compute-Bound*:** ***Arithmetic intensity*** é a razão entre operações matemáticas executadas e bytes movidos da *HBM* ($\text{FLOPs/byte}$). Uma carga de trabalho é ***memory-bandwidth-bound*** se a velocidade de transferência da *HBM* limita o desempenho, e ***compute-bound*** se a velocidade matemática dos *Tensor Cores* limita o desempenho. O ***ridge point*** é a intensidade aritmética exata em que a velocidade de computação e a largura de banda da *HBM* se equilibram.
* ***MFU* (*Model FLOPs Utilization*):** A fração do pico teórico de *FLOP/s* de uma GPU efetivamente gasta em matemática útil do modelo, em vez de aguardar memória ou *overhead*.
* ***KV Cache* (*Key-Value Cache*):** Vetores intermediários de ***Key*** e ***Value*** armazenados de *tokens* anteriores nas camadas de Atenção, evitando que o modelo os recompute a cada novo passo de *token*.
* ***Prefill* vs. *Decode*:** ***Prefill*** é a primeira fase de uma requisição, processando todos os $L_{\text{in}}$ *tokens* do *prompt* em paralelo via *GEMMs* *compute-bound*. ***Decode*** é a segunda fase, gerando 1 *token* de saída por passo via *GEMVs* *memory-bandwidth-bound*.
* **Camadas Lineares e de Normalização em *Transformers*:** Operações padrão dentro de cada camada — **`Embedding`** (ID do *token* $\to$ vetor), **`RMSNorm`** (normalização de magnitude vetorial), **`QKV` / `O`** (projeções de *Query*, *Key*, *Value* e *Output* da Atenção), **`RoPE`** (*Rotary Position Embedding*, codificando a ordem dos *tokens*), **`SwiGLU` MLP** (rede *feed-forward* com *gating*) e **`LM Head`** (projeção final que pontua todo *token* do vocabulário).
* ***Batch Size* ($B$) e *Effective Batch Size* ($B_{\text{eff}}$):** O número de requisições independentes processadas juntas em um único *forward pass* da GPU.
* ***Throughput* e *SLOs* (*TTFT*, *ITL* / *TPOT*, *Tail Latency*):** ***Throughput*** é o total de *tokens* gerados por segundo considerando todos os usuários. Um ***Service Level Objective* (*SLO*)** é uma meta de desempenho: ***TTFT*** (*Time To First Token*) é a espera desde a chegada da requisição até o primeiro *token* de saída; ***ITL*** (*Inter-Token Latency*) ou ***TPOT*** (*Time Per Output Token*) é o intervalo entre *tokens* de saída consecutivos; ***$P95$/$P99$ tail latency*** mede os 5% ou 1% de requisições mais lentas.
* **`<EOS>`, `<PAD>`, `max_tokens` e `max_model_len`:** **`<EOS>`** (*End-of-Sequence*) é um *token* especial que sinaliza que a geração terminou; **`<PAD>`** é um *token* de preenchimento fictício usado para igualar comprimentos de tensores; **`max_tokens`** limita o comprimento de saída de uma requisição; **`max_model_len`** é a janela máxima total de contexto do modelo.
* ***Static Batching* vs. *Continuous Batching* (estilo *Orca*):** ***Static batching*** agrupa requisições em um tensor retangular fixo e espera até que *todas* as requisições terminem antes de admitir novas. ***Continuous (iteration-level) batching*** reavalia o *batch* antes de cada *forward pass* individual, liberando imediatamente requisições finalizadas e admitindo as que estão aguardando.
* ***Selective Batching* e *Ragged Tensors*:** Empacotamento de *tokens* ativos de requisições em diferentes comprimentos/fases em um único ***ragged tensor*** 2D sem *padding* (`[total_scheduled_tokens, d_model]`) para camadas independentes de *token*, enquanto metadados de fronteira de sequência (`cu_seqlens_q`, `seq_lens`, `block_tables`) são passados apenas para os *kernels* de Atenção sensíveis à sequência (**FlashAttention `varlen`**, **PagedAttention**, **FlashInfer**).
* **Blocos Físicos *KV*, *Chunked Prefill* e *Watermark*:** Pedaços de tamanho fixo da *HBM* (por exemplo, 16 *tokens*/bloco) alocados sob demanda para guardar dados do *KV Cache*. ***Chunked prefill*** divide *prompts* longos em orçamentos menores de *tokens* ($C$ *tokens*/passo) para que os *decodes* não travem. Uma ***watermark*** mantém uma pequena porcentagem de blocos livres para que requisições em execução possam crescer sem despejo imediato.
* ***Host CPU RAM*, *Pinned Memory*, *PCIe* e *DMA* (`cudaMemcpyAsync`):** Memória principal do sistema ligada à CPU; ***pinned memory*** é travada na RAM física para que o sistema operacional não a mova para o disco (*swap*), permitindo que o mecanismo de ***DMA*** (*Direct Memory Access*) copie dados de forma assíncrona pelo barramento ***PCIe*** entre *Host* (CPU) e *Device* (GPU) (**H2D** / **D2H**) via `cudaMemcpyAsync`.
* **Preempção (*LIFO*, *Recomputation* vs. *CPU Swap*, *Thrashing*):** Despejar uma requisição ativa quando os blocos *KV* livres na GPU chegam a zero — tipicamente escolhendo a requisição mais recente (**LIFO**, *Last-In, First-Out*) — seja descartando seu *KV Cache* e reexecutando o *prefill* mais tarde (***recomputation***) ou copiando seus blocos para a RAM da CPU (***CPU swap***). ***Thrashing*** ocorre quando requisições repetidamente despejam e readmitem umas às outras sem avançar.
* ***GQA*, *MLA*, *TP* e *OOM*:** ***GQA*** (*Grouped-Query Attention*) e ***MLA*** (*Multi-Head Latent Attention*) comprimem representações de *Key*/*Value* para encolher o tamanho de *KV* por *token*. ***TP*** (*Tensor Parallelism*) divide as camadas do modelo entre múltiplas GPUs. ***OOM*** (*Out-of-Memory*) é uma falha fatal causada pelo esgotamento da *HBM* da GPU.

---

## 1. Motivação pelos Primeiros Princípios: Por que o *Batching* Governa a Economia do *Decode*

Relembre da Fase 1 (Estágio 3) que a inferência autorregressiva de *Transformers* possui duas fases fisicamente distintas:

* ***Prefill*:** Processa todos os $L_{\text{in}}$ *tokens* do *prompt* em paralelo. Uma única sequência de $L_{\text{in}} = 1024$ *tokens* realiza multiplicações matriz-matriz (*GEMMs*) com *arithmetic intensity* $I \approx 1024$ FLOPs/elemento (para *BF16*, $\approx 512$ FLOPs/byte), saturando os *Tensor Cores* (*compute-bound*).
* ***Decode*:** Gera 1 *token* por *forward pass* por sequência. Com *batch size* $B = 1$, toda camada linear (`QKV`, `O`, `Gate/Up/Down` *MLP*, `LM Head`) executa uma multiplicação matriz-vetor (*GEMV*), lendo $W$ bytes de pesos do modelo da *HBM* para realizar $\approx 2P$ FLOPs:
  $$I_{\text{decode}}(B=1) \approx \frac{2P}{2P} = 1 \text{ FLOP/byte (em BF16/FP16)}$$
  Em uma NVIDIA H100 SXM ($989\text{ TFLOP/s}$ *BF16*, $3.35\text{ TB/s}$ *HBM3*), o *ridge point* é $\frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/byte}$. Em $B=1$, a GPU atinge $<0.4\%$ de *Model FLOPs Utilization* (*MFU*) porque os *Tensor Cores* passam >99% de cada passo travados esperando os pesos saírem da *HBM*.

Agrupar $B$ requisições independentes de *decode* em um *batch* carrega os pesos do modelo da *HBM* **uma única vez** por passo e os multiplica por $B$ vetores de ativação simultaneamente:

$$I_{\text{decode}}(B) \approx \frac{2PB}{2P + 2 \cdot B \cdot d_{\text{act}} + S_{\text{KV\_read}}} \approx B \text{ FLOPs/byte (para } B \text{ pequeno)}$$

Em termos de PyTorch, uma camada linear de *decode* com uma única requisição calcula `y = x @ W.T`, onde `x` tem formato `[1, d_model]` e `W` tem formato `[d_out, d_model]`. Como `x` contém apenas uma linha, cada peso em `W` precisa ser transmitido da *HBM* apenas para realizar uma única multiplicação-acumulação, deixando os *Tensor Cores* ociosos por mais de 99% do passo. Quando agrupamos $B$ requisições em `X` de formato `[B, d_model]`, `X @ W.T` ainda lê `W` da *HBM* **uma vez**, mas reutiliza cada peso carregado ao longo de $B$ linhas — multiplicando a *arithmetic intensity* por $B$ enquanto quase não altera o tempo de transferência dos pesos.

Até a barreira de capacidade de memória (esgotamento do *KV Cache*) ou até o *ridge point* computacional, aumentar o *effective batch size* $B_{\text{eff}}$ aumenta o *throughput* total do sistema ($\text{tokens/seg}$) quase linearmente, enquanto quase não altera a latência por passo ($\text{ITL}$).

O desafio central de sistemas no *serving* de LLMs é **manter um *effective batch size* $B_{\text{eff}}$ elevado quando requisições chegam de maneira estocástica e possuem comprimentos de *prompt* ($L_{\text{in}}$) extremamente heterogêneos e comprimentos de saída ($L_{\text{out}}$) imprevisíveis**.

---

## 2. *Static Batching* vs. *Continuous (Iteration-Level) Batching*

### 2.1 *Static Batching* (Escalonamento em Nível de Requisição)

Na inferência clássica de *deep learning* (por exemplo, classificação de imagens com ResNet ou o *static batching* inicial do FasterTransformer/Triton), o escalonador agrupa $B$ requisições em um tensor retangular fixo `[B, L_max]` (assim como `torch.stack` exige formatos uniformes em todo o *batch*) e **não pode admitir novas requisições nem liberar requisições concluídas até que todas as requisições do *batch* tenham emitido `<EOS>` ou atingido `max_tokens`**.

Isso cria duas fontes severas de desperdício de hardware:

#### A. Desperdício por *Padding* de *Prompt*
Como um tensor denso de *prefill* em *batch* exige uma dimensão de sequência uniforme, *prompts* mais curtos recebem preenchimento à direita ou à esquerda com *tokens* `<PAD>` até $L_{\max}^{\text{in}} = \max_{i=1..B} L_i^{\text{in}}$:

$$\text{Padding Tokens} = B \cdot \max_{i=1..B} L_i^{\text{in}} - \sum_{i=1}^{B} L_i^{\text{in}}$$

Cada *token* `<PAD>` participa das projeções *QKV*, das multiplicações matriciais de Atenção (em que `attention_mask` apenas zera as pontuações de *padding* *depois* que `Q @ K.T` já foi computado), das projeções *MLP*, e consome *slots* do *KV Cache*, a menos que seja explicitamente removido.

#### B. Desperdício por Bolhas de *EOS* (Problema dos Retardatários)
Durante o *decode*, as requisições terminam em passos completamente diferentes. Suponha que $B = 4$ requisições entrem juntas e seus comprimentos reais de saída sejam $L_{\text{out}} = [12, 25, 40, 512]$.
* A Requisição 1 termina no passo 12, mas seu *slot* no *batch* permanece ocupado e mascarado pelos próximos **500 passos**!
* A Requisição 2 fica ociosa por **487 passos**; a Requisição 3 fica ociosa por **472 passos**.
* Enquanto isso, novas requisições paradas na fila de entrada ficam bloqueadas de entrar na GPU até que o passo 512 seja concluído.

#### Cálculo Concreto de Eficiência
Para um *static batch* de $B$ requisições, defina a utilização efetiva de *tokens* $\eta_{\text{static}}$ como a razão entre *tokens* úteis computados e o total de *slot-iterations* consumidas ao longo de *prefill* e *decode*:

$$\eta_{\text{static}} = \frac{\sum_{i=1}^{B} (L_i^{\text{in}} + L_i^{\text{out}})}{B \cdot \left(\max_{i} L_i^{\text{in}} + \max_{i} L_i^{\text{out}}\right)}$$

Considere $B = 4$ requisições com $(L_i^{\text{in}}, L_i^{\text{out}}) = \{(50, 10), (100, 30), (80, 50), (500, 400)\}$:
* *Tokens* úteis: $(50+10) + (100+30) + (80+50) + (500+400) = 60 + 130 + 130 + 900 = 1{,}220$ *tokens*.
* *Slot-iterations* estáticas: $4 \times (500 + 400) = 3{,}600$ *slot-iterations*.
* $\eta_{\text{static}} = \frac{1{,}220}{3{,}600} = 33.9\%$. Dois terços da capacidade de *batch* da GPU são queimados em *padding* e bolhas pós-*EOS*!

---

### 2.2 *Continuous Batching* (Escalonamento em Nível de Iteração / Estilo *Orca*)

Introduzido pelo **Orca** (Yu et al., OSDI 2022) e refinado pelo **vLLM** e **SGLang**, o ***Continuous Batching*** altera a granularidade de escalonamento do **nível de requisição** para o **nível de iteração** (um único *forward pass* produzindo 1 *token* por sequência ativa):

1. **Saída Imediata:** No instante em que a Requisição $i$ emite `<EOS>` (ou uma sequência de parada / `max_tokens`), seus blocos de *KV Cache* são liberados ao final daquela exata iteração e seu *slot* é imediatamente recuperado.
2. **Admissão Imediata:** No início da iteração imediatamente seguinte, o escalonador empacota requisições recém-chegadas da fila `waiting` no *batch* ativo junto com as requisições de *decode* em andamento.
3. **Zero *Padding* via *Selective Batching* e *Ragged Tensors*:**
   Por que requisições em posições de sequência completamente diferentes (por exemplo, Req A no passo 42 de *decode*, Req B no passo 310 de *decode*, Req C fazendo *prefill* de 128 *tokens*) podem rodar em um **único *forward pass***?
   Por causa de uma propriedade estrutural da arquitetura *Transformer*:
   * **Operadores Independentes de *Token* (95%+ dos *FLOPs* e pesos):** `Embedding`, `RMSNorm`, `QKV Projection`, `RoPE` (usando um vetor explícito `position_ids` por *token*), `Output Projection`, `SwiGLU MLP` e `LM Head` tratam cada *token* de maneira independente. Em vez de um tensor 3D com *padding* `[3, 128, d_model]`, o *engine* concatena todos os *tokens* ativos ao longo do eixo de sequência em um ***ragged tensor* 2D achatado e sem *padding*** de formato `[total_scheduled_tokens, d_model]` (aqui `1 + 1 + 128 = 130` linhas), acompanhado por `position_ids = [42, 310, 0, 1, ..., 127]` para que o `RoPE` aplique a rotação posicional exata a cada *token*.
   * **Operador Dependente de Sequência (apenas Atenção):** Somente a Atenção precisa saber quais *tokens* pertencem a qual requisição e onde reside o *KV Cache* de cada requisição. *Kernels* modernos de atenção (*FlashAttention `varlen`*, *PagedAttention*, *FlashInfer*) aceitam metadados *ragged* — como `cu_seqlens_q = [0, 1, 2, 130]` (comprimentos cumulativos de *query* marcando fronteiras de sequência dentro do tensor 2D achatado), `seq_lens` e `block_tables` — de modo que executam atenção por sequência sem *padding* retangular.

No nosso exemplo anterior, assim que a Req 1 termina no passo 10, uma nova requisição entra no passo 11. A utilização efetiva de *slots* $\eta_{\text{continuous}}$ se aproxima de **95%–100%** sempre que há trabalho pendente na fila, gerando tipicamente **2x a 10x mais *throughput*** sob distribuições realistas de comprimento do ShareGPT/chat (que seguem distribuições de cauda pesada *log-normal* ou de *Pareto*).

---

### 2.3 Linha do Tempo de Execução: *Static Batching* vs. *Continuous Batching*

```mermaid
sequenceDiagram
    autonumber
    participant Q as Fila de Requisições
    participant Sched as Escalonador
    participant GPU as Worker GPU

    Note over Q,GPU: Static Batching (Sincronização em Nível de Requisição)
    Q->>Sched: Req1 (L_out=2), Req2 (L_out=4) chegam
    Sched->>GPU: Batch [Req1, Req2] Prefill (Req1 com padding até max L_in)
    GPU-->>Sched: Passo 1 tokens (Req1, Req2)
    GPU-->>Sched: Passo 2 tokens (Req1=EOS, Req2)
    Note right of Q: Req3 chega aqui (precisa esperar!)
    Sched->>GPU: Passo 3 [Req1=PAD_BUBBLE, Req2]
    GPU-->>Sched: Passo 3 token (Req2)
    Sched->>GPU: Passo 4 [Req1=PAD_BUBBLE, Req2=EOS]
    GPU-->>Sched: Passo 4 Batch Concluído -> Finalmente admite Req3

    Note over Q,GPU: Continuous Batching (Escalonamento em Nível de Iteração)
    Q->>Sched: Req1 (L_out=2), Req2 (L_out=4) chegam
    Sched->>GPU: Iter 1 Packed Ragged [Req1, Req2]
    GPU-->>Sched: Iter 1 saídas
    Sched->>GPU: Iter 2 Packed Ragged [Req1, Req2]
    GPU-->>Sched: Iter 2 saídas (Req1=EOS -> Libera KV de Req1!)
    Note right of Q: Req3 admitida imediatamente na Iter 3
    Q->>Sched: Remove Req3 da fila
    Sched->>GPU: Iter 3 Packed Ragged [Req2(decode), Req3(prefill)]
    GPU-->>Sched: Iter 3 saídas (zero bolha ociosa)
```

---

## 3. Filas do Escalonador e Máquina de Estados das Requisições

Um escalonador de *continuous batching* em produção (exemplificado pelo `Scheduler` do vLLM, pelo `Scheduler` do SGLang e pelo `BatchManager` do TensorRT-LLM) particiona todas as requisições não terminais entre três filas lógicas com base em **onde seu estado de *KV Cache* reside no momento**:

| Fila | Localização do *KV Cache* | Status de Execução | Gatilhos de Transição |
| :--- | :--- | :--- | :--- |
| **`waiting`** | Nenhum alocado (ou descartado em preempção por *recomputation*) | Na fila para *Prefill* | Entra na chegada HTTP; move-se para `running` quando blocos *KV* e orçamento de *tokens* permitem; retorna para cá se sofrer preempção via ***recomputation***. |
| **`running`** | Alocado na ***HBM* da GPU** (*VRAM*) | Ativa no *batch* da iteração atual/próxima | Avança 1 *token* (*decode*) ou $C$ *tokens* (*chunked prefill*) por passo; move-se para `finished` em *EOS*/`max_tokens`, ou é despejada para `waiting`/`swapped` se os blocos *KV* da GPU se esgotarem. |
| **`swapped`** | Descarregado para ***Host CPU RAM*** (*pinned memory*) | Suspensa (pausada) | Entra quando despejada de `running` via ***CPU swap***; priorizada para retornar (*swap back*) a `running` assim que blocos livres suficientes na GPU se acumulam. |

### 3.1 Transições de Estado do Escalonador e Fluxo de Preempção

```mermaid
flowchart TD
    Arrival["Chegada de Nova Requisição"] --> Waiting["Fila WAITING\n(Sem Blocos KV na GPU)"]
    Waiting -->|"Admitir: free_blocks >= needed_blocks\ne seqs < max_num_seqs"| Running["Fila RUNNING\n(Blocos KV na HBM da GPU)"]
    Running -->|"Passo Concluído:\nEOS ou max_tokens"| Finished["FINISHED\n(Liberar Blocos KV da GPU)"]
    Running -->|"Passo Precisa de Novo Bloco\nE free_blocks == 0"| Preempt{"Política de Preempção"}
    Preempt -->|"Recompute\n(Padrão em GPUs pequenas/rápidas)"| Reset["Descartar Blocos KV\nConcatenar saída ao prompt\nResetar computed_tokens = 0"]
    Reset --> Waiting
    Preempt -->|"CPU Swap\n(Recomputação cara / KV grande)"| SwapOut["Cópia D2H Assíncrona de Blocos KV\npara Pinned Host RAM"]
    SwapOut --> Swapped["Fila SWAPPED\n(Blocos KV na RAM da CPU)"]
    Swapped -->|"Blocos Livres na GPU\n>= watermark + req_blocks"| SwapIn["Cópia H2D Assíncrona de Blocos KV\nde Volta para HBM da GPU"]
    SwapIn --> Running
```

---

## 4. *Loop* de Escalonamento por Iteração Passo a Passo

Diferente do *static batching*, o escalonador executa um *loop* de decisão determinístico na CPU **antes de cada *forward pass* individual na GPU** (tipicamente levando $50\text{–}500\,\mu\text{s}$, ou sobreposto assincronamente com o passo $t-1$ da GPU). A CPU atua como orquestradora: ela decide quais IDs de *tokens* empacotar no *ragged tensor* `[total_scheduled_tokens, d_model]` e quais ponteiros de blocos *KV* passar para os *kernels* da GPU.

Considere que o *engine* impõe três limites rígidos de capacidade:
1. $B_{\max}$ (`max_num_seqs`): Número máximo de sequências concorrentes em `running` (limita os metadados de *block-table* de *KV* e os limites de *grid* dos *kernels* CUDA).
2. $T_{\max}$ (`max_num_batched_tokens`): Máximo de *tokens* totais (*prefill* + *decode*) empacotados em um *forward pass* (limita o pico de *VRAM* de ativação dos tensores `[total_scheduled_tokens, d_model]` e limita a latência por passo).
3. $N_{\text{free}}$ (`num_free_gpu_blocks`): Blocos físicos *KV* disponíveis no *pool* de blocos da GPU. Como blocos *KV* armazenam um número fixo de *tokens* (por exemplo, 16), uma requisição de *decode* em execução só consome um novo bloco quando seu comprimento cruza uma fronteira de bloco (`pos % 16 == 0`); se `N_free == 0` nessa fronteira, o escalonador precisa aplicar preempção à requisição mais recente (`running.pop()`, *LIFO*) porque ela acumulou a menor quantidade de trabalho já realizado (*sunk work*).

### 4.1 Algoritmo Exato de `schedule()` por Iteração

```python
def schedule_iteration(waiting, running, swapped, kv_pool, max_num_seqs, max_num_batched_tokens):
    scheduled_prefills = []
    scheduled_decodes = []
    preempted = []
    token_budget = max_num_batched_tokens

    # Fase 1: Escalonar sequências atualmente em RUNNING (priorizando decode)
    # Processa em ordem de chegada (mais antigas primeiro) para que as mais novas sejam vítimas de preempção
    new_running = []
    for req in running:
        if len(new_running) >= max_num_seqs or token_budget < 1:
            break

        # Verifica se anexar 1 novo token cruza uma fronteira de bloco (pos % block_size == 0)
        while not kv_pool.can_append_slot(req):
            # Memória KV da GPU esgotada! Precisa aplicar preempção a uma vítima.
            if len(running) > 1 and running[-1] != req:
                victim = running.pop()  # Vítima LIFO: requisição mais recente
                preempt_request(victim, kv_pool, waiting, swapped)
                preempted.append(victim)
            else:
                # Auto-preempção caso req não caiba nem sozinha
                preempt_request(req, kv_pool, waiting, swapped)
                preempted.append(req)
                req = None
                break

        if req is not None:
            kv_pool.append_slot(req)
            new_running.append(req)
            scheduled_decodes.append(req)
            token_budget -= 1

    # Fase 2: Retomar requisições em SWAPPED (somente se não houve preempções neste passo)
    if not preempted:
        while swapped and len(new_running) < max_num_seqs:
            req = swapped[0]
            if kv_pool.can_swap_in(req) and token_budget >= 1:
                swapped.popleft()
                kv_pool.swap_in(req)  # Enfileira cudaMemcpyAsync H2D
                kv_pool.append_slot(req)
                new_running.append(req)
                scheduled_decodes.append(req)
                token_budget -= 1
            else:
                break

    # Fase 3: Admitir requisições em WAITING (Prefill) se sobrarem blocos e orçamento de tokens
    if not preempted and not swapped:
        while waiting and len(new_running) < max_num_seqs and token_budget > 0:
            req = waiting[0]
            num_prompt_tokens = len(req.prompt_token_ids)
            if num_prompt_tokens > token_budget:
                # Sem chunked prefill, aguarda até haver orçamento suficiente livre
                break
            if kv_pool.can_allocate_prefill(req):
                waiting.popleft()
                kv_pool.allocate(req)
                new_running.append(req)
                scheduled_prefills.append(req)
                token_budget -= num_prompt_tokens
            else:
                break

    running[:] = new_running
    return scheduled_prefills, scheduled_decodes
```

Observe a invariante estrita imposta na **Fase 2 e na Fase 3**:
* Se `preempted` não estiver vazio (significando que os blocos *KV* da GPU atingiram 100% de saturação durante a Fase 1), **nem requisições de `swapped` nem de `waiting` podem ser admitidas**, evitando *thrashing*/*ping-pong* no qual a Requisição A é despejada para que a Requisição B tome imediatamente seus blocos e seja despejada no passo seguinte.
* Além disso, os *engines* tipicamente impõem uma ***watermark*** (por exemplo, manter $10\%$ dos blocos da GPU livres antes de permitir admissões de `waiting`) para que as sequências de *decode* em `running` tenham folga para crescer por vários passos sem disparar preempção imediata.

---

## 5. Mecânica de Preempção de Requisições: *Recomputation* vs. *CPU Swapping*

Como os comprimentos de saída $L_{\text{out}}$ são desconhecidos no momento da admissão, um escalonador não pode reservar `max_model_len` blocos *KV* antecipadamente sem recriar desperdício estático de memória. Consequentemente, quando muitas requisições de saída longa crescem simultaneamente, `num_free_gpu_blocks` pode chegar a **0** no meio da geração.

Quando uma requisição em execução precisa de um novo bloco *KV* e nenhum está livre, o escalonador precisa aplicar **preempção** a uma sequência vítima (tipicamente *LIFO* — a sequência admitida mais recentemente, que acumulou menos trabalho perdido e preserva justiça para requisições mais antigas). Existem dois mecanismos de recuperação:

### 5.1 *Recomputation* (Descartar e Reexecutar *Prefill*)
1. Libere todos os blocos *KV* físicos da GPU mantidos pela requisição vítima.
2. Anexe os *tokens* gerados até o momento ($y_1, \dots, y_t$) ao *prompt* da vítima:
   $$\text{new\_prompt} = [x_1, \dots, x_{L_{\text{in}}}, y_1, \dots, y_t]$$
3. Resete `num_computed_tokens = 0` e recoloque a vítima na **frente** de `waiting` (para que ela retome antes de requisições mais novas na fila assim que houver espaço).
4. Quando readmitida, o *engine* executa um único ***prefill* paralelo** sobre todos os $L_{\text{in}} + t$ *tokens* para regenerar o *KV Cache* e então continua decodificando o *token* $y_{t+1}$.

### 5.2 *CPU Swapping* (Descarregar e Recarregar)
1. Aloque blocos correspondentes em ***pinned-RAM*** na memória da CPU *Host*. Em termos de PyTorch, isso é análogo a `tensor.pin_memory()` seguido por `.to("cuda", non_blocking=True)`: a memória normal do sistema operacional é *pageable* (o SO pode movê-la ou fazer *swap* para o disco), o que impede o mecanismo de *Direct Memory Access* (*DMA*) da GPU de copiá-la diretamente. Travar páginas na RAM física habilita transferências *DMA* assíncronas pelo barramento *PCIe* sem travar a CPU.
2. Emita cópias *DMA* assíncronas GPU $\rightarrow$ CPU (`cudaMemcpyAsync(..., cudaMemcpyDeviceToHost)`) em uma *CUDA copy stream* dedicada para cada bloco *KV* da vítima, sobrepondo a transferência com a computação ativa da GPU.
3. Libere os blocos físicos da GPU e mova a requisição para `swapped`.
4. Quando blocos da GPU forem liberados posteriormente, emita `cudaMemcpyAsync(..., cudaMemcpyHostToDevice)` para restaurar os blocos *KV* e retomar o *decode* a partir do *token* $t+1$ sem reexecutar as camadas do *Transformer*.

### 5.3 Análise Quantitativa de *Break-Even*: *Recomputation* vs. *Swap*

Qual estratégia é mais rápida? Compare a **latência de ida e volta no *PCIe*** (*swap-out* + *swap-in*) contra a **latência de recomputação de *Prefill***.

Sejam:
* $S_{\text{KV\_tok}}$ = bytes de *KV Cache* por *token* (por exemplo, Llama-3-8B com *GQA*-8, 32 camadas, $d_{\text{head}}=128$, *BF16*: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\text{ bytes} = 128\text{ KB/tok}$).
* $L$ = comprimento total da sequência na preempção ($L_{\text{in}} + t$).
* $\text{BW}_{\text{PCIe}}$ = *throughput* efetivo bidirecional/unidirecional de *DMA* no *PCIe* (por exemplo, *PCIe Gen4 x16* $\approx 25\text{ GB/s}$, *PCIe Gen5 x16* $\approx 50\text{ GB/s}$).
* $P_{\text{active}}$ = parâmetros ativos do modelo (por exemplo, $8\times 10^9$ para Llama-3-8B).
* $F_{\text{eff}}$ = *throughput* efetivo de computação de *prefill* da GPU (por exemplo, H100 a 60% de *MFU* $\approx 600\text{ TFLOP/s}$).

**1. Latência Total de *Swap* (D2H + H2D):**

$$T_{\text{swap}}(L) = \frac{2 \cdot L \cdot S_{\text{KV\_tok}}}{\text{BW}_{\text{PCIe}}}$$

Para Llama-3-8B em $L = 4{,}096$ *tokens* no *PCIe Gen4* ($25\text{ GB/s}$):
* Tamanho de *KV* $= 4{,}096 \times 128\text{ KB} = 512\text{ MB} = 0.5\text{ GB}$.
* $T_{\text{swap}} = \frac{2 \times 0.5\text{ GB}}{25\text{ GB/s}} = 40\text{ ms}$.

**2. Latência Total de *Recomputation* (*Prefill* *Compute-Bound*):**

$$T_{\text{recompute}}(L) \approx \frac{2 \cdot P_{\text{active}} \cdot L}{F_{\text{eff}}}$$

Para Llama-3-8B na H100 ($600\text{ TFLOP/s}$):
* *FLOPs* de *Prefill* $= 2 \times 8\times 10^9 \times 4{,}096 = 65.5\text{ TFLOPs}$.
* $T_{\text{recompute}} = \frac{65.5\text{ TFLOPs}}{600\text{ TFLOP/s}} \approx 109\text{ ms}$. (Em uma A100 a $200\text{ TFLOP/s}$ efetivos, $T_{\text{recompute}} \approx 328\text{ ms}$.)

Espere — por que o **vLLM V1** (e o SGLang) usam ***Recomputation*** por padrão em vez de *CPU Swap*?
1. **A atenção domina apenas em contextos ultralongos; camadas lineares escalam linearmente com $L$**, E se a computação da GPU tiver capacidade ociosa ou o ***Chunked Prefill*** intercalar a recomputação em *batches* de *decode*, a *recomputation* exige **zero reserva de *pinned host RAM***, **zero contenção no barramento *PCIe*** (que de outro modo travaria carregamento de tensores/rede/outras requisições) e **zero complexidade de sincronização**.
2. ***GQA* / *MLA* encolhem $S_{\text{KV\_tok}}$ drasticamente, OU inversamente em GPUs menores / *PCIe Gen3* antigo ($12\text{ GB/s}$) / modelos gigantes de 70B:** Observe que para **Llama-3-70B** ($80$ camadas, *GQA*-8 $\implies 320\text{ KB/tok}$) em uma única H100 (ou *TP*=4):
   * Os *FLOPs* de *recomputation* escalam por $9\times$ ($70\text{B}$ vs. $8\text{B}$), enquanto o tamanho do *KV* escala por apenas $2.5\times$ ($80$ camadas vs. $32$ camadas)!
   * Ainda mais crítico: durante o `recompute`, a sequência permanece em `waiting` e consome *FLOPs* de computação das outras requisições em execução, ao passo que o `swap` consome largura de banda *PCIe* em paralelo com a computação da GPU (se assíncrono) — *a menos que* a própria *host RAM* sature ou múltiplas vítimas disputem o único *root complex* do *PCIe*.
3. **Modo de Falha — *Deadlock* / *Thrashing* de *Swapping*:** Se o *pool* de *swap* na CPU lotar ou se `swap_in` + `swap_out` ocorrerem em sequência sob pressão oscilante de memória ("oscilação de preempção"), a largura de banda do *PCIe* vira o gargalo e o *ITL* dispara em todo o *batch*. Escalonadores em produção se protegem disso com ***watermarks* de admissão** e ***fallback* para *recomputation***.

---

## 6. *Trade-Offs* de Políticas de Escalonamento: *TTFT* vs. *ITL*

Dois *Service Level Objectives* (*SLOs*) primários de latência governam o *serving* interativo de LLMs:
* ***TTFT* (*Time To First Token*):** Latência da chegada da requisição até a emissão do *token* $y_1$ (dominada pelo tempo de espera em fila + computação do *prefill*).
* ***ITL* (*Inter-Token Latency*) / *TPOT* (*Time Per Output Token*):** Latência entre *tokens* gerados consecutivos $y_k \to y_{k+1}$ durante o *decode*.

A política de escalonamento troca diretamente essas duas métricas uma pela outra:

### 6.1 *FCFS* (*First-Come, First-Served*) / Priorização de *Prefill*
* **Comportamento:** *Prompts* recém-chegados são admitidos para *prefill* imediatamente à frente de iterações de *decode* na fila sempre que há memória *KV* disponível (ou agrupados como *prompts* inteiros).
* **Impacto no *TTFT*:** Minimiza o *TTFT* para requisições entrantes — nenhuma espera atrás de *decodes* longos em execução se houver memória.
* **Impacto no *ITL* (Travamentos de Geração):** Catastrófico para a *tail latency* de *ITL* ($P99$). Se um *prompt* de 4.096 *tokens* chega e executa um *prefill* monolítico na GPU por $150\text{ ms}$, absolutamente todas as requisições de *decode* ativas no *batch* pausam por $150\text{ ms}$, causando um pico instantâneo de *ITL* de $15\text{ ms} \to 165\text{ ms}$ ("engasgos" visíveis em interfaces de *streaming*).

### 6.2 Priorização de *Decode* (Padrão do vLLM V0)
* **Comportamento:** Requisições de *decode* já em `running` são sempre escalonadas primeiro (Fase 1); *prefills* em `waiting` só rodam quando há blocos *KV* e *slots* de *batch* sobrando, e *prefills* são limitados por `max_num_batched_tokens`.
* **Impacto no *ITL*:** Protege *decodes* em andamento contra despejo prematuro e minimiza interrupções na geração depois que uma requisição começou a transmitir (*streaming*).
* **Impacto no *TTFT*:** Sob alta taxa de chegada ($\rho \to 1$), requisições recém-chegadas ficam paradas em `waiting` até que *decodes* existentes terminem e liberem *slots*/blocos, inflando a *tail latency* de *TTFT* ($P95/P99$). Além disso, se um *prefill* monolítico *chegar* a rodar, ele ainda trava o passo de *decode*, a menos que seja fatiado.

### 6.3 Matriz Resumo de Políticas do Escalonador

| Política | *TTFT* ($P99$) | *ITL* ($P99$) | *Throughput* | Principal Modo de Falha |
| :--- | :--- | :--- | :--- | :--- |
| ***Static Batching*** | Muito Alto (espera formação do *batch* + cauda) | Baixo dentro do *batch*, bolhas enormes nas fronteiras | Baixo (20%–40% de utilização) | *Padding* + bolhas de retardatários após *EOS* |
| ***FCFS* / *Prefill-First*** | Baixo (admissão rápida) | **Alto / Com Picos** (*prefill* trava *decodes* ativos) | Alto | Travamentos de geração; esgotamento de *KV* força preempção frequente |
| ***Decode-First* (Sem *Chunking*)** | Moderado–Alto sob carga | Moderado (ainda trava em *prefills* únicos enormes) | Alto | *Head-of-line blocking* para *prompts* longos; *starvation* de *TTFT* |
| ***Decode-First* + *Chunked Prefill*** *(Estágio 5)* | Equilibrado e Previsível | **Baixo e Suave** (tempo de passo limitado pelo orçamento de *chunk*) | Mais Alto (pega carona nos *prefills* *compute-bound* para *decodes* *memory-bound*) | Leve *overhead* de *prefill* por releituras repetidas de *KV* entre *chunks* |

> **Lição de Design de Sistemas:** O *continuous batching* resolve bolhas de *EOS* e desperdício de *padding*, enquanto as transições de estado de filas (`waiting` / `running` / `swapped`) evitam falhas de *OOM* sob comprimentos de saída desconhecidos. Contudo, ***prefills* monolíticos ainda acoplam *TTFT* e *ITL*** — exatamente a motivação para o ***Chunked Prefill*** e a **Desagregação *Prefill*/*Decode*** abordados nos Estágios 5 e 9.

---

## Navegação

* [Visão Geral do Estágio 4](./README.md)
* **Próximo:** [02 — Gerenciamento Paginado de Memória e *PagedAttention*](./02-paged-memory-management-pagedattention.md)
