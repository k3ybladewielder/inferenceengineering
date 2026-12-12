# 04. Paralelismo Especializado: *Expert Parallelism* (*EP*) e *Sequence Parallelism* (*SP*)

[Anterior: Paralelismo Intra-Camada e Inter-Camada](./03-intra-and-inter-layer-parallelism.md) | [Índice do Estágio 7](./README.md) | [Próximo: Comunicação Coletiva (*NCCL*)](./05-collective-communication-nccl.md)

Modelos esparsos multi-*expert* e *prompts* de milhões de *tokens* quebram estratégias padrão de divisão de camadas, seja desperdiçando hardware de matemática matricial em fatias minúsculas ou estourando a memória em uma única sequência. Este guia explica como *serving engines* modernos distribuem *experts* entre GPUs e dividem *prompts* ultra-longos sem sacrificar precisão matemática nem saturar *links* de rede.

---

## Conceitos e Terminologia Principais

Cada conceito de arquitetura de modelo, primitiva de comunicação e paralelismo usado neste documento é definido abaixo em ordem de dependência:

* **Cabeças de Atenção ($H, H_{\text{kv}}, d_h$), *GQA*, Atenção Causal e *KV Cache*:** A *self-attention* projeta *tokens* em *Queries* ($Q$), *Keys* ($K$) e *Values* ($V$) através de $H$ cabeças de *query* e $H_{\text{kv}}$ cabeças *KV* de dimensão $d_h$ (***GQA***, *Grouped-Query Attention*, compartilha menos cabeças *KV* entre grupos de *query*). Sob **atenção causal**, o *token* $i$ dá atenção apenas a *tokens* $\le i$. O ***KV cache*** armazena vetores $K, V$ passados na ***HBM*** (memória da GPU).
* ***FFN* / *MLP*, *Tensor Cores*, *GEMM*, *Grouped GEMM* e Intensidade Aritmética:** Um ***FFN* / *MLP*** é o bloco *feedforward* em cada camada *Transformer*. ***Tensor Cores*** executam multiplicações matriz-matriz (***GEMM***) medidas em ***FLOPs***; **intensidade aritmética** é *FLOPs* por byte lido da memória. ***Grouped GEMM*** (ex.: `torch._grouped_mm`, *CUTLASS*) executa muitas multiplicações matriciais de tamanhos variados juntas em um único *kernel* de GPU.
* ***BF16*, *FP8*, Quantização e Escalas por Grupo:** ***BF16*** (2 bytes/elemento) e ***FP8*** (1 byte/elemento) são formatos de ponto flutuante compactos. A **quantização** converte ativações *BF16* em *FP8* usando **escalas por grupo** (*per-group scales*) para reduzir pela metade o tráfego de rede e memória.
* ***Mixture-of-Experts* (*MoE*), *Experts* Roteados/Compartilhados, *Router* ($W_{\text{gate}}$) e Roteamento *Top-$k$*:** Uma camada ***MoE*** substitui um *FFN* grande por $E$ ***routed experts*** menores (mais ***shared experts*** opcionais sempre ativos). Um ***router*** aprendido computa pontuações de *gating* $\text{softmax}(X W_{\text{gate}})$ e roteia cada *token* apenas para seus ***top-$k$* *experts***, mantendo os *FLOPs* ativos baixos apesar das contagens massivas de parâmetros totais.
* ***Data Parallelism* (*DP*), *Tensor Parallelism* (*TP*) e *Pipeline Parallelism* (*PP*):** ***DP*** atribui requisições independentes de usuários a cada GPU (zero *KV cache* compartilhado); ***TP*** faz *sharding* de matrizes de pesos dentro das camadas entre GPUs via `AllReduce`; ***PP*** atribui diferentes camadas a diferentes GPUs.
* ***Multi-Head Latent Attention* (*MLA*):** Um design de atenção (ex.: DeepSeek-V2/V3) que comprime *Keys* e *Values* em um único vetor latente de baixo posto ($d_c = 512$) por *token* em vez de armazenar cabeças *KV* separadas.
* **Coletivas (`AllReduce`, `AllGather`, `AllToAll`, `AllToAllv`, *P2P* `Send/Recv`) e *NVSHMEM*:** **`AllGather`** coleta *shards* de todas as GPUs; **`AllToAll`** realiza uma troca personalizada onde cada GPU envia um *chunk* distinto para cada par (**`AllToAllv`** lida com *chunks* de comprimento variável); **`Send/Recv` *P2P* Assíncrono** transfere *buffers* entre duas GPUs específicas em uma *stream* em segundo plano. ***NVSHMEM*** habilita transferências diretas de memória iniciadas pela GPU (ex.: *kernels* *DeepEP*).
* **Interconexões (*NVLink*, *NVSwitch*, *PCIe*, *InfiniBand NDR*, *Fat-Tree*, *RDMA*, *Bisection Bandwidth*):** ***NVLink* / *NVSwitch*** conectam GPUs dentro de um nó servidor; ***PCIe*** é o barramento mais lento da placa-mãe; ***InfiniBand* (*IB*) *NDR*** liga nós separados via *switches* ***RDMA*** (*Remote Direct Memory Access*) (frequentemente em uma topologia ***Fat-Tree***). ***Bisection bandwidth*** é a largura de banda total através do corte mais estreito que divide uma rede ao meio.
* ***Expert Parallelism* (*EP*), *Dispatch*/*Combine*, *Capacity Factor*, *Stragglers* e *Dual-Batch Overlap*:** ***EP*** coloca $E / N_{\text{EP}}$ *experts* completos em cada uma das $N_{\text{EP}}$ GPUs e roteia *tokens* via duas coletivas `AllToAll` (***Dispatch*** e ***Combine***). **Assimetria de roteamento** (*routing skew*, *hot experts*) cria ***stragglers*** (retardatários) que travam pares na barreira *Combine*. Um ***Capacity Factor* ($C$)** limita *tokens* por *expert* descartando excessos, enquanto a **inferência *dropless*** usa `AllToAllv` para processar 100% dos *tokens*. ***Dual-batch overlap*** divide um *batch* em dois *micro-batches* para que um compute enquanto o outro comunica.
* ***Context / Sequence Parallelism* (*CP* / *SP*), *Prefill* e *Chunked Prefill*:** Divide sequências de entrada longas ($S$) em $P$ *chunks* de comprimento $S/P$ entre $P$ GPUs durante o ***Prefill*** (ou ***Chunked Prefill***) para que ativações e *KV cache* caibam na *HBM*.
* ***DeepSpeed-Ulysses*:** Um algoritmo de *SP* que usa `AllToAll` para transpor tensores de *sequence-sharded* ($[B, S/P, H, d_h]$) para *head-sharded* ($[B, S, H/P, d_h]$), executa ***FlashAttention*** local padrão e transpõe de volta — limitado a $P \le H_{\text{kv}}$ a menos que cabeças *KV* sejam replicadas.
* ***Ring Attention*, *Online Softmax*, *Double Buffering*, Particionamento *Zig-Zag* e *USP*:** ***Ring Attention*** mantém *chunks* de *query* $Q^{(r)}$ estacionários e rotaciona *chunks* $(K, V)$ ao redor de um anel de GPUs via `Send/Recv` *P2P* sobreposto em um ***double buffer*** (dois *buffers* alternados para que transferência e computação não colidam). ***Online Softmax*** mescla incrementalmente *tiles* de atenção locais usando máximo corrente por linha ($m_r$) e reescalonamento de *log-sum-exp* ($l_r$). O **particionamento *Zig-Zag*** pareia *chunks* da frente e do fundo $(C_r, C_{2P-1-r})$ em cada GPU para equilibrar *FLOPs* causais. ***USP*** (*Unified Sequence Parallelism*) combina *Ulysses* intra-nó com *Ring Attention* inter-nó.

---

## 1. *Expert Parallelism* (*EP*) para *Mixture-of-Experts* (*MoE*)

### 1.1 Por que o *Tensor Parallelism* Padrão Falha para Modelos *MoE* de Fronteira

Modelos *MoE* modernos de fronteira (ex.: Mixtral-8x22B, DeepSeek-V3 671B com 256 *routed experts* + 1 *shared expert*, Qwen3-MoE) ativam apenas $k$ dentre $E$ *experts* por *token* (ex.: $k = 8$ de $E = 256$). Enquanto os **parâmetros totais** são enormes (exigindo *VRAM* multi-GPU ou multi-nó), os ***FLOPs* ativos por *token*** são pequenos.

Se você aplicar ***Tensor Parallelism* puro ($\text{TP} = 8$ ou $16$)** a uma camada *MoE*:
1. A dimensão intermediária *FFN* de cada *expert* $d_{\text{expert}}$ já é pequena (ex.: $d_{\text{expert}} = 2048$ no DeepSeek-V3 vs. $18{,}432$ no denso 70B). Fatiar $2048$ entre $16$ GPUs deixa matrizes minúsculas $[B_{\text{tok}}, 128]$ — produzindo **eficiência de *GEMM* catastroficamente baixa** e utilização desperdiçada de *Tensor Cores*.
2. Pior: durante o *decode* com *batch size* $B$, cada GPU ainda executa $2 \times L$ barreiras `AllReduce` por camada enquanto lê pesos para *múltiplos* *experts* esparsamente ativados.

O ***Expert Parallelism* (*EP*)** resolve isso particionando os $E$ *experts* **entre $N_{\text{EP}}$ GPUs** sem fatiar matrizes de pesos individuais dos *experts* ao longo de $d_{\text{expert}}$:
* Cada *rank* de GPU $r \in \{0, \dots, N_{\text{EP}}-1\}$ armazena $E / N_{\text{EP}}$ *experts* completos (ex.: para $E = 256, N_{\text{EP}} = 64$, cada GPU armazena $4$ *experts* inteiros).
* Em vez de manter *tokens* estacionários e dividir os pesos de cada *expert* entre GPUs (o que produz fatias matriciais minúsculas e ineficientes), **os *tokens* viajam dinamicamente pela rede até as GPUs que armazenam seus *experts* selecionados**, executam multiplicações matriciais em largura total localmente e retornam via duas coletivas `AllToAll` por camada *MoE*.

### 1.2 Ciclo de Vida de *Dispatch* e *Combine* de *Tokens* (`AllToAll`)

Considere um *batch* de $T$ *tokens* em cada *rank* *DP*/atenção (com dimensão oculta $d$ e roteamento *top-$k$*):

1. ***Gate* Local e Metadados de Roteamento:** Cada GPU computa os *logits* do *router* $g = \text{softmax}(X W_{\text{gate}})$ e seleciona os *top-$k$* *experts* $(e_{i,1}, \dots, e_{i,k})$ com pesos de *gating* $(w_{i,1}, \dots, w_{i,k})$ para cada *token* local $i \in \{1, \dots, T\}$.
2. **Troca de Metadados (`AllGather` ou pequeno `AllToAll`):** Os *ranks* trocam contagens de destino de *tokens* por *rank* `send_counts[r]` para que cada GPU saiba quantos *tokens* de comprimento variável receberá de cada par (necessário para `ncclAllToAllv` / alocação dinâmica de *buffer*, a menos que se use preenchimento de capacidade fixa).
3. **Permuta e *Dispatch* de *Tokens* (`AllToAll` #1):**
   * Cada *rank* empacota *tokens* de forma contígua por *rank* de GPU de destino (como ordenar um tensor por `dest_rank` para que a fatia de cada par fique contígua na memória, duplicando o *token* $i$ até $k$ vezes — uma vez para cada *expert* selecionado em um *rank* distinto, ou deduplicando por nó de destino em roteamento hierárquico limitado por nó!).
   * Executa `AllToAll` (especificamente `AllToAllv` para contagens variáveis, análogo a `torch.distributed.all_to_all_single` com divisões desiguais) para rotear os *hidden states* dos *tokens* $[T \cdot k, d]$ entre as $N_{\text{EP}}$ GPUs.
4. ***Grouped GEMM* Local (Execução dos *Experts*):**
   * Cada GPU recebe todos os *tokens* atribuídos aos seus $E/N_{\text{EP}}$ *experts* locais vindos de todo o *cluster* e executa uma única ***Grouped GEMM*** (`torch._grouped_mm` / *CUTLASS Grouped GEMM*) — que executa muitas multiplicações matriciais `[n_tokens_e, d] @ [d, d_expert]` de tamanhos diferentes em um único lançamento de *kernel* de GPU em vez de fazer um laço em Python.
   * Como *tokens* de $N_{\text{EP}}$ GPUs diferentes são agrupados juntos, cada *expert* recebe $N_{\text{EP}}\times$ mais *tokens* por *batch* — elevando drasticamente a intensidade aritmética da *GEMM*!
5. ***Combine* de *Tokens* (`AllToAll` #2) e Redução Ponderada:**
   * Um segundo `AllToAll` envia as saídas computadas dos *experts* de volta às suas GPUs de origem.
   * Cada GPU de origem multiplica cada saída retornada de *expert* pelo seu peso de *gating* $w_{i,j}$ e soma sobre $j = 1, \dots, k$ (mais qualquer saída local de *shared expert*).

#### Volume Exato de Comunicação por Camada *MoE*
Para $T$ *tokens* por GPU, dimensão oculta $d$, *top-$k$* *experts* ativos e tamanho de elemento $b$ bytes (ex.: $b = 1$ byte em *dispatch* *FP8*, $b = 2$ bytes em *combine* *BF16*):
* Assumindo roteamento uniforme entre $N_{\text{EP}}$ *ranks*, uma fração $\frac{N_{\text{EP}} - 1}{N_{\text{EP}}}$ das $T \cdot k$ ativações despachadas deixa a GPU local:
  $$V_{\text{dispatch}} = T \cdot k \cdot d \cdot b_{\text{dispatch}} \cdot \frac{N_{\text{EP}} - 1}{N_{\text{EP}}}, \qquad V_{\text{combine}} = T \cdot k \cdot d \cdot b_{\text{combine}} \cdot \frac{N_{\text{EP}} - 1}{N_{\text{EP}}}$$
* **Otimização de Hardware (*Dispatch* em *FP8*):** Como as ativações são quantizadas logo antes da primeira camada linear do *expert* de qualquer maneira, *engines* como o DeepSeek-V3 despacham *tokens* em ***FP8* + escalas por grupo** ($1\text{ byte/elem}$ em vez de $2\text{ bytes}$), cortando a largura de banda de rede do `AllToAll` #1 em **50%**, enquanto combinam saídas em *BF16* para precisão de somatório.

### 1.3 Desbalanceamento de Carga, *Capacity Factor* e *Stragglers*

Diferentemente do *TP* denso, onde cada GPU executa *FLOPs* idênticos, o *EP* sofre de **assimetria dinâmica de roteamento**:
* **O Problema do *Straggler*:** Se um *hot expert* (ex.: *expert* de pontuação/sintaxe) na GPU 3 receber $40\%$ de todos os *tokens* de um *batch* enquanto a GPU 7 recebe $2\%$, **todas as $N_{\text{EP}} - 1$ GPUs travam** na barreira de *combine* `AllToAll` #2 esperando pela GPU 3!
* ***Capacity Factor* (*Dropping*) vs. *Dropless* (`AllToAllv`):**
  * *Capacidade Fixa ($C$):* Limita *tokens* por *expert* em $C \cdot \frac{T \cdot k}{E}$ ($C \in [1.0, 1.5]$). Garante tamanhos determinísticos de *buffer* e latência fixa, **mas descarta *tokens*** quando excedido — degradando a acurácia do modelo de forma imprevisível em produção.
  * *Inferência Dropless (Padrão em vLLM/SGLang):* Usa `AllToAllv` dinâmico (ou *kernels* *P2P* *NVSHMEM* como *DeepEP*) para processar 100% dos *tokens* roteados sem descartar nenhum.
* **Mitigações em Produção:** (1) **Replicação Redundante de *Hot Experts*:** Duplicar os *top-$m$* *experts* mais quentes (rastreados via média móvel exponencial das contagens do *router*) em múltiplas GPUs e dividir o tráfego entre réplicas; (2) **Roteamento Limitado por Nó:** Restringir o roteamento *top-$k$* durante o treinamento (ex.: o DeepSeek-V3 restringe cada *token* a no máximo $M = 4$ nós dentre $N_{\text{nodes}}$) para que o tráfego `AllToAll` permaneça localizado; (3) **Sobreposição de *Shared Expert*:** Executar *shared experts* densos na GPU simultaneamente enquanto o `AllToAll` #1 está em voo em uma *stream* *RDMA*.

### 1.4 Paralelismo Híbrido: `DP (Attention) + EP (MoE)` vs. `TP + EP`

Como as camadas de Atenção e *MoE* devem ser combinadas entre $G$ GPUs?

1. **`TP + EP` Clássico (ou `TP` Puro na Atenção, `EP` no *MoE*):**
   * A Atenção usa `TP` (digamos $\text{TP} = 8$ dentro de um nó) para que o *KV cache* seja dividido $8\times$, enquanto o *MoE* usa $\text{EP} = 8$ (ou $\text{EP} = 64$ entre nós).
   * **Problema durante o *Decode*:** Sob `TP = 8` para Atenção, todas as $8$ GPUs processam o *mesmo* *batch* de $B$ requisições (ou replicam cabeças *KV* quando $H_{\text{kv}} < \text{TP}$). Especificamente, para ***Multi-Head Latent Attention* (*MLA*)** (DeepSeek-V2/V3), existe apenas **1 vetor latente *KV* comprimido** ($d_c = 512$) por *token*! Fazer *sharding* de *MLA* com $\text{TP} = 8$ força você a **replicar o *KV cache* comprimido $8\times$** em todas as 8 GPUs!

2. **Moderno `DP (Attention) + EP (MoE)` (Arquitetura *Wide-EP* do DeepSeek-V3 / SGLang):**
   * Rode ***Data Parallelism* ($\text{DP} = G$)** para as camadas de Atenção: cada GPU lida com requisições de usuários *diferentes* ($B/G$ requisições por GPU), mantendo **zero *KV cache* duplicado** (100% de entradas *KV* distintas por GPU)!
   * Na fronteira do *MoE*, alterne perfeitamente para ***Expert Parallelism* ($\text{EP} = G$)** via *dispatch*/*combine* `AllToAll` entre todas as $G$ GPUs (frequentemente abrangendo $32$ a $128$ GPUs H100/H800).
   * Para eliminar travamentos de latência de `AllToAll`, ***Dual-Batch* / *Two-Microbatch Overlap*** divide o *batch* local em duas metades ($B_A, B_B$): enquanto o *micro-batch* $B_A$ está esperando pela transferência de rede `AllToAll`, a GPU executa computação de Atenção/*Shared-Expert* para o *micro-batch* $B_B$!

---

## 2. *Sequence* / *Context Parallelism* (*SP*) para Contextos Ultra-Longos

Ao servir comprimentos de contexto ultra-longos ($S = 128\text{k}$ a $2\text{M}$ *tokens*), **nem *TP* nem *PP*** resolvem a explosão de memória de ativações e *KV cache* de requisição única durante o *Prefill*:
* Em $S = 1\text{M}$ *tokens* no Llama-3-70B, as ativações de atenção e o *KV cache* ($320\text{ GB}$ apenas para *KV* em *BF16*!) excedem de longe a *HBM* de uma única GPU — e mesmo com $\text{TP}=8$, $H_{\text{kv}} = 8$ limita a escala de *TP* além de $8$ GPUs!
* O ***Context* / *Sequence Parallelism* (*CP* / *SP*)** divide a dimensão de sequência $S$ em $P$ *chunks* de comprimento $S/P$ entre $P$ GPUs. O desafio difícil de engenharia é a ***Self-Attention***, onde todo *token* de *query* no *chunk* $i$ precisa dar atenção a **todo *token* *key*/*value* em todos os *chunks* $0 \dots i$**.

Dois algoritmos dominantes resolvem a atenção entre *chunks*: ***DeepSpeed-Ulysses*** e ***Ring Attention***.

### 2.1 *DeepSpeed-Ulysses* (`AllToAll` *Head-Switch*)

O ***DeepSpeed-Ulysses*** (Jacobs et al., 2023) evita escrever matemática distribuída customizada de atenção **transpondo o eixo de *sharding* entre GPUs** — análogo a chamar `tensor.transpose(1, 2)` entre máquinas — alternando de *sequence-sharded* para *head-sharded* logo antes do *FlashAttention*:

1. **Entrada *Sequence-Sharded*:** Cada uma das $P$ GPUs mantém um *shard* local de sequência de comprimento $S/P$, formato `[B, S/P, d]`, e computa projeções locais Q, K, V independentemente (`nn.Linear` opera *token* a *token*, portanto não precisa de comunicação entre GPUs):
   $$Q^{(r)}, K^{(r)}, V^{(r)} \in \mathbb{R}^{B \times (S/P) \times H \times d_h}$$
2. **`AllToAll` Pré-Atenção (*Sequence-Split* $\to$ *Head-Split*):**
   * Execute `AllToAll` em $Q, K, V$ entre as $P$ GPUs: cada GPU divide seu tensor `[B, S/P, H, d_h]` em $P$ grupos de cabeças de tamanho $H/P$ e envia o grupo $j$ para a GPU $j$, enquanto recebe os *chunks* de sequência restantes para suas próprias $H/P$ cabeças. Em termos de PyTorch, esta é uma transposição distribuída de tensor trocando a dimensão de sequência com a dimensão de cabeças.
   * Cada GPU faz a transição de manter *(parte da sequência, todas as $H$ cabeças)* para manter ***(sequência inteira $S$, apenas $H/P$ cabeças)***:
     $$Q_{\text{head}}^{(r)}, K_{\text{head}}^{(r)}, V_{\text{head}}^{(r)} \in \mathbb{R}^{B \times S \times (H/P) \times d_h}$$
3. ***FlashAttention* Local Exato:** Como cada GPU agora possui a **sequência completa $S$** para suas $H/P$ cabeças, ela executa o *FlashAttention-2/3* padrão de GPU única localmente (exatamente como `F.scaled_dot_product_attention`) com **zero *kernels* distribuídos customizados de atenção** e mascaramento causal nativo!
4. **`AllToAll` Pós-Atenção (*Head-Split* $\to$ *Sequence-Split*):**
   * Execute mais um `AllToAll` na saída de atenção $O_{\text{head}}^{(r)} \in \mathbb{R}^{B \times S \times (H/P) \times d_h}$ para voltar ao *layout* *sequence-sharded* $[B, S/P, d]$ para as camadas *Row*/*MLP*.

#### Volume Exato de Comunicação e Restrição Rígida
* **Volume de Comunicação por GPU por Camada:**
  Seja $M_{\text{seq}} = B \cdot S \cdot d \cdot b$ bytes o tamanho de um tensor completo de ativação ($d = H \cdot d_h$). Ao longo de $4$ chamadas `AllToAll` ($Q, K, V$ pré-atenção + $O$ pós-atenção; ou $2 + 2\frac{H_{\text{kv}}}{H}$ para *GQA*):
  $$V_{\text{Ulysses}} = \left(2 + 2\frac{H_{\text{kv}}}{H}\right) \cdot \frac{P - 1}{P} \cdot \frac{M_{\text{seq}}}{P}$$
  Observe a escala crucial de $\mathbf{1/P}$ por *link*: conforme $P$ aumenta, os bytes enviados *por GPU* na verdade **diminuem**! (O tráfego agregado total do *cluster* permanece $O(S)$, distribuído entre $P$ *links*).
* **Limitação Arquitetural Rígida ($P \le H_{\text{kv}}$):** O *Ulysses* **não consegue escalar além do número de cabeças de atenção** (especificamente $H_{\text{kv}}$ para *KV*, a menos que cabeças *KV* sejam replicadas antes do `AllToAll`). Para um modelo *GQA* com $H_{\text{kv}} = 8$, o *Ulysses* bate em uma parede rígida em $P = 8$ GPUs!

### 2.2 *Ring Attention* (Anel *P2P* de *KV* Sobreposto + *Online Softmax*)

O ***Ring Attention*** (Liu et al., 2023) mantém as ***queries* $Q^{(r)} \in \mathbb{R}^{B \times (S/P) \times H \times d_h}$ estacionárias** na GPU $r$ e circula os blocos $K, V$ em um **anel lógico** entre todas as $P$ GPUs usando `Send`/`Recv` ponto a ponto assíncrono sobreposto à computação do *FlashAttention*.

#### Mecânica Matemática (*Online Softmax* em Blocos)
Por que cada GPU não pode simplesmente computar `softmax(Q_r @ K_j.T) @ V_j` em cada *chunk* e fazer a média dos resultados? Porque `softmax` normaliza por $\sum_j \exp(\cdot)$ sobre a sequência **inteira** — você não pode saber o denominador verdadeiro até ter visto todo *chunk* $K_j$! O ***Online Softmax*** resolve isso rastreando um máximo corrente $m_r$ e uma soma exponencial corrente $l_r$ para que saídas parciais anteriores possam ser reescalonadas matematicamente sempre que um novo *chunk* chega com uma pontuação máxima maior.

Suponha que a GPU $r$ mantenha o *chunk* local de *query* $Q^{(r)}$ e receba o bloco $K^{(j)}, V^{(j)}$ no passo de anel $t$:
1. **Atenção de *Tile* Local:** A GPU $r$ executa *FlashAttention* em $(Q^{(r)}, K^{(j)}, V^{(j)})$ para obter a saída local do bloco $\tilde{O}_{r,j}$, o máximo local por linha $m_{r,j}$ e o denominador local *log-sum-exp* $l_{r,j} = \sum \exp(S_{r,j} - m_{r,j})$.
2. **Mesclagem Exata de *Online Softmax*:** A GPU $r$ atualiza seus acumuladores correntes $(O_r, m_r, l_r)$ usando reescalonamento exato de *FlashAttention*:
   $$m_{\text{new}} = \max(m_r, m_{r,j}), \qquad l_{\text{new}} = e^{m_r - m_{\text{new}}} l_r + e^{m_{r,j} - m_{\text{new}}} l_{r,j}$$
   $$O_r \leftarrow \frac{e^{m_r - m_{\text{new}}} l_r \cdot O_r + e^{m_{r,j} - m_{\text{new}}} l_{r,j} \cdot \tilde{O}_{r,j}}{l_{\text{new}}}$$
3. **Rotação *P2P* Assíncrona Simultânea no Anel:** *Enquanto* os *Tensor Cores* da GPU $r$ estão computando atenção sobre $(Q^{(r)}, K^{(j)}, V^{(j)})$, sua *stream* de comunicação *CUDA* envia assincronamente $(K^{(j)}, V^{(j)})$ para o *rank* $(r+1) \bmod P$ e recebe $(K^{(j-1)}, V^{(j-1)})$ do *rank* $(r-1) \bmod P$ dentro de um ***double buffer***.
4. Após $P$ passos do anel, toda GPU deu atenção sobre todos os $P$ *chunks* de *KV* e detém a saída final exata $O_r$.

#### Desbalanceamento de Carga do Mascaramento Causal e *Ring Attention* *Zig-Zag* (*Striped*)
A divisão contígua ingênua de sequência causa severo **desbalanceamento de carga causal**:
* Sob atenção causal, o *token* $i$ dá atenção apenas aos *tokens* $\le i$.
* A GPU $0$ (mantendo os *tokens* $0 \dots \frac{S}{P}-1$) pula $P-1$ blocos *KV* futuros (fazendo $\frac{1}{P^2}$ dos *FLOPs* totais), enquanto a GPU $P-1$ (mantendo o final do *prompt*) dá atenção a **todos os $P$ blocos *KV*** (fazendo $\frac{2P-1}{P^2}$ dos *FLOPs* totais — até $(2P-1)\times$ mais trabalho que a GPU 0!).
* **Correção — Particionamento *Zig-Zag* (Simétrico):** Divida a sequência em $2P$ *chunks* $\{C_0, C_1, \dots, C_{2P-1}\}$ e atribua à GPU $r$ um **par frente + fundo** $(C_r, C_{2P-1-r})$! A área total de atenção causal de cada GPU soma exatamente a **mesma constante** $\frac{1}{P} \cdot \frac{S^2}{2}$, restaurando computação 100% balanceada e sobreposição computação/comunicação entre todas as $P$ GPUs.

#### Condição de Sobreposição Computação-Comunicação
Em cada um dos $P - 1$ passos do anel, a GPU $r$ transfere $K^{(j)}, V^{(j)}$ de tamanho $2 \cdot B \cdot (S/P) \cdot H_{\text{kv}} \cdot d_h \cdot b$ bytes sobre a largura de banda de interconexão $BW_{\text{link}}$, enquanto executa $4 \cdot B \cdot (S/P)^2 \cdot H \cdot d_h$ *FLOPs* (ou $2\times$ sob mascaramento causal) ao *throughput* de *Tensor Core* $F_{\text{peak}}$:
$$T_{\text{comm}} \le T_{\text{comp}} \iff \frac{2 \cdot B (S/P) H_{\text{kv}} d_h b}{BW_{\text{link}}} \le \frac{2 \cdot B (S/P)^2 H d_h}{F_{\text{peak}}} \implies \frac{S}{P} \ge \frac{F_{\text{peak}}}{BW_{\text{link}}} \cdot \frac{H_{\text{kv}}}{H} \cdot b$$

**Cálculo Concreto na H100:**
* $F_{\text{peak}} = 989\text{ TFLOP/s}$, *NVLink* $BW_{\text{link}} = 450\text{ GB/s}$ unidirecional, *BF16* $b = 2\text{ B}$, *GQA* $H_{\text{kv}}/H = 1/8$:
  $$\frac{S}{P} \ge \frac{989 \times 10^{12}}{450 \times 10^9} \cdot \frac{1}{8} \cdot 2 \approx \mathbf{550\text{ tokens/GPU}}$$
* Sobre *InfiniBand NDR* ($BW_{\text{link}} = 50\text{ GB/s}$): $\frac{S}{P} \ge 4{,}945\text{ tokens/GPU}$. Assim, para *prefill* de contexto longo ($S/P \ge 8\text{k}$), o ***Ring Attention* alcança ocultação de comunicação próxima de 100% mesmo entre nós *InfiniBand***!

---

## 3. Comparação de Volume de Comunicação e Interconexões

| Estratégia de Paralelismo | Coletiva / Mecanismo | Bytes Movidos por GPU por Camada | Restrição Rígida de Escala | Interconexão Ideal |
| :--- | :--- | :--- | :--- | :--- |
| ***Expert Parallelism* (*EP*)** | $2\times$ `AllToAllv` (*Dispatch* + *Combine*) | $2 \cdot T k d b_{\text{avg}} \frac{N_{\text{EP}}-1}{N_{\text{EP}}}$ (não sobreposto se *batch* único) | Assimetria de carga / *hot experts*; latência de *batch* pequeno | *NVLink*/*NVSwitch* (*decode*) ou *IB NDR* c/ *dual-batch overlap* |
| ***DeepSpeed-Ulysses* (*SP*)** | $4\times$ `AllToAll` (*head-switch* Q, K, V, O) | $(2 + 2\frac{H_{\text{kv}}}{H}) \frac{P-1}{P} \frac{B S d b}{P}$ | **$P \le H_{\text{kv}}$** (não escala além da contagem de cabeças *KV* sem replicação) | *NVLink* de alta biseção / *Fat-Tree IB* (não oculta `AllToAll` dentro da atenção) |
| ***Ring Attention* (*CP*)** | $(P-1)\times$ `Send/Recv` *P2P* assíncrono de $(K, V)$ | $2 (P - 1) \cdot B \frac{S}{P} H_{\text{kv}} d_h b$ (total, **sobreposto** à computação) | Requer *chunk* local $S/P \gtrsim 550\text{--}5\text{k}$ *tokens* para ocultar comm; **apenas *prefill*/*chunked-prefill*** | Tolera ***PCIe* e *InfiniBand* inter-nó** (topologia em anel casa com *links* *P2P*) |
| **Híbrido Unificado (*USP*)** | **Malha 2D *Ulysses* $\times$ *Ring*** | *Ulysses* dentro do nó *NVLink* ($P_U \le H_{\text{kv}}$); *Ring* entre nós ($P_R$) | Elimina tanto o limite de cabeças do *Ulysses* quanto o gargalo de `AllToAll` inter-nó | *NVLink* intra-nó + *InfiniBand* inter-nó |

---

## 4. Diagramas de Arquitetura e Execução

### 4.1 *Ring Attention* (Anel *P2P* de *KV*) vs. *DeepSpeed-Ulysses* (`AllToAll` *Head-Switch*)

```mermaid
flowchart TD
    SeqIn["Sequência Longa em Shards entre 4 GPUs: GPU r detém S/4 tokens, todas as H cabeças"]

    SeqIn --> U_Path["Caminho DeepSpeed-Ulysses"]
    SeqIn --> R_Path["Caminho Ring Attention"]

    U_Path --> U1["1. Proj QKV Local: [S/4, H, d_h]"]
    U1 --> U2["2. AllToAll Pré-Atenção: Transpor Seq <-> Cabeças"]
    U2 --> U3["3. FlashAttention Local: Sequência Completa S, apenas H/4 cabeças"]
    U3 --> U4["4. AllToAll Pós-Atenção: Transpor Cabeças <-> Seq -> [S/4, d]"]

    R_Path --> R1["1. Proj QKV Local: Q_r, K_r, V_r de formato [S/4, H, d_h]"]
    R1 --> R2["2. Manter Q_r estacionário; Double-buffer de blocos K, V"]
    R2 --> R3["3. Passo do Anel t: FlashAttention(Q_r, K_j, V_j) + Mesclagem Online Softmax"]
    R3 --> R4["4. Send/Recv P2P Assíncrono Sobreposto: Passar K_j, V_j para (r+1) mod 4"]
    R4 -->|"Repetir P-1 vezes"| R3
```

### 4.2 Computação de *Ring Attention* Sobreposta e Rotação *P2P* de *KV* (4 GPUs)

```mermaid
sequenceDiagram
    participant G0 as "GPU 0 (Q_0)"
    participant G1 as "GPU 1 (Q_1)"
    participant G2 as "GPU 2 (Q_2)"
    participant G3 as "GPU 3 (Q_3)"

    Note over G0,G3: Passo 0 - Computar bloco local + Iniciar Ring Send/Recv Assíncrono #1
    par Sobreposição de Computação e Comm do Passo 0
        G0->>G0: FlashAttn(Q_0, K_0, V_0) -> init (O_0, m_0, l_0)
        G1->>G1: FlashAttn(Q_1, K_1, V_1) -> init (O_1, m_1, l_1)
        G2->>G2: FlashAttn(Q_2, K_2, V_2) -> init (O_2, m_2, l_2)
        G3->>G3: FlashAttn(Q_3, K_3, V_3) -> init (O_3, m_3, l_3)
        G0->>G1: Async Send (K_0, V_0)
        G1->>G2: Async Send (K_1, V_1)
        G2->>G3: Async Send (K_2, V_2)
        G3->>G0: Async Send (K_3, V_3)
    end

    Note over G0,G3: Passo 1 - Mesclagem Online Softmax no KV recebido + Ring Send/Recv Assíncrono #2
    par Sobreposição de Computação e Comm do Passo 1
        G0->>G0: FlashAttn(Q_0, K_3, V_3) + Atualização Online Softmax
        G1->>G1: FlashAttn(Q_1, K_0, V_0) + Atualização Online Softmax
        G2->>G2: FlashAttn(Q_2, K_1, V_1) + Atualização Online Softmax
        G3->>G3: FlashAttn(Q_3, K_2, V_2) + Atualização Online Softmax
        G0->>G1: Async Send (K_3, V_3)
        G1->>G2: Async Send (K_0, V_0)
        G2->>G3: Async Send (K_1, V_1)
        G3->>G0: Async Send (K_2, V_2)
    end

    Note over G0,G3: Passos 2 e 3 completam as 2 rotações restantes -> Saída Exata de Contexto Completo O_0..O_3
```

---

[Anterior: Paralelismo Intra-Camada e Inter-Camada](./03-intra-and-inter-layer-parallelism.md) | [Índice do Estágio 7](./README.md) | [Próximo: Comunicação Coletiva (*NCCL*)](./05-collective-communication-nccl.md)