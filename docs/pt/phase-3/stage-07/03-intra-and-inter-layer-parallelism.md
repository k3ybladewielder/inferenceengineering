# 03. Paralelismo Intra-Camada e Inter-Camada

[Anterior: Arquiteturas de *Drafting*](./02-drafting-architectures.md) | [Índice do Estágio 7](./README.md) | [Próximo: Paralelismo Especializado (*EP* e *SP*)](./04-specialized-parallelism-ep-and-sp.md)

Quando os pesos ou demandas de memória de um modelo de linguagem excedem o que um único chip consegue armazenar ou ler rapidamente, o modelo precisa ser dividido entre múltiplas GPUs. Este guia explica as duas formas primárias de particionar camadas *Transformer* — dividindo *dentro* de cada camada para cortar latência, ou dividindo *entre* camadas para escalar capacidade e *throughput*.

---

## Conceitos e Terminologia Principais

Cada termo de hardware, modelo e sistemas distribuídos usado neste documento é definido abaixo em ordem lógica de dependência:

* **Pesos, Ativações e *KV Cache*:** **Pesos** (*weights*) são os parâmetros aprendidos do modelo; **ativações** (*activations*) são os vetores intermediários de *tokens* fluindo entre camadas; o ***KV cache*** armazena vetores *Key* e *Value* de atenção passados para evitar recomputá-los durante a geração.
* ***BF16*, *FP8*, *HBM* e *VRAM*:** ***BF16*** (2 bytes/número) e ***FP8*** (ponto flutuante de 8 bits, 1 byte/número) são formatos numéricos compactos. ***HBM*** (*High-Bandwidth Memory*) é a memória ultrarrápida no pacote da GPU, também referida como ***VRAM*** (*Video RAM*).
* **Camada *Transformer*, Atenção, *MLP*, *SwiGLU*, *GeLU*/*SiLU* e *RMSNorm*:** Cada **camada *Transformer*** contém um bloco de ***Self-Attention*** (quatro projeções lineares: $W_Q, W_K, W_V, W_O$) e um bloco *feedforward* ***MLP*** (*Multi-Layer Perceptron*) ($W_1, W_2$, ou ***SwiGLU*** com *gate* com $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$). ***GeLU*** e ***SiLU*** são funções de ativação não lineares elemento a elemento; ***RMSNorm*** (*Root Mean Square Normalization*) normaliza vetores de ativação; uma ***residual connection*** soma a entrada de um bloco diretamente à sua saída ($X + Y$).
* ***MHA*, *GQA*, *MQA*, *FlashAttention* e *PagedAttention*:** Em ***Multi-Head Attention* (*MHA*)**, cada cabeça de *query* ($H$) tem sua própria cabeça *Key*/*Value* ($H_{\text{kv}} = H$). ***Grouped-Query Attention* (*GQA*)** compartilha menos cabeças *KV* ($H_{\text{kv}} < H$) entre grupos de cabeças de *query* para economizar memória de *KV cache*; ***Multi-Query Attention* (*MQA*)** usa $H_{\text{kv}} = 1$. ***FlashAttention*** e ***PagedAttention*** são *kernels* de atenção em GPU rápidos e com *tiling* de memória.
* ***Prefill*, *Decode*, *Continuous Batching*, *Chunked Prefill*, *TTFT* e *ITL*:** O ***Prefill*** processa o *prompt* em paralelo (***TTFT*** = *Time-To-First-Token*); o ***Decode*** gera *tokens* sequencialmente (***ITL*** = *Inter-Token Latency*). O ***Continuous batching*** troca dinamicamente requisições finalizadas para fora de um *batch* em execução; o ***chunked prefill*** divide *prompts* longos em *chunks* de tamanho fixo para que o *prefill* não trave o *decode*.
* ***NCCL* e Primitivas Coletivas (`AllReduce`, `ReduceScatter`, `AllGather`, `Send/Recv`):** A ***NCCL*** (*NVIDIA Collective Communications Library*) orquestra comunicação multi-GPU entre ***ranks*** (IDs individuais de GPU $0 \dots P-1$). **`AllReduce(SUM)`** soma tensores entre todas as GPUs e retorna a soma completa para cada GPU; **`ReduceScatter(SUM)`** soma e divide o resultado para que cada GPU mantenha uma fatia única de $1/P$; **`AllGather`** remonta fatias de $1/P$ no tensor completo em cada GPU; **`Send/Recv`** realiza transferências ponto a ponto (***P2P***) entre duas GPUs específicas.
* **Interconexões (*NVLink*, *NVSwitch*, *PCIe*, *InfiniBand*, *RoCEv2*):** ***NVLink*** e ***NVSwitch*** são malhas GPU-para-GPU ultrarrápidas e de baixa latência dentro de um único nó servidor. ***PCIe*** é o barramento padrão de placa-mãe (muito mais lento para sincronizações frequentes de GPU). ***InfiniBand*** e ***RoCEv2*** (*RDMA over Converged Ethernet*) são malhas de rede de alta velocidade ligando nós servidores *separados*.
* ***Tensor Parallelism* (*TP*, *Column-Parallel* e *Row-Parallel* do *Megatron-LM*):** **Paralelismo intra-camada** que divide matrizes de pesos individuais *dentro* de cada camada entre $P$ GPUs. ***Column-Parallel*** divide uma matriz verticalmente ao longo de suas colunas de saída; ***Row-Parallel*** divide a matriz seguinte horizontalmente ao longo de suas linhas de entrada para que resultados parciais possam ser somados com um único `AllReduce`, reduzindo tanto a *VRAM* por GPU quanto o *ITL* de requisição única.
* ***Sequence Parallelism* (*SP*):** Uma extensão do *TP* que faz *sharding* das ativações replicadas ao longo do comprimento de sequência $S$ durante os passos de `RMSNorm` e adição residual, decompondo `AllReduce` em `ReduceScatter` + norma local + `AllGather`, reduzindo a memória de ativações em $P\times$ com zero bytes extras de comunicação.
* ***Pipeline Parallelism* (*PP*), Estágios ($p$), *Micro-Batches* ($m$) e *Pipeline Bubble*:** **Paralelismo inter-camada** que atribui grupos contíguos de camadas a $p$ **estágios** (*stages*) de GPU, encaminhando *hidden states* via `Send/Recv` *P2P*. Dividir um *batch* em $m$ ***micro-batches*** permite que estágios sobreponham trabalho, enquanto *slots* ociosos de espera durante o preenchimento/drenagem do *pipeline* formam a ***pipeline bubble*** ($\frac{p-1}{m+p-1}$).
* ***GPipe*, *1F1B* e *Interleaved 1F1B* (*Virtual Stages*):** O ***GPipe*** executa todos os $m$ *forward passes* ($F$) antes de qualquer *backward pass* ($B$), exigindo $O(m)$ de memória de ativação no treinamento. O ***1F1B*** (*One-Forward-One-Backward*) alterna $F$ e $B$ em estado estacionário, cortando a memória de ativação para $O(p)$. O ***Interleaved 1F1B*** atribui a cada GPU $v$ *chunks* não contíguos de camadas (***virtual stages***), encolhendo a *bubble* em $v\times$ ao custo de $v\times$ mais transferências *P2P*.

---

## 1. Por que o *Serving* em GPU Única Atinge Limites Rígidos

Um modelo denso de 70B parâmetros em *BF16* ($2\text{ bytes/param}$) requer $70 \times 10^9 \times 2 = 140\text{ GB}$ apenas para pesos estáticos (antes do *KV cache* ou ativações), excedendo uma H100 de $80\text{ GB}$. Um modelo de 405B em *BF16* requer $810\text{ GB}$ ($11+$ H100s). Mesmo quando um modelo *cabe* em uma GPU (ex.: 70B *FP8* com $70\text{ GB}$ em uma H100 de $80\text{ GB}$), a largura de banda *HBM* de $3.35\text{ TB/s}$ de uma única GPU limita a latência mínima de *decode* em $\frac{70\text{ GB}}{3.35\text{ TB/s}} \approx 20.9\text{ ms}$ por *token* apenas para ler os pesos da *HBM*. Dividir um modelo entre múltiplas GPUs resolve, portanto, dois problemas distintos: **capacidade total de *VRAM*** e **largura de banda agregada de *HBM***.

Dividir um *Transformer* entre $P$ GPUs exige escolher *qual dimensão* particionar:
* **Paralelismo Intra-Camada (*Tensor Parallelism*, *TP*):** Divide matrizes de pesos individuais *dentro* de cada camada entre $P$ GPUs, agregando resultados parciais em cada fronteira de camada via coletivas de alta velocidade (`AllReduce`). Reduz **tanto a *VRAM* por GPU quanto a latência de requisição única (*ITL*)**.
* **Paralelismo Inter-Camada (*Pipeline Parallelism*, *PP*):** Atribui grupos contíguos de camadas *Transformer* a GPUs diferentes, passando ativações ponto a ponto entre estágios. Aumenta o ***throughput* total do *cluster* e a capacidade de *VRAM***, mas **não reduz a latência de requisição única**.

---

## 2. *Tensor Parallelism* (Estilo *Megatron-LM*)

### 2.1 Camadas Lineares *Column-Parallel* Seguidas de *Row-Parallel*

Dividir ingenuamente uma única multiplicação matricial $Y = XW$ entre $P$ GPUs exige um `AllReduce` ou `AllGather` após *cada* camada linear. Em uma camada *Transformer* padrão (4 camadas lineares na Atenção + 2 ou 3 no *MLP*/*SwiGLU*), o *sharding* ingênuo exigiria **4 a 7 coletivas por camada**!

O ***Tensor Parallelism* do *Megatron-LM*** (Shoeybi et al., 2019) pareia uma camada ***Column-Parallel Linear*** diretamente com uma camada ***Row-Parallel Linear*** para que as ativações intermediárias permaneçam particionadas entre as GPUs sem comunicação, reduzindo a sincronização para **apenas 2 chamadas `AllReduce` por camada *Transformer*** (uma após a Atenção, uma após o *MLP*).

#### Prova Matemática para o Bloco *MLP*
Considere um *MLP* padrão de duas camadas (ou *MLP* *SwiGLU* com *gate*) em PyTorch com tensor de entrada `X` de formato `[S, d]` (replicado identicamente em todas as $P$ GPUs), primeiro peso linear `W_1` de formato `[d, d_ff]`, não linearidade elemento a elemento $\sigma(\cdot)$ (`F.gelu` ou `F.silu`), e segundo peso linear `W_2` de formato `[d_ff, d]`:

1. **Particionamento *Column-Parallel* de $W_1$:** Divida $W_1$ ao longo de suas *colunas* (dimensão de saída $d_{\text{ff}}$, isto é, `torch.chunk(W_1, P, dim=1)`) em $P$ fatias:
   $$W_1 = \big[\, W_1^{(0)} \;\big|\; W_1^{(1)} \;\big|\; \dots \;\big|\; W_1^{(P-1)} \,\big], \qquad W_1^{(r)} \in \mathbb{R}^{d \times (d_{\text{ff}}/P)}$$
   Cada *rank* de GPU $r$ computa sua fatia local independentemente usando a entrada replicada $X$:
   $$Z^{(r)} = \sigma\!\left(X W_1^{(r)}\right) \in \mathbb{R}^{S \times (d_{\text{ff}}/P)}$$
   Como $\sigma(\cdot)$ é **estritamente elemento a elemento**, aplicá-la a um tensor concatenado é idêntico a aplicá-la a cada fatia separadamente: $\sigma([A_0 \mid A_1]) = [\sigma(A_0) \mid \sigma(A_1)]$. Logo, **zero comunicação é necessária** entre $W_1$ e $W_2$! (Para *SwiGLU*, tanto $W_{\text{gate}}$ quanto $W_{\text{up}}$ são *column-parallel* ao longo de $d_{\text{ff}}$, e o produto elemento a elemento `F.silu(X @ W_gate_r) * (X @ W_up_r)` também requer zero comunicação.)

2. **Particionamento *Row-Parallel* de $W_2$:** Divida $W_2$ ao longo de suas *linhas* (dimensão de entrada $d_{\text{ff}}$) para corresponder às fatias de colunas de $Z$:
   $$W_2 = \begin{bmatrix} W_2^{(0)} \\ W_2^{(1)} \\ \vdots \\ W_2^{(P-1)} \end{bmatrix}, \qquad W_2^{(r)} \in \mathbb{R}^{(d_{\text{ff}}/P) \times d}$$
   Cada *rank* de GPU $r$ computa uma matriz de saída parcial de formato completo $[S, d]$:
   $$Y^{(r)} = Z^{(r)} W_2^{(r)} \in \mathbb{R}^{S \times d}$$

3. **Somatório Exato via Único `AllReduce`:** Pela multiplicação de matrizes em blocos:
   $$Y = Z W_2 = \big[\, Z^{(0)} \;\big|\; \dots \;\big|\; Z^{(P-1)} \,\big] \begin{bmatrix} W_2^{(0)} \\ \vdots \\ W_2^{(P-1)} \end{bmatrix} = \sum_{r=0}^{P-1} Z^{(r)} W_2^{(r)} = \sum_{r=0}^{P-1} Y^{(r)}$$
   Um único `AllReduce(SUM)` entre as $P$ GPUs soma $Y^{(r)}$ e retorna o tensor completo exato $Y \in \mathbb{R}^{S \times d}$ para cada *rank* (antes de somar a *residual connection* $X + Y$; nota: a adição de *bias* em $W_2$, se presente, é executada *após* o `AllReduce` ou apenas no *rank* $0$ para que não seja multiplicada por $P$).

### 2.2 Particionamento de *Multi-Head* e *Grouped-Query Attention* (*MHA* / *GQA*)

A *self-attention* exibe paralelismo de coluna natural entre **cabeças de atenção**:
* **Projeções Q, K, V *Column-Parallel*:** Divida $W_Q, W_K, W_V$ por cabeças de atenção para que o *rank* $r$ mantenha $H / P$ cabeças de *query* e $H_{\text{kv}} / P$ cabeças *KV*.
* **Computação de Atenção com Zero Comunicação:** Como cada cabeça de atenção computa $\text{softmax}\!\left(\frac{Q_h K_h^\top}{\sqrt{d_h}}\right) V_h$ completamente independente de todas as outras cabeças, cada GPU executa *FlashAttention*/*PagedAttention* **localmente em suas $H/P$ cabeças** e armazena apenas $1/P$ do *KV cache*!
* **Projeção de Saída *Row-Parallel* $W_O$:** Divida $W_O$ ao longo de suas linhas (correspondendo às cabeças concatenadas) para que o *rank* $r$ compute $Y_{\text{attn}}^{(r)} = \text{Concat}(O_{\text{local}}) W_O^{(r)}$, seguido por **1 `AllReduce(SUM)`**.

#### Caso de Borda Crítico: *GQA* / *MQA* Quando $H_{\text{kv}} < \text{TP}$
Em *LLMs* modernos (ex.: Llama-3-70B tem $H_Q = 64$ cabeças de *query* e $H_{\text{kv}} = 8$ cabeças *KV*; Mistral-7B tem $H_{\text{kv}} = 8$):
* Se $\text{TP} = 8$, cada GPU recebe $64 / 8 = 8$ cabeças de *query* e $8 / 8 = 1$ cabeça *KV* — divisível perfeitamente.
* Se $\text{TP} = 16$ (ou um modelo com $H_{\text{kv}} = 4$ rodando com $\text{TP} = 8$), $H_{\text{kv}} < \text{TP}$. Você **não pode** dividir a dimensão $d_{\text{head}}$ de uma única cabeça *KV* sem redução de *softmax* entre GPUs. Em vez disso, os *engines* devem **replicar** cada cabeça *KV* entre $\text{TP} / H_{\text{kv}}$ GPUs (perdendo economias de memória de *KV cache* além de $H_{\text{kv}}$ GPUs), ou alternar para *Context*/*Pipeline Parallelism*.

### 2.3 *LayerNorm* / *RMSNorm* com *Sequence Parallelism* (*SP*)

No *TP* padrão do *Megatron-LM*, a entrada/saída do `AllReduce` (formato $[B, S, d]$) e o subsequente `RMSNorm` + adição residual são **replicados identicamente** entre todas as $P$ GPUs. Durante o *prefill* de contexto longo (ex.: $S = 128{,}000$), armazenar ativações replicadas desperdiça $P\times$ de memória de ativações e duplica a computação de `RMSNorm` em todas as GPUs.

O ***Megatron Sequence Parallelism*** (Korthikanti et al., 2023) elimina essa redundância sem aumentar os bytes de comunicação:
* Decomponha `AllReduce(SUM)` (custo: $2\frac{P-1}{P} M$ bytes) em suas duas metades constituintes:
  1. **`ReduceScatter(SUM)`** ao final da camada *Row-Parallel Linear* ($W_O$ ou $W_2$), somando resultados parciais e espalhando **ao longo da dimensão de sequência $S$** para que cada *rank* $r$ receba formato $[B, S/P, d]$ (custo: $\frac{P-1}{P} M$ bytes).
  2. **Adição Residual Local + `RMSNorm` / *Dropout*** no *shard* $[B, S/P, d]$ de cada *rank* ($P\times$ menos memória de ativações e $P\times$ menos *FLOPs* de normalização).
  3. **`AllGather`** logo antes da próxima camada *Column-Parallel Linear* ($W_{QKV}$ ou $W_1$) para reconstruir a entrada completa $[B, S, d]$ (custo: $\frac{P-1}{P} M$ bytes).

O volume total de comunicação é **matematicamente idêntico** ao `AllReduce` ($1\times$ `ReduceScatter` + $1\times$ `AllGather` = $2\frac{P-1}{P}M$), enquanto a memória de ativações nas regiões não-*TP* cai em $P\times$.

### 2.4 Por que o *TP* Acelera a Latência de Requisição Única

Como cada *rank* carrega apenas $1/P$ dos pesos ($W_{\text{total}} / P$ bytes) e lê $1/P$ do *KV cache* de sua própria *HBM* em paralelo, o tempo ideal de computação+*HBM* no *decode* cai em $P\times$:
$$T_{\text{TP}}(P) = \frac{T_{\text{single}}}{P} + 2 L \cdot T_{\text{AllReduce}}\!\left(\text{bytes} = 2 \cdot B \cdot S_{\text{step}} \cdot d\right)$$
Para o Llama-3-70B ($L = 80$ camadas), há $2 \times 80 = 160$ barreiras `AllReduce` por *token* gerado! Como cada `AllReduce` de *decode* move cargas úteis minúsculas ($B \cdot d \cdot 2\text{ bytes} \approx 16\text{ KB}$ em $B=1, d=8192$), **a comunicação é estritamente *latency-bound***. Consequentemente, o *TP* escala eficientemente **apenas sobre *NVLink*/*NVSwitch* intra-nó de latência ultrabaixa** ($\sim 1\text{--}5\,\mu\text{s}$ por `AllReduce`, totalizando $\sim 0.2\text{--}0.8\text{ ms}$ nas 160 chamadas), e colapsa sobre *PCIe* ou *InfiniBand* entre nós (ver Tópico 5).

---

## 3. *Pipeline Parallelism* (*PP*)

### 3.1 Particionamento por Camada e a *Pipeline Bubble*

O ***Pipeline Parallelism*** divide as $L$ camadas *Transformer* sequencialmente em $p$ estágios — análogo a pegar um módulo `nn.Sequential` de 80 camadas em PyTorch e colocar as camadas `0..19` em `cuda:0`, `20..39` em `cuda:1`, `40..59` em `cuda:2` e `60..79` em `cuda:3`.

Em vez de barreiras `AllReduce` dentro das camadas, o estágio $s$ envia apenas o **tensor de *hidden state*** $H \in \mathbb{R}^{B \times S_{\text{step}} \times d}$ para o estágio $s+1$ via `NCCL Send/Recv` ponto a ponto ($p - 1$ saltos no total por *forward pass*). Em termos de PyTorch, se um modelo de 80 camadas é dividido entre 4 GPUs, a GPU 0 executa `layers[0:20](x)` e envia o tensor resultante `h` para a GPU 1, que executa `layers[20:40](h)`, e assim por diante. Assim que o estágio $s$ entrega $H$, ele fica livre para iniciar imediatamente a computação do próximo *micro-batch* sem esperar pelos estágios seguintes.

* **Execução Ingênua (Sem *Micro-Batching*):** Se um único *batch* passar pelas GPUs 0 $\to$ 1 $\to$ 2 $\to$ 3 sequencialmente, apenas 1 GPU fica ativa em qualquer instante! Enquanto a GPU 1 computa as camadas 20–39, as GPUs 0, 2 e 3 ficam completamente ociosas. A utilização do hardware é $\frac{1}{p}$ ($25\%$ em 4 GPUs), e a ***pipeline bubble*** (tempo ocioso) é $\frac{p - 1}{p} = 75\%$.
* ***Micro-Batching* ($m$ *micro-batches*):** Divida um *batch* global $B$ em $m$ *micro-batches* menores de tamanho $B / m$ (ex.: `torch.chunk(batch, m, dim=0)`). Assim que a GPU 0 termina o *micro-batch* 1, ela passa as ativações para a GPU 1 e inicia imediatamente o *micro-batch* 2, mantendo todos os estágios ocupados concorrentemente em estado estacionário.

### 3.2 Agendamentos *GPipe* vs. *1F1B* (e *Interleaved 1F1B*)

Embora a **inferência** execute apenas *forward passes* (onde *micro-batches* fluem continuamente pelos estágios sem *backward passes*, embora *chunks* de *prefill* vs. *batches* de *decode* ainda criem *bubbles* de desbalanceamento entre estágios), os **agendamentos de *Pipeline Parallelism*** foram formalizados tanto para treinamento quanto para cargas mistas *forward*/*backward* (e governam como os *engines* analisam o *overhead* de *bubble*):

1. **Agendamento *GPipe* (*All-Forward, All-Backward*):**
   * O estágio 0 executa *forward passes* para todos os $m$ *micro-batches* ($F_1, F_2, \dots, F_m$) antes que qualquer *backward pass* comece, e então executa todos os $m$ *backward passes* ($B_m, \dots, B_1$).
   * **Fração de *Bubble*:** Cada passo gasta $m$ *slots* de tempo em trabalho útil de *forward* (ou $2m$ *forward*+*backward* no treinamento) e $p - 1$ *slots* ociosos preenchendo/drenando o *pipeline*:
     $$\text{Bubble Fraction} = \frac{p - 1}{m + p - 1}$$
   * **Fraqueza de Memória:** No treinamento, cada estágio precisa reter ativações para *todos os $m$ micro-batches em voo* simultaneamente ($O(m)$ de memória de ativação).

2. **Agendamento *1F1B* (*One-Forward-One-Backward*):**
   * Consiste em três fases: ***Warmup*** (o estágio $s$ executa $p - 1 - s$ *micro-batches* *forward*), ***Steady State*** (cada estágio alterna estritamente $1$ *forward pass* seguido de $1$ *backward pass*) e ***Cooldown*** (drenando os *backward passes* restantes).
   * **Fração de *Bubble* Idêntica:** Ainda $\frac{p - 1}{m + p - 1}$ (quando $T_F \approx T_B$, total de *slots* $= m + p - 1$ por direção), **mas** o número máximo de *micro-batches* em voo cujas ativações devem ser armazenadas cai de $m$ para **$p$** ($O(p)$ de memória em vez de $O(m)$, permitindo um $m$ muito maior para encolher a *bubble*!).

3. ***Interleaved 1F1B* (*Virtual Stages*):**
   * Atribui a cada GPU $v$ *chunks* não contíguos de $L / (p \cdot v)$ camadas (ex.: a GPU 0 mantém as camadas $\{0\text{--}9, 40\text{--}49\}$ em vez de $\{0\text{--}19\}$).
   * Encolhe a *pipeline bubble* em $v\times$: $\text{Bubble} \approx \frac{p - 1}{v \cdot m + p - 1}$, ao custo de $v\times$ mais transferências *P2P* de ativação inter-estágios.

### 3.3 Análise de *Bubble* Específica de Inferência e Por que o *PP* Não Reduz a Latência de Requisição Única

Na **inferência pura** (*continuous batching* apenas *forward*), não há *backward passes* — então por que *pipeline bubbles* ainda ocorrem?
1. **Drenagem de *Batch* / *Continuous-Batching* e Assimetria *Prefill-Decode*:** Se o *micro-batch* 1 for um *Prefill* pesado de $4096$ *tokens* ($20\text{ ms}$ por estágio) e o *micro-batch* 2 for um passo leve de *Decode* de $B=32$ ($2\text{ ms}$ por estágio), todo estágio seguinte trava por $18\text{ ms}$ esperando atrás do *micro-batch* de *prefill* pesado! (*Chunked prefill* mitiga isso tornando todo *micro-batch* com contagem aproximadamente igual de *tokens*.)
2. **Baixa Concorrência ($m < p$):** Quando apenas $1$ requisição (ou $1$ *batch*) está ativa ($m = 1$), a fração de *bubble* é $\frac{p - 1}{1 + p - 1} = \frac{p - 1}{p}$.

Crucialmente, o ***Pipeline Parallelism* NUNCA reduz a latência de requisição única (*TTFT* ou *ITL*)**:
* Um único *token* precisa atravessar **cada camada sequencialmente** ($0 \to 1 \to \dots \to L-1$), independentemente de quantas GPUs as armazenam.
* A latência total de requisição única sob *PP* é:
  $$T_{\text{PP}}(B=1) = \sum_{s=0}^{p-1} T_{\text{stage}, s} + (p - 1) \cdot T_{\text{P2P\_hop}} \ge T_{\text{single\_GPU}}$$
  Ela é sempre *ligeiramente mais lenta* por requisição do que rodar em uma GPU única hipotética com *VRAM* suficiente, devido aos $(p - 1)$ saltos de ativação inter-GPU.
* **Por que Usar *PP* na Inferência?** (1) Para acomodar modelos que excedem a *VRAM* *NVLink* de um único nó através de **múltiplos nós** sobre *InfiniBand*/Ethernet mais lentos — onde os 160 `AllReduce`s por *token* do *TP* destruiriam a latência, enquanto o *PP* envia apenas $p - 1$ tensores *P2P* minúsculos por *token*! (2) Para escalar o ***throughput* total do sistema** (*tokens*/s entre $m \ge 4p$ *micro-batches* concorrentes) com largura de banda de comunicação mínima.

---

## 4. Diagramas de Arquitetura e Execução

### 4.1 *Tensor Parallelism* por Coluna/Linha *Megatron-LM* + *Sequence Parallelism*

```mermaid
flowchart LR
    Input["Ativação de Entrada X [B, S, d] (Replicada ou Shard SP)"] --> AG1["AllGather ao longo de S (se Sequence Parallel)"]
    AG1 --> Fork["Broadcast / Entrada Replicada X [B, S, d]"]

    Fork --> GPU0_Col["GPU 0: Col-Parallel W_1^(0) [d, d_ff/P] -> SiLU"]
    Fork --> GPU1_Col["GPU 1: Col-Parallel W_1^(1) [d, d_ff/P] -> SiLU"]

    GPU0_Col -->|"Z^(0) [B, S, d_ff/P] (Sem Comm)"| GPU0_Row["GPU 0: Row-Parallel W_2^(0) [d_ff/P, d]"]
    GPU1_Col -->|"Z^(1) [B, S, d_ff/P] (Sem Comm)"| GPU1_Row["GPU 1: Row-Parallel W_2^(1) [d_ff/P, d]"]

    GPU0_Row -->|"Parcial Y^(0) [B, S, d]"| Sync["AllReduce(SUM) [TP Padrão] OU ReduceScatter(SUM) [Sequence Parallel]"]
    GPU1_Row -->|"Parcial Y^(1) [B, S, d]"| Sync

    Sync --> Out["Soma Exata Y = Y^(0) + Y^(1) -> Residual Add + RMSNorm"]
```

### 4.2 *Pipeline Parallelism* *1F1B* (4 GPUs) vs. Sincronização *TP* Intra-Camada

```mermaid
sequenceDiagram
    participant G0 as "Estágio 0 (Camadas 0..19)"
    participant G1 as "Estágio 1 (Camadas 20..39)"
    participant G2 as "Estágio 2 (Camadas 40..59)"
    participant G3 as "Estágio 3 (Camadas 60..79)"

    Note over G0,G3: Parte A da Comparação - Agendamento Pipeline 1F1B (P2P Inter-Camada, m=4 micro-batches)
    G0->>G1: Enviar ativações F(mb1)
    par Sobreposição de Warmup
        G0->>G0: Computar F(mb2)
        G1->>G2: Computar F(mb1) e Enviar para Estágio 2
    end
    par Sobreposição de Steady State
        G0->>G1: Enviar F(mb3)
        G1->>G2: Enviar F(mb2)
        G2->>G3: Enviar F(mb1)
    end
    Note over G3: Estágio 3 conclui F(mb1) e inicia B(mb1) no treino ou emite token 1 na inferência
    G3->>G2: Enviar gradientes B(mb1) (steady state 1F1B alterna F e B)
    Note over G0,G3: Bubble = (p - 1) / (m + p - 1) = 3 / 7

    Note over G0,G3: Parte B da Comparação - Dentro de Cada Camada TP (AllReduce Intra-Camada)
    G0->>G1: TP Rank 0..3: Col/Row Attention Paralela -> AllReduce(SUM) #1
    G1->>G2: Barreira de espera entre todos os ranks TP antes do RMSNorm
    G2->>G3: Col/Row MLP Paralelo -> AllReduce(SUM) #2
    Note over G0,G3: 160 barreiras AllReduce por token para L=80 camadas
```

---

## 5. Matriz Resumo de *TP* vs. *PP*

| Propriedade | *Tensor Parallelism* (*TP*) | *Pipeline Parallelism* (*PP*) |
| :--- | :--- | :--- |
| **Eixo de Particionamento** | Linhas/colunas de matrizes de pesos e cabeças de atenção *dentro* de cada camada | Grupos contíguos de *camadas inteiras* entre estágios |
| ***Sharding* de *KV Cache*** | $1/P$ por GPU (até $P > H_{\text{kv}}$) | $1/p$ das camadas por GPU (sempre exato) |
| **Primitiva Coletiva** | `AllReduce` (ou `ReduceScatter` + `AllGather` com *SP*) | `Send` / `Recv` ponto a ponto entre estágios adjacentes |
| **Sincronizações por *Token* ($L=80$)** | $2L = 160$ barreiras coletivas bloqueantes | $p - 1$ saltos sequenciais de estágio (ex.: $3$ para $p=4$) |
| **Latência de Requisição Única (*ITL*)** | **Melhora** ($\sim 1/P$ tempo de computação/*HBM*) | **Degrada ligeiramente** (adiciona $p-1$ saltos *P2P*; zero *speedup*) |
| **Escala de *Throughput*** | Alta com $P$ pequeno, limitada pelo *overhead* de `AllReduce` | Alta quando $m \gg p$ (amortiza a *pipeline bubble*) |
| **Interconexão Necessária** | ***NVLink* / *NVSwitch*** (latência ultrabaixa, alta largura de banda) | Tolera ***InfiniBand* / *RoCEv2*** entre nós |

---

[Anterior: Arquiteturas de *Drafting*](./02-drafting-architectures.md) | [Índice do Estágio 7](./README.md) | [Próximo: Paralelismo Especializado (*EP* e *SP*)](./04-specialized-parallelism-ep-and-sp.md)