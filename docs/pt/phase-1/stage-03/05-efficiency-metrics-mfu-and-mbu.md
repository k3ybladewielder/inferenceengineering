# 05. Métricas de Eficiência: *MFU* e *MBU*

[← 04. Arquiteturas Mixture-of-Experts](./04-mixture-of-experts-architectures.md) | [Visão Geral do Estágio 3](./README.md) | [Syllabus Completo](../../syllabus.md)

Medir se um motor de inferência é realmente rápido exige réguas diferentes para o processamento de *prompt* e para a geração de *tokens*. Este documento detalha cada suboperação dentro de uma camada Transformer, define ***MFU*** e ***MBU*** rigorosamente e conduz uma auditoria completa de hardware de ponta a ponta em uma NVIDIA H100.

---

## Conceitos e Terminologia Central

Cada conceito abaixo é ordenado de modo que definições posteriores dependam apenas das anteriores:

* ***Token*, *Batch Size* ($B$), Comprimentos de Contexto ($S_p, S_{\text{ctx}}$) e *Tokens* Ativos ($M$):** Um *token* é a unidade básica de texto. $B$ é o número de requisições concorrentes; $S_p$ é o comprimento do *prompt* em *tokens*; $S_{\text{ctx}}$ é o comprimento de contexto em cache; $M$ é o total de *tokens* ativos em um *forward pass* ($M = B \cdot S_p$ no *Prefill*, $M = B$ no *Decode*).
* **Camada *Decoder* Transformer e Dimensões ($d, n_q, n_{kv}, d_h, d_{\text{ffn}}, V$):** Uma camada com largura oculta $d$ ($d_{\text{model}} = n_q \cdot d_h$), $n_q$ cabeças *Query*, $n_{kv}$ cabeças *Key/Value* (sob **GQA** ou **MQA**, com razão de grupo $G = n_q / n_{kv}$), largura de cabeça $d_h$, largura intermediária $d_{\text{ffn}}$ da **SwiGLU FFN** (*Feed-Forward Network* com *gating* usando a ativação **SiLU** e produto *elementwise* $\odot$) e tamanho de vocabulário $V$ para a projeção final de saída ***LM Head***.
* ***Prefill*, *Decode*, TTFT e ITL:** *Prefill* processa todos os *tokens* do *prompt* em paralelo (definindo **TTFT**, *Time to First Token*); *Decode* gera 1 *token* por requisição por passo (medido por **ITL**, *Inter-Token Latency*).
* **HBM (*High Bandwidth Memory*, ex.: HBM3 / HBM3e) e SRAM:** **HBM** é a memória principal fora do chip da GPU ($3{,}35\text{ TB/s}$ na H100; $4{,}8\text{ TB/s}$ na H200); **SRAM** é memória rápida *on-chip* dentro das unidades de computação da GPU.
* ***KV Cache* e FlashAttention:** O *KV Cache* armazena vetores *Key* e *Value* passados na HBM. **FlashAttention** usa *tiling* em SRAM para computar atenção exata ($QK^T$, máscara causal, *softmax*, $PV$) sem escrever a matriz de pontuação $O(S_p^2)$ na HBM.
* **Ops *Elementwise* e de Redução (RMSNorm, RoPE, Somas Residuais, SiLU) e *Operator Fusion*:** Passos leves não matriciais — **RMSNorm** (normalização), **RoPE** (codificação posicional rotatória), **Somas Residuais** (*skip connections*) e **SiLU**. ***Operator fusion*** mescla esses passos em *kernels* vizinhos para que as ativações permaneçam na SRAM/registradores em vez de fazer viagens de ida e volta à HBM.
* **Precisão Numérica ($b$ bytes/elem: BF16, FP16, FP8, FP4, W4A16) e Esparsidade 2:4:** **BF16/FP16** usam 2 bytes; **FP8** usa 1 byte; **FP4 / W4A16** armazenam pesos em 4 bits ($0{,}5\text{ B}$) com ativações de 16 bits. **Esparsidade estruturada 2:4** é um modo de hardware que zera 2 em cada 4 pesos para dobrar a taxa matemática nominal de pico.
* **FLOP, FLOPs, FLOP/s, *Tensor Cores* (MMA), GEMM e *Skinny GEMM*:** Um **FLOP** é uma operação de ponto flutuante; **FLOPs** é o total de operações; **FLOP/s** é a taxa de execução. *Tensor Cores* executam instruções **MMA** (*Matrix Multiply-Accumulate*). **GEMM** é multiplicação densa matriz-matriz; ***skinny GEMM*** tem $M$ pequeno.
* **Intensidade Aritmética ($I$), Modelo *Roofline*, *Ridge Point* ($I^*$), *Compute-Bound* vs. *Memory-Bound*:** $I = \text{FLOPs}/\text{Bytes}_{\text{HBM}}$. O modelo *Roofline* limita a velocidade em $\min(F_{\text{peak}}, I \cdot \text{BW}_{\text{peak}})$, encontrando-se no *ridge point* $I^* = F_{\text{peak}}/\text{BW}_{\text{peak}}$ ($295{,}3\text{ FLOPs/B}$ na H100 BF16). Operações com $I < I^*$ são *memory-bound*; $I \ge I^*$ são *compute-bound*.
* ***MoE* (*Mixture-of-Experts*: $N_s, K, E, d_{\text{ffn}}^{\text{exp}}$):** Camadas FFN esparsas com $N_s$ especialistas compartilhados e $K$ especialistas roteados ativos dentre $E$ totais, onde leituras de pesos na HBM escalam com o número esperado de especialistas distintos atingidos $\mathbb{E}[E_{\text{active}}(M)]$.
* ***MFU* (*Model FLOPs Utilization*) vs. *HFU* (*Hardware FLOPs Utilization*):** ***MFU*** é a taxa útil mínima alcançada de FLOP/s do modelo dividida pelo pico de FLOP/s do hardware ($F_{\text{peak}}$). ***HFU*** também conta FLOPs desperdiçados pelo hardware (ex.: preenchimento com zeros de *ragged batches* de comprimentos desiguais ou computação da atenção triangular superior mascarada).
* ***MBU* (*Model Bandwidth Utilization*):** Mínimo necessário alcançado de bytes/s na HBM (pesos + *KV Cache* + ativações de fronteira) dividido pela largura de banda de pico da HBM ($\text{BW}_{\text{peak}}$).
* **Alavancas de Otimização de Serviço:** ***Chunked Prefill*** (dividir *prompts* longos em pedaços de tamanho fixo), ***CUDA Graphs*** (reexecutar sequências capturadas de *kernels* para eliminar latência de lançamento na CPU), ***Speculative Decoding*** (verificar múltiplos *tokens* rascunho em paralelo), **PagedAttention** (armazenar *KV Cache* em páginas de memória não contíguas) e **Desagregação *Prefill*/*Decode*** (isolar *Prefill* e *Decode* em *pools* de GPUs separados).

---

## 1. Anatomia das Operações por Camada: FLOPs Exatos e Bytes Movidos na HBM

Uma única camada *decoder* Transformer não é uma multiplicação matricial uniforme; é um *pipeline* de cinco estágios estruturalmente distintos cujas intensidades aritméticas diferem em **três ordens de grandeza**. Da perspectiva do PyTorch, embora `QKV`, `Attention`, `Out` e `FFN` executem todos dentro do mesmo método `forward()`, alguns estágios realizam multiplicações matriciais pesadas que reutilizam dados carregados centenas de vezes, enquanto outros (como `RMSNorm`, `RoPE` e Atenção do *Decode*) transmitem tensores enormes da HBM apenas para realizar poucas operações aritméticas por elemento. Seja:
* $B$: *Batch size*; $S_p$: *tokens* de *Prefill* por sequência; $S_{\text{ctx}}$: comprimento de contexto KV em cache por sequência durante o *Decode*.
* $M$: *Tokens* ativos no *forward pass* ($M = B \cdot S_p$ no *Prefill*; $M = B$ no *Decode*).
* $d$: Dimensão oculta do modelo ($d_{\text{model}} = n_q \cdot d_h$).
* $n_q, n_{kv}, d_h$: Cabeças *Query*, cabeças KV (GQA/MQA) e dimensão da cabeça.
* $d_{\text{ffn}}$: Dimensão intermediária da MLP (para SwiGLU, tipicamente $\sim 2{,}67 d$ a $3{,}5 d$).
* $b$: Precisão em bytes por elemento ($b = 2$ para BF16/FP16).

### 1.1 Equações por Componente da Camada

1. **Projeção Linear QKV ($W_Q \in \mathbb{R}^{d \times n_q d_h}$, $W_K, W_V \in \mathbb{R}^{d \times n_{kv} d_h}$):**
   * **FLOPs:** $2 M d \cdot (n_q + 2 n_{kv}) d_h$
   * **Bytes Movidos:** $b \cdot \big[d(n_q + 2n_{kv})d_h + M d + M(n_q + 2n_{kv})d_h\big]$ *(assumindo leitura fusionada de $X$ uma vez no QKV; não fusionada lê $X$ 3 vezes)*.
   * **Regime:** *Compute-bound* no *Prefill* ($M \gg M^*$); *Weight-bandwidth-bound* no *Decode* ($M \ll M^*$).

2. **Núcleo de Atenção ($QK^T$, Máscara Causal + *Softmax*, $PV$) com FlashAttention:**
   * ***Prefill* ($M = B \cdot S_p$):**
     * **FLOPs Causais:** $2 \cdot B \cdot n_q \cdot S_p^2 \cdot d_h$ *(metade de $4 B n_q S_p^2 d_h$ devido ao mascaramento causal triangular inferior)*.
     * **Bytes na HBM (FlashAttention):** Lê $Q, K, V$ e escreve $O$, evitando a materialização $O(S_p^2)$ na HBM:
       $\text{Bytes} = b \cdot B \cdot S_p \cdot d_h \cdot (2 n_q + 2 n_{kv})$.
     * **Intensidade Aritmética:**
       $$I_{\text{Attn, Prefill}} = \frac{2 B n_q S_p^2 d_h}{b \cdot B S_p d_h (2n_q + 2n_{kv})} = \frac{n_q}{b(n_q + n_{kv})} S_p$$
       Como $I \propto S_p$, a Atenção de *Prefill* com *prompt* longo torna-se rapidamente ***compute-bound*** (ex.: para Llama-3 8B com $n_q=32, n_{kv}=8, b=2, S_p=2048$: $I = \frac{32}{80} \times 2048 = \mathbf{819{,}2\text{ FLOPs/B}} > 295{,}3$).
   * ***Decode* ($M = B$, atendendo sobre $S_{\text{ctx}}$ *tokens* em cache por sequência):**
     * **FLOPs:** $4 \cdot B \cdot n_q \cdot S_{\text{ctx}} \cdot d_h$ *(nenhuma esparsidade causal necessária já que todos os $S_{\text{ctx}}$ *tokens* precedem o *token* atual)*.
     * **Bytes na HBM:** Lê $Q$ ($B n_q d_h$), lê o *KV Cache* inteiro ($2 B S_{\text{ctx}} n_{kv} d_h$), escreve $O$ ($B n_q d_h$):
       $\text{Bytes} \approx 2 b \cdot B \cdot S_{\text{ctx}} \cdot n_{kv} \cdot d_h$ (para $S_{\text{ctx}} \gg 1$).
     * **Intensidade Aritmética:**
       $$I_{\text{Attn, Decode}} \approx \frac{4 B n_q S_{\text{ctx}} d_h}{2 b B S_{\text{ctx}} n_{kv} d_h} = \frac{2}{b} \cdot \frac{n_q}{n_{kv}} = \frac{2 G}{b}$$
       **Invariância Crítica:** O *batch size* $B$ e o comprimento de contexto $S_{\text{ctx}}$ **cancelam-se completamente**! Em BF16 ($b=2$), MHA ($G=1$) fica travado em $I = \mathbf{1{,}0\text{ FLOP/B}}$, e GQA do Llama-3 8B ($G=4$) fica travado em $I = \mathbf{4{,}0\text{ FLOPs/B}}$ — o que significa que **a Atenção no *Decode* é permanentemente *memory-bandwidth-bound* em TODO *batch size***!

3. **Projeção de Saída ($W_O \in \mathbb{R}^{n_q d_h \times d}$):**
   * **FLOPs:** $2 M d^2$
   * **Bytes Movidos:** $b \cdot (d^2 + 2 M d)$
   * **Regime:** *Compute-bound* no *Prefill*; *Weight-bandwidth-bound* no *Decode*.

4. ***SwiGLU Feed-Forward Network* ($W_{\text{gate}}, W_{\text{up}} \in \mathbb{R}^{d \times d_{\text{ffn}}}$, $W_{\text{down}} \in \mathbb{R}^{d_{\text{ffn}} \times d}$):**
   * **FLOPs:** $3 \times (2 M d \cdot d_{\text{ffn}}) = 6 M d \cdot d_{\text{ffn}}$ *(mais $O(M d_{\text{ffn}})$ desprezível para $\text{SiLU}(\cdot) \odot (\cdot)$)*.
   * **Bytes Movidos (BF16, *gate+up* não fusionado vs. fusionado):** $\approx b \cdot (3 d \cdot d_{\text{ffn}} + 2 M d + 2 M d_{\text{ffn}})$.
   * **Variante *MoE*:** FLOPs escalam pelos especialistas ativos $(N_s + K) \cdot 6 M d \cdot d_{\text{ffn}}^{\text{exp}}$; Bytes movidos escalam pelo número de **especialistas distintos atingidos** $\mathbb{E}[E_{\text{active}}(M)] \cdot 3 b d \cdot d_{\text{ffn}}^{\text{exp}}$.

5. **Ops *Elementwise* e de Redução (RMSNorm, RoPE, Somas Residuais, SiLU):**
   * **FLOPs:** $\sim 4\text{--}8$ ops por elemento escalar ($O(M d)$).
   * **Bytes Movidos:** Lê e escreve tensores completos de ativação ($2 b M d$ por *kernel* não fusionado).
   * **Intensidade Aritmética:** **$I \approx 0{,}5\text{ a }2{,}0\text{ FLOPs/B}$ tanto no *Prefill* quanto no *Decode*!** Mesmo durante *Prefills* massivos, *kernels* não fusionados de RMSNorm/RoPE/Residual batem na parede de largura de banda da HBM porque leem um tensor de ativação inteiro da HBM, realizam apenas um punhado de operações *elementwise* em cada número e o escrevem logo de volta — motivo pelo qual a fusão de operadores (*operator fusion*, Estágio 8) os mescla aos *kernels* adjacentes para que os dados nunca saiam da SRAM rápida.

```mermaid
flowchart LR
    Sub["Operações da Camada Transformer"] --> E1["RMSNorm, RoPE, Residual (AI = 0,5 a 2 FLOP/B)"]
    Sub --> QKV["Projeções QKV + O (Prefill AI > 500, Decode AI ~ B)"]
    Sub --> Attn["Núcleo de Atenção (Prefill AI ~ 0,4*Sp, Decode AI = 2G/b)"]
    Sub --> FFN["SwiGLU FFN / MoE (Prefill AI > 800, Decode AI ~ B ou B*K/E)"]

    E1 -->|"Sempre"| MemBound["REGIÃO MEMORY-BOUND: Abaixo do Ridge Point I* = 295,3 (Largura de Banda HBM / MBU)"]
    QKV -->|"Decode (B pequeno)"| MemBound
    Attn -->|"Decode (todo B)"| MemBound
    FFN -->|"Decode (B pequeno) ou MoE Esparso"| MemBound

    QKV -->|"Prefill (Sp grande)"| CompBound["REGIÃO COMPUTE-BOUND: Acima do Ridge Point I* = 295,3 (Tensor Cores / MFU)"]
    Attn -->|"Prefill (Sp >= 740)"| CompBound
    FFN -->|"Prefill (Sp grande)"| CompBound
```

---

## 2. Definições Exatas: *MFU* vs. *MBU*

### 2.1 *Model FLOPs Utilization* (*MFU*)

***MFU*** (Chowdhery et al., PaLM 2022; adaptada para inferência) mede a fração do *throughput* teórico de computação de pico do hardware efetivamente entregue para **FLOPs úteis do modelo**:

$$\text{MFU} = \frac{\text{Model FLOP/s Alcançado}}{\text{Pico de FLOP/s do Hardware}} = \frac{\text{FLOPs}_{\text{model\_forward}}}{\Delta t_{\text{measured}} \times F_{\text{peak}}}$$

* **Por que *"Model FLOPs"* em vez de *"Hardware FLOPs"* (*HFU*)?** Se você preenche (*pad*) um *batch* de *prompts* de comprimentos desiguais para um tensor retangular uniforme (`torch.nn.utils.rnn.pad_sequence`), os *Tensor Cores* da GPU multiplicarão obedientemente todos aqueles *tokens* preenchidos com zero. Da mesma forma, um *kernel* de atenção ingênuo computa a matriz inteira de pontuações $N \times N$ e só mascara o triângulo superior depois. A ***Hardware FLOPs Utilization* (*HFU*)** conta toda essa matemática desperdiçada como "produtiva", enquanto a ***MFU*** credita estritamente os FLOPs matemáticos mínimos exigidos pelos *tokens* reais sem *padding* e pelo triângulo causal.
* **Casamento de Precisão em $F_{\text{peak}}$:** Sempre case $F_{\text{peak}}$ com o tipo de dado ativo nos *Tensor Cores* (ex.: na H100 SXM5: $989{,}4\text{ TFLOP/s}$ para BF16/FP16; $1.978{,}9\text{ TFLOP/s}$ para FP8 — excluindo esparsidade estruturada 2:4 a menos que a esparsidade esteja realmente habilitada).

### 2.2 *Model Bandwidth Utilization* (*MBU*)

***MBU*** mede a fração da largura de banda teórica de pico da HBM do hardware efetivamente utilizada para transferir o mínimo necessário de pesos do modelo, entradas do *KV Cache* e ativações de fronteira:

$$\text{MBU} = \frac{\text{Bytes/s HBM Alcançados}}{\text{Largura de Banda de Pico HBM}} = \frac{\text{Bytes}_{\text{weights}} + \text{Bytes}_{\text{KV\_cache}} + \text{Bytes}_{\text{activations}}}{\Delta t_{\text{measured}} \times \text{BW}_{\text{peak}}}$$

* Para H100 SXM5, $\text{BW}_{\text{peak}} = 3{,}35\text{ TB/s}$ (para H200 com HBM3e, $\text{BW}_{\text{peak}} = 4{,}8\text{ TB/s}$).
* Note que em um único passo de *Decode* *memory-bound* ($\Delta t_{\text{measured}}$), ler uma pegada de 14 GB de pesos + KV em $5{,}2\text{ ms}$ resulta em $\text{BW Alcançada} = 14\text{ GB} / 0{,}0052\text{ s} = 2{,}69\text{ TB/s} \implies \text{MBU} = 2{,}69 / 3{,}35 = \mathbf{80{,}3\%}$.

### 2.3 Por que *MFU* Governa o *Prefill* Enquanto *MBU* Governa o *Decode*

Pelo limite *Roofline*, o tempo mínimo possível de execução $\Delta t_{\min}$ é ditado por qualquer teto que for atingido primeiro:

$$\Delta t_{\min} = \max\!\left(\frac{\text{FLOPs}_{\text{model}}}{F_{\text{peak}}},\;\; \frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{peak}}}\right)$$

* **Durante o *Prefill*:** $\frac{\text{FLOPs}_{\text{model}}}{F_{\text{peak}}} \gg \frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{peak}}}$. $\text{MFU}$ ideal $\to 100\%$ (motores bem ajustados alcançam **55%–75% MFU**; perdas restantes vêm de ops não-*matmul*, desbalanceamento de *tiles* causais e lacunas de lançamento de *kernels*), enquanto a MBU ideal fica bem abaixo de $25\%$. **MFU mede diretamente a eficiência do *Prefill*.**
* **Durante o *Decode*:** $\frac{\text{Bytes}_{\text{HBM}}}{\text{BW}_{\text{peak}}} \gg \frac{\text{FLOPs}_{\text{model}}}{F_{\text{peak}}}$. Mesmo em silício teoricamente infinitamente rápido rodando a $100\%$ MBU, a MFU do *Decode* é fisicamente limitada a:
  $$\text{MFU}_{\text{ceiling}} = \frac{I_{\text{decode}}}{I^*} = \frac{\text{FLOPs}_{\text{model}} / \text{Bytes}_{\text{HBM}}}{F_{\text{peak}} / \text{BW}_{\text{peak}}}$$
  Em $B = 1$ BF16, $I_{\text{decode}} \approx 1{,}1\text{ FLOP/B}$ vs. $I^* = 295{,}3\text{ FLOP/B}$, limitando rigidamente a MFU em **$0{,}37\%$**! Otimizar um *kernel* de *decode* de usuário único para MFU não faz sentido; **MBU (mirando 70%–85%+)** é a verdadeira estrela-guia de engenharia para o *Decode*.

---

## 3. Auditoria Completa Trabalhada: Llama-3 8B na H100 SXM5

Vamos realizar uma auditoria analítica exata de ponta a ponta do **Llama-3 8B (BF16, $b=2$)** em uma **H100 SXM5** ($F_{\text{peak}} = 989{,}4\text{ TFLOP/s}$, $\text{BW}_{\text{peak}} = 3{,}35\text{ TB/s}$, $I^* = 295{,}3\text{ FLOPs/B}$):
* **Constantes arquiteturais:** $L = 32$ camadas, $d = 4096$, $n_q = 32$, $n_{kv} = 8$, $d_h = 128$, $d_{\text{ffn}} = 14336$, vocabulário $V = 128.256$.
* **Contagem de pesos lineares por camada:**
  * $W_Q + W_O$: $2 \times 4096^2 = 33.554.432$ params ($67{,}11\text{ MB}$).
  * $W_K + W_V$: $2 \times 4096 \times 1024 = 8.388.608$ params ($16{,}78\text{ MB}$).
  * SwiGLU ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$): $3 \times 4096 \times 14336 = 176.160.768$ params ($352{,}32\text{ MB}$).
  * **Total por camada:** $218.103.808$ params = **$436{,}21\text{ MB}$** em BF16.
* **LM Head:** $4096 \times 128.256 = 525.336.576$ params = **$1.050{,}67\text{ MB}$** em BF16 (mais tabela de consulta de *embeddings* de $525{,}3\text{M}$, que lê apenas $M$ linhas de tamanho $d$, largura de banda desprezível).

### Cenário A: *Prefill* ($B = 1, S_p = 2048 \implies M = 2048$)

| Componente da Camada (x32) | FLOPs / Camada | Bytes Mín. HBM / Camada | Intensidade Aritmética | Regime |
| :--- | :---: | :---: | :---: | :--- |
| **Projeção QKV** | $103{,}08\text{ GFLOPs}$ | $125{,}83\text{ MB}$ | $819{,}2\text{ FLOP/B}$ | *Compute-Bound* |
| **Atenção Causal (Flash)** | $34{,}36\text{ GFLOPs}$ | $41{,}94\text{ MB}$ | $819{,}2\text{ FLOP/B}$ | *Compute-Bound* |
| **Projeção de Saída** | $68{,}72\text{ GFLOPs}$ | $100{,}66\text{ MB}$ | $682{,}7\text{ FLOP/B}$ | *Compute-Bound* |
| **SwiGLU FFN** | $721{,}55\text{ GFLOPs}$ | $486{,}54\text{ MB}$ | $1.483{,}0\text{ FLOP/B}$ | *Compute-Bound* |
| **RMSNorm + RoPE + Res** | $\sim 0{,}12\text{ GFLOPs}$ | $\sim 117{,}44\text{ MB}$ | $\sim 1{,}0\text{ FLOP/B}$ | *Memory-Bound* |
| **Total de Uma Camada** | **$927{,}83\text{ GFLOPs}$** | **$872{,}41\text{ MB}$** | **$1.063{,}5\text{ FLOP/B}$** | ***Compute-Bound*** |

* **Totais Completos 32 Camadas + LM Head:**
  * $\text{FLOPs}_{\text{total}} = 32 \times 927{,}83\text{ GFLOPs} + (2 \times 2048 \times 4096 \times 128256) = 29{,}69 + 2{,}15 = \mathbf{31{,}84\text{ TFLOPs}}$.
  * $\text{Bytes}_{\text{total}} = 32 \times 872{,}41\text{ MB} + 2{,}12\text{ GB (LM head)} \approx \mathbf{30{,}0\text{ GB}}$.
  * Limite inferior *Roofline*: $\max\!\left(\frac{31{,}84\text{ TFLOPs}}{989{,}4\text{ TFLOP/s}},\; \frac{30{,}0\text{ GB}}{3{,}35\text{ TB/s}}\right) = \max(32{,}18\text{ ms},\; 8{,}96\text{ ms}) = \mathbf{32{,}18\text{ ms}}$.
* **Se o TTFT medido for $= 46{,}0\text{ ms}$:**
  * $\text{MFU} = \frac{31{,}84\text{ TFLOPs}}{0{,}046\text{ s} \times 989{,}4\text{ TFLOP/s}} = \mathbf{69{,}96\%}$ *(KPI Primário: alta utilização de computação)*.
  * $\text{MBU} = \frac{30{,}0\text{ GB}}{0{,}046\text{ s} \times 3{,}35\text{ TB/s}} = \mathbf{19{,}47\%}$.

### Cenário B: *Decode* de Requisição Única ($B = 1, M = 1, S_{\text{ctx}} = 4096$)

| Componente da Camada (x32) | FLOPs / Camada | Bytes Mín. HBM / Camada | Intensidade Aritmética | Regime |
| :--- | :---: | :---: | :---: | :--- |
| **Projeção QKV** | $50{,}33\text{ MFLOPs}$ | $50{,}35\text{ MB}$ | $1{,}00\text{ FLOP/B}$ | *Memory-Bound* |
| **Atenção *Decode* ($S_{\text{ctx}}=4096$)** | $67{,}11\text{ MFLOPs}$ | $16{,}80\text{ MB}$ (leitura KV) | $4{,}00\text{ FLOP/B}$ | *Memory-Bound* |
| **Projeção de Saída** | $33{,}55\text{ MFLOPs}$ | $33{,}57\text{ MB}$ | $1{,}00\text{ FLOP/B}$ | *Memory-Bound* |
| **SwiGLU FFN** | $352{,}32\text{ MFLOPs}$ | $352{,}38\text{ MB}$ | $1{,}00\text{ FLOP/B}$ | *Memory-Bound* |
| **RMSNorm + RoPE + Res** | $\sim 0{,}06\text{ MFLOPs}$ | $\sim 0{,}06\text{ MB}$ | $\sim 1{,}00\text{ FLOP/B}$ | *Memory-Bound* |
| **Total de Uma Camada** | **$503{,}37\text{ MFLOPs}$** | **$453{,}16\text{ MB}$** | **$1{,}11\text{ FLOP/B}$** | ***Memory-Bound*** |

* **Totais Completos 32 Camadas + LM Head:**
  * $\text{FLOPs}_{\text{total}} = 32 \times 503{,}37\text{ MFLOPs} + 1{,}051\text{ GFLOPs} = \mathbf{17{,}16\text{ GFLOPs}}$.
  * $\text{Bytes}_{\text{total}} = 32 \times 453{,}16\text{ MB} + 1{,}051\text{ GB} = \mathbf{15{,}55\text{ GB}}$.
  * Limite inferior *Roofline*: $\max\!\left(\frac{17{,}16\text{ GFLOPs}}{989{,}4\text{ TFLOP/s}},\; \frac{15{,}55\text{ GB}}{3{,}35\text{ TB/s}}\right) = \max(0{,}017\text{ ms},\; 4{,}64\text{ ms}) = \mathbf{4{,}64\text{ ms}}$.
* **Se o ITL medido for $= 5{,}80\text{ ms}$:**
  * $\text{MBU} = \frac{15{,}55\text{ GB}}{0{,}0058\text{ s} \times 3{,}35\text{ TB/s}} = \mathbf{80{,}0\%}$ *(KPI Primário: saturação quase ótima de largura de banda)*.
  * $\text{MFU} = \frac{17{,}16\text{ GFLOPs}}{0{,}0058\text{ s} \times 989{,}4\text{ TFLOP/s}} = \mathbf{0{,}30\%}$ *(Fisicamente limitada a $0{,}37\%$ mesmo a 100% MBU)*.

### Cenário C: *Decode* em *Batch* ($B = 64, M = 64, S_{\text{ctx}} = 4096$)

* Pesos lineares ($15{,}01\text{ GB}$ totais) são lidos **uma vez**, enquanto leituras do *KV Cache* crescem **64x** ($32 \times 64 \times 16{,}78\text{ MB} = \mathbf{34{,}36\text{ GB}}$)!
* $\text{FLOPs}_{\text{total}} = 64 \times 17{,}16\text{ GFLOPs} = \mathbf{1{,}098\text{ TFLOPs}}$; $\text{Bytes}_{\text{total}} \approx \mathbf{50{,}0\text{ GB}}$ ($I = \mathbf{21{,}96\text{ FLOPs/B}}$).
* Limite inferior *Roofline*: $\frac{50{,}0\text{ GB}}{3{,}35\text{ TB/s}} = \mathbf{14{,}93\text{ ms}}$ ($\implies 64 / 0{,}01493 = 4.287\text{ tok/s}$ de *throughput* de pico).
* A $18{,}0\text{ ms}$ de ITL medido: **$\text{MBU} = 82{,}9\%$**, **$\text{MFU} = 6{,}17\%$**. Note que mesmo em $B=64$, **a largura de banda do *KV Cache* é 2,3x maior que a largura de banda dos pesos**, mantendo o passo firmemente *memory-bound* e a MBU como a métrica primária.

---

## 4. Dinâmica Intra-Passagem de *MFU* e *MBU* em Uma Única Camada

O diagrama de sequência abaixo traça como a utilização de hardware vira dinamicamente dentro de um único *forward pass* entre as cinco suboperações de uma camada Transformer durante ***Prefill* ($M=2048$)** versus ***Decode* ($M=64, S_{\text{ctx}}=4096$)**:

```mermaid
sequenceDiagram
    participant Norm as "RMSNorm & RoPE"
    participant QKV as "Projeção Linear QKV"
    participant Attn as "Núcleo de Atenção"
    participant Out as "Projeção de Saída"
    participant FFN as "SwiGLU FFN"

    Note over Norm,FFN: PASSAGEM PREFILL (M = 2048 tokens)
    Norm->>QKV: Leitura/escrita de ativação (MBU alto ~75%, MFU < 1%)
    QKV->>Attn: GEMM Denso (MFU ~70%, MBU ~25%, Compute-Bound)
    Attn->>Out: FlashAttention O(N) SRAM (MFU ~65%, MBU ~24%, Compute-Bound)
    Out->>FFN: GEMM Denso (MFU ~68%, MBU ~29%, Compute-Bound)
    FFN-->>Norm: SwiGLU 3x GEMM (MFU ~75%, MBU ~15%, Compute-Bound)

    Note over Norm,FFN: PASSAGEM DECODE (M = 64 tokens, S_ctx = 4096)
    Norm->>QKV: Ops vetoriais minúsculas (MBU baixo por latência de lançamento)
    QKV->>Attn: Skinny GEMM (MBU ~80%, MFU ~16%, Weight-Bound)
    Attn->>Out: Transmitir 64 x 4096 KV Cache (MBU ~85%, MFU ~1%, KV-Bound!)
    Out->>FFN: Skinny GEMM (MBU ~80%, MFU ~16%, Weight-Bound)
    FFN-->>Norm: SwiGLU 3x Skinny GEMM (MBU ~85%, MFU ~17%, Weight-Bound)
```

---

## 5. Matriz Resumida de Decisão para Engenheiros de Inferência

| Fase / Carga de Trabalho | Gargalo Primário | Métrica Alvo | Valor Típico Bem Ajustado | Alavancas Primárias de Otimização |
| :--- | :--- | :---: | :---: | :--- |
| ***Prefill*** (*prompts* longos) | FLOP/s MMA dos *Tensor Cores* | **MFU** | $55\%\text{--}75\%$ | *Tensor Cores* FP8, FlashAttention-3, dimensionamento de *Chunked Prefill*, *Operator Fusion* |
| ***Decode*** (*batch* baixo $B \le 16$) | BW de Leitura de Pesos HBM | **MBU** | $70\%\text{--}85\%$ | Quantização *weight-only* (FP4/W4A16/FP8), *CUDA Graphs*, *Speculative Decoding* |
| ***Decode*** (*batch* grande / ctx longo) | BW de Leitura de *KV Cache* HBM | **MBU** | $75\%\text{--}88\%$ | GQA/MLA, quantização FP8 do *KV Cache*, PagedAttention, Desagregação *Prefill*/*Decode* |

---

**Navegação:** [← 04. Arquiteturas Mixture-of-Experts](./04-mixture-of-experts-architectures.md) | [Visão Geral do Estágio 3](./README.md) | [Syllabus Completo](../../syllabus.md)
