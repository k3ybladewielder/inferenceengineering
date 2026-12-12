# 04. *Unit Economics* de Inferência

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: Orquestração *Spot* e Resiliência](./03-spot-orchestration-and-resilience.md) | **Tópico 04 de 05** | [Próximo: Governança *Multi-Tenant* →](./05-multi-tenant-governance.md)

---

Executar modelos de IA em produção é caro, e precificar *tokens* corretamente exige compreender os limites físicos de hardware de cada GPU. Este capítulo deriva o custo exato por milhão de *tokens* de entrada e saída a partir dos primeiros princípios, explicando por que *tokens* de saída custam de 3× a 10× mais do que *tokens* de entrada e como o *batch size* e a escolha de hardware de GPU governam a lucratividade.

## Conceitos e Terminologia Fundamentais

Cada termo financeiro, de hardware e matemático usado neste documento é definido abaixo em ordem de dependência:

### A. Métricas Financeiras e de Utilização (*FinOps*)
* ***FinOps* e *Unit Economics* (`$/1M tokens`):** Operações Financeiras na Nuvem (*Cloud Financial Operations*) — a prática de medir e otimizar o custo exato em dólares para produzir 1.000.000 de *tokens* de entrada ou saída.
* **$C_{\text{gpu}}$ e $C_{\text{sec}}$ (Custo da GPU e Depreciação de *CapEx*):** $C_{\text{gpu}}$ é o custo horário totalmente carregado por GPU (`$/hr`), seja alugada de uma nuvem ou calculada amortizando o custo de compra de hardware (**depreciação de *CapEx***), energia, refrigeração e rede ao longo de uma vida útil de 3 anos. $C_{\text{sec}} = C_{\text{gpu}} / 3600$ é o custo por segundo.
* **$U_{\text{avg}}$ (Ocupação Média da Frota / Fator de Carga Diurno):** A fração (0 a 1) das horas de GPU alugadas efetivamente gasta servindo requisições de usuários em vez de ficar ociosa durante vales noturnos (**vales diurnos**), *warmups* de *cold start* ou folgas de segurança.

### B. Arquitetura de Modelos, Precisões e Física do Silício
* **Parâmetros ($P_{\text{active}}$ vs. $P_{\text{total}}$) e *Sparse MoE*:** Os pesos aprendidos de um modelo. Em um modelo **denso**, todos os parâmetros executam para cada *token* ($P_{\text{active}} = P_{\text{total}}$). Em um modelo ***Sparse Mixture-of-Experts* (*MoE*)**, apenas um subconjunto de pesos "especialistas" executa por *token* ($P_{\text{active}} \ll P_{\text{total}}$), embora todos os $P_{\text{total}}$ pesos ainda precisem caber na *VRAM*.
* **Precisão e Bytes por Parâmetro ($b_w$):** Formatos numéricos que trocam precisão por velocidade e economia de memória: ***FP16*/*BF16*** ($b_w = 2\text{ bytes}$), ***FP8*/*INT8*** ($b_w = 1\text{ byte}$) e ***FP4*/*INT4*/*NVFP4*** ($b_w = 0,5\text{ bytes}$). ***Sparsity*** (esparsidade estruturada 2:4) pula pesos zero para dobrar os *TFLOPS* teóricos.
* **Dimensões de *Transformer* ($L, d_{\text{model}}, n_q, n_{\text{kv}}, d_h$):** $L$ é o número de camadas; $d_{\text{model}}$ é a largura do vetor oculto; $n_q$ e $n_{\text{kv}}$ são o número de cabeças de atenção de *query* e *Key*/*Value* (***GQA***, *Grouped-Query Attention*, usa $n_{\text{kv}} < n_q$ para encolher o *KV Cache*); $d_h$ é a largura por cabeça.
* **$\Phi_{\text{peak}}$ (Computação de Pico) e $\beta_{\text{HBM}}$ (Largura de Banda de Memória de Pico):** $\Phi_{\text{peak}}$ é a velocidade matemática máxima dos *Tensor Cores* de uma GPU (*TFLOPS* = trilhões de Operações de Ponto Flutuante por segundo). $\beta_{\text{HBM}}$ é quão rápido os dados se movem da *High Bandwidth Memory* (*HBM*) para os núcleos computacionais (TB/s).
* **Intensidade Aritmética e *Ridge Point*:** **Intensidade aritmética** é a razão de operações matemáticas realizadas por byte de memória lido (`FLOPs/byte`). O ***ridge point*** ($\Phi_{\text{peak}} / \beta_{\text{HBM}}$, aproximadamente 300–600 FLOPs/byte em *FP8* em GPUs modernas) é o limiar onde uma carga de trabalho transiciona de ***memory-bandwidth-bound*** (limitada por $\beta_{\text{HBM}}$) para ***compute-bound*** (limitada por $\Phi_{\text{peak}}$).
* ***MFU* ($\eta_{\text{MFU}}$) e *MBU* ($\eta_{\text{MBU}}$):** *Model FLOPs Utilization* é a fração de $\Phi_{\text{peak}}$ efetivamente alcançada; *Model Bandwidth Utilization* é a fração de $\beta_{\text{HBM}}$ efetivamente alcançada.

### C. Fases de Inferência, *Batching* e Escalonamento Multi-GPU
* ***Prefill* vs. *Decode*:** ***Prefill*** processa todos os *tokens* do *prompt* de entrada em paralelo usando grandes multiplicações matriz-matriz (***GEMMs***) e **atenção causal** (matrizes $QK^T$ e $PV$ com ***causal masking*** para que *tokens* atendam apenas a *tokens* anteriores, acelerado por ***FlashAttention-3***). ***Decode*** gera *tokens* de saída um passo por vez, lendo todos os pesos do modelo e o ***KV Cache*** ($K_{\text{seq}}(S)$ bytes por sequência de comprimento $S$) da *HBM* a cada passo.
* ***Serving Colocated* vs. Desagregado e *Chunked Prefill*:** *Engines* ***colocated*** executam *prefill* e *decode* na mesma GPU; ***chunked prefill*** divide *prompts* longos em pedaços menores intercalados com passos de *decode* para limitar interferência de latência. O *serving* **desagregado** separa *prefill* e *decode* em *pools* dedicados de GPUs.
* ***Continuous Batching*, $B_{\max}$ e Residência de *KV* ("Aluguel de *VRAM*"):** *Continuous batching* agrupa $B$ requisições ativas de *decode* para que a leitura cara dos pesos do modelo seja compartilhada entre $B$ usuários em um único passo. Como cada *stream* ativo trava seu *KV Cache* na *HBM* por segundos (**residência de *KV***), a *VRAM* total limita o *batch size* máximo $B_{\max}$.
* ***Tensor Parallelism* ($N_{\text{TP}}$) e `AllReduce` ($t_{\text{comm}}$):** Dividir um modelo entre $N_{\text{TP}}$ GPUs. Após cada camada, as GPUs precisam sincronizar somas parciais via uma operação coletiva **`AllReduce`** (levando microssegundos sobre ***NVLink***, ou milissegundos sobre ***PCIe***).

### D. *SLAs* de Latência e *SKUs* de GPU de Datacenter
* ***TTFT*, *ITL*, *P99*, *SLA* e Fronteira de *Pareto*:** *TTFT* é *Time to First Token*; *ITL* é *Inter-Token Latency* ($t_{\text{step}}$ entre *tokens* de saída); *P99* é a latência no 99º percentil; *SLA* é o contrato de confiabilidade. A **fronteira de *Pareto*** é o conjunto de configurações ótimas em que você não consegue reduzir mais o custo unitário sem piorar o *ITL*.
* **Adaptadores *LoRA*:** Remendos leves de pesos ajustados por *fine-tuning* servidos sobre um modelo base compartilhado.
* ***SKUs* de GPU:**
  * **NVIDIA L40S:** 48 GB de memória ***GDDR6*** mais lenta (0,864 TB/s), apenas *PCIe* Gen4 (sem *NVLink*).
  * **NVIDIA H100 SXM:** 80 GB *HBM3* (3,35 TB/s), 900 GB/s *NVLink 4*.
  * **NVIDIA H200 SXM:** 141 GB *HBM3e* (4,80 TB/s), 900 GB/s *NVLink 4*.
  * **NVIDIA B200 SXM:** 192 GB *HBM3e* (8,00 TB/s), 1.800 GB/s *NVLink 5*, suporte nativo a ***NVFP4***.

---

## 1. Derivação Matemática a Partir dos Primeiros Princípios do Custo por 1M de *Tokens*

Toda plataforma de *serving* de *LLMs* converte **GPU-segundos alugados ($C_{\text{gpu}} / 3600$)** em ***tokens* entregues**. Como a inferência de *LLMs* consiste em duas fases fisicamente ortogonais — ***Prefill* limitado por computação** (processamento de *tokens* de entrada) e ***Decode* limitado por largura de banda de memória** (geração de *tokens* de saída) — um único custo combinado por *token* esconde vazamentos massivos de margem. Modelos rigorosos de *FinOps* derivam custos unitários de entrada e saída separadamente a partir da física do silício.

### 1.1 Variáveis Fundamentais e Parâmetros de Hardware

Sejam:
* $C_{\text{gpu}}$: Preço horário totalmente carregado por GPU (\$/h), incluindo aluguel da instância (ou depreciação de *CapEx* + energia/refrigeração/rede amortizados em uma vida útil de 3 anos) dividido por GPUs por nó.
* $C_{\text{sec}} = \frac{C_{\text{gpu}}}{3600}$: Custo da GPU por segundo (\$/s).
* $\Phi_{\text{peak}}$: *Throughput* computacional denso de pico dos *Tensor Cores* (FLOP/s) na precisão de *serving* (ex.: *FP8* ou *FP16*).
* $\beta_{\text{HBM}}$: Largura de banda de pico da memória *HBM* (bytes/s).
* $P_{\text{active}}$: Parâmetros ativos executados por *token* (para modelos densos, $P_{\text{active}} = P_{\text{total}}$; para *MoE* esparso, $P_{\text{active}} \ll P_{\text{total}}$, embora a **capacidade de *VRAM*** ainda dependa de $P_{\text{total}}$).
* $b_w$: Bytes por parâmetro (ex.: $2\text{ B}$ para *BF16*/*FP16*, $1\text{ B}$ para *FP8*/*INT8*, $0,5\text{ B}$ para *FP4*/*INT4*).
* $U_{\text{avg}} \in (0, 1]$: **Ocupação Média da Frota / Fator de Carga Diurno** — a fração das horas de GPU alugadas efetivamente gasta executando cargas de clientes em vez de ficar ociosa em vales diurnos, *warmups* de *cold start* ou *buffers* de folga.

### 1.2 Fase 1: Custo por 1M de *Tokens* de Entrada (*Prefill* Limitado por Computação)

Durante o *prefill* de um *prompt* de comprimento $S_{\text{in}}$ *tokens*, todos os $S_{\text{in}}$ *tokens* executam em paralelo via grandes multiplicações matriz-matriz (`GEMM`). Ignorando a atenção em contextos curtos/médios ($S_{\text{in}} \le 8\text{K}$), cada *token* executa $\approx 2 P_{\text{active}}$ *FLOPs* de projeções lineares; em contextos longos, a atenção causal adiciona $4 L d_{\text{model}} S_{\text{in}}$ *FLOPs* ao longo de $L$ camadas (na verdade $2 L n_q d_{\text{head}} S_{\text{in}}$ para $QK^T$ e $2 L n_q d_{\text{head}} S_{\text{in}}$ para $PV$, amortizados por $1/2$ devido ao *causal masking* $\implies 2 L d_{\text{model}} S_{\text{in}}$):

$$F_{\text{tok}}(S_{\text{in}}) \approx 2 P_{\text{active}} + 2 L d_{\text{model}} S_{\text{in}}$$

Dada a ***Model FLOPs Utilization* (*MFU*)** empírica $\eta_{\text{MFU}} \in (0, 1)$ (tipicamente $0,35\text{–}0,60$ em *FlashAttention-3* + *GEMMs FP8*), o *throughput* sustentado de *prefill* por GPU (ou por grupo *TP* de $N_{\text{TP}}$ GPUs) é:

$$T_{\text{prefill}} = \frac{N_{\text{TP}} \cdot \Phi_{\text{peak}} \cdot \eta_{\text{MFU}}}{F_{\text{tok}}(S_{\text{in}})} \quad [\text{tokens/s}]$$

Contabilizando a ocupação média da frota $U_{\text{avg}}$, o **custo exato por 1.000.000 de *tokens* de entrada** é:

$$\text{Cost}_{1\text{M, input}} = \frac{10^6 \cdot (N_{\text{TP}} \cdot C_{\text{gpu}})}{3600 \cdot T_{\text{prefill}} \cdot U_{\text{avg}}} = \frac{10^6 \cdot C_{\text{gpu}} \cdot F_{\text{tok}}(S_{\text{in}})}{3600 \cdot \Phi_{\text{peak}} \cdot \eta_{\text{MFU}} \cdot U_{\text{avg}}}$$

*(Observação: Note que se $N_{\text{TP}}$ escala linearmente com eficiência perfeita, $N_{\text{TP}}$ se cancela no custo bruto de computação — embora o overhead de `AllReduce` de Tensor Parallel degrade $\eta_{\text{MFU}}$ levemente à medida que $N_{\text{TP}}$ aumenta).*

### 1.3 Fase 2: Custo por 1M de *Tokens* de Saída (*Decode* Limitado por Largura de Banda)

Durante o *decode* autoregressivo com *batch size* ativo $B$ e comprimento médio de contexto $S = S_{\text{in}} + \frac{S_{\text{out}}}{2}$, cada passo *forward* gera **$B$ *tokens*** enquanto lê:
1. Pesos ativos do modelo: $W_{\text{bytes}} = P_{\text{active}} \cdot b_w$ (para *MoE*, se $B$ for grande, múltiplos especialistas são ativados de modo que os bytes efetivos de pesos lidos por passo se aproximam de $\min(P_{\text{total}}, B \cdot P_{\text{active\_routed}}) \cdot b_w$).
2. *KV Cache* para todas as $B$ sequências ao longo de $L$ camadas com contagem de cabeças *GQA* $n_{\text{kv}}$ e dimensão de cabeça $d_h$:
   $$K_{\text{seq}}(S) = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot b_{\text{kv}} \cdot S \quad [\text{bytes/sequência}]$$

Dada a ***Model Bandwidth Utilization* (*MBU*)** empírica $\eta_{\text{MBU}} \in (0, 1)$ (tipicamente $0,65\text{–}0,85$ para *kernels* *CUDA*/*Triton* coalescidos) e largura de banda agregada da *HBM* $N_{\text{TP}} \cdot \beta_{\text{HBM}}$ (ignorando a pequena latência de `AllReduce` de *TP* $t_{\text{comm}}$ por simplicidade, ou adicionando $+ t_{\text{comm}}$ explicitamente):

$$t_{\text{step}}(B, S) = \frac{W_{\text{bytes}} + B \cdot K_{\text{seq}}(S)}{N_{\text{TP}} \cdot \beta_{\text{HBM}} \cdot \eta_{\text{MBU}}} + t_{\text{comm}}(N_{\text{TP}})$$

*(Limitado inferiormente pelo piso computacional $\frac{2 B P_{\text{active}}}{N_{\text{TP}} \cdot \Phi_{\text{peak}} \cdot \eta_{\text{MFU}}}$ uma vez que $B$ excede o ridge point de intensidade aritmética do hardware).*

O *throughput* agregado de *decode* é $T_{\text{decode}}(B, S) = \frac{B}{t_{\text{step}}(B, S)}$ *tokens*/s, gerando o **custo exato por 1.000.000 de *tokens* de saída**:

$$\text{Cost}_{1\text{M, output}}(B, S) = \frac{10^6 \cdot (N_{\text{TP}} \cdot C_{\text{gpu}})}{3600 \cdot T_{\text{decode}}(B, S) \cdot U_{\text{avg}}} = \frac{10^6 \cdot C_{\text{gpu}} \cdot \left(W_{\text{bytes}} + B \cdot K_{\text{seq}}(S)\right)}{3600 \cdot B \cdot \beta_{\text{HBM}} \cdot \eta_{\text{MBU}} \cdot U_{\text{avg}}}$$

*(quando $t_{\text{comm}} \approx 0$ em GPU única ou NVLink rápido).*

### 1.4 Exemplo Completo Resolvido: Llama-3.1-70B *FP8* em 1× H100 SXM vs. 1× H200 SXM

Vamos inserir números reais de silício para o **Llama-3.1-70B** ($P = 70,6\text{B}$, $L = 80$, $n_{\text{kv}} = 8$ *GQA*, $d_h = 128$, pesos *FP8* $W_{\text{bytes}} = 70,6\text{ GB}$, *KV Cache FP8* $b_{\text{kv}} = 1\text{ B} \implies K_{\text{seq}}(4096) = 2 \cdot 80 \cdot 8 \cdot 128 \cdot 1 \cdot 4096 = 671\text{ MB}$ por sequência de 4K *tokens*):

Suponha que executamos em **1× NVIDIA H200 SXM** (141 GB *HBM3e*, $\beta_{\text{HBM}} = 4,8\text{ TB/s}$, $\Phi_{\text{peak}} = 1.979\text{ TFLOPS FP8}$, $C_{\text{gpu}} = \$3,50/\text{h}$, $U_{\text{avg}} = 0,65$, $\eta_{\text{MFU}} = 0,48$, $\eta_{\text{MBU}} = 0,75$):

1. **Custo de Entrada ($S_{\text{in}} = 4.096$):**
   * $F_{\text{tok}} = 2(70,6 \times 10^9) + 2(80)(8192)(4096) = 141,2\text{ GFLOP} + 5,37\text{ GFLOP} = 146,6\text{ GFLOP/tok}$.
   * $T_{\text{prefill}} = \frac{1.979.000 \times 0,48}{146,6} = 6.480\text{ tokens/s}$.
   * **$\text{Cost}_{1\text{M, input}}$:**
     $$\frac{10^6 \times \$3.50}{3600 \times 6,480 \times 0.65} = \mathbf{\$0.231\text{ por 1M de tokens de entrada}}$$

2. **Custo de Saída em $B = 32$, $S = 4.096$:**
   * Pegada do *KV Cache* para $B=32$: $32 \times 0,671\text{ GB} = 21,47\text{ GB}$ (*VRAM* total usada = $70,6 + 21,5 + 3\text{ GB de overhead} \approx 95\text{ GB} < 141\text{ GB}$ — cabe confortavelmente em 1× H200!).
   * Tempo de passo:
     $$t_{\text{step}} = \frac{70.6\text{ GB} + 21.47\text{ GB}}{4.8\text{ TB/s} \times 0.75} = \frac{92.07\text{ GB}}{3,600\text{ GB/s}} = 25.58\text{ ms} \quad (\sim 39\text{ tok/s por usuário})$$
   * *Throughput* agregado de *decode*: $T_{\text{decode}} = \frac{32}{0,02558} = 1.251\text{ tokens/s}$.
   * **$\text{Cost}_{1\text{M, output}}$:**
     $$\frac{10^6 \times \$3.50}{3600 \times 1,251 \times 0.65} = \mathbf{\$1.196\text{ por 1M de tokens de saída}}$$

Neste cálculo concreto de nó único, **1M de *tokens* de saída custa $5,18\times$ mais do que 1M de *tokens* de entrada** (\$1,196 vs. \$0,231) — correspondendo quase identicamente às razões comerciais de precificação de APIs!

---

## 2. Por que *Tokens* de Saída Custam 3×–10× Mais do que *Tokens* de Entrada

O multiplicador de preço de 3×–10× nos *tokens* de completação (*completion*) não é *marketing* arbitrário; ele reflete três restrições físicas cumulativas de hardware. Em termos de PyTorch, processar um *prompt* de entrada de 4.000 *tokens* é uma única multiplicação de matrizes paralela `[4000, d_model] @ [d_model, d_ffn]`, enquanto gerar 1.000 *tokens* de saída exige executar 1.000 passos sequenciais `[B, d_model] @ [d_model, d_ffn]` — relendo toda a matriz de pesos de vários gigabytes da *HBM* a cada único passo enquanto mantém o *KV Cache* crescente travado na *VRAM*:

1. **Lacuna de *Throughput* Computação vs. Largura de Banda de Memória (4×–15×):**
   Em GPUs modernas de datacenter (H100/H200/B200), o ***ridge point*** ($\Phi_{\text{peak}} / \beta_{\text{HBM}}$) é de aproximadamente **300–600 FLOPs/byte** em *FP8*. O *prefill* opera acima do *ridge point* (paralelizando através de milhares de *tokens* do *prompt* simultaneamente), alcançando **6.000+ tok/s** em 70B. O *decode* opera bem abaixo do *ridge point* em *batch sizes* interativos práticos ($B = 16\text{–}64$, intensidade aritmética $\approx 32\text{–}128$ FLOPs/byte), entregando **400–1.500 tok/s**. Como o custo é inversamente proporcional aos *tokens*/s entregues, o *decode* custa diretamente 4×–15× mais tempo de GPU por *token*.

2. **Residência de *KV Cache* e Custo de Oportunidade de *VRAM* ("Aluguel de *VRAM*"):**
   Um *token* de entrada termina o *prefill* em ~100–300 ms. Em contraste, uma sequência de saída gerando $N_{\text{out}} = 1.000$ *tokens* a 40 tok/s mantém suas páginas de *KV Cache* **travadas na *HBM* escassa por 25 segundos inteiros**. Como a capacidade total da *HBM* limita o *batch size* máximo $B_{\max}$:
   $$\text{Cost}_{\text{residency}} \propto \text{GB}_{\text{KV}} \times \text{seconds}_{\text{occupied}}$$
   Todo *stream* de *decode* de longa duração expulsa outros *tenants* concorrentes que poderiam compartilhar a leitura dos $70\text{ GB}$ de pesos — reduzindo o $B$ atingível e empurrando o custo unitário de saída para cima!

3. **Penalidade de Latência de Cauda e Interferência *Colocated*:**
   Em *serving engines colocated* (sem desagregação *Prefill*/*Decode*), *batches* longos de *decode* encolhem a folga para *prefills* entrantes, forçando travamentos por *chunked-prefill* ou capacidade extra ociosa de réplicas ($U_{\text{avg}} \downarrow$) para preservar *SLOs* de *P99 TTFT* e *ITL*.

---

## 3. Curvas de Custo vs. *Batch Size* vs. Latência (A Fronteira de *Pareto*)

A inspeção da equação do custo de saída revela uma tensão fundamental:

$$\text{Cost}_{1\text{M, output}}(B) \propto \frac{W_{\text{bytes}}}{B} + K_{\text{seq}}(S) \qquad \text{enquanto} \qquad \text{ITL}(B) = t_{\text{step}}(B) \propto W_{\text{bytes}} + B \cdot K_{\text{seq}}(S)$$

* ***Batch* Baixo ($B = 1\text{–}4$):** *ITL* mínimo (~19–22 ms na H200 = ~45–52 tok/s por usuário), ***unit economics* horrendo** (\$7–\$25 por 1M de *tokens* de saída porque 1–4 usuários pagam pela leitura inteira dos 70,6 GB de pesos a cada passo).
* ***Batch* Interativo no Ponto Doce ($B = 16\text{–}64$):** O custo de leitura dos pesos cai por $16\times\text{–}64\times$ enquanto o *overhead* de leitura de *KV* ($B \cdot 0,67\text{ GB}$) adiciona apenas ~20–40% ao tempo do passo. O *ITL* sobe modestamente de 20 ms para ~26–35 ms (ainda mais rápido que a velocidade de leitura humana!), enquanto o custo despenca em **>85%**.
* ***Batch* de Alto *Throughput* ($B = 128\text{–}256+$):** A leitura dos pesos agora está totalmente amortizada, leituras de *KV* dominam o tráfego da *HBM* (e a computação de atenção torna-se significativa), empurrando o *ITL* acima de **60–150+ ms** (<15 tok/s por usuário) e arriscando *OOM* de *KV* a menos que o comprimento de contexto $S$ seja curto. O custo unitário se achata assintoticamente (retornos decrescentes).

Isso cria **regimes operacionais de *Pareto*** distintos:
* ***SLA* Interativo / Agente de Voz ($\text{ITL} \le 25\text{ ms}$):** Limita $B \le 24$, cobrando precificação *premium*.
* **Assistente Padrão de *Chat* / Código ($\text{ITL} \le 45\text{ ms}$):** Mira $B \approx 32\text{–}64$ via *continuous batching*.
* **API de *Batch Offline* / Dados Sintéticos ($\text{ITL} \le 250\text{ ms}$):** Empurra $B \to 256+$ (frequentemente com 50% de desconto na API *batch*).

---

## 4. Economia na Seleção de *SKU* de Hardware (H100 vs. H200 vs. B200 vs. L40S)

Escolher a GPU horária mais barata (`$/hr`) quase nunca resulta no menor **custo por 1M de *tokens* (`$/1M`)**. A seleção de *SKU* deve casar a pegada do modelo ($W_{\text{bytes}}$), a concorrência de *KV* exigida ($B_{\max}$) e o gargalo da fase (*FLOPs* vs. largura de banda *HBM*).

| *SKU* de GPU | *VRAM* e Tipo de Memória | Largura de Banda de Memória ($\beta$) | Computação Densa *FP8* de Pico | *NVLink* / Interconexão | Preço Típico em Nuvem ($C_{\text{gpu}}$) | Nicho Ótimo de Inferência de *LLM* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **NVIDIA L40S** | 48 GB GDDR6 | **0,864 TB/s** | 733 TFLOPS (*FP8* c/ esparsidade: 1.466) | Apenas *PCIe* Gen4 (**sem *NVLink***) | **~\$1,00 – \$1,80 / h** | Modelos pequenos (7B–14B *FP8*), *multi-tenancy* de *LoRA*, *embeddings*, *prefill*/*batch* de baixa concorrência. Terrível para *decode* 70B em *batch* alto (4× *TP* sobre *PCIe* + baixa *BW*). |
| **NVIDIA H100 SXM** | 80 GB HBM3 | **3,35 TB/s** | 1.979 TFLOPS | **900 GB/s NVLink 4** | **~\$2,50 – \$3,80 / h** | **Cavalo de batalha de *Prefill*** e *serving* de 8B–32B. Exige **TP=2** para 70B *FP8* em contexto/*batch* decentes (80 GB deixa apenas ~9 GB de *KV* em TP=1). |
| **NVIDIA H200 SXM** | **141 GB HBM3e** | **4,80 TB/s** (+43%) | 1.979 TFLOPS | **900 GB/s NVLink 4** | **~\$3,20 – \$4,50 / h** | **Campeã de *Decode* 70B–120B.** Elimina TP=2 para 70B *FP8* (deixa ~70 GB de *KV* em 1 GPU!) e entrega +43% de velocidade de *decode* por apenas ~20% mais \$/h -> **~30–40% menos \$/1M *tokens* de saída** vs. H100. |
| **NVIDIA B200 SXM** | **192 GB HBM3e** | **8,00 TB/s** (+139%) | **~4.500 TFLOPS FP8** (~9.000 TFLOPS FP4) | **1.800 GB/s NVLink 5** | **~\$5,50 – \$8,50 / h** | ***MoE* de Fronteira (400B–671B) e *Decode FP4*.** 2,4× largura de banda *HBM* + *NVFP4* nativo corta bytes de peso ($W_{\text{bytes}}$) pela metade, entregando ~2,5–4× mais *tokens*/s que H100 -> vence a H100 em \$/1M *tokens* em *batch* alto. |

### 4.1 Por que a L40S Perde em *Decode* 70B Apesar do Preço Horário Barato

Suponha que alguém tente economizar executando 70B *FP8* através de **2× L40S** ($2 \times \$1,40 = \$2,80/\text{h}$, 96 GB de *VRAM* total, 1,73 TB/s GDDR6 agregado, sem *NVLink*) vs. **1× H200** (\$3,50/h, 141 GB HBM3e, 4,8 TB/s):
* **2× L40S** tem **2,77× menos largura de banda de memória**, deixa apenas ~25 GB de *KV Cache* total (vs. 70 GB na H200), *e* paga penalidades de sincronização `AllReduce` via *PCIe* (~15–25 µs por camada × 160 `AllReduce`s = 2,4–4,0 ms desperdiçados a cada único *token*!).
* Resultado: 1× H200 gera **~3× mais *tokens* de saída/s** do que 2× L40S por apenas 25% mais custo horário — significando que a **H200 é >2× mais barata por 1M de *tokens***!

Por outro lado, para um modelo **Llama-3-8B *FP8*** (8 GB de pesos, baixa pegada de *KV*), 1× L40S a \$1,40/h atinge ~45% da computação da H100 por ~40% do preço e pode hospedar 40 GB de *KV Cache*/adaptadores *LoRA* — tornando a L40S altamente competitiva para modelos pequenos e *embeddings*.

---

## 5. Diagramas do Modelo de *Unit Economics* e Amortização por *Batch*

### 5.1 Modelo de Decomposição de Custo de *Unit Economics*

```mermaid
flowchart TD
    GPU["Custo Horário da GPU (C_gpu / 3600)"] --> OCC["Dividir pela Ocupação da Frota (U_avg: 0.40 - 0.75)"]
    OCC --> EFF["$/GPU-seg Efetivo"]

    EFF --> PRE["Caminho de Custo Prefill (Compute-Bound)"]
    EFF --> DEC["Caminho de Custo Decode (HBM-Bandwidth + KV-Residency)"]

    PRE --> P_MATH["T_prefill = (Peak_FLOPS * MFU) / (2 * P_active + Attn_FLOPS)"]
    P_MATH --> IN_COST["$/1M Tokens de Entrada (~$0.15 - $0.30 para 70B FP8)"]

    DEC --> D_MATH["t_step = (Weight_Bytes + B * KV_seq) / (HBM_BW * MBU)"]
    D_MATH --> KV_CAP["Teto de VRAM limita Batch Máximo B_max"]
    KV_CAP --> D_TPUT["T_decode = B / t_step"]
    D_TPUT --> OUT_COST["$/1M Tokens de Saída (~$0.80 - $2.50, 3x-10x Entrada)"]
```

### 5.2 Custo por 1M de *Tokens* de Saída vs. *Batch Size* (Llama-3.1-70B *FP8* em 1× H200, S=4096)

```mermaid
xychart-beta
    title "Custo de Saída ($ por 1M Tokens) vs. Batch Size Ativo (1x H200, S=4096, U_avg=0.65)"
    x-axis "Batch Size Ativo (B)" [1, 4, 8, 16, 32, 64, 96]
    y-axis "Custo ($ por 1M Tokens de Saída)" 0 --> 32
    bar [29.4, 7.6, 3.9, 2.1, 1.2, 0.75, 0.61]
    line [29.4, 7.6, 3.9, 2.1, 1.2, 0.75, 0.61]
```

*(O ITL correspondente por usuário ao longo desses batch sizes cresce de **19,8 ms** em $B=1$ para **21,1 ms** em $B=8$, **25,6 ms** em $B=32$, **31,5 ms** em $B=64$ e **37,5 ms** em $B=96$, ilustrando por que $B=32\text{–}64$ captura 95% da redução de custo mantendo o streaming rápido).*

### 5.3 Amortização de *Continuous Batching* entre *Tenants* Concorrentes

```mermaid
sequenceDiagram
    participant T1 as "Stream Tenant 1 (KV=0.67GB)"
    participant T2 as "Streams Tenant 2..31"
    participant T32 as "Stream Tenant 32 (KV=0.67GB)"
    participant Sched as "Escalonador Continuous Batch"
    participant HBM as "GPU HBM3e (4.8 TB/s)"
    participant TC as "Tensor Cores"

    Note over T1,T32: "32 Requisições Concorrentes de Decode Ativas no Pool KV"
    Sched->>HBM: "Passo Único de Decode: Carregar 70.6 GB de Pesos UMA VEZ + 21.5 GB KV"
    HBM-->>TC: "Stream de 92.1 GB em 25.6 ms (MBU=75%)"
    TC-->>Sched: "Produzir 32 Tokens de Saída Simultaneamente (1,251 tok/s)"

    par Entregar 1 Token por Tenant no Mesmo Passo
        Sched-->>T1: "Emitir token (ITL = 25.6ms, Custo de Pesos Dividido em 32)"
        Sched-->>T2: "Emitir tokens 2..31 (Custo de Pesos Dividido em 32)"
        Sched-->>T32: "Emitir token (ITL = 25.6ms, Custo de Pesos Dividido em 32)"
    end

    Note over Sched: "Se 1 Tenant segura Contexto 64K (10.7GB KV), B_max encolhe -> Tenants restantes pagam $/tok maior"
```

---

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: Orquestração *Spot* e Resiliência](./03-spot-orchestration-and-resilience.md) | **Tópico 04 de 05** | [Próximo: Governança *Multi-Tenant* →](./05-multi-tenant-governance.md)
