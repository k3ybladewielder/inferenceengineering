# 05 — Dimensionamento de *Cluster* e Razão *Prefill-to-Decode*

> **Navegação:** [Ant.: 04 — Engenharia de Sistemas *MoE* Distribuídos](./04-distributed-moe-systems-engineering.md) | [Índice do Estágio 9](./README.md)

Quando o processamento de *prompts* e a geração de *tokens* rodam em *pools* separados de GPUs, operadores de *cluster* precisam decidir quantas GPUs atribuir a cada *pool* conforme o tráfego muda. Este documento deriva as fórmulas exatas de dimensionamento, regras de enfileiramento e protocolos dinâmicos de rebalanceamento usados para adequar a capacidade do hardware a cargas de trabalho variáveis.

---

## Conceitos e Terminologia Principais

Cada métrica de carga de trabalho, fórmula de enfileiramento e termo de orquestração de *cluster* usado neste documento é definido abaixo em ordem de dependência:

### 1. *Pools* Desagregados e *SLOs* de Latência
* ***Prefill Pool* ($N_P$), *Decode Pool* ($N_D$) e Razão $N_P : N_D$:** Em um *cluster* desagregado, $N_P$ GPUs cuidam do processamento de *prompts* (***Prefill***) e $N_D$ GPUs cuidam da geração *token* a *token* (***Decode***).
* ***SLO*, *TTFT*, *ITL* e *P95*/*P99*:** Um ***Service Level Objective* (*SLO*)** é uma meta estrita de latência, usualmente aplicada no 95º ou 99º percentil (***P95*/*P99***). ***TTFT*** (*Time to First Token*) mede a latência do *prompt* até o primeiro *token*; ***ITL*** (*Inter-Token Latency*) mede o atraso entre *tokens* de saída consecutivos.
* **Latência Exposta de Transferência *KV* ($T_{\text{exposed\_kv}}$):** Qualquer tempo de rede não ocultado gasto transferindo o *KV Cache* do *Prefill* para o *Decode* que se soma diretamente ao *TTFT*.

### 2. Métricas de Carga de Trabalho e Capacidade de Hardware
* **Taxa de Chegada ($\lambda$), $L_{\text{in}}$, $L_{\text{out}}$ e Taxa de Acerto de *Prefix Cache* ($\rho$):** $\lambda$ são requisições entrantes por segundo. $L_{\text{in}}$ e $L_{\text{out}}$ são comprimentos de *tokens* de *prompt* e de saída (com médias $\bar{L}_{\text{in}}, \bar{L}_{\text{out}}$). $\rho \in [0, 1)$ é a fração de *tokens* de *prompt* já armazenados em um ***Prefix Cache*** quente, pulando a computação de *Prefill*.
* **Regimes de Carga de Trabalho (*Chat*, *RAG*, *Agentic Coding*):** *Chat* interativo tem *prompts* curtos e respostas longas; ***RAG* (*Retrieval-Augmented Generation*)** e *agentic coding* injetam documentos ou bases de código enormes nos *prompts* ($L_{\text{in}} \gg L_{\text{out}}$).
* ***Goodput* de *Prefill* e *Decode* ($R_P$, $R_D(B^*)$) e *Batch Size* Ótimo ($B^*$):** ***Goodput*** é o *throughput* sustentado de *tokens* por GPU enquanto cumpre os *SLOs*. $R_P$ são *tokens*/s/GPU de *prefill* dentro de $\text{SLO}_{\text{TTFT}}$. $R_D(B^*)$ são *tokens* de saída/s/GPU de *decode* no maior *batch size* $B^*$ cujo tempo de passo $T_{\text{step}}(B^*)$ ainda satisfaz $\text{SLO}_{\text{ITL}}$.
* ***HBM*, $\text{VRAM}_{\text{KV\_per\_GPU}}$, *PagedAttention*, *GQA* e *FP8*:** ***HBM*** é memória de GPU de alta velocidade. $\text{VRAM}_{\text{KV\_per\_GPU}}$ é a *HBM* restante para blocos *KV Cache* do ***PagedAttention*** após subtrair pesos do modelo, *workspace* de ativações e *overhead* de **contexto *CUDA***. ***GQA*** (*Grouped-Query Attention*) e ***FP8*** (*floats* de 1 byte) reduzem os bytes *KV* por *token*.
* **Múltiplos de Paralelismo ($TP_P, PP_P, TP_D, PP_D$):** Cada instância de *Prefill* ou *Decode* abrange $TP \cdot PP$ GPUs (*Tensor Parallelism* $\times$ *Pipeline Parallelism*), portanto $N_P$ e $N_D$ devem ser arredondados para cima para múltiplos dos tamanhos de suas instâncias.

### 3. Teoria das Filas e Concorrência de Memória
* **Folga de Utilização (*Headroom* $\eta_P, \eta_D$) e Chegadas Estocásticas:** Tráfego real chega aleatoriamente (**chegadas *Poisson*/em rajadas**). Rodar qualquer fila a 100% de utilização ($\eta = 1$) leva tempos de espera ao infinito, então *clusters* miram folga $\eta < 1$.
* **Lei de *Little*:** Uma lei fundamental de filas afirmando que requisições ativas concorrentes médias igualam a taxa de chegada multiplicada pelo tempo médio de residência: $N_{\text{conc}} = \lambda \cdot \bar{T}_{\text{decode}}$.
* **Aproximação de Filas M/G/1 de *Kingman* ($W_q, C_a^2, C_s^2$):** Estima o tempo médio de espera em fila $W_q$ a partir da utilização $\eta$, variância de chegada $C_a^2$ e variância de tempo de serviço $C_s^2 = \sigma^2 / \mu^2$ (coeficiente de variação ao quadrado). *Prefill* de alta variância ($C_s^2 \gg 1$) exige utilização menor ($\eta_P$) que o *Decode* suave com *Continuous-Batching* ($C_s^2 \ll 1$).

### 4. Troca Elástica de Papéis (*Role-Switching*) e Rebalanceamento
* ***Cold Start* vs. *Role-Switching Zero-Cold-Start*:** Carregar um modelo de 70B–671B do S3/NVMe para a *HBM* leva 30–180 s (***cold start***). Como *Prefill* e *Decode* armazenam exatamente os mesmos pesos de modelo, planejadores (***NVIDIA Dynamo Planner***, ***Splitwise***, ***SGLang Router***) podem trocar o papel de um nó em ~50–500 ms sem recarregar pesos.
* ***CUDA Graphs*, `max_num_batched_tokens` e *Chunked Prefill*:** ***CUDA Graphs*** capturam sequências fixas de *kernels* de GPU para *Decode* rápido; alternar para modo *Prefill* reconfigura o escalonador para permitir *batches* maiores de *tokens* (`max_num_batched_tokens`) e ***Chunked Prefill***.
* **Histerese (*Flapping*), `DRAINING`, `EOS`, *GPUDirect RDMA*, *NIXL* e *SSE*:** **Histerese** aguarda um desequilíbrio sustentado antes de trocar papéis para que o *cluster* não oscile (***flap***). Colocar um nó em **`DRAINING`** interrompe novas admissões até que requisições ativas atinjam **`EOS`** (*End of Sequence*) ou migrem via ***GPUDirect RDMA* / *NIXL*** sem derrubar o *stream* de *tokens* ***SSE*** (*Server-Sent Events*) do cliente.

---

## 1. Fundamentos Analíticos e Variáveis de Entrada

Desagregar um *cluster* de *serving* em *pools* separados de *Prefill* e *Decode* destrava escala independente — mas levanta imediatamente a questão central de planejamento de capacidade: **Dada uma carga de trabalho alvo e *SLOs* estritos, quantas GPUs de *Prefill* ($N_P$) e quantas GPUs de *Decode* ($N_D$) devem ser provisionadas, e qual é a razão ótima $N_P : N_D$?** Superprovisionar $N_P$ deixa *Tensor Cores* caros ociosos esperando *prompts* enquanto filas de *Decode* estouram a *VRAM* de *KV*; subprovisionar $N_P$ cria gargalos de fila que explodem o *TTFT*, e mudanças reais de *chat* para *RAG* ou *agentic coding* podem inverter a razão ótima $N_P : N_D$ em **quase duas ordens de grandeza**.

Para dimensionar rigorosamente um *cluster* desagregado, separe **parâmetros de demanda da carga de trabalho**, **capacidades de hardware empiricamente medidas em *benchmark*** e **restrições de *SLO***:

### A. Parâmetros da Carga de Trabalho
* $\lambda$: Taxa de chegada de pico alvo ($\text{requisições/s}$).
* $L_{\text{in}}, L_{\text{out}}$: Variáveis aleatórias para comprimento do *prompt* de entrada e comprimento da saída gerada (com médias $\bar{L}_{\text{in}}, \bar{L}_{\text{out}}$ e coeficientes de variação ao quadrado $C_{\text{in}}^2 = \sigma_{\text{in}}^2 / \bar{L}_{\text{in}}^2$).
* $\rho \in [0, 1)$: **Taxa efetiva de acerto de *prefix cache*** (fração dos *tokens* de entrada cujos estados *KV* já estão quentes em *cache* e contornam a computação de *Prefill*).
  * Comprimento efetivo de *prefill* não cacheado: $\bar{L}_{\text{eff}} = (1 - \rho)\,\bar{L}_{\text{in}}$.

### B. Capacidades de Hardware Medidas Empiricamente em *Benchmark* (Sob *SLOs*)
* $R_P$: ***Goodput* sustentado de *Prefill*** por GPU de *Prefill* ($\text{tokens de prefill/s/GPU}$) medido no paralelismo de *Prefill* configurado $(TP_P, PP_P)$ de modo que um *prompt* mediano/*P95* conclua dentro do orçamento computacional de $\text{SLO}_{\text{TTFT}}$ (após subtrair a latência exposta de transferência *KV* $T_{\text{exposed\_kv}}$).
* $R_D(B^*)$: ***Goodput* sustentado de *Decode*** por GPU de *Decode* ($\text{tokens de saída/s/GPU}$) no **maior *batch size* $B^*$ cujo tempo de passo satisfaz $\text{SLO}_{\text{ITL}}$**:
  $$T_{\text{step}}(B^*) \le \text{SLO}_{\text{ITL}} \implies R_D(B^*) = \frac{B^*}{T_{\text{step}}(B^*)}$$
  *Restrição Física Crítica:* Conforme o *batch size* $B$ aumenta, o *ITL* por requisição sobe devagar no início (leituras de pesos amortizadas entre $B$), e depois sobe linearmente uma vez que leituras de *KV cache* dominam a largura de banda da *HBM*. $B^*$ é o joelho/fronteira onde $T_{\text{step}}(B^*)$ atinge $\text{SLO}_{\text{ITL}}$ (ex.: 25–30 ms).
* $\text{VRAM}_{\text{KV\_per\_GPU}}$: *HBM* utilizável por GPU de *Decode* dedicada a blocos *KV* do *PagedAttention* (*HBM* total menos pesos do modelo, *workspace* de ativações e *overhead* de contexto *CUDA*).

### C. Folga Alvo de Utilização ($\eta_P, \eta_D$)
Em chegadas estocásticas (tráfego *Poisson*/em rajadas), operar qualquer sistema de filas a $\eta = 100\%$ de utilização leva o tempo de espera em fila $W_q \to \infty$. Portanto, provisione fatores de folga (*headroom*) $\eta_P, \eta_D \in (0, 1)$.

---

## 2. Derivando a Razão *Prefill-to-Decode* ($N_P : N_D$)

### Passo 1: Conservação de *Tokens* em Estado Estacionário

Toda requisição entrante gera dois fluxos distintos de *tokens* que devem ser drenados a uma taxa $\ge \lambda$:

$$\text{Taxa de Demanda de Prefill:} \quad \Lambda_P = \lambda \cdot (1 - \rho) \cdot \bar{L}_{\text{in}} \quad [\text{tokens/s}]$$

$$\text{Taxa de Demanda de Decode:} \quad \Lambda_D = \lambda \cdot \bar{L}_{\text{out}} \quad [\text{tokens/s}]$$

### Passo 2: Limite de Computação / Largura de Banda em $N_P$ e $N_D$

Para sustentar $\Lambda_P$ e $\Lambda_D$ dentro das metas de utilização $\eta_P$ e $\eta_D$:

$$N_P = \left\lceil \frac{\lambda \cdot (1 - \rho) \cdot \bar{L}_{\text{in}}}{\eta_P \cdot R_P} \right\rceil$$

$$N_D^{\text{bw}} = \left\lceil \frac{\lambda \cdot \bar{L}_{\text{out}}}{\eta_D \cdot R_D(B^*)} \right\rceil$$

*(Nota: $N_P$ e $N_D$ devem subsequentemente ser arredondados para cima para múltiplos inteiros de seus respectivos graus de paralelismo de instância $TP_P \cdot PP_P$ e $TP_D \cdot PP_D$.)*

### Passo 3: Limite de Capacidade de Memória *KV* do *Decode* ($N_D^{\text{mem}}$)

GPUs de *Decode* são frequentemente **limitadas por capacidade *HBM*** antes de serem limitadas por largura de banda *HBM* — especialmente em cargas de trabalho de contexto longo ($L_{\text{in}} = 32\text{k}$) onde cada sequência de *decode* ativa mantém um *KV cache* de múltiplos gigabytes por segundos!

Pela **Lei de *Little***, o número médio de requisições ativas concorrentes residindo no *Decode Pool* equivale à taxa de chegada multiplicada por quanto tempo cada requisição permanece em *Decode* ($\bar{T}_{\text{decode}}$):

$$N_{\text{conc}} = \lambda \cdot \bar{T}_{\text{decode}} = \lambda \cdot \left(\bar{L}_{\text{out}} \cdot \text{ITL}_{\text{avg}}\right)$$

Por exemplo, se $\lambda = 20\text{ req/s}$ e cada requisição gera $\bar{L}_{\text{out}} = 800$ *tokens* a $\text{ITL}_{\text{avg}} = 25\text{ ms}$, cada requisição ocupa *HBM* de *Decode* por $20\text{ s}$, significando que $N_{\text{conc}} = 20 \times 20 = 400$ *KV caches* ativos precisam residir na *HBM* simultaneamente. Durante seu tempo de vida em *Decode*, uma requisição média ocupa memória *KV* para todos os *tokens* do *prompt* mais metade dos seus *tokens* gerados ($\bar{L}_{\text{in}} + \frac{1}{2}\bar{L}_{\text{out}}$), mais qualquer fator de *buffer* de retenção de *prefix cache* $\gamma_{\text{cache}} \ge 1$ (ex.: $\gamma_{\text{cache}} = 1.25$ para reter prefixos quentes):

$$N_D^{\text{mem}} = \left\lceil \frac{\gamma_{\text{cache}} \cdot \lambda \cdot \bar{L}_{\text{out}} \cdot \text{ITL}_{\text{avg}} \cdot \left(\bar{L}_{\text{in}} + \frac{1}{2}\bar{L}_{\text{out}}\right) \cdot \text{KV}_{\text{bytes/tok}}}{\text{VRAM}_{\text{KV\_per\_GPU}}} \right\rceil$$

Portanto, a contagem real necessária de GPUs de *Decode* é o máximo entre o limite de largura de banda e o limite de capacidade de memória:

$$N_D = \max\!\Big(N_D^{\text{bw}},\; N_D^{\text{mem}}\Big)$$

### Passo 4: A Razão Ótima *Prefill-to-Decode*

Quando o *Decode* é *bandwidth-bound* ($N_D = N_D^{\text{bw}}$), $\lambda$ cancela de forma limpa, revelando a **Equação Fundamental da Razão *P/D***:

$$\frac{N_P}{N_D} = \underbrace{\frac{(1 - \rho) \cdot \bar{L}_{\text{in}}}{\bar{L}_{\text{out}}}}_{\text{Razão da Carga de Trabalho}} \times \underbrace{\frac{\eta_D \cdot R_D(B^*)}{\eta_P \cdot R_P}}_{\text{Razão de Eficiência de Hardware}}$$

E quando o *Decode* é *memory-capacity-bound* ($N_D = N_D^{\text{mem}}$), $\lambda$ também cancela, mostrando que a retenção de *KV* em contexto longo empurra $N_D$ para cima e puxa $N_P / N_D$ de volta para baixo!

### Passo 5: Correção de Enfileiramento e Latência de Cauda ($\eta_P$ vs. $\eta_D$)

Por que não podemos simplesmente definir $\eta_P = \eta_D = 0.95$? Pela **Aproximação de Filas M/G/1 de *Kingman***, o tempo esperado de espera em fila $W_q$ escala como:

$$W_q \approx \left(\frac{\eta}{1 - \eta}\right) \cdot \left(\frac{C_a^2 + C_s^2}{2}\right) \cdot \bar{S}_{\text{service}}$$

Observe duas armadilhas multiplicativas nessa equação: primeiro, $\frac{\eta}{1 - \eta}$ explode hiperbolicamente conforme a utilização $\eta \to 1$ (mover de $\eta = 0.70$ para $\eta = 0.95$ multiplica a espera na fila por **8.1x**); segundo, $C_a^2 + C_s^2$ amplifica o tempo de espera sempre que o tráfego chega em rajadas ($C_a^2$) ou requisições têm tempos de execução extremamente diferentes ($C_s^2$):

* **O *Prefill* tem variância extrema no tempo de serviço ($C_s^2 \gg 1$):** *Prompts* variam de 100 *tokens* (~8 ms) a 64.000 *tokens* (~5.000 ms). Um único *prompt* de 64k age como um caminhão lento bloqueando uma estrada de pista única, travando *prompts* pequenos atrás dele por segundos a menos que $\eta_P$ seja mantido conservador (**$\eta_P \approx 0.60\text{–}0.75$**) ou *prompts* longos sejam roteados para uma faixa dedicada de *prefill* de contexto longo.
* **O *Decode* tem baixa variância por passo ($C_s^2 \ll 1$):** O *Continuous Batching* suaviza passos de iteração para ~20–30 ms cada, permitindo utilização sustentável mais alta (**$\eta_D \approx 0.80\text{–}0.85$**) sem estourar o *P99 ITL*.

---

## 3. Comparações de Regimes de Carga: Como o Tráfego Inverte a Razão *P/D*

Vamos aplicar as equações derivadas a um *benchmark* concreto de produção: **Llama-3.1-70B (*FP8*)** rodando em um ponto de referência homogêneo ou pareado **H100-SXM (80 GB)** / **H200 (141 GB)**:
* Pesos do modelo (*FP8*): ~70 GB totais $\implies$ em $TP=4$ na H100 (320 GB *HBM* total), ~17.5 GB/GPU de pesos + ~5 GB *workspace* $\implies \text{VRAM}_{\text{KV\_per\_GPU}} \approx 57.5\text{ GB/GPU}$.
* Tamanho do *KV Cache* (*GQA* $n_{\text{kv}}=8$, *FP8 KV*): $160\text{ KB/token}$ (`0.00016 GB/token`).
* Capacidade medida de *Prefill*: $R_P = 12,000\text{ prefill tok/s/GPU}$ (sob $\text{TTFT} \le 500\text{ ms}$ para *prompts* típicos).
* Capacidade medida de *Decode* (em $B^* = 48$/GPU, $\text{ITL}_{\text{avg}} = 25\text{ ms} \le 30\text{ ms SLO}$): $R_D = \frac{48}{0.025} = 1,920\text{ output tok/s/GPU}$.
* Folgas alvo: $\eta_P = 0.70$, $\eta_D = 0.80$.
* Razão de Eficiência de Hardware: $\frac{\eta_D \cdot R_D}{\eta_P \cdot R_P} = \frac{0.80 \times 1920}{0.70 \times 12000} = \frac{1536}{8400} \approx \mathbf{0.183}$.
* Tráfego alvo: $\lambda = 20\text{ req/s}$.

| Regime de Carga | $\bar{L}_{\text{in}}$ | $\bar{L}_{\text{out}}$ | Acerto Prefixo ($\rho$) | Efetivo $\bar{L}_{\text{eff}}$ | $\Lambda_P$ (tok/s) | $\Lambda_D$ (tok/s) | $N_P$ (GPUs) | $N_D^{\text{bw}}$ / $N_D^{\text{mem}}$ | Ótimo $N_P : N_D$ | Gargalo Dominante |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A. Chat Interativo** | 400 | 800 | 0.10 | 360 | 7,200 | 16,000 | **1** *(mín. 1 instância)* | **11** / 1 | **~1 : 12** *(0.08 : 1)* | **Largura de Banda *Decode*** ($L_{\text{in}} \ll L_{\text{out}}$) |
| **B. *RAG* / Sumarização de Docs** | 16,000 | 300 | 0.25 | 12,000 | 240,000 | 6,000 | **29** | **4** / 1 | **~7 : 1** | **Computação *Prefill*** ($L_{\text{in}} \gg L_{\text{out}}$) |
| **C1. *Agentic Coding* (Sem *Prefix Cache*)** | 24,000 | 400 | 0.00 | 24,000 | 480,000 | 8,000 | **58** | **6** / 2 | **~10 : 1** | **Computação *Prefill* Extrema** |
| **C2. *Agentic Coding* (Com *Prefix Cache*)** | 24,000 | 400 | **0.80** | **4,800** | **96,000** | 8,000 | **12** | **6** / 2 | **~2 : 1** | **Balanceado** (*Prefix cache* cortou $N_P$ em $5\times$!) |
| **D. Raciocínio Multi-Turno Contexto Longo** | 64,000 | 4,000 | 0.75 | 16,000 | 320,000 | 80,000 | **39** | 53 / **63** | **~1 : 1.6** | ***VRAM* *KV* de *Decode*** ($N_D^{\text{mem}} > N_D^{\text{bw}}$!) |

### *Insights* Críticos de Engenharia da Tabela

1. **A Oscilação de 80x na Razão (*Chat* vs. *RAG*):** Ir de *Chat Interativo* ($1:12$) para *RAG* ($7:1$) desloca a razão exigida $N_P : N_D$ em **~84x**. Um *cluster* estático colocalizado ou rigidamente particionado não consegue servir ambas as cargas de trabalho sem subutilização catastrófica.
2. ***Prefix Caching* É um Multiplicador de Dimensionamento de *Cluster*:** Em *Agentic Coding* (C1 vs. C2), elevar a taxa de acerto de *prefix cache* $\rho$ de $0\%$ para $80\%$ reduz as GPUs de *Prefill* necessárias de **58 para 12**, economizando 46 GPUs H100 no mesmo *throughput*!
3. **Raciocínio de Contexto Longo Atinge a Parede de Memória (Regime D):** Em $\bar{L}_{\text{in}} = 64\text{k}, \bar{L}_{\text{out}} = 4\text{k}$, o *Decode* exige $N_D^{\text{bw}} = 53$ GPUs para largura de banda, *mas* comportar $20 \times (4000 \times 0.025) = 2,000$ requisições concorrentes a $\sim 10.5\text{ GB}$ de *KV* cada exige $\sim 21\text{ TB}$ de *VRAM* *KV* — forçando **$N_D^{\text{mem}} = 63$ GPUs H100** (ou trocar o *Decode Pool* para GPUs **H200 141 GB**, o que mais que dobra $\text{VRAM}_{\text{KV\_per\_GPU}}$ de $57.5\text{ GB}$ para $118.5\text{ GB}$ e corta $N_D^{\text{mem}}$ pela metade para **31 GPUs H200**!).

---

## 4. *Pipeline* Analítico de Planejamento de Capacidade

```mermaid
flowchart TD
    Workload["Telemetria de Carga (lambda, dist L_in, dist L_out, Prefix Hit rho)"] --> Demand["Computar Taxas de Demanda de Tokens (Lambda_P, Lambda_D, N_conc)"]
    Bench["Benchmarks de Silício (R_P, R_D em B*, VRAM_KV, T_exposed_kv)"] --> Caps["Determinar Capacidades por GPU sob SLOs de TTFT e ITL"]
    SLOs["Metas de SLO + Folga de Filas Kingman (eta_P, eta_D)"] --> Caps

    Demand --> PrefillEq["Dimensionamento Prefill: N_P = ceil(Lambda_P / (eta_P * R_P))"]
    Caps --> PrefillEq

    Demand --> DecodeBW["Dimensionamento Decode BW: N_D_bw = ceil(Lambda_D / (eta_D * R_D))"]
    Caps --> DecodeBW

    Demand --> DecodeMem["Dimensionamento Capacidade KV Decode: N_D_mem (Lei de Little * KV_bytes)"]
    Caps --> DecodeMem

    DecodeBW --> MaxD["N_D = max(N_D_bw, N_D_mem)"]
    DecodeMem --> MaxD

    PrefillEq --> Ratio["Arredondar para Múltiplos de TP*PP -> Razão Ótima N_P : N_D e Seleção de SKU"]
    MaxD --> Ratio
```

---

## 5. Troca Dinâmica de Papéis e Rebalanceamento Elástico de *Pool*

*Clusters* reais de produção enfrentam **mudanças de regime diurnas e em rajadas**: *pipelines* de *RAG* em *batch* dominam durante a noite, enquanto *chat* interativo e *agentic coding* disparam durante o horário comercial. Provisionar capacidade de pico separada tanto para $N_P$ quanto para $N_D$ desperdiça 30–50% dos gastos do *cluster*.

Planos de controle desagregados modernos (*NVIDIA Dynamo Planner*, *Splitwise Mixed/Elastic Pools*, *SGLang Router*) resolvem isso com **Troca Dinâmica de Papéis *Zero-Cold-Start***:

### Por que a Troca de Papéis É Rápida (Segundos vs. Minutos)

Carregar um *checkpoint* de modelo de 70B–671B (`safetensors`) do S3/NVMe para a *HBM* da GPU leva **30–180 segundos** (*cold start*). Entretanto, instâncias de *Prefill* e *Decode* armazenam **exatamente os mesmos pesos de modelo** (`state_dict`) na *HBM* da GPU! Converter um trabalhador de *Decode* em um trabalhador de *Prefill* (ou vice-versa) exige **zero recarregamento de pesos** — apenas reconfigurar o modo do escalonador, formatos de *batch* do *CUDA Graph* e reserva do alocador de blocos *KV* na memória.

### Protocolo de Rebalanceamento Elástico Passo a Passo

1. **Coleta Contínua de Telemetria (janela de 1–5 s):**
   O *Planner* monitora:
   * Pressão de *Prefill*: *Tokens* de *prefill* não cacheados pendentes ($Q_P$), *P95*/*P99 TTFT* vs. $\text{SLO}_{\text{TTFT}}$.
   * Pressão de *Decode*: Utilização ativa de blocos *KV* ($U_{\text{KV}}$), *batch size* ativo $B / B^*$, *P95*/*P99 ITL* vs. $\text{SLO}_{\text{ITL}}$.
2. **Detecção de Desequilíbrio e Histerese:**
   Suponha que o tráfego matinal de *RAG* empurre a fila de *Prefill* $Q_P$ para cima e $\text{TTFT}_{P99} > 0.85 \cdot \text{SLO}_{\text{TTFT}}$, enquanto o *Decode Pool* reporta $U_{\text{KV}} = 35\%$ e $\text{ITL}_{P99} = 14\text{ ms} \ll 30\text{ ms}$. Para evitar oscilação (***flapping***), a histerese exige desequilíbrio sustentado por ex. $30\text{ s}$ e verifica se remover $k$ instâncias de *Decode* mantém a $U_{\text{KV}}$ restante do *Decode* $< 75\%$.
3. **Drenagem Graciosa da Instância Alvo de *Decode* ($D_k$):**
   * O Plano de Controle coloca $D_k$ no estado `DRAINING`; o *Smart Router* para imediatamente de atribuir novas reservas *KV* a $D_k$.
   * $D_k$ termina requisições ativas de *decode* até `EOS` (tipicamente 2–10 segundos).
   * **Migração de Sequências de Cauda Longa (Opcional):** Se 1–2 sequências ultra-longas permanecerem em $D_k$ além de um *timeout* de drenagem (ex.: 10 s), $D_k$ transfere seus blocos *KV* ativos via *GPUDirect RDMA* para um nó par de *Decode* $D_j$, migrando perfeitamente o *stream* *SSE* ao vivo sem derrubar o cliente!
4. **Reconfiguração de Papel *In-Place* ($D_k \to P_{\text{new}}$):**
   * $D_k$ limpa sua arena *KV* de *Decode*, atualiza sua política local de escalonador para `PREFILL_MODE` (alto `max_num_batched_tokens`, *chunked prefill* habilitado, *ring buffer* transiente de *KV*) e registra seu *endpoint* emissor *NIXL*/*RDMA*.
   * **Latência de troca:** ~50–500 ms (sem recarregamento de modelo!).
5. **Ressalva Heterogênea e Padrão de *Pool* de Transbordo:**
   Se o *Decode Pool* usar GPUs de baixo *FLOP* (ex.: `L40S`) e o *Prefill* usar `H100`, uma `L40S` não consegue igualar o *TTFT* da `H100` em *prompts* de 32k. Em *clusters* heterogêneos, os operadores:
   * Mantêm um pequeno ***Elastic Homogeneous Pool*** (ex.: 15–20% nós `H100`/`H200`) que troca de papel livremente entre *P* e *D*, enquanto a capacidade base especializada permanece fixa; ou
   * Roteiam apenas ***prompts* curtos** ($L_{\text{in}} \le 1024$) para trabalhadores `L40S` de transbordo durante picos de *prefill*, reservando as `H100`s para *prompts* longos.

```mermaid
sequenceDiagram
    autonumber
    participant Tel as "Agregador de Telemetria"
    participant Plan as "Dynamic Pool Planner"
    participant Router as "Smart Router"
    participant DecK as "Nó Decode D_k (Alvo)"
    participant DecJ as "Nó Decode Par D_j"
    participant PrePool as "Prefill Pool"

    Note over Tel,PrePool: Carga muda de Chat (L_out pesado) para RAG (L_in pesado)
    Tel->>Plan: Reportar: Prefill TTFT_P99 = 460ms (perto de 500ms SLO), Decode U_KV = 32%
    Plan->>Plan: Avaliar equações de dimensionamento + histerese (30s sustentado) -> Mover 1 nó D -> P
    Plan->>Router: Marcar Nó Decode D_k como DRAINING (parar novas admissões KV)
    
    loop Drenar Sequências Ativas (0 a 10s)
        DecK->>Router: Concluir tokens de decode em andamento -> transmitir aos clientes
    end

    alt Requisição de cauda longa excede timeout de drenagem (10s)
        Plan->>DecK: Migrar 2 requisições restantes via RDMA para par D_j
        DecK->>DecJ: GPUDirect RDMA_WRITE (blocos KV ativos + posição do token)
        Router->>DecJ: Revincular roteamento de stream SSE para D_j
    end

    DecK-->>Plan: Requisições ativas = 0 (Drenagem Concluída)
    Plan->>DecK: Reconfigurar Papel: DECODE -> PREFILL (Manter pesos na HBM, resetar escalonador)
    DecK->>DecK: Mudar para orçamento de chunk Prefill + modo NIXL TX (~200 ms)
    DecK-->>Router: Registrar endpoint como Trabalhador PREFILL Saudável
    Router->>PrePool: Rebalancear despacho de prompts pelo Prefill Pool expandido -> TTFT cai para 210ms
```

---

> **Navegação:** [Ant.: 04 — Engenharia de Sistemas *MoE* Distribuídos](./04-distributed-moe-systems-engineering.md) | [Índice do Estágio 9](./README.md) | [Raiz da Documentação](../../README.md)