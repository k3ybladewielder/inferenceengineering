# 04 — Análise de Fronteira de *Pareto*

[← Metodologia Científica de *Benchmarking*](./03-scientific-benchmarking-methodology.md) · [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md) · [Próximo: Comunicação Técnica de Engenharia →](./05-engineering-technical-communication.md)

---

No *serving* de *LLMs* em produção, otimizar para um único número — como *tokens* por segundo brutos ou menor latência — sempre quebra outro requisito crítico como custo ou responsividade ao usuário. Este guia mostra como avaliar configurações concorrentes de hardware e software em conjunto usando restrições de *Service Level Agreement* (*SLA*) e análise de *Pareto* multi-objetivo.

## Conceitos e Terminologia Fundamentais

Cada termo técnico, conceito de otimização e acrônimo de hardware usado neste documento é definido abaixo em ordem de dependência:

* **Métricas de Latência (`TTFT`, `ITL`, `TPOT`) e *Throughput* ($\Theta_{\text{GPU}}$):** ***TTFT* (*Time to First Token*)** é a espera antes de o primeiro *token* de saída aparecer; ***ITL* (*Inter-Token Latency*)** é a lacuna entre cada *token* consecutivo; ***TPOT* (*Time Per Output Token*)** é o tempo médio de *decode* por *token*; e ***Throughput* por GPU ($\Theta_{\text{GPU}}$)** é o total de *tokens* de saída gerados por segundo dividido pelo número de GPUs. ***P99*** significa que 99% das requisições são mais rápidas que aquele limiar.
* ***Batch Size* ($B$), Taxa de Chegada ($\lambda$) e *MFU*:** ***Batch size* ($B$)** é o número de requisições processadas juntas por passo; **taxa de chegada ($\lambda$)** é o número médio de requisições entrantes por segundo em uma carga de trabalho *open-loop Poisson*. ***Model FLOPs Utilization* (*MFU*)** é a fração da velocidade matemática teórica de pico de uma GPU efetivamente alcançada.
* ***SLA*, Máscara de Viabilidade ($\Omega_{\text{SLA}}$) e *Goodput* ($\Theta_{\text{good}}$):** Um ***Service Level Agreement* (*SLA*)** define limites superiores rígidos sobre latência de cauda aceitável e taxas de erro (ex.: $\text{P99 TTFT} \le 500\text{ ms}$, $\text{P99 TPOT} \le 50\text{ ms}$, $0\%$ erros). **Mascaramento de *SLA* ($\Omega_{\text{SLA}}$)** descarta qualquer configuração que viole esses limites como inviável. ***Goodput* ($\Theta_{\text{good}}$)** é o *throughput* máximo sustentado alcançado *estritamente dentro* da máscara *SLA*.
* **Utilização ($\rho$), Lei de Little ($L = \lambda W$) e Fila *M/G/1*:** **Utilização ($\rho = \lambda / \mu$)** é a razão da taxa de chegada $\lambda$ pela capacidade máxima do servidor $\mu$. A **Lei de Little** afirma que requisições médias no sistema ($L$) igualam a taxa de chegada ($\lambda$) vezes o tempo médio de espera ($W$). Sob fila ***M/G/1*** (chegadas *Poisson*, tempos gerais de serviço), a latência cresce hiperbolicamente ($\propto \frac{1}{1-\rho}$) conforme $\rho \rightarrow 1$.
* **Otimização Multi-Objetivo, Dominância de *Pareto* ($A \succ B$) e Fronteira de *Pareto* ($\mathcal{P}^*$):** Ao otimizar múltiplos objetivos conflitantes simultaneamente (custo, *TTFT*, *TPOT*, *goodput*), a configuração $A$ **domina estritamente** $B$ ($A \succ B$) se $A$ é pelo menos tão boa em toda métrica e estritamente melhor em pelo menos uma. A **Fronteira de *Pareto* ($\mathcal{P}^*$)** é o conjunto de todas as configurações não dominadas — aquelas em que você não consegue melhorar uma métrica sem piorar outra.
* **Joelho de *Pareto*, Escalonamento *Min-Max* e Ponto Utopia:** O **Joelho de *Pareto*** (*Pareto Knee*) é o "ponto doce" na fronteira onde empurrar *throughput* ou custo um pouco mais além causa um pico acentuado na latência de cauda. Ele é encontrado usando **escalonamento *min-max*** (normalizando cada métrica para $[0, 1]$) e escolhendo o ponto mais próximo do inatingível **Ponto Utopia** $\mathbf{0} = (0, \dots, 0)$ (zero custo, zero latência, máximo *goodput*).
* **Topologias de Paralelismo ($TP$, $DP$, $P/D$ Desagregado) e *NVLink* `AllReduce`:** ***Tensor Parallelism* ($TP$)** divide cada camada do modelo entre múltiplas GPUs, acelerando a latência de requisição única via largura de banda combinada da *HBM*, mas exige sincronização rápida ***NVLink* `AllReduce`** entre GPUs duas vezes por camada. ***Data Parallelism* ($DP$)** executa cópias completas independentes (réplicas) do modelo. ***Prefill*/*Decode* Desagregado ($P/D$)** separa o *prefill* do *prompt* e o *decode* de *tokens* em *pools* dedicados de GPUs para que rajadas de *prefill* nunca travem a latência de *decode*.
* **Controles do Escalonador (`max_num_seqs`, `max_num_batched_tokens`), *Prefix Caching* (`Radix/APC`) e *Kernels* de Atenção (`FlashInfer`, `FlashAttention-3`, `CUDA Graph`):** **`max_num_seqs`** limita sequências ativas concorrentes; **`max_num_batched_tokens`** limita o total de *tokens* processados por passo do escalonador (ajustando a interferência *prefill-decode*). **`Radix`/`APC`** reutiliza *KV Cache* para prefixos compartilhados de *prompt*, ***FlashInfer* / *FlashAttention-3*** são *kernels* otimizados de atenção em GPU e ***CUDA Graphs*** reproduzem sequências pré-gravadas de *kernels* de GPU para remover o *overhead* de lançamento pela CPU.
* **Precisões de Quantização (`BF16`, `FP8 (E4M3)`, `W4A16`, `NVFP4`) e Portões de Acurácia (`MMLU`, `HumanEval`):** ***BF16*** é *Brain Floating Point* de 16 bits; ***FP8 (E4M3)*** é ponto flutuante de 8 bits; ***W4A16* (*AWQ*/*GPTQ*)** armazena pesos de 4 bits desempacotados para ativações de 16 bits; ***NVFP4*** é o formato de ponto flutuante de 4 bits da NVIDIA. ***MMLU*** (conhecimento geral) e ***HumanEval*** (código) são *benchmarks* padrão de acurácia usados como portões de qualidade para garantir que a quantização não degrade a inteligência do modelo.
* ***SKUs* de GPU (`L40S`, `A100`, `H100-SXM`, `B200`), *TCO* e Utilização Diurna ($U_{\text{prod}}$):** Modelos específicos de GPU NVIDIA com diferentes tipos de memória (***GDDR6*** na L40S vs. ***HBM2e*/*HBM3*** na A100/H100) e gerações de *Tensor Cores*. ***TCO* (*Total Cost of Ownership*)** combina compra de hardware (***CapEx***) e custos operacionais de energia/datacenter (***OpEx***). **Utilização diurna ($U_{\text{prod}}$)** contabiliza vales reais de tráfego dia/noite (tipicamente $0,65\text{–}0,80$).
* **Razão Canônica I:O, *SUT* e *JSONL*:** A **razão canônica *Input:Output* (I:O)** (ex.: `3:1` *chat* ou `10:1` *RAG*) padroniza comparações de custo entre cargas pesadas em *prompt* e pesadas em geração. ***SUT*** significa ***System Under Test*** (a *serving engine* sendo testada), e ***JSONL*** (*JSON Lines*) é o formato bruto de *log* de telemetria por requisição.

---

## 1. Otimização Multi-Objetivo na Inferência de *LLMs*

Na engenharia de inferência em produção, **não existe uma única métrica escalar** que defina a "melhor" configuração de *serving*. Toda decisão arquitetural troca simultaneamente pelo menos quatro objetivos concorrentes (além da qualidade do modelo quando a quantização varia):

1. **Custo por 1M de *Tokens* ($\text{USD} / 10^6\text{ tok}$):** Minimizar o custo unitário de computação.
2. ***Time to First Token* ($\text{TTFT}_{\text{P99}}$):** Minimizar a latência inicial de responsividade.
3. ***Inter-Token Latency* / Cadência de *Decode* ($\text{ITL}_{\text{P99}}, \text{TPOT}_{\text{P99}}$):** Minimizar engasgos na geração e maximizar a velocidade de leitura por usuário.
4. ***Throughput* Total por GPU ($\Theta_{\text{GPU}}$, tok/s/GPU):** Maximizar a densidade de hardware e a eficiência de capital.

**Por que a Otimização por Métrica Única Falha:**
* Minimizar ***TTFT* / *TPOT*** sozinho empurra *batch size* $B \rightarrow 1$ e *Tensor Parallelism* $TP \rightarrow 8$: uma única requisição obtém $3\text{ ms}$ de *TPOT*, mas a *MFU* da GPU fica em $1\%$ e o custo por 1M de *tokens* explode $10\text{–}30\times$.
* Maximizar ***Throughput* Bruto** sozinho empurra *batch size* $B \rightarrow B_{\max}$ e taxa de chegada $\lambda \rightarrow \lambda_{\text{sat}}$: a GPU satura a $95\%$ de largura de banda/computação, **mas o atraso de fila empurra o *P99 TTFT* para $8\text{–}30\text{ segundos}$ e a contenção de *decode* empurra o *TPOT* além de $120\text{ ms}$**, destruindo a experiência interativa do usuário.

---

## 2. *Goodput* vs. *Throughput* Bruto e Mascaramento Rígido de *SLA*

Para evitar números ilusórios de *throughput*, a avaliação em produção substitui o *throughput* bruto pelo ***Goodput* Restrito por *SLA***.

### 2.1 Definindo a Máscara de Viabilidade ($\Omega_{\text{SLA}}$)

Antes de comparar *engines* ou *SKUs* de hardware, defina um **vetor explícito de restrições de *Service Level Agreement* (*SLA*)** ajustado à camada da aplicação:

| Camada de Carga de Trabalho | Limite de $\text{P99 TTFT}$ | Limite de $\text{P99 TPOT}$ | Limite de $\text{P99 ITL}$ | Taxa de Erro / *Timeout* |
| :--- | :--- | :--- | :--- | :--- |
| ***Chat* Interativo / Copiloto de *IDE*** | $\le 500\text{ ms}$ | $\le 50\text{ ms}$ ($\ge 20\text{ tok/s}$) | $\le 100\text{ ms}$ | $= 0,0\%$ |
| **Voz / Agente em Tempo Real** | $\le 250\text{ ms}$ | $\le 30\text{ ms}$ ($\ge 33\text{ tok/s}$) | $\le 60\text{ ms}$ | $= 0,0\%$ |
| ***Batch* Assíncrono / Avaliação *Offline*** | $\le 30.000\text{ ms}$ | $\le 200\text{ ms}$ ($\ge 5\text{ tok/s}$) | $\le 500\text{ ms}$ | $< 0,1\%$ |

***Goodput* ($\Theta_{\text{good}}$)** é definido como a **taxa máxima sustentada de *tokens* de saída (ou totais) por GPU alcançada estritamente dentro de $\Omega_{\text{SLA}}$**:
$$\Theta_{\text{good}}(c) = \begin{cases} \Theta_{\text{total}}(c) / N_{\text{GPU}}(c) & \text{se } \text{P99\_TTFT}(c) \le \tau_{\text{TTFT}} \;\land\; \text{P99\_TPOT}(c) \le \tau_{\text{TPOT}} \;\land\; \text{Err}(c) = 0 \\ \text{INVIÁVEL (podada)} & \text{caso contrário} \end{cases}$$

Qualquer configuração $c$ cujos percentis de latência violem o limiar de *SLA* é **mascarada como inviável**, independentemente de quão alto seu `tok/s` bruto pareça. Em termos de filas, a Lei de Little ($L = \lambda W$) e curvas de tempo de resposta *M/G/1* ditam que a latência explode hiperbolicamente ($\propto \frac{1}{1 - \rho}$) conforme a utilização $\rho = \lambda / \mu \rightarrow 1$. O *goodput* tipicamente atinge seu pico logo antes da parede de inflexão ($\rho \approx 0,70\text{–}0,85$).

---

## 3. Formulação Matemática da Fronteira de *Pareto* e do Joelho

Considere o espaço de configurações viáveis $\mathcal{C}_{\text{feas}} \subseteq \mathcal{C}$ que passa em $\Omega_{\text{SLA}}$. Em otimização multi-objetivo (familiar de varreduras de hiperparâmetros no `scikit-learn` ou `Optuna`), não podemos simplesmente maximizar *tokens*/s sem checar latência: cada configuração mapeia para um vetor de objetivos a minimizar:
$$\mathbf{f}(c) = \big(\text{Cost\_per\_1M}(c),\; \text{P99\_TTFT}(c),\; \text{P99\_TPOT}(c),\; -\Theta_{\text{good}}(c)\big)$$
*(Equivalentemente, maximize $\Theta_{\text{good}}$ enquanto minimiza Custo, TTFT e TPOT; note que para um SKU de GPU fixo e $N_{\text{GPU}}$ fixo, $\text{Cost\_per\_1M}$ é inversamente proporcional a $\Theta_{\text{good}}$, reduzindo 4D para 3D — enquanto entre SKUs heterogêneos como L40S vs. H100 vs. B200, Custo e $\Theta_{\text{good}}$ permanecem eixos independentes!)*

### 3.1 Dominância de *Pareto* e Filtragem Não Dominada

A configuração $A$ **domina estritamente** $B$ ($A \succ B$) se e somente se:
$$\forall m \in \{1 \dots M\},\quad f_m(A) \le f_m(B) \quad \text{e} \quad \exists k \in \{1 \dots M\},\quad f_k(A) < f_k(B)$$

A **Fronteira de *Pareto*** $\mathcal{P}^*$ é o subconjunto de todas as configurações viáveis não dominadas por nenhum outro ponto viável:
$$\mathcal{P}^* = \{ c \in \mathcal{C}_{\text{feas}} \mid \nexists\, c' \in \mathcal{C}_{\text{feas}} \text{ tal que } c' \succ c \}$$

```python
import numpy as np

def extract_pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    points: shape (N, M) onde TODOS os M objetivos estão formatados para MINIMIZAÇÃO
            ex.: [cost_per_1m, p99_ttft_ms, p99_tpot_ms, -goodput_tok_s]
    Retorna máscara booleana dos pontos Pareto-ótimos não dominados.
    """
    n = points.shape[0]
    is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]:
            continue
        # Ponto j domina i se todos os objetivos <= e pelo menos um estritamente <
        dominates_i = np.all(points <= points[i], axis=1) & np.any(points < points[i], axis=1)
        if np.any(dominates_i):
            is_pareto[i] = False
    return is_pareto
```

### 3.2 Identificando o Joelho *Pareto*-Ótimo

Ao longo de $\mathcal{P}^*$, engenheiros buscam o **Joelho de *Pareto*** — o ponto de curvatura marginal máxima de *trade-off* onde empurrar o *throughput*/custo um pouco além incorre em um pico desproporcional na latência de cauda:
* **Método do Ponto Utopia Normalizado:** Normalize cada objetivo $m$ ao longo de $\mathcal{P}^*$ para $[0, 1]$ via escalonamento *min-max*:
  $$\tilde{f}_m(c) = \frac{f_m(c) - f_m^{\min}}{f_m^{\max} - f_m^{\min}}$$
  O joelho é o ponto que minimiza a distância euclidiana até o inatingível **Ponto Utopia** $\mathbf{0} = (0, 0, \dots, 0)$:
  $$c_{\text{knee}} = \arg\min_{c \in \mathcal{P}^*} \sqrt{\sum_{m=1}^{M} w_m \, \tilde{f}_m(c)^2}$$
* **Método Discreto de Curvatura / Ângulo (2D):** Ordene $\mathcal{P}^*$ por Custo (ou *Goodput*) e escolha o ponto interior que maximiza o ângulo reflexo agudo (ou a distância perpendicular até a reta secante que conecta os dois pontos extremos de $\mathcal{P}^*$).

---

## 4. Varrendo o Espaço de Design da Inferência

Construir uma fronteira verdadeira exige varrer sistematicamente cinco botões de controle ortogonais usando o ***harness open-loop Poisson*** do [Tópico 03](./03-scientific-benchmarking-methodology.md):

| Dimensão de Controle | Grade Típica de Varredura | Impacto Físico Primário |
| :--- | :--- | :--- |
| **Taxa de Chegada ($\lambda$)** | $\lambda \in [2, 4, 8, 12, 16, 20, \dots]\text{ req/s}$ | Traça o joelho de utilização ($\rho \rightarrow 1$) e encontra o $\lambda_{\max}$ exato dentro de $\Omega_{\text{SLA}}$. |
| **Escalonador / *Batching*** | `max_num_seqs` $\in \{32, 64, 128, 256\}$, `max_num_batched_tokens` $\in \{512, 2048, 8192\}$ | Ajusta interferência *prefill-decode*: `max_num_batched_tokens` menor protege *P99 ITL* ao custo de *TTFT* de *prefill*. |
| **Topologia de Paralelismo** | $TP \in \{1, 2, 4, 8\}$, $DP \in \{1, 2, 4\}$, *P/D* Desagregado | $TP$ maior corta *TTFT* e *TPOT* de requisição única via banda *HBM* agregada, mas adiciona *overhead* de *NVLink* `AllReduce` e reduz eficiência tok/s/GPU. |
| **Precisão de Quantização** | `BF16`, `FP8 (E4M3)`, `W4A16 (AWQ/GPTQ)`, `NVFP4` | Reduzir bytes de peso pela metade desloca toda a fronteira para baixo e para a direita ($2\times$ eficiência de banda + $2\times$ capacidade de *KV Cache*), sujeito a um portão de acurácia (ex.: queda $\le 1\%$ em *MMLU*/*HumanEval*). |
| ***Serving Engine*** | `vLLM`, `SGLang`, `TensorRT-LLM` | Expõe *overhead* do escalonador, eficiência de *Radix*/*APC*, *kernels FlashInfer* vs. *FlashAttention-3* e cobertura de *CUDA Graph*. |

### Exemplo Concreto: Por que $TP=2$ Vence $TP=4$ em Custo, Enquanto $TP=4$ Vence em Latência Estrita

Considere **Llama-3.1-70B *FP8*** ($70\text{ GB}$ de pesos) executando em $8 \times \text{H100-SXM}$ ($80\text{ GB}$ cada, $\$3,00/\text{GPU-h}$):
* **$TP = 1$:** Inviável ($70\text{ GB}$ de pesos deixam apenas $10\text{ GB}$ para *KV* + ativações, quebrando sob concorrência).
* **$TP = 2$ ($2 \times \text{H100}$):** $35\text{ GB}$ de pesos/GPU $\rightarrow$ $45\text{ GB}$ de *KV Cache*/GPU! *Overhead* mínimo de `AllReduce` ($1$ salto *NVLink*). Alcança **$1.850\text{ tok/s}$ por GPU** ($3.700\text{ tok/s}$ total) em $\lambda_{\max}$ com $\text{P99 TTFT} = 440\text{ ms}$, $\text{P99 TPOT} = 38\text{ ms}$. **Custo = $\$0,45 / 1\text{M tokens}$** (*Pareto*-ótimo para custo!).
* **$TP = 4$ ($4 \times \text{H100}$):** $17,5\text{ GB}$ de pesos/GPU. A largura de banda agregada dobra ($13,4\text{ TB/s}$), cortando ***P99 TTFT* para $210\text{ ms}$ e *P99 TPOT* para $21\text{ ms}$**, mas `AllReduce` via *NVLink* ocorre duas vezes por camada entre 4 GPUs, entregando **$1.420\text{ tok/s}$ por GPU** ($5.680\text{ tok/s}$ total). **Custo = $\$0,59 / 1\text{M tokens}$** (*Pareto*-ótimo para *SLAs* estritos de baixa latência!).
* **$TP = 8$ ($8 \times \text{H100}$):** Latência de `AllReduce` + *tiles GEMM* por GPU menores derrubam o *throughput* por GPU para **$980\text{ tok/s}$ por GPU** ($\text{Custo} = \$0,85/1\text{M}$) melhorando minimamente o *TPOT* ($18\text{ ms}$). Se o *SLA* exige $\text{TPOT} \le 25\text{ ms}$, $TP=8$ é viável mas **caro**; se uma configuração alcança pior latência *e* custo maior que $TP=4$, ela é **estritamente dominada** e excluída de $\mathcal{P}^*$.

---

## 5. Normalizando o Custo por 1M de *Tokens* Entre *SKUs* de GPU

Comparar `tok/s` brutos entre uma L40S, uma A100, uma H100 e uma B200 não faz sentido sem normalizar pelo preço horário da GPU e pela utilização efetiva de produção.

### 5.1 Fórmula de Normalização de *Unit Economics*

Seja $N_{\text{GPU}}$ a contagem de GPUs *tensor*/*pipeline-parallel* por réplica, $C_{\text{hourly}}$ o custo horário padronizado por GPU (usando uma fonte transparente de preços: ex., preço de tabela *on-demand* na nuvem ou *TCO* amortizado de 3 anos *CapEx*+*OpEx*), $\Theta_{\text{good}}$ o ***goodput* agregado da réplica** em conformidade com o *SLA* (*tokens*/s) e $U_{\text{prod}} \in (0, 1]$ o fator de utilização diurna sustentada realista (tipicamente $0,65\text{–}0,80$ após contabilizar folga de *autoscaling* e vales fora de pico; $U_{\text{prod}} = 1,0$ para normalização de *benchmark* de capacidade de pico):

$$\text{Cost per 1M Tokens} = \frac{N_{\text{GPU}} \cdot C_{\text{hourly}}}{3{,}600 \cdot U_{\text{prod}} \cdot \Theta_{\text{good}}} \times 10^6$$

**Exemplo de Normalização Entre *SKUs* (Llama-3.1-8B, *SLA* Interativo `P99 TTFT <= 500ms, P99 TPOT <= 50ms`, $U_{\text{prod}} = 1,0$):**

| *SKU* de GPU | Taxa Horária ($C_{\text{hourly}}$) | Precisão | *Goodput* Conforme *SLA* ($\Theta_{\text{good}}$) | Custo / 1M *Tokens* de Saída | Status de *Pareto* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1x L40S (48 GB GDDR6)** | $\$1,14 / \text{h}$ | *FP8* | $1.350\text{ tok/s}$ | $\$0,235 / 1\text{M}$ | Dominada em latência e custo pela H100 *FP8* |
| **1x A100-80GB SXM** | $\$1,80 / \text{h}$ | *BF16* (sem *TC FP8*) | $1.600\text{ tok/s}$ | $\$0,313 / 1\text{M}$ | **Estritamente Dominada** (mais lenta e mais cara) |
| **1x H100-80GB SXM** | $\$3,00 / \text{h}$ | *FP8* | $5.400\text{ tok/s}$ | **$\$0,154 / 1\text{M}$** | ***Pareto*-Ótima** (mais barata e mais rápida!) |

Mesmo que uma H100 custe **$2,63\times$ mais por hora** para alugar do que uma L40S, seus $3,35\text{ TB/s}$ de *HBM3* (vs. $864\text{ GB/s}$ *GDDR6*) e $1.979\text{ TFLOPS}$ de *Tensor Cores FP8* entregam ***goodput* em conformidade com o *SLA* $4,0\times$ maior**, tornando a H100 **$34\%$ mais barata por milhão de *tokens***!

### 5.2 Atribuição de Custo de *Tokens* de Entrada vs. Saída

Em um *benchmark* de réplica compartilhada com comprimento de *prompt* $N_{\text{in}}$ e comprimento de saída $N_{\text{out}}$, faturar puramente sobre *tokens* totais ($\Theta_{\text{in}} + \Theta_{\text{out}}$) esconde a massiva assimetria computacional entre *prefill* e *decode*:
* ***Prefill*** executa limitado por computação em alta *MFU* ($\sim 60\text{–}75\%$); ***Decode*** executa limitado por largura de banda em baixa *MFU* efetiva ($\sim 5\text{–}20\%$ dependendo do *batch size*).
* Para comparação rigorosa entre cargas de trabalho, faça um dos seguintes:
  1. Reporte o custo em uma **razão canônica I:O** explícita (ex.: `3:1` *chat* ou `10:1` *RAG*), OU
  2. Atribua GPU-segundos separadamente para *prefill* vs. *decode* (naturalmente exato em *clusters* de ***Prefill*/*Decode* Desagregado**, onde $N_{\text{prefill\_GPUs}}$ precifica *tokens* de entrada e $N_{\text{decode\_GPUs}}$ precifica *tokens* de saída independentemente — tipicamente resultando em um custo unitário $3\times\text{–}8\times$ menor para *tokens* de entrada do que para *tokens* de saída).

---

## 6. *Pipeline* de Varredura de Parâmetros e Filtragem de *Pareto*

```mermaid
flowchart TD
    Grid["Matriz de Design (Engine x Precisão x TP x Orçamento Batch x Lambda)"] --> Bench["Harness de Benchmark Open-Loop Poisson"]
    Bench --> Raw["Telemetria JSONL Bruta (TTFT, ITL, TPOT, Tok/s)"]
    Raw --> Mask{"Checar Portão SLA (P99 TTFT <= 500ms, P99 TPOT <= 50ms, Err = 0)"}
    Mask -->|"Viola SLA"| Prune["Descartar como Inviável (Não-Goodput)"]
    Mask -->|"Passa no SLA"| Norm["Normalizar $/1M Tokens entre SKUs de GPU e Utilização"]
    Norm --> Pareto["Ordenação Não Dominada (Extrair Fronteira de Pareto P*)"]
    Pareto --> Knee["Calcular Distância Utopia Normalizada -> Identificar Joelho de Pareto"]
```

---

## 7. Varredura de Concorrência e Visualização da Curva de *Pareto*

```mermaid
sequenceDiagram
    participant Sweep as "Controlador de Varredura"
    participant Harness as "Driver Open-Loop Poisson"
    participant Engine as "SUT (vLLM / SGLang / TRT-LLM)"
    participant Filter as "Analisador de SLA e Pareto"

    loop Para cada config (Engine, TP, Precisão)
        loop Varrer Lambda = 4, 8, 12, 16, 20... req/s
            Sweep->>Harness: "Executar 1000 requisições ShareGPT em Lambda"
            Harness->>Engine: "Transmitir requisições open-loop"
            Engine-->>Harness: "Retornar chunks SSE + timestamps"
            Harness-->>Filter: "Emitir métricas JSONL (P99 TTFT, P99 TPOT, Tok/s)"
            alt P99 TTFT <= 500ms E P99 TPOT <= 50ms
                Filter->>Filter: "Registrar Goodput viável + $/1M"
            else SLA Violado
                Filter->>Sweep: "Parar de aumentar Lambda para esta config (saturação atingida)"
            end
        end
    end
    Filter->>Filter: "Executar Filtro Não Dominado -> Emitir P* e Joelho de Pareto"
```

Abaixo está uma comparação ilustrativa de **Custo por 1M de *Tokens* de Saída vs. *Goodput*** ao longo de taxas de chegada varridas para duas *serving engines* em `4x H100 FP8` (`vLLM` curva superior vs. `TensorRT-LLM` curva inferior):

```mermaid
xychart-beta
    title "Custo por 1M Tokens de Saída vs. Goodput Conforme SLA (4x H100 FP8)"
    x-axis "Goodput por GPU (tok/s)" [400, 800, 1200, 1600, 2000, 2400]
    y-axis "Custo ($ / 1M Tokens de Saída)" 0.2 --> 2.2
    line [2.08, 1.04, 0.69, 0.52, 0.58, 1.45]
    line [1.85, 0.92, 0.61, 0.46, 0.39, 0.44]
```

*Lendo a curva:* Conforme o *goodput* sobe de $400 \rightarrow 1.600\text{ tok/s/GPU}$, a amortização por *batch* derruba o custo unitário hiperbolicamente ($1/x$). Além de **$1.600\text{ tok/s/GPU}$** na *engine* superior (`vLLM`) e **$2.000\text{ tok/s/GPU}$** na *engine* inferior (`TensorRT-LLM`), enfileiramento e interferência de *prefill* disparam a latência além do portão de *SLA* — exigindo réplicas extras ou *throttling* — dobrando o custo bruscamente para cima (`Pareto Knee` em $1.600$ e $2.000\text{ tok/s/GPU}$, respectivamente). Pontos à direita do joelho são **estritamente dominados** (latência maior *e* custo efetivo maior).

---

## Navegação

* **Anterior:** [← 03 — Metodologia Científica de *Benchmarking*](./03-scientific-benchmarking-methodology.md)
* **Subir:** [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md)
* **Próximo:** [05 — Comunicação Técnica de Engenharia →](./05-engineering-technical-communication.md)
