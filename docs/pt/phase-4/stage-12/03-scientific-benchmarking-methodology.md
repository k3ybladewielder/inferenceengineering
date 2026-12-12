# 03 — Metodologia Científica de *Benchmarking*

[← Arquiteturas *Hybrid Cloud-Edge*](./02-hybrid-cloud-edge-architectures.md) · [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md) · [Próximo: Análise de Fronteira de *Pareto* →](./04-pareto-frontier-analysis.md)

---

Medir quão rápido um servidor de inferência roda sob tráfego real de produção é surpreendentemente fácil de fazer errado: *scripts* simples de teste frequentemente escondem atrasos de fila, omitem chegadas em rajadas ou medem acidentalmente o *overhead* único de inicialização. Este guia estabelece as práticas estatísticas, de hardware e de isolamento de carga de trabalho necessárias para produzir *benchmarks* de *LLMs* confiáveis e reproduzíveis.

## Conceitos e Terminologia Fundamentais

Cada termo técnico, mecanismo de GPU e conceito estatístico usado neste documento é definido abaixo em ordem de dependência:

* ***Batch Size* ($B$), Concorrência ($C$) e *Continuous Batching*:** ***Batch size* ($B$)** é o número de requisições processadas juntas em uma única passagem *forward* na GPU; **concorrência ($C$)** é o número de requisições ativas em voo ao mesmo tempo. ***Continuous batching*** (usado em *serving engines* como `vLLM`, `SGLang` e `TensorRT-LLM`) adiciona novas requisições e remove requisições finalizadas a cada único passo de *decode* em vez de esperar um *batch* inteiro terminar.
* ***KV Cache*, *PagedAttention* e *Chunked Prefill*:** O ***KV Cache*** armazena tensores de atenção *Key*/*Value* para *tokens* ativos na *High Bandwidth Memory* (***HBM***) da GPU. ***PagedAttention*** gerencia o *KV Cache* em blocos de memória não contíguos de tamanho fixo ("páginas"), prevenindo fragmentação de memória e permitindo **despejo/recomputação** quando a memória enche. ***Chunked Prefill*** divide *prefills* longos de *prompts* em blocos menores de *tokens* intercalados com passos ativos de *decode* para que *prompts* longos não travem *streams* em andamento.
* ***MFU* e *NCCL AllReduce*:** ***Model FLOPs Utilization* (*MFU*)** é a fração da velocidade teórica de pico de matemática em ponto flutuante de uma GPU efetivamente alcançada. ***NCCL AllReduce*** é a primitiva de comunicação coletiva da NVIDIA que sincroniza resultados parciais de tensores entre múltiplas GPUs.
* **Compilação *JIT*, *Triton `@triton.autotune`*, *PTX*/*SASS*, `torch.compile` e *FlashInfer*:** **Compilação *JIT* (*Just-In-Time*)** compila *kernels* de GPU (de Python/*Triton* para ***PTX*** virtual e código de máquina nativo ***SASS***) na primeira vez em que um novo formato de tensor aparece. **`@triton.autotune`** testa dezenas de configurações de *tile* (`BLOCK_M/N/K`, `num_warps`, `num_stages`) na primeira execução, causando travamentos de múltiplos segundos a menos que seja exercitado durante o *warmup*.
* **`CUDACachingAllocator` e `cudaMalloc`:** **`cudaMalloc`** é a chamada lenta do *driver* NVIDIA que aloca memória física na GPU; o **`CUDACachingAllocator`** do PyTorch mantém blocos de memória liberados em um *pool* interno para que iterações em estado estacionário reutilizem ponteiros sem travas do SO/*driver*.
* ***CUDA Graphs* (`cudaGraphCreate` / `cudaStreamBeginCapture`):** Um recurso *CUDA* que grava uma sequência de disparos de *kernels* de GPU uma vez e os reproduz como uma única unidade, eliminando o *overhead* de lançamento pela CPU de $5\text{–}15\ \mu\text{s}$ por *kernel*.
* ***DVFS*, *P-States* e *Persistence Mode*:** ***DVFS* (*Dynamic Voltage and Frequency Scaling*)** sobe ou desce automaticamente as frequências de *clock* da GPU com base em carga e temperatura (movendo-se entre ***P-states***, ou estados de energia/desempenho). ***Persistence mode* (`nvidia-smi -pm 1`)** e travamento de *clocks* (`-lgc`, `-lmc`) congelam as frequências de núcleo e *HBM* da GPU para eliminar deriva térmica/de *boost*, enquanto **`nvidia-smi dmon`** monitora bits de *throttling*.
* ***Prefix Caching* (*APC* / *RadixAttention*) e *Nonce*:** ***Automatic Prefix Caching* (*APC*)** (ou ***RadixAttention*** no SGLang) reutiliza blocos *KV* em *cache* entre requisições que compartilham prefixos idênticos de *prompt* (ex.: *system prompts*). Um ***nonce*** (ex.: um ***UUID*** aleatório único) é uma *string* de uso único prefixada a um *prompt* para quebrar intencionalmente acertos de *prefix-cache* ao testar *prefill* frio.
* ***Benchmarking Closed-Loop* vs. *Open-Loop* e *Coordinated Omission*:** Em um teste ***closed-loop***, um *pool* fixo de $N$ *workers* espera cada resposta terminar antes de enviar a próxima requisição. Em um teste ***open-loop***, requisições são disparadas em um cronograma fixo de relógio independentemente de requisições anteriores ainda estarem rodando. ***Coordinated Omission*** (cunhado por Gil Tene) é o viés estatístico em que *workers closed-loop* pausam durante um travamento do servidor, deixando de enviar novas requisições e assim escondendo o *backlog* real da fila e a latência de cauda.
* **`t_scheduled`, `t_actual_send` e `client_dispatch_skew`:** **`t_scheduled`** é o instante de relógio pré-computado em que uma requisição *deveria* ser enviada em um teste *open-loop*; **`t_actual_send`** é quando o cliente realmente a enviou. Sua diferença, **`client_dispatch_skew`**, deve ficar minúscula ($<5\text{ ms}$) para que atraso no *event-loop* do cliente não se disfarce de latência do servidor.
* **Processo de *Poisson* ($\lambda$), Distribuição Exponencial e Coeficiente de Variação ($CV$):** Um **processo homogêneo de *Poisson*** modela chegadas aleatórias independentes à taxa média $\lambda$ requisições/segundo, onde intervalos entre chegadas $\Delta t_k$ seguem uma **distribuição Exponencial** ($\text{Exponential}(\lambda)$). O **Coeficiente de Variação ($CV = \sigma / \mu$)** mede rajadas: $CV = 0$ é espaçamento constante rígido, $CV = 1,0$ é aleatoriedade pura de *Poisson* e $CV > 1$ é tráfego em rajadas.
* **Filas *M/M/1* vs. *M/D/1*, *Pollaczek–Khinchine*, *Gamma*/*Weibull* e *MMPP*:** Na teoria das filas, ***M/D/1*** modela chegadas a taxa constante ($CV = 0$) enquanto ***M/M/1*** modela chegadas aleatórias de *Poisson* ($CV = 1$), as quais a fórmula de ***Pollaczek–Khinchine*** mostra terem variância de fila aproximadamente $2\times$ maior. Distribuições ***Gamma* / *Weibull*** (com forma $k < 1$) e ***MMPP* (*Markov-Modulated Poisson Process*)** — que alterna entre taxas calmas ($\lambda_{\text{low}}$) e de rajada ($\lambda_{\text{high}}$) — modelam rajadas de produção com caudas pesadas ($CV > 1$).
* ***NUMA*, `taskset` e *Swap* (`swapoff -a`):** ***NUMA* (*Non-Uniform Memory Access*)** é um *layout* de memória de CPU multi-soquete; **`taskset`** fixa o cliente de *benchmark* em núcleos de CPU/nós *NUMA* separados para que o *parsing* JSON/*SSE* do cliente não roube ciclos de CPU do servidor de inferência. **`swapoff -a`** desabilita memória virtual em disco (***swap***) para que paginação do SO nunca trave medições.
* ***EOS* e `ignore_eos`:** ***EOS* (*End-of-Sequence*)** é o *token* especial de parada que um modelo emite ao terminar de gerar. Definir **`ignore_eos=True`** força a *engine* a gerar uma contagem exata de *tokens*-alvo para que pequenas diferenças de quantização não distorçam o *throughput* total.
* ***Datasets* Empíricos de Carga de Trabalho (`ShareGPT`, `LMSYS-Chat-1M`, `LongBench`, `RULER`, `Needle-in-a-Haystack`, `SWE-bench`, `BurstGPT`):** Distribuições padrão reais de comprimento de *prompt*/saída cobrindo *chat* geral (`ShareGPT`/`LMSYS-Chat-1M`), recuperação em contexto longo (`LongBench`/`RULER`/`Needle-in-a-Haystack`) e *traces* em rajadas de código/agênticos (`SWE-bench`/`BurstGPT`).
* **Percentis (`P50`, `P95`, `P99`, `P99.9`), *eCDF* e *Bootstrap CI*:** ***P99*** é o valor de latência abaixo do qual 99% das requisições caem (expondo picos de cauda escondidos por médias). Uma ***eCDF* (*Empirical Cumulative Distribution Function*)** plota a distribuição completa de latência, e um ***Bootstrap CI* (*Confidence Interval*)** estima a incerteza estatística em torno de cada percentil via reamostragem.
* ***TTFT*, *ITL*, *TPOT* e Latência *E2E*:** ***TTFT* (*Time to First Token*)** é o tempo total até o primeiro *token* chegar; ***ITL* (*Inter-Token Latency*)** é a lacuna entre cada *token* consecutivo individual (expondo travamentos de passo único); ***TPOT* (*Time Per Output Token*)** é o tempo médio de *decode* por *token* em uma requisição; e **Latência *E2E* (*End-to-End*)** é o tempo total desde o envio agendado até o *token* final.

---

## 1. Por que *Loops* Sequenciais Síncronos Ingênuos Produzem *Benchmarks* Inúteis

O erro mais comum na avaliação de *LLMs* é escrever um *script* de *benchmark* sequencial bloqueante:

```python
# ANTIPADRÃO: Benchmark sequencial closed-loop (concorrência = 1)
for prompt in prompts:
    t0 = time.perf_counter()
    resp = client.chat.completions.create(model="llama-3-70b", messages=prompt)
    latencies.append(time.perf_counter() - t0)
```

Esse *loop* ingênuo invalida quase todas as conclusões de sistemas:
1. **Trava o *Batch Size* em $B = 1$:** *Serving engines* modernas (`vLLM`, `SGLang`, `TensorRT-LLM`) dependem de *continuous batching* e *Chunked Prefill* para amortizar leituras de pesos da *HBM* entre dezenas de requisições concorrentes. Em $B = 1$, um modelo $70\text{B}$ roda a $\sim 1\text{–}3\%$ de *Model FLOPs Utilization* (*MFU*), escondendo *overhead* do escalonador, pressão de alocação de blocos *KV* e interferência *prefill-decode*.
2. **Mascara Enfileiramento e Preempção:** Com concorrência $C = 1$, a fila de espera fica permanentemente vazia ($Q = 0$). Você nunca observa esgotamento de blocos *PagedAttention*, despejo/recomputação de *KV Cache* ou contenção de *NCCL AllReduce* sob carga multi-requisição.
3. **Mede Artefatos Frios Não Aquecidos:** Incluir as primeiras 1–5 requisições mistura compilação única *Triton JIT*, criação de contexto *CUDA* e *warm-up* do alocador nos percentis de estado estacionário.

---

## 2. *Warmup* Adequado de GPU e Estabilização de Estado

Antes que uma única requisição cronometrada seja registrada, a *serving engine* precisa atingir **estado estacionário térmico, de memória e de compilação**:

1. **Autotuning *JIT* e de *Kernels Triton*:** *Frameworks* usando `torch.compile`, *Triton* ou *FlashInfer* compilam *PTX*/*SASS* preguiçosamente ao encontrar *buckets* de comprimento de sequência ou dimensões de cabeça inéditos. O *autotuning* do *Triton* (`@triton.autotune`) testa dezenas de configurações `(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)` na **primeira invocação**, travando uma única passagem *forward* por $500\text{ ms–}15\text{ s}$. O *warmup* deve exercitar comprimentos representativos de *prompt* e *batch sizes* cobrindo a distribuição da carga de trabalho alvo.
2. **Estabilização do Alocador de *Cache CUDA*:** O `CUDACachingAllocator` do PyTorch solicita blocos físicos de memória ao *driver* NVIDIA via `cudaMalloc` apenas sob demanda e armazena blocos liberados em *pools* internos. Iterações iniciais pagam travas de mapeamento de tabela de páginas do SO/*driver*; o *warmup* pré-popula o *pool* para que iterações em estado estacionário executem reuso de ponteiros livre de travas (*lock-free*).
3. **Captura de *CUDA Graph*:** *Engines* como *vLLM* e *SGLang* capturam grafos estáticos de *decode* (`cudaGraphCreate` / `cudaStreamBeginCapture`) ao longo de *buckets* discretos de *batch-size* (ex.: $B \in \{1, 2, 4, 8, 16, 32, 64, 128, 256, 512\}$) para eliminar o *overhead* de lançamento de *kernel* pela CPU ($\sim 5\text{–}15\ \mu\text{s}$ por *kernel* $\times$ centenas de *kernels* por passo). Se o *warmup* não atingir o *batch size* de pico esperado durante o *benchmark*, a captura de grafo (ou *fallback eager* sem grafo) ocorre no meio da execução e corrompe a latência de cauda.
4. **Rampa de *Clock DVFS* e Térmica:** GPUs frias ficam em *P-states* ociosos ($210\text{ MHz}$) e fazem *boost* agressivamente até atingir equilíbrio térmico ($65\text{–}83^\circ\text{C}$). Executar $30\text{–}60\text{ s}$ de *warmup* sustentado estabiliza os *clocks* de núcleo/memória da GPU e as curvas de ventoinha.
5. **Higiene de *Prefix Cache* Após o *Warmup*:** Requisições de *warmup* frequentemente populam árvores do *Automatic Prefix Caching* (*APC*) ou *RadixAttention*! Se o seu *benchmark* avalia ***prefill* frio**, você precisa limpar o *prefix cache* após o *warmup* (ou desabilitar *APC*) ou garantir que requisições cronometradas carreguem prefixos criptográficos únicos não vistos durante o *warmup*.

---

## 3. Tráfego *Open-Loop* vs. *Closed-Loop* e *Coordinated Omission*

Mesmo engenheiros experientes caem em uma armadilha mais sutil: ***benchmarking closed-loop* multi-*worker***. Em `asyncio` no Python, um *loop* ingênuo `for _ in range(N): await send_request()` espera o servidor terminar antes de enviar a próxima requisição, o que esconde artificialmente atrasos de fila sempre que o servidor desacelera:

### 3.1 *Benchmarking Closed-Loop* e *Coordinated Omission*

Em um gerador de carga ***closed-loop***, $N$ *threads*/*corrotinas worker* fixas executam cada uma:
`enviar requisição -> aguardar resposta completa -> (tempo de pensamento opcional) -> enviar próxima requisição`.

Isso sofre de ***Coordinated Omission*** (uma distorção estatística cunhada por Gil Tene):
* Suponha que um sistema aberto de produção receba $\lambda = 20\text{ req/s}$ ($1$ requisição a cada $50\text{ ms}$).
* Em $t = 10,00\text{ s}$, o servidor de inferência sofre um travamento de $2.000\text{ ms}$ (ex.: um *prefill* de $64\text{K}$ *tokens* monopolizando computação, pausa de *GC* do Python ou tempestade de preempção de *KV*).
* **Em produção real (Mundo Aberto):** Usuários externos *não* pausam durante o travamento do servidor. Ao longo daqueles $2,0\text{ s}$, $20 \times 2,0 = \mathbf{40}$ novas requisições chegam e se empilham na fila! A Requisição #1 espera $2000\text{ ms}$; a Requisição #2 (chegando em $10,05\text{ s}$) espera $1950\text{ ms}$; a Requisição #3 espera $1900\text{ ms}$; e todas as 40 requisições sofrem atraso severo de fila que ondula mesmo *depois* de o travamento passar.
* **Em um *Benchmark Closed-Loop* ($N = 8$ *workers*):** Todos os 8 *workers* congelam dentro de `await response` em $t = 10,00\text{ s}$ e **param de enviar novas requisições** durante os $2\text{ s}$ de travamento! Apenas 8 requisições registram o travamento em vez de 40+, e zero *backlog* de fila se acumula. O *benchmark* **omite** exatamente as requisições cujo atraso de fila define a latência *P95*/*P99* em produção!

### 3.2 Processos de Chegada *Open-Loop Poisson* e em Rajadas

Um gerador de carga ***open-loop*** desacopla os **tempos de chegada das requisições** dos **tempos de conclusão do servidor**. Um escalonador independente pré-computa *timestamps* exatos de envio alvo $\{t_0, t_1, t_2, \dots\}$ e dispara tarefas assíncronas naqueles instantes exatos de relógio independentemente de quantas requisições anteriores ainda estejam em voo.

#### Processo Homogêneo de *Poisson* ($\lambda$ req/s)
Para chegadas aleatórias independentes sem memória à taxa média $\lambda$ requisições/segundo, os tempos entre chegadas $\Delta t_k = t_k - t_{k-1}$ seguem uma **distribuição Exponencial**:
$$\Delta t_k \sim \text{Exponential}(\lambda) \implies \Delta t_k = -\frac{\ln(1 - U_k)}{\lambda}, \quad U_k \sim \text{Uniform}(0, 1)$$
* Tempo médio entre chegadas: $\mathbb{E}[\Delta t] = 1/\lambda$, desvio padrão $\sigma = 1/\lambda$, **Coeficiente de Variação** $CV = \sigma / \mu = 1,0$.
* Ritmo fixo a taxa constante (`sleep(1 / lambda)`) tem $CV = 0$ e suaviza artificialmente microrrajadas, subestimando a variância de fila em aproximadamente $2\times$ (pela teoria de filas *M/D/1* vs. *M/M/1* de Pollaczek–Khinchine!).

#### Modelando Rajadas de Produção ($CV > 1$)
Tráfego real de APIs de *LLM* tem cauda mais pesada e mais rajadas do que *Poisson* puro ($CV \approx 1,5\text{–}4,0$ devido a *fan-outs* agênticos e *jobs batch*):
* **Entre-Chegadas *Gamma* / *Weibull*:** Parametrize a forma $k < 1$ para atingir $CV = 1/\sqrt{k} > 1$ controlado mantendo a exata mesma taxa média $\lambda$.
* ***Markov-Modulated Poisson Process* (*MMPP*):** Alterna entre uma taxa basal $\lambda_{\text{low}}$ e regimes de rajada $\lambda_{\text{high}}$ (ex.: $3\times$ a taxa média por janelas de $10\text{ s}$) para testar gatilhos de *autoscaling* e histerese de marcas d'água de *KV Cache*.
* ***Replay* de *Traces* com *Timestamp*:** Reproduza deltas de chegada normalizados de *traces* reais (ex.: *Azure LLM Inference Trace*, *BurstGPT*).

```python
# Escalonador de chegada Poisson open-loop (seed RNG determinística)
rng = np.random.default_rng(seed=42)
inter_arrivals = rng.exponential(scale=1.0 / rate_rps, size=num_requests)
scheduled_offsets = np.cumsum(inter_arrivals)
t_start = time.perf_counter()

async def dispatch_at(offset: float, req_payload: dict):
    delay = (t_start + offset) - time.perf_counter()
    if delay > 0:
        await asyncio.sleep(delay)
    t_scheduled = t_start + offset  # Ancorar latência ao tempo AGENDADO!
    await send_streaming_request(req_payload, t_scheduled)
```

> [!IMPORTANT]
> **Ancore a Latência em `t_scheduled`, Não em `t_actual_send`:** Se o *event loop* do cliente Python/Go atrasar levemente sob concorrência extrema, calcular `TTFT = t_first_token - t_actual_send` reintroduz *coordinated omission* no lado do cliente. Sempre registre a latência contra `t_scheduled = t_start + offset` (enquanto registra simultaneamente `client_dispatch_skew = t_actual_send - t_scheduled` e afirma $\text{P99 skew} < 5\text{ ms}$ para que saturação do cliente nunca se disfarce de latência do servidor).

---

## 4. Distribuições Realistas de *Datasets* vs. Tensores Sintéticos

Fazer *benchmarking* apenas com pares fixos `(input_len=512, output_len=128)` deturpa o comportamento real da *engine*:
* **Saídas Sincronizadas de *Batch*:** Comprimentos uniformes de saída fazem *batches* inteiros terminarem simultaneamente, alternando artificialmente entre picos puros de *prefill* e filas vazias de *decode*.
* **Fragmentação Oculta do *PagedAttention* e Preempção:** Saídas longas variáveis ($2\text{K–}8\text{K}$) misturadas com saídas curtas ($20\text{–}100$) testam a recuperação dinâmica de blocos *KV* e o fatiamento de orçamento de *tokens* do *chunked prefill*.
* **Controle de `ignore_eos`:** Ao comparar modelos quantizados *FP16* vs. *INT4*/*FP8* com parada natural em *EOS*, pequenos deslocamentos nos *logits* podem alterar o comprimento médio de saída em $\pm 15\%$ (um modelo pode escrever 180 *tokens* enquanto o outro escreve 210 *tokens*), distorcendo a latência *E2E* e o *throughput* total. Defina `ignore_eos=True` com comprimentos alvo de saída sorteados de uma distribuição empírica ao isolar ***throughput* puro de sistemas**, e teste *EOS* natural separadamente ao medir **eficiência de *tokens* no nível de tarefa**.

**Perfis Empíricos Padrão de Carga de Trabalho:**
1. ***ShareGPT* / *LMSYS-Chat-1M*:** Distribuição conversacional geral; *prompts* fortemente assimétricos à direita (mediana $\sim 150\text{–}300$ *tokens*, cauda $>4\text{K}$) e saídas variáveis (mediana $\sim 200$, cauda $>1,5\text{K}$).
2. ***LongBench* / *RULER* / *Needle-in-a-Haystack*:** *RAG* de contexto longo e sumarização ($8\text{K–}128\text{K}$ *tokens* de entrada, saídas curtas de $64\text{–}512$) estressando *FLOPs* de atenção $O(N^2)$ no *prefill*, interferência de *chunked prefill* no *ITL* e capacidade de memória *KV*.
3. ***Traces* Agênticos / de Código (*SWE-bench* / *BurstGPT*):** Alta sobreposição de *prefix-cache* ($80\%+$ de contexto compartilhado de sistema + repositório) pareada com saídas curtas em rajadas de chamadas de ferramentas ($30\text{–}150$ *tokens*).

---

## 5. *Checklist* de Isolamento de Ruído

Antes de atribuir uma aceleração de $5\%$ a um *kernel* ou *flag*, elimine variáveis de confusão de hardware e software:

* **Isolamento de *Prefix Cache*:** Ao fazer *benchmarking* de ***TTFT* de *prefill* frio**, desabilite explicitamente o *prefix caching* (`--no-enable-prefix-caching` no *vLLM*, `--disable-radix-cache` no *SGLang*) OU prefixe um *nonce* aleatório único de 16 *tokens* (*UUID* `req_id`) no índice 0 de cada *prompt* (quebrando *hashes* encadeados de blocos a partir do bloco 0). Inversamente, ao testar cargas de ***cache* quente**, reporte o `prefix_cache_hit_rate` exato junto ao *TTFT*.
* **Trave *Clocks* de GPU e *Persistence Mode*:** Elimine deriva de escalonamento dinâmico de tensão e frequência (*DVFS*) entre execuções:
  ```bash
  sudo nvidia-smi -pm 1                 # Habilitar persistence mode
  sudo nvidia-smi -lgc 1980,1980        # Travar clocks dos SMs em frequência sustentável estável
  sudo nvidia-smi -lmc 2619,2619        # Travar clocks de memória HBM (específico do SKU)
  ```
* **Auditoria de *Throttling* Térmico e de Energia:** Faça *polling* contínuo de `nvidia-smi dmon -s pct -d 1` (energia, *clocks*, temperatura, bits de motivo de *throttle*). Qualquer amostra mostrando `HW Thermal Slowdown` ou `SW Power Cap` invalida execuções comparativas de *throughput*.
* **Isolamento de CPU / *NUMA* e Cliente:** Execute o gerador de carga do *benchmark* em núcleos isolados de CPU (`taskset`) em um nó *NUMA* separado (ou *host* separado sobre 25/100GbE) das *threads* do escalonador Python e *workers NCCL* do servidor de inferência em GPU para que o *parsing* JSON/*SSE* do cliente nunca roube ciclos de CPU do escalonador.
* **Ruído de Fundo do SO:** Desabilite *cron jobs*, rotação de *logs*, atualizações automáticas de contêiner e *swap* do SO (`swapoff -a`) durante janelas de medição.

---

## 6. Definições Rigorosas de Latência e Percentis

Médias ($\mu$) ocultam catástrofes de latência de cauda. *Benchmarks* de produção reportam **P50 (mediana), P95, P99 (e P99.9 quando $N \ge 5.000$)** junto com ***CDFs* empíricas (*eCDFs*)** sobre uma amostra suficientemente grande ($N \ge 1.000$ requisições após o *warmup*).

Considere que uma requisição chegue no tempo agendado $t_{\text{sched}}$, receba seu primeiro bloco de *token* não vazio em $t_1$, *tokens* subsequentes em $t_2, \dots, t_{M}$ ($M = N_{\text{out}}$) e termine em $t_M$:

1. ***TTFT* (*Time to First Token*):**
   $$\text{TTFT} = t_1 - t_{\text{sched}}$$
   Engloba serialização do cliente + *ingress* de rede + **espera na fila do escalonador** + *prefill* do *prompt* + amostragem do primeiro *token* + retorno *SSE*. Sempre distinga *TTFT ponta a ponta no cliente* de *TTFT interno da engine* (que exclui rede e *overhead* do *API gateway*).
2. ***ITL* (*Inter-Token Latency*):**
   $$\text{ITL}_i = t_i - t_{i-1}, \quad \forall i \in \{2, \dots, M\}$$
   Captura **todo *jitter* de passo individual**. Se um *chunked prefill* longo trava requisições ativas de *decode* por $180\text{ ms}$ uma vez a cada $100$ *tokens*, **o *TPOT* dilui esse travamento na média**, enquanto **o *P99 ITL*** expõe o congelamento exato de $180\text{ ms}$ que usuários vivenciam como texto engasgando!
3. ***TPOT* (*Time Per Output Token*):**
   $$\text{TPOT} = \frac{t_M - t_1}{M - 1} = \frac{1}{M-1}\sum_{i=2}^{M} \text{ITL}_i$$
   Mede a cadência média de *decode* por requisição. Útil para dimensionamento de *throughput* de *SLA* ($\text{Taxa de Tokens do Usuário} = 1/\text{TPOT}$), mas estritamente cego a microtravamentos intra-requisição. *(Caso de borda: requisições com $M \le 1$ token de saída têm TPOT/ITL indefinidos e devem ser filtradas explicitamente com contagens registradas, nunca coagidas silenciosamente para zero.)*
4. **Latência *E2E* da Requisição:**
   $$L_{\text{E2E}} = t_M - t_{\text{sched}} = \text{TTFT} + \sum_{i=2}^{M} \text{ITL}_i$$

---

## 7. Fluxograma de *Harness* de *Benchmark Open-Loop* Cientificamente Válido

```mermaid
flowchart TD
    Config["Config Fixada (Seed, Taxa Lambda, Dataset, SLA)"] --> Isolate["Isolamento de Ruído (Travar Clocks GPU, Desabilitar Swap, Taskset Cliente)"]
    Isolate --> Warmup["Fase de Warmup (JIT/Triton + Alocador CUDA + CUDA Graphs + Rampa Térmica)"]
    Warmup --> CacheReset{"Teste de Prefill Frio?"}
    CacheReset -->|"Sim"| Flush["Desabilitar Prefix Cache ou Prefixar Nonce Único"]
    CacheReset -->|"Não"| KeepCache["Manter Estado de Prefixo Quente + Registrar Hit Rate"]
    Flush --> Poisson["Escalonador Open-Loop (t_k = cumsum(Exp(1/Lambda)))"]
    KeepCache --> Poisson
    Poisson --> AsyncPool["Pool Assíncrono Cliente HTTP/gRPC (Rastrear client_dispatch_skew)"]
    AsyncPool --> Telemetry["Timestamps por Requisição e por Token -> JSONL Imutável"]
    Telemetry --> Agg["Agregador Estatístico (P50 / P95 / P99 TTFT, ITL, TPOT, E2E + Bootstrap CI)"]
```

---

## 8. *Coordinated Omission Closed-Loop* vs. Sequência *Open-Loop Poisson*

```mermaid
sequenceDiagram
    participant Gen as "Gerador de Carga"
    participant Queue as "Fila de Requisições do Servidor"
    participant GPU as "Inference Engine (GPU)"

    Note over Gen,GPU: Closed-Loop Falho (N=2 workers) durante Travamento GPU de 1000ms
    Gen->>Queue: "Req 1 e Req 2 enviadas em t=0ms"
    Queue->>GPU: "Executar Req 1 e Req 2"
    Note over GPU: "Servidor trava 1000ms (JIT / Prefill Longo / GC)"
    Note over Gen: "Workers bloqueados esperando - ZERO novas requisições geradas!"
    GPU-->>Gen: "Req 1 e Req 2 terminam em t=1050ms"
    Gen->>Queue: "Req 3 e Req 4 enviadas em t=1050ms (Fila vazia, P99 falso baixo)"

    Note over Gen,GPU: Open-Loop Poisson Cientificamente Válido (Lambda = 20 req/s)
    Gen->>Queue: "t=0ms: Req 1 | t=42ms: Req 2"
    Note over GPU: "Servidor trava 1000ms"
    Gen->>Queue: "t=95ms..t=980ms: Req 3..Req 21 continuam chegando no prazo!"
    Note over Queue: "Profundidade da fila cresce para 20+ requisições pendentes"
    GPU-->>Gen: "Travamento passa em t=1000ms -> drena requisições na fila"
    Note over Gen: "Req 3..Req 21 registram atraso real de fila (P99 TTFT > 900ms capturado)"
```

---

## Navegação

* **Anterior:** [← 02 — Arquiteturas *Hybrid Cloud-Edge*](./02-hybrid-cloud-edge-architectures.md)
* **Subir:** [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md)
* **Próximo:** [04 — Análise de Fronteira de *Pareto* →](./04-pareto-frontier-analysis.md)
