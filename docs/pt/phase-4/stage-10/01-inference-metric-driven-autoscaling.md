# 01. *Autoscaling* Orientado a Métricas de Inferência

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | **Tópico 01 de 05** | [Próximo: Mitigação de *Cold Start* →](./02-cold-start-mitigation.md)

---

O *autoscaling* adiciona ou remove servidores computacionais automaticamente conforme a demanda de usuários sobe e desce, mantendo as aplicações rápidas sem desperdiçar dinheiro. Regras padrão de escalonamento para servidores web falham para *Large Language Models* (*LLMs*) porque servidores de IA ficam sobrecarregados de maneiras que monitores tradicionais de CPU e memória não conseguem enxergar — exigindo sinais especializados cientes de IA e controles cuidadosos de temporização.

## Conceitos e Terminologia Fundamentais

Cada termo técnico, métrica e componente de sistema usado neste documento é definido abaixo em ordem de dependência, de modo que cada conceito se apoie apenas em linguagem simples ou em termos definidos anteriormente:

### A. Fundamentos de Inferência de *LLMs* e Hardware de GPU
* ***Token*:** A unidade básica de texto processada por um *LLM* (aproximadamente 3–4 caracteres ou 0,75 palavras em inglês). O texto é convertido em IDs numéricos de *tokens* (**tokenização**) antes do processamento e convertido de volta para texto legível (**detokenização**) depois.
* **Pesos ($P$ parâmetros):** Os valores numéricos aprendidos que compõem um modelo treinado de IA. Um modelo "70B" possui 70 bilhões de parâmetros.
* ***FP16* e *FP8* (Ponto Flutuante de 16 bits / 8 bits):** Formatos numéricos compactos usados para armazenar pesos e executar operações matemáticas. *FP16* usa 2 bytes por número; *FP8* usa 1 byte por número, reduzindo o tamanho em memória pela metade e dobrando a velocidade matemática.
* ***GPU* (*Graphics Processing Unit*), *SM* (*Streaming Multiprocessor*) e *Tensor Core*:** Um processador especializado construído para matemática massivamente paralela. Um *SM* é um único bloco computacional dentro da GPU (uma H100 possui 132 *SMs*), e os ***Tensor Cores*** são circuitos de hardware dedicados dentro de cada *SM* que multiplicam matrizes em altíssima velocidade.
* ***FLOP* / *GFLOPs* / *TFLOPS*:** Uma **Operação de Ponto Flutuante** (*Floating-Point Operation*) é um passo aritmético (como multiplicar ou somar dois números decimais). *GFLOPs* = bilhões ($10^9$) de operações; *TFLOPS* = trilhões ($10^{12}$) de operações por segundo.
* ***CUDA* e *CUDA Kernel*:** A plataforma de programação da NVIDIA para GPUs. Um ***CUDA kernel*** é uma única função paralela executada nos *SMs* da GPU. A **captura de *CUDA Graph*** registra uma sequência fixa de disparos de *kernels* na inicialização para que a CPU possa reproduzi-los em uma única chamada com *overhead* mínimo.
* ***VRAM* e *HBM* / *HBM3* (*High Bandwidth Memory*):** *VRAM* (*Video RAM*) é a memória dedicada de alta velocidade soldada no pacote da GPU. *HBM3* é uma variante empilhada de alta velocidade da *VRAM* (ex.: 80 GB a 3,35 TB/s em uma H100 SXM).
* ***PCIe* (*Peripheral Component Interconnect Express*):** O barramento de expansão de alta velocidade que conecta a CPU do *host* e a RAM do sistema às GPUs, unidades de armazenamento e placas de rede.
* ***Prefill* vs. *Decode*:** A geração de um *LLM* acontece em duas fases distintas:
  * ***Prefill*:** Processamento de todo o *prompt* de entrada do usuário em paralelo para produzir o primeiro *token* de saída. Esta fase é ***compute-bound*** (limitada pelos *FLOPs* dos *Tensor Cores*).
  * ***Decode*:** Geração dos *tokens* de saída subsequentes um de cada vez, sequencialmente. Cada passo lê todos os pesos do modelo da *HBM*, tornando o *decode* ***memory-bandwidth-bound*** (limitado pela velocidade de transferência da *HBM* e não pela velocidade matemática).
* ***Batch Size* ($B$) e *GEMV*:** *Batch size* é o número de requisições de usuários processadas juntas em um único passo da GPU. Em `batch = 1`, o *decode* executa ***GEMV* (*General Matrix-Vector Multiplication*)**, lendo todo o modelo da *HBM* apenas para produzir um *token*.
* ***MFU* (*Model FLOPs Utilization*) e *MBU* (*Model Bandwidth Utilization*):** *MFU* é a porcentagem da velocidade matemática teórica de pico da GPU (*TFLOPS*) realmente utilizada. *MBU* é a porcentagem da largura de banda de pico da memória *HBM* (TB/s) realmente utilizada.
* ***KV Cache* (*Key-Value Cache*):** Um *buffer* de memória na *VRAM* que armazena dados intermediários de atenção de *tokens* anteriores para que o modelo não precise recomputar todo o histórico da conversa a cada passo de *decode*.
* ***LLM Serving Engine* (*vLLM*, *SGLang*, *TensorRT-LLM*):** Software de servidor especializado que executa *LLMs* em GPUs. ***Continuous Batching*** é uma técnica de escalonamento dentro dessas *engines* que adiciona novas requisições e remove requisições finalizadas a cada passo individual de *token*, em vez de esperar um *batch* inteiro terminar.
* ***PagedAttention*, *RadixAttention* e *Automatic Prefix Caching* (*APC*):** Técnicas de gerenciamento de memória dentro das *serving engines*. O ***PagedAttention*** (vLLM) divide o *KV Cache* em pequenos blocos de tamanho fixo (ex.: 16 *tokens*/bloco) para eliminar desperdício de *VRAM*. O ***RadixAttention*** (SGLang) e o ***APC*** armazenam prefixos compartilhados de *prompts* (como longas instruções de sistema) em uma árvore de blocos reutilizável para que prefixos repetidos não precisem ser recomputados.
* ***Preemption*, *Recomputation* e *Swapping*:** Quando uma *engine* fica sem blocos livres no *KV Cache* no meio da geração, a ***preemption*** pausa requisições ativas e libera seus blocos — descartando os dados de *KV* para ***recomputation*** posterior ou realizando ***swapping*** (cópia) via *PCIe* para a RAM mais lenta do *host*.

### B. Telemetria de GPU e Por que Métricas Ingênuas Enganam
* ***NVML* (`nvidia-smi`) e *DCGM* (*Data Center GPU Manager*):** Ferramentas da NVIDIA que reportam saúde da GPU e contadores de hardware.
  * **`GPU-Util` (`DCGM_FI_DEV_GPU_UTIL`):** Mede apenas a *porcentagem de tempo em que pelo menos um CUDA kernel estava executando* — não quão ocupados estão os *Tensor Cores*. Um *kernel* travado esperando memória (*memory-bound*) ainda reporta ~100%.
  * **`DCGM_FI_DEV_SM_ACTIVE` e `DCGM_FI_DEV_PIPE_TENSOR_ACTIVE`:** Contadores de hardware mais profundos que medem a fração de *SMs* ativos ou a atividade do *pipeline* dos *Tensor Cores*.
  * **`DCGM_FI_DEV_FB_USED`:** Memória total de *framebuffer* da *VRAM* alocada na GPU. Como as *serving engines* pré-alocam um bloco estático de `gpu_memory_utilization` (ex.: 90% da *VRAM*) na inicialização para o *KV Cache*, `FB_USED` permanece fixo em 90% esteja o servidor ocioso ou sobrecarregado.
* ***ZMQ* / *Ray IPC*:** Bibliotecas de Comunicação Entre Processos (*Inter-Process Communication*) usadas por *serving engines* em Python/C++ para trocar mensagens entre o servidor HTTP e os processos *worker* de GPU.

### C. Métricas de Latência de Inferência, *Throughput* e *SLO*
* ***TTFT* (*Time to First Token*):** O tempo total desde a chegada de uma requisição até a produção do primeiro *token* de saída.
* ***ITL* (*Inter-Token Latency*) / *TPOT* (*Time Per Output Token*):** O atraso de tempo entre cada *token* de saída consecutivo durante o *streaming*.
* ***SSE* (*Server-Sent Events*):** Um protocolo de *streaming* HTTP usado para enviar *tokens* de saída aos clientes um a um conforme são gerados.
* ***QPS* e *P99*:** *QPS* (*Queries Per Second*) é a taxa de chegada de requisições; *P99* é a latência no 99º percentil (o limiar abaixo do qual 99% das requisições terminam).
* ***SLA* / *SLO*, *Error Budget* e *Burn Rate*:** Um *SLA* (*Service Level Agreement*) ou *SLO* (*Service Level Objective*) é uma meta de confiabilidade (ex.: "99% das requisições têm $\text{TTFT} \le 500\text{ ms}$"). O ***error budget*** é a taxa de falhas permitida ($1 - 0,99 = 1\%$). A ***burn rate*** mede quão rápido esse orçamento está sendo consumido em relação à meta (uma *burn rate* de `6.0` significa que os erros estão ocorrendo 6× mais rápido do que o permitido).
* **Sinais `/metrics` da *Engine*:** Contadores no nível da aplicação expostos por *vLLM*/*SGLang*:
  * **`num_requests_waiting` (`vllm:num_requests_waiting` / `sglang:num_queue_reqs`):** Requisições na fila aguardando blocos de *KV Cache* ou orçamento de *prefill* (`max_num_batched_tokens`).
  * **`num_requests_running`:** Requisições atualmente ativas no *batch* de *decode*.
  * **`gpu_cache_usage_perc`:** Fração dos blocos lógicos do *PagedAttention* *KV* atualmente ocupados (diferentemente de `FB_USED` estático, isso reflete a pressão real de memória).

### D. Kubernetes, Monitoramento e Teoria de Controle de *Autoscaling*
* **Microsserviços *Stateless* (*REST API*, *gRPC*):** Serviços web tradicionais que não retêm memória por requisição entre chamadas e escalam de forma limpa com CPU ou RAM.
* **Primitivas do Kubernetes:**
  * ***Pod*, *Deployment* e *ReplicaSet*:** Um *Pod* é a menor unidade implantável no Kubernetes (um ou mais contêineres); um *ReplicaSet* mantém uma contagem alvo de *pods* idênticos; um *Deployment* gerencia atualizações de *ReplicaSets*.
  * **`kubelet`, `kube-scheduler` e `cAdvisor`:** `kubelet` é o agente do nó que executa *pods*; `kube-scheduler` atribui *pods* pendentes aos nós; `cAdvisor` coleta uso de CPU/RAM dos contêineres (`cpu_usage_seconds_total / cpu_quota`, `container_memory_working_set_bytes`).
  * ***CRD* (*Custom Resource Definition*):** Um mecanismo de extensão que adiciona novos tipos de objetos à API do Kubernetes.
  * ***Karpenter* / *Cluster Autoscaler* e *Device Plugin* `nvidia.com/gpu`:** *Autoscalers* no nível de nó que provisionam novas máquinas virtuais de GPU na nuvem (ex.: AWS `g6e` ou `p5`) sempre que *pods* ficam presos em `Pending` aguardando GPUs registradas pelo *device plugin* da NVIDIA.
  * ***AI Gateway* / *Load Balancer* *Envoy*:** Um *proxy* reverso inteligente que roteia requisições recebidas para *pods* saudáveis usando estratégias de **menor fila** (*least-queue*) ou **cientes de prefixo** (*prefix-aware*).
* ***Prometheus*, *VictoriaMetrics*, *PromQL* e *Recording Rules*:** Bancos de dados de monitoramento em séries temporais que fazem ***scrape*** (coleta periódica) de *endpoints* `/metrics` em um `scrape_interval` fixo (ex.: 5 segundos). *PromQL* é a linguagem de consulta usada para agregar essas métricas, e *recording rules* pré-computam expressões *PromQL* complexas.
* **Kubernetes *HPA* (*Horizontal Pod Autoscaler*):** O controlador nativo que escala contagens de *pods* usando CPU/RAM nativas (`metrics.k8s.io`) ou métricas externas (`external.metrics.k8s.io`).
* ***KEDA* (*Kubernetes Event-Driven Autoscaling*):** Um complemento (`keda-operator` + `keda-metrics-apiserver`) configurado via um *CRD* `ScaledObject` que alimenta consultas *PromQL* no *HPA* e adiciona ***scale-to-zero*** (`0 <-> 1` réplicas, opcionalmente acionado pelo ***KEDA HTTP Add-on***).
* **Salvaguardas de Teoria de Controle:**
  * ***Dilution Trap* (Armadilha de Diluição):** Quando um *pod* recém-inicializado entra com carga `0%`, uma métrica `avg()` entre os *pods* cai subitamente, enganando o *HPA* para pensar que a carga diminuiu e reduzindo a escala prematuramente.
  * **Janela de Estabilização (`stabilizationWindowSeconds`) e Histerese (*Schmitt Trigger*):** Um período de espera e projeto assimétrico de limiares (*scale-out* rápido, *scale-in* lento) com uma ***deadband*** (zona de retenção) para evitar ***flapping*** rápido de subida/descida e *thrashing* do *KV Cache*.
  * **`pod-deletion-cost` e `preStop`:** Uma anotação do Kubernetes (`controller.kubernetes.io/pod-deletion-cost`) que informa ao *ReplicaSet* qual *pod* remover primeiro durante o *scale-in* (menor custo primeiro), em conjunto com um *hook* de ciclo de vida **`preStop`** para drenar *streams* ativos graciosamente.

---

## 1. Por que Métricas Tradicionais de Infraestrutura Falham Completamente para *LLMs*

Em microsserviços *stateless* convencionais (*APIs REST*, *workers gRPC*), o *Horizontal Pod Autoscaler* (*HPA*) do Kubernetes depende da **utilização de CPU** do *host*/contêiner (`cpu_usage_seconds_total / cpu_quota`) ou do ***working set* de memória** (`container_memory_working_set_bytes`) para inferir saturação. Aplicar esses sinais — ou telemetria ingênua de GPU vinda do `nvidia-smi` / *DCGM* — a *LLM serving engines* (*vLLM*, *SGLang*, *TensorRT-LLM*) causa erros catastróficos de escalonamento: *pods* ou escalam para fora permanentemente sob tráfego trivial ou falham em escalar para fora enquanto requisições sofrem *timeout* em filas. Para um cientista de dados acostumado a ver `100%` de utilização no `nvidia-smi` durante um treino em PyTorch e assumir que a GPU está fazendo o máximo de matemática, a inferência se comporta de maneira completamente diferente porque a geração de uma única sequência é limitada pela largura de banda de memória e não pelo *throughput* aritmético.

### 1.1 A Ilusão do `GPU-Util` (`NVML utilization.gpu`)

A métrica `GPU-Util` da *NVIDIA Management Library* (*NVML*, exportada pelo *DCGM* como `DCGM_FI_DEV_GPU_UTIL`) **não** mede saturação computacional, ocupação de *Tensor Cores* ou eficiência de *FLOPs*. Ela mede uma única amostra binária: *a porcentagem de tempo durante a última janela de amostragem (tipicamente 166 ms a 1 s) em que pelo menos um CUDA kernel estava executando em pelo menos um Streaming Multiprocessor (SM)*.

Considere uma **NVIDIA H100 SXM** (989 TFLOPS FP16 / 1.979 TFLOPS FP8, 3,35 TB/s de largura de banda HBM3) servindo um modelo **70B FP8** (70 GB de pesos) em *decode* com **`batch = 1`**:

* ***FLOPs* por *token*:** $\approx 2 \times P = 140\text{ GFLOPs}$.
* **Tráfego *HBM* por *token*:** Ler 70 GB de pesos (+ pequeno *KV Cache*) a 3,35 TB/s com ~75% de *MBU* leva:
  $$t_{\text{step}} \approx \frac{70\text{ GB}}{3.35\text{ TB/s} \times 0.75} \approx 27.9\text{ ms}$$
* **Utilização Efetiva de Computação (*MFU*):**
  $$\text{MFU} = \frac{140\text{ GFLOPs} / 0.0279\text{ s}}{1,979,000\text{ GFLOP/s}} = \frac{5.02\text{ TFLOP/s}}{1,979\text{ TFLOP/s}} \approx 0.25\%$$
* **`GPU-Util` reportado:** Como os *kernels* de multiplicação matriz-vetor (`GEMV`) ficam continuamente travados aguardando transações de memória *HBM* durante todos os 27,9 ms de cada iteração de *token*, um *kernel* está ativo na GPU **98–100% do tempo**.

Assim, **um único *stream* `batch=1` crava `GPU-Util` em ~100% enquanto 99,75% da capacidade de *FLOPs* dos *Tensor Cores* fica ociosa**. Por outro lado, em *decode* `batch=64`, `GPU-Util` ainda marca ~100%, mas o *throughput* aumenta quase 60×! Um *HPA* configurado para escalar em `GPU-Util > 70%` escalará até `maxReplicas` assim que um único usuário enviar um *prompt*, queimando orçamento massivo de GPU enquanto atende quase zero carga.

```text
Batch = 1  Decode:  [Tensor Cores: 0.25% ocupados] [Barramento HBM: 75% ocupado] ---> NVML GPU-Util = 99%
Batch = 64 Decode:  [Tensor Cores:  16% ocupados]  [Barramento HBM: 85% ocupado] ---> NVML GPU-Util = 100%
Prefill (4K tok):   [Tensor Cores:  55% ocupados]  [Barramento HBM: 30% ocupado] ---> NVML GPU-Util = 100%
```

Mesmo métricas mais profundas do *DCGM* como `DCGM_FI_DEV_SM_ACTIVE` ou `DCGM_FI_DEV_PIPE_TENSOR_ACTIVE` falham como gatilhos isolados de *autoscaling*:
* `SM_ACTIVE` ainda satura durante o *decode* limitado por memória (`batch=1` lança blocos em todos os 132 *SMs* da H100 para redução paralela).
* `PIPE_TENSOR_ACTIVE` dispara durante o *prefill* limitado por computação (`40–70%`) e cai perto de zero (`<5%`) durante o *decode* — o que significa que um *pod* completamente sem memória de *KV Cache* executando 100 *streams* concorrentes de *decode* reporta *baixa* utilização de *Tensor Cores*!

### 1.2 Pré-Alocação Estática de *VRAM* Derrota Métricas de Memória

*Serving engines* modernas implementam ***PagedAttention*** (vLLM) ou ***RadixAttention*** (SGLang). Na inicialização do processo, a *engine* mede a *VRAM* livre da GPU após carregar os pesos do modelo e os contextos *CUDA*, e então **aloca imediatamente um único bloco monolítico de *KV Cache*** cobrindo `gpu_memory_utilization` (tipicamente `0.90`, ou seja, 90% da *VRAM* total).

Para uma H100 de 80 GB executando um modelo de 35 GB com `gpu_memory_utilization = 0.90`:
* **Com 0 requisições concorrentes (completamente ocioso):** `DCGM_FI_DEV_FB_USED` = **72,0 GB (90%)**.
* **Com 100 requisições concorrentes (*KV Cache* 99% cheio, requisições falhando/sofrendo preempção):** `DCGM_FI_DEV_FB_USED` = **72,0 GB (90%)**.

Para o `kubelet` do Kubernetes, o `cAdvisor` e o *exporter* do *DCGM*, a utilização de memória da GPU é uma linha reta em 90% do nascimento ao encerramento.

### 1.3 Utilização de CPU do *Host* é Desacoplada da Saturação da GPU

O escalonador em Python/C++ e o servidor de API HTTP da *serving engine* consomem tipicamente 1–3 núcleos de CPU do *host* para *parsing* de requisições, tokenização, detokenização e *IPC* via *ZMQ*/*Ray*. Quer a GPU esteja executando 1 requisição de *decode* ou 150 requisições concorrentes de *decode*, a CPU do *host* permanece relativamente baixa (ex.: 15–35% de um limite de 8 núcleos do *pod*), a menos que a própria tokenização vire gargalo em *prompts* ultra-longos. Pior: se uma requisição trava esperando blocos *KV* na fila interna da *engine*, a utilização de CPU cai para perto de 0% — fazendo um *HPA* baseado em CPU **reduzir a escala** (*scale down*) exatamente quando o sistema está sobrecarregado!

| Fonte da Métrica | Valor Reportado Ocioso | Valor Reportado em `batch=1` | Valor Reportado na Saturação de *KV* (Sobrecarregado) | Veredicto para *HPA* de *LLM* |
| :--- | :--- | :--- | :--- | :--- |
| **NVML `GPU-Util`** | 0% | 95–100% | 100% | **Inútil** (satura em `batch=1`) |
| **DCGM `FB_USED` (VRAM)** | 90% | 90% | 90% | **Inútil** (pré-alocação estática de bloco) |
| **DCGM `TENSOR_ACTIVE`** | 0% | < 2% | ~5% (*decode*) / 60% (*prefill*) | **Enganosa** (cega ao esgotamento de *KV*) |
| **Utilização de CPU do *Pod*** | ~5% | ~12% | ~15–25% (cai quando travado) | **Perigosa** (reduz escala sob travamento da fila) |

---

## 2. Sinais Reais de *Autoscaling* no Nível de Inferência

Um *autoscaling* eficaz de *LLMs* exige coletar **telemetria na camada de aplicação** diretamente do *endpoint* `/metrics` do Prometheus da *serving engine*, pois apenas o gerenciador de blocos e o escalonador de *continuous batching* da *engine* conhecem a verdadeira capacidade restante (assim como `nvidia-smi` não consegue ver quão cheia está uma `queue.Queue` em Python ou um *pool* de tensores PyTorch).

### 2.1 Profundidade da Fila de Requisições e *Tokens* de *Prefill* na Fila

O principal indicador antecedente de sobrecarga é a fila de espera:
* **`vllm:num_requests_waiting`** (ou `sglang:num_queue_reqs` no SGLang): Contagem inteira de requisições admitidas via HTTP que **ainda não foram escalonadas** para o *batch* ativo `RUNNING` por falta de blocos no *KV Cache* ou por limites de orçamento de *tokens* de *prefill* (`max_num_batched_tokens`).
* **Por que a contagem de requisições sozinha tem um ponto cego (*Tokens* Aguardando *Prefill*):** Uma requisição na fila com 64.000 *tokens* exige aproximadamente $500\times$ mais computação de *prefill* (e $>500\times$ mais trabalho quadrático de atenção) e $500\times$ mais blocos de *KV Cache* do que um turno de *chat* de 128 *tokens*.
  * Sinal melhor: **Total de *tokens* de *prefill* na fila** ($\sum_{r \in \text{WAITING}} L_{\text{prompt}}(r)$) exportado via um *gauge* customizado de *gateway*/*sidecar* ou métrica de *tokens* em fila da *engine*.
  * Quando `num_requests_waiting > 0`, **o *TTFT* de cada requisição recebida aumenta estritamente pelo tempo total de esvaziamento da fila**.

### 2.2 Saturação de Blocos do *KV Cache* (`gpu_cache_usage_perc`)

Diferentemente de `FB_USED`, a *engine* rastreia a ocupação lógica da tabela de blocos pré-alocada do *PagedAttention*:
$$\text{gpu\_cache\_usage\_perc} = \frac{N_{\text{blocks\_allocated\_or\_pinned}}}{N_{\text{blocks\_total}}}$$
*(Observação: Com Automatic Prefix Caching habilitado, blocos de prefixo em cache não referenciados são passíveis de despejo e não devem contar como pressão de alocação rígida; engines expõem uso de blocos ativos/não-despejáveis ou distinguem blocos em cache vs. ativos).*

**O Abismo da Saturação de *KV* (Por que escalar em 95% já é tarde demais):**
1. Suponha que uma réplica tenha 10.000 blocos *KV* (16 *tokens*/bloco = capacidade de 160.000 *tokens*) e esteja em **85% de utilização** (8.500 blocos em uso por 40 sequências ativas de *decode*).
2. Cada sequência gera ~50 *tokens*/s, consumindo $\sim 3,1\text{ blocos/s}$ por sequência $\implies 124\text{ blocos/s}$ de crescimento agregado de *KV* ao longo do *batch* ativo!
3. Os 1.500 blocos restantes enchem em **12 segundos** — mesmo com zero novas chegadas.
4. Assim que `free_blocks == 0`, o escalonador executa ***preemption***: ele despeja as sequências `RUNNING` que chegaram mais recentemente, liberando seus blocos *KV* (descartando seu *KV Cache* para ***recomputation*** posterior ou realizando ***swapping*** dos blocos via *PCIe* para a RAM do *host*). Ambas as respostas disparam o *TTFT* e o *ITL* de cauda em 5×–20×, e requisições em *swap* consomem largura de banda *PCIe* que trava o restante do *batch*.

Portanto, **os limiares-alvo de `gpu_cache_usage_perc` devem ficar em torno de `0.65–0.75`** para deixar um *buffer* estrutural para expansão de *decode* em voo e atraso de provisionamento de *cold start*.

### 2.3 Concorrência Ativa de *Batch* e *Throughput* de *Tokens*

* **`vllm:num_requests_running`**: Número de sequências compartilhando ativamente o passo de *decode*. Útil como proteção secundária quando *prompts* são curtos (de modo que o *KV Cache* fica abaixo de 30%, mas `B = 256` começa a degradar o *ITL* devido ao *overhead* de computação/atenção).
* **Taxa de Geração de *Tokens* vs. *Prefill***: `rate(vllm:generation_tokens_total[1m])` e `rate(vllm:prompt_tokens_total[1m])`. Comparar a taxa de chegada de *tokens* contra o *throughput* máximo sustentável da réplica fornece dimensionamento preditivo de capacidade.

### 2.4 Taxas de Consumo (*Burn Rates*) de *Error-Budget* de *SLO* (*TTFT* e *ITL*)

Profundidade de fila e uso de *KV* são métricas ***proxy***; o contrato de negócio é a latência:
* ***TTFT* (*Time to First Token*):** `vllm:time_to_first_token_seconds_bucket`
* ***ITL* / *TPOT* (*Inter-Token Latency*):** `vllm:time_per_output_token_seconds_bucket`

Em vez de escalar sobre a latência *P99* bruta (que é ruidosa sob baixo *QPS* — 1 requisição lenta em 5 faz o *P99* disparar), sistemas *FinOps* em produção computam a ***burn rate* de *SLO* multi-janela**:

$$\text{ErrorRate}(W) = 1 - \frac{\sum_{\text{pod}} \text{increase}(\text{ttft\_bucket}\{\text{le}="0.5"\}[W])}{\sum_{\text{pod}} \text{increase}(\text{ttft\_count}[W])}$$

$$\text{BurnRate}(W) = \frac{\text{ErrorRate}(W)}{1 - \text{SLO}_{\text{target}}}$$

Por exemplo, se o *SLA* garante que **99,0% das requisições alcancem $\text{TTFT} \le 500\text{ ms}$** ($\text{error budget} = 1 - 0,99 = 0,01$), e ao longo de uma janela de 2 minutos 6% das requisições excederem 500 ms, a *burn rate* é $\frac{0,06}{0,01} = 6,0$. Escalar quando $\text{BurnRate}(2\text{m}) > 3,0$ captura cenários em que o *KV Cache* parece saudável (ex.: 55%) e a profundidade da fila é pequena, mas *prefills* de contexto longo estão violando *SLOs* de *TTFT* devido à saturação computacional.

---

## 3. *Autoscaling* via *KEDA* (*Kubernetes Event-Driven Autoscaling*)

O *HPA* nativo do Kubernetes entende apenas CPU/Memória (`metrics.k8s.io`) nativamente; métricas customizadas/externas exigem implantar um adaptador de métricas. O ***KEDA*** resolve isso de forma limpa atuando tanto como coletor/avaliador de métricas quanto como servidor de métricas externas (`external.metrics.k8s.io`) que controla um *HPA* subjacente do Kubernetes — enquanto adiciona suporte a ***scale-to-zero* (`0 -> N` e `N -> 0`)** que o *HPA* puro não possui (`minReplicas >= 1`).

### 3.1 Arquitetura de Componentes e Malha de Controle do *KEDA*

1. ***Endpoint* `/metrics` da *Engine*:** Cada *pod* *vLLM*/*SGLang* expõe métricas do Prometheus na porta `8000`.
2. **Prometheus / VictoriaMetrics:** Faz *scrape* dos *pods* a cada 5–10 s (`scrape_interval: 5s` — intervalos padrão de *scrape* de 30–60 s são lentos demais para tráfego em rajadas de *LLMs*).
3. **Operador *KEDA* (`keda-operator`):** Observa *CRDs* `ScaledObject`. A cada `pollingInterval` (ex.: `10s`), ele decide a ativação (`0 <-> 1` réplicas via *HTTP add-on* ou sinal de despertar do *gateway*) e registra um objeto *HPA* para `1 <-> maxReplicas`.
4. **KEDA Metrics APIServer (`keda-metrics-apiserver`):** Serve resultados de consultas *PromQL* do Prometheus para o *loop* de *HPA* do `kube-controller-manager` do Kubernetes (que executa a cada `--horizontal-pod-autoscaler-sync-period`, padrão `15s`).
5. **`kube-scheduler` e *Karpenter* / *Cluster Autoscaler*:** Quando o *HPA* aumenta `spec.replicas`, novos objetos `Pod` entram em `Pending` (`Insufficient nvidia.com/gpu`), acionando o *Karpenter* para provisionar nós de GPU.

### 3.2 Especificação `ScaledObject` do *KEDA* em Produção

Abaixo está um `ScaledObject` multi-sinal combinando **pressão de *KV Cache***, **pressão de *prefill* em fila** e ***burn rate* de *SLO* de *TTFT***:

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: llama3-70b-autoscaler
  namespace: inference
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: vllm-llama3-70b
  pollingInterval: 10          # KEDA verifica ativação e expõe métricas a cada 10s
  cooldownPeriod: 300          # Aguarda 5 min antes de scale-in 1 -> 0
  minReplicaCount: 1           # Defina como 0 apenas com KEDA HTTP Add-on / cold-start < 20s
  maxReplicaCount: 16
  fallback:
    failureThreshold: 3
    replicas: 4                # Contagem de réplicas fail-safe caso Prometheus fique inacessível
  advanced:
    restoreToOriginalReplicaCount: false
    horizontalPodAutoscalerConfig:
      behavior:
        scaleUp:
          stabilizationWindowSeconds: 15
          policies:
            - type: Percent
              value: 100       # Permite dobrar a frota rapidamente durante rajadas
              periodSeconds: 30
            - type: Pods
              value: 4         # Ou adicionar até 4 réplicas a cada 30s
              periodSeconds: 30
          selectPolicy: Max
        scaleDown:
          stabilizationWindowSeconds: 420   # Histerese de 7 minutos contra flapping
          policies:
            - type: Pods
              value: 1         # Drena no máximo 1 réplica a cada 120s
              periodSeconds: 120
          selectPolicy: Min
  triggers:
    # Sinal 1: Saturação de KV Cache do PagedAttention (alvo <= 70% por pod)
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_kv_cache_usage_avg
        query: |
          avg(vllm:gpu_cache_usage_perc{namespace="inference", deployment="vllm-llama3-70b"})
        threshold: "0.70"
        activationThreshold: "0.05"
    # Sinal 2: Profundidade da Fila de Requisições em Espera (alvo <= 2 reqs em espera por pod)
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_num_requests_waiting_avg
        query: |
          avg(vllm:num_requests_waiting{namespace="inference", deployment="vllm-llama3-70b"})
        threshold: "2"
    # Sinal 3: Burn Rate do SLO de 500ms de TTFT (SLO 99% -> error budget 0.01)
    - type: prometheus
      metadata:
        serverAddress: http://prometheus-operated.monitoring.svc:9090
        metricName: vllm_ttft_slo_burn_rate
        query: |
          (
            1 - (
              sum(rate(vllm:time_to_first_token_seconds_bucket{deployment="vllm-llama3-70b",le="0.5"}[2m]))
              / clamp_min(sum(rate(vllm:time_to_first_token_seconds_count{deployment="vllm-llama3-70b"}[2m])), 0.001)
            )
          ) / 0.01
        threshold: "3.0"
```

### 3.3 Matemática de Escalonamento do *HPA* e a "Armadilha de Diluição" (*Dilution Trap*)

Para cada gatilho, o *HPA* do Kubernetes calcula:
$$\text{desiredReplicas}_i = \left\lceil \text{currentReadyReplicas} \times \frac{\text{currentMetricValue}_i}{\text{desiredThreshold}_i} \right\rceil$$
E seleciona $\max_i(\text{desiredReplicas}_i)$ entre todos os gatilhos.

**Caso de Borda — A Armadilha de Oscilação por Diluição de Métrica:**
Suponha `currentReadyReplicas = 2`, ambos os *pods* têm `gpu_cache_usage_perc = 0.85`, e `threshold = 0.70`:
$$\text{desiredReplicas} = \left\lceil 2 \times \frac{0.85}{0.70} \right\rceil = \lceil 2.43 \rceil = 3$$
Agora o *Pod* #3 inicializa, fica `Ready`, e tem `0.00` de uso de *KV Cache* (porque o *load balancer* ainda não roteou sessões longas de *decode* suficientes para ele). Imediatamente:
* `avg(gpu_cache_usage_perc)` cai para $(0,85 + 0,85 + 0,00)/3 = 0,567$.
* O *HPA* recalcula: $\lceil 3 \times \frac{0,567}{0,70} \rceil = \lceil 2,43 \rceil = 3$ (seguro se 2 -> 3, **mas** se o tráfego recuou levemente para `0.75` nos *pods* 1–2, a média vira $(0,75 + 0,75 + 0)/3 = 0,50$, gerando $\lceil 3 \times 0,50 / 0,70 \rceil = \lceil 2,14 \rceil = 3$, e em `0.68` a média vira $0,453 \implies \lceil 1,94 \rceil = 2$, acionando um *scale-down* prematuro!).
* Por outro lado, se um *pod* tem `num_requests_waiting = 12` devido a roteamento *sticky*/de prefixo enquanto 3 outros *pods* têm `0`, `avg()` diz `3`, subprovisionando o *hotspot*, enquanto `max()` aciona *scale-out* mesmo em desequilíbrio localizado. Usar **`sum(metric)`** com `metricType: Value` (onde o *HPA* divide `sum / target_per_pod` diretamente em vez de multiplicar `ReadyPods * avg`) elimina a diluição quando novos *pods* entram com carga quente zero.

---

## 4. Teoria de Controle: Janelas de Estabilização, Histerese e Física de Esvaziamento de Fila

Escalar *pods* de GPU é fundamentalmente mais difícil do que escalar *pods* de CPU porque a **latência de atuação ($T_{\text{cold}}$) é de 30 a 180 segundos**, enquanto rajadas de tráfego acontecem em **1 a 5 segundos**.

### 4.1 Atraso de Provisionamento e Dimensionamento de Folga (Matemática de Acúmulo em Fila)

Sejam:
* $\lambda$: taxa de chegada de *tokens* (*tokens*/s).
* $\mu$: taxa sustentável de serviço de *tokens* por réplica (*tokens*/s).
* $N$: réplicas ativas atuais.
* $T_{\text{cold}}$: tempo ponta a ponta desde a violação da métrica até o novo *pod* servir seu primeiro *token* (atraso de *scrape* + sincronia do *HPA* + *boot* do nó + *streaming* de pesos + captura de *CUDA Graph*).

Durante um pico em degrau onde $\lambda > N \cdot \mu$, o sistema acumula um *backlog* $Q$ enquanto aguarda o *scale-out*:
$$Q_{\text{accumulated}} = (\lambda - N \cdot \mu) \cdot T_{\text{cold}}$$

Suponha $N = 2$ réplicas ($\mu = 1.500$ *tok*/s cada $\implies 3.000$ *tok*/s de capacidade), o tráfego salta para $\lambda = 4.500$ *tok*/s, e $T_{\text{cold}} = 60\text{ s}$:
$$Q_{\text{accumulated}} = (4,500 - 3,000) \times 60 = 90,000\text{ tokens}$$
Se o *HPA* escalou para fora apenas quando o *KV Cache* atingiu `0.95` (deixando, digamos, 20.000 *tokens* de espaço *KV* livre), o *cluster* sofre **70.000 *tokens* de preempção/rejeição** durante os 60 segundos de *boot*! Por outro lado, definindo o limiar de *scale-out* em `0.70` (ou reduzindo $T_{\text{cold}}$ de 180s para 15s por meio das técnicas do Tópico 02), o *cluster* absorve o surto sem violar os *SLOs* de *TTFT*.

### 4.2 Histerese Assimétrica (Padrão *Schmitt Trigger*)

Como sessões de *KV Cache* são com estado (*stateful*) e de longa duração (ex.: 10–60 s por geração, ou *prefix caches* de vários minutos), reduzir a escala agressivamente causa ***KV-cache thrashing*** e *cold-start thrashing*:
* ***Scale-Out* Rápido:** `stabilizationWindowSeconds: 0–15s`. Use `max_over_time(...[30s])` em *PromQL* se os intervalos de *scrape* flutuarem, para que quedas transitórias não cancelem um *scale-out* necessário.
* ***Scale-In* Lento:** `stabilizationWindowSeconds: 300–600s` (5–10 minutos) + redução gradual estrita (`1 pod / 2 min`). Além disso, uma réplica **só** deve ser elegível para *scale-down* quando **todos** os sinais de pressão estiverem baixos — um `max()` do *HPA* sobre múltiplos gatilhos impõe isso naturalmente (enquanto *qualquer* um entre *KV Cache* > alvo *ou* fila > alvo *ou* *burn rate* > alvo for verdadeiro, o *HPA* se recusa a reduzir a escala; o *HPA* do Kubernetes também impõe uma *deadband* padrão de tolerância de $\pm 10\%$ em torno dos valores-alvo).
* **Histerese de Limiar Duplo via *Recording Rules*:** Para *deadbands* mais amplas (subir em `0.75`, manter estável entre `0.40` e `0.75`, descer apenas abaixo de `0.40`), envolva a consulta *PromQL* em uma *recording rule* do Prometheus que implementa um *clamp* de limiar duplo, de modo que o *HPA* veja `>= 1.0` quando for necessário escalar para cima e `< 0.8` apenas quando a ociosidade profunda for sustentada.

### 4.3 Seleção de Alvo de *Scale-Down* e Custo de Deleção de *Pod*

Por padrão, o *downscaling* do *ReplicaSet* do Kubernetes prefere remover *pods* que não estão prontos (*not ready*), depois *pods* com menos contêineres e, em seguida, *pods* mais novos — o que pode encerrar acidentalmente um *pod* mantendo 50 GB de *Automatic Prefix Cache* quente ou 40 *streams SSE* ativos de 32K *tokens*!
* Defina `controller.kubernetes.io/pod-deletion-cost` dinamicamente via um *sidecar* leve ou controlador de métricas:
  $$\text{deletion\_cost} = (\text{active\_requests} \times 1000) + \text{round}(\text{prefix\_cache\_hit\_rate} \times 500)$$
  O Kubernetes remove primeiro o *pod* com o **menor** custo de deleção (*pods* ociosos/mais frios primeiro), protegendo *streams* ativos e *prefix caches* aquecidos.

---

## 5. Arquitetura Ponta a Ponta e Linha do Tempo de Escalonamento

### 5.1 Coleta de Métricas do *KEDA* e Malha de Controle de Escalonamento

```mermaid
flowchart TD
    P1["vLLM Pod 1 (/metrics: KV=82%, Wait=6)"] -->|"Scrape 5s"| PROM["Prometheus / VictoriaMetrics"]
    P2["vLLM Pod 2 (/metrics: KV=79%, Wait=4)"] -->|"Scrape 5s"| PROM

    PROM -->|"Gatilhos PromQL (KV, Waiting Tokens, TTFT Burn)"| KEDA["KEDA Operator e Metrics API Server"]
    KEDA -->|"external.metrics.k8s.io"| HPA["Kubernetes HPA Controller (Sync 15s + Histerese)"]

    HPA -->|"desiredReplicas = max(KV, Wait, Burn)"| DEP["Deployment / ReplicaSet (2 -> 4 Pods)"]
    DEP -->|"Pods GPU Pending"| KARP["Karpenter / Cluster Autoscaler"]
    KARP -->|"Provisionar Nós GPU (g6e / p5)"| CLOUD["Cloud Provider API"]

    CLOUD -->|"Nó Ready + GPU Device Plugin"| SCHED["kube-scheduler"]
    SCHED -->|"Vincular Pod 3 e Pod 4"| ENGINE["Warmup Pod 3 e 4 (Pesos + CUDA Graphs)"]
    ENGINE -->|"Readiness 200 OK"| LB["AI Gateway / Envoy Load Balancer"]
    LB -->|"Rotear Novos Prefills (Least-Queue / Prefix-Aware)"| P1
    LB -->|"Rotear Novos Prefills"| ENGINE
```

### 5.2 Pico de Tráfego -> Saturação de *KV* -> *Scale-Out* *KEDA* -> Esvaziamento da Fila

```mermaid
sequenceDiagram
    participant Clients as "Clientes da API"
    participant GW as "AI Gateway / LB"
    participant Pod1 as "vLLM Pod 1-2 (Ready)"
    participant Prom as "Prometheus"
    participant KEDA as "KEDA + HPA"
    participant Karp as "Karpenter + Cloud"
    participant Pod3 as "vLLM Pod 3-4 (Novo)"

    Clients->>GW: "Surto Súbito de Tráfego 3x (Prompts Longos)"
    GW->>Pod1: "Encaminhar Streams de Prefill + Decode"
    Note over Pod1: "Blocos KV atingem 85%, num_requests_waiting salta para 18"
    Pod1-->>GW: "TTFT degrada de 200ms para 1.4s (SLO Burn > 4x)"

    Prom->>Pod1: "Scrape /metrics (intervalo 5s)"
    KEDA->>Prom: "Avaliar PromQL (avg KV=0.85 > 0.70, Wait=18 > 2)"
    KEDA->>KEDA: "HPA calcula max(ceil(2*0.85/0.7), ceil(2*18/2)) -> Escalar 2 para 4"
    KEDA->>Karp: "Criar Pod 3 e Pod 4 (Pending nvidia.com/gpu)"
    Karp->>Pod3: "Provisionar Nó GPU Spot/On-Demand + Stream de Pesos"

    Note over Pod1: "Buffer de folga (15% KV) absorve expansão de decode durante T_cold"
    Pod3-->>GW: "Readiness Probe 200 OK (T_cold = 25s)"
    GW->>Pod3: "Desviar novas requisições para filas KV vazias"
    Pod1-->>Clients: "Concluir streams ativos de decode, fila de espera zera"

    Note over KEDA: "Tráfego recua, KV cai para 30%, Wait=0"
    KEDA->>KEDA: "Histerese segura janela de estabilização de 420s antes do scale-in"
    KEDA->>Pod3: "Scale-in gracioso 4 -> 2 (menor pod-deletion-cost primeiro)"
```

---

## 6. Modos Comuns de Falha e *Checklist* Operacional

| Modo de Falha | Causa Raiz | Correção |
| :--- | :--- | :--- |
| **Tempestade de Preempção Antes do *Scale-Out*** | Limiar de `gpu_cache_usage_perc` alto demais (`0.90+`) ou `scrape_interval` lento demais (`60s`). | Reduzir limiar para `0.65–0.70`, ajustar *scrape* do Prometheus para `5s` e estabilização de *scale-up* do *HPA* para `0–15s`. |
| ***Flapping* (Sobe/Desce a Cada 2 Min)** | `scaleDown.stabilizationWindowSeconds` curto demais; métrica média diluída quando novo *pod* entra a `0%`. | Definir estabilização de *scale-down* para `300–600s`, reduzir no máximo 1 *pod* por 120s e usar consultas de capacidade `sum(metric)`. |
| ***HPA* Cego a Tempestades de *Prefill* de Contexto Longo** | Escalonar apenas em `num_requests_waiting` (ex.: 2 requisições de 100K *tokens* cada parecem minúsculas). | Adicionar gatilho de ***tokens* de *prefill* em fila** e gatilho de ***burn rate* de *SLO* de *TTFT*** no `ScaledObject`. |
| ***Scale-Down* Mata *Streams SSE* Ativos de 2 Minutos** | Kubernetes deleta *pod* arbitrário mais novo/antigo sem checar carga ativa. | Atualizar dinamicamente `pod-deletion-cost` e configurar *drain* gracioso (`preStop` + queda de *readiness*). |

---

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | **Tópico 01 de 05** | [Próximo: Mitigação de *Cold Start* →](./02-cold-start-mitigation.md)
