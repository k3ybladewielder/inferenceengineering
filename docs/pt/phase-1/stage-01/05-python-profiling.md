# 05 — *Profiling* em Python

[Anterior: 04 — C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md) | [Índice do Estágio 1](./README.md)

---

Este documento ensina como medir e diagnosticar se um servidor de inferência de IA está lento por causa do *overhead* de CPU em Python, vazamentos de memória ou da própria GPU. Cada termo de *runtime* Python, *profiling*, execução em GPU e inferência de IA usado abaixo é definido primeiro em linguagem clara.

## Conceitos e Terminologia Central

### 1. *Runtime* Python, Concorrência e Processos do SO
* **CPython, *Bytecode* e Contagem de Referências (*Reference Counting*):** O Python padrão (**CPython**) compila o código em instruções de *bytecode* e rastreia o tempo de vida dos objetos com um contador de referências (`PyObject->ob_refcnt`) em cada objeto.
* **Processo do SO, PID, *Thread*, RSS e *OOM-Killer*:** Um **Processo do SO** (identificado por um **PID**, *Process ID*) é um programa isolado em execução com sua própria memória privada. Uma *Thread* é um fluxo de execução dentro de um processo compartilhando a mesma memória. **RSS (*Resident Set Size*)** é quanta RAM física um processo ocupa atualmente; se o RSS cresce sem controle (vazamento de memória / *memory leak*), o ***OOM-killer* do Linux** encerra o processo.
* ***Mutex*, Variável de Condição e o GIL (*Global Interpreter Lock*):** Um *mutex* (trava de exclusão mútua) e uma variável de condição coordenam *threads* para que duas *threads* não corrompam dados compartilhados simultaneamente. O CPython protege suas contagens de referências não atômicas com uma única trava global — o **GIL** — permitindo que **apenas uma *thread* execute *bytecode* Python em qualquer instante** (alternando aproximadamente a cada `sys.getswitchinterval()` = 5 ms, a menos que uma extensão C libere explicitamente a trava via `Py_BEGIN_ALLOW_THREADS`). ***GIL Convoying*** acontece quando uma *thread* segura o GIL para trabalho pesado de CPU (como *parsing* JSON HTTP em **`asyncio`/FastAPI** ou validação **Pydantic**), deixando faminta outra *thread* que precisa do GIL apenas para lançar o próximo passo da GPU.
* **Isolamento de Processos e FFI (`multiprocessing`, ZeroMQ IPC, `PyO3`/`nanobind`):** Para contornar o GIL, servidores rodam processos separados (`multiprocessing`) comunicando-se via **ZeroMQ IPC (*Inter-Process Communication*)**, ou movem o trabalho de CPU para extensões C++/Rust via **FFI** (`PyO3`/`nanobind`) que liberam o GIL.

### 2. Conceitos de *Profiling* de CPU e Memória
* ***Profiling* Determinístico vs. por Amostragem (*Sampling*) e Distorção de Heisenberg:** *Profiling* determinístico intercepta cada única chamada e retorno de função, dando contagens exatas ao custo de desacelerar o programa (**distorção de Heisenberg**: o *profiler* altera o tempo que você está tentando medir). *Profiling* por amostragem pausa ou inspeciona o programa periodicamente (ex.: 250 vezes por segundo = 250 Hz) com <1–2% de *overhead*.
* **`cProfile` (`sys.setprofile`, `ncalls`, `tottime`, `cumtime`):** O *profiler* determinístico embutido do Python (`sys.setprofile`). Ele relata **`ncalls`** (contagem de chamadas), **`tottime`** (tempo gasto estritamente dentro daquela função) e **`cumtime`** (tempo dentro daquela função mais tudo o que ela chamou).
* **`tracemalloc` (`PyMem_*` / `PyObject_*`, `nframe`):** O rastreador embutido do alocador de *heap* na CPU do Python. Ele registra a linha-fonte exata e a profundidade de pilha (**`nframe`**) das alocações no *heap* Python (não VRAM da GPU ou `malloc` bruto em C).
* **`py-spy` e *Flamegraphs*:** **`py-spy`** é um *profiler* externo por amostragem que lê a memória de um processo em execução (`process_vm_readv`, exigindo `CAP_SYS_PTRACE` ou permissões de mesmo usuário) sem tocar o GIL, capturando pilhas Python + C/C++/Rust (`--native`), *threads* segurando o GIL (`--gil`) ou *threads* adormecidas (`--idle`). Sua saída é um *Flamegraph*: o **eixo Y** mostra a profundidade da pilha de chamadas (chamador na base, função folha ativa no topo), enquanto o **eixo X** mostra a **proporção de amostras** ordenada alfabeticamente (NÃO tempo cronológico!).

### 3. CUDA, Execução em GPU e `torch.profiler`
* **SMs da GPU, *Tensor Cores* e HBM:** Uma GPU contém dezenas de *Streaming Multiprocessors* (*SMs*) recheados de *Tensor Cores* (unidades rápidas de matemática matricial) alimentados por **HBM (*High Bandwidth Memory*)** de alta velocidade. `nvidia-smi dmon` monitora a utilização ao vivo de SMs e memória.
* ***CUDA Runtime*, *CUDA Driver*, *CUDA Stream* e Lançamentos Assíncronos:** Programas falam com GPUs NVIDIA através do *CUDA Runtime / Driver*. Uma *CUDA Stream* é uma fila em ordem de comandos da GPU. Normalmente, chamadas da CPU como **`cudaLaunchKernel`** ou **`cudaMemcpyAsync`** são **assíncronas**: a CPU deposita um comando na fila da *stream* em microssegundos e segue imediatamente em frente enquanto a GPU executa depois.
* **Sincronização Implícita CUDA e *GPU Bubbles*:** Se o Python pede por um valor armazenado na GPU (via `tensor.item()`, `tensor.cpu()`, `tensor.numpy()`, `print(tensor)` ou operações de forma dinâmica como `torch.nonzero()` / `torch.unique()`), o CUDA injeta silenciosamente **`cudaMemcpyDtoH`** (cópia *Device-to-Host*) + **`cudaStreamSynchronize`** (ou `cudaDeviceSynchronize`), congelando a CPU até que toda a fila da GPU esvazie. Isso deixa lacunas vazias ociosas — chamadas de ***GPU Bubbles*** — na linha do tempo da GPU.
* ***CPU-Launch-Bound* vs. *GPU-Bound*, *Operator Fusion* e *CUDA Graphs*:** Se a GPU termina *kernels* minúsculos mais rápido do que a CPU consegue chamar `cudaLaunchKernel`, a carga de trabalho é *CPU-launch-bound* (corrigida por *Operator Fusion* via **`torch.compile` JIT** ou **Triton**, ou *CUDA Graphs* que reproduzem uma sequência inteira de *kernels* em um único lançamento). Se os SMs ou a HBM da GPU estão >85% ocupados sem lacunas, é *GPU-bound*. (`cudaMalloc` aloca VRAM da GPU; ***cuBLAS heuristic tuning*** escolhe *kernels* matriciais rápidos no passo 0.)
* **`torch.profiler`, CUPTI, ATen/Autograd e Perfetto:** **`torch.profiler`** combina o traço de CPU **ATen/Autograd** em C++ do PyTorch com carimbos de tempo de hardware da GPU **NVIDIA CUPTI (*CUDA Profiling Tools Interface*)** (pareados por **`correlation_id`**) em uma linha do tempo unificada visualizada no **Perfetto (`ui.perfetto.dev`)** ou Chrome Tracing. Usar `schedule(wait, warmup, active, repeat)` pula o ruído de *cold-start*, e `record_function` adiciona rótulos customizados.
* ***Pinned Memory*, SIMD, SoA e *False Sharing*:** Memória H2D/D2H *pinned* habilita transferências DMA em velocidade total entre RAM do *host* e GPU. **SIMD** (instruções vetoriais de CPU), **SoA** (*Structure of Arrays*) e *False Sharing* (contenção de *cache line* entre *threads*) são conceitos de otimização do *hot path* de CPU cobertos em [04 — C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md).

### 4. Métricas e Operações de Inferência de LLMs
* ***Tokens/s*, TTFT, ITL e *Roofline Model*:** A velocidade de inferência é medida em *tokens* de saída por segundo, **TTFT (*Time To First Token*)** e **ITL (*Inter-Token Latency*)**. O *Roofline model* compara a velocidade atingida contra os tetos teóricos de computação e largura de banda de memória do hardware.
* ***Decode Loop*, `EOS_ID` e Metadados KV:** O *decode loop* gera um *token* por passo até o **`EOS_ID`** (*token* de *End-Of-Sequence*). Metadados KV rastreiam blocos de cache de atenção *Key-Value*.
* **Pré-Tokenizer BPE, *Streaming* SSE e Operações de Transformer:** Pré-tokenizadores BPE dividem texto com regex antes da codificação; **SSE (*Server-Sent Events*)** transmite *tokens* em *stream* como JSON sobre HTTP. **RMSNorm**, **RoPE** (*Rotary Position Embedding*), **QKV bias** e **SiLU** são pequenas operações de rede neural por camada; **Quantização**, **FlashAttention** e ***Batching*** são otimizações no nível da GPU.

---

## 1. O Gargalo do GIL do Python em *Pipelines* de Inferência

No CPython padrão (3.8–3.12 e *builds* padrão do 3.13+), todo objeto Python rastreia quantas variáveis apontam para ele usando um contador de referências não atômico (`PyObject->ob_refcnt`). Toda vez que o Python executa `x = y`, ele incrementa esse contador; quando `x` sai de escopo, ele o decrementa. Se duas *threads* de SO atualizassem esses contadores simultaneamente sem uma trava, a contagem se corromperia e causaria vazamentos de memória ou falhas (*crashes*). Para evitar isso, o CPython impõe o **GIL (*Global Interpreter Lock*)**: um único *mutex* + variável de condição permitindo que **apenas uma *thread* execute *bytecode* Python em qualquer instante**.

*(Nota: O Python 3.13 introduziu builds experimentais free-threaded via PEP 703 `python3.13t`, embora os ecossistemas de inferência CUDA/PyTorch em produção permaneçam predominantemente limitados pelo GIL hoje.)*

### 1.1 Como o GIL Deixa GPUs Famintas

1. **Intervalo de Troca (`sys.getswitchinterval()` = 5 ms):** Uma *thread* Python segura o GIL até terminar 5 ms de *bytecode*, atingir E/S ou entrar em uma extensão C que chame explicitamente `Py_BEGIN_ALLOW_THREADS` (liberando o GIL).
2. ***GIL Convoying*:** Suponha que a *Thread* A rode um servidor HTTP `asyncio`/FastAPI analisando *prompts* JSON recebidos enquanto a *Thread* B roda o *loop* do escalonador de *decode* em PyTorch despachando *kernels* CUDA. Mesmo que o **PyTorch libere o GIL dentro de seus *kernels* C++/CUDA**, cada linha Python *entre* os *kernels* (iterar sobre itens do *batch*, verificar `if request.finished:`, fatiar listas, validação Pydantic) exige readquirir o GIL. Se a *Thread* A segura o GIL por 4 ms analisando JSON, a *Thread* B trava — e a **GPU termina seu passo atual e fica 100% ociosa** esperando o próximo lançamento de *kernel*!
3. **Mitigação de Arquitetura:** Motores de serviço em produção isolam o escalonador da GPU em um processo de SO dedicado (`multiprocessing` / ZeroMQ IPC), rodam HTTP/*tokenization* em processos trabalhadores separados ou *threads* assíncronas em Rust/C++ que liberam o GIL, e fazem *profiling* continuamente para detectar serialização oculta pelo GIL.

---

## 2. *Profiling* por Amostragem vs. Determinístico

Quando um servidor de *LLM* está mais lento do que o esperado, `nvidia-smi` mostrando 30% de utilização da GPU **não** significa que a GPU é rápida — significa que a GPU está ociosa 70% do tempo esperando pela CPU, pelo GIL do Python ou por *stalls* de sincronização. Escolher o *profiler* certo depende de você precisar inspecionar o *overhead* de *bytecode* Python, extensões nativas C++/Rust, vazamentos de memória do *host* ou a passagem de bastão CPU-para-GPU:

| *Profiler* | Mecanismo | *Overhead* | Visibilidade | Melhor Caso de Uso |
| :--- | :--- | :--- | :--- | :--- |
| **`cProfile`** | Determinístico (*hook* `sys.setprofile` em cada `call`/`return`/`c_call` Python) | **Alto (desaceleração de 2x–10x)** em *loops* Python apertados | Contagens exatas de chamadas, `tottime`, `cumtime` para fronteiras Python e chamadas C | Micro-*benchmarking* de lógica Python pura; **inseguro em produção** e distorce temporização assíncrona da GPU |
| **`py-spy`** | Amostragem fora do processo via `process_vm_readv` do Linux (lê pilha alvo a 100–1000 Hz) | **Desprezível (<1–2%)**; zero mudanças no código-alvo | Pilhas Python + *frames* nativos C/C++/Rust (`--native`) + status do GIL (`--gil`) | *Flamegraphs* em produção, encontrando gargalos de GIL e *hotspots* nativos ocultos na CPU |
| **`tracemalloc`** | Intercepta alocadores `PyMem_*` / `PyObject_*` do CPython | **Moderado–Alto** (escala com profundidade de *traceback* `nframe`) | Linha-fonte exata + tamanho de alocações no ***heap* Python da CPU** (NÃO VRAM da GPU!) | Capturar vazamentos de RAM do *host* em filas de requisições, metadados KV ou caches de *tokenizer* |
| **`torch.profiler`** | CUPTI (*CUDA Profiling Tools Interface*) + *hooks* de traço ATen/Autograd de CPU do PyTorch | **Moderado** durante janela ativa de traço (use `schedule=`) | Linha do tempo unificada CPU + CUDA Runtime + *Kernels* GPU (JSON Chrome/Perfetto) | Encontrar lacunas entre *kernels* GPU, *overhead* de lançamento na CPU e *stalls* implícitos de sincronização `.item()` / `.cpu()` |

---

## 3. *Profiling* Determinístico (`cProfile`) e Rastreamento de Alocação (`tracemalloc`)

### 3.1 `cProfile`: Interpretando `tottime` vs. `cumtime`

```python
import cProfile
import pstats

with cProfile.Profile() as pr:
    run_inference_batch(requests)

stats = pstats.Stats(pr).sort_stats("cumtime")
stats.print_stats(20)
```

* **`ncalls`:** Contagem exata de invocações (ex.: `500000` chamadas a um auxiliar minúsculo indica *overhead* de *loop* dominando o trabalho).
* **`tottime` (*Self Time*):** Tempo gasto *estritamente dentro* daquela função, excluindo subchamadas. Um `tottime` alto em uma função Python pura sinaliza trabalho de *bytecode* limitado por CPU para mover para NumPy/Rust/C++ vetorizado.
* **`cumtime` (*Cumulative Time*):** Tempo gasto naquela função *mais* todos os chamados. Nota: funções C que chamam `cudaStreamSynchronize` aparecem como um único `tottime` alto dentro de `built-in method item` ou `method 'cpu' of 'torch._C.TensorBase'` — mascarando se o tempo foi computação na CPU ou espera pela GPU!
* **Distorção de Heisenberg:** Como `cProfile` adiciona ~500 ns–2 $\mu$s por chamada de função Python, um *loop* apertado chamando um minúsculo *wrapper* Python 100.000 vezes desacelera artificialmente em 5x–10x, mascarando completamente as proporções reais de execução da GPU.

### 3.2 `tracemalloc`: Encontrando Vazamentos de Memória no *Host*

Servidores de inferência de longa duração frequentemente sofrem crescimento gradual de RSS no *host* até o Linux aplicar OOM-kill no trabalhador. `tracemalloc` isola qual linha de Python alocou objetos de CPU não liberados:

```python
import tracemalloc

tracemalloc.start(10)  # Captura até 10 frames de pilha por alocação
snap1 = tracemalloc.take_snapshot()

for _ in range(1000):
    serve_one_request()

snap2 = tracemalloc.take_snapshot()
for stat in snap2.compare_to(snap1, "lineno")[:10]:
    print(f"{stat.traceback.format()[0]} | +{stat.size_diff / 1024:.1f} KiB ({stat.count_diff} blocks)")
```

> **Fronteira Crítica de Escopo:** `tracemalloc` rastreia alocações roteadas através da API `PyMem` do CPython (dicionários, *strings*, listas Python e *arrays* NumPy se os *hooks* `PyDataMem` do NumPy estiverem ativos). Ele **não rastreia** VRAM da GPU via `cudaMalloc` (use `torch.cuda.memory_snapshot()` / `torch.cuda.max_memory_allocated()` para VRAM) nem alocações brutas `malloc` em C++/Rust dentro de extensões que contornam `PyMem`.

---

## 4. *Flamegraphs* por Amostragem com `py-spy`

`py-spy` acopla-se externamente a um PID em execução (exigindo `CAP_SYS_PTRACE` ou permissões de mesmo usuário) e amostra pilhas de chamadas assincronamente sem pausar o GIL:

```bash
# 1. Capturar frames nativos C/C++/Rust + Python a 250 Hz por 30 segundos em um flamegraph SVG interativo
py-spy record -p $(pgrep -f serve.py) --native --rate 250 --duration 30 -o flamegraph.svg

# 2. Isolar APENAS threads segurando ativamente o GIL (expõe contenção de GIL!)
py-spy top -p $(pgrep -f serve.py) --gil

# 3. Incluir threads ociosas/dormentes (mostra threads bloqueadas esperando travas, E/S ou cudaStreamSynchronize)
py-spy record -p $(pgrep -f serve.py) --native --idle -o flamegraph_with_idle.svg
```

### 4.1 Como Ler um *Flamegraph* Corretamente

1. **Eixo Y = Profundidade da Pilha de Chamadas:** A barra inferior é o ponto de entrada do processo/*thread* (`_start` / `run_loop`); subir traça chamador $\rightarrow$ chamado; a **borda mais ao topo** é a função folha executando na CPU no instante da amostragem.
2. **Eixo X = Proporção de Amostras (NÃO Tempo!):** *Frames* na mesma profundidade são ordenados **alfabeticamente**, *não cronologicamente*. Uma barra larga **não** significa "uma chamada lenta de 10 segundos"; significa que **aquela função estava na pilha de chamadas em X% de todas as amostras capturadas** (seja chamada uma vez lentamente ou chamada 1.000.000 de vezes!).
3. **Formas Diagnósticas:**
   * **Platôs Largos e Planos no Topo:** Verdadeiros gargalos de CPU! Exemplo: `re.findall` em um pré-tokenizador BPE, `json.dumps` durante formatação SSE em *streaming* ou `memcpy` da `libc.so` vindo de *staging* H2D não *pinned*.
   * **Torres Largas de `libpthread` / `take_gil` / `cudaStreamSynchronize`:** Gargalos de espera/sincronização (inspecione com `--idle` e `--native`).
   * **Agulhas Profundas e Estreitas:** *Overhead* de despachante do *framework*/Pydantic/PyTorch; otimize agrupando chamadas em *batch* ou fusionando operações.

---

## 5. `torch.profiler` e Interpretação de Traços Chrome / Perfetto

Enquanto `py-spy` enxerga apenas a CPU, **`torch.profiler`** funde a execução da CPU com carimbos de tempo de hardware **NVIDIA CUPTI** em uma única linha do tempo sincronizada visualizada em **`ui.perfetto.dev`** (ou `chrome://tracing`).

### 5.1 Padrão Correto de Instrumentação

Nunca faça *profile* do passo 0 (inicialização do contexto CUDA + *cuBLAS heuristic tuning* + JIT do `torch.compile` distorcem os traços). Sempre use `schedule(wait, warmup, active, repeat)`:

```python
import torch
from torch.profiler import profile, ProfilerActivity, schedule

prof_sched = schedule(wait=5, warmup=2, active=3, repeat=1)

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_sched,
    record_shapes=True,
    with_stack=True,
    profile_memory=False,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./traces"),
) as prof:
    for step in range(10):
        with torch.profiler.record_function("scheduler_and_prep"):
            batch = prepare_batch()
        with torch.profiler.record_function("model_forward"):
            logits = model(batch)
        with torch.profiler.record_function("sample"):
            next_tok = torch.argmax(logits[:, -1, :], dim=-1)
        prof.step()  # Marca fronteira de iteração para o schedule
```

### 5.2 Lendo a Linha do Tempo do Traço Perfetto / Chrome

Pense na relação CPU-para-GPU como um balcão de pedidos de restaurante: a CPU deposita tíquetes de *kernel* (`cudaLaunchKernel`) na fila da *CUDA Stream* em microssegundos e imediatamente segue para preparar o próximo passo, enquanto a GPU trabalha pelos tíquetes enfileirados assincronamente. Um traço saudável limitado por GPU parece uma **parede sólida de *kernels* GPU empacotados** na trilha da *CUDA Stream*, com fatias `cudaLaunchKernel` na CPU rodando **à frente** da GPU (enfileiramento assíncrono):

1. **Trilha da *Thread* de CPU (`python` / `pt_autograd_0`):**
   * Mostra rótulos `record_function`, despachantes C++ ATen (`aten::mm`, `aten::scaled_dot_product_attention`) e **chamadas do CUDA Runtime** (`cudaLaunchKernel`, `cudaMemcpyAsync`, `cudaStreamSynchronize`, `cudaDeviceSynchronize`).
   * ***Kernel Launch Overhead*:** Todo `cudaLaunchKernel` leva **~3–15 $\mu$s** na CPU. Se um *batch* de *decode* lança 300 *kernels* minúsculos (RMSNorm, RoPE, *QKV bias*, soma residual, SiLU) que cada um leva apenas **4 $\mu$s** em uma H100, o despacho na CPU leva $300 \times 8\text{ }\mu\text{s} = 2{,}4\text{ ms}$ enquanto a computação total na GPU é apenas $1{,}2\text{ ms}$! A *stream* da GPU mostra **50% de lacunas ociosas ("bolhas")** entre *kernels* — execução clássica ***CPU-launch-bound*** (corrigida por fusão de operadores e *CUDA Graphs* no Estágio 8).
2. **Setas de Fluxo de Correlação:** Clicar em uma fatia `cudaLaunchKernel` na trilha da CPU desenha uma **seta de fluxo** descendo até a fatia exata do *kernel* GPU na `stream 7` (pareada pelo `correlation_id` do CUPTI). Grande distância horizontal entre lançamento e execução significa que a CPU está conseguindo ficar à frente (boa profundidade de fila); distância zero significa que a CPU ficou para trás e a GPU está faminta!
3. **Trilha da *Stream* da GPU (`stream 7` / Computação e `stream 14` / Memcpy):**
   * Inspecione **lacunas (espaço em branco / bolhas)** entre retângulos consecutivos de *kernels* GPU. Cada microssegundo de lacuna significa *Tensor Cores* e largura de banda HBM sentados a **0% de utilização**.
4. **Pontos Implícitos de Sincronização CUDA (O Assassino Silencioso de Desempenho Nº 1):**
   Operações PyTorch são normalmente **assíncronas** — a CPU enfileira um *kernel* na *CUDA stream* e segue imediatamente. Contudo, qualquer operação que exija um valor da GPU na CPU do *host* injeta silenciosamente um **`cudaMemcpyDtoH` + `cudaStreamSynchronize`**, bloqueando a CPU até que *todo o pipeline GPU enfileirado drene*:
   * **`tensor.item()`** / `int(tensor)` / `float(tensor)` (ex.: checar `if next_token.item() == EOS_ID:` dentro do *decode loop* antes de lançar o próximo passo!)
   * **`tensor.cpu()`** / **`tensor.numpy()`** (cópia D2H síncrona na *stream* padrão)
   * **`print(tensor)`** ou Python `bool(tensor > 0)` / `if tensor:`
   * **Operações de forma dinâmica como `torch.nonzero(mask)` ou `torch.unique()`** (a CPU não consegue alocar o tensor de saída sem saber quantos elementos casaram na GPU $\implies$ sincronização forçada!).

---

## 6. Linha do Tempo de *Starvation* da GPU: Contenção de GIL + Sincronização Implícita

O diagrama de sequência abaixo ilustra como um *decode loop* aparentemente inocente sofre *starvation* massiva da GPU por dois problemas combinados do Estágio 1: outra *thread* segurando o GIL do Python durante *tokenization*/parsing JSON, seguida por um *stall* implícito de sincronização `.item()`.

```mermaid
sequenceDiagram
    autonumber
    participant HTTP as "Thread A - FastAPI / JSON (Segura GIL)"
    participant Sched as "Thread B - PyTorch Decode Loop"
    participant CUDA as "Driver CUDA / Fila de Stream"
    participant GPU as "GPU SMs e Tensor Cores"

    Sched->>CUDA: Enfileirar kernels Layer 0..32 (async, ~300 us CPU)
    CUDA->>GPU: Executar Layer 0..32 (~1,5 ms trabalho GPU)
    Note over Sched,GPU: GPU está ocupada enquanto CPU deveria preparar Passo t+1 imediatamente
    Sched->>Sched: Chamar next_tok.item() (SYNC IMPLÍCITA!)
    Sched->>CUDA: Emite silenciosamente cudaMemcpyDtoH + cudaStreamSynchronize
    Note over Sched: Thread B bloqueia 1,5 ms esperando a GPU drenar!
    GPU-->>CUDA: Passo t termina e GPU fica 100% OCIOSA (Bolha!)
    CUDA-->>Sched: Retorna ID escalar do token, Thread B acorda
    HTTP->>HTTP: Adquire GIL para fazer parse de JSON 50 KB + tokenize regex (4 ms)
    Sched->>Sched: Bloqueada esperando GIL! Não consegue lançar Passo t+1
    Note over GPU: GPU permanece completamente ociosa por 4,0 ms!
    HTTP-->>Sched: Libera GIL após switch interval / chamada C
    Sched->>CUDA: Finalmente lança kernels do Passo t+1
```

---

## 7. Fluxograma de Decisão Diagnóstica: *Pipelines* *CPU-Bound* vs. *GPU-Bound*

Use o fluxo de triagem sistemática abaixo sempre que o *throughput* de inferência (*tokens*/s) ou a latência (TTFT / ITL) ficar abaixo das expectativas do modelo *Roofline* do hardware:

```mermaid
flowchart TD
    Start["Inferência Lenta Observada (Baixo Tokens/s ou Alto ITL)"] --> CheckGPU["Verificar Utilização SM / HBM da GPU (nvidia-smi dmon / Perfetto)"]
    CheckGPU -->|"GPU > 85% Ocupada, Sem Lacunas na Stream"| GPUBound["GPU-Bound (Computação ou Largura de Banda HBM)"]
    GPUBound --> Stage23["Prosseguir para Estágio 2/3/6/8 (Quantização, FlashAttention, Batching)"]

    CheckGPU -->|"GPU < 75% Ocupada, Lacunas Entre Kernels"| Capture["Capturar Traço Chrome do torch.profiler (wait=5, active=3)"]
    Capture --> SyncCheck{"Vê Longo cudaStreamSynchronize ou cudaMemcpyDtoH?"}

    SyncCheck -->|"Sim"| SyncFix["Encontrar Pilha Python Chamadora no Perfetto: Remover .item() / .cpu() / nonzero() ou Usar Eventos Async + D2H Pinned"]
    SyncCheck -->|"Não"| LaunchCheck{"Trilha da CPU Lotada de Chamadas Minúsculas cudaLaunchKernel?"}

    LaunchCheck -->|"Sim (Overhead Lançamento CPU > Tempo Kernel GPU)"| LaunchFix["CPU Launch-Bound: Fusionar Ops (torch.compile / Triton) ou Habilitar CUDA Graphs"]
    LaunchCheck -->|"Não (Grandes Lacunas Vazias/Python na Trilha CPU)"| PySpy["Rodar py-spy record --native --gil -p PID"]

    PySpy --> GILCheck{"Alto Tempo em take_gil ou Contenção de Thread?"}
    GILCheck -->|"Sim"| GILFix["GIL-Bound: Isolar Loop GPU em Processo Dedicado, Liberar GIL em FFI C++/Rust"]
    GILCheck -->|"Não (Platô Largo de CPU em Python / Nativo)"| CPUHot["Gargalo no Hot-Path da CPU: Vetorizar SIMD, Corrigir SoA/False Sharing, Mover para PyO3/nanobind"]
    PySpy --> LeakCheck["RAM do Host Crescendo ao Longo do Tempo? Rodar Diff de Snapshot tracemalloc"]
```

---

## Navegação

* **Anterior:** [04 — C/C++ e Rust no Hot Path](./04-c-cpp-and-rust-on-the-hot-path.md)
* **Subir:** [Índice do Estágio 1](./README.md)
