# 03 — Arquiteturas de *Engines*: vLLM, SGLang, TensorRT-LLM e TGI

[Anterior: 02 — Gerenciamento Paginado de Memória e *PagedAttention*](./02-paged-memory-management-pagedattention.md) | [Visão Geral do Estágio 4](./README.md) | [Próximo: 04 — *Constrained Decoding* e Saídas Estruturadas](./04-constrained-decoding-structured-outputs.md)

---

*Kernels* matemáticos rápidos na GPU por si só não garantem um servidor de modelos de linguagem rápido. Como a CPU precisa interpretar requisições de rede, gerenciar tabelas de memória e lançar trabalho na GPU antes de cada passo individual de *token*, **a forma como um *serving engine* estrutura seu *control plane* de CPU** frequentemente determina o *throughput* e a latência no mundo real.

## Conceitos e Terminologia

Todos os termos de *runtime*, sistemas e *serving engines* usados neste módulo são definidos abaixo em ordem de dependência:

* ***CPU Control Plane* vs. *GPU Hot Path*:** O ***CPU control plane*** cuida de rede HTTP, *tokenization*, decisões de escalonamento e lançamentos de *kernels*; o ***GPU hot path*** é a sequência de *kernels* de matrizes e atenção executando na GPU.
* ***CUDA Kernels* e Bibliotecas (`FlashAttention`, `FlashInfer`, `Triton`, `CUTLASS`, `cuBLASLt`, `Marlin`, `EETQ`, `ContextFMHA`, `XQA`, `SASS`):** ***CUDA kernels*** são funções paralelas de GPU. `FlashAttention`, `FlashInfer` e `ContextFMHA` são *kernels* fusionados de atenção; `Triton` compila código de *kernel* estilo Python para instruções de GPU; `CUTLASS` e `cuBLASLt` são bibliotecas de matemática matricial da NVIDIA; `Marlin` e `EETQ` são *kernels* de pesos quantizados; **`XQA`** é o *kernel* de atenção de *decode* *warp-specialized* da NVIDIA escrito em **`SASS`** (*assembly* bruto de máquina da GPU).
* **Quantização e Formatos de Pesos (`Safetensors`, `mmap`, `FP8`, `INT4-AWQ`, `W4A8`):** **`Safetensors`** é um formato binário seguro de pesos frequentemente carregado via **`mmap`** (mapeamento em memória de arquivos diretamente do disco para a memória virtual). **`FP8`**, **`INT4-AWQ`** e **`W4A8`** comprimem pesos/ativações para números de 8 ou 4 bits para reduzir o tráfego na *HBM*.
* **Paralelismo Multi-GPU (`TP`, `PP`, `NCCL`, `MPI`, `torch.distributed`):** ***TP*** (*Tensor Parallelism*) divide as matrizes de cada camada entre GPUs; ***PP*** (*Pipeline Parallelism*) coloca camadas diferentes em GPUs diferentes. **`NCCL`** (*NVIDIA Collective Communications Library*, ex.: `AllReduce`), **`MPI`** e **`torch.distributed`** sincronizam tensores entre GPUs.
* ***Python GIL*, `asyncio`, HTTP/JSON e *SSE*:** O ***GIL*** (*Global Interpreter Lock*) é o *mutex* do Python que permite que apenas uma *thread* execute *bytecode* Python por vez. **`asyncio`** é o *event loop* cooperativo do Python. ***SSE*** (*Server-Sent Events*) transmite *tokens* gerados incrementalmente por uma conexão HTTP aberta.
* ***Tokenization*, *Detokenization* e *UTF-8 Delta*:** ***Tokenization*** converte texto do *prompt* em IDs inteiros de *tokens*; ***detokenization*** converte IDs de *tokens* de saída de volta em pedaços incrementais de texto ***UTF-8***.
* **Modelos de Compilação (*Eager*, *JIT*, `torch.compile`, *CUDA Graphs*, *AoT*):** O modo ***Eager*** executa operações PyTorch uma a uma; ***JIT*** (*Just-in-Time*, ex.: `torch.compile`) funde operações dinamicamente em tempo de execução; ***CUDA Graphs*** gravam uma sequência fixa de lançamentos de *kernels* na GPU para que a CPU possa reproduzi-los em uma única chamada. ***AoT*** (*Ahead-of-Time*) compila e autoajusta um plano binário estático inteiro (`.engine`) antes do início do *serving*.
* ***IPC*, ZeroMQ (`ZMQ`), gRPC (`tonic`/`grpcio`) e *UDS*:** ***IPC*** (*Inter-Process Communication*) troca dados entre processos do SO usando *sockets* de mensagens **ZeroMQ (`ZMQ`)**, memória compartilhada ou **gRPC** (um protocolo binário de chamada remota de procedimento) sobre ***UDS*** (*Unix Domain Sockets*, *pipes* locais rápidos do SO).
* **Rust, `tokio` e `axum`:** **Rust** é uma linguagem de sistemas compilada sem *GIL*; **`tokio`** é seu *runtime* assíncrono e **`axum`** é seu *framework* web HTTP.
* ***Automatic Prefix Caching* (*APC*) vs. *RadixAttention* (*Radix Tree*, *LPM*, *LRU*):** ***APC*** armazena blocos *KV* em *cache* calculando o *hash* do conteúdo de blocos de tamanho fixo. ***RadixAttention*** armazena todos os *slots* *KV* ativos e históricos em uma ***Radix Tree*** (*trie* de prefixo comprimida) para reuso em nível de *token*, usando escalonamento ***LPM*** (*Longest-Prefix-Match*) e despejo ***LRU*** (*Least-Recently-Used*) de folhas não referenciadas (`lock_ref == 0`).
* ***Overlap Scheduling* e `FutureIndices`:** ***Overlap scheduling*** prepara o *batch* do passo $t+1$ na CPU enquanto o passo $t$ executa na GPU, usando **`FutureIndices`** (*placeholders* na memória da GPU do lado do dispositivo) para que o passo $t+1$ possa ser lançado sem aguardar uma sincronização CPU-GPU (`cudaStreamSynchronize`).
* ***Inflight Batching*, *DSL* e *Constrained Decoding* (`XGrammar`, `Outlines`, `llguidance`, *Jump-Forward*):** ***Inflight Batching*** é o termo do TensorRT-LLM para *continuous batching*. Uma ***DSL*** (*Domain-Specific Language*) é uma interface de programação embutida para fluxos multi-etapas com LLMs. *Engines* de ***Constrained decoding*** (`XGrammar`, `Outlines`, `llguidance`) impõem gramáticas aos *tokens* amostrados, e ***Jump-Forward Decoding*** avança rapidamente trechos determinísticos de *boilerplate* do esquema.

---

## 1. Por que a Arquitetura do *Control Plane* Dita a Eficiência da GPU

Um equívoco comum é achar que a velocidade de *serving* de LLMs é determinada exclusivamente pelos *kernels* CUDA na GPU (*FlashAttention*, *GEMMs* em *FP8*). Na prática, **o *CPU control plane* frequentemente se torna o gargalo primário** ao rodar modelos pequenos a médios (ex.: 8B em H100) ou configurações com alto paralelismo de tensores (ex.: 70B em *TP*=8).

Considere Llama-3-8B em *FP8* em uma H100 SXM ($3.35\text{ TB/s}$ *HBM3*):
* Tamanho dos pesos $\approx 8\text{ GB}$.
* Tempo ideal do passo de *decode* limitado por largura de banda de memória em *batch size* baixo:
  $$T_{\text{GPU\_step}} \approx \frac{8\text{ GB}}{3.35\text{ TB/s}} \approx 2.4\text{ ms}$$
* Se a CPU gasta $1.2\text{ ms}$ por passo dentro do *Global Interpreter Lock* (*GIL*) do Python, serialização JSON/HTTP, chamadas de *tokenizer*/*detokenizer*, varredura de filas do escalonador e *overhead* de despacho de *kernels* do PyTorch (em que cada operação `nn.Module` dispara uma chamada de *driver* `cudaLaunchKernel` separada da CPU para a GPU ao longo de centenas de operações por *forward pass*), **a GPU fica ociosa 33% do tempo** entre passos!

*Serving engines* em produção diferem fundamentalmente em **como isolam o *CPU control plane* do *GPU hot path***, **como gerenciam a memória *KV*** e **se compilam grafos de execução *Ahead-of-Time* (*AoT*) ou *Just-in-Time* (*JIT*)**.

---

## 2. Arquitetura do vLLM (V0 vs. *Engine* Multiprocesso V1)

### 2.1 *Loop* de Execução Clássico do vLLM V0

O vLLM V0 estabeleceu o modelo de referência para *serving* baseado em *PagedAttention* por meio de cinco abstrações modulares:

1. **`AsyncLLMEngine` (Ingresso e *Event Loop*):** Envolve o `LLMEngine` em um *loop* assíncrono `asyncio` atrás de um servidor FastAPI compatível com a OpenAI. Recebe requisições HTTP, tokeniza *prompts*, envia objetos `SequenceGroup` para o *engine* e transmite deltas destokenizados de volta via `asyncio.Queue`.
2. **`Scheduler`:** Executa o *loop* de *continuous batching* por iteração sobre as *deques* `waiting`, `running` e `swapped` (detalhado no [Módulo 01](./01-dynamic-scheduling-continuous-batching.md)), gerando `SchedulerOutputs` (quais sequências fazer *prefill*/*decode*, blocos para *copy-on-write*, blocos para *swap*).
3. **`BlockSpaceManager` (v1/v2):** Detém os mapeamentos de `BlockTable` lógico para físico, `FreeBlockQueue`, rastreamento de `ref_count` e *Automatic Prefix Caching* (*APC*) opcional baseado em *hash* de blocos. Retorna IDs de blocos físicos e pares de cópia *CoW* ao escalonador.
4. **`Executor` (`GPUExecutor` / `MultiprocessingGPUExecutor` / `RayGPUExecutor`):** Faz *broadcast* dos metadados `ExecuteModelRequest` do processo *driver* para todos os processos *worker* de *Tensor-Parallel* / *Pipeline-Parallel*.
5. **`Worker` e `ModelRunner`:** Cada *rank* de GPU executa um `Worker` contendo um `ModelRunner`. A cada passo, o `ModelRunner`:
   * Converte metadados do escalonador em tensores de GPU (`input_ids`, `positions`, `slot_mapping`, `block_tables`, `seq_lens`, `AttentionMetadata`).
   * Executa o *forward pass* (reproduzindo ***CUDA Graphs*** capturados para *batches* puros de *decode* — gravando toda a sequência de ~300+ lançamentos de *kernels* na GPU uma vez por *batch size* para que a CPU os reproduza em uma única chamada com zero *overhead* de despacho Python/CUDA — ou PyTorch *eager* + *FlashAttention*/*FlashInfer* para *prefills*).
   * Executa o `Sampler` (*logits* $\to$ penalidades $\to$ *temperature*/*top-$k$*/*top-$p$* $\to$ IDs de *tokens*) e devolve os *tokens* amostrados ao *driver*.

**Gargalos do V0 Expostos em Escala:**
* **Contenção de *Event Loop* Compartilhado e *GIL*:** *Parsing* HTTP, *detokenization* e `LLMEngine.step()` competiam dentro do mesmo processo Python, causando *jitter* quando grandes fluxos concorrentes atingiam a API.
* **Reconstrução Redundante de Metadados de Passo:** Em absolutamente toda iteração, a CPU reconstruía do zero os *arrays* completos de `AttentionMetadata` e `block_tables` e os serializava entre *workers*, consumindo $1\text{–}3\text{ ms}$/passo na CPU.
* **Caminhos de Código Separados de *Prefill*/*Decode*:** Versões iniciais do V0 escalonavam *prefills* e *decodes* separadamente, deixando lacunas ao misturar cargas de trabalho.

### 2.2 Redesenho do *Engine* Multiprocesso vLLM V1

O vLLM V1 reformulou a arquitetura para minimizar o *overhead* de CPU e isolar E/S do escalonamento da GPU:

* **Isolamento Estrito de Processos via ZeroMQ (`ZMQ`):**
  * **Processo(s) `APIServer`:** *Frontends* sem estado lidando com *parsing* HTTP/OpenAI, ***tokenization*/*detokenization* rápida apoiada em Rust** e *streaming* *SSE*. Comunica-se assincronamente por *sockets* *IPC* *ZMQ*.
  * **Processo `EngineCore`:** Um processo de CPU dedicado em *loop* apertado que detém o ***Unified Scheduler*** (tratando *prefill* e *decode* uniformemente via orçamentos em *chunks* de *tokens*) e o ***KV Cache Manager*** (tabelas de blocos com *prefix caching*).
  * **Processos `Worker` (1 por GPU):** Escutam o `EngineCore` via *ZMQ*/memória compartilhada e conduzem o `ModelRunner`.
* **Estado Persistente de *Batch* de Entrada (Atualizações Apenas por Delta):** Em vez de reconstruir o tensor inteiro do *batch* (`input_ids`, `block_tables`) a cada passo, o `Worker` mantém um *buffer* persistente `InputBatch` em memória da CPU/*pinned* e aplica **apenas diffs incrementais** (requisições recém-adicionadas/removidas e IDs de blocos recém-anexados).
* **`torch.compile` por Partes + *CUDA Graphs*:** Usa `torch.compile` para fundir operações *elementwise* (*RMSNorm*, *RoPE*, *SiLU*$\cdot$*Mul*) enquanto separa a Atenção em *kernels* CUDA customizados (`FlashAttention-3` / `FlashInfer`), capturando *CUDA Graphs* por partes ao longo de variados tamanhos de *batch*/contagens de *tokens*.
* **Sobreposição de Escalonamento Assíncrono:** Sobrepõe o escalonamento em CPU para o passo $t+1$ à execução do *forward* na GPU do passo $t$ (eliminando bolhas na GPU entre passos).

---

## 3. Arquitetura do SGLang

O **SGLang** (*Structured Generation Language*) foi projetado do zero em torno de **reuso de prefixo *KV***, **escalonamento em CPU com *zero-overhead*** e **execução de saídas estruturadas fortemente integrada**.

### 3.1 *Pipeline* de Componentes
1. ***Frontend DSL* e Servidor HTTP (`TokenizerManager`):** Lida com requisições HTTP/OpenAI ou programas *DSL* compilados do SGLang, executa *tokenization*/*detokenization* assíncrona e se comunica com o *backend* via *ZMQ*.
2. **`Scheduler` de *Backend* (*Event Loop* em Processo Único):** Detém três componentes fortemente acoplados:
   * **`RadixCache`:** Árvore de prefixos mapeando sequências de *tokens* para *slots* *KV*.
   * **Escalonador de *Continuous Batching* e *Chunked Prefill*:** Ordem de escalonamento *Longest-Prefix-Match* (*LPM*) (priorizando requisições em espera que acertam o maior prefixo em *cache* na *Radix Tree*, maximizando acertos de *cache* antes do despejo).
   * ***Constrained Decoding Engine*:** *FSMs* integradas de *XGrammar* / *Outlines* / `llguidance` com suporte a ***Jump-Forward Decoding***.
3. **`TpModelWorker` / `ModelRunner`:** Executa camadas do modelo via **FlashInfer** / *Triton* / *kernels* CUDA customizados + *CUDA Graphs*, usando `ReqToTokenPool` (mapeando índice da requisição $\to$ índices *KV* de *tokens*) e `TokenToKVPool` (armazenamento *KV* paginado com tamanho de página $B=1$ ou $B=16/64$).

### 3.2 *RadixAttention* (*KV Cache* em *Radix Tree* Dinâmica)
Diferente da tabela *hash* de blocos fixos do vLLM V0 (que só casava múltiplos exatos de `block_size` = 16 *tokens*), a ***RadixAttention*** gerencia todos os estados *KV* em *cache* (tanto requisições ativas quanto requisições históricas já concluídas!) em uma ***Radix Tree* (*trie* de prefixo comprimida)**:
* **Arestas:** Sequências de comprimento variável de IDs de *tokens* mapeadas diretamente para fatias de *slots* físicos do *KV cache*.
* **Reuso Automático Multi-Padrão:** Lida automaticamente com histórico de conversas *multi-turn*, compartilhamento de exemplos *few-shot*, ramificação de *Tree-of-Thoughts* e *forks* de subchamadas multi-agente sem anotações explícitas do usuário.
* **Despejo *LRU* de Folhas:** Caminhos de requisições concluídas permanecem na *Radix Tree* com `lock_ref = 0` até que *VRAM* seja necessária; quando o espaço *KV* livre fica baixo, nós folha são despejados em ordem *Least-Recently-Used* (*LRU*) (`lock_ref == 0`).

### 3.3 *Zero-Overhead CPU Scheduler* (*Overlap Scheduling*)
Em *engines* padrão, a CPU executa: `Schedule(t) -> Launch GPU(t) -> Wait/Sync -> Sample(t) -> Schedule(t+1)`. Normalmente, o Python precisa ler o *token* amostrado de volta para o *host* (por exemplo, `next_token.item()`, que dispara uma barreira implícita `cudaStreamSynchronize`) para saber os IDs dos *tokens* e o status de `<EOS>` antes de montar o passo $t+1$ — travando a CPU enquanto a GPU trabalha e depois travando a GPU enquanto a CPU escalona.

O ***Zero-Overhead Scheduler*** do SGLang executa um ***pipeline* de *lookahead* de um passo** em uma *thread*/*stream* separada da CPU:
1. Enquanto a GPU executa o *forward pass* $t$ na *CUDA Stream* `compute`, a CPU constrói imediatamente os metadados de *batch* para o passo $t+1$ **assumindo que nenhuma das requisições em execução atingiu *EOS* no passo $t$**!
2. Como o *token* $y_t$ ainda não terminou a amostragem, `input_ids` para o passo $t+1$ referencia **índices *placeholder* do lado do dispositivo (`FutureIndices`)** apontando para a memória da GPU onde o amostrador do passo $t$ está escrevendo os *tokens* de saída.
3. Um minúsculo *kernel* na GPU resolve `FutureIndices -> input_ids` no dispositivo sem uma barreira de sincronização com a CPU (`cudaStreamSynchronize`), e os *kernels* do passo $t+1$ são enfileirados na *CUDA stream* **antes mesmo de o passo $t$ terminar na GPU**!
4. Quando os *tokens* amostrados do passo $t$ chegam assincronamente à CPU um passo depois, se uma requisição *de fato* atingiu `<EOS>`, o escalonador simplesmente descarta sua computação redundante de 1 *token* do passo $t+1$ e libera seu *slot* *KV* no passo $t+2$.

**Resultado:** O *overhead* de escalonamento da CPU cai de $\sim 1\text{–}3\text{ ms}$/passo para **efetivamente $0\text{ ms}$ expostos no caminho crítico**, proporcionando acelerações expressivas em modelos rápidos (8B–32B) e *loops* especulativos/restritos.

### 3.4 *Frontend DSL*
O SGLang fornece uma *DSL* embutida em Python (`@sgl.function`, `sgl.gen()`, `sgl.select()`, `sgl.fork()`, `sgl.join()`):
* Compila fluxos complexos multi-etapas de LLMs (ex.: *Chain-of-Thought* + extração JSON + ramos paralelos de verificação) em um **grafo de fluxo de dados assíncrono**.
* Explora automaticamente o **compartilhamento de prefixos *KV* *fork/join*** no `RadixCache` e o **paralelismo de *batch*** entre ramos independentes de `fork()` sem orquestração HTTP manual.

---

## 4. Arquitetura do TensorRT-LLM

O **TensorRT-LLM** (NVIDIA) representa o paradigma de ***runtime* C++ compilado *Ahead-of-Time* (*AoT*)**, trocando a flexibilidade do Python pela máxima eficiência *bare-metal* no silício. Em vez de interpretar camadas `nn.Module` do PyTorch dinamicamente em tempo de *serving*, ele compila o modelo inteiro em um plano de execução C++ estático e ajustado ao hardware antes de o servidor iniciar.

### 4.1 Compilação de Grafo *Ahead-of-Time* (*AoT*) (`trtllm-build`)
Diferente do vLLM/SGLang (que carregam *Safetensors* do HuggingFace diretamente na inicialização e executam módulos PyTorch/*CUDA Graph* dinamicamente), o TensorRT-LLM clássico utiliza um fluxo em dois estágios (*build-then-serve*):
1. **Definição do Modelo e Conversão de Pesos:** Um modelo é definido na API declarativa de grafos Python do TensorRT-LLM (`tensorrt_llm.models`, construindo um grafo computacional simbólico `INetworkDefinition`) e os pesos são convertidos/quantizados (*FP8*, *INT4-AWQ*, *W4A8*) em um *checkpoint* do TensorRT-LLM.
2. **Otimização de Compilador e Serialização `.engine` (`trtllm-build`):** O construtor do TensorRT realiza:
   * **Fusão Agressiva de Padrões em Nível de Grafo:** Funde projeções `QKV` em únicas *GEMMs* largas, funde `RoPE + Quantize + KV Cache Write` em um *kernel*, funde `NCCL AllReduce + Residual Add + RMSNorm` (reduzindo latência *NCCL* + viagens de ida e volta à *HBM*) e substitui a atenção por *plugins* customizados ***XQA* / *FMHA***.
   * **Auto-Ajuste de *Kernels* Específico de Hardware:** Faz *benchmark* de centenas de configurações de *tile* de *GEMM* do *CUTLASS*/*cuBLASLt* nos formatos `(M, N, K)` esperados na SKU exata da GPU alvo (ex.: H100 `sm_90`) e aloca estaticamente *buffers* compartilhados de espaço de trabalho (*scratchpad*).
   * **Saída:** Produz um **TensorRT Engine Plan (`.engine`)** binário serializado preso à arquitetura de GPU alvo, contagem de *ranks* *TP*/*PP*, `max_batch_size` e `max_num_tokens`.

*(Observação: Lançamentos mais recentes do TensorRT-LLM também introduzem um caminho de runtime com backend PyTorch ao lado do pipeline AoT `.engine` para reduzir o atrito de build em iterações rápidas de modelos, preservando kernels C++ customizados do TRT-LLM e Inflight Batching.)*

### 4.2 *Runtime* C++ de *Inflight Batching* (`Executor`)
Em tempo de *serving*, os planos `.engine` são carregados por um ***runtime* C++ puro *multi-threaded*** (`tensorrt_llm::executor::Executor` / `TrtGptModelInflightBatching`), com **zero interpretador Python ou *GIL*** em qualquer ponto do *loop* de escalonamento ou de *forward-pass*:
* **`BatchManager` (C++):** Implementa *continuous batching* ("*Inflight Batching*"), *chunked context* (*chunked prefill*), *micro-batching* para *Pipeline Parallelism* e reuso de blocos do *KV Cache* (`KvCacheManager` com blocos paginados + reuso de prefixo *Radix*/*hash*).
* **Execução de *Kernel* C++ *Zero-Copy*:** Enfileira contextos de execução do TensorRT (`IExecutionContext::enqueueV3`) diretamente em *CUDA streams*, orquestrando *TP*/*PP* multi-GPU via *threads* C++ de *MPI*/*NCCL*.
* ***Kernels* de Atenção Customizados:** Usa **ContextFMHA** (*fused multi-head attention* para *prefill*) e **XQA** (*kernel* de *decode* *GQA*/*MQA* paginado extremamente otimizado e *warp-specialized* escrito em *SASS*/CUDA).

---

## 5. Arquitetura do TGI (*Text Generation Inference*)

O **TGI** (Hugging Face) foi pioneiro em uma arquitetura híbrida de ***Rust Control Plane* + *Python GPU Shard*** — combinando a concorrência livre de travas do Rust na fronteira HTTP/rede com o suporte rápido ao ecossistema de modelos do PyTorch.

### 5.1 Arquitetura de Processos em Três Camadas
1. **`router` (Rust / `axum` / `tokio`):**
   * Expõe o ingresso HTTP/*SSE* compatível com OpenAI.
   * Executa ***tokenization* nativa em Rust e *detokenization* em *streaming*** via HuggingFace `tokenizers` (evitando completamente o *GIL* do Python durante a decodificação de *strings* e validação de *regex*/JSON via `outlines-core` em Rust).
   * Roda a **Fila e Escalonador de *Continuous Batching*** em Rust (`Queue` rastreando requisições em espera, orçamentos de *tokens* e estado do *batch* ativo).
2. **gRPC sobre *Unix Domain Sockets* (`tonic` $\leftrightarrow$ `grpcio`):**
   * Em vez de enviar históricos completos de requisição a cada passo, o *router* em Rust envia **deltas leves de estado do *batch*** por *gRPC UDS* local para o *backend* Python:
     * `Prefill(new_batch)` — inicializa *slots* *KV* para novas requisições e executa *prefill* + 1º *token*.
     * `Decode(cached_batch_ids)` — avança todos os *batches* ativos em *cache* em 1 *token*.
     * `FilterBatch(keep_request_ids)` — descarta requisições finalizadas e libera seus blocos *KV*.
     * `ClearCache` — limpa o estado em reinicializações.
3. **`text-generation-server` (*Shards* de Modelo em Python, 1 processo por GPU):**
   * Carrega pesos do HuggingFace via `safetensors` (`mmap`) e distribui em *shards* entre GPUs usando `torch.distributed` / *NCCL*.
   * Executa *kernels* *FlashAttention-2* / *PagedAttention* / *Marlin* / *EETQ*, mantém as tabelas de blocos do *KV Cache* da GPU localmente dentro do processo *shard* Python, amostra os próximos IDs de *tokens* e transmite `(token_id, logprob, stop_reason)` de volta por gRPC para o *router* em Rust.

***Trade-Off* Arquitetural:** Descarregar HTTP, *tokenization* e enfileiramento de *batch* para o Rust torna o TGI extremamente resiliente sob alta concorrência de conexões (10.000+ clientes *SSE*). No entanto, manter uma **fronteira síncrona de ida e volta gRPC por iteração de *decode*** entre Rust (`router`) e Python (`model_shard`) adiciona $\sim 0.3\text{–}1.0\text{ ms}$ de *overhead* de *IPC* + despacho do *shard* Python por passo, a menos que sobreposição seja implementada.

---

## 6. Comparação Arquitetural Entre Todos os Quatro *Engines*

### 6.1 Comparação Estrutural de *Pipeline*

```mermaid
flowchart TD
    subgraph VLLM["vLLM V1 (Python + ZMQ Multiprocesso)"]
        V_API["Processo APIServer\n(HTTP + Fast Tokenizer)"] -->|"ZMQ IPC"| V_Core["Processo EngineCore\n(Unified Scheduler + KV Mgr)"]
        V_Core -->|"Atualizações Delta ZMQ"| V_Work["Processo Worker\n(torch.compile + CUDA Graphs)"]
    end

    subgraph SGL["SGLang (Python + Overlap + Radix)"]
        S_API["TokenizerManager / DSL\n(HTTP + Async Detok)"] -->|"ZMQ IPC"| S_Sched["Processo Scheduler\n(RadixCache + Zero-Overhead Overlap)"]
        S_Sched -->|"Stream FutureIndices"| S_Work["TpModelWorker\n(FlashInfer + CUDA Graphs)"]
    end

    subgraph TRT["TensorRT-LLM (Runtime C++ AoT)"]
        T_Build["Build AoT: trtllm-build\n(Graph Fusion + Plano .engine)"] -.->|"Carregado na Inicialização"| T_Exec
        T_API["Frontend C++ / Triton\n(HTTP/gRPC + Tokenizer)"] --> T_Exec["Runtime C++ Executor\n(BatchManager + KvCacheManager)"]
        T_Exec -->|"enqueueV3 C++ Zero-GIL"| T_GPU["TensorRT Engine + XQA\n(NCCL Fusionado + Kernels FP8/FP4)"]
    end

    subgraph TGI["Hugging Face TGI (Híbrido Rust + Python)"]
        H_Router["Router Rust (tokio/axum)\n(HTTP + Rust Tokenizers + Fila)"] -->|"UDS gRPC (Deltas Prefill/Decode)"| H_Shard["Model Shards Python\n(PyTorch + FlashAttn/PagedAttn)"]
    end
```

### 6.2 Linha do Tempo de Execução Ponta a Ponta de uma Requisição HTTP

```mermaid
sequenceDiagram
    autonumber
    participant Client as Cliente HTTP
    participant Front as Frontend / API Server
    participant Tok as Tokenizer
    participant Sched as Escalonador + KV Mgr
    participant GPU as Worker GPU do Modelo

    Client->>Front: POST /v1/chat/completions (prompt, schema)
    Front->>Tok: Codifica string do prompt -> token_ids
    Tok-->>Front: prompt_ids [L_in]
    Front->>Sched: Submete Requisição (IPC / Fila)
    Sched->>Sched: Busca Prefix Cache & Aloca Blocos KV Físicos
    Sched->>GPU: Despacho Passo t (Batch Ragged de Prefill + Block Tables)
    GPU-->>Sched: Token amostrado y_1 (Future assíncrono / retorno IPC)
    Note right of Sched: Engines com overlap lançam Passo t+1 antes de ler y_1
    Sched-->>Front: Stream de token_id y_1
    Front->>Tok: Detokenização Incremental y_1 -> delta UTF-8
    Tok-->>Client: Chunk de conteúdo delta SSE

    loop Passos de Decode t+1 .. EOS
        Sched->>GPU: Despacho Passo t+k (1 token de decode + Block Tables)
        GPU-->>Sched: Token amostrado y_k
        Sched-->>Front: Stream y_k (ou sinaliza EOS & libera blocos KV)
        Front-->>Client: Delta SSE / [DONE]
    end
```

### 6.3 Matriz Abrangente de *Trade-Offs* de Engenharia

| Dimensão | **vLLM (V1)** | **SGLang** | **TensorRT-LLM** | **TGI** |
| :--- | :--- | :--- | :--- | :--- |
| **Modelo de Compilação** | *JIT*: `torch.compile` (por partes) + *CUDA Graphs* | *JIT*: *Torch* + *FlashInfer*/*Triton* + *CUDA Graphs* | ***AoT*:** `trtllm-build` compila planos `.engine` estáticos *(backend PyTorch também surgindo)* | *JIT* / *Eager* PyTorch + *CUDA Graphs* + *FlashAttn*/*Marlin* |
| **Linguagem do *Hot Path*** | Python (`EngineCore` + `Worker`) + *kernels* C++/CUDA | Python (escalonador com *overlap*) + C++/CUDA/*Triton* | ***Runtime* C++ Puro** (`Executor`) + CUDA/*SASS* | **Rust** (`router`) + gRPC + **Python** (`model_shard`) |
| ***Overhead* de Escalonamento na CPU** | Muito Baixo no V1 (`EngineCore` isolado + *batch* persistente por *diff*) | **Quase Zero Exposto** (*overlap scheduler* assíncrono de 1 passo) | **Mínimo** (C++ *multi-threaded* nativo, zero *GIL*) | Baixo–Moderado (*router* Rust rápido, mas salto *UDS* gRPC por passo) |
| **Reuso de Prefixo *KV*** | *APC* por *hash* de bloco (granularidade `block_size`, ex.: 16) | ***RadixAttention*** (*Radix Tree* comprimida em nível de *token* + *LPM*) | Reuso de Bloco *KV* Paginado (baseado em *hash* no `KvCacheManager` C++) | *Prefix cache* em nível de bloco (em versões mais novas) |
| **Inicialização / *Time-to-Deploy*** | Rápido (segundos–minutos; carrega *Safetensors* diretamente) | Rápido (segundos–minutos; carrega *Safetensors* diretamente) | **Lento** (minutos–horas para compilar e autoajustar `.engine` por GPU/*TP*) | Rápido (segundos–minutos via *Safetensors* com `mmap`) |
| ***Constrained Decoding*** | Plugável (*XGrammar*, *Outlines*, *Guidance*) | **Primeira classe** (*XGrammar*/*Outlines* + *Jump-Forward* + *DSL*) | Integração C++ nativa de *XGrammar* / `llguidance` | `outlines-core` nativo dentro do *router* Rust |
| **Cenário de Produção Mais Adequado** | Suporte mais amplo a modelos/hardware (AMD/TPU/CUDA), *LoRA*, *serving* geral | Fluxos agênticos, reuso de prefixo *multi-turn*, JSON estruturado, alto *RPS* em modelos pequenos/médios | Pico bruto de *throughput*/latência em SKUs NVIDIA fixas (H100/B200) com configurações de modelo estáveis | Ingresso HTTP/*SSE* de alta concorrência fortemente integrado ao Hugging Face Hub |

---

## Navegação

* **Anterior:** [02 — Gerenciamento Paginado de Memória e *PagedAttention*](./02-paged-memory-management-pagedattention.md)
* [Visão Geral do Estágio 4](./README.md)
* **Próximo:** [04 — *Constrained Decoding* e Saídas Estruturadas](./04-constrained-decoding-structured-outputs.md)
