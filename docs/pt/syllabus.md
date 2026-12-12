# Engenharia de Inferência de LLMs — Syllabus Completo

[Voltar para Visão Geral](./README.md) | [Cronograma de Execução de 24 Semanas](./schedule.md)

Este *syllabus* unifica **12 estágios teóricos e técnicos** da engenharia de inferência de LLMs com **12 projetos práticos de portfólio**, organizando a progressão para que cada módulo teórico conduza diretamente à construção e ao *benchmark* do sistema correspondente.

O currículo é dividido em **4 Fases Macro**, cobrindo desde o *bare metal* (arquitetura de hardware e *kernels* de GPU) até implantação em *edge* e *unit economics* em produção.

---

## Fase 1: Fundamentos de Hardware, Silício e Anatomia do Modelo

*Foco: Compreender a física por trás da computação em GPU, gargalos de memória vs. computação e a matemática dos Transformers modernos.*

### Estágio 1: Fundamentos de Sistemas

* **Tópicos:** C/C++ ou Rust aplicados à inferência, *profiling* de desempenho em Python (`py-spy`, `cProfile`), internos do Linux (gerenciamento de memória, I/O), hierarquia de memória (L1/L2, RAM, NVMe) e modelos de execução CPU vs. GPU vs. NPU.
  * *Hierarquia de Memória e Barramentos:* Registradores, *caches* L1/L2/L3, DDR5 RAM, largura de banda *PCIe Gen4/Gen5*, NVMe e latência de acesso vs. *throughput*.
  * *Modelos de Execução de Hardware:* Arquitetura *MIMD*/*SIMD* (CPU), *SIMT*/massivamente paralela (GPU) e *Systolic Arrays* & *dataflow* dedicado (NPU).
  * *Internos do Linux para I/O e Memória:* Memória virtual, *Page Cache*, `mmap` (*memory-mapped files*), *zero-copy I/O*, *huge pages*, *pinned memory* (`mlock`) e topologia *NUMA*.
  * *C/C++ e Rust no Hot Path:* Gerenciamento manual de memória, *RAII*, *ownership/borrowing*, instruções vetoriais *SIMD* (AVX-512/NEON), paralelismo por *threads* (OpenMP / Rayon) e *zero-copy FFI* (`PyO3`/`maturin`, `nanobind`, protocolo *DLPack*).
  * *Profiling em Python:* Gargalos do *GIL*, *flamegraphs* (`py-spy`), *profiling* determinístico (`cProfile`), rastreamento de alocações (`tracemalloc`) e `torch.profiler`.
* **Entregável de Estudo:** Criar *scripts* de *profiling* identificando gargalos de CPU/*GIL* e *overhead* de transferência *PCIe* em *pipelines* simples de inferência.
  * *Passo 1 — Baseline e Flamegraphs:* Instrumentar um *loop* de *tokenization* + *forward pass* + *sampling* com `py-spy` e `torch.profiler` para isolar tempo de CPU vs. tempo ocioso de GPU.
  * *Passo 2 — Gargalos de Barramento (Host-to-Device):* Medir latência de cópia de tensores (`pin_memory=True` vs. *pageable memory*) e sincronizações implícitas (`tensor.item()`, `.cpu()`).
  * *Passo 3 — Carregamento e Aceleração do Hot Path:* Implementar leitura de pesos via `mmap` (Rust/C++) e reescrever o *sampler* ou pré-processamento em código nativo via *FFI*, validando a redução de latência.

### Estágio 2: Arquitetura de GPU e Silício Moderno

* **Tópicos:** Arquitetura *CUDA* e *Tensor Cores*, largura de banda *HBM3e*, *Streaming Multiprocessor (SM) occupancy*, especificidades das arquiteturas *Hopper* (H100/H200) e *Blackwell* (B200), designs *chiplet* e telemetria de hardware com `nvidia-smi` e *DCGM*.
  * *Hierarquia de Execução CUDA:* *Grids*, *Thread Blocks*, *Warps* (32 *threads*), execução *SIMT*, *warp divergence* e *warp scheduling*.
  * *Hierarquia de Memória da GPU:* Registradores por *thread*, *Shared Memory* (*SRAM*), *L1/L2 Cache*, *Global Memory* (*HBM3* / *HBM3e*) e *memory access coalescing*.
  * *Unidades de Computação:* *CUDA Cores* (FP32/INT32) vs. *Tensor Cores* (*MMA* — *Matrix Multiply-Accumulate* em FP16, BF16, FP8, FP4).
  * *Occupancy e Arquiteturas Modernas:* *SM Occupancy* (registradores e *shared memory* como limitadores), *Hopper* (*TMA* — *Tensor Memory Accelerator*, *Transformer Engine*, *NVLink 4.0*) e *Blackwell* (*chiplet dual-die*, *NVLink-C2C*, suporte nativo a *microscaling* *FP4*).
  * *Telemetria de Hardware:* `nvidia-smi dmon`, *DCGM* (*Data Center GPU Manager*), métricas *SM Active*, *SM Occupancy*, *Tensor Active* e *DRAM Bandwidth Utilization*.
* **Entregável de Estudo:** Mapear os limites teóricos de $\text{FLOP/s}$ e largura de banda de memória da GPU-alvo para futuros cálculos *Roofline*.
  * *Passo 1 — Levantamento de Especificações:* Extrair *boost clocks*, contagem de *SMs*, largura de barramento e velocidade *HBM*/*GDDR* para calcular o pico teórico de computação ($\text{FLOP/s}$) por precisão e largura de banda de memória ($\text{GB/s}$).
  * *Passo 2 — Cálculo do Ridge Point:* Determinar a intensidade aritmética crítica ($\text{FLOPs/Byte} = \frac{\text{Peak FLOP/s}}{\text{Peak Bandwidth}}$) que separa operações *memory-bound* de operações *compute-bound*.
  * *Passo 3 — Validação Empírica de Pico:* Executar *microbenchmarks* (*GEMM* denso grande e cópia vetorial *STREAM*) monitorados via *DCGM* para registrar o pico prático alcançável no silício real.

### Estágio 3: Anatomia de Inferência de *Transformers* e *MoE*

* **Tópicos:** Diferenças físicas entre **Prefill** (*compute-bound*) e **Decode** (*memory-bandwidth-bound*), matemática do *KV Cache*, memória de atenção, *arithmetic intensity*, roteamento *Mixture-of-Experts* (*MoE*) e escalabilidade para contextos longos.
  * *Anatomia das Fases de Inferência:* *Prefill* (multiplicação matriz-matriz *GEMM*, alta *arithmetic intensity*, *compute-bound*) vs. *Decode* (multiplicação matriz-vetor *GEMV*, baixa *arithmetic intensity*, *memory-bandwidth-bound*).
  * *Matemática do KV Cache:* Cálculo exato de bytes por *token* ($2 \times n_{\text{layers}} \times n_{\text{kv\_heads}} \times d_{\text{head}} \times \text{bytes\_per\_param}$), e o impacto de *MHA*, *MQA*, *GQA* e *MLA* (*Multi-Head Latent Attention*).
  * *Memória de Atenção e Contextos Longos:* Complexidade quadrática $O(N^2)$ de atenção vs. linearização de memória via *tiling*, escalonamento de *RoPE* e crescimento linear do *KV Cache* com o *batch size*.
  * *Arquiteturas Mixture-of-Experts (MoE):* Parâmetros totais vs. parâmetros ativos por *token*, redes de *gating* (roteamento *Top-K*), *expert capacity* e gargalos de leitura de pesos em *HBM* durante *decode*.
  * *Métricas de Eficiência:* *Arithmetic intensity* por camada (*QKV proj*, *Attention*, *FFN*/*MoE*), *MFU* (*Model FLOPs Utilization*) e *MBU* (*Model Bandwidth Utilization*).
* **Entregável de Estudo:** Implementar uma calculadora analítica (em Python) que prevê o consumo exato de VRAM do *KV Cache* e o *MFU* teórico dados o *batch size* e o comprimento da sequência.
  * *Passo 1 — Modelagem de Parâmetros e KV Cache:* Implementar um *parser* de `config.json` do Hugging Face calculando a VRAM estática dos pesos e a curva de crescimento dinâmico do *KV Cache* por *batch* e comprimento de contexto.
  * *Passo 2 — Estimativa de FLOPs e Bytes Movidos:* Calcular *FLOPs* exatos e bytes transferidos em *HBM* por *forward pass* separadamente para *Prefill* e *Decode* (suportando modelos densos e *MoE*).
  * *Passo 3 — Calibração no PyTorch:* Validar as previsões de memória contra `torch.cuda.max_memory_allocated()` e comparar o tempo mínimo teórico (via *Roofline*) contra a latência real medida.

---

## Fase 2: *Serving Engines*, Memória e Compressão

*Foco: Dominar frameworks de serving em produção, otimizar o uso de memória e compactar modelos sem destruir a qualidade de saída.*

### Estágio 4: *Serving Engines* e *Constrained Decoding*

* **Tópicos:** Arquitetura interna de vLLM, SGLang, TGI e TensorRT-LLM; *Continuous Batching*, *PagedAttention*, decodificação estruturada de saída e geração guiada por gramática.
  * *Escalonamento Dinâmico:* *Static batching* vs. *Continuous Batching* (*iteration-level scheduling*), filas de *prefill*/*decode* e *request preemption*.
  * *Gerenciamento Paginado de Memória:* *PagedAttention*, tabelas de blocos físicos/lógicos, eliminação de fragmentação interna/externa e *Copy-on-Write* para *beam search* / *parallel sampling*.
  * *Arquiteturas de Engines:* *Loop* de execução do vLLM, *RadixAttention* e *frontend DSL* do SGLang, compilação de grafos *ahead-of-time* do TensorRT-LLM e arquitetura Rust/Python do TGI.
  * *Constrained Decoding (Saídas Estruturadas):* Expressões regulares, *Context-Free Grammars* (*CFG*), autômatos finitos determinísticos (*DFA*), autômatos com pilha (*pushdown automata*) e compilação de esquemas JSON/Pydantic em máscaras de vocabulário.
  * *Logit Masking & Jump-Forward Decoding:* Aplicação de $-\infty$ a *tokens* inválidos antes do *softmax* e avanço determinístico de múltiplos *tokens* estruturais sem executar um *forward pass*.
* **Projeto Prático 4 — *Grammar-Constrained Decoding Engine*:** Implementar um *loop* de *sampling* customizado usando *Context-Free Grammars* (*CFG*) ou máquinas de estados finitos para garantir 100% de saídas JSON/Pydantic válidas no nível de *logit*/*token*.
  * *O que demonstra:* Capacidade de garantir contratos determinísticos de dados para agentes sem depender de *prompt engineering* frágil.

### Estágio 5: *KV Cache* e Hierarquias de Memória

* **Tópicos:** *Prefix Caching* (*RadixAttention*), *Chunked Prefill*, quantização de *KV Cache* (*FP8*/*INT8*), *offloading* hierárquico (`GPU → CPU → SSD`), reuso em sessões *multi-turn* e políticas de despejo (*LRU*).
  * *Reuso de Contexto:* *Automatic Prefix Caching* baseado em *hash* de blocos (*APC* no vLLM) vs. árvores de prefixo dinâmicas (*RadixTree* no SGLang).
  * *Escalonamento Híbrido:* *Chunked Prefill* (fatiamento de *prompts* longos para misturar *tokens* de *prefill* e *decode* no mesmo *batch* e evitar picos de *ITL*).
  * *Compressão de Estado:* Quantização dinâmica/estática do *KV Cache* (*FP8 E4M3*, *INT8*, *INT4*) e escalonamento *per-channel*/*per-token* para mitigar *outliers*.
  * *Hierarquia de Offloading:* Movimentação assíncrona entre VRAM, *Pinned Host RAM* (`cudaMemcpyAsync` em *CUDA Streams* dedicadas) e armazenamento NVMe (*GPUDirect Storage* / Linux `io_uring`).
  * *Políticas de Gerenciamento:* Políticas de despejo de *cache* (*LRU*, *LFU*, despejo sensível à prioridade para sessões ativas) e prevenção de *thrashing* entre camadas de memória.
* **Projeto Prático 3 — *Hierarchical KV-Cache Offloader*:** Construir um gerenciador de memória que faz *spill* assíncrono de blocos *KV* inativos da VRAM da GPU para a RAM da CPU e depois para SSD NVMe sem paralisar o *loop* de *decode*.
  * *O que demonstra:* Capacidade de servir agentes com contexto massivo mantendo os custos de VRAM sob controle.

### Estágio 6: Quantização e Compressão em Escala

* **Tópicos:** Formatos *FP4*, *FP8* e *INT8*; métodos de quantização pós-treinamento (*AWQ*, *GPTQ*); esparsidade; *serving* em *mixed-precision*; e avaliação rigorosa de queda de *perplexity* vs. ganhos de latência/*throughput*.
  * *Representação Numérica:* Ponto flutuante de baixa precisão (*FP8 E4M3/E5M2*, *FP4* / *NF4* / *MXFP4*), inteiros simétricos/assimétricos (*INT8*, *INT4*) e fatores de escala (*per-tensor*, *per-channel*, *group-wise*).
  * *Outliers e Calibração:* *Activation outliers* em modelos grandes, *SmoothQuant* (migrando dificuldade de quantização das ativações para os pesos), *AWQ* (*Activation-Aware Weight Quantization*) e *GPTQ* (aproximação Hessiana).
  * *Execução em Hardware:* Quantização *weight-only* (*W4A16* — dequantização *on-the-fly* em registradores para acelerar *decode* *memory-bound*) vs. quantização *Weight-Activation* (*W8A8* / *FP8* — uso direto de *Tensor Cores* para acelerar *prefill* *compute-bound*).
  * *Esparsidade:* Esparsidade estruturada 2:4 (*NVIDIA Sparse Tensor Cores*) e *pruning* pós-treinamento.
  * *Avaliação Científica de Qualidade:* Cálculo de *perplexity* (WikiText-2 / C4), divergência *KL* em distribuições de *logits* e suítes de avaliação de raciocínio/código (`lm-evaluation-harness`).
* **Projeto Prático 6 — *FP4 Quantization & Calibration Pipeline*:** Calibrar um modelo aberto para *FP4*/*INT4*, medir a degradação exata de *perplexity* (e *benchmarks* de raciocínio) e comparar ganhos de latência e redução de VRAM contra *FP16*/*BF16*.
  * *O que demonstra:* Capacidade de comprimir modelos para caber em hardware menor provando matematicamente o *trade-off* de qualidade.

---

## Fase 3: *Kernels*, Paralelismo Avançado e Sistemas Distribuídos

*Foco: Escrever código de baixo nível próximo ao silício e escalar modelos gigantes (densos e MoE) entre múltiplas GPUs e nós.*

### Estágio 7: *Speculative Decoding* e Paralelismo Avançado

* **Tópicos:** *Pipelines* *Draft-Target*, cabeças *Medusa* e *EAGLE*, *Tensor Parallelism* (*TP*) vs. *Pipeline Parallelism* (*PP*) vs. *Expert Parallelism* (*EP*), e *Sequence Parallelism* (*Ring Attention*) para contextos ultra-longos.
  * *Fundamentos de Speculative Decoding:* Quebra do gargalo *memory-bound* do *decode* via verificação paralela, e algoritmo modificado de *rejection sampling* (garantindo matematicamente a preservação exata da distribuição do modelo *target*).
  * *Arquiteturas de Drafting:* Modelos *draft* independentes (*Draft-Target*), cabeças auxiliares de decodificação multi-*token* (*Medusa*), extrapolação em nível de *features* (*EAGLE* / *EAGLE-2*) e *drafting* *model-free* (*n-gram* / *Lookahead decoding*).
  * *Paralelismo Intra-Camada e Inter-Camada:* *Tensor Parallelism* (estilo Megatron-LM, particionamento por linha/coluna com `AllReduce`) vs. *Pipeline Parallelism* (*micro-batching*, redução de *pipeline bubbles*).
  * *Paralelismo Especializado:* *Expert Parallelism* (*EP* para *MoE*) e *Sequence / Context Parallelism* (*Ulysses*, *Ring Attention* sobrepondo comunicação *P2P* e computação de atenção).
  * *Comunicação Coletiva:* Primitivas *NCCL* (`AllReduce`, `AllGather`, `ReduceScatter`, `AllToAll`) e o impacto da topologia de interconexão na latência por *token*.
* **Projeto Prático 7 — *Speculative Decoding Harness*:** Configurar um modelo *draft* leve (ex.: 2B) rodando localmente para propor múltiplos *tokens* candidatos que são verificados em um único *forward pass* por um modelo *target* pesado (ex.: 70B).
  * *O que demonstra:* Domínio da física *memory-bound* do *decode* para alcançar ~2x de *speedup* sem alterar a distribuição matemática de saída.

### Estágio 8: Otimização em Nível de *Kernel*

* **Tópicos:** Programação em *Triton*, *FlashAttention-3*, *CUDA Graphs*, *operator fusion*, *kernels* customizados de atenção, *profiling* profundo com NVIDIA *Nsight Compute* e análise pelo modelo *Roofline*.
  * *Modelo de Programação Triton:* *Block-level programming*, `tl.program_id`, aritmética de ponteiros, máscaras de fronteira e *autotuning* de `BLOCK_SIZE` e `num_warps`.
  * *Otimização de Memória em Kernel:* Leituras/escritas coalescidas em *HBM*, uso explícito de *SRAM* (*Shared Memory*), prevenção de *bank conflicts* e cargas vetorizadas.
  * *Operator Fusion e CUDA Graphs:* Fusão de *kernels* (combinando *RMSNorm* + *Residual Add* + Quantização em um único passo de leitura/escrita em *HBM*) e captura de *CUDA Graph* para eliminar *overhead* de lançamento de *kernel* pela CPU.
  * *Algoritmos Exatos de Atenção:* *Online Softmax*, *tiling* de Q/K/V em *SRAM* (*FlashAttention-2*) e assincronia *warp-specialized* + *FP8* com *TMA* no *Hopper* (*FlashAttention-3*).
  * *Profiling e Análise Roofline:* NVIDIA *Nsight Compute* (`ncu`), leitura das métricas *Memory Throughput*, *Compute (SM) Throughput* e *Warp Stall Reasons*, e plotagem empírica em gráfico *Roofline*.
* **Projeto Prático 1 — *Custom Triton Kernel Optimizer*:** Escrever um *kernel* fusionado de *RMSNorm* ou *FlashAttention* em *Triton*, fazer *profiling* de utilização de largura de banda de memória via *Nsight Compute* e comparar com PyTorch nativo (`torch.compile`).
  * *O que demonstra:* Proficiência em otimização em nível de silício e análise *Roofline*, indo muito além do uso de APIs prontas.

### Estágio 9: Inferência Distribuída e Desagregada

* **Tópicos:** *Serving* multi-nó, interconexões *NVLink*, *InfiniBand* e *RDMA*, *pools* desagregados de *Prefill* e *Decode*, *expert parallelism* em *MoE* e ajuste da razão de nós *Prefill*/*Decode*.
  * *Malhas de Rede de Alta Velocidade:* *NVLink* / *NVSwitch* (intra-nó), *InfiniBand*, *RoCEv2*, *RDMA* (*Remote Direct Memory Access*) e *GPUDirect RDMA* (transferência GPU-para-GPU inter-nó ignorando a CPU).
  * *Arquitetura Desagregada (Prefill/Decode Disaggregation):* Separação física de instâncias de *Prefill* (otimizadas para computação densa) e instâncias de *Decode* (otimizadas para largura de banda de memória), eliminando interferência de *prefill* no *ITL*.
  * *Transporte de Estado:* Serialização e transferência direta de blocos de *KV Cache* da instância de *Prefill* para a instância de *Decode* via *RDMA*/*NIXL*.
  * *Engenharia de Sistemas MoE Distribuídos:* Roteamento de *tokens* *All-to-All* entre GPUs, *expert load imbalance*, *capacity factor*, roteamento redundante de *hot experts* e sobreposição computação/comunicação.
  * *Dimensionamento de Cluster:* Cálculo da razão *Prefill-to-Decode* com base nas distribuições de comprimento de entrada vs. saída e metas de *SLO* (*TTFT* vs. *ITL*).
* **Projetos Práticos (Executar em sequência ou integrados):**
  * **Projeto 2 — *Disaggregated Prefill/Decode Cluster*:** Orquestrar o roteamento onde *prefills* pesados em computação vão para GPUs de alto FLOP/s (ex.: H100) e *decodes* limitados por memória vão para GPUs otimizadas em largura de banda/custo (ex.: L40S), transferindo o *KV Cache* via *RDMA*/*InfiniBand*. (*Demonstra maximização de MFU ao separar as duas fases físicas da inferência*).
  * **Projeto 5 — *MoE Expert-Parallel Router*:** Fazer *sharding* dos pesos de um modelo *Mixture-of-Experts* entre múltiplas GPUs, otimizando o *overhead* de comunicação *all-to-all* e balanceando a carga entre *experts*. (*Demonstra capacidade de operar arquiteturas esparsas de fronteira em escala*).

---

## Fase 4: FinOps, Roteamento Inteligente, *Edge* e Portfólio

*Foco: Transformar infraestrutura técnica em sistemas resilientes e economicamente viáveis, respaldados por benchmarks públicos.*

### Estágio 10: *Autoscaling*, FinOps e Economia de Inferência

* **Tópicos:** *Autoscaling* baseado em fila (*KEDA*), mitigação de *cold start* (carregamento rápido de pesos via *GDS*/S3), orquestração de GPUs *Spot*, modelagem de custo por milhão de *tokens*, rastreamento de *MFU* e orçamento por *tenant*.
  * *Autoscaling Orientado a Métricas de Inferência:* Por que utilização de CPU/GPU falha para LLMs; escalonamento via *KEDA* usando profundidade da fila de requisições, *tokens* aguardando *prefill* e saturação de blocos de *KV Cache*.
  * *Mitigação de Cold Start:* Imagens de contêiner otimizadas (*lazy pulling* / *eStargz*), *streaming* paralelo de *checkpoints* do S3/NVMe diretamente para VRAM (*GPUDirect Storage* / *Run:ai Model Streamer*) e *cache* rápido em armazenamento local.
  * *Orquestração Spot e Resiliência:* Tratamento de sinais de interrupção (*spot preemption notices*), *graceful draining* de conexões *SSE*/*streaming* ativas e migração de estado.
  * *Unit Economics de Inferência:* Fórmula de custo por 1M de *tokens* de entrada/saída em função do custo horário da GPU, *MFU* real e taxa média de ocupação; curvas de custo vs. *batch size*.
  * *Governança Multi-Tenant:* Contabilização precisa de *tokens* (*prompt* + *completion* + *cached tokens*), cotas dinâmicas e isolamento de recursos.
* **Projeto Prático 8 — *Queue-Based GPU Autoscaler (FinOps)*:** Construir um *autoscaler* orientado por *KEDA* que provisiona instâncias GPU *Spot* com base na profundidade da fila de *tokens* pendentes e executa *drain* gracioso quando a fila esvazia.
  * *O que demonstra:* Mentalidade de *unit economics*, evitando que GPUs ociosas queimem orçamento.

### Estágio 11: *AI Gateway*, Roteamento e Confiabilidade

* **Tópicos:** Roteamento inteligente de modelos, cadeias de *fallback*, *semantic caching*, *rate limiting* baseado em *tokens* (*TPM*/*RPM*), *SLOs* de *TTFT* (*Time to First Token*) e *ITL* (*Inter-Token Latency*), roteamento *session-aware* para agentes, observabilidade e *chaos testing*.
  * *Roteamento Dinâmico e Model Cascading:* Classificação de complexidade de *prompt* (entropia de *tokens*, classificadores leves treinados, regras estruturais) para rotear entre modelos locais pequenos e grandes modelos de fronteira.
  * *Semantic Caching:* Modelos de *embedding* de baixa latência, bancos vetoriais em memória (*HNSW*), calibração de limiar de similaridade de cosseno para evitar falsos positivos e invalidação baseada em contexto.
  * *Roteamento Session-Aware (Sticky/Prefix-Aware Routing):* Direcionamento de turnos subsequentes do mesmo agente ou prefixos compartilhados para a réplica específica que já mantém o *KV Cache* aquecido em VRAM.
  * *Controle de Tráfego e Confiabilidade:* *Rate limiting* em *token-bucket* baseado em estimativa de *tokens* (*TPM*), *circuit breakers*, *retries* com *exponential backoff* e cadeias de *fallback* multi-provedor/multi-região.
  * *Observabilidade e Chaos Engineering:* Métricas granulares (*TTFT*, *ITL*/*TPOT*, latência *E2E*, *cache hit ratio*, *queue time*) via OpenTelemetry/Prometheus e injeção controlada de falhas (HTTP 503, picos de latência, queda de réplicas).
* **Projetos Práticos (Componentes do mesmo *Gateway*):**
  * **Projeto 9 — *Semantic AI Gateway & Cache*:** Gerar *embeddings* para *prompts* recebidos, consultar um índice vetorial para >98% de similaridade e retornar respostas em *cache* sem acionar a GPU. (*Demonstra que o token mais rápido e barato é aquele nunca gerado*).
  * **Projeto 10 — *Multi-Model Complexity Router*:** Analisar entropia ou complexidade do *prompt* para rotear consultas simples para um modelo 8B quantizado local e raciocínio complexo para um modelo de fronteira (ex.: 405B). (*Demonstra redução drástica de custo sem degradação de UX*).

### Estágio 12: Inferência em *Edge* e Portfólio

* **Tópicos:** Inferência *on-device* (*MLX* para Apple Silicon, `llama.cpp`, *WebGPU* no navegador), publicação de *benchmarks* rigorosos (latência, *throughput*, custo), escrita técnica sobre otimização de *kernels* e *teardowns* de arquitetura.
  * *Runtimes de Edge e Arquitetura Unificada:* `llama.cpp` e formato *GGUF* (quantização *K-quants*, execução híbrida CPU/GPU), *MLX* (aproveitando memória unificada *zero-copy* no Apple Silicon) e *WebGPU* (*compute shaders* *WGSL* executando modelos no navegador do cliente).
  * *Arquiteturas Hybrid Cloud-Edge:* Detecção de degradação/queda na nuvem e *failover* transparente para modelos locais compactos (1B–4B) preservando a continuidade da aplicação.
  * *Metodologia Científica de Benchmarking:* *Warmup* adequado de GPU, geração realista de tráfego (distribuições de chegada de *Poisson*, *datasets* com distribuições reais de entrada/saída como ShareGPT), isolamento de ruído e medição de percentis (P50, P95, P99).
  * *Análise de Fronteira de Pareto:* Plotagem e interpretação de curvas de *Pareto* relacionando **Custo por 1M de *tokens* vs. *TTFT* vs. *Throughput* Total por GPU** sob restrições estritas de *SLA*.
  * *Comunicação Técnica de Engenharia:* Estruturação de *teardowns* arquiteturais, análise de código-fonte/*assembly* (*PTX*/*SASS*) e publicação de artefatos 100% reproduzíveis.
* **Projetos Práticos (*Capstone* e *Showcase*):**
  * **Projeto 11 — *WebGPU / MLX Edge Fallback*:** Executar um modelo ~3B diretamente no navegador (via *WebGPU*) ou localmente no Apple Silicon (via *MLX*) como mecanismo automático de sobrevivência quando a API em nuvem retornar HTTP 503. (*Demonstra arquitetura resiliente que empurra computação para o edge durante falhas na nuvem*).
  * **Projeto 12 — *Public Inference Benchmark Teardown*:** Publicar um artigo técnico completo contendo curvas de *Pareto* (**Custo vs. *TTFT* vs. *Throughput***) comparando vLLM, SGLang e TensorRT-LLM em configurações específicas de hardware. (*Demonstra rigor científico na avaliação de infraestrutura e comunicação técnica de alto nível*).

---

## Mapeamento Estágio-para-Projeto

| Fase | Estágio Teórico | Projeto Prático Correspondente |
| --- | --- | --- |
| **1. Silício e Anatomia** | Estágios 1, 2 e 3 | Calculadoras de *KV Cache* / *MFU* e *Profiling* de Hardware |
| **2. *Engines* e Memória** | Estágio 4: *Serving Engines* | **Projeto 4:** *Grammar-Constrained Decoding Engine* |
| **2. *Engines* e Memória** | Estágio 5: Hierarquias de *KV Cache* | **Projeto 3:** *Hierarchical KV-Cache Offloader* |
| **2. *Engines* e Memória** | Estágio 6: Quantização | **Projeto 6:** *FP4 Quantization & Calibration Pipeline* |
| **3. *Kernels* e Escala** | Estágio 7: *Speculative Decoding* | **Projeto 7:** *Speculative Decoding Harness* |
| **3. *Kernels* e Escala** | Estágio 8: Otimização de *Kernels* | **Projeto 1:** *Custom Triton Kernel Optimizer* |
| **3. *Kernels* e Escala** | Estágio 9: Inferência Distribuída | **Projeto 2:** *Disaggregated Prefill/Decode Cluster*<br>**Projeto 5:** *MoE Expert-Parallel Router* |
| **4. Produção e Portfólio** | Estágio 10: *Autoscaling* e FinOps | **Projeto 8:** *Queue-Based GPU Autoscaler* |
| **4. Produção e Portfólio** | Estágio 11: *AI Gateway* e Confiabilidade | **Projeto 9:** *Semantic AI Gateway & Cache*<br>**Projeto 10:** *Multi-Model Complexity Router* |
| **4. Produção e Portfólio** | Estágio 12: *Edge* e Portfólio | **Projeto 11:** *WebGPU / MLX Edge Fallback*<br>**Projeto 12:** *Public Inference Benchmark Teardown* |
