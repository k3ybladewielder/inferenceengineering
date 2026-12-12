# 01 — Modelo de Programação *Triton*

[Índice do Estágio 8](./README.md) | [Próximo: Otimização de Memória em *Kernel*](./02-kernel-memory-optimization.md)

---

Este documento explica como o ***Triton*** permite que engenheiros escrevam programas rápidos de GPU para inferência de *Large Language Models* (*LLMs*) em Python operando sobre blocos retangulares de dados em vez de *threads* individuais. Antes de mergulhar no código e nos detalhes internos do compilador, a seção abaixo define cada termo de hardware, compilador e inferência usado ao longo deste guia em ordem de dependência.

## Conceitos e Terminologia Principais

### 1. Hardware de GPU e Hierarquia de Memória
* **GPU (*Graphics Processing Unit*) e *SM* (*Streaming Multiprocessor*):** Uma GPU contém de dezenas a mais de uma centena de unidades independentes de computação chamadas ***Streaming Multiprocessors* (*SMs*)** (ex.: 132 *SMs* em uma NVIDIA H100). Cada *SM* contém unidades aritméticas, *warp schedulers*, registradores e memória rápida *on-chip*.
* ***Kernel*:** Uma função compilada para executar em paralelo em uma GPU através de muitos trabalhadores.
* ***HBM* (*High Bandwidth Memory*, ex.: *HBM3* / *HBM3e*):** A grande memória principal *off-chip* da GPU (ex.: 80 GB em uma H100). Ela oferece alta capacidade e largura de banda (~3.35 TB/s na H100), mas leva ~400–800 ciclos de *clock* para retornar dados.
* ***L2 Cache* e *L1 Cache*:** *Caches* de memória gerenciados por hardware que armazenam dados da *HBM* usados recentemente. O ***L2 cache*** (~50 MB na H100) é compartilhado entre todos os *SMs*; o ***L1 cache*** é pequeno e privado de um único *SM*.
* ***SRAM* (*Static Random-Access Memory*) / *Shared Memory* (`__shared__`):** Memória *on-chip* rápida e gerenciada pelo programador (~20–30 ciclos de latência) localizada dentro de cada *SM* (fisicamente unificada com o *L1 cache*).
* **Registradores e *Register File* (*RF*):** O armazenamento mais rápido e menor de uma GPU (acesso em 0 ciclo), privado para cada *thread* dentro de um *SM*. Se um *kernel* usar registradores demais (excedendo o limite de 255 registradores por *thread*), variáveis excedentes sofrem ***spill*** para a lenta *HBM* *off-chip* (*"local memory"*).
* ***Cache Line* (128B) e *Memory Coalescing*:** Controladores de memória de GPU buscam dados da *HBM* em ***cache lines*** alinhadas de 128 bytes (e setores de 32 bytes). O ***coalescing*** ocorre quando *threads* adjacentes requisitam endereços de memória adjacentes para que suas requisições se fundam no menor número possível de transferências de *cache-line*.
* **Ponteiro de Memória Virtual, *Stride* e *Page Fault*:** Um **ponteiro** armazena um endereço de memória virtual. ***Stride*** é o número de elementos a pular na memória para avançar 1 passo ao longo de uma dimensão do tensor. Ler ou escrever fora de páginas de memória virtual mapeadas causa um ***page fault*** (um erro CUDA `illegal memory access`).

### 2. Modelos de Execução em GPU (*CUDA SIMT* vs. *Triton SPMD*)
* ***Thread* e *Warp*:** Uma ***thread*** é a menor unidade sequencial de execução em uma GPU. Um ***warp*** é um grupo de 32 *threads* que executam exatamente a mesma instrução simultaneamente em passo travado (*lockstep*).
* ***Thread Block* / *CTA* (*Cooperative Thread Array*):** Um grupo de *warps* (até 1.024 *threads*) atribuído em conjunto a um *SM* para que possam compartilhar *SRAM* e sincronizar.
* ***CUDA C++* e *SIMT* (*Single Instruction, Multiple Threads*):** O modelo de programação de GPU da NVIDIA baseado em C++. Em ***SIMT***, o programador escreve código para uma única *thread* escalar (`threadIdx` dentro de um bloco `blockIdx`), e o hardware agrupa 32 *threads* em um *warp*.
* **Divergência de Fluxo de Controle (*Control Flow Divergence*):** Em *SIMT*, se *threads* dentro do mesmo *warp* tomarem ramos `if/else` diferentes, o hardware executa ambos os caminhos sequencialmente com as *threads* não correspondentes mascaradas, reduzindo a eficiência.
* **Barreiras de Sincronização (`__syncthreads()`, `bar.sync`, `mbarrier`):** Instruções que pausam todos os *warps* em um *CTA* até que cada *warp* alcance a barreira, garantindo que escritas em *SRAM* estejam visíveis antes de leituras.
* ***Warp Shuffle* (`__shfl_xor_sync`, `shfl.sync.bfly`):** Uma instrução rápida de hardware que troca valores de registradores diretamente entre *threads* no *mesmo* *warp* sem usar *SRAM*.
* ***Bank Conflicts* e *XOR Swizzling*:** A *SRAM* é dividida em 32 ***banks*** independentes de 4 bytes. Se múltiplas *threads* em um *warp* acessarem endereços diferentes no mesmo banco simultaneamente, o hardware as serializa (***bank conflict***). ***XOR swizzling*** permuta índices de coluna usando XOR bit a bit para que acessos concorrentes atinjam bancos distintos.
* ***SPMD* (*Single Program, Multiple Data*) e *Program Instance* (`tl.program_id`):** Um modelo de execução onde trabalhadores independentes executam o mesmo programa em fatias de dados diferentes. No ***Triton***, cada trabalhador é uma ***Program Instance*** (compilada para um *CTA*) identificada por `tl.program_id(axis)` (análoga ao `blockIdx` do *CUDA*).
* ***Triton*, `@triton.jit`, *Tile* (`tl.tensor`) e `tl.constexpr`:** ***Triton*** é uma linguagem e compilador Python para GPU (`@triton.jit` marca um *kernel* para compilação). Em vez de *threads* escalares, variáveis no *Triton* são blocos retangulares multidimensionais de dados chamados ***tiles*** (`tl.tensor`) cujas dimensões devem ser constantes potência de dois em tempo de compilação (`tl.constexpr`).

### 3. Formatos Numéricos, Unidades de Hardware e Instruções de Memória
* **Formatos de Precisão (`FP32`, `FP16`, `BF16`, `FP8`, `int32`, `int64`):**
  * `FP32` (ponto flutuante de 32 bits, 4 bytes): precisão simples padrão usada para acumulação exata.
  * `FP16` / `BF16` (ponto flutuante de 16 bits, 2 bytes): formatos de meia precisão usados para pesos e ativações de *LLMs* (`BF16` mantém a ampla faixa numérica do *FP32*).
  * `FP8` (ponto flutuante de 8 bits, 1 byte): formato ultracompacto para inferência de alto *throughput*.
  * `int32` / `int64`: inteiros com sinal de 32 bits e 64 bits usados para índices e aritmética de ponteiros.
* ***Tensor Cores* e *MMA* (`wmma`, `mma.sync`, `wgmma`, `nvidia_mma`, `tl.dot`):** Hardware dedicado de matemática matricial dentro de cada *SM* que executa instruções rápidas de *Matrix Multiply-Accumulate* (***MMA***) sobre *tiles* (`tl.dot` no *Triton*).
* **Cargas/Armazenamentos Vetorizados (`LDG.E.128`, `STG`) e Cargas Predicadas (`@P0 LDG.E`, `SEL`):** Instruções **vetorizadas** carregam ou armazenam 128 bits (16 bytes) por *thread* em uma instrução em vez de múltiplas cargas estreitas. Cargas **predicadas** (`mask=` no *Triton*) suprimem transações *HBM* para faixas fora dos limites, e `SEL` (*select*) preenche registradores mascarados com um valor de *fallback* seguro (`other=`).
* ***Prefetching* Assíncrono (`cp.async`, *TMA*, `num_stages`):** Motores de cópia em hardware (`cp.async` no *Ampere*, ***TMA* — *Tensor Memory Accelerator*** no *Hopper*) que transmitem *tiles* da *HBM* para *buffers* circulares em anel na *SRAM* (com profundidade `num_stages`) em segundo plano enquanto os *SMs* computam em *tiles* anteriores.
* **Modificadores de *Cache* *PTX* (`.ca`, `.cg`) e Políticas de Despejo (`evict_first`, `evict_last`):** Dicas de baixo nível controlando se cargas fazem *cache* em L1+L2 (`.ca`) ou apenas L2 (`.cg`), e se dados em *streaming* são marcados para despejo precoce do L2 (`evict_first`) para proteger dados reutilizáveis (`evict_last`).

### 4. Pilha do Compilador, *Autotuning* e Conceitos de Inferência de *LLM*
* **Pipeline de Compilação do *Triton* (`AST`, `SSA`, `TTIR`, `TTGIR`, `LLVM IR`, `PTX`, `SASS`, `CUTLASS`):**
  * ***AST* (*Abstract Syntax Tree*):** Estrutura em árvore do código Python do *kernel*.
  * ***SSA* (*Static Single Assignment*):** Forma de compilador onde cada variável é atribuída uma única vez.
  * ***TTIR* (*Triton IR*):** Representação intermediária em nível de *tile* agnóstica ao hardware.
  * ***TTGIR* (*Triton GPU IR*):** *IR* específica de GPU que atribui *layouts* de registradores/*SRAM* (`#triton_gpu.blocked`, `#triton_gpu.shared`, `#triton_gpu.nvidia_mma`, `#triton_gpu.dot_op`), insere `bar.sync` e agenda `cp.async`.
  * ***LLVM IR* e *NVVM* / *NVPTX*:** *IR* de compilador de baixo nível reduzida para ***PTX*** (*assembly* virtual independente de hardware da NVIDIA).
  * ***SASS* (`ptxas` / *Cubin*):** Código de máquina nativo de *SM* montado pelo `ptxas`. ***CUTLASS*** é a biblioteca de *templates* C++ ajustada manualmente pela NVIDIA para matemática matricial.
* ***Launch Grid*, `cuLaunchKernel` e *GigaThread Engine*:** Lançar um *kernel* via `cuLaunchKernel` especifica um ***grid*** 1D/2D/3D de *program instances*, o qual a ***GigaThread Engine*** da GPU despacha em ondas pelos *SMs*.
* ***L2 Cache Swizzling* (`tl.swizzle2d`, `GROUP_SIZE_M`):** Reordenar índices de *grid* 2D para que *SMs* executem um quadrado compacto de *tiles* de saída concorrentemente, maximizando acertos no *L2 cache* compartilhado.
* ***Autotuning* (`@triton.autotune`, `BLOCK_SIZE`, `num_warps`, `num_stages`):** Fazer *benchmark* de tamanhos de *tile* candidatos (`BLOCK_SIZE`), *warps* por *CTA* (`num_warps`) e estágios de *pipeline* (`num_stages`) na primeira execução para um determinado formato de entrada e armazenar em *cache* a configuração mais rápida.
* ***GEMM* e Intensidade Aritmética:** ***GEMM*** é Multiplicação Geral de Matrizes ($C = A \times B$). **Intensidade aritmética** são *FLOPs* realizados por byte movido da memória; *kernels* ***memory-bandwidth-bound*** esperam por transferências *HBM*, enquanto *kernels* ***launch-latency-bound*** esperam pelo despacho de *kernel* pela CPU.
* ***Kernels* de Inferência de *LLM* (`RMSNorm`, `Residual Add`, `RoPE`, `KV Cache`, `PagedAttention`, `SwiGLU`, `Softmax`):**
  * ***RMSNorm* e *Residual Add*:** Normalização de ativações ocultas pela sua magnitude média quadrática (*root-mean-square*) e soma da conexão de salto ($h = x + r$).
  * ***RoPE* (*Rotary Position Embedding*):** Codificação de posições de *tokens* rotacionando vetores *query*/*key*.
  * ***KV Cache* e *PagedAttention*:** Armazenamento em *cache* de vetores *Key*/*Value* passados entre *tokens*; ***PagedAttention*** os armazena em blocos de memória de tamanho fixo não contíguos.
  * ***SwiGLU* e *Softmax*:** ***SwiGLU*** é uma ativação *feed-forward* com *gate*; ***Softmax*** converte pontuações brutas (*logits*) em probabilidades.

---

## 1. Programação em Nível de Bloco: *SPMD* sobre *Program Instances* vs. *CUDA SIMT*

Em *CUDA C++* nativo, engenheiros escrevem *kernels* usando o modelo ***SIMT* (*Single Instruction, Multiple Threads*)** na **granularidade de *thread* escalar**. Toda instrução é escrita da perspectiva de uma única *thread* (`threadIdx.x`, `threadIdx.y`, `threadIdx.z`) dentro de um *thread block* (`blockIdx.x`, `blockDim.x`). Para realizar uma operação de *tile* de alto *throughput* — como carregar um bloco 2D de ativações, reduzir ao longo de uma linha ou alimentar *Tensor Cores* — o programador *CUDA* precisa manualmente:

1. Computar coordenadas globais por *thread* e alinhamentos de vetor.
2. Alocar *arrays* `__shared__` na memória e computar índices intra-bloco com *padding*/*swizzling* para evitar *bank conflicts* de *SRAM*.
3. Inserir barreiras explícitas `__syncthreads()` entre armazenamentos de produtores e cargas de consumidores.
4. Implementar reduções por *shuffle* em nível de *warp* (`__shfl_xor_sync`) seguidas de reduções entre *warps* em memória compartilhada.

O ***Triton*** eleva a abstração de programação em um nível mantendo o controle *bare-metal* sobre o tráfego de *HBM* e a fusão de *kernels*. O *Triton* usa execução ***SPMD* (*Single Program, Multiple Data*) em nível de bloco** sobre ***program instances*** (*tiles*), e não *threads* individuais. Para um usuário de PyTorch, o modelo mental é direto: em vez de escrever um laço Python `for row_idx in range(M):` que processa uma linha de um `torch.Tensor` por vez, você escreve o corpo desse laço como uma função `@triton.jit`, e a GPU executa todas as `M` iterações simultaneamente — cada iteração rodando como uma ***Program Instance*** independente em um *Streaming Multiprocessor* (*SM*).

* **Em *CUDA* (*SIMT*):** Cada instância de execução é uma *thread escalar*; variáveis no *kernel* armazenam registradores escalares (`float`, `half`, `float4`), e o paralelismo através de um *tile* é explicitamente indexado por `threadIdx`.
* **Em *Triton* (*SPMD* em Nível de Bloco):** Cada instância de execução é uma ***Program Instance*** inteira (que compila para um *CUDA Thread Block* / *Cooperative Thread Array*, ou *CTA*). Variáveis dentro de um *kernel* *Triton* são ***tiles* multidimensionais em registradores/*SRAM*** (`tl.tensor`) cujos formatos devem ser potências de dois em tempo de compilação (`tl.constexpr`). Exigir formatos `tl.constexpr` permite que o compilador *Triton* determine estaticamente o número exato de registradores de hardware, *buffers* de *SRAM* e instruções de carga vetorizadas necessários antes de gerar código de máquina da GPU — algo impossível se os formatos dos *tiles* variassem dinamicamente em tempo de execução.

| Dimensão Arquitetural | *CUDA C++* (*SIMT* em Nível de *Thread*) | *Triton* (*SPMD* em Nível de Bloco) |
| --- | --- | --- |
| **Unidade de Lógica do *Kernel*** | Única *thread* escalar (`threadIdx`) | *Tile* / *CTA* inteiro (`tl.program_id`) |
| **Tipo de Dado Primário** | Escalares / vetores curtos (`float`, `float4`) | *Tiles* de tensor N-D potência de dois (`[BLOCK_M, BLOCK_N]`) |
| ***Memory Coalescing*** | Mapeamento manual *thread*-para-endereço | *Layouts* em bloco sintetizados pelo compilador (`#triton_gpu.blocked`) |
| ***SRAM* e *Bank Conflicts*** | Alocação manual `__shared__` + *XOR swizzling* | *Buffers* de *SRAM* e conversões de *layout* gerenciados pelo compilador |
| **Sincronização** | `__syncthreads()`, `bar.sync`, `mbarrier` explícitos | Inseridos implicitamente por passes de *lowering* do *TTGIR* |
| ***Tensor Core MMA*** | Fragmentos explícitos `wmma` / `mma.sync` / `wgmma` | Único `tl.dot(a, b)` reduzido para `nvidia_mma` |
| **Divergência de Fluxo de Controle** | Máscaras de divergência de *warp* por *thread* | Uniforme através do *tile*; mascaramento elemento a elemento via `tl.where` / `mask=` |

Como **não existe o conceito de `threadIdx` no código de usuário do *Triton***, um programador *Triton* não consegue introduzir acidentalmente divergência de fluxo de controle intra-*warp* dentro de um *tile* nem indexar incorretamente um banco de *shared memory*. Em vez disso, o programador expressa **qual *tile* de dados** cada *program instance* detém e **quais operações matemáticas** transformam aquele *tile*; o compilador *Triton* decide *quais* das `num_warps * 32` *threads* de hardware dentro do *CTA* mantêm quais elementos em registradores, como encená-los através da *SRAM* e quando emitir `bar.sync`.

Em termos de PyTorch, operações *eager* padrão como `y = x + r` despacham *kernels* *CUDA* pré-compilados onde cada *thread* escalar computa um único elemento `y[i] = x[i] + r[i]`. No *Triton*, seu *kernel* se parece com código NumPy/PyTorch vetorizado operando em uma fatia — como uma linha de *token* `[4096]` ou um *tile* de matriz `[128, 128]` — enquanto roda em centenas de *SMs* em paralelo. Exigir que as dimensões dos *tiles* sejam constantes potência de dois em tempo de compilação (`tl.constexpr`) permite que o compilador mapeie esses *tiles* em *warps* de 32 *threads*, linhas de *cache* de 128 bytes e instruções de tamanho fixo dos *Tensor Cores* usando *bit-shifts* rápidos em vez de divisões lentas em tempo de execução.

### Impacto na Engenharia de Inferência de *LLMs*

*Kernels* de inferência de *LLMs* fora das *GEMMs* densas padrão — como ***RMSNorm* + *Residual Add* + Quantização *FP8* fusionados**, ***RoPE* + *scatter* de *KV-Cache* fusionados**, ***decode* *PagedAttention*** e ***SwiGLU* fusionado** — são esmagadoramente ***memory-bandwidth-bound*** ou ***launch-latency-bound***. Alcançar 80–90% da largura de banda teórica de *HBM3*/*HBM3e* em *CUDA* puro exige centenas de linhas de *boilerplate* para cargas vetorizadas, reduções por *warp* e *pipelines* `cp.async` específicos da arquitetura. O *Triton* permite que um engenheiro de inferência expresse o padrão exato de acesso à *HBM* fusionado em ~30 linhas de Python enquanto gera *SASS* competitivo com *CUTLASS*/*CUDA C++* ajustado manualmente.

---

## 2. `tl.program_id` e Mapeamento de *Launch Grid*

Ao lançar um *kernel* *Triton* a partir do Python, você especifica um ***launch grid*** — uma tupla 1D, 2D ou 3D `(grid_x, grid_y, grid_z)` (ou um *callable* `lambda meta: (...)` avaliado contra os metadados de `BLOCK_SIZE` ajustados pelo *autotuner*). Conceitualmente, um *launch grid* equivale a um laço `for` aninhado em Python sobre `(pid_x, pid_y, pid_z)` onde cada iteração é independente e despachada concorrentemente entre os *SMs* da GPU. Dentro do *kernel*, `tl.program_id(axis)` retorna o índice inteiro baseado em zero da *program instance* atual ao longo de `axis` (`0`, `1` ou `2`), diretamente análogo a `blockIdx.x`, `blockIdx.y` e `blockIdx.z` do *CUDA*.

```python
pid_m = tl.program_id(axis=0)  # análogo a blockIdx.x
pid_n = tl.program_id(axis=1)  # análogo a blockIdx.y
pid_b = tl.program_id(axis=2)  # análogo a blockIdx.z
```

### Estratégias de Mapeamento de *Grid* em *Kernels* de Inferência

1. **Mapeamento 1D de Linha-por-Programa (*Norms*, *Softmax*, *RoPE*, *Elementwise*):**
   Para um tensor de ativação oculta de formato $[M, N]$ onde $M = B \cdot T$ (*batch* $\times$ *tokens* da sequência) e $N = d_{\text{model}}$, um *kernel* de redução mapeia uma *program instance* por linha de *token*:
   $$\text{grid} = (M,)$$
   `row_idx = tl.program_id(0)`. Conceitualmente, isso é como lançar $M$ trabalhadores Python paralelos onde o trabalhador `row_idx` processa `X[row_idx, :]`. Se $N$ couber em *SRAM*/registradores ($d_{\text{model}} \in [2048, 8192]$ típico de *LLMs*), a linha inteira é carregada em um *tile* vetorizado de tamanho `BLOCK_N = triton.next_power_of_2(N)`. Se $N$ for enorme (ex.: *logits* de vocabulário $V = 128,256$ ou $151,936$ em *Cross-Entropy* / amostragem *Top-K* fusionada), o *kernel* faz um laço em *chunks* de `BLOCK_N` dentro da única *program instance*.

2. **Mapeamento 2D Agrupado Amigável ao *L2-Cache* (*GEMM* / Projeções Lineares):**
   Em um *grid* 2D ingênuo `(cdiv(M, BLOCK_M), cdiv(N, BLOCK_N))`, o *CUDA* despacha *CTAs* sequencialmente ao longo de `blockIdx.x` (linhas) ou `blockIdx.y`. Se a linha 0 abranger 64 *tiles* horizontais de saída antes de avançar para a linha 1, os *SMs* executando a linha 0 transmitem todos os 64 *tiles* de coluna da matriz $B$ (`[K, N]`) através do *L2 cache* de 50 MB, despejando *tiles* anteriores de $B$ antes mesmo que a linha 1 comece. Toda linha subsequente então sofre faltas no *L2 cache* (*cache misses*) e busca novamente $B$ da lenta *HBM*.
   Em vez disso, *kernels* *Triton* agrupam `GROUP_SIZE_M` linhas juntas (`tl.swizzle2d` ou indexação manual de grupo):

   ```python
   pid = tl.program_id(axis=0)
   num_pid_m = tl.cdiv(M, BLOCK_M)
   num_pid_n = tl.cdiv(N, BLOCK_N)
   num_pid_in_group = GROUP_SIZE_M * num_pid_n
   group_id = pid // num_pid_in_group
   first_pid_m = group_id * GROUP_SIZE_M
   group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
   pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
   pid_n = (pid % num_pid_in_group) // group_size_m
   ```

   Executar um quadrado `GROUP_SIZE_M x GROUP_SIZE_M` de *tiles* de saída concorrentemente nos *SMs* maximiza as taxas de acerto do *L2 cache* compartilhado tanto para *tiles* de $A$ quanto de $B$, elevando a eficiência efetiva da *HBM* em 15–30%.

---

## 3. Aritmética de Ponteiros Multidimensional (`offs`, *Strides*)

Diferentemente de *arrays* em C ou tensores PyTorch onde a indexação é abstraída atrás de `tensor[i, j]`, o ***Triton* opera diretamente sobre tensores de ponteiros brutos de memória virtual**. Toda expressão aritmética de ponteiros produz um *tile* de endereços (`tl.tensor` de `tl.pointer_type`).

### Construindo *Tiles* de Endereços com `tl.arange` e *Strides*

Considere um tensor de ativação 2D `X` de formato `(M, N)` com *strides* de memória `(stride_xm, stride_xn)` (obtidos em Python via `X.stride(0), X.stride(1)` — medidos em *elementos*, não em bytes). No PyTorch, todo tensor é apoiado por um *buffer* 1D plano na memória da GPU, e uma visualização fatiada ou transposta (`X.transpose(0, 1)`) mantém o mesmo *buffer* enquanto altera seus *strides* (`stride_xm != N`, ou `stride_xn != 1`). O *Triton* usa exatamente esses *strides* via *broadcasting* no estilo NumPy/PyTorch (`[:, None]` e `[None, :]`) para computar um *tile* 2D de endereços de memória em registradores.

Dentro de um *kernel* *Triton*:

```python
row_id = tl.program_id(0)
# Vetor de índices 1D: [0, 1, 2, ..., BLOCK_N - 1]
col_offs = tl.arange(0, BLOCK_N)
# Ponteiro base escalar deslocado para o início de row_id, com broadcast sobre col_offs
x_ptrs = X_ptr + row_id * stride_xm + col_offs * stride_xn
```

Para um ***tile* 2D** de formato `[BLOCK_M, BLOCK_N]` (ex.: carregando um bloco $K$ de um *Paged KV Cache* ou matriz *GEMM*):

```python
offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)  # formato: [BLOCK_M]
offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)  # formato: [BLOCK_N]

# Broadcast externo usando [:, None] e [None, :] -> formato: [BLOCK_M, BLOCK_N]
ptrs = Base_ptr + (offs_m[:, None] * stride_m + offs_n[None, :] * stride_n)
```

### Caso de Borda Crítico: *Overflow* de Deslocamento de Ponteiro `int32`

Por padrão, `tl.arange(0, BLOCK)` produz valores `tl.int32` (intervalo $[-2^{31}, 2^{31}-1]$, máx. $\approx 2.14 \times 10^9$). Na inferência de *LLMs* com contexto grande:

* Suponha que um tensor de *KV Cache* tenha formato `[num_blocks=16384, num_kv_heads=8, block_size=16, head_dim=128]` e `stride_block = 8 * 16 * 128 = 16,384`. Total de elementos = $268,435,456$ (cabe em `int32`).
* Agora suponha que uma ativação de *prefill* em *batch* ou um *pool* enorme de *KV* exceda $2^{31}$ elementos (ex.: 16 GB em *BF16* = $8 \times 10^9$ elementos!). Computar `row_id * stride_xm` em `int32` silenciosamente **dá a volta (*wrap around*) para um deslocamento negativo**, causando um acesso ilegal à memória ou corrupção silenciosa de dados!

**Regra:** Sempre converta índices grandes de linha/*batch* ou *strides* para `tl.int64` antes da multiplicação (`row_id.to(tl.int64) * stride_xm`) quando tensores puderem exceder $2^{31}$ elementos, mantendo o `tl.arange(0, BLOCK_N)` interno contíguo em `int32` quando seguro ou convertendo se necessário (nota: multiplicação inteira de 64 bits em GPU usa instruções `IMAD` emuladas/multi-ciclo vs. `IMAD` de 32 bits de ciclo único, portanto converta para cima apenas os *strides* externos).

### `tl.make_block_ptr` (Ponteiros de Bloco Estruturados)

O *Triton* também fornece `tl.make_block_ptr` para tensores 2D+ com *strides* regulares, o qual encapsula `base`, `shape`, `strides`, `offsets`, `block_shape` e `order`:

```python
a_block_ptr = tl.make_block_ptr(
    base=A_ptr,
    shape=(M, K),
    strides=(stride_am, stride_ak),
    offsets=(pid_m * BLOCK_M, 0),
    block_shape=(BLOCK_M, BLOCK_K),
    order=(1, 0),  # dimensão interna 1 (K) é contígua na memória
)
```

`tl.make_block_ptr` habilita duas otimizações principais do compilador:
1. Checagem automática de fronteira via `boundary_check=(0, 1)` e `padding_option="zero"` sem *broadcasts* manuais de máscara.
2. *Lowering* direto no *Hopper* (*SM90*) para descritores de hardware ***TMA* (*Tensor Memory Accelerator*)** (`cp.async.bulk.tensor.2d`), descarregando geração de endereços e limitação de fronteiras dos registradores do *SM* para silício dedicado.

---

## 4. Máscaras de Fronteira (`mask=...`, `other=0.0`) e Dicas de *Cache*

Como as dimensões de *tile* do *Triton* (`BLOCK_M`, `BLOCK_N`) **devem ser potências de dois**, dimensões reais de *LLMs* rotineiramente ficam desalinhadas com os tamanhos de *tile*:
* Tamanho oculto do Qwen2.5-7B: $d_{\text{model}} = 3584$ (exige `BLOCK_N = 4096`, deixando $512$ faixas preenchidas!).
* Vocabulário do Llama-3-8B / 70B: $V = 128,256$ (exige `BLOCK_V = 131072` ou laço em *chunks* onde o último *chunk* tem elementos válidos parciais).
* Comprimentos variáveis de *batch*/sequência $M = \sum_{r} L_r$ no *continuous batching* (inteiro arbitrário).

Carregar ou armazenar faixas fora dos limites sem uma máscara causa falhas *CUDA* `illegal memory access` (se cruzar uma fronteira de página de memória virtual) ou sobrescreve silenciosamente tensores adjacentes no alocador de *cache* do PyTorch, porque o PyTorch empacota múltiplas alocações `torch.Tensor` lado a lado dentro de um único *pool* pré-alocado de memória da GPU!

### Mecânica de Mascaramento e Valores Neutros `other`

Todo `tl.load` e `tl.store` aceita um tensor booleano de máscara exatamente com o mesmo formato do *tile* de ponteiros:

```python
mask = col_offs < N
x = tl.load(x_ptrs, mask=mask, other=0.0)
```

* **Comportamento de hardware para `mask=False`:** Em GPUs NVIDIA, `tl.load` é reduzido a uma carga predicada (`@P0 LDG.E ...`) ou `cp.async` mascarado com tamanho 0. Faixas mascaradas **não emitem transações *HBM*** e **nunca causam falha**.
* **Papel crítico de `other=...`:** Quando `mask=False`, o registrador de destino para aquela faixa permaneceria, de outro modo, com lixo não inicializado (ou qualquer valor obsoleto que estivesse naquele registrador de uma iteração anterior do laço!). Fornecer `other=...` emite um `SEL` (*select*) de registrador ou inicializa o registrador com o elemento neutro exato de identidade para a redução subsequente:
  * **Soma / Média / *RMSNorm* ($\sum x_i^2$):** `other=0.0` garante que faixas preenchidas contribuam $0^2 = 0$ para a soma, enquanto a divisão final usa o verdadeiro `N` em tempo de execução (não `BLOCK_N`).
  * ***Softmax* ($\max_i x_i$ e $\sum e^{x_i - m}$):** `other=-float("inf")`! Se você definir por engano `other=0.0` no *Softmax* quando todos os *logits* válidos forem negativos (ex.: $[-5.0, -3.0, -8.0]$), as faixas preenchidas com `0.0` vencem o `tl.max`, corrompendo `m`, e $e^{0.0 - m} = 1.0$ corrompe o normalizador $\ell$!
  * **Reduções por produto:** `other=1.0`.
* **Armazenamentos:** `tl.store(y_ptrs, y, mask=mask)` suprime completamente a transação de escrita para faixas fora dos limites.

### Modificadores de *Cache* de Memória e Políticas de Despejo

`tl.load` e `tl.store` expõem dicas de *cache* em nível *PTX* cruciais para a largura de banda de *decode* de *LLMs*:

* `cache_modifier=".ca"` (*Cache at all levels*: L1 + L2) — padrão para tensores reutilizáveis como pesos ou *queries* compartilhadas.
* `cache_modifier=".cg"` (*Cache at global level*: apenas L2, ignora L1) — evita poluir (*thrashing*) o minúsculo *L1 cache* por *SM* (ex.: ao transmitir grandes *KV caches*).
* `eviction_policy="evict_first"` — marca leituras de ativação em *streaming* com a menor prioridade no L2 para que não despejem pesos quentes do modelo ou blocos de *KV* de prefixos compartilhados do *L2 cache* de 50 MB (`evict_last`).

---

## 5. *Layout* de *SRAM* e *Coalescing* Gerenciados pelo Compilador

Como o *Triton* traduz uma expressão de *tile* de alto nível como `tl.sum(x * x, axis=1)` ou `tl.dot(a, b)` em *SASS* síncrono de *warp* sem o programador jamais especificar `threadIdx` ou `__shared__`? O segredo está nos atributos de *layout* do ***TTGIR* (*Triton GPU Intermediate Representation*)** anexados a todo valor *SSA* de tensor.

### As Codificações Fundamentais de *Layout* no *TTGIR*

1. **`#triton_gpu.blocked<{sizePerThread, threadsPerWarp, warpsPerCTA, order}>`**:
   Descreve como um tensor lógico N-D é particionado entre as *threads* de um *CTA* em **registradores**.
   * `order = [1, 0]`: a dimensão 1 (colunas) varia mais rápido entre *threads* adjacentes em um *warp* (`lane_id = 0..31`).
   * `sizePerThread = [1, 4]` (para *BF16*/*FP32*) ou `[1, 8]` (para *FP16*/*BF16* = 16 bytes): cada *thread* mantém 4 ou 8 elementos de coluna contíguos em registradores, fazendo com que o compilador emita uma única **carga coalescida vetorizada de 128 bits (`LDG.E.128`)** por *warp*!
   * `threadsPerWarp = [1, 32]`: todas as 32 faixas de um *warp* abrangem colunas consecutivas ao longo de `order[0]`, garantindo que um *warp* requisite uma única ***cache line* alinhada de 128 bytes** da *HBM*.
   * `warpsPerCTA = [4, 1]`: 4 *warps* no *CTA* processam 4 linhas distintas concorrentemente com zero comunicação entre *warps* necessária para reduções por linha!

2. **`#triton_gpu.shared<{vec, perPhase, maxPhase, order}>`**:
   Descreve como um *tile* reside na ***Shared Memory* (*SRAM*)**. Quando `num_stages >= 2` ou quando uma conversão de *layout* não pode ser feita puramente em registradores, o *Triton* aloca *SRAM* e calcula automaticamente **parâmetros de *XOR swizzling* (`perPhase`, `maxPhase`, `vec`)** para que *bank conflicts* sejam eliminados tanto nas transferências *HBM*->*SRAM* (`cp.async`) quanto *SRAM*->Registrador (`ldmatrix`).

3. **`#triton_gpu.nvidia_mma` e `#triton_gpu.dot_op`**:
   *Layouts* de fragmentos de registradores exigidos pelo hardware para instruções dos *Tensor Cores* (`mma.sync.aligned.m16n8k16` no *Ampere*/*Ada*, ou `wgmma.mma_async.m64nNk16` no *Hopper*).

### Conversão Automática de *Layout* e Inserção de Barreiras

Sempre que uma operação produz um tensor no *Layout* A (ex.: `#blocked` após uma carga coalescida) e o consumidor exige o *Layout* B (ex.: `#dot_op` para `tl.dot`, ou `#blocked` transposto para uma redução por coluna):

* **Permutação no mesmo *warp* / barata:** Reduzida diretamente para *shuffles* de registradores intra-*warp* (`shfl.sync.bfly` para reduções como `tl.sum` ou `tl.max`).
* **Permutação entre *warps* (ex.: `warpsPerCTA = [1, 4]` fazendo uma redução por linha entre 4 *warps*):** O compilador aloca um pequeno *scratchpad* em *Shared Memory*, emite `STS` (*store to shared*), insere `bar.sync` (`__syncthreads()`), e carrega de volta / reduz entre os 4 representantes de *warp*.
* **Eliminação de código morto e barreiras redundantes:** Passes subsequentes do *TTGIR* coalescem conversões adjacentes de *layout* e minimizam barreiras `bar.sync`.

### *Pipeline* de Compilação do *Triton*

```mermaid
flowchart LR
    A["AST do Kernel Python (@triton.jit)"] -->|"Visitante AST + Especialização constexpr"| B["Triton IR / TTIR (Tile SSA Agnóstico ao Dispositivo)"]
    B -->|"Otimizações Independentes de Alvo (CSE, Inlining, Licm)"| C["Triton GPU IR / TTGIR (Layouts Blocked, Shared, MMA)"]
    C -->|"Coalescing, Swizzling, Pipelining cp.async, Inserção de Barreiras"| D["LLVM IR (Intrinsics NVVM, Mapeamento Explícito Thread/Warp)"]
    D -->|"Backend LLVM NVPTX"| E["PTX Virtual ISA (Assembly Independente de Hardware)"]
    E -->|"Montador ptxas (Alocação de Regs, Agendamento de Instr.)"| F["Cubin Binário SASS (Código de Máquina Nativo de SM)"]
```

---

## 6. `@triton.autotune` Sobre `BLOCK_SIZE`, `num_warps` e `num_stages`

Hiperparâmetros ótimos de *kernel* variam dramaticamente entre gerações de GPU (A100 vs. L40S vs. H100 vs. B200) e formatos de entrada (`N = 2048` vs. `N = 8192`). Fixar tamanhos de *tile* no código deixa de 20% a 50% de desempenho na mesa. O decorador `@triton.autotune` do *Triton* faz *benchmark* de uma lista de candidatos `triton.Config` no silício alvo na primeira invocação para cada chave de formato distinta, armazena a configuração mais rápida em memória/disco e a despacha com zero *overhead* em tempo de execução daí em diante.

```python
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 1024}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 2048}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 4096}, num_warps=8, num_stages=4),
    ],
    key=["N"],  # Reexecuta autotune apenas quando a dimensão oculta N mudar
)
```

### Significado Físico e Compromissos de Cada Ajuste (*Knob*)

1. **`BLOCK_SIZE` (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`):**
   * **Governa:** Intensidade aritmética (reuso de dados em registradores/*SRAM*), largura de vetorização e desperdício de preenchimento de cauda.
   * **Pequeno demais:** Baixa ocultação de latência, baixa intensidade aritmética (em *GEMM*/Atenção), iterações excessivas de laço ou *CTAs* demais causando *overhead* do escalonador.
   * **Grande demais:** Estouro do *register file* (fazendo *spill* para a *local memory* na *HBM*!), esgotamento da capacidade de *SRAM* (derrubando *CTAs* ativos por *SM* para 1), ou desperdício de cauda quando $N \ll \text{BLOCK\_N}$.

2. **`num_warps` (*Warps* por *CTA*; `threads_per_block = num_warps * 32`):**
   * **Governa:** Concorrência intra-*CTA* e latência de redução.
   * **Compromisso:** Mais *warps* por *CTA* (ex.: 8 ou 16 *warps* = 256 ou 512 *threads*) ocultam latência de instrução/memória dentro de um único bloco e aceleram operações *elementwise* paralelas. Entretanto, cada *CTA* consome uma alocação fixa de *SMEM* e compartilha o *pool* de 65.536 registradores do *SM* (`65536 / (num_warps * 32)` registradores máximos por *thread* se houver 1 *CTA*/*SM*, ou menos para 2+ *CTAs*/*SM*). Para linhas pequenas (`N <= 1024`), `num_warps=4` evita desperdiçar *threads* em reduções com barreiras entre *warps*; para `N >= 4096`, `num_warps=8` ou `16` satura as filas de emissão da *HBM*.

3. **`num_stages` (Profundidade do *Ring-Buffer* de *Software Pipelining*):**
   * **Governa:** Quantos *tiles* de laço à frente o compilador faz *prefetch* assincronamente da *HBM* para *buffers* circulares na *Shared Memory* usando `cp.async` (Ampere+) ou *TMA* (Hopper+). Conceitualmente, `num_stages` funciona como `DataLoader(prefetch_factor=num_stages)` no PyTorch, sobrepondo busca lenta de dados com computação ativa para que as unidades de computação nunca fiquem ociosas esperando pelo próximo *batch*.
   * **`num_stages=1`:** Carga síncrona -> trava ~500 ciclos esperando a *HBM* -> computa -> repete.
   * **`num_stages=3` ou `4`:** Enquanto os *Tensor Cores* / *ALUs* computam no *tile* $k$, os motores `cp.async` transmitem simultaneamente os *tiles* $k+1$ e $k+2$ da *HBM* para *ring buffers* separados na *SRAM*, ocultando completamente a latência da *HBM*.
   * **Custo:** Multiplica o consumo de *Shared Memory* por `num_stages`:
     $$\text{SMEM}_{\text{bytes}} \approx \text{num\_stages} \times \text{TileBytes}$$
     Na H100 (228 KB máx. de *SMEM*/*SM*), se um *tile* de *GEMM* tiver 64 KB (`BLOCK_M=128, BLOCK_N=128, BLOCK_K=64` em *FP16*), `num_stages=3` exige $192\text{ KB}$ (cabe 1 *CTA*/*SM*), enquanto `num_stages=4` exige $256\text{ KB}$ (> 228 KB, causando falha de compilação ou *fallback* silencioso de estágio!).

### Despacho do *Program Grid* nos *SMs* da GPU

```mermaid
sequenceDiagram
    participant Host as "Host Python e Triton Runtime"
    participant Driver as "CUDA Driver e GigaThread Engine"
    participant SM0 as "SM 0 (Warp Schedulers + RF + SRAM)"
    participant SM1 as "SM 1 (Warp Schedulers + RF + SRAM)"
    participant HBM as "HBM3 / L2 Cache"

    Host->>Host: "Buscar cache de autotune pela chave (M, N) -> selecionar Config"
    Host->>Driver: "cuLaunchKernel(cubin, grid=(M, 1, 1), block=(num_warps*32, 1, 1), smem_bytes)"
    Driver->>SM0: "Atribuir Program Instance pid=0 (CTA 0)"
    Driver->>SM1: "Atribuir Program Instance pid=1 (CTA 1)"
    Note over SM0,SM1: "Hardware GigaThread agenda onda de CTAs entre todos os SMs"
    SM0->>HBM: "Emitir LDG / cp.async 128B coalescido para tile pid=0"
    SM1->>HBM: "Emitir LDG / cp.async 128B coalescido para tile pid=1"
    HBM-->>SM0: "Retornar cache lines para Registradores / estágios SRAM"
    HBM-->>SM1: "Retornar cache lines para Registradores / estágios SRAM"
    SM0->>SM0: "Executar warp shuffles / MMA / bar.sync dentro do CTA 0"
    SM1->>SM1: "Executar warp shuffles / MMA / bar.sync dentro do CTA 1"
    SM0->>HBM: "Armazenamento STG coalescido mascarado do tile de saída pid=0"
    SM1->>HBM: "Armazenamento STG coalescido mascarado do tile de saída pid=1"
    Driver->>SM0: "SM0 termina -> GigaThread despacha próximo pid=K na fila"
```

---

## 7. *Kernel* Concreto Anotado: *Residual Add* + *RMSNorm* Fusionados em *Triton*

Abaixo está um *kernel* *Triton* completo, de nível de produção, implementando ***Fused Residual Add + RMSNorm***:

$$h_i = x_i + r_i, \qquad y_i = \frac{h_i}{\sqrt{\frac{1}{N}\sum_{j=0}^{N-1} h_{j}^2 + \epsilon}} \cdot \gamma_i$$

Note como este único *kernel* substitui dois *kernels* separados do PyTorch (`add` + `rms_norm`), escreve o residual atualizado `h` de volta de forma limpa (se necessário para a próxima camada *Transformer*), acumula a variância em `tl.float32` para evitar colapso de precisão *BF16*/*FP16*, e lida com qualquer `N` arbitrário que não seja potência de dois.

```python
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4, num_stages=1),
        triton.Config({}, num_warps=8, num_stages=1),
        triton.Config({}, num_warps=16, num_stages=1),
    ],
    key=["N", "BLOCK_N"],
)
@triton.jit
def fused_add_rmsnorm_kernel(
    X_ptr,          # [M, N] ativação de entrada (BF16/FP16)
    R_ptr,          # [M, N] entrada/saída do fluxo residual (BF16/FP16)
    W_ptr,          # [N]    peso gamma do RMSNorm (BF16/FP16)
    Y_ptr,          # [M, N] saída normalizada (BF16/FP16)
    stride_xm,      # stride de linha de X em elementos
    stride_rm,      # stride de linha de R em elementos
    stride_ym,      # stride de linha de Y em elementos
    N,              # dimensão oculta verdadeira (não precisa ser potência de 2)
    eps,            # epsilon de estabilidade numérica (ex.: 1e-5 ou 1e-6)
    BLOCK_N: tl.constexpr,  # largura do tile potência de 2 em tempo de compilação >= N
):
    # 1. Program ID SPMD: 1 program instance (CTA) detém exatamente 1 linha de token.
    #    Converter para int64 para evitar overflow de ponteiro int32 quando M * stride > 2^31.
    row_id = tl.program_id(axis=0).to(tl.int64)

    # 2. Vetor de deslocamentos de coluna [0, 1, ..., BLOCK_N - 1] em registradores.
    col_offs = tl.arange(0, BLOCK_N)
    #    Máscara de fronteira evita page faults OOB quando N não é potência de 2 (ex.: 3584).
    mask = col_offs < N

    # 3. Tiles de ponteiros multidimensionais para esta linha.
    x_ptrs = X_ptr + row_id * stride_xm + col_offs
    r_ptrs = R_ptr + row_id * stride_rm + col_offs
    y_ptrs = Y_ptr + row_id * stride_ym + col_offs
    w_ptrs = W_ptr + col_offs

    # 4. Cargas coalescidas vetorizadas de 128 bits da HBM para registradores.
    #    other=0.0 garante que faixas mascaradas nunca injetem NaN/lixo na soma de variância.
    #    Promove para FP32 imediatamente em registradores para precisão de acumulação.
    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptrs, mask=mask, other=0.0).to(tl.float32)

    # 5. Adição residual fusionada completamente em registradores (zero escrita intermediária em HBM).
    h = x + r

    #    Armazena fluxo residual atualizado de volta na HBM para o próximo bloco Transformer.
    tl.store(r_ptrs, h.to(R_ptr.dtype.element_ty), mask=mask)

    # 6. Computa média quadrática ao longo de axis=0 (o vetor linha neste CTA).
    #    Compilador reduz tl.sum para warp shuffles (shfl.sync.bfly) + sincronização mínima em SMEM.
    #    Faixas mascaradas têm h=0.0 -> h*h=0.0, logo a soma é exata; divide pelo N real, não BLOCK_N!
    sum_sq = tl.sum(h * h, axis=0)
    inv_rms = tl.rsqrt(sum_sq / N + eps)

    # 7. Carrega pesos da norma (broadcast entre linhas de tokens -> acerta o L2 cache).
    w = tl.load(w_ptrs, mask=mask, other=0.0).to(tl.float32)

    # 8. Normaliza, escala, converte de volta para dtype de saída (ex.: BF16) e armazena com máscara.
    y = (h * inv_rms) * w
    tl.store(y_ptrs, y.to(Y_ptr.dtype.element_ty), mask=mask)


def fused_add_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    assert x.is_cuda and residual.is_cuda and weight.is_cuda
    assert x.shape == residual.shape
    M, N = x.shape
    assert weight.shape == (N,)
    # Assume que a dimensão mais interna é contígua (stride(-1) == 1) para coalescing
    assert x.stride(-1) == 1 and residual.stride(-1) == 1

    y = torch.empty_like(x)
    # Próxima potência de 2 >= N (ex.: N=3584 -> BLOCK_N=4096)
    BLOCK_N = triton.next_power_of_2(N)

    # Launch grid: M program instances independentes
    grid = (M,)
    fused_add_rmsnorm_kernel[grid](
        x, residual, weight, y,
        x.stride(0), residual.stride(0), y.stride(0),
        N=N, eps=eps, BLOCK_N=BLOCK_N,
    )
    return y
```

### Por que Este *Kernel* Opera no Pico do Hardware

* **Residência em Registradores:** `x`, `r` e `h` permanecem vivos no *register file* do *SM* desde a carga até o armazenamento final. Para `BLOCK_N = 4096` e `num_warps = 8` (256 *threads*), cada *thread* detém $4096 / 256 = 16$ elementos ($16 \times 4\text{ B} = 64$ bytes = 16 registradores *FP32* por *array*), bem dentro do limite de 255 registradores por *thread*, garantindo zero *spilling* para *local memory* na *HBM*.
* **Matemática de Largura de Banda da *HBM*:** PyTorch não fusionado (`residual += x`, depois `rmsnorm(residual)`) lê/escreve $6\text{ bytes/elem}$ para `add` + $4\text{ bytes/elem}$ para `rmsnorm` = $10\text{ B/elem}$ (ou $12\text{ B/elem}$ se variância em duas passagens). Este *kernel* *Triton* fusionado lê `x` (2B), lê `r` (2B), escreve `r` (2B), escreve `y` (2B) = **$8\text{ B/elem}$** em um único lançamento de *kernel* (se `r` não precisar ser mutado *in-place*, ex.: norma final, cai para **$6\text{ B/elem}$**, um *speedup* de 1.67x–2x!).
* **Segurança de Cauda e Precisão:** `mask = col_offs < N` + `other=0.0` + `/ N` garante equivalência matemática ao PyTorch de referência em *FP32*, independentemente de `N` ser potência de dois.

---

## Navegação

* **Índice:** [Visão Geral do Estágio 8](./README.md)
* **Próximo:** [02 — Otimização de Memória em *Kernel*](./02-kernel-memory-optimization.md)