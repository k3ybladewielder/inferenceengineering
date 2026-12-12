# 01 — *Runtimes* de *Edge* e Arquitetura Unificada

[← Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md) · [Próximo: Arquiteturas *Hybrid Cloud-Edge* →](./02-hybrid-cloud-edge-architectures.md)

---

Executar modelos de linguagem grandes diretamente em *laptops*, *desktops* e navegadores web — em vez de datacenters remotos — exige adaptação a *pools* de memória muito menores, barramentos de dados mais lentos e limites mais rígidos do sistema operacional. Este guia explica as restrições de hardware e as arquiteturas de software por trás das três *engines* locais dominantes de execução: `llama.cpp`, Apple Silicon *MLX* e *WebGPU* no navegador.

## Conceitos e Terminologia Fundamentais

Antes de examinar a matemática de hardware e os internos de *runtime*, cada termo técnico, acrônimo e mecanismo de hardware usado neste documento é definido abaixo em ordem de dependência:

* ***Token* e Inferência Autoregressiva de *LLM*:** Um ***token*** é a unidade básica de texto (cerca de três quartos de uma palavra em inglês) que um *Large Language Model* (***LLM***, uma rede neural construída sobre a arquitetura ***Transformer***) lê e emite. **Inferência autoregressiva** significa gerar texto um *token* por vez, realimentando cada *token* recém-produzido para prever o próximo.
* **Pesos do Modelo, *Logits* e Perplexidade:** **Pesos** (parâmetros) são os valores numéricos aprendidos armazenados dentro de uma rede neural. ***Logits*** são as pontuações de predição brutas e não normalizadas que o modelo emite para cada *token* em seu vocabulário antes de selecionar o próximo *token*. **Perplexidade** mede quão bem um modelo de linguagem prediz texto (quanto menor, melhor; perplexidade crescente sinaliza perda de qualidade).
* ***Batch Size* ($B$), *Prefill* e *Decode*:** ***Batch size* ($B$)** é o número de requisições de usuários processadas juntas em uma passagem *forward* ($B = 1$ para uma sessão local típica de usuário único). A inferência tem duas fases: ***Prefill*** processa todo o *prompt* de entrada em paralelo para produzir o primeiro *token* (limitado pela velocidade bruta de matemática, ou ***compute-bound***), enquanto ***Decode*** gera os *tokens* subsequentes um a um (limitado por quão rápido os pesos podem ser lidos da memória, ou ***memory-bandwidth-bound***).
* ***TTFT* e *TPOT*:** ***Time to First Token* (*TTFT*)** é quanto tempo um usuário espera desde o envio do *prompt* até o primeiro *token* de saída aparecer. ***Time Per Output Token* (*TPOT*)** é o intervalo médio entre *tokens* de saída consecutivos durante o *decode* (seu recíproco, $1/\text{TPOT}$, são *tokens* por segundo, $\text{tok/s}$).
* ***KV Cache* (*Key-Value Cache*):** Um *buffer* de memória que armazena tensores intermediários de atenção *"Key"* e *"Value"* para todos os *tokens* processados anteriormente para que não precisem ser recomputados a cada passo de *decode*.
* ***RAM*, *DDR5*, *LPDDR5/5X*, *VRAM*, *GDDR6X* e *HBM3/3e*:** ***RAM*** (ou ***DRAM***) é a memória principal do sistema usada pela CPU; ***DDR5*** é a RAM padrão de *desktop*/*laptop*, enquanto ***LPDDR5* / *LPDDR5X*** é RAM de baixo consumo soldada próxima a processadores móveis ou Apple Silicon. ***VRAM*** é memória dedicada em uma placa gráfica (GPU): GPUs discretas de consumo usam ***GDDR6X***, enquanto GPUs de datacenter (como NVIDIA H100/B200) usam ***HBM3* / *HBM3e* (*High Bandwidth Memory*)** empilhada.
* **Largura de Banda de Memória ($\text{BW}_{\text{effective}}$):** A taxa (em GB/s ou TB/s) na qual dados podem ser transferidos da RAM ou *VRAM* para as unidades computacionais do processador.
* **GPU Discreta, *iGPU* e *PCIe*:** Uma **GPU discreta** é uma placa gráfica separada com sua própria *VRAM* conectada à CPU via ***PCIe* (*Peripheral Component Interconnect Express*)** — um barramento físico de expansão (ex.: *PCIe* 4.0 x16) que é muito mais lento do que a *VRAM* na placa. Uma **GPU integrada (*iGPU*)** compartilha a RAM principal do sistema no mesmo pacote de *chip* da CPU.
* ***Tensor Cores*, *FLOPs* e *MFU*:** ***Tensor Cores*** são unidades especializadas de hardware para multiplicação de matrizes em GPUs modernas. ***FLOPs*** contam operações matemáticas de ponto flutuante, e ***Model FLOPs Utilization* (*MFU*)** é a fração da velocidade matemática teórica de pico de um *chip* efetivamente alcançada durante a execução.
* ***FP16* e Quantização (`bpw`):** ***FP16* (Ponto Flutuante de 16 bits)** armazena cada número em 2 bytes. **Quantização** comprime pesos em formatos menores (como inteiros de 4 bits ou 2 bits) para encolher o uso de memória e acelerar o *decode* limitado por memória. ***Bits per weight* (`bpw`)** é o tamanho médio de armazenamento por peso após incluir metadados de compressão.
* **Quantização em Bloco, Desquantização e `vec_dot`:** Armazenamento de pesos em pequenos grupos de tamanho fixo (blocos, ex.: 32 pesos) que compartilham um fator de escala (`d`). Os pesos são desempacotados (**desquantizados**) de volta em números de 16 bits dentro de registradores do processador imediatamente antes de executar um **produto escalar vetorial (`vec_dot`)**.
* ***K-Quants* (`Q4_0`, `Q4_K_M`, `Q5_K_M`, `Q6_K`):** `Q4_0` é um formato legado de bloco de 4 bits com uma escala por 32 pesos. ***K-quants*** usam uma hierarquia em dois níveis: "super-blocos" de 256 pesos divididos em oito sub-blocos de 32 pesos, cada um com sua própria escala e deslocamento mínimo (`dmin`), impedindo que um único peso *outlier* arruíne a precisão. Sufixos `_S`, `_M`, `_L` aplicam precisão mista (promovendo camadas sensíveis para `Q5_K` ou `Q6_K`).
* ***IQ-Quants* (`IQ4_NL`, `IQ4_XS`, `IQ2_XXS`, `IQ3_XXS`) e `imatrix`:** Quantização de bits ultrabaixos usando tabelas de consulta não lineares (***LUTs***) ou *codebooks* vetoriais multidimensionais (grades *E8-lattice*) em vez de passos inteiros uniformes. Eles dependem de uma ***Importance Matrix* (`imatrix`)** — uma passagem pré-computada de calibração que mede quais canais de peso importam mais para as ativações para que os erros de quantização sejam minimizados nos canais importantes.
* ***SIMD* (`AVX2`, `AVX-512`, `AMX`, `NEON`, `i8mm`, `SME`):** ***Single Instruction, Multiple Data* (*SIMD*)** permite que uma CPU aplique uma instrução matemática a muitos números de uma só vez. CPUs x86 usam `AVX2`, `AVX-512` e extensões matriciais (`AMX`); CPUs ARM/Apple usam `NEON`, `i8mm` e `SME`.
* ***Cache Line* e Alinhamento:** CPUs buscam RAM em blocos de tamanho fixo chamados ***cache lines*** (tipicamente 64 bytes). **Alinhamento** garante que tensores comecem em deslocamentos de bytes múltiplos de 32 ou 64 bytes para que cargas *SIMD* não cruzem fronteiras e acionem **penalidades de *split-load***.
* **Memória Virtual, *Page Cache*, *Page Fault*, `mmap()` e E/S Direta:** Sistemas operacionais fornecem aos programas endereços de **memória virtual** mapeados para páginas físicas de RAM e mantêm em *cache* blocos lidos recentemente do disco no ***page cache***. **`mmap()`** (POSIX) e **`MapViewOfFile`** (Windows) mapeiam um arquivo em um ***NVMe SSD*** diretamente na memória virtual (carga *"zero-copy"*) sem cópias `malloc` + `read`; uma ***page fault*** carrega preguiçosamente cada página de 4 KB do disco no primeiro acesso, enquanto **`madvise(MADV_WILLNEED)`** sugere ao SO fazer *prefetch* assíncrono das páginas.
* **`llama.cpp`, `ggml` e *GGUF* (v3):** **`llama.cpp`** é um *runtime* de inferência de *edge* em C/C++ construído sobre a biblioteca de tensores **`ggml`**, suportando *SIMD* de CPU e *backends* de GPU (***CUDA*** para NVIDIA, ***Metal*** para Apple, ***Vulkan*** e ***SYCL***). ***GGUF* (*GGML Universal File*, v3)** é seu formato binário de arquivo único armazenando cabeçalhos, metadados do modelo, *tokens* do *tokenizer* e dados de tensores alinhados.
* ***Offloading* Híbrido de Camadas (`-ngl`, `-ot`), `cudaMemcpyAsync`, Lei de Amdahl e *MoE*:** **`-ngl` (`--n-gpu-layers`)** informa ao escalonador do `llama.cpp` (`ggml_backend_sched`) quantas camadas *transformer* executar na GPU deixando o restante na CPU, transferindo ativações intermediárias sobre *PCIe* via **`cudaMemcpyAsync`**. A **Lei de Amdahl** afirma que a aceleração global é limitada pela parte não acelerada mais lenta (largura de banda da RAM da CPU). Modelos ***MoE* (*Mixture of Experts*)** ativam apenas algumas sub-redes "especialistas" por *token*; **`-ot` (*tensor override*)** mantém a atenção densa na GPU enquanto transmite especialistas esparsos da RAM da CPU.
* **SoC Apple Silicon, *ANE*, *Unified Memory Architecture* (*UMA*), `MTLBuffer` e `iogpu.wired_limit_mb`:** Um ***SoC* (*System on a Chip*)** da Apple integra CPU, GPU e o ***ANE* (*Apple Neural Engine*)** em um único pacote compartilhando um único *pool* de memória ***Unified Memory Architecture* (*UMA*)** LPDDR5/5X. Como CPU e GPU compartilham endereços físicos idênticos (`MTLResourceStorageModeShared` **`MTLBuffer`** no *framework* ***Metal*** da Apple), zero bytes são copiados entre eles. ***Wired memory*** é RAM travada contra *swapping* para disco; o macOS limita a *wired memory* da GPU via **`iogpu.wired_limit_mb`**.
* ***MLX*, *Lazy Evaluation*, *Computation DAG*, *Kernel Fusion*, *JIT* e *Buffer Aliasing*:** ***MLX*** é o *framework* de *arrays* da Apple para *UMA*. Ao contrário da execução *eager*, a ***lazy evaluation*** registra operações em um **Grafo Acíclico Dirigido (*DAG*)** e as compila/executa apenas em `mx.eval()` (ou `mx.async_eval()`). ***Kernel fusion*** funde operações adjacentes (como codificação posicional ***RoPE***, ***RMSNorm*** e ativações ***SwiGLU***) via compilação ***JIT* (*Just-In-Time*)** em um único programa de GPU (***compute shader***), enquanto ***buffer aliasing*** reutiliza *buffers* intermediários mortos *in-place*.
* ***Metal `threadgroup` SRAM*, `simdgroup`, *FlashAttention*, `qmv` / `qmm`:** Cada núcleo da GPU Apple possui ***threadgroup SRAM*** rápida no *chip* ($32\text{–}64\text{ KB}$) usada para dividir blocos de atenção em *tiles* (***FlashAttention***). Um **`simdgroup`** é um grupo síncrono de 32 *threads* de GPU (como um *warp CUDA*) com reduções rápidas em registradores (`simd_sum()`) e instruções matriciais (`simdgroup_multiply_accumulate`). **`qmv`** (multiplicação matriz-vetor quantizada) lida com *decode* $B=1$, enquanto **`qmm`** lida com *prefill* multi-*token*.
* ***WebGPU*, *WGSL*, *Dawn*/*Tint*, *wgpu*/*Naga* e *IRs* Nativos de *Shader* (*MSL*, *SPIR-V*, *DXIL*):** ***WebGPU*** é uma API de navegador para computação em GPU em *sandbox*. *Shaders* são escritos em ***WGSL* (*WebGPU Shading Language*)**, validados por ***Tint*** (no ***Dawn*** do Chromium) ou ***Naga*** (no ***wgpu*** do Firefox) e compilados para ***MSL*** (macOS), ***SPIR-V*** (Vulkan no Linux/Android) ou ***DXIL*** (Windows).
* ***Web Worker*, *WebAssembly* (`wasm32`, `SIMD128`), *FSM*, `maxBufferSize` e *OPFS*:** Um ***Web Worker*** executa tarefas em segundo plano para que a UI principal do navegador (***DOM***) não congele. ***WebAssembly* (`wasm32`)** executa código C/C++/Rust compilado com *SIMD* de 128 bits (`SIMD128`), mas usa ponteiros de 32 bits, limitando o *heap* a 4 GB (~2 GB de limite prático antes do encerramento por ***OOM***, *Out-Of-Memory*, do navegador). ***FSM* (*Finite-State Machine*)** impõe saídas estruturadas como JSON. **`maxBufferSize`** e **`maxStorageBufferBindingSize`** limitam alocações individuais de `GPUBuffer`, exigindo que pesos sejam transmitidos em blocos a partir do ***OPFS* (*Origin Private File System*)** ou da ***Cache API***.

---

## 1. A Física da Inferência *On-Device* de *LLMs*

Mover a inferência autoregressiva de *LLMs* de aceleradores de datacenter (H100/B200 com $3,35\text{–}8,0\text{ TB/s}$ de *HBM3*/*3e* e $80\text{–}192\text{ GB}$ de *VRAM*) para *laptops* de consumo, estações de trabalho e abas de navegador altera todas as restrições de hardware simultaneamente:

1. ***Decode* Permanece Estritamente *Memory-Bandwidth-Bound*:** Em *batch size* $B = 1$ (sessões locais interativas típicas de usuário único), gerar um *token* exige transmitir toda a pegada quantizada dos pesos do modelo $M_{\text{weights}}$ mais o *KV Cache* ativo $M_{\text{KV}}$ da memória para as unidades computacionais:
   $$\text{TPOT}_{\text{ideal}} = \frac{M_{\text{weights}} + M_{\text{KV}}}{\text{BW}_{\text{effective}}}$$
   Em hardware de consumo, a largura de banda de memória varia em duas ordens de grandeza:
   * **CPU *Host* *DDR5-5600 Dual-Channel*:** $\sim 89,6\text{ GB/s}$ teórico ($\sim 65\text{ GB/s}$ sustentado). Um modelo 8B de 4 bits ($M_{\text{weights}} \approx 4,8\text{ GB}$) entrega $\le 13,5\text{ tok/s}$.
   * **Memória Unificada Apple Silicon (*LPDDR5*/*5X*):** $100\text{–}120\text{ GB/s}$ (M2/M3 base), $400\text{ GB/s}$ (M3 Max), $546\text{ GB/s}$ (M4 Max), $800\text{ GB/s}$ (M2 Ultra). No M4 Max ($\sim 440\text{ GB/s}$ sustentado), o mesmo modelo de 4,8 GB alcança $\sim 90\text{ tok/s}$.
   * **GPU Discreta de Consumo (ex.: RTX 4090 *GDDR6X*):** $1.008\text{ GB/s}$ de *VRAM*, mas limitada a $24\text{ GB}$ de capacidade e ligada à RAM do *host* por ***PCIe* 4.0 x16** ($\sim 25\text{ GB/s}$ unidirecional efetivo).
2. **Assimetria de Computação do *Prefill*:** *iGPUs* de *laptop* e *WebGPU* no navegador carecem de densidade de *Tensor Cores* comparável a GPUs de servidor, fazendo *prefills* de contexto longo ($4\text{K–}16\text{K}$ *tokens*) dominarem o *Time-to-First-Token* (*TTFT*).
3. **Quantização Agressiva e Carga *Zero-Copy*:** Como a RAM/*VRAM* de *edge* é escassa ($8\text{–}32\text{ GB}$ compartilhados com o SO e navegador), formatos quantizados em bloco abaixo de 5 bits (`Q4_K_M`, `IQ4_XS`, *MLX* 4-bit) e carregamento *zero-copy* mapeado em memória (`mmap`) são obrigatórios e não opcionais.

---

## 2. `llama.cpp` e o Formato Binário *GGUF*

`llama.cpp` (construído sobre a biblioteca de tensores `ggml`) é o *runtime* canônico de inferência de *edge* em C/C++ projetado para executar *transformers* quantizados em *SIMD* heterogêneo de CPU (`AVX2`, `AVX-512`, `AMX`, `ARM NEON`/`i8mm`/`SME`) e *backends* de GPU (`CUDA`, `Metal`, `Vulkan`, `SYCL`). Ao contrário de GPUs de servidor que mantêm todo o modelo em *HBM* dedicada, *laptops* de consumo e navegadores precisam dividir camadas entre a RAM da CPU e a *VRAM* da GPU discreta ou compartilhar um único *pool* de memória unificada no Apple Silicon:

### 2.1 *Layout* Binário *GGUF* e Mecânica de `mmap()` *Zero-Copy*

Formatos anteriores (*GGML* v1–v3, *pickles* `.pt` do PyTorch) sofriam de deslocamentos desalinhados, ausência de metadados de arquitetura ou vulnerabilidades de execução arbitrária de código. ***GGUF* (*GGML Universal File*, atualmente v3)** impõe um *layout* binário autocontido, em arquivo único e ciente de alinhamento projetado explicitamente para `mmap()` *POSIX* e `MapViewOfFile` do Windows:

```text
+-----------------------------------------------------------------------+
| 1. Cabeçalho (24 bytes)                                               |
|    magic: "GGUF" (0x46554747) | version: uint32 (3)                   |
|    tensor_count: uint64       | metadata_kv_count: uint64             |
+-----------------------------------------------------------------------+
| 2. Armazenamento Chave-Valor de Metadados (comprimento variável)      |
|    general.architecture ("llama"), general.alignment (padrão: 32 B)   |
|    llama.context_length, llama.rope.freq_base, tokenizer.ggml.tokens  |
+-----------------------------------------------------------------------+
| 3. Array de Info de Tensores (tensor_count entradas)                  |
|    name (string), n_dims (uint32), dims[n_dims] (uint64),             |
|    type (enum ggml_type: F16, Q4_K, IQ4_XS, ...), offset (uint64)     |
+-----------------------------------------------------------------------+
| 4. Preenchimento de Alinhamento (bytes zero até múltiplo de alignment)|
+-----------------------------------------------------------------------+
| 5. Seção Contígua de Dados dos Tensores                               |
|    Cada tensor inicia em (data_base + offset), alinhado ao alignment  |
|    (ex., 32 bytes para AVX-256 / 64 bytes para cache lines AVX-512)   |
+-----------------------------------------------------------------------+
```

**Por que `general.alignment` Importa para o Desempenho de Inferência:**
* Quando o `llama.cpp` abre um arquivo `.gguf` via `mmap(..., PROT_READ, MAP_SHARED, fd, 0)`, o SO mapeia as páginas do *page cache* do arquivo diretamente na memória virtual sem copiar bytes para *buffers* do *heap* (`malloc` + `read`).
* Alinhar o deslocamento de bytes de cada tensor a pelo menos `32` bytes (ou `64` bytes para *cache lines AVX-512*, ou `4096` bytes para E/S Direta alinhada à página) garante que cargas vetoriais *SIMD* (`_mm256_load_si256` / `_mm512_load_si512` / `vld1q_u8`) nunca cruzem fronteiras de alinhamento nem acionem penalidades microarquiteturais de *split-load*.
* A latência de *cold-start* cai de segundos de desserialização disco-para-RAM para mapeamento virtual sub-milissegundo; páginas físicas sofrem *fault* preguiçosamente na primeira travessia de camada (ou assincronamente via `madvise(MADV_WILLNEED)`).

### 2.2 Quantização em Bloco: Legado vs. *K-Quants* vs. *IQ-Quants*

Todo *quant* do `llama.cpp` empacota pesos em blocos de tamanho fixo para que a desquantização aconteça dentro de registradores imediatamente antes do *multiply-accumulate* (`vec_dot`).

#### *Quants* Legados (`Q4_0`, `Q8_0`)
* **`Q4_0`:** Tamanho de grupo $g = 32$ pesos. Armazena $1 \times \text{FP16}$ escala $d$ ($2\text{ B}$) + $32$ *nibbles* de 4 bits com sinal ($16\text{ B}$) = $18\text{ B}$ por $32$ pesos = **$4,50\text{ bits/peso (bpw)}$**.
* Reconstrução: $w_i = d \cdot (q_i - 8)$, onde $q_i \in \{0, \dots, 15\}$. Como carece de um deslocamento mínimo assimétrico e usa uma faixa dinâmica relativamente grosseira de 32 pesos, *outliers* em um peso esmagam a precisão em todo o bloco.

#### *K-Quants* (`Q4_K_M`, `Q5_K_M`, `Q6_K`) — Super-Blocos e Escalas Duplas
Introduzidos para eliminar a sensibilidade a *outliers* sem explodir o *overhead* de escalas, os ***K-quants*** organizam pesos em **super-blocos de 256 pesos** divididos em **8 sub-blocos de 32 pesos** (quantização hierárquica de dois níveis):

* **Struct do Bloco `Q4_K` (144 bytes por 256 pesos = 4,50 bpw):**
  1. `d` (`ggml_fp16_t`, $2\text{ B}$): Escala de super-bloco para as escalas de sub-bloco.
  2. `dmin` (`ggml_fp16_t`, $2\text{ B}$): Escala de super-bloco para os mínimos de sub-bloco.
  3. `scales[12]` ($12\text{ B} = 96\text{ bits}$): Escalas quantizadas de 6 bits empacotadas em bits $s_b \in [0, 63]$ e mínimos quantizados de 6 bits $m_b \in [0, 63]$ para cada um dos $8$ sub-blocos ($8 \times 6 + 8 \times 6 = 96\text{ bits}$ — zero bits desperdiçados!).
  4. `qs[128]` ($128\text{ B}$): 256 pesos quantizados sem sinal de 4 bits empacotados $q_i \in [0, 15]$.
  * **Fórmula Exata de Desquantização:** Para o peso $i$ dentro do sub-bloco $b = \lfloor i / 32 \rfloor$:
    $$w_i = (d \cdot s_b) \cdot q_i - (d_{\min} \cdot m_b)$$
  * Note a elegância: apesar de ter a **exata mesma pegada de memória de $4,50\text{ bpw}$** que `Q4_0`, `Q4_K` oferece ajuste assimétrico `[min, max]` por 32 pesos enquanto amortiza os cabeçalhos *FP16* ao longo de 256 pesos!

* **Struct do Bloco `Q5_K` (176 bytes por 256 pesos = 5,50 bpw):** Cabeçalho idêntico (`d`, `dmin`, `scales[12]`) mais `qh[32]` ($32\text{ B}$ guardando o 5º bit alto de cada peso) e `qs[128]` ($128\text{ B}$).
* **Receitas de Precisão Mista (`_S`, `_M`, `_L`):** Um sufixo de quantização *GGUF* como `Q4_K_M` *não* torna todo tensor `Q4_K`. Em vez disso, `llama-quantize` aplica precisão mista ciente de sensibilidade:
  * **Tensores de alta sensibilidade** (`token_embd`, `output.weight`, `attn_v` em camadas-chave, `ffn_down` nas primeiras/últimas camadas e metade das camadas do meio) são promovidos para **`Q6_K`** ($6,5625\text{ bpw}$, 210 B por 256 pesos) ou **`Q5_K`**.
  * **Tensores restantes** (`attn_q`, `attn_k`, `ffn_gate`, `ffn_up`) permanecem em **`Q4_K`**.
  * Resultado: **`Q4_K_M` tem média de $\sim 4,85\text{ bpw}$** mantendo perplexidade quase indistinguível do *FP16* em modelos 7B–70B; **`Q5_K_M` tem média de $\sim 5,68\text{ bpw}$**.

#### *IQ-Quants* (`IQ2_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`) — Quantização por Grade (*Lattice*) e Matriz de Importância
Abaixo de 4 bits por peso, grades escalares uniformes degradam severamente. ***IQ-quants*** combinam duas técnicas:
1. ***Importance Matrix* (`imatrix`):** Computada previamente rodando um *corpus* curto de calibração pelo modelo *FP16* e registrando magnitudes quadráticas de ativação $I_j = \sum_t x_{t,j}^2$ por canal de entrada $j$ (medindo conceitualmente quais colunas de `x` carregam a maior energia de sinal em `y = x @ W.T`). A quantização minimiza o erro ponderado de reconstrução $\sum_j I_j (W_{ij} - \hat{W}_{ij})^2$, protegendo canais de peso salientes.
2. ***Codebooks* Não Lineares e de Grade Vetorial:**
   * **`IQ4_NL` / `IQ4_XS` ($\sim 4,25\text{ bpw}$):** Substitui inteiros uniformes de 4 bits por uma tabela de consulta fixa de 16 entradas não linear ótima gaussiana (`kvalues_iq4nl = [-127, -104, ..., 113]`) indexada por *nibbles* de 4 bits, trocando latência desprezível de *LUT* em registradores/memória compartilhada por menor *MSE* de quantização.
   * **`IQ2_XXS` ($\sim 2,06\text{ bpw}$) / `IQ3_XXS` ($\sim 3,06\text{ bpw}$):** Usa **quantização vetorial sobre um *codebook* inspirado na grade E8**. Grupos de 8 pesos são codificados conjuntamente como um índice em uma grade compacta pré-computada de vetores 8D normalizados mais bits de sinal empacotados e escalas *FP16* de super-bloco — permitindo que modelos 70B ($\sim 19\text{ GB}$) caibam dentro de uma única GPU de consumo de $24\text{ GB}$.

| Formato | Tamanho do Bloco / Super-Bloco | Bits Efetivos/Peso | Tamanho Modelo 8B | Estrutura de Escala | Alvo Principal de Hardware |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Q4_0` | 32 | $4,50\text{ bpw}$ | $\sim 4,5\text{ GB}$ | 1 escala *FP16*, simétrico | CPU/GPU legado |
| `Q4_K_M` | 256 | $\sim 4,85\text{ bpw}$ | $\sim 4,9\text{ GB}$ | 2 *FP16* + sub-escalas/míns de 6 bits (mistura `Q6_K`) | Padrão geral CPU/Metal/CUDA |
| `Q5_K_M` | 256 | $\sim 5,68\text{ bpw}$ | $\sim 5,7\text{ GB}$ | 2 *FP16* + sub-escalas/míns de 6 bits + 5º bit | Implantação de *edge* priorizando qualidade |
| `IQ4_XS` | 256 | $\sim 4,25\text{ bpw}$ | $\sim 4,3\text{ GB}$ | *LUT* não linear de 16 entradas + `imatrix` | *VRAM* limitada por largura de banda |
| `IQ2_XXS` | 256 | $\sim 2,06\text{ bpw}$ | $\sim 2,1\text{ GB}$ | Grade vetorial 8D + bits de sinal + `imatrix` | Compressão extrema (70B em 24 GB) |

### 2.3 *Offloading* Híbrido de Camadas CPU/GPU (`-ngl`)

Quando um modelo excede a *VRAM* da GPU discreta (ex.: um modelo 70B `Q4_K_M` de $40\text{ GB}$ em uma RTX 4090 de $24\text{ GB}$ + $64\text{ GB}$ de RAM DDR5 do *host*), o `ggml_backend_sched` do `llama.cpp` divide as camadas *transformer* $[0, L-1]$ via `--n-gpu-layers` (`-ngl`):

* **Particionamento de Grafo:** Camadas $[0, K-1]$ (ou camadas superiores dependendo da atribuição do escalonador) e suas fatias correspondentes de *KV Cache* residem no *backend* de GPU (`CUDA`/`Vulkan`); camadas $[K, L-1]$, *embeddings* ou cabeça `output` (se a *VRAM* acabar) executam na CPU (`ggml_backend_cpu`).
* **Penalidade de Sincronização *PCIe*:** Toda passagem *forward* transfere o tensor de ativação de estado oculto $X \in \mathbb{R}^{B \times d_{\text{model}}}$ pelo *PCIe* no ponto de corte CPU↔GPU (`cudaMemcpyAsync` + sincronia de *stream*). Embora $X$ em si seja minúsculo em $B=1$ ($8192 \times 2\text{ B} = 16\text{ KB}$, levando $\sim 5\text{–}15\ \mu\text{s}$ de latência), o **gargalo de largura de banda de memória** obedece à Lei de Amdahl entre camadas!
* **Matemática do Colapso de Banda:** Considere um modelo de 40 GB dividido 50/50 entre uma RTX 4090 ($1.008\text{ GB/s}$) e CPU DDR5-5600 ($65\text{ GB/s}$ sustentados):
  $$T_{\text{token}} = \frac{20\text{ GB}}{1{,}008\text{ GB/s}} + \frac{20\text{ GB}}{65\text{ GB/s}} \approx 19.8\text{ ms} + 307.7\text{ ms} = 327.5\text{ ms} \implies 3.05\text{ tok/s}$$
  Fazer *offload* de **mesmo 50% dos pesos para a CPU derruba o *throughput* em $\sim 88\%$** comparado à execução total em GPU ($25,2\text{ tok/s}$), pois a *DRAM* da CPU é $15\times$ mais lenta por byte do que a *GDDR6X*. O *offloading* híbrido é, portanto, um **mecanismo de sobrevivência por capacidade**, não uma aceleração linear. *(Observação: modelos MoE como Mixtral ou DeepSeek beneficiam-se assimetricamente do offloading por tensor-override `-ot`: fixar atenção densa + KV + roteador na GPU enquanto transmite matrizes de especialistas FFN esparsamente ativadas da RAM da CPU).*

---

## 3. *MLX* no Apple Silicon: Memória Unificada e Grafos *Metal* Preguiçosos

Diferentemente de sistemas x86 + GPU discreta separados por um barramento *PCIe* estreito, *SoCs* Apple Silicon (séries M1–M4) integram fisicamente núcleos de CPU, núcleos de GPU e o *Apple Neural Engine* (*ANE*) em um único *die*/*interposer* ligado a um ***pool* de memória *LPDDR5*/*LPDDR5X* unificado e coerente em hardware**.

### 3.1 *Unified Memory Architecture* (*UMA*) e Compartilhamento *Zero-Copy*

Na *UMA* do Apple Silicon, CPU e GPU compartilham os exatos mesmos endereços físicos de *DRAM*:
* **Primitiva de Alocação:** Quando o *MLX* aloca um `mlx::core::array`, seu *backend Metal* chama `MTLDevice::newBufferWithLength:options:MTLResourceStorageModeShared`. Tanto o ponteiro da CPU (`buffer.contents`) quanto o manipulador do dispositivo GPU apontam para as **mesmas páginas físicas**.
* **Ciclo de Vida *Zero-Copy*:** Tokenização na CPU, carregamento de pesos via `mmap`/disco, escritas no *KV Cache* na GPU e amostragem/inspeção de *logits* na CPU exigem **zero `memcpy` através de barramentos**. A sincronização é puramente uma barreira de execução (conclusão / *fence* de `MTLCommandBuffer`) em vez de uma transferência física de bytes.
* **Teto de *Wired Memory* do macOS (`iogpu.wired_limit_mb`):** Como o macOS compartilha RAM com o *kernel* do SO e aplicativos, o *driver Metal* impõe um teto padrão de *wired-memory* da GPU (tipicamente $\sim 66\%\text{–}75\%$ da RAM física, ex.: $\sim 85\text{ GB}$ em um Mac Studio de $128\text{ GB}$). Exceder esse teto faz alocações *Metal* falharem ou sofrerem *thrashing* de *swap*. Implantações Apple Silicon em produção elevam esse teto explicitamente via `sudo sysctl iogpu.wired_limit_mb=...` deixando $8\text{–}16\text{ GB}$ de folga para tabelas de página do *kernel* do macOS.

### 3.2 Grafos de *Lazy Evaluation* e *Kernel Fusion* Dinâmico

Ao contrário do modo *eager* do PyTorch — que despacha um *kernel* de GPU separado para cada operador Python (`x + y`, `* scale`, `silu`) — o *MLX* usa ***lazy evaluation*** (`mlx::core::eval`):

```python
import mlx.core as mx

# Nada executa no Metal ainda; o MLX registra um DAG de computação:
q = mx.fast.rope(q_proj(x), dims=64, traditional=False, base=500000.0, scale=1.0, offset=pos)
k = mx.fast.rope(k_proj(x), dims=64, traditional=False, base=500000.0, scale=1.0, offset=pos)
scores = (q @ k.transpose(0, 1, 3, 2)) * scale  # Ainda nós preguiçosos do DAG!
probs = mx.softmax(scores, axis=-1)

# A fronteira de materialização aciona compilação, fusão e codificação de comandos Metal:
mx.eval(probs)
```

**O que Acontece em `mx.eval()`:**
1. **Caminhamento Topológico do Grafo e Eliminação de Código Morto:** Ramificações intermediárias não referenciadas são podadas.
2. **Fusão de *Kernels* Elemento-a-Elemento e *Broadcast*:** Operações elemento-a-elemento adjacentes (ex.: soma residual + *RMSNorm*, ou *SwiGLU* `silu(gate) * up`) são fundidas dinamicamente via *codegen JIT Metal* do *MLX* em um único *compute shader Metal*, eliminando idas e vindas intermediárias à *DRAM*.
3. ***Buffer Aliasing* e Reciclagem de Tempo de Vida:** Como o escalonador enxerga o grafo inteiro até a fronteira `eval()`, `MTLBuffer`s intermediários mortos são reciclados *in-place* para ativações a jusante sem retornar ao alocador *Metal*.
4. ***Pipelining* Assíncrono:** Chamar `mx.async_eval(next_token)` permite que a CPU prepare o grafo do *token* $t+1$ e amostre o *token* $t$ concorrentemente enquanto a GPU executa o *buffer* de comandos *Metal* do *token* $t+1$.

### 3.3 *Compute Shaders Metal* e *Kernels* Quantizados `simdgroup`

Dentro do *backend Metal*, o *MLX* despacha *compute kernels* `.metal` customizados otimizados para a microarquitetura das GPUs Apple:
* ***Threadgroup SRAM*:** Cada núcleo da GPU Apple expõe $32\text{ KB}$ (ou $64\text{ KB}$ nas gerações mais novas) de memória `threadgroup` rápida para fatiamento em *tiles* dos blocos $Q, K, V$ (`mx.fast.scaled_dot_product_attention` estilo *FlashAttention*).
* **Matemática Matricial *SIMD-Group*:** Para *prefill compute-bound*, o *Metal* fornece primitivas `simdgroup_half8x8` / `simdgroup_float8x8` (`simdgroup_multiply_accumulate`), análogas às instruções *MMA* de *Tensor Core* no nível de *warp*.
* ***Matvec* Quantizado Fundido (`qmv`) para *Decode*:** Durante o *decode* $B=1$, o *MLX* armazena pesos de 4 bits empacotados em palavras `uint32_t` (8 pesos por palavra de 32 bits) com escalas e vieses *FP16* por grupo (`group_size=64` ou `128`). Cada *threadgroup Metal* carrega fatias do vetor de ativação na memória `threadgroup`, lê pesos empacotados `uint32_t` coalescidos diretamente da *LPDDR5* *UMA*, extrai *nibbles* com deslocamentos/máscaras de bits (`(w >> 4) & 0xF`), reescala em registradores *FP16* e reduz através do `simdgroup` de 32 *threads* usando `simd_sum()`. Isso satura $>85\%$ da largura de banda bruta *LPDDR5* do Apple Silicon.

---

## 4. *WebGPU*: Inferência em GPU em *Sandbox* no Navegador

***WebGPU*** (embarcado no Chromium, Safari e Firefox Nightly) expõe *compute shaders* modernos dentro de uma aba do navegador sem binários nativos, alimentando *engines* como ***WebLLM* (*MLC-LLM*)**, ***Transformers.js* (*ONNX Runtime Web*)** e ***wllama***.

### 4.1 Pilha de Execução no Navegador

```text
[Thread JS / Web Worker]
   |-- Tokenização e FSM de JSON/Gramática em WebAssembly (WASM + SIMD128)
   |-- Escalona passagem forward -> chama API navigator.gpu
   v
[Processo de GPU do Navegador (IPC em Sandbox via Chromium Dawn / Firefox wgpu)]
   |-- Valida shaders WGSL, checa limites de bindings de buffer (Tint / Naga)
   |-- Compila WGSL -> Metal MSL (macOS) / Vulkan SPIR-V (Linux/Android) / DXIL (Windows)
   v
[Driver Gráfico do SO e GPU Física]
```

Executar dentro de um ***Web Worker*** é obrigatório em produção: *loops* síncronos de JS ou tokenização *WASM* na *thread* principal da UI do navegador congelam a renderização do *DOM* a 0 FPS.

### 4.2 *Compute Shaders WGSL* e Restrições de Hardware

*Shaders* *WebGPU* são escritos em ***WGSL* (*WebGPU Shading Language*)**. Ao contrário de *CUDA* ou *Metal*, *WGSL* impõe segurança estrita de memória (limitação de fronteiras em acessos a *buffers*) e expõe uma abstração de hardware mais conservadora:

```wgsl
struct Params { M: u32, K: u32, group_size: u32 };
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> x: array<f16>;
@group(0) @binding(2) var<storage, read> w_packed: array<u32>; // 8x pesos de 4 bits
@group(0) @binding(3) var<storage, read> scales: array<f16>;
@group(0) @binding(4) var<storage, read_write> out: array<f16>;

var<workgroup> smem_acc: array<f32, 256>;

@compute @workgroup_size(256, 1, 1)
fn q4_matvec(@builtin(workgroup_id) wg: vec3<u32>,
             @builtin(local_invocation_id) lid: vec3<u32>) {
    // Leitura coalescida de pesos empacotados u32 -> desempacotamento de bits -> FMA f16 -> redução em árvore no workgroup
}
```

Limitações arquiteturais-chave do *WebGPU* comparado a *CUDA*/*Metal*:
1. **Sem Intrínsecos Diretos de *Tensor Core*:** O *WGSL* 1.0 padrão não tem instrução matricial portátil `wmma`/`mma`, limitando a *MFU* de *prefill* ao *throughput* vetorial *ALU*/*FMA* (embora `enable f16;` dobre a capacidade de registradores e o *throughput* *ALU* em GPUs suportadas, e `enable subgroups;` habilite reduções de hardware `subgroupAdd` sem barreiras em árvore na memória compartilhada).
2. **Tetos Rígidos de `GPUBuffer` e Tamanho de *Binding*:** `GPUAdapter.limits` restringe alocações individuais:
   * `maxBufferSize`: O mínimo padrão da especificação é **$256\text{ MB}$**; adaptadores de *desktop* tipicamente concedem **$1\text{–}4\text{ GB}$** quando solicitados explicitamente em `requestDevice({ requiredLimits })`.
   * `maxStorageBufferBindingSize`: O padrão é **$128\text{ MB}$** (frequentemente limitado em $1\text{–}2\text{ GB}$). Se a matriz de *embedding* de um modelo ou *buffer* concatenado de pesos exceder esse limite, o *runtime* **precisa fragmentar tensores entre múltiplos objetos `GPUBuffer`** e vinculá-los em *slots* `@binding` separados ou executar *GEMMs* fatiados em múltiplos despachos.
   * `maxComputeWorkgroupStorageSize`: Tipicamente **$16\text{ KB–}32\text{ KB}$**, restringindo tamanhos de *tile* do *FlashAttention*.
3. **Teto de 4 GB do *WASM* e *OOM* da Aba:** *WebAssembly* (`wasm32`) usa ponteiros de 32 bits, impondo um limite arquitetural rígido de **$4\text{ GB}$** no *heap* JS/*WASM* (na prática **$\sim 2\text{ GB}$** antes de o *OOM killer* do V8/PartitionAlloc do Chromium encerrar a aba). Pesos do modelo precisam, portanto, ser transmitidos em pequenos blocos (*shards* de $32\text{–}128\text{ MB}$) diretamente da ***Cache API* / *OPFS* (*Origin Private File System*)** para `GPUBuffer`s via `device.queue.writeBuffer` e liberados imediatamente do *heap* JS/*WASM* para que a RAM da CPU não espelhe a *VRAM* da GPU.
4. ***Jitter* de Compilação de *Shaders*:** Converter dezenas de *pipelines* de computação *WGSL* através de Tint/Naga $\rightarrow$ SPIR-V/MSL/DXIL na primeira carga pode travar a inicialização por $1\text{–}5\text{ segundos}$ a menos que os *pipelines* sejam pré-compilados assincronamente durante o download do modelo.

---

## 5. Comparação Arquitetural: *PCIe* Discreto vs. *UMA* da Apple vs. *WebGPU*

```mermaid
flowchart TD
    subgraph PCIe["GPU Discreta + CPU (llama.cpp Híbrido -ngl)"]
        C1["CPU Host + RAM DDR5 (65 GB/s)"] <-->|"PCIe Gen4 x16 (~25 GB/s Cópia)"| G1["VRAM GPU Discreta (1008 GB/s, 24 GB)"]
        C1 -->|"mmap .gguf (K-Quant/IQ)"| D1["NVMe SSD"]
        G1 --> K1["Kernels CUDA / Vulkan"]
    end

    subgraph UMA["Memória Unificada Apple Silicon (MLX)"]
        U1["Pool Compartilhado LPDDR5X (400-800 GB/s, até 192 GB)"]
        U1 <-->|"MTLBuffer Zero-Copy"| CPU2["CPU Apple + AMX"]
        U1 <-->|"MTLBuffer Zero-Copy"| GPU2["GPU Metal + simdgroup"]
        K2["DAG Preguiçoso -> Shaders Metal Fundidos"] --> GPU2
    end

    subgraph Web["Aba em Sandbox do Navegador (WebGPU / WebLLM)"]
        OPFS["Shards OPFS / Cache API"] -->|"Stream em Blocos (<2 GB Heap WASM)"| WASM["Web Worker + Tokenizer WASM"]
        WASM -->|"IPC WebGPU (maxStorageBufferBindingSize)"| Tint["Validador Dawn/Tint ou wgpu/Naga"]
        Tint -->|"WGSL -> MSL / SPIR-V / DXIL"| GPUBuf["Pool GPUBuffer do Navegador"]
    end
```

---

## 6. Linha do Tempo de Execução: *Offload* Híbrido do `llama.cpp` vs. *Metal Zero-Copy* do *MLX*

```mermaid
sequenceDiagram
    participant App as "Aplicação Cliente"
    participant CPU as "CPU Host / WASM"
    participant Bus as "Barramento PCIe / Barramento Unificado"
    participant GPU as "Backend GPU (CUDA ou Metal)"

    Note over App,GPU: Caminho A - llama.cpp Híbrido CPU/GPU (-ngl parcial)
    App->>CPU: "1. Tokenizar prompt e iniciar loop de camadas"
    CPU->>Bus: "2. H2D cudaMemcpyAsync(X_hidden, 16 KB)"
    Bus->>GPU: "3. Executar camadas 0..K-1 na VRAM (1008 GB/s)"
    GPU->>Bus: "4. D2H cudaMemcpyAsync(X_mid) + Stream Sync"
    Bus->>CPU: "5. Executar camadas K..L-1 na CPU DDR5 (gargalo 65 GB/s)"
    CPU->>App: "6. Amostrar logits na CPU (latência dominada pelo Passo 5)"

    Note over App,GPU: Caminho B - Apple Silicon MLX (UMA Zero-Copy)
    App->>CPU: "1. Construir DAG preguiçoso de computação (sem despacho Metal)"
    CPU->>CPU: "2. mx.eval() funde ops + vincula MTLBuffer compartilhado"
    CPU->>GPU: "3. Submeter MTLCommandBuffer (0 bytes copiados pelo barramento)"
    GPU->>GPU: "4. Kernels Metal qmv/qmm leem LPDDR5X diretamente (546 GB/s)"
    GPU-->>CPU: "5. Fence concluído -> CPU lê ID do token amostrado in-place"
    CPU->>App: "6. Transmitir token enquanto async_eval prepara passo t+1"
```

---

## Navegação

* **Subir:** [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md)
* **Próximo:** [02 — Arquiteturas *Hybrid Cloud-Edge* →](./02-hybrid-cloud-edge-architectures.md)
