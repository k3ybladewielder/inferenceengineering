# 03 — *Operator Fusion* e *CUDA Graphs*

[Anterior: Otimização de Memória em *Kernel*](./02-kernel-memory-optimization.md) | [Índice do Estágio 8](./README.md) | [Próximo: Algoritmos Exatos de Atenção](./04-exact-attention-algorithms-flashattention.md)

---

Este guia explica duas técnicas complementares para acelerar a inferência de *Large Language Models* (*LLMs*): ***Operator Fusion*** (combinar múltiplas operações de GPU para evitar idas e vindas lentas à memória) e ***CUDA Graphs*** (gravar uma sequência inteira de operações de GPU para que a CPU possa lançá-las todas em uma única chamada). Cada termo de hardware, compilador e *serving* usado abaixo é definido em ordem de dependência antes de seu primeiro uso.

## Conceitos e Terminologia Principais

### 1. Arquitetura de GPU e *Overhead* de Execução
* ***HBM* (*High Bandwidth Memory*), *L2 Cache* e Registradores:** ***HBM*** é a grande memória principal *off-chip* da GPU (alta largura de banda, ~400–800 ciclos de latência). ***L2 Cache*** (~50 MB na H100) é compartilhado entre todos os ***SMs* (*Streaming Multiprocessors*)**. **Registradores** são armazenamento *on-chip* privado de 0 ciclo dentro de cada *SM*.
* ***CTA* (*Thread Block*), *Warp* e *Wave Quantization*:** Um ***warp*** são 32 *threads* executando juntas; um ***CTA*** é um grupo de *warps* escalonado em um *SM*. ***Wave quantization*** ocorre quando um *kernel* lança menos *CTAs* do que a contagem de *SMs* da GPU (ex.: 132 *SMs* na H100), deixando os *SMs* restantes ociosos.
* ***Eager Execution* e *ATen Dispatcher*:** O modo padrão do PyTorch onde o Python e seu despachante de tensores em C++ (***ATen***) submetem cada *kernel* de GPU um por vez.
* **Caminho de Lançamento de *Kernel* pela CPU (`cudaLaunchKernel`, *QMD*, *Pinned Memory*, *PCIe MMIO*, *GigaThread*):** Todo lançamento *eager* exige que a CPU e o *driver* *CUDA* construam um pacote de comando ***QMD* (*Queue Meta Data*)** na memória ***pinned*** (não paginável) do *host* e toquem uma campainha ***PCIe MMIO* (*Memory-Mapped I/O*)** para que o escalonador ***GigaThread*** da GPU despache o *kernel*. Isso leva ~5–20 microssegundos (µs) de tempo de CPU por *kernel*; quando *kernels* de GPU terminam mais rápido que 5–20 µs, a GPU trava esperando pela CPU (***CPU-launch-bound***).

### 2. Blocos Construtivos de *LLM*, Precisão e Conceitos de Fusão
* **Bloco *Transformer*, Atenção, *MLP* e Projeções Lineares (`QKV`, `O_proj`, `Gate/Up`, `Down`, `LM head`):** Cada camada *Transformer* executa **Atenção** (projeções `QKV` para *Query*/*Key*/*Value*, seguidas por `O_proj`) e um ***MLP*** *feed-forward* (projeções `Gate/Up` e `Down`). A **`LM head`** final projeta *hidden states* para probabilidades do vocabulário. ***GQA* (*Grouped-Query Attention*)** compartilha cabeças *Key*/*Value* entre múltiplas cabeças de *Query*.
* ***GEMM*, *GEMV*, *FLOPs* e Intensidade Aritmética:** ***GEMM*** é Multiplicação Geral de Matrizes; ***GEMV*** é Multiplicação Matriz-Vetor (*decode* de *batch* pequeno). ***FLOPs*** são operações de ponto flutuante. **Intensidade Aritmética** são *FLOPs* por byte movido da *HBM*; operações ***memory-bound*** esperam pela largura de banda da *HBM*.
* **Formatos de Precisão (`FP32`, `BF16`, `FP8` E4M3, `INT8`, `W8A8`):** `FP32` (4 bytes), `BF16` (2 bytes), `FP8 E4M3` (1 byte, valor máximo 448.0), `INT8` (inteiro de 1 byte) e `W8A8` (pesos de 8 bits e ativações de 8 bits).
* **Operações de Inferência Não-*GEMM* (`Residual Add`, `RMSNorm`, `RoPE`, `KV Cache Scatter`, `SwiGLU` / `SiLU`, `AbsMax`):**
  * ***Residual Add*:** Somar a conexão de salto ($h = x + r$).
  * ***RMSNorm*:** *Root Mean Square Layer Normalization* ($\frac{h}{\text{rms}(h)} \odot \gamma$).
  * ***RoPE*:** *Rotary Position Embedding* (rotacionando vetores Q/K pela posição do *token*).
  * ***KV Cache Scatter*:** Escrever novos vetores *Key*/*Value* no ***KV Cache*** (*tokens* passados armazenados).
  * ***SwiGLU* (`SiLU * Gate`):** Ativação *MLP* com *gate* onde $\text{SiLU}(z) = z / (1 + e^{-z})$.
  * **Quantização Dinâmica (`AbsMax`):** Computar o valor absoluto máximo de uma linha (`amax`) em tempo de execução para escalar valores *BF16* para *FP8*/*INT8*.
* **Instruções de GPU de Baixo Nível (`LDG.E.128`, `STG.E.128`, `shfl.sync.bfly`, `MUFU.EX2`):** Carga/armazenamento global coalescida de 128 bits, redução *butterfly shuffle* intra-*warp* (trocando valores de registradores sem *HBM*/*SRAM*) e exponencial de base 2 da *Special Function Unit* (`2^x`).
* ***Operator Fusion* (Vertical vs. Horizontal), *Epilogue Fusion* e *Grouped GEMM*:**
  * **Fusão Vertical (*Producer-Consumer*):** Mesclar operações sequenciais em um único *kernel* para que intermediários permaneçam em registradores em vez de serem escritos e lidos da *HBM* (**materialização intermediária em *HBM***). ***Epilogue fusion*** acopla operações *elementwise* ao final de uma *GEMM*.
  * **Fusão Horizontal (*Sibling*):** Mesclar ramos paralelos que compartilham uma entrada (ex.: `Q/K/V` ou `Gate/Up`) em uma *GEMM* mais larga, ou agrupar em *batch* *GEMMs* independentes entre *experts* ***MoE* (*Mixture-of-Experts*)** ou adaptadores ***Multi-LoRA*** (***Grouped GEMM***).

### 3. Compiladores, *Serving Engines* e *CUDA Graphs*
* **Compiladores e Bibliotecas (`torch.compile` / *TorchInductor*, *XLA*, *TensorRT*, *Triton JIT*, *cuBLAS*, *NCCL*, *TP*, `AllReduce`):** Compiladores de grafo (`TorchInductor`, `XLA`, `TensorRT`) e ***Triton JIT*** fusionam *kernels* automaticamente; ***cuBLAS*** executa *GEMMs* do fabricante; ***TP* (*Tensor Parallelism*)** divide camadas entre GPUs usando coletivas **`AllReduce` da *NCCL***.
* ***Serving Engines* e *Kernels* de Atenção (`vLLM`, `SGLang`, `TensorRT-LLM`, `PagedAttention`, `FlashDecoding`, `FlashInfer`):** *Runtimes* de *serving* de *LLMs* em produção; ***PagedAttention*** armazena o *KV cache* em blocos de tamanho fixo indexados por `block_tables`, enquanto ***FlashDecoding*** e ***FlashInfer*** paralelizam a atenção sobre esses blocos.
* ***CUDA Stream*, *DAG* e *CUDA Graph* (`cudaStreamBeginCapture`, `cudaGraph_t`, `cudaGraphInstantiate`, `cudaGraphExec_t`, `cudaGraphLaunch`, `torch.cuda.CUDAGraph`):** Uma ***CUDA Stream*** é uma fila ordenada de comandos da GPU; um ***DAG*** é um Grafo Acíclico Dirigido de dependências de *kernel*/memória. Um ***CUDA Graph*** grava operações durante `cudaStreamBeginCapture` em um *DAG* `cudaGraph_t`, compila endereços/*pushbuffers* fixos via `cudaGraphInstantiate` em `cudaGraphExec_t` e reproduz todos os *kernels* em uma única chamada de CPU (`cudaGraphLaunch`).
* ***Graph Pool* e *Piecewise CUDA Graphs*:** **`graph_pool_handle()`** permite que múltiplos grafos em *buckets* de *batch-size* compartilhem um único *pool* privado de memória da GPU. ***Piecewise (hybrid) CUDA Graphs*** capturam blocos estáticos lineares/de norma em grafos enquanto executam a atenção de comprimento dinâmico de forma *eager* entre segmentos de grafo.

---

## 1. O Imposto Duplo da Execução *Eager* de *Transformers*

Em um bloco *Transformer* moderno (ex.: Llama-3, Qwen2.5, Mistral), as multiplicações matriciais densas (`QKV`, `O_proj`, `Gate/Up`, `Down`) realizam >99% dos *FLOPs* aritméticos. Ainda assim, quando você faz *profiling* de um passo de *decode* em PyTorch não fusionado (`batch_size=1..16`), as **operações *memory-bound* não-*GEMM*** (`Residual Add`, `RMSNorm`, `RoPE`, `KV Cache Scatter`, `SiLU * Gate`, `Dynamic FP8/INT8 Quantization`) frequentemente consomem **30% a 60% da latência *wall-clock* total**.

Esse imposto vem de duas fontes físicas distintas:

1. **Materialização Intermediária em *HBM*:** Em PyTorch *eager*, escrever `h = x + r; h_norm = rmsnorm(h); q = quantize(h_norm)` aloca um novo `torch.Tensor` na *HBM* *off-chip* a cada passo. Cada operador lê suas entradas da *HBM*, computa uma operação aritmética trivial em registradores e escreve o tensor intermediário completo de volta para a *HBM* — apenas para que o próximo *kernel*, microssegundos depois, leia exatamente aquele mesmo tensor de volta da *HBM*.
2. ***Overhead* de Lançamento de *Kernel* pela CPU:** Toda invocação individual de *kernel* incorre em ~5–20 µs de *overhead* de despacho da CPU/*driver* (mais *overhead* de Python/*ATen* se rodando em modo *eager*). Ao longo de um modelo de 80 camadas emitindo 500–800 *kernels* minúsculos por passo de *decode*, apenas o despacho da CPU injeta milissegundos de bolhas puras de GPU ociosa.

***Operator Fusion*** elimina (1) e reduz a contagem de *kernels*; ***CUDA Graphs*** eliminam (2).

---

## 2. Fusão de *Kernels*: Eliminando a Materialização Intermediária em *HBM*

### Estudo de Caso A: `Residual Add + RMSNorm + Quantização Dinâmica FP8/INT8` Fusionados

Considere o *pipeline* de normalização pré-linear entrando em todo bloco de Atenção ou *MLP* em um *LLM* quantizado em *FP8*/*W8A8*. Assuma $M = B \cdot T$ *tokens*, dimensão oculta $d = 8192$, ativações `x` e `residual` em ***BF16* (2 bytes/elem)**, saída quantizada `q_out` em ***FP8*/*INT8* (1 byte/elem)** e escala dinâmica por *token* `scale` em ***FP32*** ($4 / 8192 \approx 0.0005\text{ B/elem}$, desprezível).

#### Execução PyTorch Não Fusionada (4 Lançamentos Separados de *Kernel*)
1. ***Kernel* 1 (`Residual Add`):** $h = x + r$
   * Lê `x` (2B) + lê `r` (2B) + escreve `h` atualizado (2B) = **6 bytes/elem**.
2. ***Kernel* 2 (`RMSNorm`):** $\hat{h} = \frac{h}{\text{rms}(h)} \odot \gamma$
   * Lê `h` (2B) + escreve `h_norm` (2B) = **4 bytes/elem** (nota: `gamma` é compartilhado entre todas as $M$ linhas e acerta o *L2 cache*).
3. ***Kernel* 3 (`AbsMax Reduction`):** $s_m = \max_j |\hat{h}_{m,j}| / Q_{\max}$
   * Lê `h_norm` (2B) + escreve `scale` (~0B) = **2 bytes/elem**.
4. ***Kernel* 4 (`Quantize & Cast`):** $q = \text{clamp}(\text{round}(\hat{h} / s))$
   * Lê `h_norm` (2B) + escreve `q_out` (1B) = **3 bytes/elem**.

**Tráfego Total *HBM* Não Fusionado:** $6 + 4 + 2 + 3 = \mathbf{15\text{ bytes/elem}}$ ao longo de **4 idas e vindas à *HBM*** e **4 lançamentos de *kernel***.

#### *Kernel* Fusionado de Passagem Única (1 Lançamento de *Kernel*)
Um único *CTA* detém uma linha de *token* $m$ de comprimento $d$ (`BLOCK_N = 8192`):
1. Carregue `x` (2B) e `r` (2B) uma única vez em registradores (`LDG.E.128`).
2. Compute `h = x + r` em registradores *FP32*; escreva o residual atualizado `h` (2B) de volta na *HBM* uma vez (`STG.E.128`) para a próxima camada.
3. Compute `sum(h * h)` via reduções *warp-shuffle* (`shfl.sync.bfly`) -> `inv_rms = rsqrt(mean_sq + eps)` em registradores.
4. Carregue `gamma` (em *cache* L2), compute `h_norm = h * inv_rms * gamma` **completamente em registradores**.
5. Compute `amax = max(abs(h_norm))` da linha via redução *warp-shuffle* em registradores -> `scale = amax / 448.0` (para *FP8 E4M3*).
6. Quantize `q = (h_norm / scale).to(fp8)` em registradores e escreva `q_out` (1B) + `scale` na *HBM* uma única vez!

**Tráfego Total *HBM* Fusionado:** $2 + 2 + 2 + 1 = \mathbf{7\text{ bytes/elem}}$ ao longo de **1 lançamento de *kernel*** (e **5 bytes/elem** se o tensor residual não for escrito de volta, ex.: antes da *LM head* final).

$$\text{Redução de Tráfego} = \frac{15}{7} = \mathbf{2.14\times\text{ menos bytes HBM}} \quad (\text{e } \mathbf{4\times\text{ menos lançamentos}})$$

### Estudo de Caso B: `SiLU * Gate` Fusionado (Ativação *SwiGLU*)

*LLMs* modernos (Llama, Qwen, Gemma) usam *MLPs* com *gate*:
$$\text{SwiGLU}(x) = \left(\text{SiLU}(x W_{\text{gate}}) \odot (x W_{\text{up}})\right) W_{\text{down}}, \qquad \text{SiLU}(z) = \frac{z}{1 + e^{-z}}$$

Quando `W_gate` e `W_up` são concatenados horizontalmente em uma única projeção `[d, 2 * d_ff]` produzindo `[M, 2 * d_ff]`:
* **Não fusionado:** `silu(gate)` lê `gate` (2B) + escreve `tmp` (2B) = 4B; `mul(tmp, up)` lê `tmp` (2B) + lê `up` (2B) + escreve `out` (2B) = 6B -> **10 bytes por elemento de saída** (5B por elemento de entrada).
* **`silu_and_mul` fusionado:** Lê `gate` (2B) + `up` (2B), computa `gate * sigmoid(gate) * up` em registradores *FP32* (`MUFU.EX2`), escreve `out` (2B) -> **6 bytes por elemento de saída** (**redução de largura de banda de 1.67x**, e **4 bytes/elem** se fusionado com a quantização *FP8* subsequente de `out`!).

```mermaid
flowchart TD
    subgraph Unfused["Pipeline Não Fusionado: 15 Bytes/Elem + 4 Lançamentos"]
        U0["HBM: x (2B) + r (2B)"] -->|"Ler 4B"| U1["Kernel 1: Add"]
        U1 -->|"Escrever h (2B) na HBM"| U2["HBM: h"]
        U2 -->|"Ler h (2B)"| U3["Kernel 2: RMSNorm"]
        U3 -->|"Escrever h_norm (2B) na HBM"| U4["HBM: h_norm"]
        U4 -->|"Ler h_norm (2B)"| U5["Kernel 3: Row AbsMax"]
        U5 -->|"Ler h_norm (2B) Novamente"| U6["Kernel 4: FP8 Cast"]
        U6 -->|"Escrever q (1B) na HBM"| U7["HBM: q_out"]
    end

    subgraph Fused["Kernel Fusionado de Passagem Única: 7 Bytes/Elem + 1 Lançamento"]
        F0["HBM: x (2B) + r (2B)"] -->|"Leitura Coalescida Única (4B)"| F1["Registradores: h = x + r"]
        F1 -->|"Escrever Residual Atualizado (2B)"| F2["HBM: r_out"]
        F1 -->|"Warp Shuffle Sum-Sq + Norm"| F3["Registradores: h_norm"]
        F3 -->|"Warp Shuffle AbsMax + Escala FP8"| F4["Registradores: q_fp8"]
        F4 -->|"Escrita Coalescida Única (1B)"| F5["HBM: q_out"]
    end
```

---

## 3. Fusão Horizontal vs. Vertical

Passes de compiladores (como `torch.compile` / *TorchInductor*, *XLA*, *TensorRT*) e *inference engines* escritos à mão classificam a fusão de *kernels* ao longo de dois eixos ortogonais do grafo:

| Propriedade | Fusão Vertical (*Producer-Consumer*) | Fusão Horizontal (*Sibling* / Paralela) |
| --- | --- | --- |
| **Topologia do Grafo** | Cadeia sequencial: $A \rightarrow B \rightarrow C$ | Ramos paralelos independentes compartilhando uma entrada ou operação uniforme: $X \rightarrow B_1, X \rightarrow B_2, \dots$ |
| **Benefício Primário em Hardware** | Elimina leituras/escritas intermediárias em *HBM* entre produtor e consumidor | Elimina leituras redundantes da entrada em *HBM*, aumenta a intensidade aritmética da dimensão $N$ da *GEMM*, cura *wave quantization* de *SM* |
| **Exemplos na Inferência de *LLM*** | `Add -> RMSNorm -> FP8 Quant`; `RoPE -> KV Cache Scatter`; `QK^T -> Softmax -> PV` (*FlashAttention*); `GEMM -> Bias -> Activation` (*epilogue fusion*) | Mesclar projeções `Q, K, V` em uma *GEMM* `W_qkv`; mesclar `W_gate` + `W_up` na *GEMM* `W_gate_up`; *Grouped GEMM* entre *experts* *MoE* ou adaptadores *multi-LoRA* |
| **Limites Estruturais Rígidos** | Quebra através de **reduções globais entre *CTAs*** (quando o eixo de redução excede 1 *CTA*), *layouts* de *tile* incompatíveis (ex.: saída de *GEMM* `[M, N]` seguida de redução através de `M`), ou estouro de registradores/*SMEM* | Exige pesos/ativações idênticos ou indireção de ponteiros de *Grouped GEMM*; concatenação excessiva pode reduzir a localidade L2 por ramo se o $N$ combinado explodir |

### Por que a Fusão Horizontal `QKV` e `Gate/Up` Importa Fisicamente

Considere o *decode* com `batch_size = 1` no Llama-3-8B ($d = 4096$, *GQA* 8 cabeças *KV* $\implies d_Q = 4096, d_K = 1024, d_V = 1024$):
* ***GEMVs* `Q`, `K`, `V` separadas:** Lança 3 *kernels*. Lê a ativação de entrada `x` ($1 \times 4096 \times 2\text{ B} = 8\text{ KB}$) 3 vezes, paga 3 *overheads* de lançamento, e `K_proj` / `V_proj` têm dimensões de saída minúsculas $N = 1024$ — se cada *CTA* computar 128 colunas, `K_proj` lança apenas $1024 / 128 = 8$ *CTAs* em uma **H100 de 132 *SMs*** (**94% dos *SMs* ficam completamente ociosos!**).
* ***GEMM* `QKV` Fusionada Horizontalmente (`[1, 4096] @ [4096, 6144]`):** Lê `x` uma vez, emite 1 lançamento de *kernel* e gera $6144 / 128 = 48$ *CTAs* (ou *CTAs* *split-K* através de todos os 132 *SMs*), saturando a largura de banda da *HBM* em uma única onda.

---

## 4. Captura de *CUDA Graph* (`cudaStreamBeginCapture` / `torch.cuda.CUDAGraph`)

### Anatomia do Gargalo de Lançamento de *Kernel* pela CPU

Quando o PyTorch executa um modelo no modo *eager*, a GPU não executa autonomamente um laço sobre camadas. Em vez disso, a GPU se comporta como um trabalhador rápido esperando por instruções individuais de um gerente (a CPU). Para **cada *kernel* individual**, a CPU *host* precisa atravessar um longo caminho de software e hardware:
1. O interpretador Python executa a chamada de método (~2–5 µs).
2. O despachante *ATen* do PyTorch resolve `dtype`, dispositivo, *strides* e metadados de *autograd*/alocador (~3–10 µs).
3. O *CUDA Runtime* chama `cudaLaunchKernel` -> O *CUDA Driver* constrói um **pacote de comando de GPU (*QMD* — *Queue Meta Data*)** dentro da memória *pushbuffer* *pinned* do *host* e toca uma campainha *PCIe MMIO* (~3–5 µs).
4. O *Front-End* da GPU (*Pusher* / *Host Interface*) busca o *QMD* via *PCIe* e despacha o *grid* para o *GigaThread*.

**Latência total de lançamento pela CPU por *kernel*:** **~5–20 µs** (e frequentemente 20–40 µs em Python não compilado).

Agora calcule a matemática de *decode* para um modelo de 80 camadas (ex.: Llama-3-70B em $4\times$ ou $8\times$ H100 *TP*):
* Cada camada *Transformer* executa ~6–8 *kernels* (`AllReduce` + `Add+RMSNorm` + `QKV` + `RoPE` + `FlashDecoding` + `O_proj` + `AllReduce` + `Add+RMSNorm` + `GateUp` + `SwiGLU` + `Down`).
* Ao longo de 80 camadas: $\sim 600$ *kernels* por *token* gerado.
* *Overhead* puro de lançamento pela CPU: $600 \times 12\text{ µs} = \mathbf{7.2\text{ ms}}$!
* Enquanto isso, o tempo real de execução de computação/*HBM* na GPU para `batch_size = 1` em $8\times$ H100 *TP* é de apenas **~4–6 ms**!

Quando a duração do *kernel* na GPU ($T_{\text{gpu}} \approx 5\text{ µs}$) é mais curta que o intervalo de lançamento pela CPU ($T_{\text{cpu}} \approx 12\text{ µs}$), a GPU executa uma rajada de 5 µs e então **fica completamente ociosa por 7 µs** esperando a CPU empurrar o próximo *kernel*! Isso torna todo o *cluster* ***CPU-launch-bound*** em vez de *HBM-bandwidth-bound*.

### Como os *CUDA Graphs* Funcionam por Baixo dos Panos

Um ***CUDA Graph*** separa a *definição do trabalho* da *submissão do trabalho*. Em vez de lançar *kernels* um por um, você grava um *DAG* inteiro de operações *CUDA* (*kernels*, `cudaMemcpyAsync`, `cudaMemsetAsync`, coletivas *NCCL*, eventos de *stream*) em um objeto executável compilado pelo *driver* (`cudaGraphExec_t`), e reproduz todos os 600 *kernels* com **uma única chamada de CPU** (`cudaGraphLaunch`).

#### Ciclo de Vida em *CUDA C++* / PyTorch (`torch.cuda.CUDAGraph`)

1. ***Warmup* (Pré-Captura):** Execute 2–3 *forward passes* *eager* em uma `torch.cuda.Stream` auxiliar não padrão. Isso garante que *handles* do *cuBLAS*, compilações *Triton JIT*, comunicadores *NCCL* e blocos de memória do alocador de *cache* do PyTorch já estejam inicializados (já que `cudaMalloc` ou sincronização dinâmica *host-device* dentro da captura é ilegal!).
2. **Captura (`cudaStreamBeginCapture`):** Coloque a *stream* em modo de captura. Chamadas a `cudaLaunchKernel` **não** tocam a campainha da GPU; em vez disso, o *driver* *CUDA* intercepta cada ponteiro de *kernel*, dimensão de *grid*/*block*, tamanho de *shared memory*, *buffer* de argumentos e dependência de evento (`cudaStreamWaitEvent` / `cudaEventRecord`), construindo um *DAG* em memória (`cudaGraph_t`).
3. **Instanciação (`cudaGraphInstantiate`):** Compila `cudaGraph_t` em `cudaGraphExec_t`, pré-validando parâmetros de *kernel* e pré-populando *pushbuffers* de comandos de hardware da GPU em memória *pinned*/do dispositivo.
4. **Reprodução (`cudaGraphLaunch` / `graph.replay()`):** A CPU escreve um único comando de lançamento (~1–3 µs). A *Host Interface* da GPU transmite todos os 600 *QMDs* de *kernel* em sequência contínua com **transições de hardware inter-*kernel* sub-microssegundo (~0.5–1.5 µs)** e **zero envolvimento da CPU**!

```python
import torch

# 1. Pré-alocar buffers estáticos de entrada/saída no dispositivo (endereços virtuais fixos)
static_input_ids = torch.zeros((batch_size,), dtype=torch.long, device="cuda")
static_positions = torch.zeros((batch_size,), dtype=torch.long, device="cuda")
static_logits = torch.empty((batch_size, vocab_size), dtype=torch.bfloat16, device="cuda")

# 2. Warmup em uma stream auxiliar (essencial para estabilidade do cuBLAS / Triton / alocador)
s = torch.cuda.Stream()
s.wait_stream(torch.cuda.current_stream())
with torch.cuda.stream(s):
    for _ in range(3):
        _ = model.decode_step(static_input_ids, static_positions)
torch.cuda.current_stream().wait_stream(s)

# 3. Capturar o CUDA Graph
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_logits.copy_(model.decode_step(static_input_ids, static_positions))

# 4. Laço de Inferência em Runtime (Zero overhead de lançamento Python/ATen/Driver!)
def run_decode(new_token_ids: torch.Tensor, new_positions: torch.Tensor) -> torch.Tensor:
    # Copiar dados dinâmicos PARA DENTRO dos endereços fixos da GPU antes do replay.
    # Reatribuir (static_input_ids = new_token_ids) falharia porque o buffer de comando
    # compilado do grafo capturado fixa no código o ponteiro de memória do tensor original.
    static_input_ids.copy_(new_token_ids)
    static_positions.copy_(new_positions)
    g.replay()  # Único cudaGraphLaunch (~2 us de tempo de CPU para o modelo inteiro de 80 camadas!)
    return static_logits
```

### *Decode* *Eager* *Launch-Bound* vs. `cudaGraphLaunch` em Chamada Única

```mermaid
sequenceDiagram
    participant CPU as "Host CPU (Python + CUDA Driver)"
    participant GPU as "Processador de Comandos da GPU e SMs"

    Note over CPU,GPU: "Caso 1: Decode PyTorch Eager (CPU-Launch-Bound)"
    CPU->>CPU: "Despacho Python + ATen (~12 us)"
    CPU->>GPU: "cudaLaunchKernel(RMSNorm)"
    GPU->>GPU: "Executar RMSNorm (4 us) -> OCIOSO 8 us esperando!"
    CPU->>CPU: "Despacho Python + ATen (~12 us)"
    CPU->>GPU: "cudaLaunchKernel(QKV_Proj)"
    GPU->>GPU: "Executar QKV_Proj (18 us)"
    CPU->>CPU: "Despacho Python + ATen (~12 us)"
    CPU->>GPU: "cudaLaunchKernel(RoPE)"
    GPU->>GPU: "Executar RoPE (3 us) -> OCIOSO 9 us esperando!"

    Note over CPU,GPU: "Caso 2: Replay de CUDA Graph (GPU Saturada)"
    CPU->>GPU: "cudaGraphLaunch(graphExec) (~2 us chamada única)"
    Note over CPU: "CPU fica completamente livre para agendamento do próximo batch / tokenização"
    GPU->>GPU: "Executar RMSNorm (4 us) -> Transição em Hardware (<1 us)"
    GPU->>GPU: "Executar QKV_Proj (18 us) -> Transição em Hardware (<1 us)"
    GPU->>GPU: "Executar RoPE (3 us) -> Executar FlashDecoding -> ..."
```

---

## 5. Restrições de Formato Estático, *Batch Bucketing* e *Padding*

Como `cudaGraphInstantiate` congela **cada ponteiro de memória virtual, *stride* de tensor, dimensão de *grid* e argumento escalar de *kernel*** dentro dos *pushbuffers* de hardware no momento da captura, um *CUDA Graph* capturado possui invariantes estritas em tempo de execução:

### O que Quebra a Captura ou o *Replay* de *CUDA Graph*
1. **Sincronização CPU-GPU dentro da captura:** Chamar `tensor.item()`, `.cpu()`, `torch.nonzero()`, ou `if seq_len > threshold:` dinâmico no lado do *host* lança `cudaErrorStreamCaptureUnsupported`. Durante a captura, *kernels* estão apenas sendo gravados em uma planta em vez de executados na GPU, logo a CPU não pode ler de volta o valor de um tensor em tempo de execução para tomar uma decisão de fluxo de controle em Python.
2. **Alocação dinâmica de memória (`cudaMalloc` / `cudaFree`):** Todas as ativações intermediárias devem residir nos endereços virtuais exatos gravados durante a captura (o PyTorch lida com isso via um `graph_pool_handle()` privado).
3. **Mudança de formatos de tensor / *batch sizes*:** Se `batch_size` mudar de `7` para `12`, as dimensões de *grid* da *GEMM* `(cdiv(M, BLOCK_M), ...)` e os argumentos escalares de *kernel* `M=7` ficam obsoletos dentro de `cudaGraphExec_t`.

### Estratégias de Mitigação em Produção nos *Serving Engines* (*vLLM*, *SGLang*, *TensorRT-LLM*)

1. ***Buffers* Estáticos de Metadados Pré-Alocados:**
   No *decode* *PagedAttention*, cada iteração tem valores diferentes de `block_tables` e `context_lens`. Em vez de realocar esses tensores, o *engine* aloca *buffers* fixos de capacidade máxima na GPU (`static_block_tables[MAX_BATCH, MAX_BLOCKS]`, `static_seq_lens[MAX_BATCH]`) e copia os valores do passo atual para dentro deles via `cudaMemcpyAsync` antes de `g.replay()`. Os *endereços* permanecem constantes; apenas o *conteúdo* dentro da *HBM* muda.

2. ***Batch Size Bucketing* e *Padding*:**
   O *continuous batching* produz *batch sizes* ativos arbitrários $b \in [1, B_{\max}]$ em cada passo. Capturar um grafo separado para cada inteiro $1..512$ desperdiçaria gigabytes de *VRAM* em descritores de grafo e *pools* de ativação. Em vez disso, os *engines* capturam ***buckets*** discretos:
   * **Granularidade fina em *batches* pequenos** (onde o desperdício de *padding* é proporcionalmente maior): ex., `[1, 2, 4, 8, 12, 16, 24, 32]`.
   * **Granularidade mais grossa em *batches* grandes** (ex.: passos de 16 ou 32 até `max_num_seqs = 256` ou `512`).
   * Em tempo de execução, um *batch* ativo de $b = 13$ *tokens* é preenchido com $3$ *tokens* *dummy* (apontando para um bloco *KV* temporário *dummy*) até o *bucket* $B = 16$, e `graphs[16].replay()` é executado.
   * ***Pool* de Memória Compartilhado (`torch.cuda.graph_pool_handle()`):** Todos os grafos em *buckets* compartilham o **mesmo** *pool* privado de memória do PyTorch (gerenciado pelo maior *bucket* $B_{\max}$ primeiro, depois *buckets* menores reutilizam os endereços virtuais já reservados), mantendo o *overhead* de *VRAM* das ativações próximo de zero!

3. ***Piecewise* / *Hybrid CUDA Graphs* (*Chunked Prefill* e Atenção Dinâmica):**
   Quando *tokens* de *prefill* de comprimento variável ou planejamento complexo de *workspace* do *FlashInfer* não cabem de forma limpa dentro de um único grafo estático, *engines* como *vLLM v1* / *SGLang* usam ***piecewise CUDA Graphs***: projeções lineares, normas e *MLPs* são capturados em grafos estáticos por *bucket* de contagem de *tokens*, enquanto o despacho dinâmico de Atenção roda em modo *eager* (ou via um nó de *kernel* atualizado separadamente) entre segmentos do grafo — retendo ~85–90% das economias de *overhead* de lançamento sem sacrificar flexibilidade arbitrária de comprimento de sequência.

---

## Navegação

* **Anterior:** [02 — Otimização de Memória em *Kernel*](./02-kernel-memory-optimization.md)
* **Índice:** [Visão Geral do Estágio 8](./README.md)
* **Próximo:** [04 — Algoritmos Exatos de Atenção (*FlashAttention*)](./04-exact-attention-algorithms-flashattention.md)