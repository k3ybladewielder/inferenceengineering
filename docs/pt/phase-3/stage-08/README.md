# Estágio 8: Otimização em Nível de *Kernel*

[Voltar para Visão Geral do Projeto](../../README.md) | [Syllabus Completo](../../syllabus.md)

**Fase 3: *Kernels*, Paralelismo Avançado e Sistemas Distribuídos**

---

## Visão Geral do Estágio

*Serving engines* de alto nível (*vLLM*, *SGLang*, *TensorRT-LLM*) só realizam os limites teóricos do silício da GPU quando os *kernels* subjacentes de computação e memória eliminam tráfego desperdiçado de *HBM*, bolhas no *pipeline* de hardware e latência de despacho da CPU. Na inferência de *LLMs*, o ***decode*** é esmagadoramente limitado pela largura de banda de memória *HBM* e pelo *overhead* de lançamento de *kernels*, enquanto o ***prefill*** é limitado pelo *throughput* dos *Tensor Cores* e pela escala $O(N^2)$ da atenção.

O Estágio 8 desce das abstrações de *serving engines* diretamente para a fronteira do ***Streaming Multiprocessor* (*SM*) da GPU**, ***Warp Scheduler***, ***Shared Memory* (*SRAM*)** e ***CUDA Driver*/*Runtime***. Ele estabelece os fundamentos teóricos e empíricos necessários para escrever *kernels* fusionados customizados em *Triton*, projetar *pipelines* de memória livres de *bank conflicts*, eliminar *overhead* de lançamento via *CUDA Graphs*, compreender a atenção exata com *tiling* desde o *FlashAttention-1* até o *FlashAttention-3* no *Hopper*, e diagnosticar gargalos de hardware quantitativamente usando NVIDIA *Nsight Compute* e modelagem *Roofline* hierárquica.

### Laço de Otimização Ponta a Ponta

```mermaid
flowchart TD
    A["1. Escrever Tile Kernel em Triton (SPMD, Ponteiros, Máscaras, Autotune)"] --> B["2. Otimizar Hierarquia de Memória (Coalescing 128B, XOR SRAM, cp.async)"]
    B --> C["3. Eliminar Tráfego e Overhead de Launch (Fusão Vertical/Horizontal, CUDA Graphs)"]
    C --> D["4. Atenção Exata com Tiling (Online Softmax, FA-2 Split-Q, FA-3 TMA/WGMMA)"]
    D --> E["5. Profiling e Validação (ncu SOL, Warp Stalls, Roofline Hierárquico)"]
    E -->|"Memory-Bound ou Stalls Altos"| B
    E -->|"Gaps de Launch-Bound"| C
    E -->|"Próximo ao Teto do Roofline"| F["Kernel de Inferência em Produção"]
```

---

## Índice de Tópicos

| # | Tópico | Conceitos Técnicos Principais |
| --- | --- | --- |
| **01** | [**Modelo de Programação *Triton***](./01-triton-programming-model.md) | Execução *SPMD* em nível de bloco, `tl.program_id`, aritmética de ponteiros 2D/3D com *strides*, máscaras de fronteira e preenchimento neutro (`other`), *layouts* de *SRAM* *TTGIR* e *coalescing* gerenciados pelo compilador, `@triton.autotune` (`BLOCK_SIZE`, `num_warps`, `num_stages`), *kernel* anotado de *RMSNorm* fusionado |
| **02** | [**Otimização de Memória em *Kernel***](./02-kernel-memory-optimization.md) | Linhas de *cache* de 128B e setores de 32B, acesso *HBM* *coalesced* vs. *strided*, *tiling* explícito em *SRAM*, física de *Shared Memory* de 32 bancos e *XOR swizzling*, cargas vetorizadas de 128 bits (`ld.global.v4.b32`), pressão de registradores e *spilling* para *local memory* na *HBM*, *software pipelining* multiestágio com `cp.async` e *TMA* |
| **03** | [***Operator Fusion* e *CUDA Graphs***](./03-operator-fusion-and-cuda-graphs.md) | Redução de tráfego de bytes em *HBM* via fusão de *kernels* (`Residual + RMSNorm + Quant FP8/INT8`, `SwiGLU`), fusão horizontal vs. vertical, física do *overhead* de lançamento pela CPU (~5–20 µs/*kernel*), `cudaStreamBeginCapture` / `torch.cuda.CUDAGraph`, restrições de formato estático, *batch bucketing* e *padding* |
| **04** | [**Algoritmos Exatos de Atenção**](./04-exact-attention-algorithms-flashattention.md) | Por que a atenção padrão materializa intermediários $O(N^2)$ na *HBM*, *Online Softmax* em passagem única ($m, \ell, \alpha$), *tiling* externo em $Q$ do *FlashAttention-1* vs. *FlashAttention-2*, *warp-specialization* no *Hopper* no *FlashAttention-3* (*Producers TMA*, *Consumers WGMMA*, sobreposição *Ping-Pong* do *softmax*), processamento incoerente *FP8* com *Hadamard* |
| **05** | [***Profiling* e Análise *Roofline***](./05-profiling-and-roofline-analysis.md) | Mecânica de *kernel replay* de `ncu --set full`, *SpeedOfLight* (`Memory Throughput %` vs. `Compute (SM) Throughput %`), *Warp Stall Reasons* (`long_scoreboard`, `math_pipe_throttle`, `barrier`, `short_scoreboard`), *occupancy* vs. ocultação de latência e *wave quantization*, plotagem empírica de *Roofline* na H100 |

---

## Navegação

* **Acima:** [Visão Geral da Fase 3 e Documentação do Projeto](../../README.md) | [Syllabus Completo (Estágio 8)](../../syllabus.md#estágio-8-otimização-em-nível-de-kernel)
* **Estágio Anterior:** [← Estágio 7: *Speculative Decoding* e Paralelismo Avançado](../stage-07/README.md)
* **Começar Leitura:** [01 — Modelo de Programação *Triton*](./01-triton-programming-model.md)
* **Próximo Estágio:** [Estágio 9: Inferência Distribuída e Desagregada →](../stage-09/README.md)