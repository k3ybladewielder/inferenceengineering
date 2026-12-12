# Estágio 3: Anatomia da Inferência de Transformers e *MoE*

[Voltar para Visão Geral da Documentação](../../README.md) | [Voltar para o Syllabus Completo](../../syllabus.md)

---

## Visão Geral do Estágio

Os Estágios 1 e 2 estabeleceram como CPUs, subsistemas de memória do SO, *Streaming Multiprocessors* CUDA, *Tensor Cores* e hierarquias de memória HBM3/HBM3e operam no nível do silício. O **Estágio 3** mapeia essas restrições físicas de hardware diretamente sobre a matemática e o *dataflow* de tensores dos modelos autorregressivos modernos **Transformer** e ***Mixture-of-Experts* (*MoE*)**.

A inferência de *Large Language Models* não é uma carga de trabalho uniforme. Uma única requisição de geração atravessa dois regimes fisicamente opostos — ***Prefill*** e ***Decode*** — cujos gargalos situam-se em lados opostos do *ridge point* do modelo *Roofline* da GPU. Simultaneamente, o ***KV Cache*** autorregressivo transforma a execução sem estado da rede neural em um problema com estado, dominado por capacidade e largura de banda de memória, enquanto arquiteturas ***MoE*** desacoplam os FLOPs ativos da capacidade total de parâmetros na HBM.

Dominar o Estágio 3 fornece as equações analíticas necessárias para prever com exatidão a capacidade de VRAM, a latência mínima alcançável, os *batch sizes* ótimos e a eficiência de hardware (***MFU*** vs. ***MBU***) a partir de primeiros princípios antes mesmo de um único *kernel* ser lançado.

```mermaid
flowchart LR
    T1["01. Anatomia de Fases: Prefill (GEMM) vs Decode (GEMV)"] --> T2["02. Matemática do KV Cache: MHA, MQA, GQA, MLA"]
    T2 --> T3["03. Memória de Contexto Longo: Tiling, RoPE, SWA, Sinks"]
    T1 --> T4["04. Arquiteturas MoE: Roteamento Top-K e Gargalos HBM"]
    T3 --> T5["05. Métricas de Eficiência: Roofline por Camada, MFU e MBU"]
    T4 --> T5
```

---

## Índice de Tópicos

| # | Documento | Foco Técnico Central | Equações Governantes Primárias |
| :---: | :--- | :--- | :--- |
| **01** | [**Anatomia das Fases de Inferência: Prefill vs. Decode**](./01-inference-phase-anatomy-prefill-vs-decode.md) | Física de GEMM vs. GEMV, derivação da intensidade aritmética, *batching* até o *ridge point* do *Roofline*, TTFT vs. ITL/TPOT | $I = \frac{M N K}{M K + K N + M N}$ (BF16) |
| **02** | [**Matemática do KV Cache**](./02-kv-cache-mathematics.md) | Dimensionamento exato de estado em bytes por *token* entre MHA, MQA, GQA e MLA do DeepSeek; pegadas numéricas até 128k de contexto | $2 \cdot n_{\text{layers}} \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b$ |
| **03** | [**Memória de Atenção e Contextos Longos**](./03-attention-memory-and-long-contexts.md) | Atenção ingênua $O(N^2)$ vs. *online softmax* em *tiles* $O(N)$, escalonamento RoPE (Linear, NTK, YaRN), SWA e *attention sinks* | Recorrência *online* $m^{(j)}, \ell^{(j)}, O^{(j)}$ |
| **04** | [**Arquiteturas Mixture-of-Experts (MoE)**](./04-mixture-of-experts-architectures.md) | Parâmetros totais vs. ativos, roteamento Top-$K$ *softmax*/*sigmoid*, balanceamento de carga, especialistas compartilhados e gargalos HBM no *decode* | $P(\text{hit}) = 1 - \left(1 - \frac{K}{E}\right)^B$ |
| **05** | [**Métricas de Eficiência: MFU e MBU**](./05-efficiency-metrics-mfu-and-mbu.md) | FLOPs por camada e movimentação de bytes entre QKV, Atenção, Saída, FFN/MoE; MFU para *Prefill* vs. MBU para *Decode* | $\text{MFU} = \frac{\text{FLOP/s}}{\text{Pico FLOP/s}}$, $\text{MBU} = \frac{\text{B/s}}{\text{Pico BW}}$ |

---

## Principais Conclusões Arquiteturais

1. **Dois Regimes Físicos Opostos:** O *Prefill* processa $M = B \cdot S_{\text{prompt}}$ *tokens* simultaneamente via Multiplicação Densa Matriz-Matriz (**GEMM**), alcançando alta intensidade aritmética e saturando os *Tensor Cores* (*compute-bound*). O *Decode* processa $M = B$ *tokens* um passo por vez via Multiplicação estilo Matriz-Vetor (**GEMV**), lendo toda a matriz de pesos e o *KV Cache* da HBM para um trabalho aritmético desprezível (*memory-bandwidth-bound*).
2. **A Persistência de Estado Domina a Memória em Escala:** Para contextos longos e alta concorrência, o *KV Cache* cresce linearmente como $O(B \cdot S)$ e rotineiramente excede os pesos estáticos do modelo na VRAM. Inovações arquiteturais — **GQA** e **MLA** — existem especificamente para encolher o multiplicador de bytes por *token* preservando a capacidade representacional.
3. ***Online Softmax* Elimina a Alocação $O(N^2)$ na HBM:** A computação da atenção permanece quadrática no comprimento da sequência ($O(N^2 d)$ FLOPs), mas o *tiling* em SRAM e o invariante de reescalonamento do *online softmax* reduzem a pegada de ativações da atenção na HBM de $O(N^2)$ para $O(N)$.
4. **Esparsidade Economiza FLOPs, Mas Nem Sempre Latência de *Decode*:** O *MoE* reduz os FLOPs ativos por *token*, porém em *batch sizes* baixos um pequeno lote de *tokens* aciona uma fração desproporcionalmente grande de especialistas — forçando a HBM a transmitir quase todos os pesos de especialistas ativos e semi-ativos com baixa intensidade aritmética.
5. **Métricas de Eficiência Alinhadas à Fase:** Avaliar um motor de *Decode* por **MFU** é enganoso porque a física limita a MFU do *Decode* a valores de um dígito baixo em *batch sizes* pequenos; a **MBU** mede quão efetivamente o motor satura o verdadeiro gargalo (largura de banda HBM). Por outro lado, a **MFU** mede diretamente a eficiência do *Prefill*.

---

## Navegação

* **Subir:** [Visão Geral da Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 2: Arquitetura de GPU e Silício Moderno](../stage-02/README.md)
* **Começar Leitura:** [01 — Anatomia das Fases de Inferência: Prefill vs. Decode](./01-inference-phase-anatomy-prefill-vs-decode.md)
* **Próximo Estágio:** [Estágio 4: Motores de Serviço e Decodificação Restrita →](../../phase-2/stage-04/README.md)
