# Estágio 6: Quantização e Compressão em Escala

**Fase 2 — *Serving Engines*, Memória e Compressão**

[← Voltar para o Índice da Documentação](../../README.md) · [Syllabus Completo](../../syllabus.md)

---

## Visão Geral do Estágio

A inferência de *Large Language Models* opera em dois regimes físicos fundamentalmente distintos: ***decode* autorregressivo *memory-bandwidth-bound*** (onde cada *token* gerado força a GPU a transmitir gigabytes de pesos da *HBM* para a *SRAM*/registradores para mínima aritmética) e ***prefill* *compute-bound*** (onde *prompts* de entrada longos saturam o *throughput* de multiplicação-acumulação matricial dos *Tensor Cores*).

**Quantização e compressão** atacam diretamente ambos os gargalos — e reduzem a pegada total de *VRAM* para que modelos maiores caibam em menos GPUs e mais baratas — diminuindo a largura de bits e a densidade estrutural de pesos e ativações. Contudo, o arredondamento ingênuo destrói a acurácia do LLM devido a *activation outliers* emergentes por canal, saliência desigual de pesos e incompatibilidades de formato no hardware.

O Estágio 6 cobre a física ponta a ponta, algoritmos, caminhos de execução no silício e validação científica da compressão de modelos em escala:

1. **Formatos em Nível de Bit e Matemática de Escala:** Como formatos de ponto flutuante de baixa precisão (`FP8`, `FP4`, `NF4`, `MXFP4`/`MXFP8`) e inteiros (`INT8`, `INT4`) trocam intervalo dinâmico por precisão de mantissa, e como as granularidades de escala governam o *overhead* de metadados e a fusão no *loop* interno da *GEMM*.
2. ***Outliers* e Calibração Pós-Treinamento:** Por que modelos acima de ~6,7B parâmetros exibem *activation outliers* extremos por canal, e como `SmoothQuant`, `AWQ` e `GPTQ` resolvem isso matematicamente via migração de escala, proteção por saliência e compensação de erro Hessiana de segunda ordem.
3. **Física de Execução em Hardware (`W4A16` vs. `W8A8`):** Por que a dequantização *weight-only* em registradores (`Marlin`) domina o *decode* em *batch* pequeno enquanto a execução nativa em *Tensor Cores* de 8 bits (`FP8`/`INT8`) domina o *prefill* e *batches* grandes — incluindo uma derivação exata do ponto de cruzamento *Roofline*.
4. **Esparsidade Estruturada e *Pruning*:** Como os *Sparse Tensor Cores* `2:4` da NVIDIA armazenam blocos não nulos comprimidos com índices de metadados de 2 bits, como `Wanda` e `SparseGPT` fazem *pruning* sem retreino e por que a esparsidade interage de forma não trivial com quantização de poucos bits no *Roofline*.
5. **Avaliação Científica de Qualidade:** Por que a *perplexity* em janela deslizante é necessária, mas insuficiente, como a divergência *KL* nos *logits* expõe deslocamentos de distribuição invisíveis ao `argmax` e como testes de `lm-evaluation-harness`, *tool-calling* e *Needle-in-a-Haystack* evitam degradação silenciosa e catastrófica.

---

## Índice de Tópicos

| # | Tópico | Conceitos Centrais |
| :--- | :--- | :--- |
| **01** | [**Representação Numérica**](./01-numerical-representation.md) | *FP8* (*E4M3*/*E5M2*), *FP4* (*E2M1*), *NF4*, *OCP MXFP4*/*MXFP8* (*E8M0*), *INT8*/*INT4* Simétrico/Assimétrico, Granularidades de Escala |
| **02** | [***Outliers* e Calibração**](./02-outliers-and-calibration.md) | *Activation Outliers* Emergentes (>6,7B), Migração de Escala *SmoothQuant*, Escalonamento por Saliência *AWQ*, Compensação por Hessiana Inversa *GPTQ* |
| **03** | [**Execução em Hardware**](./03-hardware-execution-w4a16-vs-w8a8.md) | Dequantização em Registradores *On-the-Fly* *W4A16* (*Marlin*) vs. *MMA* Nativo em *Tensor Cores* *W8A8*, *Batch Size* de Cruzamento *Roofline* $B^*$ |
| **04** | [**Esparsidade e *Pruning***](./04-sparsity-and-pruning.md) | Esparsidade Estruturada NVIDIA `2:4`, *Overhead* de Metadados de 2 bits, *Wanda* e *SparseGPT*, Combinação de `2:4` com *INT4*/*FP8* |
| **05** | [**Avaliação Científica de Qualidade**](./05-scientific-quality-evaluation.md) | *Perplexity* em Janela Deslizante (*WikiText-2*/*C4*), Divergência *KL* de *Logits*, `lm-evaluation-harness` (*MMLU*/*GSM8K*/*HumanEval*/*IFEval*), Modos de Falha Ocultos |

---

## Mapa de Arquitetura do Estágio

```mermaid
flowchart LR
    A["01 Formatos Numéricos (FP8, FP4, NF4, MXFP4, INT4/8)"] --> B["02 Calibração & Outliers (SmoothQuant, AWQ, GPTQ)"]
    B --> C["03 Execução em Hardware (W4A16 Marlin vs W8A8 MMA)"]
    B --> D["04 Esparsidade & Pruning (2:4 Sparse TC, Wanda, SparseGPT)"]
    C --> E["05 Avaliação Científica (PPL, KL-Div, Harness, NIAH)"]
    D --> E
```

---

## Navegação

* **Subir:** [Índice da Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 5: *KV Cache* e Hierarquias de Memória](../stage-05/README.md)
* **Começar Leitura:** [01 — Representação Numérica](./01-numerical-representation.md)
* **Próximo Estágio:** [Estágio 7: *Speculative Decoding* e Paralelismo Avançado →](../../phase-3/stage-07/README.md)
