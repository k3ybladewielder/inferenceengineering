# Estágio 9: Inferência Distribuída e Desagregada

> **Navegação:** [Raiz da Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)

**Fase 3 — *Kernels*, Paralelismo Avançado e Sistemas Distribuídos**

A inferência em um único nó eventualmente colide com duas paredes físicas: limites de capacidade/largura de banda agregada de *HBM* para modelos de fronteira e contenção fundamental de recursos quando o ***Prefill*** (*compute-bound*) e o ***Decode*** (*bandwidth-bound*) compartilham o mesmo silício. O Estágio 9 avança de *kernels* de nó único para a **arquitetura de inferência distribuída em escala de *datacenter***. Ele estabelece a física das interconexões de alta velocidade, a mecânica da desagregação física de *Prefill*/*Decode*, o transporte *zero-copy* de *KV cache*, o *Expert Parallelism* de *Mixture-of-Experts* (*MoE*) esparso em escala e a matemática analítica necessária para dimensionar e rebalancear dinamicamente *clusters* heterogêneos de *serving*.

---

## Progressão Arquitetural

```mermaid
flowchart LR
    S1["01. Malhas de Rede de Alta Velocidade\n(NVLink 4/5, IB NDR/XDR, RoCEv2, GPUDirect RDMA)"] --> S2["02. Arquitetura Desagregada P/D\n(Eliminando Interferência TTFT vs. ITL)"]
    S2 --> S3["03. Transporte de Estado KV\n(NIXL, UCX, Streaming por Camada, TP Resharding)"]
    S2 --> S4["04. Engenharia MoE Distribuída\n(DeepEP All-to-All, EPLB, Sobreposição de Microbatch)"]
    S3 --> S5["05. Dimensionamento de Cluster e Razão P/D\n(Dimensionamento Analítico, Inversões de Regime, Rebalanceamento Elástico)"]
    S4 --> S5
```

---

## Índice do Currículo do Estágio 9

| Ordem | Documento | Foco Principal de Engenharia |
| :--- | :--- | :--- |
| **01** | [**Malhas de Rede de Alta Velocidade**](./01-high-speed-network-fabrics.md) | *NVLink 4.0* (900 GB/s) vs. *NVLink 5.0* (1,800 GB/s), domínios coerentes *NVSwitch*, controle de fluxo baseado em créditos no *InfiniBand NDR* (400G) / *XDR* (800G), ajuste de *PFC*/*ECN*/*DCQCN* no *RoCEv2*, *kernel-bypass* *zero-copy* com `libibverbs` e *GPUDirect RDMA* sobre *switches* *PCIe*. |
| **02** | [**Arquitetura Desagregada *Prefill*/*Decode***](./02-disaggregated-prefill-decode-architecture.md) | Por que *Prefill* e *Decode* colocalizados degradam *TTFT* e *ITL*; seleção heterogênea de GPUs; arquiteturas *DistServe*, *Splitwise*, *Mooncake* e *NVIDIA Dynamo*/*NIXL*; ciclo de vida ponta a ponta de requisições; *backpressure* e modos de falha. |
| **03** | [**Transporte de Estado *KV***](./03-kv-state-transport.md) | Matemática de volume de bytes *KV*; *NIXL*, *UCX* e *Mooncake Transfer Engine*; semântica *push* vs. *pull*; *streaming* de *KV* em *pipeline* por camada; *scatter-gather* de *PagedAttention* vs. *staging* contíguo; *resharding* assimétrico de cabeças *TP*/*GQA*; pré-registro com `ibv_reg_mr`. |
| **04** | [**Engenharia de Sistemas *MoE* Distribuídos**](./04-distributed-moe-systems-engineering.md) | *Dispatch*/*combine* `All-to-All` em *Expert Parallelism* (*EP*); *kernels* `IBGDA` do *DeepEP*; desbalanceamento de carga de cauda pesada e *stragglers*; *capacity factor* vs. *Grouped GEMM* *dropless* do *MegaBlocks*; replicação de *hot experts* *EPLB*; sobreposição *ping-pong* de *dual-microbatch*. |
| **05** | [**Dimensionamento de *Cluster* e Razão *P*/*D***](./05-cluster-sizing-and-pd-ratio.md) | Derivação analítica de $N_P : N_D$ a partir de $\lambda$, $L_{\text{in}}$, $L_{\text{out}}$, taxa de acerto de *prefix cache* $\rho$, *throughput* de hardware $R_P, R_D$, limites de capacidade *VRAM* de *KV* e folga de filas; inversões de regime *Chat* vs. *RAG* vs. *Agentic Coding*; troca dinâmica de papéis. |

---

## Dependências entre Estágios

* **Fundamentos Anteriores:** O Estágio 9 constrói diretamente sobre a **física *Roofline* e aritmética de *KV Cache*** (Fase 1), ***PagedAttention* e *Continuous Batching*** (Fase 2), **primitivas de *Tensor*/*Pipeline*/*Expert Parallelism*** ([Estágio 7](../../syllabus.md#estágio-7-speculative-decoding-e-paralelismo-avançado)) e ***kernels* conscientes do hardware** ([Estágio 8](../../syllabus.md#estágio-8-otimização-em-nível-de-kernel)).
* **Integração Posterior:** Os sinais de telemetria, perfis de *MFU* e razões dinâmicas dos *pools* *P*/*D* estabelecidos aqui direcionam diretamente o ***autoscaling* baseado em filas no *KEDA*, *draining* de instâncias *Spot* e economia unitária de inferência** na [Fase 4 (Estágios 10–12)](../../syllabus.md#fase-4-finops-roteamento-inteligente-edge-e-portfólio).

---

## Navegação

* **Acima:** [Raiz da Documentação](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 8: Otimização em Nível de *Kernel*](../stage-08/README.md)
* **Começar Leitura:** [01 — Malhas de Rede de Alta Velocidade](./01-high-speed-network-fabrics.md)
* **Próximo Estágio:** [Estágio 10: *Autoscaling*, FinOps e Economia →](../../phase-4/stage-10/README.md)