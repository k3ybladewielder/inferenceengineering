# Estágio 10: *Autoscaling*, *FinOps* e Economia de Inferência

**Navegação:** [Início do Currículo](../../README.md) | [Syllabus Completo](../../syllabus.md) | **Fase 4: FinOps, Roteamento Inteligente, *Edge* e Portfólio**

---

## Visão Geral do Estágio

*Kernels* de inferência de alto desempenho e topologias de *serving* distribuído resolvem a eficiência de *pico* em um único nó ou *cluster* estático, mas plataformas de LLMs em produção vivem ou morrem com base em **elasticidade, resiliência e *unit economics***. Um *cluster* operando a 90% de *MFU* durante um pico de tráfego de 15 minutos ainda destruirá as margens brutas se passar as 23 horas restantes 85% ocioso, levar 6 minutos para fazer *cold start* de novas réplicas, perder gerações em *streaming* ativas para preempções *Spot* ou permitir que um único *tenant* barulhento esgote o *KV Cache* compartilhado do *PagedAttention*.

O Estágio 10 conecta a física de sistemas de inferência de baixo nível com orquestração *cloud-native* e engenharia financeira:

1. ***Autoscaling* Orientado a Métricas de Inferência:** Substituição de gatilhos quebrados de utilização de SO/hardware (`GPU-Util`, CPU, alocação estática de VRAM) por sinais internos da *engine* de fila, *tokens* aguardando *prefill*, saturação de *KV Cache* e taxas de consumo (*burn rate*) de *SLO* via *KEDA* e histerese de *HPA* do Kubernetes.
2. **Mitigação de *Cold Start*:** Compressão de um *cold start* de *pod* GPU em Kubernetes de 3–8 minutos para segundos usando *lazy pulling* de contêineres (*eStargz*, *SOCI*, *EROFS*), *caches* em *DaemonSet* de *NVMe* e *streaming* paralelo de *checkpoints* diretamente para a VRAM da GPU contornando o *page cache* do *host* (*GPUDirect Storage*, *Run:ai Model Streamer*, *Tensorizer*).
3. **Orquestração *Spot* e Resiliência:** Captura de reduções de custo de 60–80% em GPUs na nuvem usando capacidade preemptível sem quebrar fluxos *Server-Sent Events* (*SSE*) voltados ao usuário, combinando manipuladores de interrupção de nuvem, corte instantâneo de admissão, *graceful draining*, continuação de estado de *tokens*/*KV* e *pools* de capacidade multinível *On-Demand* + *Spot*.
4. ***Unit Economics* de Inferência:** Derivação de fórmulas matemáticas exatas de custo (\$/1M *tokens* de entrada e \$/1M *tokens* de saída) a partir do custo horário da GPU, *MFU*, *MBU*, residência de *KV Cache* e ocupação diurna; quantificação da assimetria de custo de 3×–10× de saída vs. entrada, fronteiras de *Pareto* de *batch size* e seleção de *SKU* entre H100, H200, B200 e L40S.
5. **Governança *Multi-Tenant*:** Implementação de medição exata por tipo de *token* (prefixo em *cache*, saída visível, *reasoning* oculto, chamadas de ferramenta), cotas atômicas em duas fases de *TPM*/*RPM*/concorrência, isolamento de *noisy-neighbor* no nível do escalonador (*Deficit Round Robin*, limites de *KV* por *tenant*, isolamento *S-LoRA*) e *pipelines* idempotentes de telemetria de *chargeback*.

---

## Módulos de Tópicos

| # | Documento | Foco Principal e Mecanismos-Chave |
| :--- | :--- | :--- |
| **01** | [*Autoscaling* Orientado a Métricas de Inferência](./01-inference-metric-driven-autoscaling.md) | Modos de falha de `GPU-Util` e métricas estáticas de VRAM; `num_requests_waiting`, *tokens* de *prefill* na fila, `gpu_cache_usage_perc`, *burn rates* de *SLO*; gatilhos PromQL de `ScaledObject` do *KEDA*, matemática de *HPA*, janelas assimétricas de estabilização e histerese. |
| **02** | [Mitigação de *Cold Start*](./02-cold-start-mitigation.md) | Decomposição do *cold start* em 6 estágios; *lazy pulling* de imagens (*eStargz*, *AWS SOCI*, *EROFS*/*SquashFS*); contorno do *page cache* do *host* com *GPUDirect Storage* (`cuFile`), *Run:ai Model Streamer* e *Tensorizer*; *DaemonSets* de *NVMe* local, *cache* de *JIT*/*CUDA Graph* e *pools* *balloon* em espera. |
| **03** | [Orquestração *Spot* e Resiliência](./03-spot-orchestration-and-resilience.md) | Precificação *Spot* e janelas de interrupção de 30s–120s (AWS/GCP/Azure); *polling* de *IMDS*, *Node Termination Handler* e *Karpenter*; queda de *readiness* + corte de admissão `503`; *graceful drain* de *SSE* vs. continuação de estado de *tokens* e migração de *KV* via *RDMA*; *pools* mistos de base *On-Demand* + rajada *Spot*. |
| **04** | [*Unit Economics* de Inferência](./04-inference-unit-economics.md) | Derivação a partir dos primeiros princípios de \$/1M *tokens* de entrada e saída a partir de $C_{\text{gpu}}$, $\Phi_{\text{peak}}$, $\beta_{\text{HBM}}$, *MFU*, *MBU* e ocupação $U_{\text{avg}}$; fatores físicos do custo de saída 3×–10× maior; curvas de *Pareto* Custo vs. *Batch Size* vs. *ITL*; seleção de *SKU* H100 vs. H200 vs. B200 vs. L40S. |
| **05** | [Governança *Multi-Tenant*](./05-multi-tenant-governance.md) | Taxonomia granular de *tokens* (sem *cache*, com *prefix-cache*, visíveis, *reasoning*, *tool-call*); reserva e reconciliação atômica em duas fases via Redis Lua para *TPM*/*RPM*/concorrência; enfileiramento justo *Deficit Round Robin* (*DRR*), limites de cota de *KV*, isolamento de *prefix-cache* e *LoRA*; *pipelines* de *chargeback* Kafka/ClickHouse. |

---

## Navegação

* **Subir:** [Início do Currículo](../../README.md) | [Syllabus Completo](../../syllabus.md)
* **Estágio Anterior:** [← Estágio 9: Inferência Distribuída e Desagregada](../../phase-3/stage-09/README.md)
* **Começar Leitura:** [01 — *Autoscaling* Orientado a Métricas de Inferência](./01-inference-metric-driven-autoscaling.md)
* **Próximo Estágio:** [Estágio 11: *AI Gateway*, Roteamento e Confiabilidade →](../stage-11/README.md)
