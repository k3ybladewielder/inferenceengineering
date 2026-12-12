# 03. Orquestração *Spot* e Resiliência

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: Mitigação de *Cold Start*](./02-cold-start-mitigation.md) | **Tópico 03 de 05** | [Próximo: *Unit Economics* de Inferência →](./04-inference-unit-economics.md)

---

Provedores de nuvem vendem servidores de GPU ociosos e sobressalentes — chamados de instâncias ***Spot*** ou ***Preemptible*** — com descontos de 60% a 85%, mas podem tomar esses servidores de volta com apenas 30 a 120 segundos de aviso prévio. Este capítulo explica como executar inferência de IA em GPUs *Spot* de forma confiável para que, quando um servidor for recuperado, *streams* ativos de usuários terminem de forma limpa ou continuem transparentemente em outra máquina sem conexões derrubadas.

## Conceitos e Terminologia Fundamentais

Cada mecanismo de nuvem, redes, Kubernetes e *LLM* referenciado neste documento é definido abaixo em ordem de dependência:

### A. Capacidade de GPU na Nuvem, Precificação e Regiões
* ***COGS* (*Cost of Goods Sold*) e Margem Bruta:** *COGS* é o custo direto de infraestrutura necessário para entregar *tokens* de IA; **margem bruta** é o lucro restante após subtrair o *COGS* da receita.
* ***Hyperscalers* e *Neoclouds*:** Grandes provedores de nuvem de propósito geral (**AWS**, **GCP**, **Azure**) e provedores de nuvem especializados focados em GPU.
* **GPUs *On-Demand*, *Reserved Instances* / *Savings Plans* e *Spot* / *Preemptible*:** GPUs ***On-Demand*** são alugadas a preço cheio sem interrupção planejada. ***Reserved Instances* / *Savings Plans*** oferecem descontos de 30–45% para compromissos de 1–3 anos. ***Spot Instances* / *Spot VMs*** são capacidade sobressalente vendida com 60–85% de desconto que o provedor pode recuperar mediante aviso curto.
* **Região, Zona de Disponibilidade (*AZ*), *SKU* de GPU e `InsufficientInstanceCapacity` (*ICE*):** Uma **Região** é uma área geográfica (ex.: `us-east-1`), dividida em datacenters isolados chamados ***Availability Zones* (*AZs*)** (`us-east-1a/b/c`). Um ***SKU*** é um modelo específico de servidor/GPU (ex.: AWS `g6e`, `p4d`, `p5`; GCP `a2`, `a3`, `g2`; Azure `ND`, `NC`). ***ICE*** é o erro retornado quando um *pool* não tem GPUs *Spot* sobressalentes disponíveis.

### B. Sinais de Interrupção, Sinais de SO e *Draining* no Kubernetes
* ***IMDS* / *IMDSv2* (`169.254.169.254`), *Metadata Server* e *Scheduled Events*:** Toda VM na nuvem expõe um ***Instance Metadata Service* (*IMDS*)** local no IP *link-local* `169.254.169.254` (ou `metadata.google.internal` no GCP). Fazer *polling* nele detecta avisos de recuperação com 120 segundos de antecedência na AWS (***IMDSv2***), 30 segundos de antecedência no GCP (***Metadata Server*** / sinal de energia ***ACPI G2 Soft Off***) ou 30 segundos de antecedência no Azure (***Scheduled Events***).
* ***AWS Rebalance Recommendation*, *EventBridge* e *SQS*:** Um aviso antecipado da AWS enviado *antes* da contagem regressiva de 120 segundos quando um *pool Spot* está em alto risco de recuperação, roteado via ***EventBridge*** (barramento de eventos) para uma fila de mensagens ***SQS***.
* ***Karpenter*, `NodePool` e *AWS Node Termination Handler* (*NTH*):** ***Karpenter*** é um *autoscaler* de nós do Kubernetes que provisiona GPUs substitutas e prioriza *pools* por **`weight`** (ex.: *Spot* `weight: 100`, *fallback On-Demand* `weight: 10`), posteriormente **consolidando** cargas de volta para *Spot* via um ***descheduler*** quando *Spot* retorna. ***NTH*** é um controlador/*DaemonSet* de *cluster* que escuta *IMDS*/*SQS* e inicia o *graceful draining*.
* **`kubectl cordon` (`node.spec.unschedulable`), `SIGTERM`, `SIGKILL` e `terminationGracePeriodSeconds`:** ***Cordoning*** marca um nó como não escalonável para que nenhum novo *pod* pouse nele. **`SIGTERM`** é o sinal educado de desligamento do Unix; **`SIGKILL`** encerra o processo à força caso não tenha saído após **`terminationGracePeriodSeconds`** (deve ser `110s` na AWS ou `25s` no GCP/Azure em vez do padrão de `30s` do Kubernetes).

### C. Redes, *Proxies* e Corte de *Ingress*
* ***TCP Socket*, *TLS* e *SSE* (`text/event-stream`):** Um ***TCP socket*** é uma conexão de rede persistente (criptografada com ***TLS***). ***SSE*** é um formato de *streaming* HTTP que envia *tokens* gerados um a um sobre uma única conexão de longa duração.
* **Códigos de Status HTTP (`200`, `502`, `503`), `EOF` e `Retry-After`:** `200 OK` indica sucesso; `502 Bad Gateway` / `EOF` (*End-of-File*) indicam uma conexão quebrada no meio do *stream*; `503 Service Unavailable` com `Retry-After: 0` instrui o *proxy* a tentar novamente imediatamente uma requisição não iniciada em outro servidor.
* **`readinessProbe`, `EndpointSlice`, `kube-proxy` (`iptables`/`IPVS`) e *Envoy `xDS`* / *ALB*:** O Kubernetes verifica a saúde do *pod* via **`readinessProbe`**. Quando um *pod* passa a `NotReady`, o Kubernetes atualiza registros **`EndpointSlice`**, que se propagam para **`kube-proxy`** (regras de roteamento `iptables`/`IPVS` no *kernel*) e *load balancers* (***Envoy `xDS`*** ou **AWS *ALB***) para parar de enviar novo tráfego.
* **Tempestade de Retentativas *Thundering-Herd*:** Uma cascata de falhas em que dezenas de clientes desconectados tentam novamente *prompts* inteiros simultaneamente nos *pods* sobreviventes, saturando seus *KV Caches*.

### D. Continuação de *Tokens* e Migração ao Vivo de Estado *KV*
* **Decodificação Autoregressiva, `token_ids`, `max_tokens`, `temperature` e `seed` do *RNG*:** *LLMs* geram um *token* por vez com base em todos os *tokens* precedentes (`token_ids`), parando em `max_tokens`, com aleatoriedade controlada por `temperature` e uma **`seed`** de Gerador de Números Aleatórios (*RNG*).
* **Continuação de Estado de *Tokens* (`event: drain_handoff`):** Um padrão em que o ***AI Gateway*** mantém em *buffer* os *tokens* já enviados ao usuário; se um *pod Spot* precisar sair cedo, ele envia `drain_handoff` e o *gateway* refaz transparentemente o *prefill* de `prompt + emitted_tokens` em um *pod* saudável mantendo o *socket SSE* do cliente aberto.
* ***GQA* (*Grouped-Query Attention*), `KV heads` e *FP16*:** Um design de atenção onde múltiplas cabeças de *query* compartilham menos cabeças de *Key*/*Value* (`n_kv = 8`), reduzindo a pegada em *FP16* (2 bytes/número) do *KV Cache*.
* ***GPUDirect RDMA*, *InfiniBand* / *RoCEv2* e Transferência Desagregada de *KV* (*NIXL* / *Mooncake* / *LMCache*):** ***RDMA*** (*Remote Direct Memory Access*) copia memória diretamente da *VRAM* da GPU de um servidor para a de outro através de redes ultrarrápidas ***InfiniBand*** ou ***RoCEv2*** (*RDMA over Converged Ethernet*) (200 Gbps = 25 GB/s), orquestrado por *engines* de transferência de *KV* como ***NIXL***, ***Mooncake*** ou ***LMCache***.

---

## 1. Economia e Volatilidade de GPUs *Spot* / *Preemptible*

A infraestrutura de GPU na nuvem é o item dominante de *COGS* (*Cost of Goods Sold*) de qualquer plataforma de inferência de *LLMs*. *Hyperscalers* e *neoclouds* vendem capacidade de GPU sobressalente e não reservada como ***Spot Instances* (AWS)**, ***Spot VMs* (GCP)** ou ***Spot Virtual Machines* (Azure)** com grandes descontos em troca do direito de recuperar a VM mediante aviso curto.

### 1.1 Arbitragem de Desconto vs. Janelas de Interrupção

| Provedor de Nuvem | Desconto Típico de GPU vs. *On-Demand* | Janela de Aviso de Interrupção | Mecanismo de Sinalização |
| :--- | :--- | :--- | :--- |
| **AWS EC2 *Spot*** | **60% – 75%** (ex.: `g6e` / `p4d` / `p5`) | Aviso rígido de **120 segundos** (+ *Rebalance Recommendation* anterior) | *IMDSv2* (`spot/instance-action`), *EventBridge* -> *SQS* |
| **GCP *Spot VMs*** | **60% – 85%** (ex.: `a2` / `a3` / `g2`) | Aviso rígido de **30 segundos** | *Metadata* (`instance/preempted`), *ACPI G2 Soft Off*, `SIGTERM` |
| **Azure *Spot VMs*** | **60% – 80%** (ex.: séries `ND` / `NC`) | Aviso rígido de **30 segundos** | *Azure Scheduled Events IMDS* (`scheduledevents`) |

*Exemplo de Impacto Unitário:* Se um nó 8× H100 cai de **\$32,00/h *On-Demand*** para **\$11,50/h *Spot*** (64% de desconto), o custo bruto de computação por 1M de *tokens* cai **2,78×** — frequentemente toda a diferença entre margens brutas negativas e positivas.

### 1.2 Por que a Execução Ingênua em *Spot* Destrói a Confiabilidade de *LLMs*

Executar padrões de *Spot* para microsserviços *stateless* convencionais em uma *engine* de inferência de *LLM* causa quatro modos graves de falha:
1. ***Streams SSE* de Longa Duração Quebrados:** Uma geração ativa de *chat* ou raciocínio agêntico roda sobre uma única conexão *TCP* HTTP `text/event-stream` (*SSE*) com estado por 10–90 segundos. Um `SIGTERM` padrão do Kubernetes + `SIGKILL` em 30 s corta de 30 a 100 *streams* concorrentes de usuários no meio da frase.
2. ***KV Cache* e Computação de *Prefill* Desperdiçados:** Matar um *pod* mantendo 60 GB de estado *KV* quente desperdiça todos os *FLOPs* de *prefill* já executados para aquelas requisições.
3. **Tempestades de Retentativas *Thundering-Herd*:** Quando 100 *streams* de clientes falham simultaneamente com HTTP `502`/`EOF`, clientes/*SDKs* tentam novamente *prompts* inteiros imediatamente nas réplicas restantes — disparando a saturação de *KV* em *pods* saudáveis e desencadeando preempções em cascata!
4. **Desregistro Lento de *Endpoints* no Kubernetes:** Mesmo após `SIGTERM`, regras `iptables`/`IPVS` do `kube-proxy` e *load balancers* de *ingress* (`Envoy`, `ALB`) continuam roteando *novas* requisições recebidas para o *pod* agonizante por 2–15 segundos a menos que sejam cortados explicitamente.

---

## 2. Detecção de Sinais de Interrupção na Nuvem e *Hooks* de Plano de Controle

Um *serving* resiliente em *Spot* depende de detectar o aviso de recuperação do provedor em **< 2 segundos** e separar imediatamente o **corte de admissão** do **encerramento da execução**. Conceitualmente, se uma GPU *Spot* é recuperada no meio da geração, o trabalho restante pode ser retomado em uma GPU saudável exatamente como chamar `model.generate(input_ids=torch.cat([prompt_ids, generated_ids]))` — seja refazendo o *prefill* dos IDs de *tokens* no *gateway* ou copiando diretamente os tensores pré-computados do *KV Cache* via *RDMA*.

### 2.1 *Polling* de Metadados da Instância e Filas *EventBridge*

Todo provedor de nuvem expõe avisos de preempção dentro do *Instance Metadata Service link-local* do nó (`169.254.169.254`):

* **AWS *IMDSv2*:** Faça *polling* em `GET http://169.254.169.254/latest/meta-data/spot/instance-action` a cada 2 segundos (com *token* de sessão *IMDSv2*). Retorna HTTP `404` normalmente; retorna HTTP `200` com JSON `{"action": "terminate", "time": "2026-11-24T21:10:00Z"}` exatamente 120 segundos antes do encerramento forçado.
  * ***AWS Rebalance Recommendation*:** Faça *polling* em `spot/rebalance-recommendation` (ou assine via ***EventBridge* -> *SQS*** consumido pelo ***Karpenter*** ou ***AWS Node Termination Handler* (*NTH*)** em modo *Queue-Processor*). Isso dispara *minutos antes* de um aviso de interrupção quando a AWS detecta risco elevado de recuperação do *pool Spot* — dando ao *cluster* tempo para lançar um nó de GPU substituto **antes** mesmo de a contagem regressiva de 120 segundos do *drain* começar!
* **GCP *Metadata Server*:** Faça *polling* em `GET http://metadata.google.internal/computeMetadata/v1/instance/preempted` (`Metadata-Flavor: Google`) com `wait_for_change=true` (o *hanging GET* retorna instantaneamente quando vira de `FALSE` para `TRUE`, entregando os 30 segundos completos).
* **Azure *Scheduled Events*:** Faça *polling* em `GET http://169.254.169.254/metadata/scheduledevents?api-version=2020-07-01` (`Metadata: true`) procurando por `EventType: "Preempt"`.

### 2.2 Ações do Plano de Controle do Kubernetes no Aviso

No momento em que o ***Karpenter*** (manipulador nativo de interrupções *SQS*) ou o ***Node Termination Handler* (*DaemonSet*)** detecta uma interrupção:
1. ***Cordon* do Nó (`kubectl cordon`):** Marca `node.spec.unschedulable = true` para que o `kube-scheduler` não possa alocar novos *pods* na VM prestes a morrer.
2. **Disparar Provisionamento Substituto:** O *Karpenter* cria imediatamente um nó de GPU substituto (escolhendo uma *AZ* alternativa ou *SKU* de GPU que não esteja sofrendo recuperação no momento) para que o *cold start* se sobreponha à janela de *draining*!
3. **Notificar *Sidecar* de *Drain* / *Endpoint* de *Readiness* do *Pod*:** Em vez de enviar `SIGTERM` imediatamente (ou, se `SIGTERM` for enviado, garantindo que a *engine* o capture de forma limpa), o agente do nó chama um *hook* local de *drain* no *pod* de inferência (`POST http://pod-ip:8080/admin/drain`) e define um **`terminationGracePeriodSeconds` longo**:
   * AWS (aviso de 120 s): defina `terminationGracePeriodSeconds: 110`.
   * GCP / Azure (aviso de 30 s): defina `terminationGracePeriodSeconds: 25`.

---

## 3. *Graceful Draining* de Conexões *SSE* Ativas e Migração de Estado

Assim que um *pod* entra no estado `DRAINING`, dois invariantes estritos governam a janela de contagem regressiva: **zero novas requisições admitidas** e **zero *tokens* em voo perdidos**.

### 3.1 Corte Instantâneo de *Ingress* (Queda de *Readiness* + Rejeição pela *Engine*)

Confiar apenas no `SIGTERM` do Kubernetes para remover um *pod* dos objetos `EndpointSlice` do *Service* introduz uma perigosa **condição de corrida de 2–10 segundos**:
* O `kubelet` executa `readinessProbe` periodicamente (padrão `periodSeconds: 10, failureThreshold: 3` $\implies$ **30 segundos** antes mesmo de o Kubernetes marcar o *pod* como `NotReady`!).
* Mesmo após `NotReady`, atualizações de `EndpointSlice` precisam se propagar para o `kube-proxy` ou *endpoints* *xDS* do *Envoy*.

**Correção em Produção — Defesa em Profundidade:**
1. ***Readiness Probe* Rápida:** Defina `readinessProbe` com `periodSeconds: 1, failureThreshold: 1, timeoutSeconds: 1` batendo em `/health/ready`. Quando `/admin/drain` é acionado (ou `SIGTERM` chega), `/health/ready` vira para `503 Service Unavailable` em **< 1 ms**, removendo o *pod* do roteamento do *Envoy*/*Gateway* dentro de ~1–2 segundos.
2. **Portão de Admissão no Nível da *Engine* (`503` + `Retry-After: 0`):** Qualquer requisição que chegue ao *pod* agonizante durante aquela corrida de propagação de 1–2 segundos é rejeitada *antes* de entrar na fila de espera ou executar *prefill* com HTTP `503` e cabeçalho `X-Inference-Draining: true`. O *AI Gateway* imediatamente e transparentemente tenta novamente essa requisição não iniciada em uma réplica saudável com **zero trabalho de GPU desperdiçado** e **latência de retentativa < 5 ms**.
3. **Nunca Feche *Keep-Alive* Ocioso Lentamente, Nunca Mate *SSE* Ativo:** Garanta que o *Envoy*/*Gateway* distinga rejeição `503` pré-*stream* (segura para retentar) de *EOF* no meio do *stream*.

### 3.2 Opção A: *Drain-to-Completion* (Janela de 120s da AWS)

Para cargas padrão de *chat*/completação interativa (geração restante tipicamente de 100–2.000 *tokens* a 40–80 *tokens*/s = **2 a 50 segundos**), **110 segundos são suficientes para finalizar ~98–99,9% dos *streams SSE* ativos nativamente**:
* A *engine* congela a fila `WAITING` (ou rejeita/rerroteia requisições em espera de volta ao *gateway*) e continua avançando o *continuous batch* `RUNNING` até `num_requests_running == 0`.
* Como nenhum novo *prefill* entra no *pod*, o *batch size* da GPU diminui monotonicamente, **acelerando o *ITL*** para as requisições restantes em *drain* para que terminem ainda mais rápido!
* Assim que `active_streams == 0`, a *engine* encerra de forma limpa com status `0`, liberando o nó antecipadamente.

### 3.3 Opção B: Continuação Transparente no Cliente e Migração de Estado *KV* (Janela de 30s / Raciocínio Longo)

No **GCP/Azure (aviso de 30 segundos)**, ou na **AWS** quando uma requisição agêntica/de raciocínio ainda tem 4.000+ *tokens* restantes para gerar em $T - 10\text{ s}$ antes do `SIGKILL`:

#### Padrão 1: Continuação de Estado de *Tokens* Bufferizada no *Gateway* (Zero Conexões de Cliente Derrubadas)
Como a decodificação autoregressiva de *LLMs* é determinística/*stateless* até o prefixo exato de `prompt + generated_tokens_so_far`:
1. O ***AI Gateway* / *Orchestrator Proxy*** (que termina o *socket TCP* público *TLS*/*SSE* do cliente) armazena em *buffer* a sequência de `token_ids` (ou blocos de texto) já transmitidos ao cliente para cada requisição ativa.
2. Em $T_{\text{deadline}}$ (ex.: 10 s antes de `SIGKILL` na AWS, ou 5 s antes de `SIGKILL` no GCP), o *pod* em *drain* emite um quadro de controle interno limpo (`event: drain_handoff`, incluindo `last_token_id` e `finish_reason: "preempted"`) e fecha a conexão *upstream* de *backend*.
3. O *AI Gateway* **mantém o *socket SSE* *downstream* do cliente aberto**, concatena `original_prompt + tokens_emitted_so_far` e despacha uma requisição de continuação para uma réplica saudável (definindo `max_tokens = original_max_tokens - emitted_count` e preservando `temperature=0` ou a *seed* do *RNG*).
4. **Custo e Latência:** Refazer o *prefill* de um contexto de 4.000 *tokens* em uma réplica H100 *FP8* leva apenas **~100–200 ms**. Para o usuário final, o *stream* pausa brevemente por 150 ms e continua no meio da frase sem um único *token* perdido ou erro HTTP!

#### Padrão 2: Migração ao Vivo de Blocos do *KV Cache* sobre *RDMA* / *NVMe* Compartilhado
Quando os contextos são massivos (**64K–128K *tokens***), recomputar o *prefill* na réplica de destino leva **5–15 segundos**, violando a continuidade em um aviso de 30 segundos do GCP.
* Usando *engines* desagregadas de transferência de *KV* (***NIXL* / *Mooncake* / *LMCache* sobre *GPUDirect RDMA***):
  * Um contexto de 128K *tokens* no **Llama-3-70B (*GQA* com 8 cabeças *KV*, 80 camadas, *FP16*)** ocupa:
    $$2 \times 80 \times 8 \times 128 \times 2\text{ bytes} \times 128{,}000 = 41.94\text{ GB}$$
  * Sobre ***InfiniBand* / *RoCEv2 RDMA* de 200 Gbps (25 GB/s)**, migrar todo esse estado *KV* de 128K diretamente da *VRAM* da GPU *Spot* agonizante para a *VRAM* de uma réplica saudável leva **~1,7 segundos** — confortavelmente dentro mesmo de uma janela de preempção de 30 segundos do GCP!
  * Sobre ***Ethernet* padrão de 10–25 Gbps (1,2–3,0 GB/s)**, mover 42 GB leva **14–35 segundos** — lento demais para preempção de 30s, tornando preferível a Continuação de Estado de *Tokens* (Padrão 1) ou o *checkpointing* antecipado para *NVMe*/Redis compartilhado rápido no evento de `Rebalance Recommendation`.

---

## 4. Arquitetura Mista de Base *On-Demand* + Capacidade em Rajada *Spot*

Plataformas de inferência em produção nunca operam 100% em *Spot* para níveis de *SLA* estritos porque provedores de nuvem sofrem periodicamente **secas regionais de capacidade *Spot* (`InsufficientInstanceCapacity`)** em que zero GPUs *Spot* ficam disponíveis em toda uma região.

### 4.1 Estratégia de *Pooling* de Capacidade em Três Camadas

1. **Camada 1 — *Pool* Base *On-Demand* / *Reserved* (20%–40% do Pico, 100% do Vale Diurno):**
   * Dimensionado para o piso previsível de tráfego 24/7 (de modo que a utilização de base permaneça >75%, maximizando descontos de *Reserved Instance* / *Savings Plan* de 30–45%).
   * Nunca sofre preempção; absorve tráfego instantaneamente se a capacidade *Spot* desaparecer temporariamente.
   * Lar ideal para **sessões de contexto ultra-longo** ou ***prefix caches sticky*** onde o custo de migração é mais alto.
2. **Camada 2 — *Pool* de Rajada *Spot* Diversificado Multi-*AZ* / Multi-*SKU* (60%–80% do Pico):**
   * **Diversificação entre *AZs*:** *Pools* de capacidade *Spot* são isolados por `(Region, AvailabilityZone, InstanceType)`. Configurar o `NodePool` do *Karpenter* entre todas as *AZs* (`us-east-1a/b/c/d`) e múltiplas famílias compatíveis de GPU (ex.: `g6e.12xlarge` [4× L40S], `p4d.24xlarge` [8× A100], `p5.48xlarge` [8× H100], ou `g6e.xlarge` vs `g6e.2xlarge` de GPU única) evita o esgotamento de um único *pool*.
   * **Nota sobre Equivalência entre *SKUs*:** Diferentes *SKUs* de GPU exigem perfis de *serving* correspondentes (ex.: 70B *FP8* cabe em 1× H200 ou 2× H100 ou 4× L40S). Mantenha alvos separados de *Deployment*/*KEDA* por família de *SKU* atrás de um roteador unificado *AI Gateway* ponderado por latência/profundidade de fila, em vez de misturar GPUs heterogêneas em um único *Deployment*.
3. **Camada 3 — Transbordamento Automático para *On-Demand*:**
   * Configure prioridades duplas de `NodePool` no *Karpenter* (ou `capacity-type: ["spot", "on-demand"]` com *pool Spot* `weight: 100` e *fallback On-Demand* `weight: 10`).
   * Se o provisionamento *Spot* retornar `InsufficientInstanceCapacity`, o *Karpenter* cai automaticamente para *On-Demand* em segundos para que o *scale-out* do *KEDA* nunca trave em *pods* `Pending`. Assim que a capacidade *Spot* retornar, um *loop* agendado de ***descheduler* / consolidação do *Karpenter*** drena graciosamente nós de rajada *On-Demand* de volta para nós *Spot* mais baratos.

---

## 5. Diagramas de Arquitetura e Linha do Tempo de Preempção

### 5.1 Arquitetura Mista de Base *On-Demand* + Capacidade em Rajada *Spot*

```mermaid
flowchart TD
    REQ["Tráfego de Inferência Recebido"] --> GW["AI Gateway (Proxy SSE + Buffer de Tokens de Stream)"]

    GW -->|"Base + Contexto Longo com Estado"| OD_POOL["Camada 1: Pool Base On-Demand / Reserved (Sempre Disponível)"]
    GW -->|"Tráfego de Rajada Elástica"| SPOT_POOL["Camada 2: Pool Spot Multi-AZ / Multi-SKU (60-80% Mais Barato)"]
    GW -->|"Fallback em Seca de Spot"| SPILL["Camada 3: Pool de Transbordamento On-Demand (Auto-Consolida de Volta)"]

    KEDA["KEDA + HPA (Fila / Saturação KV)"] -->|"Pods Pending de Scale-Out"| KARP["Karpenter Scheduler"]
    KARP -->|"Weight 100 (Rajada Primária)"| SPOT_POOL
    KARP -->|"Weight 10 (Fallback ICE)"| SPILL

    SQS["AWS EventBridge / SQS + Poller IMDS"] -->|"Aviso Rebalance (Proativo)"| KARP
    SQS -->|"Aviso de Preempção 120s / 30s"| NTH["Node Termination / Drain Controller"]
    NTH -->|"Cordon + /admin/drain"| SPOT_POOL
```

### 5.2 Aviso de Preempção *Spot* -> Queda de *Readiness* -> *Graceful Drain* de *SSE* e Continuação

```mermaid
sequenceDiagram
    participant Cloud as "IMDS da Nuvem / EventBridge"
    participant Drain as "Karpenter / Drain Controller"
    participant SpotPod as "Pod vLLM Spot"
    participant GW as "AI Gateway (Proxy SSE)"
    participant HealthyPod as "Réplica Saudável (On-Demand/Spot)"
    participant Client as "Cliente Usuário Final"

    Client->>GW: "Stream SSE Ativo A (curto) e Stream B (raciocínio longo)"
    GW->>SpotPod: "Transmitindo tokens para A e B"

    Cloud-->>Drain: "T=0s: Aviso de Preempção (120s AWS / 30s GCP)"
    par Corte Instantâneo e Substituição Proativa
        Drain->>Drain: "Cordon no nó + lançar nó GPU substituto imediatamente"
        Drain->>SpotPod: "POST /admin/drain (virar /health/ready para 503)"
    end

    Note over SpotPod: "Novas requisições POST recebem 503 Retry-After:0 e saltam para HealthyPod"
    SpotPod-->>Client: "T=25s: Stream A termina naturalmente via GW (zero impacto)"

    Note over SpotPod,GW: "T=105s (prazo rígido T-15s): Stream B ainda gerando"
    SpotPod-->>GW: "Emitir evento interno: drain_handoff (último token emitido)"
    Drain->>SpotPod: "SIGTERM -> Saída limpa (todos os outros streams drenados)"

    GW->>HealthyPod: "Reproduzir prompt + tokens bufferizados do Stream B (prefill FP8 150ms)"
    HealthyPod-->>GW: "Retomar stream de tokens delta transparentemente"
    GW-->>Client: "Continuar mesmo socket TCP SSE (zero desconexão do cliente)"
```

---

## 6. Casos de Borda Operacionais e Armadilhas

| Caso de Borda | Impacto | Mitigação |
| :--- | :--- | :--- |
| **`terminationGracePeriodSeconds` deixado no padrão de 30 s na AWS** | `kubelet` envia `SIGKILL` 90 s antes da hora, cortando *streams SSE* ativos desnecessariamente. | Defina `terminationGracePeriodSeconds: 110` em *pods Spot* na AWS; `25` no GCP/Azure. |
| ***Gateway* retenta queda de *SSE* HTTP 200 no meio do *stream* às cegas** | Cliente recebe o início da resposta duplicado (`"Claro, aqui..."` duas vezes). | *Gateway* armazena em *buffer* a contagem de *tokens* emitidos e emenda a continuação **a partir do deslocamento exato de *byte*/*token*** invisivelmente. |
| **Amostragem não determinística muda o tom da continuação** | Troca de temperatura no meio da frase produz pequena mudança de fraseado. | Passe `seed` da requisição ou continue transparentemente com `prompt + generated_tokens` (imperceptível na prática). |
| **Todas as réplicas em uma *AZ Spot* recuperadas simultaneamente** | Frota perde 50% da capacidade em 30 s (`InsufficientInstanceCapacity` naquela *AZ*). | Espalhe por $\ge 3$ *AZs* + $\ge 2$ tipos de instância de GPU + mantenha base *On-Demand* Camada 1. |

---

**Navegação:** [← Visão Geral do Estágio 10](./README.md) | [← Anterior: Mitigação de *Cold Start*](./02-cold-start-mitigation.md) | **Tópico 03 de 05** | [Próximo: *Unit Economics* de Inferência →](./04-inference-unit-economics.md)
