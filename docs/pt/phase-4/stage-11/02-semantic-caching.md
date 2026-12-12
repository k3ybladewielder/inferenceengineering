# 02 — *Semantic Caching*

[← Anterior: 01 — Roteamento Dinâmico e *Model Cascading*](./01-dynamic-routing-and-model-cascading.md) | [Visão Geral do Estágio 11](./README.md) | [Próximo: 03 — Roteamento *Session-Aware* e *Prefix-Aware* →](./03-session-aware-and-prefix-routing.md)

---

*Caches* web de correspondência exata raramente acertam em *prompts* de linguagem natural porque usuários formulam a mesma pergunta de maneiras ligeiramente diferentes. Este documento explica como *AI gateways* usam *embeddings* vetoriais densos, índices de similaridade em memória, *guardrails* estritos de verificação e invalidação com escopo de *tenant* para servir intenções repetidas em milissegundos com zero computação de GPU.

## Conceitos e Terminologia Fundamentais

* ***Exact Byte Caching* e `SHA-256`:** *Caching* tradicional que indexa respostas por um *hash* criptográfico exato (`SHA-256`) da *string* bruta de entrada, errando requisições parafraseadas.
* ***Embedding* Vetorial Denso e *Semantic Caching*:** Um ***embedding*** mapeia texto para um vetor numérico de comprimento fixo em $\mathbb{R}^d$ representando seu significado. ***Semantic Caching*** indexa esses vetores para que *prompts* parafraseados possam corresponder a requisições respondidas anteriormente sem executar *prefill* ou *decode* na GPU.
* ***TTFT* e Latência *E2E*:** ***TTFT* (*Time to First Token*)** é o atraso até o primeiro *token* de saída chegar; **Latência *E2E* (*End-to-End*)** é o tempo total até a resposta terminar.
* ***ANN* (*Approximate Nearest Neighbor*):** Algoritmos de busca que encontram os vetores mais próximos em um conjunto de dados em tempo sublinear com perda mínima de acurácia, evitando uma varredura exaustiva $O(N)$.
* ***RAG* (*Retrieval-Augmented Generation*) e *PII*:** ***RAG*** injeta documentos externos recuperados em um *prompt* no momento da consulta. ***PII* (*Personally Identifiable Information*)** são dados sensíveis de usuário ou *tenant* que nunca devem vazar entre fronteiras organizacionais.
* ***Bi-Encoder* vs. *Cross-Encoder* (e *NLI*):** Um ***bi-encoder*** gera *embedding* de um único *prompt* independentemente em um vetor para que entradas em *cache* possam ser pré-indexadas. Um ***cross-encoder*** processa um par `(query, candidate)` em conjunto através de atenção completa — ideal para verificação limítrofe de acarretamento em ***NLI* (*Natural Language Inference*)**, mas $O(N)$ e lento demais para busca primária.
* ***Matryoshka Representation Learning* (*MRL*):** Um método de treinamento que concentra as características mais informativas nas dimensões iniciais de um *embedding* para que vetores possam ser truncados (ex.: $d=768 \to 256$) visando economizar RAM e computação.
* ***ONNX Runtime*, *TensorRT*, Quantização *INT8* e *AVX-512 VNNI*:** ***ONNX Runtime*** executa modelos exportados no formato aberto *ONNX*, frequentemente usando **quantização estática *INT8*** (inteiros de 8 bits) acelerada em CPUs por instruções vetoriais ***AVX-512 VNNI***. ***TensorRT*** compila e executa modelos quantizados em ***Tensor Cores*** de GPU. ***Sequence unpadding*** e ***micro-batching*** evitam computação desperdiçada em *tokens* de preenchimento e amortizam carregamentos de pesos entre requisições concorrentes.
* **Normalização L2, Similaridade de Cosseno, *SIMD* e *FMA*:** **Normalização L2** escala um vetor pelo seu comprimento euclidiano ($\|u\|_2$) para comprimento unitário $1$. **Similaridade de cosseno** mede o ângulo entre dois vetores; em vetores de comprimento unitário, reduz-se a um produto escalar executado via instruções de CPU ***SIMD*** (*Single Instruction, Multiple Data*) ***FMA*** (*Fused Multiply-Add*).
* ***HNSW* (*Hierarchical Navigable Small World*) e *SQ8*:** ***HNSW*** é um grafo de proximidade multicamada em memória (como uma *skip list*) permitindo busca *ANN* $O(\log N)$, controlado por `M` (arestas por nó), `efConstruction` (largura de feixe na construção) e `efSearch` (largura de feixe na consulta). ***SQ8* (*Scalar Quantization*)** comprime coordenadas `float32` (4 bytes) para `int8` (1 byte) para economia de $4\times$ de RAM. ***Filtered HNSW*** evita travessias de grafo em beco sem saída ou resultados *top-$k$* vazios ao combinar busca vetorial com filtros de *tenant*.
* ***IVF-PQ* (*Inverted File with Product Quantization*) e *ADC*:** ***IVF*** particiona $\mathbb{R}^d$ em $K$ células de Voronoi (`nlist`) e busca apenas as `nprobe` células mais próximas. ***PQ*** divide cada vetor em $m$ subvetores e codifica cada pedaço como um ID de centroide de 1 byte. ***ADC* (*Asymmetric Distance Computation*)** pré-computa uma pequena tabela de distância consulta-para-centroide para que a pontuação de candidatos leve $m$ consultas em tabela.
* **Anisotropia (Fenômeno do Cone Estreito):** Uma propriedade dos *embeddings* de *transformers* em que sentenças não relacionadas no mesmo domínio já compartilham $0,55\text{–}0,75$ de similaridade de cosseno, forçando *caches* semânticos a operar em limiares estritos de $0,98+$.
* ***Guardrails* Lexicais, Literais e de Polaridade:** Verificações determinísticas pós-busca garantindo que números, datas, identificadores de código e palavras de negação (`not`, `never`, `disable` vs. `enable`) correspondam antes de servir um acerto do *cache*.
* ***SSE* (*Server-Sent Events*):** Um formato de *streaming* HTTP (`data: {...}\n\n` + `data: [DONE]\n\n`) que acertos do *cache* precisam reproduzir quando um cliente solicita `stream=true`.
* ***TTL* e Versionamento de *Snapshot* de *Corpus*:** ***TTL* (*Time-to-Live*)** limita por quanto tempo entradas em *cache* permanecem válidas. **Versionamento de *snapshot* de *corpus*** (`corpus_version` / `doc_id:etag`) invalida respostas *RAG* obsoletas em $O(1)$ quando documentos-fonte são atualizados.
* **Anáfora / Correferência e Reescrita Contextual de Consulta:** **Anáfora** refere-se a pronomes ou referências (`"Por que ele travou?"`) que dependem de turnos anteriores da conversa e precisam ser resolvidos (ou ignorados) antes do *semantic caching*.

---

## 1. Motivação: O *Token* Mais Rápido e Barato é Aquele Nunca Gerado

*Caches* web tradicionais indexam por igualdade exata de bytes (`SHA-256(URL + query_params)`). Para cargas de trabalho de *LLMs* em linguagem natural, o *caching* exato de bytes atinge rotineiramente taxas de acerto $<5\%$ porque usuários expressam intenções idênticas com pequena deriva lexical:
* `"Como eu redefino meu contexto kubeconfig do Kubernetes?"`
* `"como redefinir contexto kubeconfig no k8s?"`

O ***Semantic Caching*** substitui a igualdade exata de *strings* por similaridade vetorial densa sobre *embeddings* de *prompts*, reduzindo a latência ponta a ponta de **$800\text{–}4.000\text{ ms}$** (*prefill* + *decode* na GPU) para **$3\text{–}10\text{ ms}$** (*embedding* em CPU/GPU + busca *ANN* em memória) e eliminando **$100\%$ do custo computacional de GPU** para acertos de *cache*.

Entretanto, o *semantic caching* ingênuo é uma fonte notória de *bugs* silenciosos em produção: retornar fatos *RAG* obsoletos, vazar *PII* entre *tenants* ou inverter respostas em negações de uma única palavra (`"não"`, `"sem"`, `"$100"` vs. `"$1000"`). Um *semantic cache* de produção exige, portanto, **inferência de *embedding* abaixo de 5 ms**, **indexação *ANN* amigável ao *cache***, **calibração estrita de limiares**, ***guardrails* determinísticos lexicais/de entidades** e **invalidação ciente de contexto**.

---

## 2. Modelos de *Embedding* de Baixa Latência Abaixo de 5 ms

Para que o *semantic cache* reduza o *TTFT*, o *pipeline* combinado de *embedding* + busca vetorial + *guardrail* precisa concluir bem abaixo de **$10\text{ ms}$** (idealmente **$3\text{–}7\text{ ms}$**), deixando ampla folga abaixo do *TTFT* típico de GPU ($100\text{–}500\text{ ms}$). Assim como `F.cosine_similarity` compara dois vetores de *embedding* no PyTorch, um índice *Approximate Nearest Neighbor* em memória compara o vetor do *prompt* recebido contra milhões de vetores em *cache* em tempo sub-milissegundo — desde que um *guardrail* determinístico verifique que negações ou números não inverteram o significado:

### 2.1 Arquitetura *Bi-Encoder* e Execução Quantizada

O *semantic caching* usa ***bi-encoders*** (gerando *embedding* do *prompt* $p$ independentemente em $\mathbb{R}^d$) em vez de *cross-encoders* (que exigem rodar *self-attention* completa sobre todo par $(p, c_i)$ no *cache* e são $O(N)$ por consulta).

* **Seleção de Modelo:** *Encoders transformer* compactos ($22\text{M–}110\text{M}$ parâmetros, $6\text{–}12$ camadas), como `all-MiniLM-L6-v2` (22M, $d=384$), `bge-small-en-v1.5` (33M, $d=384$) ou `nomic-embed-text-v1.5` com ***Matryoshka Representation Learning* (*MRL*)** — que concentra a informação semântica de maior variância nas dimensões iniciais para que *embeddings* possam ser truncados de $d=768 \to 256$ com queda mínima de *recall*, cortando RAM e latência de produto escalar por **$3\times$**.
* **Aceleração *ONNX Runtime* / *TensorRT*:**
  * **Quantização Estática (*INT8*):** Quantizar projeções lineares e *matmuls* de atenção para *INT8* em CPUs ***AVX-512 VNNI*** (ou *Tensor Cores FP16*/*INT8* via *TensorRT* em uma GPU *sidecar*) reduz o tráfego de pesos do modelo e entrega **$1,8\text{–}3,5\text{ ms}$** por *prompt* curto ($32\text{–}128$ *tokens*) em C++/Rust (`ort` / `onnxruntime`).
  * ***Sequence Unpadding* e *Dynamic Batching*:** Mesmo uma janela de *micro-batch* de $2\text{ ms}$ (`max_batch_size=16`) amortiza carregamentos de pesos entre requisições concorrentes do *gateway*.
* **Normalização L2 no Momento da Escrita/Consulta:**
  Pré-normalizar vetores para comprimento unitário ($\hat{u} = \frac{u}{\|u\|_2}$) reduz a Similaridade de Cosseno a um único produto interno *SIMD* (produto escalar):
  $$\cos(u, v) = \frac{\langle u, v \rangle}{\|u\|_2 \|v\|_2} = \langle \hat{u}, \hat{v} \rangle = \sum_{i=1}^{d} \hat{u}_i \hat{v}_i$$
  Em *AVX-512*, um produto escalar `float32` de 384 dimensões leva $384 / 16 = 24$ instruções *FMA* ($\sim 10\text{–}15\text{ ns}$).

---

## 3. Bancos Vetoriais em Memória e Internos de Índice

Uma vez que o vetor de consulta $\hat{q} \in \mathbb{R}^d$ é computado, o *gateway* pesquisa $N$ entradas em *cache* ($N = 10^5\text{–}10^8$).

### 3.1 *HNSW* (*Hierarchical Navigable Small World Graphs*)

***HNSW*** é a estrutura dominante de *Approximate Nearest Neighbor* (*ANN*) em memória para *semantic caches* de baixa latência. Ele constrói um grafo de proximidade multicamada análogo a uma *skip list* probabilística:
* **Hierarquia de Camadas:** A Camada $L_{\max}$ é extremamente esparsa (arestas de "rodovia" de longo alcance); a Camada $0$ contém todo vetor em *cache* com arestas locais densas.
* **Mecânica de Busca ($O(\log N)$):** A consulta entra pelo ponto de entrada da camada superior, salta gulosamente para vizinhos mais próximos de $\hat{q}$ até atingir um mínimo local, desce para a Camada $l-1$ usando aquele nó como novo ponto de entrada e, na Camada $0$, executa uma busca em feixe (*beam search* *best-first*) mantendo uma fila de prioridade dinâmica de candidatos de tamanho `efSearch`.
* **Parâmetros-Chave de Ajuste:**
  * `M` ($16\text{–}48$): Máximo de ligações bidirecionais por nó nas camadas superiores ($2M$ na Camada $0$). `M` maior melhora o *recall* em dados de alta dimensão a custo linear de RAM.
  * `efConstruction` ($100\text{–}400$): Largura de feixe durante inserção no índice (maior = melhor conectividade do grafo, escritas mais lentas).
  * `efSearch` ($32\text{–}128$): Largura de feixe em tempo de consulta — troca diretamente latência ($0,3\text{–}2\text{ ms}$) por *recall*.
* **Pegada Exata de RAM:**
  $$\text{Bytes}_{\text{HNSW}} \approx N \times \Big( 4 \cdot d_{\text{fp32}} + 8 \cdot M_{\text{avg}} \Big) + \text{payload\_metadata}$$
  Para $N = 10^6$ vetores em $d=384$ (`float32`) e $M=16$ ($M_{\text{avg}} \approx 32$ ligações bidirecionais `uint32`/`uint64` incluindo a Camada 0):
  $$10^6 \times (1,536 + 256) \approx 1.79\text{ GB RAM}$$
  Usar **Quantização Escalar (*SQ8* / *INT8*)** reduz o armazenamento de vetores $4\times$ para $384\text{ bytes/vec}$ com perda de *recall* $<0,5\%$ em limiares altos de similaridade.
* **Armadilha de *Filtered HNSW*:** Se um filtro de *tenant* corresponde a apenas $0,5\%$ dos nós (`tenant_id = "acme"`), uma **pós-filtragem** ingênua recupera os *top-$k$* globais e descarta $99,5\%$ (retornando zero resultados!), enquanto uma **pré-filtragem** ingênua quebra a conectividade do grafo *HNSW* porque nós pulados atuam como becos sem saída. *Engines* modernas (Qdrant, Redis, Milvus) resolvem isso usando ***filterable HNSW*** (travessia dinâmica sobre subgrafos correspondentes / *ACORN* / *fallback* para varredura *SIMD* por força bruta quando seletividade $< 1\%$).

### 3.2 *IVF-PQ* (*Inverted File with Product Quantization*)

Quando o tamanho do *cache* escala para $10^7\text{–}10^9$ entradas e a RAM se torna proibitiva para *HNSW* não comprimido:
1. ***IVF* (Quantizador Grosseiro):** Particiona $\mathbb{R}^d$ em $K$ células de Voronoi via *$k$-means* (`nlist`, ex.: $4.096\text{–}65.536$ centroides). Em tempo de consulta, sonda apenas as `nprobe` células mais próximas ($8\text{–}64$).
2. ***PQ* (Compressão Fina):** Divide cada vetor $d$-dimensional em $m$ subvetores contíguos de dimensão $d/m$ (ex.: $d=384, m=48 \implies$ blocos de 8 dimensões). Quantiza cada subvetor para o mais próximo de $256$ subcentroides, armazenando um único **código de 1 byte** ($48\text{ bytes/vetor}$ em vez de $1.536\text{ bytes}$ — **compressão de $32\times$**!).
3. ***Asymmetric Distance Computation* (*ADC*):** Pré-computa uma minúscula tabela de distância $[m \times 256]$ entre os subvetores da consulta e todos os centroides uma vez por consulta, reduzindo a pontuação de candidatos a $m$ consultas em tabela e adições.
* ***Trade-Off* para *Semantic Caching*:** *PQ* introduz ruído de quantização ($\pm 0,02\text{–}0,04$ de erro de cosseno). Como o *semantic caching* exige **precisão de cosseno $\ge 0,98$**, o *IVF-PQ* deve sempre incluir uma **etapa de re-ranqueamento** (`refine` usando vetores exatos *INT8*/*FP16* da RAM/*SSD* para os *top-50* candidatos *PQ*) para evitar falsos positivos.

### 3.3 Comparação de Bancos Vetoriais de Produção

| *Engine* | Índice Principal / Arquitetura | Latência ($1\text{M}$ vetores) | Filtragem e *Multi-Tenancy* | Melhor Encaixe para *AI Gateway* |
| :--- | :--- | :--- | :--- | :--- |
| **Redis Stack (*RediSearch*)** | *HNSW* + *FLAT* em memória; *loop* de eventos *single-shard* ou em *cluster* | $0,5\text{–}2,5\text{ ms}$ | Pré-filtro híbrido / *HNSW*; *TTL* nativo do Redis (`EXPIRE`) por chave | *Cache* L2 de ultrabaixa latência co-alocado com o estado do *Rate Limiter* |
| **Qdrant** | *HNSW* nativo em Rust + `mmap` + Quantização *SQ8*/Binária | $1,0\text{–}4,0\text{ ms}$ | Subgrafos ***HNSW* cientes de *tenant*** customizados (zero vazamento entre *tenants*) | *Gateways SaaS multi-tenant* de alta escala com filtros ricos de metadados |
| **Milvus / Zilliz** | *Engine* C++ distribuída *Knowhere* (*HNSW*, *IVF-PQ*, *DiskANN*) | $2,0\text{–}8,0\text{ ms}$ | Chaves de partição + pré-filtragem *bitset*; armazenamento de objetos desacoplado | *Caches* corporativos massivos ($10^8+$ entradas) compartilhados entre regiões |

---

## 4. Calibração de Limiar de Similaridade de Cosseno e *Guardrails*

### 4.1 Por que `0.85` Falha e `0.98+` é Exigido

Um erro comum é definir o limiar do *cache* como `0.80` ou `0.85` (limiares padrão de recuperação *RAG*). Em ***RAG***, recuperar um trecho levemente adjacente em `0.82` é contexto útil; no ***Semantic Caching***, retornar uma resposta final em *cache* substitui diretamente o raciocínio do *LLM* — um único falso positivo entrega uma resposta completamente errada ao usuário.

Além disso, espaços de *embeddings* de *transformers* exibem **anisotropia** (o *fenômeno do cone estreito*): em vez de se espalharem uniformemente pela hiperesfera unitária, *embeddings* de sentenças arbitrárias em inglês dentro do mesmo domínio agrupam-se em um cone estreito e já compartilham uma similaridade de cosseno basal de **$0,55\text{–}0,75$**. Consequentemente, perturbações adversariais ou factuais sutis ficam perigosamente altas na escala de cosseno:

| Consulta A | Consulta B (Perturbada) | Cosseno Típico (`bge-small` / `MiniLM`) | Seguro Servir do *Cache*? |
| :--- | :--- | :---: | :---: |
| `"How do I enable TLS 1.3 in Nginx?"` | `"Configure TLS 1.3 on Nginx"` | **`0.978`** | Sim (Verdadeiro Positivo) |
| `"How do I delete my billing account?"` | `"How do I NOT delete my billing account?"` | **`0.956`** | **NÃO (Inversão por Negação)** |
| `"What is the API rate limit on Pro tier?"` | `"What is the API rate limit on Enterprise tier?"` | **`0.964`** | **NÃO (Troca de Entidade)** |
| `"Convert 100 USD to EUR"` | `"Convert 1000 USD to EUR"` | **`0.987`** | **NÃO (Troca de Literal Numérico)** |
| `"Explain Python GIL in 2 sentences"` | `"Explain Python GIL in 2000 words"` | **`0.961`** | **NÃO (Mudança de Restrição)** |

Observe as duas últimas linhas: mesmo uma similaridade de cosseno **`0.987` NÃO é suficiente sozinha** quando literais numéricos (`100` vs `1000`), unidades, datas, identificadores de código ou partículas de negação diferem!

### 4.2 Verificação Multi-Estágio e *Pipeline* Híbrido de *Guardrails*

Para alcançar taxas de falsos positivos próximas de zero ($<0,01\%$) enquanto maximiza o *recall* em paráfrases genuínas, *semantic caches* de produção impõem um ***pipeline* em camadas**:

```mermaid
flowchart TD
    Req["Requisição Recebida (Tenant + Params + Messages)"] --> MultiTurn{"1. Intenção Cacheável e Checagem Turn-0?"}
    MultiTurn -->|"Sensível ao Tempo / Saída de Tool / Anáfora Não Resolvida"| Miss["Ignorar Cache -> Rotear ao LLM"]
    MultiTurn -->|"Cacheável"| L1["2. Busca Exata L1 por Hash (SHA-256 Prompt Canônico + Modelo + Temp)"]
    L1 -->|"L1 Hit (<0.2 ms)"| Hit["Servir Resposta em Cache"]
    L1 -->|"L1 Miss"| Embed["3. Bi-Encoder ONNX INT8 (<4 ms) -> Vetor Unitário q"]
    Embed --> HNSW["4. Busca HNSW com Escopo de Tenant (top_k=5, filtro: tenant_id + doc_ver)"]
    HNSW --> Sim{"5. Similaridade de Cosseno >= 0.98?"}
    Sim -->|"< 0.98"| Miss
    Sim -->|">= 0.98"| Guard1["6a. Guardrail de Correspondência Exata Numérica / Data / Code-ID"]
    Guard1 -->|"Divergência (ex. 100 vs 1000)"| Miss
    Guard1 -->|"Todos os Literais Iguais"| Guard2["6b. Diff de Negação e Polaridade (not, no, never, disable vs enable)"]
    Guard2 -->|"Inversão de Polaridade Detectada"| Miss
    Guard2 -->|"Aprovado"| Guard3["6c. Sobreposição Entidade/Palavra-Chave ou Mini Checagem NLI"]
    Guard3 -->|"Contradição / Troca de Entidade"| Miss
    Guard3 -->|"Hit Verificado Seguro"| Hit
```

#### Regras Concretas de Implementação de *Guardrails*
1. ***Hash* Exato Canônico L1 (`<0.2 ms`):** Normalize espaços em branco, passe para minúsculas fora de aspas/código e compute `SHA-256(tenant_id | model_id | temperature_bucket | system_prompt_hash | doc_version | canonical_user_prompt)`. Trata retentativas automatizadas idênticas e *loops* de *polling* com zero computação de *embedding*.
2. **Invariância Numérica, Temporal e de Identificadores:** Extraia todos os números, moedas, versões (`v1.2`, `TLS 1.3`), *UUIDs*, *URLs* e identificadores entre crases tanto da consulta $Q$ quanto do candidato $C$ via *regex*. Exija `extract_literals(Q) == extract_literals(C)`. Se `100` $\ne$ `1000`, rejeite imediatamente o acerto do *cache* mesmo com cosseno `0.992`.
3. **Portão de Negação e Polaridade Modal:** Extraia pares de negação e antônimos (`not`, `n't`, `never`, `without`, `except`, `disable`, `enable`, `allow`, `deny`, `increase`, `decrease`). Qualquer presença assimétrica entre $Q$ e $C$ força um *cache miss*.
4. ***Cross-Encoder NLI* Limítrofe (Camada Opcional para `0.94–0.98`):** Para *prompts* caindo na zona cinzenta (`0.94 <= cos < 0.98`), um classificador *DeBERTa NLI* minúsculo (~$3\text{ ms}$ no par *top-1*) verifica acarretamento bidirecional ($Q \iff C$) em vez de mera relação tópica.

---

## 5. Linha do Tempo de Execução em *Cache Hit* vs. *Miss*

Um detalhe crítico de sistemas em um ***cache miss*** é manter a gravação de volta no *cache* **estritamente fora do caminho crítico de resposta** (escrita assíncrona em segundo plano) para que a indexação do *cache* nunca adicione latência ao *TTFT* ou à geração *E2E*. Inversamente, em um ***cache hit*** para um cliente em *streaming* (`stream=true`), o *gateway* deve reproduzir a resposta em *cache* como quadros válidos ***Server-Sent Events* (*SSE*)** (`data: {"choices": [{"delta": ...}]}\n\n` + `data: [DONE]\n\n`) para preservar a compatibilidade de protocolo de rede.

```mermaid
sequenceDiagram
    participant Client as "App Cliente"
    participant GW as "AI Gateway"
    participant Emb as "ONNX Embedder"
    participant Vec as "Qdrant / Redis HNSW"
    participant LLM as "Réplica de Inferência"

    Note over Client,Vec: "Cenário A: Semantic Cache Hit Verificado (<10 ms)"
    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>Emb: "Codificar consulta canônica (INT8 ONNX)"
    Emb-->>GW: "Vetor unitário 384-d (3.1 ms)"
    GW->>Vec: "Busca HNSW (tenant=acme, doc_ver=v42, top_k=3)"
    Vec-->>GW: "Candidato C (cosseno=0.986, 1.4 ms)"
    GW->>GW: "Rodar guardrails literal + negação (0.2 ms) -> PASSOU"
    GW-->>Client: "Reproduzir resposta em cache como chunks SSE (TTFT ~5 ms, $0 GPU)"

    Note over Client,LLM: "Cenário B: Semantic Cache Miss + Write-Back Assíncrono"
    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>Emb: "Codificar consulta (3.1 ms)"
    GW->>Vec: "Busca HNSW -> cosseno máx=0.961 (falha no guardrail: 2024 vs 2025)"
    GW->>LLM: "Encaminhar prompt para Inference Engine"
    LLM-->>GW: "Transmitir tokens SSE (TTFT 240 ms, E2E 1.8 s)"
    GW-->>Client: "Encaminhar tokens SSE ao vivo"
    GW-)Vec: "Upsert assíncrono em segundo plano (vetor + texto canônico + TTL + doc_ver)"
```

---

## 6. *TTL*, Invalidação Baseada em Contexto e Isolamento de *Namespace*

### 6.1 *TTL* e Filtragem de Cacheabilidade Temporal
Nem todos os *prompts* devem ir para o *cache*, e entradas em *cache* não vivem para sempre:
* **Rejeição de Intenção Volátil:** Consultas que referenciam estado mutável do mundo (`"hoje"`, `"mais recente"`, `"preço atual"`, `"status do pod X"`) ou requisições com `temperature > 0.3` / `cache_control: no-store` explícito devem contornar o *caching* inteiramente.
* ***TTLs* em Camadas:** Consultas de conhecimento estático/documentação recebem *TTLs* longos ($24\text{ h–}7\text{ d}$), enquanto resumos operacionais recebem *TTLs* curtos ($5\text{–}60\text{ min}$). Note que o Redis expira chaves *HNSW* nativamente via `EXPIRE`, enquanto BDs vetoriais autônomos exigem *jobs* periódicos de varredura ou um filtro de *payload* inteiro `expires_at` (`expires_at > now_ts`) durante a travessia *HNSW*.

### 6.2 Invalidação por Versão de Documento em *RAG*
Em *Retrieval-Augmented Generation* (*RAG*), uma resposta em *cache* depende não apenas da pergunta $Q$ do usuário, mas do estado exato do conhecimento recuperado $\mathcal{D}_t$:
* **Versionamento de *Snapshot* do *Corpus*:** Inclua `corpus_version` ou `index_generation_id` no filtro de metadados vetoriais (`filter: corpus_version == current_v`). Atualizar uma única política de RH ou especificação de API incrementa `corpus_version` (ou *tags* `doc_id:etag` por documento), **invalidando instantaneamente respostas obsoletas em $O(1)$** sem varrer ou deletar milhões de vetores sincronamente!
* **Marcação Granular de Documentos:** Armazene `source_doc_hashes: ["doc_12:a9f1", "doc_88:3c02"]` nas respostas *RAG* em *cache*. Quando `doc_12` for reindexado, invalide apenas as entradas de *cache* referenciando `doc_12` por meio de um índice secundário reverso (`doc_id -> set[cache_key]`).

### 6.3 Isolamento de *Namespace* por *Tenant* e *User-ID* (Fronteira de Segurança)
**Envenenamento de *semantic cache* entre *tenants* é um vetor grave de vazamento de dados.** Se o *Tenant* A pergunta `"Resuma nossos riscos de receita do Q3"` (o que injeta o contexto *RAG* ou *system prompt* proprietário do *Tenant* A) e o *cache* casa com o *Tenant* B perguntando `"Resuma nossos riscos de receita do Q3"`, o *Tenant* B recebe os dados financeiros confidenciais do *Tenant* A!
* **Chave de Particionamento Obrigatória:** Toda busca vetorial e *hash* exato L1 **precisa** ser estritamente escopada por `(tenant_id, user_role_acl, system_prompt_hash, model_id)`.
* **Isolamento Físico vs. Lógico:** No Qdrant/Milvus, use particionamento nativo de *shard*/*payload* por `tenant_id`; no Redis, prefixe chaves e indexe *namespaces* por *tenant* (ou pré-filtro obrigatório de `TAG` `@tenant_id:{acme}`). Nunca permita *fallback* para um índice global não particionado a menos que o *prompt* seja explicitamente marcado como `public_knowledge=true` com zero contexto específico de *tenant*.

---

## 7. Armadilhas em Conversas *Multi-Turn*

Fazer *cache* de *prompts* de *FAQ* de turno único (*single-turn*) é direto; fazer *cache* de conversas *multi-turn* falha catastroficamente se implementado de forma ingênua:

1. **A Armadilha de Anáfora / Correferência:**
   O Turno 2 de uma conversa frequentemente depende do contexto: `"Por que ele travou?"`, `"Reescreva isso em Rust"` ou `"Resuma o terceiro ponto"`. Gerar *embedding* apenas da última mensagem do usuário mapeia `"Por que ele travou?"` para a explicação de uma conversa arbitrária não relacionada!
   * **Regra 1 (*Fast Path* de *Turn-0*):** Apenas gere *embedding* da mensagem isolada do usuário quando `len(messages) == 1` (excluindo o *system prompt* estático).
2. **Diluição de Histórico e Colapso Exponencial da Taxa de Acerto:**
   Se você concatenar todos os turnos anteriores `[u1, a1, u2, a2, u3]` em uma única *string* para *embedding*, dois problemas ocorrem:
   * *Embeddings* truncam em 512 *tokens*, descartando silenciosamente `u3` (a pergunta real!) ao final de um histórico longo.
   * Pequenas variações em `a1` ou `a2` causam divergência combinatória, derrubando as taxas de acerto em direção a $0\%$.
3. **Padrões de Mitigação em Produção para *Caching Multi-Turn*:**
   * **Reescrita Contextual de Consulta (Descontextualização):** Para *bots* de suporte de alto valor, use um modelo pequeno rápido ou heurística para resolver pronomes (`"Por que ele travou?"` $\to$ `"Por que o PostgreSQL WAL writer travou?"`) antes da busca no *cache* — embora isso adicione $30\text{–}80\text{ ms}$, valendo a pena principalmente quando o alvo a jusante é um modelo caro 405B/de raciocínio.
   * ***Hashing* de Prefixo Exato + Janela de Turno:** Para *loops* determinísticos automatizados de agentes multi-passo (ex.: fluxos de triagem de *CI* seguindo transições idênticas de estado de saída de ferramentas), faça *hash* do prefixo de estado canônico + turno atual (`SHA-256(system + tool_history)`) como filtro de partição de metadados, e gere *embedding* apenas do turno `user` final.

---

[← Anterior: 01 — Roteamento Dinâmico e *Model Cascading*](./01-dynamic-routing-and-model-cascading.md) | [Visão Geral do Estágio 11](./README.md) | [Próximo: 03 — Roteamento *Session-Aware* e *Prefix-Aware* →](./03-session-aware-and-prefix-routing.md)
