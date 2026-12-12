# 05 — *Logit Masking* e *Jump-Forward Decoding*

[Anterior: 04 — *Constrained Decoding* e Saídas Estruturadas](./04-constrained-decoding-structured-outputs.md) | [Visão Geral do Estágio 4](./README.md)

---

Uma vez que o reconhecedor gramatical sabe quais *tokens* são válidos no passo atual, a GPU precisa impor essa regra sem travar em transferências CPU-GPU nem desperdiçar *forward passes* em sintaxe previsível. Este módulo explica como *bitmasks* são aplicados na memória da GPU, como a ordem de amostragem previne falhas fatais e como o *boilerplate* determinístico de esquema é pulado via *Jump-Forward Decoding*.

## Conceitos e Terminologia

Todos os conceitos de matemática, *kernel* de GPU e decodificação usados neste módulo são definidos abaixo em ordem de dependência:

* **Vocabulário ($V$, $|V|$), `LM Head` e *Logits* ($\mathbf{z}$):** O **vocabulário** é o conjunto completo de $|V|$ *tokens* que um modelo pode gerar (ex.: $128{,}256$ no Llama-3). A **`LM Head`** é a camada linear final que produz pontuações brutas e não normalizadas chamadas ***logits*** ($\mathbf{z} \in \mathbb{R}^{|V|}$).
* ***Grammar Engine*, Estado do *Parser* ($q$) e *Validity Mask* ($\mathbf{m}$):** O reconhecedor gramatical (*DFA*/*PDA* do Módulo 04) acompanha o estado sintático atual $q$ e gera uma **máscara de validade** binária $\mathbf{m} \in \{0, 1\}^{|V|}$ (`1` = permitido, `0` = proibido).
* ***Temperature* ($T$), *Softmax*, *Greedy* `argmax` e *Multinomial Sampling* (`torch.multinomial`):** ***Softmax*** converte *logits* em probabilidades que somam $1.0$. ***Temperature* ($T > 0$)** escala os *logits* antes do *Softmax* para controlar a aleatoriedade. ***Greedy* `argmax`** escolhe o único *token* de maior probabilidade, enquanto o ***multinomial sampling*** sorteia um *token* aleatório ponderado por essas probabilidades.
* ***IEEE-754* `-INFINITY`, *FP16*/*BF16* e *Dead State* com `NaN`:** **`-INFINITY`** é o infinito negativo padrão *IEEE-754* ($\exp(-\infty) = 0$). ***FP16*/*BF16*** são pontos flutuantes de 16 bits (o mínimo finito do *FP16* é $-65{,}504$). Se todos os *tokens* forem mascarados ($\sum m_j = 0$, um ***dead state***), o *Softmax* produz **`NaN`** (*Not a Number*), derrubando a amostragem na GPU.
* ***Bit-Packed* `uint32` *Bitmask* vs. Máscara Densa:** Um ***bitmask*** empacota 32 *flags* de validade de *tokens* (1 bit cada) em um único inteiro sem sinal de 32 bits (`uint32`), tornando-o $32\times$ menor que uma máscara densa `float32`.
* ***HBM*, *PCIe*, *Pinned Host Memory* (`cudaHostAlloc`), `cudaMemcpyAsync` e `cudaStreamSynchronize()`:** ***HBM*** é a memória da GPU; ***PCIe*** é o barramento CPU-GPU; ***pinned memory*** é RAM da CPU travada em página permitindo transferências ***H2D*** (*Host-to-Device*) não bloqueantes via **`cudaMemcpyAsync`**. **`cudaStreamSynchronize()`** força a CPU a parar até que a GPU termine, destruindo a sobreposição e inflando o ***ITL*** (*Inter-Token Latency*).
* ***CUDA Kernel*, *Grid*, *Block*, *Thread* e `__restrict__`:** Um ***CUDA kernel*** lança um ***grid*** de ***thread blocks***; cada ***thread*** processa uma palavra `uint32` (32 *tokens*) diretamente na *HBM* (`__restrict__` promete que os ponteiros não se sobrepõem).
* ***Sampling Pipeline* (Penalidades, *Top-$k$*, *Top-$p$* / *Nucleus*, Não Comutatividade):** **Penalidades de presença/frequência/repetição** reduzem o peso de *tokens* já gerados; ***Top-$k$*** mantém apenas os $k$ *tokens* mais prováveis; ***Top-$p$ (nucleus)*** mantém o menor prefixo de topo cujas probabilidades somam $\ge p$. Como essas etapas são **não comutativas** (a ordem importa), o mascaramento gramatical precisa rodar *antes* de *Top-$k$*/*Top-$p$*.
* **Entropia ($H = 0$) e *Jump-Forward Decoding* (*Singular-Transition Compression*):** **Entropia ($H$)** mede a incerteza; $H = 0$ significa que existe apenas uma próxima *string* válida (ex.: `", "currency": "`). ***Jump-Forward Decoding*** comprime cadeias de estados de *DFA*/*CFG* com **grau de saída = 1** (sem ramificação, sem `<EOS>` antecipado) em uma única *string* determinística $S_{\text{det}}$ emitida sem amostragem.
* ***KV Cache*, `RoPE`, `BlockManager` e *Mini-Prefill* (*GEMM*):** Mesmo ao pular a amostragem, *tokens* posteriores precisam prestar atenção a $S_{\text{det}}$ com posições **`RoPE`** (*Rotary Position Embedding*) precisas. Um ***mini-prefill*** aloca blocos *KV* no **`BlockManager`** e processa todos os $k$ *tokens* pulados em **1 *forward pass* *GEMM* paralelo** (1 leitura de pesos da *HBM*) em vez de $k$ passos sequenciais de *decode*.
* ***BPE Retokenization*, *Token Healing*, `logprobs` e *Ragged Attention* (`FlashInfer`/`FlashAttention varlen`):** Como o ***BPE*** (*Byte-Pair Encoding*) não é homomórfico ($\text{encode}(A) + \text{encode}(B) \neq \text{encode}(A+B)$), ***suffix retokenization* / *token healing*** refunde *tokens* através da fronteira do salto (fazendo *rollback* de 1–2 *tokens* *KV* se necessário) para evitar divisões fora da distribuição. **`logprobs`** são as probabilidades logarítmicas por *token*, e ***ragged attention*** mistura um *mini-prefill* de $k$ *tokens* com *decodes* de 1 *token* no mesmo *continuous batch*.

---

## 1. Matemática do *Logit Masking* Pré-*Softmax*

Assim que o *grammar engine* determina a máscara binária de validade $\mathbf{m} \in \{0, 1\}^{|V|}$ para o estado atual $q$ do *parser*, o amostrador impõe a restrição diretamente sobre o vetor bruto e não normalizado de *logits* $\mathbf{z} \in \mathbb{R}^{|V|}$ produzido pela `LM Head`:

$$\tilde{z}_i = \begin{cases} z_i & \text{se } m_i = 1 \\ -\infty & \text{se } m_i = 0 \end{cases}$$

Passando $\tilde{\mathbf{z}}$ pelo *Softmax* escalado por temperatura ($T > 0$):

$$p_i = \frac{\exp(\tilde{z}_i / T)}{\sum_{j=1}^{|V|} \exp(\tilde{z}_j / T)} = \frac{m_i \cdot \exp(z_i / T)}{\sum_{j : m_j = 1} \exp(z_j / T)}$$

Como $\exp(-\infty) = 0$, todo *token* inválido recebe **probabilidade exata $0$** e nunca pode ser sorteado por *multinomial sampling* ou *greedy* `argmax`. Crucialmente, para quaisquer dois *tokens* *válidos* $a, b$ ($m_a = m_b = 1$), sua razão de probabilidade relativa é preservada intacta:

$$\frac{p_a}{p_b} = \exp\left(\frac{z_a - z_b}{T}\right)$$

### Casos Extremos Numéricos e Riscos de Precisão
1. **Por que $-\infty$ em vez de `-1e4` ou `-1e9`?**
   * Usar `-1e4` em *FP16*/*BF16* deixa $\exp(-10000) = 0$ *a menos que* os *logits* válidos sejam incomumente negativos ou a temperatura $T$ seja muito alta (ex.: $T = 10 \implies -1000$). Pior ainda: em *FP16*, o menor número finito negativo é $-65{,}504$, portanto `-1e9` sofre *overflow* para `-inf` de qualquer jeito (ou gera avisos de *overflow* em alguns *kernels*). Atribua sempre o `-INFINITY` exato do padrão *IEEE-754* (`-math.inf` / `-INFINITY` em CUDA).
2. ***Dead State* Totalmente Mascarado (Falha `NaN`):**
   * Se $\sum_{j} m_j = 0$ (todos os *tokens* mascarados para $-\infty$, causado por uma *regex* malformada, um estado de aceitação inalcançável ou ao atingir `max_tokens` no meio de uma regra), o *Softmax* numericamente estável (`logits - logits.max()`) computa $\max_j \tilde{z}_j = -\infty$, depois $\exp(-\infty - (-\infty)) = \exp(\text{NaN}) = \text{NaN}$, derrubando `torch.multinomial` com um *device-side assert* no CUDA! Amostradores de produção verificam explicitamente `assert bitmask.any()` ou recorrem a forçar `<EOS>` caso um *dead state* seja detectado.

---

## 2. Representação do *Bitmask* e *Overhead* de Aplicação (*Kernel* CPU vs. GPU)

Aplicar uma máscara de vocabulário em um *continuous batch* de tamanho $B$ com $|V| = 128{,}256$ (Llama-3) ou $|V| = 151{,}936$ (Qwen-2.5) introduz consumo não trivial de memória e largura de banda *PCIe* se implementado de maneira ingênua.

### 2.1 Máscaras Densas *Float*/*Bool* vs. *Bitmasks* `uint32` Empacotados em Bits

| Representação (`B = 64, |V| = 128,256`) | Bytes por Sequência | Carga Total do *Batch* por Passo | Tempo de Transferência *PCIe Gen4* (25 GB/s) |
| :--- | :--- | :--- | :--- | :--- |
| Máscara aditiva densa `float32` (`0.0` / `-inf`) | $513.0\text{ KB}$ | $32.83\text{ MB}$ | $\sim 1.31\text{ ms}$ + alocação enorme na CPU |
| Máscara densa `bool` (`1 byte/token`) | $128.3\text{ KB}$ | $8.21\text{ MB}$ | $\sim 0.33\text{ ms}$ |
| ***Bitmask* `int32`/`uint32` empacotado em bits** (`1 bit/token`) | **$16.03\text{ KB}$** | **$1.03\text{ MB}$** | **$\sim 41\,\mu\text{s}$** ($32\times$ menor!) |

### 2.2 Antipadrão de Mascaramento na CPU vs. *Kernel* de *Bitmask* na GPU

**A Armadilha do Mascaramento na CPU:**
Se um *engine* copia *logits* da GPU $\to$ CPU (ex.: `logits.cpu()` no PyTorch), mascara-os em Python/NumPy e os copia de volta CPU $\to$ GPU, ele força uma parada imediata **`cudaStreamSynchronize()`** — paralisando a CPU até que todo *kernel* enfileirado na GPU termine — transfere $B \times |V| \times 4\text{ bytes}$ (~$33\text{ MB}$ com $B=64$) duas vezes pelo *PCIe* e bloqueia toda sobreposição assíncrona CPU-GPU, frequentemente adicionando $3\text{–}10\text{ ms}$ por passo de *decode* (dobrando o *ITL*!).

**A Solução de Produção — *Kernel* Fusionado de *Bitmask* na GPU (*XGrammar* / *FlashInfer* / vLLM):**
1. Em vez de armazenar 1 `bool` (1 byte) ou 1 `float32` (4 bytes) por *token*, o *grammar engine* na CPU empacota 32 *flags* booleanas nos 32 bits de um único inteiro `uint32` — encolhendo uma máscara de 128.256 *tokens* de $513\text{ KB}$ (`float32`) para **$16.03\text{ KB}$**. Ele escreve esse *array* compacto `[batch_size, ceil(|V| / 32)]` em ***pinned host memory*** (`cudaHostAlloc`) e então emite uma única chamada não bloqueante `cudaMemcpyAsync` H2D (~$1\text{ MB}$ para $B=64$).
2. Um *kernel* CUDA leve é lançado com `grid = (batch_size, ceil(|V| / (32 * BLOCK_THREADS)))`, onde cada *thread* CUDA desempacota 1 bit (ou 1 palavra `uint32` = 32 *tokens* por *thread*) diretamente na *HBM*:

```cpp
// Kernel Fusionado de Aplicação de Bitmask na GPU (1 thread processa 32 logits do vocab via 1 palavra uint32)
__global__ void apply_token_bitmask_kernel(
    float* __restrict__ logits,          // [batch_size, vocab_size]
    const uint32_t* __restrict__ bitmask, // [batch_size, ceil_div(vocab_size, 32)]
    const int vocab_size,
    const int bitmask_stride)
{
    const int seq_idx = blockIdx.x;
    const int word_idx = blockIdx.y * blockDim.x + threadIdx.x;
    const int base_token = word_idx * 32;
    if (base_token >= vocab_size) return;

    const uint32_t mask_word = bitmask[seq_idx * bitmask_stride + word_idx];
    // Caminho rápido: se todos os 32 tokens são válidos (0xFFFFFFFF), pula escritas na HBM completamente!
    if (mask_word == 0xFFFFFFFFu) return;

    float* row_logits = logits + seq_idx * vocab_size;
    #pragma unroll
    for (int b = 0; b < 32; ++b) {
        const int tok = base_token + b;
        if (tok < vocab_size && !((mask_word >> b) & 1u)) {
            row_logits[tok] = -INFINITY;
        }
    }
}
```

Em uma H100 ($3.35\text{ TB/s}$ *HBM3*), ler/escrever *logits* `float32` `[64, 128256]` ($32.8\text{ MB}$) leva:

$$T_{\text{mask\_kernel}} \approx \frac{32.8\text{ MB}}{3.35\text{ TB/s}} \approx 9.8\,\mu\text{s}$$

Com $0\text{ ms}$ de penalidade de sincronização GPU-CPU! (E `if (mask_word == 0xFFFFFFFFu) return;` pula completamente a escrita para sequências sem restrições no mesmo *batch* misto.)

---

## 3. Interação com Parâmetros de Amostragem (*Temperature*, *Top-$k$*, *Top-$p$*, Penalidades)

A **ordem das operações** dentro do *pipeline* do `Sampler` é matematicamente não comutativa. Colocar o *bitmask* gramatical depois de *Top-$k$* ou *Top-$p$* causa degradação silenciosa de qualidade e falhas fatais.

### 3.1 Prova de Por que o *Grammar Masking* Precisa Preceder *Top-$k$* e *Top-$p$*

Suponha que a gramática esteja em um estado esperando uma chave de abertura JSON `{` (logo `m['{'] = 1` e todos os *tokens* conversacionais têm `m = 0`), e os *top-5 logits* não mascarados do modelo sejam:
`[("Sure": 12.1), ("Here": 11.8), ("\n": 10.4), ("```": 9.9), ("The": 9.1), ..., ("{": 4.2)]`.

* **Ordem Incorreta (`Top-k=5` $\to$ `Grammar Mask`):**
  1. `Top-k=5` mantém apenas `{"Sure", "Here", "\n", "```", "The"}` e define `"{": 4.2` como $-\infty$.
  2. `Grammar Mask` então define todos os 5 *tokens* restantes como $-\infty$.
  3. **Resultado:** Todo *token* em $V$ agora é $-\infty$ $\implies$ **falha `NaN`!**
* **Ordem Incorreta (`Top-p=0.9` $\to$ `Grammar Mask`):**
  1. Probabilidades não mascaradas dão a `"{": 4.2` uma probabilidade de $0.0003$, fora do núcleo de probabilidade cumulativa $0.90$.
  2. `Top-p` poda `"{"` para $-\infty$.
  3. `Grammar Mask` poda todo o resto $\implies$ **falha `NaN`!**

### 3.2 Ordem Canônica Correta do *Pipeline* de Amostragem

1. **Penalidades de Presença / Frequência / Repetição:** Aplicadas primeiro aos *logits* brutos $z_i$ (para que *tokens* válidos repetidos sejam penalizados proporcionalmente antes das restrições rígidas).
2. ***Bitmasking* Gramatical / *FSM*:** Define $\tilde{z}_i = -\infty$ para todo $m_i = 0$.
3. **Escalonamento por *Temperature*:** $\tilde{z}_i \leftarrow \tilde{z}_i / T$ para $T > 0$ (invariante sobre $-\infty$, já que $-\infty / T = -\infty$). Se $T = 0$, toma imediatamente `argmax` sobre $\tilde{\mathbf{z}}$ e encerra.
4. ***Softmax*:** Calcula a distribuição de probabilidade válida normalizada $\mathbf{p}$ estritamente sobre $m_i = 1$.
5. **Filtragem *Top-$k$*:** Retém apenas os $k$ *tokens* **válidos** de maior probabilidade (automaticamente limitado por $\min(k, |V_{\text{valid}}|)$, logo se apenas 2 *tokens* válidos existirem, ambos sobrevivem).
6. **Filtragem *Top-$p$* (*Nucleus*):** Ordena os *tokens* válidos restantes de forma decrescente, mantém o menor prefixo cuja probabilidade cumulativa é $\ge p$ (sempre mantendo pelo menos o *token* válido top-1 para que o conjunto nunca fique vazio!) e renormaliza.
7. **Sorteio Multinomial:** Amostra $t^* \sim \mathbf{p}_{\text{filtered}}$.

---

## 4. *Jump-Forward Decoding* (Avanço Rápido Determinístico)

### 4.1 O *Overhead* de Gerar *Boilerplate* Previsível

Considere gerar um objeto JSON compatível com um esquema fixo:

```json
{"transaction_id": "tx_98412", "currency": "USD", "status": "approved"}
```

Observe atentamente o fluxo de caracteres/*tokens*:
* `{"transaction_id": "` $\to$ **100% determinístico** apenas pelo esquema (entropia $H = 0$!).
* `tx_98412` $\to$ conteúdo estocástico (o modelo precisa realmente computar).
* `", "currency": "` $\to$ **100% determinístico**!
* `USD` $\to$ escolha estocástica de *enum*.
* `", "status": "` $\to$ **100% determinístico**!
* `approved` $\to$ escolha estocástica de *enum*.
* `"}` $\to$ **100% determinístico**!

No *constrained decoding* padrão *token-by-token*, **cada único *token* estrutural** — `{"`, `transaction`, `_id`, `":`, ` "`, `",`, ` currency`, `":`, ` "`, ... — dispara um ***forward pass* de *decode* separado *memory-bandwidth-bound* na GPU**, lendo todos os $W$ gigabytes de pesos do modelo da *HBM* apenas para amostrar um *token* cuja probabilidade após o mascaramento é $p = 1.0$! Frequentemente **40% a 60%** de todos os passos de *decode* na geração estruturada de JSON têm entropia zero sob a gramática.

### 4.2 Mecanismo de Avanço Rápido por *FSM* Comprimida

O ***Jump-Forward Decoding*** (pioneiro no SGLang e Guidance) colapsa cadeias determinísticas dentro do *DFA*/*CFG* em saltos com zero amostragem:

1. **Compressão de Transição Singular (*Offline* / Em Tempo de Compilação):**
   No *DFA* em nível de *byte* $M = (Q, \Sigma, \delta, q_0, F)$, identifique qualquer cadeia maximal de estados $q_0 \xrightarrow{c_1} q_1 \xrightarrow{c_2} \dots \xrightarrow{c_k} q_k$ em que todo estado intermediário $q_0, \dots, q_{k-1}$ tem **grau de saída exatamente 1** (apenas um próximo *byte* válido, e nenhum de $q_0 \dots q_{k-1}$ é um estado de aceitação que permita `<EOS>` antecipado).
   Substitua toda a cadeia por uma única **aresta de salto comprimida**:
   $$q_0 \xrightarrow{S_{\text{det}} = c_1 c_2 \dots c_k} q_k$$
2. **Avanço Rápido em Tempo de Execução:**
   No instante em que o *parser* entra em $q_0$:
   * Ele emite $S_{\text{det}}$ diretamente no *buffer* de saída da requisição **sem rodar um passo de *decode* ou amostragem**!
   * O estado do *parser* salta imediatamente para $q_k$ (o próximo ponto de ramificação onde o modelo realmente tem $\ge 2$ escolhas válidas).
3. **Impacto de Aceleração:**
   Se uma resposta requer 40 *tokens* de carga útil (*payload*) e 35 *tokens* estruturais determinísticos ao longo de 5 campos:
   * *Constrained decoding* padrão: **75 *forward passes* na GPU** (lendo os pesos do modelo 75 vezes).
   * *Jump-forward decoding*: **~40 *forward passes* na GPU** ($\approx 1.88\times$ menos passos de *decode* e quase $2\times$ menor latência ponta a ponta para registros estruturados!).

---

## 5. Consistência do *KV Cache* e Riscos de Retokenização Durante Saltos

Pular *forward passes* para $S_{\text{det}}$ cria um requisito matemático crítico: **camadas de Atenção subsequentes ainda precisam dos vetores exatos de *Key* e *Value* para cada *token* pulado $t_1, \dots, t_k$ dentro do *KV Cache*!**

Se você omitir $S_{\text{det}}$ do *KV Cache*, o modelo perde a consciência posicional (as posições `RoPE` deslocam-se) e não consegue prestar atenção ao nome do campo `"currency": "` ao gerar `"USD"`.

### 5.1 Resolvendo a Consistência de *KV*: *Mini-Prefill* em *Batch* vs. *Decode* Sequencial

Em vez de pular completamente a computação do *Transformer* (o que omitiria os vetores *Key*/*Value* de `", "currency": "` do *KV Cache* e quebraria a atenção para *tokens* posteriores), o *Jump-Forward Decoding* transforma **$k$ passos sequenciais de *decode* *memory-bound*** em **1 passo paralelo de *mini-prefill***:

1. Tokenize $S_{\text{det}}$ em $k$ IDs de *tokens* $[t_1, t_2, \dots, t_k]$.
2. Aloque *slots* *KV* para todos os $k$ *tokens* de uma vez no `BlockManager`.
3. Escalone todos os $k$ *tokens* juntos na **próxima iteração única** (`num_scheduled_tokens = k`, junto com outras requisições de *decode*/*chunked-prefill* no *continuous batch*!).
4. A GPU lê os pesos do modelo da *HBM* **uma única vez** (computando *QKV*, *RoPE*, Atenção e *MLP* para todos os $k$ *tokens* pulados em paralelo via *GEMM*, preenchendo seus vetores *K*/*V* exatos no *pool* *KV* paginado e retornando *logits* apenas para o *token* final $t_k$ para amostrar $t_{k+1}$!).

$$\text{Custo de Decode: } k \times T_{\text{weight\_read}} \quad \Longrightarrow \quad \text{Mini-Prefill Jump-Forward: } 1 \times T_{\text{weight\_read}}$$

### 5.2 O Risco de Retokenização *BPE* ("*Token Healing*")

Há um caso extremo sutil ao saltar a *string* $S_{\text{det}}$ através de fronteiras de *tokens* *BPE*: **a codificação *BPE* não é homomórfica**:

$$\text{encode}(A) + \text{encode}(B) \neq \text{encode}(A + B)$$

**Exemplo Concreto de Falha:**
* Suponha que o modelo acabou de gerar `{"user` e saltou `": "`.
* Se você tokenizar ingenuamente `S_det = '": "'` isoladamente, o *BPE* produz `[token('":'), token(' "')]`.
* Espere — e se a fusão canônica *BPE* do modelo sobre a *string* completa `'{"user": "Alice'` fundir `'": "'` em um único *token* `token('": "')` ou fundir `' "' + 'Alice'` em `token(' "Alice')`?
* Alimentar `[token('":'), token(' "')]` coloca ***tokens* divididos *BPE* artificiais e fora da distribuição** no *KV Cache*, alterando levemente as ativações de atenção e prejudicando a qualidade da geração subsequente!

**Como *Engines* de Produção Corrigem Isso:**
1. ***Suffix Retokenization* (SGLang):** Anexe $S_{\text{det}}$ à *string* acumulada, reexecute o *tokenizer* *BPE* sobre a fronteira recente do sufixo (fazendo *rollback* de 1–2 *tokens* finais no *KV Cache* caso tenha ocorrido uma fusão entre fronteiras) e escalone esses *tokens* refundidos canônicos como o *chunk* de *mini-prefill*.
2. **Espera por Fusão / Fronteira Segura de Prefixo:** Salte apenas até uma fronteira de espaço/pontuação garantida de não se fundir ao próximo *token* desconhecido de carga útil, OU permita que o próprio modelo amostre o *token* de fronteira via máscaras de *Token Healing*.

### 5.3 Ressalva: `logprobs` e Sincronização de *Batch*
* Se o chamador solicitar `logprobs=True` para todo *token* de saída, um *mini-prefill* computa as *log-probabilities* exatas de todos os $k$ *tokens* pulados simultaneamente a partir do deslocamento causal de prefixo — zero informação é perdida!
* Em um *continuous batch* heterogêneo, misturar uma requisição saltando $k=8$ *tokens* com 63 requisições decodificando 1 *token* requer ***kernels* de *Chunked Prefill* / *ragged attention*** (`FlashInfer` / `FlashAttention varlen`) capazes de processar `q_len = 8` para a Req A e `q_len = 1` para as Reqs B..Z no mesmo *forward pass*.

---

## 6. Fluxo de Controle de *Logit Masking* e *Jump-Forward*

### 6.1 Fluxograma de Lógica de Decisão

```mermaid
flowchart TD
    StepStart["Entra no Passo t para Requisição i\nEstado Gramatical Atual q"] --> CheckJump{"O Estado q Possui\nCadeia Out-Degree == 1?"}

    CheckJump -->|"Sim (Trecho Determinístico S_det)"| Jump["Emite S_det Diretamente\nAvança Estado Gramatical q -> q_k"]
    Jump --> Retok["Retokenização BPE Canônica\n(Rollback na fronteira se fundiu)"]
    Retok --> MiniPrefill["Escalona k Tokens Pulados\ncomo Mini-Prefill de 1 Passo\n(Popula KV Cache em 1 Leitura de Pesos)"]
    MiniPrefill --> SampleNext

    CheckJump -->|"Não (>= 2 Ramos Válidos)"| FetchMask["Busca Bitmask uint32 de 16 KB[q]\n(XGrammar / Outlines / llguidance)"]
    FetchMask --> H2D["Cópia H2D Assíncrona para Buffer GPU Pinned"]
    H2D --> Forward["Executa Forward Pass na GPU\n-> Logits Brutos z[|V|]"]
    Forward --> Kernel["Kernel de Bitmask na GPU:\nDefine z_i Inválidos = -INF"]
    Kernel --> SampleNext["Temperature -> Softmax ->\nTop-k -> Top-p -> Amostra t*"]
    SampleNext --> Advance["Avança Estado do Parser q' = delta(q, t*)"]
```

### 6.2 Linha do Tempo: *Constrained Decoding* Padrão vs. *Jump-Forward*

```mermaid
sequenceDiagram
    autonumber
    participant Sched as Escalonador do Engine
    participant FSM as Grammar / Jump Engine
    participant GPU as Worker GPU

    Note over Sched,GPU: Constrained Decoding Padrão Token-por-Token (7 Passos para prefixo de chave JSON)
    loop 7 Passos Separados de Decode (Lê Pesos do Modelo 7 Vezes)
        FSM->>GPU: Passo s - Copia bitmask[q_s] de 16 KB
        GPU->>GPU: Lê W GB de pesos + Mascara logits + Amostra 1 token determinístico
        GPU-->>FSM: Retorna token determinístico (chave, aspa, nome, dois-pontos, aspa)
    end

    Note over Sched,GPU: Jump-Forward Decoding (1 Passo de Mini-Prefill para prefixo de chave JSON)
    Sched->>FSM: Consulta estado q0
    FSM-->>Sched: Cadeia singular detectada -> Salta S_det -> Avança para q_val
    Sched->>Sched: Tokeniza S_det -> [t1, t2, t3] (k=3 tokens)
    Sched->>GPU: Escalona 1 Mini-Prefill [t1, t2, t3] + bitmask[q_val]
    GPU->>GPU: Lê W GB de pesos UMA VEZ -> Popula KV Cache -> Mascara logits em q_val -> Amostra token de valor
    GPU-->>FSM: Retorna primeiro token de conteúdo (ex.: Alice)
```

---

## Navegação

* **Anterior:** [04 — *Constrained Decoding* e Saídas Estruturadas](./04-constrained-decoding-structured-outputs.md)
* [Visão Geral do Estágio 4](./README.md)
