# 05 — Avaliação Científica de Qualidade

[← 04 — Esparsidade e *Pruning*](./04-sparsity-and-pruning.md) · [Índice do Estágio 6](./README.md)

---

Um modelo de linguagem comprimido ainda pode escrever texto fluente em inglês enquanto falha silenciosamente em matemática, geração de código, *tool calling* ou recuperação em contexto longo. Avaliar a compressão cientificamente exige medir tanto deslocamentos sutis de probabilidade quanto a acurácia concreta em tarefas contra o *baseline* não comprimido.

## Conceitos e Terminologia

Todos os termos técnicos, métricas de avaliação, suítes de *benchmark* e mecanismos de modelo usados neste documento são definidos abaixo em ordem de dependência:

1. **Formatos de Modelo, Arquitetura e Mecanismos de Inferência:**
   * **`FP16`, `BF16`, `FP32`, `FP8`, `FP4`, `INT4`, `W4A16`, `W8A8` e `2:4`:** Formatos numéricos de precisão (16, 8, 4 e 32 bits), esquemas de largura em bits de peso/ativação (`W4A16`, `W8A8`) e esparsidade estruturada `2:4` (50% de zeros com padrão de hardware).
   * ***KV Cache*, Projeções `Q`/`K`/`V`, `RoPE` e *Attention Sink*:** O *KV Cache* armazena vetores passados de *Key* e *Value*; `Q`/`K`/`V` são projeções lineares de *Query*, *Key* e *Value*; `RoPE` (*Rotary Position Embeddings*) codifica posições de *tokens* via rotações vetoriais; *attention sinks* são *tokens* iniciais/âncora que atraem grande massa de atenção.
   * **`GPTQ`, `AWQ`, `SmoothQuant`, *Group Size*, $\alpha$ e Hessiana ($H$):** Algoritmos de calibração pós-treinamento, seus hiperparâmetros (*group size*, $\alpha$ de suavização) e estatísticas de calibração ($s_X, H$).
   * **`SFT`, `RLHF`, `DPO` e *Tokens* de *Chat Template* (`<|start_header_id|>`, `<|eot_id|>`):** Métodos de alinhamento pós-treinamento — *Supervised Fine-Tuning* (`SFT`), *Reinforcement Learning from Human Feedback* (`RLHF`) e *Direct Preference Optimization* (`DPO`) — que dependem de *tokens* especiais delimitadores de chat.
   * ***Grammar-Constrained Decoding* (`FSM` / `XGrammar`):** *Engines* de decodificação baseados em máquina de estados finitos (`FSM`) (como `XGrammar`) que mascaram *tokens* inválidos a cada passo para que as saídas correspondam estritamente a um esquema JSON ou de API.
   * ***Speculative Decoding*:** Uma técnica de aceleração em que um modelo *draft* pequeno propõe múltiplos *tokens* que um modelo *target* maior verifica em paralelo.
   * ***Pareto Benchmarking* (`TTFT`, `ITL`):** Mapear a fronteira de *trade-off* entre qualidade do modelo e velocidade de *serving* — especificamente *Time to First Token* (`TTFT`) e *Inter-Token Latency* (`ITL`).

2. **Probabilidade, Perda e Métricas Distribucionais:**
   * ***Logits*, `softmax`, `argmax`, `temperature`, `top_p` e *Beam Search*:** *Logits* são pontuações brutas não normalizadas sobre o vocabulário $V$; `softmax` transforma *logits* em probabilidades. `argmax` guloso (*greedy*) escolhe o *token* de topo, ao passo que amostragem com `temperature > 0` / `top_p` (*nucleus*) e *beam search* dependem da distribuição completa de probabilidades.
   * ***Negative Log-Likelihood* (`NLL`), `CrossEntropyLoss` (máscara `-100`) e *Perplexity* (`PPL`):** *NLL* é $-\log P(x_t \mid x_{<t})$; o `CrossEntropyLoss` do PyTorch faz a média da *NLL* ignorando rótulos mascarados definidos como `-100`. *Perplexity* (`PPL`) é $\exp(\text{média NLL})$ (menor é melhor).
   * **Protocolo de Janela Deslizante (`max_length` $L$, `stride` $S$, *Teacher Forcing*):** Avaliar texto longo em janelas sobrepostas de comprimento $L$ avançando por $S$, mascarando o contexto de prefixo para que cada *token* seja pontuado uma única vez. *Teacher forcing* alimenta prefixos reais (*ground-truth*) $x_{<t}$ em vez de *tokens* gerados.
   * **`WikiText-2`, `C4`, `PG-19` e `The Stack`:** *Corpora* padrão de avaliação — prosa da Wikipédia (`WikiText-2`), texto da web (`C4`), livros longos (`PG-19`) e código-fonte (`The Stack`).
   * **Divergência *KL* ($D_{\text{KL}}$), `nats`, *P99* $D_{\text{KL}}$ e *Top-1 Flip Rate*:** A divergência de Kullback–Leibler ($D_{\text{KL}}$) mede o quanto uma distribuição de probabilidade quantizada $Q$ diverge do *baseline* `FP16` $P$ (em `nats` para logaritmos naturais). `P99` é o pico no 99º percentil ao longo dos *tokens*; *Top-1 Flip Rate* é com que frequência $\arg\max P \neq \arg\max Q$.
   * ***Total Variation Distance* (`TVD`) e Desigualdade de Pinsker:** $\text{TVD}(P, Q) = \frac{1}{2}\sum_v |P(v)-Q(v)|$ governa a aceitação no *speculative decoding* e é limitada por $\sqrt{\frac{1}{2} D_{\text{KL}}(P \| Q)}$ via desigualdade de Pinsker.

3. ***Benchmarks* *Downstream* e de Contexto Longo:**
   * **`lm-evaluation-harness` e `evalplus`:** Suítes padrão de código aberto para avaliação de LLMs.
   * **`MMLU` (*5-shot*):** *Massive Multitask Language Understanding* — questões de múltipla escolha em 57 disciplinas pontuadas por *log-likelihood* sobre `{A, B, C, D}` dados 5 exemplos ("*5-shot*").
   * **`GSM8K` (*CoT*):** *Grade School Math 8K* — problemas matemáticos multi-etapas pontuados via raciocínio generativo *Chain-of-Thought* (`CoT`) e correspondência numérica exata.
   * **`HumanEval` / `MBPP` (`pass@1`):** *Benchmarks* de programação em Python pontuados executando funções geradas contra testes unitários (`pass@1` = resolvido na primeira tentativa).
   * **`IFEval`:** *Instruction-Following Evaluation* — verifica regras de formatação verificáveis (limites de palavras, JSON válido, caracteres proibidos).
   * ***Needle-in-a-Haystack* (`NIAH`) e `RULER`:** Testes de recuperação em contexto longo que escondem fatos-alvo ("agulhas") dentro de 32K–128K *tokens* de texto distrator ("palheiro").

---

## 1. Por que a Avaliação da Compressão Precisa Ser Científica, Não Anedótica

Conversar com um modelo quantizado por três *prompts* ("Escreva um haicai sobre GPUs") **não** é validação de qualidade. Artefatos de compressão são insidiosos: um *checkpoint* `INT4` ou `FP8` quebrado pode escrever prosa fluente em inglês enquanto falha silenciosamente em matemática multi-etapas, emite argumentos malformados de *tool-call*, ignora restrições negativas ou perde a recuperação de agulha além de 16K *tokens*.

A engenharia de inferência rigorosa trata a quantização como um experimento científico controlado comparando um **Tratamento Quantizado ($Q$)** contra a **Referência Não Quantizada ($P_{\text{fp16/bf16}}$)** em quatro camadas ortogonais de sinal:
1. **Densidade intrínseca de modelagem de linguagem:** ***Perplexity* (*PPL*)** em janela deslizante no *WikiText-2* / *C4*.
2. **Fidelidade distribucional:** **Divergência *KL*** ($D_{\text{KL}}$) sobre todo o vocabulário nas distribuições de *logits* de saída.
3. **Suítes de capacidade *downstream* (`lm-evaluation-harness`):** Conhecimento (`MMLU`), raciocínio aritmético (`GSM8K`), programação com sintaxe estrita (`HumanEval`) e aderência a restrições (`IFEval`).
4. **Testes de estresse de contexto longo e agênticos:** *Needle-in-a-Haystack* (`NIAH`), `RULER` e acurácia de *tool-calling* estruturado.

---

## 2. *Perplexity* (*PPL*): Matemática Exata e Protocolo de Janela Deslizante

### 2.1 Definição

Dada uma sequência tokenizada $X = (x_1, x_2, \dots, x_N)$ de comprimento $N$, um modelo de linguagem autorregressivo fatora a probabilidade da sequência como $\prod_{t=1}^N P_\theta(x_t \mid x_{<t})$. ***Perplexity*** é a exponenciação da *negative log-likelihood* média (*cross-entropy*) por *token*:

$$\text{PPL}(X) = \exp\!\left( -\frac{1}{N} \sum_{t=1}^{N} \log P_\theta(x_t \mid x_{<t}) \right)$$

Intuitivamente, $\text{PPL} = 5.60$ significa que o modelo está, em média, tão incerto quanto se estivesse escolhendo uniformemente entre $5.60$ próximos *tokens* igualmente prováveis. Menor é melhor.

### 2.2 Por que *Chunks* Sem Sobreposição Corrompem a *Perplexity* (E Como Janelas Deslizantes Corrigem Isso)

*Corpora* padrão como o ***split* de teste do *WikiText-2*** (~280K–340K *tokens* concatenados) ou **fatias de validação do *C4*** são muito mais longos que a janela de avaliação $L$ de um modelo (ex.: $L = 2048$ ou $4096$). Dois *bugs* de avaliação invalidam comparações:

* ***Bug* 1 — *Chunks* sem sobreposição (`stride = L`):** Cortar o texto em blocos disjuntos $[0, L), [L, 2L), \dots$ força os primeiros *tokens* de cada *chunk* (`t = 0, 1, 2, ...` dentro do *chunk*) a serem previstos com quase zero contexto precedente! Isso infla artificialmente a *perplexity* e introduz ruído arbitrário de fronteira.
* ***Bug* 2 — Janelas deslizantes sobrepostas não mascaradas:** Se você avançar uma janela de comprimento $L$ por `stride` $S < L$ (ex.: $L = 2048, S = 512$) e fizer a média da perda sobre *todos* os $L$ *tokens* em cada janela, *tokens* interiores são pontuados até $L/S = 4\times$ enquanto *tokens* de borda são pontuados uma vez — violando a definição matemática de $\frac{1}{N}\sum_{t=1}^N$.

#### O Protocolo Exato de Janela Deslizante (`stride = S`, Mascaramento de Rótulos)

Para cada janela começando em `begin_loc`, alimente `input_ids[:, begin_loc : end_loc]` (até o comprimento $L$) em um único *forward pass* com *teacher forcing*, **mascare os *tokens* de contexto do prefixo (`target_ids[:, :-trg_len] = -100`)** para que `nn.CrossEntropyLoss(ignore_index=-100)` do PyTorch os exclua tanto do numerador quanto do denominador, e acumule a *negative log-likelihood* exata **apenas sobre os `trg_len` *tokens* finais recém-revelados** (garantindo que todo *token* no *corpus* seja pontuado uma única vez com pelo menos $L - S$ *tokens* de contexto precedente):

```python
import math, torch

def compute_sliding_window_ppl(model, encodings, max_length=2048, stride=512):
    input_ids = encodings.input_ids  # formato: [1, seq_len]
    seq_len = input_ids.size(1)
    nlls = []
    total_eval_tokens = 0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc  # número exato de tokens não vistos a pontuar
        window_ids = input_ids[:, begin_loc:end_loc].to(model.device)
        target_ids = window_ids.clone()
        target_ids[:, :-trg_len] = -100  # mascara prefixo de contexto da perda NLL

        with torch.no_grad():
            outputs = model(window_ids, labels=target_ids)
            # outputs.loss é a NLL média sobre tokens != -100; note que HF desloca logits em 1 internamente
            num_valid = (target_ids[:, 1:] != -100).sum().item()
            nlls.append(outputs.loss.float() * num_valid)
            total_eval_tokens += num_valid

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return math.exp(torch.stack(nlls).sum().item() / total_eval_tokens)
```

**Higiene Experimental Crítica:**
* Relate sempre `(dataset, split, max_length, stride, tokenizer)` juntos — comparar `WikiText-2 (L=2048, S=512)` contra `L=4096, S=4096` é comparar maçãs com laranjas!
* **Cuidado com vazamento de calibração (*calibration leakage*):** Se você calibrou *GPTQ*/*AWQ* em `WikiText-2 train` ou `C4`, avalie a *PPL* em *ambos* `WikiText-2 test` E um domínio retido não calibrado (ex.: `PG-19` ou código de `The Stack`) para detectar *overfitting* de calibração!

---

## 3. Divergência *KL* em Distribuições de *Logits* de Saída

Mesmo quando a *PPL* do *WikiText-2* desloca apenas `+0.04` (ex.: `5.62` $\to$ `5.66`) e o `argmax` *greedy* concorda em 97% dos *tokens*, a quantização ainda pode distorcer severamente a **distribuição de massa de probabilidade** sobre o vocabulário $V$ (ex.: $|V| = 128{,}256$ no Llama-3).

### 3.1 Formulação Exata

Em cada posição de *token* $t$, capture os *logits* completos pré-*softmax* $z^{(P)}_t, z^{(Q)}_t \in \mathbb{R}^{|V|}$ do *baseline* `FP16` e do modelo quantizado (usando prefixos de entrada idênticos $x_{<t}$ com *teacher forcing* em `FP16` para que erros não se acumulem entre passos durante a comparação distribucional):

$$P(v \mid x_{<t}) = \text{softmax}(z^{(P)}_t)_v, \qquad Q(v \mid x_{<t}) = \text{softmax}(z^{(Q)}_t)_v$$

A **Divergência de Kullback–Leibler (*KL*) direta** do *baseline* $P$ para o quantizado $Q$ mede a informação extra esperada (em `nats`) perdida ao aproximar $P$ com $Q$:

$$D_{\text{KL}}\!\left(P_{\text{fp16}} \,\|\, Q_{\text{quant}}\right) = \sum_{v \in V} P_{\text{fp16}}(v \mid x_{<t}) \log \frac{P_{\text{fp16}}(v \mid x_{<t})}{Q_{\text{quant}}(v \mid x_{<t})}$$

No PyTorch, isso é computado de forma numericamente estável em `FP32` via `F.kl_div(log_probs_Q, log_probs_P, log_target=True, reduction="batchmean")`, onde ambos os tensores são `F.log_softmax(logits.float(), dim=-1)` para que probabilidades minúsculas de cauda nunca sofram *underflow* para `0.0` antes de tomar logaritmos.

### 3.2 O que a Divergência *KL* Captura que `argmax` e *PPL* Agregada Deixam Passar

1. **Inversão de Segundo Colocado e Colapso de Amostragem:** Suponha que `FP16` atribua `[0.51, 0.45, 0.04]` aos *tokens* `(A, B, C)`, e a quantização desloque isso para `[0.52, 0.10, 0.38]`. O `argmax` *greedy* ainda escolhe `A` (`0%` de *Top-1 flip*!), e a probabilidade do *token* verdadeiro `A` quase não se moveu (a `PPL` parece idêntica!). Contudo, `D_KL` dispara imediatamente porque a massa deslocou-se catastroficamente de `B` para `C`, arruinando amostragem com `temperature > 0` / `top_p`, *beam search* e calibração baseada em *logprob*.
2. **Degradação da Aceitação no *Speculative Decoding*:** No Estágio 7 (*Speculative Decoding*), a probabilidade de aceitação do *token* *draft* $x$ é governada pela *Total Variation Distance* $\text{TVD}(P, Q) = \frac{1}{2}\sum_v |P(v) - Q(v)|$ (limitada via desigualdade de Pinsker: $\text{TVD}(P, Q) \le \sqrt{\frac{1}{2} D_{\text{KL}}(P \| Q)}$). Se um *draft* ou *target* quantizado desloca distribuições ainda que ligeiramente, `D_KL` prevê a queda na taxa de aceitação de *tokens* $\alpha$ antes de rodar *benchmarks* completos de *serving*.
3. ***Top-1 Flip Rate* e Sensibilidade à Temperatura do *Softmax*:** Combine `mean D_KL` com ***Top-1 Flip Rate*** ($\mathbb{P}[\arg\max P \neq \arg\max Q]$) e ***P99* $D_{\text{KL}}$** ao longo dos *tokens*. Frequentemente a média de $D_{\text{KL}}$ é pequena (`0.015 nats`), enquanto o *P99* $D_{\text{KL}}$ dispara para `1.8 nats` especificamente em dígitos numéricos, *tokens* de sintaxe JSON ou posições de *attention sink*!

---

## 4. Suítes *Downstream* de Raciocínio, Código e Instruções (`lm-evaluation-harness`)

Padrões de avaliação de código aberto (principalmente `lm-evaluation-harness` da EleutherAI e `evalplus`) medem a acurácia concreta em tarefas através de distintos modos cognitivos do *Transformer*:

| *Benchmark* | Categoria da Tarefa | Mecanismo de Pontuação | Por que a Quantização o Quebra |
| :--- | :--- | :--- | :--- |
| **`MMLU`** (*5-shot*) | Conhecimento factual amplo e *STEM* (57 disciplinas) | ***Log-likelihood*** sobre opções `{A, B, C, D}` (ou *CoT* generativo) | Sensível ao estreitamento da margem de probabilidade entre as 2 principais letras de múltipla escolha (`log P(A) - log P(B)`). |
| **`GSM8K`** (*5-shot* / *8-shot* *CoT*) | Raciocínio matemático multi-etapas escolar | ***Decode* generativo** *greedy* + correspondência numérica exata por *regex* | **Acúmulo de erro autorregressivo:** uma única troca de dígito quantizado no Passo 2 do *Chain-of-Thought* invalida a resposta final mesmo se a *PPL* estiver estável! |
| **`HumanEval` / `MBPP`** | Síntese de funções Python | **Generativo** + execução de testes unitários em *sandbox* (`pass@1`) | **Zero tolerância sintática:** 1 espaço de indentação errado, dois-pontos ausentes ou nome de variável trocado causa `0%` de aprovação naquele problema. |
| **`IFEval`** | Seguimento Verificável de Instruções | **Generativo** + verificadores programáticos determinísticos de restrições | Testa restrições estruturais rígidas ("responda em JSON válido", "use <= 300 palavras", "sem a letra 'e'") — fortemente degradado por `<4-bit` agressivo ou `W8A8` mal calibrado. |

### Armadilha Crítica de Avaliação: *Log-Likelihood* vs. Pontuação Generativa

No `lm-evaluation-harness`, o `MMLU` padrão avalia apenas **1 *forward pass*** para comparar as *log-probabilities* dos *tokens* `A, B, C, D` — ele nunca gera cadeias multi-*token*! Consequentemente, um modelo quantizado com quantização de *KV Cache* quebrada ou desvio em camadas finais ainda pode pontuar dentro de `0.5%` do `FP16` no `MMLU` por *log-likelihood* enquanto desaba **`-8%` a `-20%` nos generativos `GSM8K`, `HumanEval` e `IFEval`**! Inclua sempre *benchmarks* **generativos** no seu critério de aprovação.

---

## 5. Por que a *Perplexity* Sozinha Mascara Falhas Catastróficas

Considere uma realidade da indústria observada repetidamente ao implantar modelos `W4A16`, `FP8` ou `2:4`: **A *PPL* no *WikiText-2* sobe menos de 1% (ex.: `5.12 -> 5.17`), mas as taxas de erro em produção disparam.** Quatro mecanismos específicos explicam por que a *PPL* é cega a falhas catastróficas:

### 5.1 Colapso de Seguimento de Instruções e Formatação
O *WikiText-2* consiste em prosa da Wikipédia, onde a sintaxe de continuação natural é tolerante e redundante. O ajuste de instruções (`SFT` / `RLHF` / `DPO`) concentra o comportamento de alinhamento em fronteiras de decisão delicadas e de alta precisão através de *tokens* especiais de *chat template* (`<|start_header_id|>`, `<|eot_id|>`) e cabeças de atenção rastreadoras de restrições. A quantização agressiva (especialmente `2:4 + INT4` ou `FP4` não calibrado) borra essas margens estreitas, fazendo os modelos ignorarem *system prompts*, vazarem texto padrão de recusa ou violarem delimitadores JSON/Markdown (`IFEval` cai enquanto a *PPL* da Wikipédia permanece plana).

### 5.2 Desvio Semântico em *Tool Calling* e Saídas Estruturadas
Mesmo quando pareado com ***Grammar-Constrained Decoding* do Estágio 4 (*FSM*/*XGrammar*)** — que garante JSON sintaticamente válido — a quantização degrada a **seleção semântica de argumentos** dentro de esquemas de ferramentas (escolha errada de *enum*, IDs de parâmetros alucinados, precisão numérica truncada em cargas úteis *SQL*/API). Um único *token* errado dentro de uma carga JSON de `tool_call` dispara uma chamada de API com falha em produção, ao passo que em uma média de *PPL* de 100K *tokens*, 1 *token* errado em 100.000 desloca a *NLL* em $0.00001$ — completamente invisível!

### 5.3 Falha de Recuperação em Contexto Longo (*Needle-in-a-Haystack* e *RULER*)
A *PPL* padrão avaliada em `L = 2048` ou `4096` testa apenas fluência **local** de curto alcance. Ao servir contextos de 32K–128K:
* Quantizar projeções `Q`/`K`/`V` (e/ou *KV Cache*) introduz pequenas perturbações angulares em ***Rotary Position Embeddings* (*RoPE*)** e magnitudes de ***attention sink***.
* Ao longo de 64K *tokens*, as pontuações *softmax* entre 64.000 chaves tornam-se extraordinariamente nítidas/competitivas: um erro de *logit* de `0.05` em uma chave distratora pode fazer com que os pesos de atenção percam exatamente o *chunk* da agulha!
* Resultado: `WikiText-2 PPL` muda em `+0.03`, enquanto a acurácia de recuperação `NIAH` / `RULER` em contexto de 64K–128K desaba de `98%` para `<60%`.

### 5.4 Descasamento do Conjunto de Calibração (Cegueira de Domínio)
Se o *GPTQ* ou o *SmoothQuant* forem calibrados exclusivamente em **Wikipédia/*C4* em inglês**, as estatísticas de *activation outliers* ($s_X, H$) refletem sintaxe de prosa em inglês. Quando esse *checkpoint* quantizado encontra subsequentemente **código Python/Rust**, **texto CJK/Português** ou **matemática LaTeX**, canais de *features* não vistos ativam fortemente sem proteção calibrada — causando picos severos localizados de *perplexity* em *tokens* de código/não ingleses que nunca aparecem em um teste *WikiText-2* em inglês!

---

## 6. *Pipeline* de Avaliação de Quantização Multi-Camada e Fluxo de Execução

### 6.1 *Pipeline* de Portão de Aceitação em Produção

```mermaid
flowchart TD
    CKPT["Candidato de Modelo Quantizado (ex.: AWQ INT4 / FP8 / 2:4)"] --> T1["Camada 1 Portões de Sanidade: Check NaN/Inf, Tokens Chat Template, Faixa de Logits"]
    T1 --> T2["Camada 2 Sinais Intrínsecos: PPL Janela Deslizante (WikiText-2 + Código) & D_KL de Logits"]
    T2 --> GATE1{"Delta PPL <= 1.5% e Média D_KL <= 0.03 nats?"}
    GATE1 -- Não --> REJECT["Rejeita Config: Ajustar Group Size, Alpha, ou Manter Camadas Sensíveis em FP16"]
    GATE1 -- Sim --> T3["Camada 3 Benchmarks Harness: MMLU, GSM8K, HumanEval, IFEval"]
    T3 --> T4["Camada 4 Estresse em Produção: Acurácia Tool-Calling + Recuperação NIAH 64K/128K"]
    T4 --> GATE2{"Todas Quedas em Tarefas <= 1-2% e NIAH >= 95%?"}
    GATE2 -- Não --> REJECT
    GATE2 -- Sim --> DEPLOY["Aprovar para Pareto Benchmarking (TTFT, ITL, Custo/1M Tokens)"]
```

### 6.2 Sequência de Avaliação *Baseline* vs. Quantizado

```mermaid
sequenceDiagram
    autonumber
    participant Runner as "Orquestrador de Eval"
    participant FP16 as "Modelo Baseline (FP16/BF16)"
    participant Quant as "Modelo Quantizado (W4A16 / FP8)"
    participant Judge as "Agregador de Métricas & Harness"

    Note over Runner,Judge: Fase 1 - Perplexity em Janela Deslizante & Divergência KL de Logits
    Runner->>FP16: Janelas deslizantes teacher-forced (L=2048, S=512, mask prefix=-100)
    FP16-->>Judge: Retorna NLL baseline + log_probs_P completo do vocabulário
    Runner->>Quant: Janelas deslizantes idênticas (L=2048, S=512, mask prefix=-100)
    Quant-->>Judge: Retorna NLL quantizada + log_probs_Q completo do vocabulário
    Judge->>Judge: Computa Delta PPL, Divergência KL Média/P99 e Top-1 Flip Rate

    Note over Runner,Judge: Fase 2 - Harness Generativo & de Raciocínio (lm-evaluation-harness)
    Runner->>FP16: Executa MMLU (5-shot), GSM8K (CoT), HumanEval (pass@1), IFEval
    FP16-->>Judge: Registra pontuações baseline das tarefas
    Runner->>Quant: Executa prompts & seeds idênticos pelo kernel do serving engine
    Quant-->>Judge: Registra pontuações quantizadas + taxas de aprovação Tool-Call & NIAH
    Judge-->>Runner: Emite Relatório Pass/Fail & Ponto de Pareto Qualidade-vs-Throughput
```

---

[← 04 — Esparsidade e *Pruning*](./04-sparsity-and-pruning.md) · [Índice do Estágio 6](./README.md)
