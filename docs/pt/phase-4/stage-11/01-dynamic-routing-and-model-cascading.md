# 01 — Roteamento Dinâmico e *Model Cascading*

[← Visão Geral do Estágio 11](./README.md) | [Próximo: 02 — *Semantic Caching* →](./02-semantic-caching.md)

---

Frotas de inferência multi-camada roteiam requisições simples para modelos pequenos e baratos enquanto reservam modelos grandes de fronteira para raciocínio complexo. Este documento explica a economia de hardware, os classificadores de roteamento antecipado, as cascatas de verificação pós-geração e as métricas de avaliação usadas para construir *AI gateways* em produção.

## Conceitos e Terminologia Fundamentais

* ***LLM* (*Large Language Model*) e *Token*:** Uma rede neural treinada para entender e gerar texto ou código. O texto é quebrado em ***tokens*** — unidades de subpalavras com cerca de 3–4 caracteres (~0,75 palavras) que servem como unidade atômica de entrada e saída do modelo.
* ***Prefill* e *Autoregressive Decode*:** A inferência de *LLMs* ocorre em duas fases. O ***Prefill*** processa todos os *tokens* do *prompt* de entrada em paralelo para construir representações internas iniciais. O ***Autoregressive Decode*** gera então *tokens* de saída um por vez em um *loop* sequencial, realimentando cada *token* recém-produzido como entrada para o próximo passo.
* ***HBM* (*High-Bandwidth Memory*) e *SRAM* (*Static Random-Access Memory*):** ***HBM*** é a memória empilhada de alta capacidade no pacote da GPU que armazena pesos do modelo e estado da conversa. ***SRAM*** é a memória minúscula e ultrarrápida no *chip* dentro dos núcleos computacionais da GPU onde a aritmética ativa executa.
* ***FLOP*, *GEMV* e Intensidade Aritmética:** Um ***FLOP*** é uma operação aritmética de ponto flutuante. ***GEMV* (*General Matrix-Vector Multiplication*)** multiplica uma grande matriz de pesos por um único vetor de *token* durante o *decode*. **Intensidade aritmética** é a razão de operações matemáticas realizadas por byte lido da memória ($\text{FLOP/byte}$); baixa intensidade aritmética torna o *decode* de requisição única ***memory-bandwidth-bound*** (limitado pela velocidade de transferência da *HBM* e não pela velocidade de computação).
* ***KV Cache* (*Key-Value Cache*):** Vetores intermediários de atenção armazenados (*Keys* e *Values*) de *tokens* processados anteriormente para que a *engine* não os recompute a cada passo de *decode*.
* **Precisão e Quantização (*FP8*, *INT4*):** **Precisão** é a largura em bits usada para armazenar números. **Quantização** comprime pesos de formatos de 16/32 bits para ***FP8*** (ponto flutuante de 8 bits) ou ***INT4*** (inteiro de 4 bits) para reduzir o uso de *HBM* e o tráfego de memória.
* ***Tensor Parallelism* (*TP*) e *NVLink*:** *Tensor Parallelism* divide camadas individuais do modelo entre múltiplas GPUs (ex.: `TP=8`) conectadas via ***NVLink***, uma interconexão direta GPU-para-GPU de alta velocidade, para que computem cada *token* em conjunto.
* ***TTFT* e Latência *E2E*:** ***TTFT* (*Time to First Token*)** é o tempo de espera desde a chegada da requisição até o primeiro *token* de saída ser emitido. **Latência *E2E* (*End-to-End*)** é o tempo total até a conclusão do *token* final de saída.
* ***AI Gateway*:** Um *proxy* centralizado posicionado entre aplicações clientes e *backends* de *LLM* que gerencia roteamento, *caching*, *rate limiting*, *failover* e telemetria.
* **Roteamento Dinâmico vs. *Model Cascading*:** **Roteamento Dinâmico** inspeciona um *prompt* *antes* de chamar qualquer *LLM* e o despacha uma única vez para a menor camada de modelo esperada para ter sucesso. ***Model Cascading*** executa otimisticamente um modelo pequeno e rápido primeiro, verifica sua saída com um verificador e **escalona** (*escalates*) para um modelo de fronteira apenas se a verificação falhar.
* ***AST* (*Abstract Syntax Tree*) e Complexidade Ciclomática:** Uma ***AST*** é uma representação em árvore da estrutura sintática do código-fonte produzida por um *parser* (como `tree-sitter`). **Complexidade ciclomática** conta caminhos independentes de ramificação (`if`, `match`, `try`) no código.
* ***RoPE* e Diluição de Atenção (*Attention Dilution*):** ***RoPE* (*Rotary Position Embedding*)** codifica posições de *tokens* rotacionando vetores de atenção e pode degradar se extrapolado além dos comprimentos de contexto de treinamento. **Diluição de atenção** ocorre quando restrições relevantes ficam afogadas dentro de *prompts* muito longos.
* ***Logits*, *Softmax* e *Log-Probabilities* (`logprobs`):** ***Logits*** são pontuações brutas e não normalizadas de saída da camada final de um modelo. ***Softmax*** converte *logits* em probabilidades que somam $1$. Uma ***log-probability*** ($\log P$) expressa a confiança do *token* em escala logarítmica.
* **Perplexidade (*PPL*) e Entropia de Shannon ($H$):** **Perplexidade** mede quão surpreso um modelo de linguagem de referência fica com um *prompt* (*PPL* alto significa jargão raro ou sintaxe incomum). **Entropia de Shannon** mede a incerteza (em bits) entre os possíveis próximos *tokens*; alta entropia sinaliza **incerteza epistêmica** sobre como começar a responder.
* **Classificadores *Encoder* Bidirecionais (*DeBERTa*, *ModernBERT*):** Diferentemente de *LLMs* autoregressivos, *encoders* bidirecionais leem o *prompt* inteiro de uma vez para classificá-lo. ***DeBERTa*** usa atenção desacoplada conteúdo-para-posição, enquanto ***ModernBERT*** combina *RoPE*, ***FlashAttention*** (atenção exata eficiente em memória) e ***sequence unpadding*** (empacotar *prompts* de comprimento variável sem desperdício de computação em `[PAD]`) para suportar contextos de 8.192 *tokens* em milissegundos.
* ***ONNX Runtime*, *AVX-512 VNNI* e *TensorRT*:** ***ONNX Runtime*** é uma *engine* de inferência multiplataforma para modelos exportados no formato *ONNX*, acelerada em CPUs via instruções vetoriais ***AVX-512 VNNI*** para matemática *INT8*. ***TensorRT*** é o compilador e *runtime* de inferência em GPU de alto *throughput* da NVIDIA.
* ***Temperature Scaling*:** Uma etapa de calibração que divide *logits* brutos do classificador por um escalar ajustado $T$ antes do *softmax*/*sigmoid* para que probabilidades preditas correspondam às taxas empíricas reais de acerto.
* ***RouteLLM*, Fatoração de Matrizes (*MF*), *Bradley-Terry*, *SW Ranking* e *LoRA*:** ***RouteLLM*** treina roteadores sobre dados pareados de preferência humana (ex.: *Chatbot Arena* / *LMSYS-1M*). **Fatoração de Matrizes (*MF*)** representa cada modelo como um vetor latente e projeta *embeddings* do *prompt* no mesmo espaço para computar uma probabilidade de vitória frente a frente de ***Bradley-Terry***. ***Similarity-Weighted* (*SW*) *Ranking*** usa similaridade de cosseno *k-nearest-neighbor* sobre *prompts* históricos, enquanto ***LoRA* (*Low-Rank Adaptation*)** faz *fine-tuning* eficiente em um pequeno roteador *LLM* causal.
* **Sinais de Verificação (*Symbolic*, *Self-Consistency*, *PRM*):** **Verificadores simbólicos** rodam checagens determinísticas (*JSON Schema*, *Pydantic*, `EXPLAIN` de SQL, *AST*/testes em Python). ***Self-consistency*** amostra $K$ respostas e verifica concordância por maioria. Um ***Reward Model* / *Process Reward Model* (*PRM*)** é um pontuador neural treinado que avalia a qualidade de `(prompt, draft_response)`.
* ***SSE* (*Server-Sent Events*) e `RST_STREAM`:** ***SSE*** é um formato de *streaming* HTTP que empurra *tokens* gerados incrementalmente como eventos `data:`. **`RST_STREAM`** é um quadro HTTP/2 que cancela imediatamente um *stream* de *backend* em voo.
* **Fronteira de *Pareto* Qualidade–Custo, *CPT*, *PGR* e *APGR*:** A **fronteira de *Pareto*** traça *trade-offs* ótimos onde a qualidade não pode subir sem aumentar o custo. ***CPT* (*Cost-Performance Threshold*)** é o custo mínimo/fração de fronteira necessária para atingir uma qualidade-alvo (ex.: 90% da fronteira). ***PGR* (*Performance Gap Recovered*)** mede quanto da lacuna de qualidade entre modelos fracos e fortes um roteador recupera, e ***APGR* (*Average Performance Gain Ratio*)** resume a área normalizada sob a curva *PGR* sobre o roteamento aleatório.
* ***Distribution Shift* e *Shadow Traffic*:** ***Distribution shift*** ocorre quando o tráfego ao vivo diverge dos dados de treinamento do classificador. ***Shadow traffic*** espelha assincronamente uma pequena amostra das requisições ao vivo para um modelo de fronteira (ou juiz *offline*) para monitorar deriva de qualidade sem adicionar latência ao usuário.

---

## 1. Economia e Física de Primeiros Princípios do Roteamento Multi-Modelo

Em frotas de *LLMs* em produção, a dificuldade dos *prompts* segue uma distribuição de cauda pesada: **60%–80%** das requisições recebidas (classificação, extração, sumarização, completação de código *boilerplate*, recuperação simples de *FAQ*) não exigem a capacidade de raciocínio de um modelo de fronteira, mas rotear todo o tráfego para um *endpoint* de fronteira desperdiça tanto dinheiro quanto largura de banda de silício.

Do Estágio 3, o ***decode* autoregressivo** é ***memory-bandwidth-bound*** (`GEMV`, intensidade aritmética $\approx 1\text{–}2\text{ FLOP/byte}$ por item do *batch*). Cada *token* gerado exige transmitir quase todos os pesos ativos do modelo da *HBM* para a *SRAM*:

$$t_{\text{decode\_step}} \approx \frac{\text{Bytes}_{\text{active\_weights}} + \text{Bytes}_{\text{KV\_cache}}}{\text{BW}_{\text{HBM\_effective}}}$$

Considere a lacuna física concreta entre duas camadas servindo em *batch size* $B=1$:

| Camada | Exemplo de Modelo | Precisão | Pesos Ativos Lidos / *Token* | Computação / *Token* (*Decode*) | Pegada de Hardware | Custo Relativo / 1M *Tokens* |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Camada Local Pequena** | Llama-3.1-8B | *INT4* / *FP8* | $\sim 4,5\text{ GB}$ (*INT4*) / $8,5\text{ GB}$ (*FP8*) | $1,6 \times 10^{10}$ *FLOPs* | $1\times$ L4 / L40S / GPU de consumo | **$\$0,03\text{–}\$0,08$** ($1\times$) |
| **Camada Densa de Fronteira** | Llama-3.1-405B | *FP8* | $\sim 405\text{ GB}$ | $8,1 \times 10^{11}$ *FLOPs* | $8\times$ H100 (*TP=8*, *NVLink*) | **$\$1,50\text{–}\$5,00$** ($50\times\text{–}100\times$) |

Mesmo com *Tensor Parallelism* ($TP=8$) e *HBM3e* de alta largura de banda ($4,8\text{ TB/s}$ por H200), servir a camada 405B consome **$50\times\text{–}90\times$ mais bytes de *HBM* movidos e GPU-segundos por *token*** do que um modelo 8B quantizado. Consequentemente, o objetivo central do **Roteamento Dinâmico** e do ***Model Cascading*** é maximizar o *throughput* ajustado pela qualidade por dólar, casando a dificuldade intrínseca de cada consulta ao menor modelo capaz de satisfazer o limiar de acurácia.

---

## 2. Roteamento Dinâmico Antecipado vs. *Model Cascading* Especulativo

Existem dois paradigmas arquiteturais fundamentalmente distintos para despacho multi-camada. Em termos de PyTorch, um roteador antecipado age como um portão rápido `if/else` executando um minúsculo classificador de CPU de 20M parâmetros antes de decidir qual *checkpoint* de modelo chamar, enquanto uma cascata especulativa executa o modelo pequeno 8B primeiro e inspeciona suas `logprobs` de saída ou um verificador de recompensa antes de decidir se descarta o rascunho e invoca o modelo 405B:

1. **Roteamento Dinâmico Antecipado (Classificação Pré-Inferência):** Inspeciona o *prompt* *antes* de chamar qualquer *LLM* usando uma heurística barata, estimador de entropia ou classificador treinado ($<5\text{ ms}$), e despacha uma vez para o modelo pequeno $M_s$ ou para o modelo de fronteira $M_f$.
2. ***Model Cascading* Especulativo (Verificação Pós-Inferência):** Envia otimisticamente o *prompt* primeiro ao modelo barato/rápido $M_s$, avalia um sinal de confiança ou verificador na saída de $M_s$ e **escalona** para $M_f$ apenas se $M_s$ exibir baixa confiança ou falhar na verificação.

```mermaid
flowchart TD
    Req["Prompt Recebido P"] --> Mode{"Estratégia do Gateway"}

    Mode -->|"Roteador Antecipado"| Cls["Classificador Leve / Entropia / AST (<5 ms)"]
    Cls -->|"Pontuação de Dificuldade < Tau"| SmallR["Modelo Pequeno 8B (Rápido / Barato)"]
    Cls -->|"Pontuação de Dificuldade >= Tau"| FrontierR["Modelo de Fronteira (405B / Reasoning)"]
    SmallR --> OutR["Retornar Resposta em Stream"]
    FrontierR --> OutR

    Mode -->|"Cascata Especulativa"| SmallC["1. Executar Modelo Pequeno 8B Primeiro"]
    SmallC --> Ver{"2. Verificador de Saída (Logprobs / Reward / Schema)"}
    Ver -->|"Alta Confiança / Válido"| OutC["Retornar Resposta do Modelo Pequeno"]
    Ver -->|"Baixa Confiança / Falha na Checagem"| Esc["3. Descartar Rascunho e Escalonar para Fronteira"]
    Esc --> OutC
```

### Comparação Analítica de Custo e Latência

Sejam $c_s, c_f$ os custos por requisição dos modelos pequeno e de fronteira ($c_f \gg c_s$), $T_s, T_f$ suas latências ponta a ponta, e $c_{\text{cls}}, T_{\text{cls}}$ o custo e a latência do classificador antecipado ($c_{\text{cls}} \approx 0$, $T_{\text{cls}} \approx 2\text{–}8\text{ ms}$).

* **Roteador Antecipado:** Seja $r_f$ a fração de requisições roteadas para $M_f$:
  $$E[C]_{\text{router}} = c_{\text{cls}} + (1 - r_f)\,c_s + r_f\,c_f$$
  $$E[T]_{\text{router}} = T_{\text{cls}} + (1 - r_f)\,T_s + r_f\,T_f$$
  Zero chamadas desperdiçadas de *LLM*: uma requisição nunca paga por ambos $M_s$ e $M_f$. O *streaming* para o cliente pode começar imediatamente após $T_{\text{cls}} + \text{TTFT}_s$ ou $T_{\text{cls}} + \text{TTFT}_f$.

* **Cascata Especulativa:** Seja $r_{\text{esc}}$ a taxa de escalonamento (fração de requisições rejeitadas pelo verificador) e $c_{\text{ver}}, T_{\text{ver}}$ o *overhead* do verificador:
  $$E[C]_{\text{cascade}} = c_s + c_{\text{ver}} + r_{\text{esc}}\,c_f$$
  $$E[T]_{\text{cascade}} = T_s + T_{\text{ver}} + r_{\text{esc}}\,T_f$$
  Observe a **penalidade de dupla execução** em consultas escalonadas: uma consulta escalonada paga **$c_s + c_f$** em custo e **$T_s + T_f$** em latência. Além disso, **o *cascading* quebra o *streaming* imediato de *tokens*** a menos que o verificador rode sobre um prefixo curto ou armazene em *buffer* a resposta completa do modelo pequeno antes de liberar *tokens* ao usuário.

---

## 3. Técnicas de Classificação de Complexidade de *Prompt*

Um roteador antecipado precisa predizer se $M_s$ igualará a qualidade de $M_f$ usando *apenas o prompt* $p$ dentro de um orçamento estrito de latência ($<5\text{–}10\text{ ms}$). *Gateways* de produção empilham quatro mecanismos complementares do mais rápido ao de maior fidelidade semântica.

### 3.1 Heurísticas Estruturais e de *AST* (Pré-Filtros Sub-Milissegundo)

*Parsers* determinísticos rodam em $50\text{–}500\text{ }\mu\text{s}$ em Rust ou C++ e isolam complexidade estrutural óbvia antes de tocar em *encoders* neurais:
* **Densidade de Contexto e Restrições:** *Prompts* que excedem um limiar de comprimento (ex.: $L_{\text{in}} > 16\text{k}$ *tokens* para síntese multi-documento *needle-in-a-haystack*) ou contêm $>3$ esquemas JSON aninhados de ferramentas/funções frequentemente degradam em modelos 8B fortemente quantizados devido à diluição de atenção e sensibilidade de extrapolação de *RoPE*.
* ***AST* de Código e Complexidade Ciclomática:** Analisar blocos cercados de código com `tree-sitter` para contar profundidade de nós da *AST*, ramificações (`if`/`match`/`try`), primitivas de concorrência ou *diffs* multi-arquivo. Um pedido de *docstring* de 5 linhas vai para 8B; um erro de *lifetime* de 300 linhas em Rust ou uma consulta SQL com 4 *CTEs* e funções de janela escalona para a fronteira.
* **Gatilhos de Domínio e Segurança:** Correspondências *regex*/por palavra-chave para provas matemáticas formais, instruções de conformidade médica/jurídica ou palavras-chave explícitas de restrições em múltiplos passos (`"prove"`, `"step-by-step"`, `"strictly conform to"`).

### 3.2 Pontuação por Entropia no Nível de *Token* e Perplexidade

A pontuação teórico-informacional mede quão **previsível** ou **dentro da distribuição** (*in-distribution*) um *prompt* é sob um minúsculo modelo de linguagem de referência (ex.: um *LM* causal de 125M–1B ou até a própria passagem de *prefill* do modelo pequeno):

1. **Perplexidade do *Prompt* ($\text{PPL}$):** Dado um minúsculo *LM* pontuador $\theta$ (ex.: Qwen2.5-0.5B ou GPT-2 *small* executando em $<3\text{ ms}$ de *prefill*), calcule a verossimilhança logarítmica negativa ao longo dos $N$ *tokens* do *prompt*:
   $$\text{PPL}(p) = \exp\left( -\frac{1}{N} \sum_{t=1}^{N} \log P_\theta(x_t \mid x_{<t}) \right)$$
   Perplexidade alta indica jargão de domínio raro, sintaxe ofuscada, fraseado adversarial ou lógica fora do padrão onde modelos pequenos carecem de conhecimento paramétrico.
2. **Entropia de Shannon do Próximo *Token* ($H$):** Na posição final do *prompt* (ou em média sobre os primeiros $k$ *tokens* sonda), calcule a entropia de Shannon da distribuição *softmax* do vocabulário $\mathcal{V}$:
   $$H(x_{N+1} \mid p) = -\sum_{v \in \mathcal{V}} P_\theta(v \mid p)\,\log_2 P_\theta(v \mid p)$$
   Quando $P_\theta$ é achatada entre muitas continuações candidatas (alta entropia, ex.: $H > 4,5\text{ bits}$), o modelo exibe alta **incerteza epistêmica** sobre como começar a responder.

> **Modo de Falha — Entropia Bruta de Caracteres/Bytes vs. Dificuldade Semântica:** Nunca confunda entropia de Shannon bruta de *strings* com complexidade de raciocínio. Uma *string* codificada em base64 ou um *UUID* (`"9f8a1c4e-..."`) tem entropia de caracteres quase máxima ($\sim 5,8\text{ bits/char}$) enquanto exige zero raciocínio; inversamente, um enigma lógico enganoso (`"Um taco e uma bola custam $1,10..."`) usa vocabulário trivial com baixa perplexidade de *tokens* mas derrota modelos pequenos. Assim, perplexidade/entropia de *LM* precisa ser pareada com *encoders* semânticos.

### 3.3 Classificadores *Encoder* Leves Treinados (*BERT* / *ModernBERT* / *DeBERTa*)

O cavalo de batalha dos *AI gateways* em produção é um *encoder* bidirecional ajustado por *fine-tuning* para predizer $P(M_{\text{small}} \text{ tem sucesso} \mid p)$ ou um rótulo multi-classe de camada (`tier_0_8b`, `tier_1_70b`, `tier_2_frontier`).

* **Escolhas de Modelo e Mecânica Arquitetural:**
  * ***DeBERTa-v3-small* / *base* (44M–86M parâmetros):** Usa atenção desacoplada conteúdo-para-posição, entregando forte acurácia em pistas sutis de raciocínio até 512 *tokens*.
  * ***ModernBERT-base* / *large* (149M–395M parâmetros):** Substitui *embeddings* posicionais absolutos por ***RoPE***, usa atenção local/global alternada, ***FlashAttention*** e ***unpadding*** de sequência (concatenando *prompts* de comprimento variável em um único *batch* 1D sem desperdício de computação em *tokens* `[PAD]`, análogo a *ragged tensors*), suportando **contextos de 8.192 *tokens*** nativamente em milissegundos de dígito único.
* **Otimização de Latência de Implantação:** Exportar para ***INT8 ONNX Runtime*** (CPU com *AVX-512 VNNI*) ou ***FP16 TensorRT*** (co-alocado em uma T4/L4 leve ou GPU *sidecar*) executa uma passagem *forward* de 512 *tokens* em **$2\text{–}6\text{ ms}$**.
* **Calibração de Probabilidade:** *Logits* brutos do classificador são descalibrados. *Gateways* aplicam ***Temperature Scaling*** ($p = \sigma(z / T)$) ajustado em um conjunto de validação retido para que definir um limiar de roteamento $\tau = 0,85$ garanta com confiabilidade $\ge 85\%$ de taxa esperada de acerto no modelo pequeno.

```python
# Classificador Conceitual de Roteador INT8 ONNX com Calibração por Temperatura
import numpy as np
import onnxruntime as ort

class ComplexityRouter:
    def __init__(self, onnx_path: str, tokenizer, temperature: float = 1.35, threshold: float = 0.62):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.tokenizer = tokenizer
        self.temperature = temperature
        self.threshold = threshold  # Ajustado na curva de Pareto Custo-Qualidade

    def route(self, prompt: str) -> tuple[str, float]:
        enc = self.tokenizer(prompt, truncation=True, max_length=2048, return_tensors="np")
        # Shape de logits: [1, 2] -> [logit_small_ok, logit_needs_frontier]
        logits = self.session.run(None, {
            "input_ids": enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64),
        })[0][0]
        scaled = logits / self.temperature
        exp_s = np.exp(scaled - np.max(scaled))
        prob_frontier = float(exp_s[1] / np.sum(exp_s))
        tier = "frontier-405b" if prob_frontier >= self.threshold else "local-8b-fp8"
        return tier, prob_frontier
```

### 3.4 *RouteLLM*: Fatoração de Matrizes e Roteamento Baseado em Preferência

Classificadores binários tradicionais assumem pares fixos de `(small_model, large_model)` e exigem re-rotulagem sempre que um novo modelo é lançado. O ***RouteLLM*** (Ong et al., 2024) formula o roteamento como **predição de preferência latente** treinada diretamente em conjuntos de dados de avaliação humana pareada (ex.: *Chatbot Arena* / *LMSYS-1M*).

Dado um *prompt* $p$, um modelo forte $M_s$ (ex.: GPT-4 / 405B) e um modelo fraco $M_w$ (ex.: Llama-3-8B), o roteador modela a **probabilidade de vitória de *Bradley-Terry*** $P(\text{win}_{M_s \succ M_w} \mid p)$:

1. **Roteador de Fatoração de Matrizes (*MF*):**
   Cada modelo $m$ é representado por um vetor latente de capacidade de posto baixo $v_m \in \mathbb{R}^{d_m}$, e o *embedding* do *prompt* $e_p = \text{Embed}(p) \in \mathbb{R}^{d_p}$ é projetado via um mapa linear aprendido $W_p e_p + b_p$ no mesmo espaço latente:
   $$\delta(m, p) = v_m^\top \tanh(W_p e_p + b_p)$$
   A probabilidade de preferência pareada entre os modelos forte e fraco é:
   $$P(\text{win}_{M_s \succ M_w} \mid p) = \sigma\big(\delta(M_s, p) - \delta(M_w, p)\big) = \frac{1}{1 + \exp\big(-(\delta(M_s, p) - \delta(M_w, p))\big)}$$
   **Vantagem-Chave de Sistemas:** Como todo modelo é parametrizado por um único vetor $v_m$, adicionar um modelo recém-lançado ao *pool* exige apenas aprender seu vetor $d_m$-dimensional (algumas centenas de pares de preferência) em vez de retreinar um classificador profundo. Além disso, um único limiar escalar $\alpha \in [0, 1]$ sobre $P(\text{win}_{M_s \succ M_w} \mid p) > \alpha$ ajusta dinamicamente a porcentagem exata de tráfego de fronteira ($0\% \to 100\%$) sem retreino.

2. ***Similarity-Weighted* (*SW*) *Ranking*:**
   Uma alternativa não paramétrica *k-NN* que calcula a similaridade de cosseno entre $e_p$ e *prompts* históricos da Arena $e_i$, ponderando resultados históricos de vitória/derrota pareada por $\exp(-\beta (1 - \cos(e_p, e_i)))$ para ajustar uma pontuação local de *Bradley-Terry* em tempo real.

3. **Roteador *LLM* Causal:**
   Fazer *fine-tuning* em um modelo de instrução pequeno (ex.: Llama-3-8B *LoRA*) para emitir um *token* de dificuldade (`1`–`5`) antes de rotear; maior acurácia em armadilhas sutis de seguimento de instruções, a um custo maior de latência de roteamento ($\sim 15\text{–}30\text{ ms}$) comparado ao *MF* ($\sim 3\text{–}5\text{ ms}$).

---

## 4. Mecânica de *Model Cascading* e Sinais de Verificação

Quando erros são caros ou *prompts* são difíceis de classificar *a priori* (ex.: *QA* multi-salto, geração de código, uso de ferramentas), o ***Model Cascading*** desloca a decisão de *predição pré-prompt* para *verificação pós-geração*.

### 4.1 Taxonomia de Sinais de Verificação

| Tipo de Verificador | Mecanismo | *Overhead* de Latência | Carga Mais Adequada | Modo de Falha |
| :--- | :--- | :--- | :--- | :--- |
| **Probabilidade / Entropia de *Token*** | Rejeita se *log-prob* médio $< \tau_1$, *log-prob* dos min-$k\%$ *tokens* $< \tau_2$, ou entropia normalizada de sequência $> \tau_3$. | $\sim 0\text{ ms}$ (emitido *inline* pela *serving engine*) | *QA* geral, recordação factual, tradução | **Alucinações superconfiantes:** modelos 8B quantizados frequentemente emitem fatos errados com $p > 0,95$. |
| **Verificador Determinístico / Simbólico** | *Parser* *JSON Schema* / *Pydantic*, checagem de sintaxe SQL `EXPLAIN`, executor de *AST*/testes unitários Python ou invariantes *regex*. | $0,5\text{–}20\text{ ms}$ | Extração estruturada, geração SQL/código, chamadas de ferramentas de agentes | Não consegue capturar lógica semanticamente errada que por acaso é sintaticamente válida. |
| ***Self-Consistency* (Concordância)** | Amostra $K$ saídas de $M_s$ a $T=0,7$; escalona se a concordância majoritária $< K/2 + 1$. | $0\text{ ms}$ extra de relógio se em *batch* ($K=3\text{–}5$), $K\times$ *tokens* | Matemática, raciocínio, classificação | Custo computacional $K\times$ do modelo pequeno; respostas erradas unânimes ainda passam. |
| **Verificador Escalar Treinado / *PRM*** | *Reward Model* leve ou *Process Reward Model* pontuando `(prompt, draft_response)` conjuntamente. | $8\text{–}25\text{ ms}$ | Seguimento aberto de instruções, fidelidade de *RAG* | Adiciona latência de cauda a *toda* requisição não escalonada. |

### 4.2 Tensão de *Streaming* em Cascatas

Em aplicações interativas de *chat*, usuários esperam ***TTFT* $< 500\text{ ms}$**. Uma cascata ingênua que espera $M_s$ terminar de gerar 400 *tokens* antes de rodar um verificador destrói o *TTFT* ($T_s \approx 2\text{–}4\text{ s}$ mesmo em caminhos em *cache*/não escalonados!). *Gateways* de produção resolvem isso com três padrões:
1. ***Pipelines* em Segundo Plano Não-*Streaming* / *Batch*:** Agentes assíncronos, extração *ETL*, avaliação e *jobs* de classificação não têm restrição de *TTFT* — a verificação de resposta completa é ideal.
2. **Verificação por Janela de Prefixo (Cascata de Saída Antecipada):** Armazene em *buffer* apenas os primeiros $W$ *tokens* (ex.: $W=16\text{–}32$ *tokens*, $\sim 150\text{ ms}$ em 8B), inspecione a entropia/*logprobs* média do passo inicial de raciocínio e libere o *buffer* para transmitir o restante de $M_s$ ou aborte imediatamente $M_s$ (`RST_STREAM` / cancelamento de requisição) e escalone para $M_f$.
3. **Híbrido Roteador + Cascata:** Use um classificador antecipado para blocos óbvios `easy` (pular verificador, transmitir imediatamente) e óbvios `hard` (direto para fronteira), e aplique *cascading* de resposta completa *apenas* à faixa incerta do meio (ex.: probabilidade do classificador $0,40 \le p \le 0,65$).

### 4.3 Linha do Tempo de Execução Ponta a Ponta (Classificação Antecipada + Escalonamento por Confiança)

```mermaid
sequenceDiagram
    participant Client as "Aplicação Cliente"
    participant GW as "AI Gateway"
    participant Cls as "Classificador ModernBERT"
    participant Small as "Réplica Quantizada 8B"
    participant Big as "Réplica de Fronteira 405B"

    Client->>GW: "POST /v1/chat/completions (stream=true)"
    GW->>Cls: "Classificar prompt (timeout 10ms)"
    Cls-->>GW: "p_frontier=0.48 (faixa limítrofe, 4.2 ms)"

    GW->>Small: "Despachar prompt (logprobs=true)"
    Note over GW,Small: "Bufferizar janela inicial ou rascunho completo para verificação"
    Small-->>GW: "Tokens rascunho + token logprobs (320 ms)"

    alt "Alta confiança (min_k_logprob >= -1.2 e schema válido)"
        GW-->>Client: "Transmitir resposta SSE do Modelo Pequeno"
        Note over Client,GW: "Custo = 1x pequeno, Latência = 325 ms"
    else "Baixa confiança (pico de entropia ou falha no verificador)"
        GW->>Small: "Cancelar geração restante se no meio do stream"
        GW->>Big: "Escalonar prompt original para Fronteira 405B"
        Big-->>GW: "Transmitir chunks SSE da Fronteira"
        GW-->>Client: "Encaminhar resposta SSE da Fronteira"
        Note over Client,GW: "Custo = pequeno + fronteira, Escalonamento preserva acurácia"
    end
```

---

## 5. Análise de *Trade-Off* Latência vs. Custo vs. Qualidade

Avaliar um roteador estritamente por acurácia ou custo isoladamente é enganoso. Engenheiros de sistemas avaliam políticas de roteamento ao longo da **Fronteira de *Pareto* Qualidade–Custo** usando métricas padronizadas:

1. ***Cost-Performance Threshold* (*CPT* / *CPT-90*):** O custo médio mínimo de inferência (ou fração de chamadas de fronteira $r_f$) exigido para alcançar **90%** (ou 95%/99%) da pontuação de *benchmark* do modelo de fronteira (ex.: *MT-Bench*, *MMLU-Pro*, *HumanEval* ou taxa de vitória de juiz em produção).
2. ***Performance Gap Recovered* (*PGR*):** Normaliza a qualidade em relação às linhas de base fraca e forte:
   $$\text{PGR}(r_f) = \frac{Q_{\text{router}}(r_f) - Q_{\text{weak}}}{Q_{\text{strong}} - Q_{\text{weak}}} \in [0, 1]$$
   Um roteador aleatório atinge $\text{PGR}(r_f) = r_f$ (linha diagonal). Um roteador *ModernBERT* ou *RouteLLM MF* bem calibrado alcança rotineiramente **$\text{PGR} \ge 0,85\text{–}0,92$ com $r_f = 0,25\text{–}0,35$**, recuperando ~90% da qualidade de fronteira enquanto corta o consumo de GPUs de fronteira em **65%–75%**.
3. ***Average Performance Gain Ratio* (*APGR*):** Área entre a curva *PGR* do roteador e a linha de base de roteamento aleatório normalizada pelo teto oráculo.

### Curva Ilustrativa de *Trade-Off* de *Pareto* (Custo vs. Recuperação de Qualidade)

```mermaid
xychart-beta
    title "Qualidade Recuperada (PGR %) vs. Parcela de Tráfego na Fronteira (%)"
    x-axis "Tráfego Roteado para Fronteira (%)" [0, 10, 20, 30, 50, 70, 100]
    y-axis "Qualidade de Fronteira Recuperada (%)" 0 --> 100
    line "Roteador Aleatório" [0, 10, 20, 30, 50, 70, 100]
    line "Heurística de Entropia" [0, 28, 48, 63, 81, 91, 100]
    line "Roteador Treinado ModernBERT / MF" [0, 46, 74, 88, 95, 98, 100]
```

### Modos Operacionais de Falha no Roteamento em Produção

* ***Distribution Shift* e Decaimento Silencioso:** Se o classificador foi treinado em consultas limpas estilo ChatGPT e o tráfego de produção muda para transcrições ruidosas de *OCR* ou saídas de ferramentas de agentes *multi-turn*, a calibração do classificador quebra — roteando estados difíceis de agente para 8B. **Mitigação:** Amostre continuamente 1%–2% do tráfego roteado para `small` como ***shadow traffic*** para o modelo de fronteira (ou *LLM-as-a-judge offline*) para rastrear deriva de *PGR* ao vivo.
* **Diluição pelo *System-Prompt*:** Muitas aplicações prefixam um *system prompt* de 4.000 *tokens* contendo regras e exemplos *few-shot*. Se o roteador gerar *embedding* da *string* inteira, todas as consultas parecerão 98% idênticas no espaço de *embeddings*! **Mitigação:** Remova ou faça *hash* do `system` *prompt* estático separadamente e alimente apenas a consulta `user` dinâmica (mais um vetor de características comprimido de contagem de ferramentas/comprimento de contexto) no classificador do roteador semântico.
* **Amplificação de Latência de Cauda em Cascatas:** Sob alta carga, se a camada 8B enfileirar, o *cascading* soma `queue_8B + decode_8B` diretamente sobre o *TTFT* da camada de fronteira, empurrando a latência *P99 E2E* acima dos *timeouts* dos clientes. **Mitigação:** Contorne dinamicamente a cascata e roteie direto para a camada-alvo (ou faça *load shedding*) sempre que a profundidade de fila da camada pequena exceder um limiar de *SLA*.

---

[← Visão Geral do Estágio 11](./README.md) | [Próximo: 02 — *Semantic Caching* →](./02-semantic-caching.md)
