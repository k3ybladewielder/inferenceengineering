# 02. Arquiteturas de *Drafting*

[Anterior: Fundamentos de *Speculative Decoding*](./01-speculative-decoding-foundations.md) | [Índice do Estágio 7](./README.md) | [Próximo: Paralelismo Intra-Camada e Inter-Camada](./03-intra-and-inter-layer-parallelism.md)

Embora a verificação especulativa garanta qualidade de saída exata, seu *speedup* no mundo real depende inteiramente de como os *tokens* candidatos são propostos. Este guia compara as quatro principais maneiras pelas quais os *inference engines* geram *tokens* de *draft* — variando desde pequenos modelos independentes até correspondência de texto com zero parâmetros.

---

## Conceitos e Terminologia Principais

Cada termo técnico, componente de modelo e mecanismo de *drafting* referenciado neste documento é definido abaixo em ordem de dependência:

* ***Token*, Vocabulário ($\mathcal{V}$), *Logits* e *Softmax*:** Um ***token*** é uma unidade de texto; o **vocabulário** $\mathcal{V}$ é o dicionário finito de todos os *tokens* que um modelo conhece. ***Logits*** são pontuações brutas não normalizadas por *token*, convertidas em uma distribuição de probabilidade pela função ***softmax***.
* ***Speculative Decoding*, Modelo *Target* ($M_p$), Modelo *Draft* ($M_q$), $\gamma$, $\alpha$ e $c$:** O ***speculative decoding*** usa um mecanismo de ***draft*** rápido ($M_q$) para propor $\gamma$ *tokens* candidatos, os quais o grande **modelo *target*** ($M_p$) verifica em uma passagem paralela. O desempenho é governado pela **taxa de aceitação** em passo único ($\alpha$), **média de *tokens* aceitos por rodada** ($\tau$) e **razão de custo *draft-to-target*** ($c = T_{\text{draft}} / T_{\text{target}}$).
* ***Transformer*, *Hidden State* ($h_t, f_t$), *Embedding Table* ($E$) e *LM Head* ($W_{\text{lm}}$):** Um ***Transformer*** processa *tokens* através de camadas sequenciais, produzindo vetores internos chamados ***hidden states*** ($h_t$ ou $f_t \in \mathbb{R}^d$, onde $d$ é a dimensão oculta do modelo). A ***embedding table*** ($E$) mapeia IDs de *tokens* em vetores; a ***LM head*** ($W_{\text{lm}}$) é a camada linear final que mapeia o *hidden state* superior para *logits* do vocabulário.
* ***Prefill*, *Decode*, *TTFT*, *KV Cache* e *VRAM*:** O ***Prefill*** processa o *prompt* em paralelo para popular o ***KV cache*** (vetores *Key*/*Value* de atenção salvos); ***TTFT*** (*Time-To-First-Token*) é a latência para emitir o primeiro *token* de saída; o ***Decode*** gera *tokens* subsequentes sequencialmente; ***VRAM*** (*Video RAM*) é a memória da GPU.
* ***Tokenizer* (*Byte-Level BPE* / *SentencePiece*) e *BOS*/*EOS*:** Um ***tokenizer*** converte texto bruto em IDs inteiros de *tokens* usando algoritmos como ***Byte-Level BPE*** (*Byte-Pair Encoding*) ou ***SentencePiece***. ***BOS*** e ***EOS*** são *tokens* de controle especiais que marcam o Início e o Fim de uma Sequência (*Beginning* e *End of Sequence*).
* ***CUDA Stream*, *Tensor Parallelism* (*TP*), `AllReduce`, *GEMV* e *Tensor Cores*:** Uma ***CUDA stream*** é uma fila independente de execução na GPU que permite que operações se sobreponham. ***Tensor Parallelism* (*TP*)** divide os pesos do modelo entre múltiplas GPUs (exigindo barreiras de sincronização **`AllReduce`** para somar resultados parciais). ***GEMV*** é Multiplicação Matriz-Vetor; ***Tensor Cores*** são circuitos especializados de matemática matricial em GPUs.
* ***MLP*, *Residual Connection* e *SiLU*:** Um ***Multi-Layer Perceptron* (*MLP*)** é um bloco de rede neural *feedforward*. Uma ***residual connection*** soma a entrada de um bloco diretamente à sua saída ($h + f(h)$). ***SiLU*** (*Sigmoid Linear Unit*) é uma função de ativação não linear suave.
* **Fatoração Autorregressiva vs. Independência Condicional:** A **fatoração autorregressiva** prevê cada *token* condicionado a todos os *tokens* anteriores ($p(x_{t+3} \mid x_{\le t+2})$). A **independência condicional** assume que múltiplas posições futuras são previstas a partir do mesmo estado compartilhado $h_t$ sem ver os *tokens* amostrados umas das outras.
* **Verificação por *Tree Attention*, *Tree Mask* ($M_{\text{tree}}$) e *RoPE Position IDs*:** A ***tree attention*** verifica múltiplos caminhos ramificados de *draft* em uma única passagem do *target* achatando os nós da árvore em uma sequência 1D. Uma ***tree attention mask*** ($M_{\text{tree}}$) garante que cada nó dê atenção apenas aos seus ancestrais (nunca a ramos irmãos), enquanto os ***RoPE* (*Rotary Position Embedding*) *position IDs*** correspondem à profundidade de cada nó na árvore.
* ***Medusa* (*Medusa-1* / *Medusa-2*), *Cross-Entropy Loss* e Divergência *KL*:** O ***Medusa*** acopla $K$ cabeças de predição *MLP* paralelas ao *hidden state* final do *target*. O ***Medusa-1*** congela o modelo *target* e treina apenas as cabeças usando ***cross-entropy loss*** (perda padrão de classificação do próximo *token*). O ***Medusa-2*** ajusta conjuntamente o *backbone* e as cabeças usando **divergência *KL*** (divergência de *Kullback-Leibler*, medindo como uma distribuição de probabilidade difere de outra) para ***knowledge distillation***.
* ***EAGLE* / *EAGLE-2* / *EAGLE-3*, *Loss* $L_2$ e *Training-Time Test* (*TTT*):** O ***EAGLE*** (*Extrapolation Algorithm for Greater Language-model Efficiency*) treina uma única camada *Transformer* leve para prever a próxima *hidden feature* do *target* $\hat{f}_{t+1}$ a partir de $[f_t; e_{t+1}]$, reutilizando a *LM head* congelada do *target*. O ***EAGLE-2*** poda dinamicamente a árvore de *draft* usando a confiança acumulada do caminho $C(v)$. O ***EAGLE-3*** funde *features* de camadas baixas, médias e altas do *target*, remove a ***loss* de regressão $L_2$** ($\|\hat{f} - f\|_2^2$) e usa ***Training-Time Test* (*TTT*)** (alimentando suas próprias *features* previstas de volta como entrada durante o treinamento) com destilação *KL* multi-passo.
* ***Model-Free Drafting*, *N-gram*, *Prompt Lookup Decoding* (*PLD*), *Suffix Automaton*, *Trie* e *Hash Index*:** Métodos ***model-free*** fazem *drafting* sem pesos neurais extras. O ***Prompt Lookup Decoding* (*PLD*)** busca no *prompt* e no histórico por ***$n$-grams*** correspondentes (sequências de $n$ *tokens* consecutivos) usando estruturas rápidas em CPU (***Suffix Automaton***, ***Trie*** ou ***Hash Index***) para propor continuações literais — ideal para ***RAG*** (*Retrieval-Augmented Generation*) e QA de documentos.
* ***Lookahead Decoding* e Iteração de Ponto Fixo de *Jacobi*:** O ***Lookahead Decoding*** trata a geração sequencial de *tokens* como **iteração de ponto fixo de *Jacobi*** — chutando uma janela de $W$ *tokens* futuros e refinando todas as $W$ posições simultaneamente em um único *forward pass*, colhendo *$n$-grams* válidos em um *pool* para verificação paralela.

---

## 1. O Espaço de Design do *Drafting*

No Tópico 1, provamos que o *speedup* do *speculative decoding* é governado por:
$$S(\alpha, \gamma, c) = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

Maximizar $S$ exige puxar em duas direções opostas simultaneamente:
1. **Minimizar a razão de custo *draft-to-target* $c = T_{\text{draft}} / T_{\text{target}}$:** O *drafter* deve ser ordens de grandeza mais rápido que o modelo *target* (ou completamente de computação zero).
2. **Maximizar a taxa de aceitação em passo único $\alpha$ (e profundidade de aceitação da árvore):** O *drafter* deve aproximar de perto a distribuição condicional do modelo *target* $p(x_{t+k} \mid x_{\le t+k-1})$.

Os sistemas modernos de inferência de *LLMs* resolvem essa tensão através de quatro paradigmas arquiteturais distintos:
1. **Modelos *Draft* Independentes (*Draft-Target*)**
2. **Cabeças Auxiliares de Decodificação Multi-*Token* (*Medusa*)**
3. **Extrapolação Autorregressiva em Nível de *Features* (*EAGLE* / *EAGLE-2* / *EAGLE-3*)**
4. ***Drafting* *Model-Free* e *Jacobi* (*Prompt Lookup* / *N-gram* / *Lookahead Decoding*)**

---

## 2. Modelos *Draft* Independentes (*Draft-Target*)

### 2.1 Arquitetura e Mecânica de Execução

A configuração clássica *Draft-Target* pareia um pequeno *Transformer* independente $M_q$ (ex.: `Llama-3.2-1B`, `Qwen2.5-0.5B`, ou um modelo destilado de 160M–680M) com um grande *Transformer* *target* $M_p$ (ex.: `70B` ou `405B`) da **mesma família de modelos**.

Durante cada rodada:
1. $M_q$ executa $\gamma$ minúsculos passos autorregressivos de *decode*, mantendo **seu próprio *KV cache* separado**. Como $M_q$ tem suas próprias projeções aprendidas $W_K, W_V$ e dimensões ocultas menores, ele não pode reutilizar o *KV cache* de $M_p$; contudo, seu *cache* é minúsculo (frequentemente $10\times\text{--}50\times$ menor que o de $M_p$).
2. $M_p$ verifica $[x_0, x_1, \dots, x_\gamma]$ em uma única passagem paralela.
3. Na rejeição na posição $k$, tanto o *KV cache* de $M_p$ quanto o *KV cache* de $M_q$ devem retroceder para `L_ctx + (k - 1)`, e o *token* substituto reamostrado $x'_k$ é alimentado em $M_q$ no início da próxima rodada de *draft*.

### 2.2 Restrições de *Tokenizer*, Vocabulário e Alinhamento

O *modified rejection sampling* compara $p(x)$ e $q(x)$ *token* a *token* sobre um vocabulário discreto idêntico $\mathcal{V}$ (por exemplo, comparando `target_probs[token_id]` diretamente contra `draft_probs[token_id]`). Consequentemente, **alinhamento exato de *tokenizer* e vocabulário** é estritamente necessário:
* **Equivalência de *Byte-Level BPE* / *SentencePiece*:** Ambos os modelos devem compartilhar exatamente as mesmas regras de fusão (*merge rules*), IDs de *tokens* especiais (`<|eot_id|>`, `<|im_end|>`, *BOS*/*EOS*) e tamanho de vocabulário $|\mathcal{V}|$ (ex.: $128{,}256$ para Llama-3). Se o ID de *token* `421` significar `"ing"` no modelo *target* e `"the"` no modelo *draft*, comparar $p(421)$ com $q(421)$ não faz sentido matemático, causando cascatas silenciosas de rejeição ou texto corrompido.
* **Soluções Alternativas *Cross-Tokenizer* (Raras):** Quando vocabulários diferem, os sistemas precisam alinhar em fronteiras de caractere/byte ou traduzir IDs de *tokens* via interseção de *byte-strings*, adicionando *overhead* de sincronização de CPU e reduzindo $\alpha$.
* **Custo de Peso de *Embedding*/*LM-Head*:** Mesmo um modelo *draft* "minúsculo" de 0.5B com $|\mathcal{V}| = 151{,}936$ e $d = 896$ gasta $2 \times 151{,}936 \times 896 \times 2\text{ bytes} \approx 544\text{ MB}$ apenas com pesos de *embedding* + *LM head* não compartilhada — e cada passo de *draft* ainda executa uma *GEMV* `[1, d] @ [d, |V|]`!

### 2.3 Compromissos de Sistemas (*Tradeoffs*)

* ***Overhead* de Sincronização de *Prefill*:** Antes que $M_q$ possa fazer *drafting*, $M_q$ também precisa fazer o *prefill* do *prompt* do usuário para popular seu próprio *KV cache*. Em *prompts* longos ($32\text{k}$ *tokens*), o *prefill* do *draft* adiciona *TTFT* não trivial a menos que seja sobreposto em uma *CUDA stream* separada ou executado em *pipeline*.
* **Incompatibilidade de *Tensor Parallelism*:** Um modelo *target* de 70B frequentemente roda com $\text{TP}=4$ ou $\text{TP}=8$, enquanto um modelo *draft* de 1B roda mais rápido em $\text{TP}=1$. Fazer *sharding* de um modelo minúsculo de 1B entre 8 GPUs fatia suas pequenas matrizes de peso em lascas tão rápidas de computar que a latência de sincronização GPU-para-GPU do `AllReduce` leva mais tempo que a própria matemática matricial. Os *engines* de produção (vLLM, TensorRT-LLM) portanto replicam o modelo *draft* de 1B no *rank* 0 ou em todos os *ranks* em vez de fatiá-lo por tensor.

---

## 3. Cabeças Auxiliares de Decodificação Multi-*Token* (*Medusa*)

### 3.1 Cabeças *MLP* Paralelas no Topo do Último *Hidden State*

O ***Medusa*** (Cai et al., 2024) elimina o modelo *draft* separado — e seu *KV cache* separado, problemas de alinhamento de *tokenizer* e laço serial de *draft* de $\gamma$ passos — ao acoplar $K$ **cabeças de predição** leves diretamente sobre o *hidden state* final do modelo *target* $h_t \in \mathbb{R}^d$ (logo antes da *LM head* original $W_{\text{lm}}$).

Cada cabeça *Medusa* $k \in \{1, \dots, K\}$ prevê o *token* no deslocamento futuro $t + 1 + k$ **em paralelo** usando um único bloco *MLP* residual seguido por uma projeção de vocabulário:
$$\tilde{h}_t^{(k)} = h_t + \text{SiLU}\!\left(W_1^{(k)} h_t + b_1^{(k)}\right), \qquad q_{t+1+k}(\cdot) = \text{softmax}\!\left(W_2^{(k)} \tilde{h}_t^{(k)}\right)$$
onde a cabeça $0$ é a *LM head* original do *target* prevendo $x_{t+1}$, a cabeça $1$ prevê $x_{t+2}$, e a cabeça $K$ prevê $x_{t+1+K}$ (tipicamente $K = 4$ ou $5$).

Como todas as $K$ cabeças executam **simultaneamente em um *kernel* em *batch*** a partir de $h_t$, o custo de *drafting* é próximo de zero ($c \approx 0.01\text{--}0.03$), e **não há *KV cache* de *draft***.

### 3.2 Por que a Independência Condicional Prejudica a Acurácia de Caminho Único — e a *Tree Attention* Resolve Isso

As cabeças *Medusa* compartilham uma limitação estatística fundamental: a cabeça $2$ prevê $x_{t+3}$ condicionada *apenas* a $h_t$, **sem ver qual *token* $x_{t+2}$ foi escolhido pela cabeça $1$**! Pense nisso como tentar prever a terceira palavra de uma frase apenas a partir da primeira palavra, sem saber se a segunda palavra foi `"is"` ou `"was"`. Formalmente, o *Medusa* modela:
$$q(x_{t+2}, x_{t+3} \mid x_{\le t}) = q^{(1)}(x_{t+2} \mid h_t) \cdot q^{(2)}(x_{t+3} \mid h_t)$$
em vez da fatoração autorregressiva verdadeira $p(x_{t+2} \mid x_{\le t}) \cdot p(x_{t+3} \mid x_{\le t}, x_{t+2})$.

Se a posição $t+2$ tiver dois *tokens* plausíveis (ex.: `"the"` com $45\%$ e `"a"` com $40\%$), uma única cadeia *greedy* erraria o chute aproximadamente metade das vezes. O *Medusa* supera isso via **Verificação por *Tree-Based Attention***, que transforma uma árvore ramificada de palpites em uma única chamada de atenção em *batch* no estilo PyTorch:
1. De cada cabeça $k$, pegue os *top-$s_k$* *tokens* candidatos (ex.: *top-$2$* da cabeça 1, *top-$3$* da cabeça 2, etc.) e forme uma **árvore esparsa de candidatos** de caminhos (tipicamente podada para $N_{\text{tree}} \approx 32\text{--}64$ nós totais com base na acurácia empírica das cabeças).
2. Achate todos os $N_{\text{tree}}$ nós da árvore em uma única sequência 1D de *tokens* de comprimento $N_{\text{tree}}$ (formato `[1, N_tree]`) e construa uma ***tree attention mask*** customizada $M_{\text{tree}} \in \{0, -\infty\}^{N_{\text{tree}} \times N_{\text{tree}}}$ (mais *RoPE position IDs* correspondentes iguais à profundidade de cada nó na árvore, de modo que as codificações de posição reflitam a profundidade da árvore em vez do índice no *array* achatado).
3. Em $M_{\text{tree}}$, o nó $u$ pode dar atenção **apenas aos seus ancestrais** no caminho da raiz até $u$ (e a todos os *tokens* de *KV* do prefixo), **nunca a ramos irmãos** — permitindo que dezenas de hipóteses concorrentes coexistam em um tensor sem vazar informação umas para as outras.
4. O modelo *target* verifica toda a árvore de $64$ nós em **um único *forward pass***! Mesmo com $64$ nós sendo verificados, o modelo *target* *memory-bound* ainda carrega os pesos uma única vez, e o maior caminho aceito da raiz até uma folha é confirmado no *KV cache*.

### 3.3 Treinamento *Medusa-1* vs. *Medusa-2*

* ***Medusa-1*:** Os pesos do *backbone* *target* ficam **congelados**; apenas as $K$ cabeças *Medusa* são treinadas via *cross-entropy loss* nos *tokens* futuros (preservando 100% do comportamento original do modelo, utilizável como um adaptador *drop-in*). Exige apenas algumas horas em um único nó, rendendo ~2.2x de *speedup*.
* ***Medusa-2*:** Faz *fine-tuning* conjunto de **todo o *backbone* *target* + cabeças *Medusa*** usando uma taxa de aprendizado diferencial e uma *loss* de *knowledge distillation* (divergência *KL* contra os *logits* originais do *target* congelado) para que o *backbone* aprenda a empacotar informação de *tokens* futuros em $h_t$. Eleva a taxa de aceitação e o *speedup* para ~2.3x–2.8x, mas modifica os pesos do modelo *target*.

---

## 4. Extrapolação Autorregressiva em Nível de *Features* (*EAGLE* / *EAGLE-2* / *EAGLE-3*)

### 4.1 Por que o *EAGLE* Supera Tanto o *Draft-Target* Quanto o *Medusa*

O *Medusa* falha em condicionar a cabeça $k$ ao *token* amostrado $x_{t+k}$, enquanto modelos *Draft-Target* descartam todas as representações contextuais ricas computadas pelo modelo *target* de 70B e começam o *drafting* apenas a partir de IDs brutos de *tokens*.

O ***EAGLE*** (*Extrapolation Algorithm for Greater Language-model Efficiency*, Li et al., 2024) combina o melhor dos dois mundos:
1. **Autorregressivo no Nível de *Features*:** Em vez de prever *tokens* independentemente em paralelo, o *EAGLE* usa uma única camada *Transformer* autorregressiva leve (1 camada *decoder*, ~0.2B–0.3B parâmetros para um *target* de 70B) que prevê o **próximo vetor de *hidden feature* da camada superior do modelo *target*** $\hat{f}_{t+1} \in \mathbb{R}^d$. Em termos de PyTorch, isso é um único `nn.TransformerDecoderLayer` operando sobre o último *hidden state* antes da `lm_head`, em vez de um modelo completo de 80 camadas.
2. **Resolvendo a Incerteza de Amostragem via Injeção de *Embedding* do *Token*:** *Hidden features* $f_t$ sozinhas têm alta variância porque o próximo *token* $x_{t+1}$ ainda não foi escolhido (ex.: escolher `"I"` vs `"We"` leva a *hidden states* subsequentes completamente diferentes). Ao concatenar o vetor de *features* anterior $f_t$ com o ***embedding* do *token* efetivamente amostrado** $e_{t+1} = E(x_{t+1})$ (`torch.cat([f_t, e_next], dim=-1)`), o *EAGLE* informa à sua única camada *Transformer* qual ramo foi tomado antes de prever $\hat{f}_{t+1}$:
   $$\hat{f}_{t+1} = \text{EAGLE\_Layer}\Big(\text{Linear}\big([f_t \,;\, e_{t+1}]\big)\Big)$$
3. **Reutilizando a *LM Head* do *Target* (Zero Parâmetros Extras de Vocabulário):** Para obter os *logits* de *draft* $q_{t+2}$, o *EAGLE* passa $\hat{f}_{t+1}$ diretamente pela ***LM head* congelada do modelo *target*** $W_{\text{lm}}$! Como a `lm_head` (`[d_model, vocab_size]`) pode facilmente consumir 0.5–1 GB de *VRAM* em vocabulários grandes, compartilhá-la evita duplicar a tabela de *embedding* ou a projeção de saída.

Como $\hat{f}_{t+1}$ incorpora o *token* exato $x_{t+1}$ que foi efetivamente amostrado, a incerteza condicional colapsa, alcançando taxas de aceitação muito maiores ($\alpha \approx 0.75\text{--}0.88$) que o *Medusa* com uma fração minúscula dos parâmetros de um modelo *draft* independente.

### 4.2 *EAGLE-2*: Árvores de *Draft* Dinâmicas Sensíveis ao Contexto

O *EAGLE* original (e o *Medusa*) usavam uma **árvore de *draft* de topologia estática e fixa**, independentemente de o contexto atual ser determinístico (ex.: sintaxe *boilerplate* em Python) ou de alta entropia (*brainstorming* criativo).

O ***EAGLE-2*** explora a observação empírica de que as probabilidades de saída da camada *draft* do *EAGLE* são *proxies* **bem calibrados** para a probabilidade de aceitação do *target*:
1. Em cada profundidade de expansão da árvore $d$, mantenha os *top-$k$* filhos por nó ativo e compute a **confiança acumulada do caminho**:
   $$C(v) = \prod_{u \in \text{path}(\text{root} \to v)} q(u \mid \text{ancestors}(u))$$
2. Mantenha uma fila de prioridade global sobre os nós candidatos; em cada profundidade, expanda apenas os **caminhos de maior confiança** (ex.: *top-$m$* *beams*).
3. Após atingir a profundidade $D$, selecione os **nós *top-$N_{\text{tree}}$* globalmente** em todas as profundidades pela pontuação acumulada $C(v)$ para formar o *batch* de verificação.
   * Em *tokens* fáceis/previsíveis, a árvore dinâmica se estica automaticamente **profunda e estreita** (aceitando 6–10 *tokens* em uma passagem).
   * Em *tokens* incertos, a árvore dinâmica se espalha automaticamente **rasa e larga** (cobrindo ramos alternativos de alta probabilidade).

### 4.3 *EAGLE-3*: Fusão de *Features* Multi-Camada e *Training-Time Test*

O *EAGLE-1/2* treinava sua única camada *draft* com uma ***loss* de regressão em nível de *feature*** ($\mathcal{L}_{\text{reg}} = \| \hat{f}_{t+1} - f_{t+1} \|_2^2$) mais destilação de *logits*, forçando a camada *draft* a imitar as *features* da *camada superior* do *target* $f_t$. Dois gargalos restavam:
1. Prever vetores contínuos exatos de *features* $f_{t+1}$ desperdiça capacidade em dimensões ocultas que não afetam os *logits* do próximo *token*.
2. As *features* da camada superior $f_t$ já descartam pistas sintáticas e lexicais das camadas inferiores/médias que são úteis para prever múltiplos *tokens* à frente.

O ***EAGLE-3*** (2025) introduz duas atualizações arquiteturais principais:
1. **Fusão de *Features* Multi-Camada (Baixa + Média + Alta):** Em vez de alimentar apenas o *hidden state* da última camada do *target* $f_t^{(L)}$, o *EAGLE-3* concatena *hidden states* de camadas iniciais, médias e finais do *target* (ex.: camadas $\{2, L/2, L-3\}$) e os projeta para baixo até $d$ por meio de uma camada linear de fusão.
2. **Remoção da *Loss* de Regressão de *Features* + *Training-Time Test* (*TTT*):** O *EAGLE-3* abandona completamente a restrição de predição de *features* $L_2$ e treina unicamente com **destilação *KL* de próximo *token*** contra os *logits* do *target* através de predições desenroladas (*unrolled*) em múltiplos passos (*Training-Time Test*: alimentando suas próprias *hidden features* previstas $\hat{f}_{t+k}$ de volta como entrada durante o treinamento para que o *drafter* se adapte ao desvio acumulativo do *rollout*). Isso rende ***speedups* de 4x–6x** em cargas de trabalho de raciocínio/código (frequentemente alcançando média de 3.5–4.5 *tokens* aceitos por passagem de verificação).

---

## 5. *Drafting* *Model-Free* (Zero Parâmetros Extras)

Quando modificar pesos do modelo, treinar cabeças *draft* ou hospedar um segundo modelo é operacionalmente inviável, técnicas ***model-free*** geram *tokens* de *draft* puramente a partir de correspondência de contexto ou decodificação paralela de *Jacobi*.

### 5.1 *N-gram* / *Prompt Lookup Decoding* (*PLD*)

Em *RAG*, sumarização, edição de código, *chat* multi-turno e QA de documentos, grandes trechos da saída são **copiados literalmente** do *prompt* ou de turnos anteriores.

O ***Prompt Lookup Decoding*** (Saxena, 2023) funciona assim:
1. Pegue os últimos $n$ *tokens* gerados (ex.: janela de *$n$-gram* $n \in \{1, 2, 3, 4\}$) como sufixo de busca.
2. Varra o *prompt* + histórico gerado (ou mantenha um ***Suffix Automaton* / *Trie* / *Hash Index*** de busca $O(1)$) pela ocorrência mais recente correspondente do *$n$-gram*.
3. Se uma correspondência terminar no índice $j$, proponha imediatamente os $\gamma$ *tokens* subsequentes $[x_{j+1}, \dots, x_{j+\gamma}]$ como candidatos de *draft*!
4. Verifique em 1 passagem do *target* (*greedy* exato ou *rejection sampling* com $q(x) = \mathbb{1}[x = x_{\text{match}}]$; nota: para $q(x) = 1$ determinístico, o *rejection sampling* aceita se $r \le p(x)$ — o que corresponde à probabilidade exata do *target* $p(x)$ *apenas* se também permitirmos reamostrar de $\max(0, p(x) - \mathbb{1}[x = x_{\text{match}}])$!).

* ***Overhead*:** **0 bytes** de *VRAM* extra de GPU, **0 *FLOPs* de GPU** para *drafting* ($c \approx 0.001$), **0 treinamento**.
* **Limitação:** A taxa de aceitação colapsa ($\alpha \to 0.1$) em raciocínio aberto ou geração criativa com pouca sobreposição lexical, mas atinge ***speedup* de 2x–4x** em edição de código, extração de documentos e repetição de JSON em *tool-use*.

### 5.2 *Lookahead Decoding* (Iteração de *Jacobi* + *Pool* de *N-gram*)

O ***Lookahead Decoding*** (Fu et al., 2024) converte a decodificação autorregressiva em **iteração paralela de ponto fixo de *Jacobi*** dentro de um único *forward pass* — sem modelo *draft* e sem treinamento:

1. **Princípio da Iteração de *Jacobi*:** A geração autorregressiva de $W$ *tokens* futuros $(x_{t+1}, \dots, x_{t+W})$ equivale a resolver um sistema de $W$ equações não lineares acopladas $x_{t+k} = \arg\max P(\cdot \mid x_{\le t}, x_{t+1}, \dots, x_{t+k-1})$. Em vez de resolvê-las uma a uma, a iteração de *Jacobi* chuta todos os $W$ *tokens* simultaneamente (como preencher uma linha de um quebra-cabeça) e passa todas as $W$ posições pelo modelo em paralelo; cada passagem refina toda posição usando os palpites da passagem anterior, convergindo exatamente para o mesmo ponto fixo em $\le W$ passos (e muito mais rápido sempre que *tokens* não dependem fortemente de predecessores imediatos).
2. **Janela *Lookahead* 2D + Ramo de Verificação:** O *Lookahead Decoding* divide o único *forward pass* do modelo *target* em duas regiões paralelas com máscara de atenção:
   * **Ramo *Lookahead* (tamanho $(N-1) \times W$):** Mantém um *buffer* deslizante de trajetória 2D dos últimos $N-1$ passos de *Jacobi* sobre uma janela de comprimento $W$, colhendo *$N$-grams* candidatos recém-formados para um ***n-gram pool* local** indexado pelo primeiro *token*.
   * **Ramo de Verificação (tamanho $G \times N$):** Busca até $G$ *$N$-grams* candidatos que correspondem ao último *token* atual $x_t$ e verifica todos eles em paralelo no **exato mesmo *forward pass***!
3. **Compromisso (*Tradeoff*):** Diferentemente de *Draft-Target*, o *Lookahead Decoding* aumenta significativamente o número de *tokens* de *query* por *forward pass* do *target* (ex.: $W=5, N=4, G=15 \implies \sim 60$ *tokens* de *query* extras por passo), o que consome agressivamente *FLOPs* ociosos de *Tensor Cores* — tornando-o eficaz apenas em ***batch sizes* muito pequenos ($B \le 4$)** onde a GPU possui folga abundante de computação não utilizada.

---

## 6. Análise Comparativa de Arquiteturas e Diagramas

### 6.1 Tabela Comparativa Quantitativa

| Dimensão | *Draft-Target* (Independente) | *Medusa* (1 / 2) | *EAGLE* / *EAGLE-2* / *EAGLE-3* | *Prompt Lookup* / *Suffix Automaton* | *Lookahead Decoding* |
| :--- | :--- | :--- | :--- | :--- | :--- |
| ***VRAM* Extra (*Target* 70B)** | 1–4 GB (pesos + *draft KV cache*) | 0.5–1.5 GB (cabeças *MLP* + projeções *LM*) | ~0.5–1.0 GB (1 camada + *draft KV* minúsculo; reutiliza *LM head*) | **0 GB** (*hash* / *suffix automaton* em CPU) | **0 GB** (*buffer* minúsculo de *tokens*) |
| **Exige Treinamento?** | Opcional (usar modelo pronto de 0.5B–1B da mesma família) | **Sim** (treinar $K$ cabeças; *Medusa-2* ajusta *backbone*) | **Sim** (destilar preditor de *features* de 1 camada nas saídas do *target*) | **Não** | **Não** |
| **Razão de Custo *Draft* $c$** | Moderada ($0.03\text{--}0.10$, $\gamma$ passos seriais) | Muito Baixa ($0.01\text{--}0.03$, 1 passagem paralela de cabeças) | Baixa ($0.02\text{--}0.05$, $\gamma$ passos de 1 camada) | Quase Zero ($<0.002$, busca em CPU) | Amortizada na Passagem de Verificação do *Target* (adiciona $\sim 40\text{--}80$ *tokens* de *query*) |
| **Média Típica de *Tokens* Aceitos ($\tau$)** | $2.5\text{--}3.5$ | $2.2\text{--}3.0$ | **$3.0\text{--}4.5$** (*EAGLE-3*) | $1.2\text{--}4.0$ (altamente dependente da carga) | $1.5\text{--}2.3$ |
| **Suporte a Amostragem sem Perdas?** | Sim (*modified rejection sampling* exato) | Principalmente *greedy* / aceitação típica (rejeição exata em árvore possível mas complexa) | Sim (*tree rejection sampling* exato suportado no *EAGLE-2/3*) | Sim (exato quando $q$ é *one-hot*/suavizado) | Apenas *greedy* (ponto fixo exato de *Jacobi*) |
| **Melhor Regime de Operação** | Propósito geral, zero treinamento, *batch* médio-baixo | Família de modelo fixa onde *fine-tuning* das cabeças é aceitável | *Speedup* máximo para requisição única e *batch* baixo ($B \le 16$) | Edição de código, *RAG*, sumarização, chamadas de *tools* de agentes | *Greedy decoding* em $B=1$ quando não existe *draft*/treinamento |

### 6.2 Comparação de Todas as 4 Arquiteturas de *Drafting*

```mermaid
flowchart TD
    Prefix["Prefixo de Contexto Atual x_1..x_t e Hidden State do Target f_t"]

    Prefix --> DT["1. Draft-Target Independente"]
    Prefix --> Med["2. Cabeças Paralelas Medusa"]
    Prefix --> Eag["3. EAGLE / EAGLE-2 / EAGLE-3"]
    Prefix --> MF["4. Model-Free (PLD / Lookahead)"]

    DT --> DT1["Transformer pequeno M_q executa gamma passos seriais"]
    DT1 --> DT2["Usa Draft KV Cache separado e própria LM Head"]
    DT2 --> Verify["Target Model M_p: 1 Passagem Paralela de Verificação"]

    Med --> Med1["K cabeças MLP paralelas leem f_t simultaneamente"]
    Med1 --> Med2["Constroem árvore esparsa estática de tokens (top-s_k por cabeça)"]
    Med2 --> Verify

    Eag --> Eag1["Fundem features do target f_t com embedding do token amostrado e_t+1"]
    Eag1 --> Eag2["1 camada decoder leve prevê próxima feature f_hat"]
    Eag2 --> Eag3["Reutiliza Target LM Head + constrói árvore dinâmica de confiança"]
    Eag3 --> Verify

    MF --> MF1["PLD: Suffix match no prompt/histórico | Lookahead: Pool n-gram Jacobi 2D"]
    MF1 --> Verify

    Verify --> Mask["Causal ou Tree Attention Mask + KV Rollback na Rejeição"]
```

### 6.3 Sequência de Verificação Estruturada em Árvore (*Medusa* / *EAGLE-2*)

```mermaid
sequenceDiagram
    participant Engine as "Serving Engine"
    participant Draft as "EAGLE Layer / Medusa Heads"
    participant Target as "Target Model M_p"
    participant KVCache as "Target KV Cache"

    Engine->>Draft: Entrada última hidden feature f_t e token x_t
    activate Draft
    Note over Draft: Expandir profundidade 1..D usando confiança acumulada C(v)
    Draft-->>Engine: Árvore candidata podada (N=32 nós, tree mask M_tree, profundidades RoPE)
    deactivate Draft

    Engine->>Target: 1 Forward Pass em 32 tree tokens achatados com máscara M_tree
    activate Target
    Target->>KVCache: Ler KV do prefixo (0..t) e escrever KV temporário da árvore (t+1..t+32)
    KVCache-->>Target: Atenção apenas a ancestrais via M_tree
    Target-->>Engine: Probabilidades target p_v para todos os 32 nós da árvore
    deactivate Target

    Note over Engine: Percorrer árvore da raiz via rejection sampling ou greedy match
    Note over Engine: Caminho aceito: raiz -> n_1 -> n_4 -> n_12 (+ bonus token n_bonus)
    Engine->>KVCache: Coletar/compactar slots KV [n_1, n_4, n_12] nas posições t+1..t+3
    Engine->>KVCache: Liberar os 29 slots KV restantes dos ramos rejeitados
    Engine-->>Engine: Avançar passo com tokens aceitos e feature f(n_12)
```

---

[Anterior: Fundamentos de *Speculative Decoding*](./01-speculative-decoding-foundations.md) | [Índice do Estágio 7](./README.md) | [Próximo: Paralelismo Intra-Camada e Inter-Camada](./03-intra-and-inter-layer-parallelism.md)