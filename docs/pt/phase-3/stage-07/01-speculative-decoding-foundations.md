# 01. Fundamentos de *Speculative Decoding*

[Índice do Estágio 7](./README.md) | [Próximo: Arquiteturas de *Drafting*](./02-drafting-architectures.md) | [Syllabus Completo](../../syllabus.md)

Gerar texto um pedaço de palavra por vez deixa os chips de IA modernos em grande parte ociosos esperando pela memória, em vez de fazer contas. Este guia explica como uma etapa rápida de "chute" pareada com uma única etapa paralela de "verificação" acelera a geração sem alterar o comportamento matemático exato da saída.

---

## Conceitos e Terminologia Principais

Antes de mergulhar nas equações e algoritmos, aqui estão todos os termos, conceitos de hardware e primitivas matemáticas usados neste documento, ordenados dos blocos construtivos fundamentais aos específicos de *speculative decoding*:

* ***Token* e Vocabulário ($\mathcal{V}$):** Um ***token*** é uma pequena unidade de texto (uma palavra, subpalavra ou sinal de pontuação) processada por um modelo de linguagem. O **vocabulário** $\mathcal{V}$ é o dicionário fixo e finito de todos os *tokens* possíveis que o modelo reconhece.
* ***Large Language Model* (*LLM*) e Camadas *Transformer* ($L$):** Uma rede neural treinada para prever o próximo *token* em uma sequência, construída como uma pilha de $L$ blocos sequenciais de processamento chamados **camadas *Transformer***.
* **Parâmetros e Pesos do Modelo ($W$):** Os valores numéricos aprendidos dentro de uma rede neural (ex.: 70B = 70 bilhões de números) que governam como os *tokens* de entrada são transformados em predições.
* **Formatos de Ponto Flutuante (*FP32*, *FP16*, *BF16*):** Formas padrão de representar números decimais na memória do computador. ***FP32*** (32 bits, 4 bytes por número) oferece alta precisão numérica. ***FP16*** (16 bits, 2 bytes) e ***BF16*** (*Brain Float 16*, 2 bytes) usam metade da memória e executam mais rápido em chips de IA, embora com menor precisão.
* **GPU, *High-Bandwidth Memory* (*HBM* / *HBM3*) e Largura de Banda:** Uma **GPU** (*Graphics Processing Unit*) é um chip construído para matemática massivamente paralela (como a NVIDIA H100 SXM5). ***HBM*** (ex.: *HBM3*) é uma memória ultrarrápida empilhada diretamente ao lado do processador da GPU; **largura de banda** (*bandwidth*, medida em TB/s, terabytes por segundo) é a taxa máxima na qual os dados podem viajar da *HBM* para os núcleos de computação.
* ***FLOPs* e *Tensor Cores* (*TFLOP/s*):** Um ***FLOP*** (*Floating-Point Operation*) é um cálculo aritmético (ex.: uma multiplicação ou adição). ***Tensor Cores*** são circuitos de hardware especializados em GPUs modernas que executam milhares de operações matriciais simultaneamente, medidos em ***TFLOP/s*** (trilhões de *FLOPs* por segundo).
* ***Batch Size* ($B$) e Ativações:** ***Batch size*** $B$ é o número de requisições independentes de usuários processadas juntas em uma única passagem da GPU. **Ativações** (*activations*) são os vetores intermediários temporários computados para cada *token* conforme ele passa pelas camadas do modelo.
* ***GEMV* vs. *GEMM*:** ***GEMV*** (*General Matrix-Vector Multiplication*) multiplica uma matriz de pesos 2D por um único vetor 1D (ocorre ao processar 1 *token* por requisição). ***GEMM*** (*General Matrix-Matrix Multiplication*) multiplica duas matrizes 2D entre si (ocorre ao processar múltiplos *tokens* em paralelo).
* **Intensidade Aritmética ($I$), Modelo *Roofline* e *Ridge Point* ($I_{\text{ridge}}$):** **Intensidade aritmética** (*arithmetic intensity*) é o número de operações matemáticas realizadas por byte de dado buscado da memória ($\text{FLOPs/byte}$). O **modelo *Roofline*** é um arcabouço analítico que mostra se uma operação é ***memory-bandwidth-bound*** (limitada por largura de banda de memória, onde os núcleos ficam ociosos esperando dados da *HBM*) ou ***compute-bound*** (limitada pela velocidade de pico dos *Tensor Cores*). O ***ridge point*** ($I_{\text{ridge}}$) é a intensidade aritmética exata onde a largura de banda de memória e a capacidade de computação se equilibram.
* **Decodificação Autorregressiva (*Decode*) e *Wall-Clock Latency*:** A **decodificação autorregressiva** (*autoregressive decoding*) gera texto um *token* por vez: cada *token* recém-produzido é anexado à entrada para prever o próximo *token*. ***Wall-clock latency*** é o tempo real decorrido no relógio necessário para concluir uma operação.
* ***Logits*, *Softmax* e Distribuição de Probabilidade ($p(x)$):** ***Logits*** são as pontuações brutas e não normalizadas que um modelo emite para cada *token* em $\mathcal{V}$. A função ***softmax*** converte *logits* em uma **distribuição de probabilidade** válida (valores entre $0$ e $1$ que somam $1$).
* ***KV Cache*, *Causal Attention Mask*, *FlashAttention* e *PagedAttention*:** Na atenção do *Transformer*, cada *token* produz vetores *Key* ($K$) e *Value* ($V$). O ***KV cache*** armazena vetores $K$ e $V$ passados na memória da GPU para que não sejam recomputados a cada passo. Uma ***causal attention mask*** impede que um *token* dê atenção a *tokens* futuros. ***FlashAttention*** e ***PagedAttention*** são algoritmos de atenção em GPU que fazem *tiling* da matemática para velocidade e gerenciam a memória do *KV cache* em blocos de tamanho fixo (*pages*), permitindo *rollback* limpo quando *tokens* de *draft* são descartados.
* ***Greedy Decoding* vs. Amostragem Estocástica (*Temperature* $T$, *Top-$k$*, *Top-$p$*):** ***Greedy decoding*** ($T = 0$) seleciona deterministicamente o único *token* de maior probabilidade ($\arg\max$). A **amostragem estocástica** (*stochastic sampling*) sorteia aleatoriamente um *token* da distribuição de probabilidade, opcionalmente remodelada por **temperatura** $T$ (controla a aleatoriedade), ***top-$k$*** (mantém apenas os $k$ *tokens* mais prováveis), ***top-$p$* / *nucleus sampling*** (mantém o menor conjunto de *tokens* de topo cujas probabilidades somam $p$) ou máscaras de gramática.
* ***Speculative Decoding*, Modelo *Draft* ($M_q$), Modelo *Target* ($M_p$) e Comprimento de Especulação ($\gamma$):** O ***speculative decoding*** usa um **modelo *draft*** pequeno e rápido ($M_q$) para propor $\gamma$ (**comprimento de especulação**, *speculation length*) *tokens* futuros candidatos, e então executa o grande **modelo *target*** ($M_p$) uma única vez em paralelo sobre todas as $\gamma + 1$ posições — convertendo $\gamma$ *GEMVs* lentas em 1 *GEMM* rápida sem alterar a distribuição final de saída.
* ***Modified Rejection Sampling*, Taxa de Aceitação ($\alpha$), Distribuição Residual e *Bonus Token*:** O ***modified rejection sampling*** aceita cada *token* de *draft* $x_i$ com probabilidade $\min(1, p_i(x_i)/q_i(x_i))$. Na rejeição, todos os *tokens* de *draft* posteriores e suas entradas no *KV cache* são descartados, e um *token* substituto é sorteado da **distribuição residual** $\text{norm}(\max(0, p_i - q_i))$. Se todos os $\gamma$ *tokens* de *draft* forem aceitos, a passagem do *target* produz um ***bonus token*** gratuito de $p_{\gamma+1}$. A **taxa de aceitação** (*acceptance rate*, $\alpha$) é a probabilidade média de um passo de *draft* ser aceito.
* **Distância de Variação Total ($\text{TV}(p, q)$), Tentativas de *Bernoulli* e Série Geométrica:** A **Distância de Variação Total** (*Total Variation Distance*, $\frac{1}{2}\sum_y |p(y) - q(y)|$) mede a divergência entre duas distribuições de probabilidade $p$ e $q$. Tratar aceitações de passos como **tentativas i.i.d. *Bernoulli*($\alpha$)** independentes (lançamentos de moeda independentes com probabilidade de sucesso $\alpha$) produz uma **série geométrica truncada** para os *tokens* esperados por rodada.
* **Razão de Custo *Draft-to-Target* ($c$) e Concorrência / *Throughput*:** $c = T_{\text{draft}}(1) / T_{\text{target}}(1)$ é o tempo real (*wall-clock*) de um passo de *draft* dividido por um passo de *target*. **Concorrência** (*concurrency*) é o número de requisições simultâneas (maior *batch size* $B$), e ***throughput*** é o total de *tokens* gerados por segundo entre todas as requisições.

---

## 1. O Gargalo de *Decode* *Memory-Bound* e a Verificação Paralela

### 1.1 Por que o *Decode* Autorregressivo Subutiliza o Silício

Durante a geração autorregressiva com *batch size* $B = 1$ (ou $B$ pequeno), gerar um único *token* exige executar um *forward pass* completo através de todas as $L$ camadas *Transformer* para $1$ vetor de *query* por sequência. Em termos de PyTorch, cada camada `nn.Linear(d_in, d_out)` multiplica um tensor de ativação de formato `[1, d_in]` por uma matriz de pesos $W$ de formato `[d_in, d_out]`. Matematicamente e fisicamente, isto é uma **multiplicação matriz-vetor (*GEMV*)** em vez de uma multiplicação matriz-matriz (*GEMM*).

Por que uma *GEMV* é tão lenta em uma GPU moderna? Os *Tensor Cores* de uma GPU conseguem realizar centenas de trilhões de multiplicações-adições por segundo, mas somente se os números já estiverem nos registradores rápidos *on-chip*. Antes que qualquer matemática possa acontecer, a GPU precisa transmitir via *streaming* a matriz de pesos $W$ inteira da ***HBM*** (a memória principal *off-chip* da GPU) através do barramento de memória. Em $B = 1$, cada número de peso lido da *HBM* é usado para apenas **uma** multiplicação-adição antes de ser descartado.

Considere uma GPU H100 SXM5 servindo um modelo denso de 70B parâmetros em *BF16* ($2\text{ bytes/param}$, totalizando $140\text{ GB}$ de pesos):
* **Computação de Pico *BF16* em *Tensor Core* da H100:** $989\text{ TFLOP/s}$ ($9.89 \times 10^{14}\text{ FLOP/s}$)
* **Largura de Banda de Pico *HBM3* da H100:** $3.35\text{ TB/s}$ ($3.35 \times 10^{12}\text{ bytes/s}$)
* ***Ridge Point* do Hardware:**
  $$I_{\text{ridge}} = \frac{989 \times 10^{12}\text{ FLOP/s}}{3.35 \times 10^{12}\text{ bytes/s}} \approx 295.2\text{ FLOPs/byte}$$

Para uma única camada linear com *batch size* $B$:
* **Bytes movidos da *HBM* (assumindo que $W$ domina as ativações):** $2 \cdot d_{\text{in}} \cdot d_{\text{out}}\text{ bytes}$
* ***FLOPs* executados:** $2 \cdot B \cdot d_{\text{in}} \cdot d_{\text{out}}\text{ FLOPs}$
* **Intensidade Aritmética ($I$):**
  $$I(B) = \frac{2 \cdot B \cdot d_{\text{in}} \cdot d_{\text{out}}}{2 \cdot d_{\text{in}} \cdot d_{\text{out}}} = B\text{ FLOPs/byte}$$

Em $B = 1$, $I(1) = 1\text{ FLOP/byte}$, o que está **295x abaixo** do *ridge point* da H100. Mais de **99,6% da capacidade computacional dos *Tensor Cores* fica completamente ociosa** esperando buscas de pesos na *HBM*. Mesmo em $B = 16$, $I(16) = 16\text{ FLOPs/byte}$, permanecendo profundamente *memory-bandwidth-bound*.

### 1.2 Transformando $K$ *GEMVs* Seriais em 1 Passagem de Verificação Paralela

O *insight* central do ***Speculative Decoding*** (Leviathan et al., 2023; Chen et al., 2023) é que **verificar** $K = \gamma + 1$ *tokens* em paralelo tem quase exatamente a **mesma *wall-clock latency*** que **gerar** $1$ *token*, desde que $B \cdot (\gamma + 1) \ll I_{\text{ridge}}$.

Suponha que um mecanismo rápido (o modelo ***draft*** $M_q$) proponha $\gamma$ *tokens* futuros candidatos $x_1, x_2, \dots, x_\gamma$ dado o prefixo $x_{\le 0}$. Em vez de chamar o pesado modelo ***target*** $M_p$ $\gamma$ vezes em série, concatenamos o último *token* aceito $x_0$ e os $\gamma$ *tokens* de *draft* em uma única sequência de entrada de comprimento $\gamma + 1$:
$$[x_0, x_1, x_2, \dots, x_\gamma]$$

Se você já treinou *Transformers* em PyTorch, isto é idêntico ao ***teacher-forced training***: em vez de alimentar um *token* por vez, você passa uma minisequência de $\gamma + 1$ *tokens* em uma única chamada `model(tokens)` e aplica uma ***causal attention mask*** (uma máscara triangular inferior) de modo que a posição $i$ possa dar atenção a todos os *tokens* históricos no *KV cache* $x_{<0}$ mais os *tokens* candidatos $x_0 \dots x_i$, mas nunca aos *tokens* candidatos futuros $x_{i+1} \dots x_\gamma$:
1. O modelo *target* lê seus pesos $W$ da *HBM* **uma vez** (não $\gamma + 1$ vezes) e reutiliza esses pesos carregados entre todos os $\gamma + 1$ vetores de *tokens* nos registradores *on-chip*.
2. Todas as $\gamma + 1$ representações de *tokens* viajam pelas camadas juntas como uma pequena matriz 2D de formato `[B * (gamma + 1), d_model]`, transformando *GEMVs* em uma pequena *GEMM*.
3. Em um único *forward pass*, o modelo *target* produz $\gamma + 1$ vetores de *logits* e distribuições de probabilidade simultaneamente:
   $$p_1(\cdot) = P_{M_p}(\cdot \mid x_{\le 0}), \quad p_2(\cdot) = P_{M_p}(\cdot \mid x_{\le 0}, x_1), \quad \dots, \quad p_{\gamma+1}(\cdot) = P_{M_p}(\cdot \mid x_{\le 0}, x_1, \dots, x_\gamma)$$

Como o tráfego de pesos da *HBM* é invariante ($W$ é carregado uma vez) e a computação extra da *GEMM* nas ativações é absorvida pelos *Tensor Cores* que de outra forma estariam ociosos, o tempo da passagem de verificação do *target* $T_{\text{verify}}(\gamma + 1)$ satisfaz:
$$T_{\text{verify}}(\gamma + 1) \approx T_{\text{target}}(1) \quad \text{para } B(\gamma + 1) \lesssim 64\text{--}128$$

> [!NOTE]
> **Por que o Tempo de Verificação Não É Estritamente Constante:** Dois componentes escalam linearmente com $\gamma + 1$: (1) **leituras de *KV cache*** dentro da atenção (impacto mínimo para $\gamma \le 8$ quando o comprimento de contexto $S \gg \gamma$, já que o mesmo *KV cache* histórico é lido uma vez por cabeça e reutilizado entre as $\gamma + 1$ *queries* via *tiling* do *FlashAttention*/*PagedAttention*), e (2) ***FLOPs* da *GEMM***, que eventualmente atingem o *ridge point* do *Roofline* quando $B(\gamma + 1)$ cresce demais.

---

## 2. Algoritmo de *Modified Rejection Sampling*

### 2.1 Por que a Verificação *Greedy* Falha para Amostragem Estocástica

Se a decodificação for estritamente ***greedy*** ($T = 0$), a verificação é trivial: aceite o maior prefixo em que $x_i = \arg\max p_i(\cdot)$, e substitua a primeira incompatibilidade por $\arg\max p_i(\cdot)$.

Contudo, a inferência de *LLM* em produção frequentemente usa **amostragem estocástica** (temperatura $T > 0$, *top-$k$*, *top-$p$* / *nucleus sampling*). Exigir igualdade exata de *token* $x_i = \text{sample}(p_i)$ rejeitaria *tokens* válidos de alta probabilidade e colapsaria o *throughput*, enquanto aceitar ingenuamente *tokens* de *draft* sempre que $q(x) > 0$ corromperia a distribuição *target* $p(x)$ em $q(x)$.

O *speculative decoding* resolve isso via ***modified rejection sampling*** (também conhecido como *speculative sampling*), que garante **preservação exata e sem perdas** da distribuição *target* $p(x)$ para cada posição de *token*.

A intuição é direta:
* Sempre que o modelo *draft* **subprediz** um *token* ($q(x) < p(x)$), devemos **sempre aceitá-lo** se proposto ($\min(1, p(x)/q(x)) = 1$), e compensar a massa de probabilidade faltante $p(x) - q(x)$ mais tarde quando outro *token* for rejeitado.
* Sempre que o modelo *draft* **superprediz** um *token* ($q(x) > p(x)$), devemos **às vezes rejeitá-lo** — aceitando apenas uma fração $p(x)/q(x)$ das vezes — para que a probabilidade total de emitir $x$ seja igual a $q(x) \cdot (p(x)/q(x)) = p(x)$ e nunca exceda $p(x)$.
* Sempre que uma rejeição acontece, reamostramos um *token* substituto da **distribuição residual** $\text{norm}(\max(0, p - q))$, que coloca massa de probabilidade *exclusivamente* nos *tokens* que o modelo *draft* subpredisse. A intuição é simples:
* Se o modelo *target* gosta do *token* proposto $x_i$ **pelo menos tanto** quanto o modelo *draft* ($p_i(x_i) \ge q_i(x_i)$), sempre aceitamos $x_i$ (probabilidade de aceitação $1$).
* Se o modelo *draft* foi **superconfiante** em $x_i$ ($q_i(x_i) > p_i(x_i)$), aceitamos $x_i$ apenas com probabilidade $p_i(x_i) / q_i(x_i)$ para aparar a sobreamostragem do *draft*, e sempre que rejeitamos, sorteamos um substituto da **distribuição residual** — que desloca massa de probabilidade para os *tokens* onde o modelo *target* estava *sub-representado* ($p_i(x) > q_i(x)$).

### 2.2 Algoritmo Passo a Passo

Dado o prefixo atual $c$, a sequência de *draft* $(x_1, \dots, x_\gamma)$ gerada autorregressivamente com distribuições *draft* $q_1, \dots, q_\gamma$, e distribuições *target* paralelas $p_1, \dots, p_{\gamma+1}$:

Para cada passo $i = 1, \dots, \gamma$:
1. **Calcular razão de aceitação:** Sejam $p_i(x_i)$ e $q_i(x_i)$ as probabilidades *target* e *draft* atribuídas ao *token* proposto $x_i$ sobre o vocabulário $\mathcal{V}$.
2. **Sortear amostra uniforme:** Amostre $r_i \sim \text{Uniform}(0, 1)$.
3. **Aceitar ou Rejeitar:**
   * **Se $r_i \le \min\left(1, \frac{p_i(x_i)}{q_i(x_i)}\right)$:** **Aceite** $x_i$. Anexe $x_i$ à saída e prossiga para $i + 1$.
   * **Senão ($r_i > \frac{p_i(x_i)}{q_i(x_i)}$):** **Rejeite** $x_i$ (e descarte todos os *tokens* de *draft* subsequentes $x_{i+1}, \dots, x_\gamma$, bem como suas entradas não confirmadas no *KV cache* do *target*).
     * Construa a **distribuição residual** $p'_i(x)$ sobre $\mathcal{V}$:
       $$p'_i(x) = \text{norm}\left(\max\big(0,\, p_i(x) - q_i(x)\big)\right) = \frac{\max\big(0,\, p_i(x) - q_i(x)\big)}{\sum_{y \in \mathcal{V}} \max\big(0,\, p_i(y) - q_i(y)\big)}$$
     * Reamostre um *token* substituto $x'_i \sim p'_i(\cdot)$, anexe $x'_i$ e **encerre** a verificação para esta rodada.
4. **Todos os $\gamma$ *tokens* aceitos (*Bonus Token*):**
   * Se todos $x_1, \dots, x_\gamma$ forem aceitos, o modelo *target* *já* computou $p_{\gamma+1}(\cdot) = P_{M_p}(\cdot \mid c, x_1, \dots, x_\gamma)$ na mesma passagem de verificação!
   * Amostre um ***bonus token*** $x_{\gamma+1} \sim p_{\gamma+1}(\cdot)$ diretamente, produzindo $\gamma + 1$ *tokens* aceitos em uma única rodada.

### 2.3 Implementação Exata de Referência

```python
import torch
import torch.nn.functional as F

def speculative_verify_step(
    draft_tokens: torch.Tensor,   # [gamma], int64
    draft_probs: torch.Tensor,    # [gamma, V], float32 (após temp/top-k/top-p)
    target_probs: torch.Tensor,   # [gamma + 1, V], float32 (após mesmas transformações)
) -> tuple[list[int], int]:
    """
    Executa modified rejection sampling sem perdas para um elemento do batch.
    Retorna (accepted_tokens, num_draft_accepted).
    """
    gamma = draft_tokens.shape[0]
    accepted: list[int] = []
    num_draft_accepted = 0

    for i in range(gamma):
        tok = int(draft_tokens[i].item())
        p_x = target_probs[i, tok].item()
        q_x = draft_probs[i, tok].item()

        # Probabilidade de aceitação: min(1, p(x)/q(x)); seguro se q_x == 0
        accept_prob = 1.0 if q_x == 0.0 else min(1.0, p_x / q_x)
        r = torch.rand((), device=target_probs.device).item()

        if r <= accept_prob:
            accepted.append(tok)
            num_draft_accepted += 1
        else:
            # Distribuição residual: norm(max(0, p - q))
            residual = torch.clamp(target_probs[i] - draft_probs[i], min=0.0)
            res_sum = residual.sum()
            if res_sum > 0.0:
                residual = residual / res_sum
                resampled = int(torch.multinomial(residual, num_samples=1).item())
            else:
                # Fallback numérico quando p == q em toda parte sob arredondamento fp
                resampled = int(torch.multinomial(target_probs[i], num_samples=1).item())
            accepted.append(resampled)
            return accepted, num_draft_accepted

    # Todos os gamma tokens aceitos -> amostra (gamma + 1)-ésimo bonus token gratuito
    bonus_tok = int(torch.multinomial(target_probs[gamma], num_samples=1).item())
    accepted.append(bonus_tok)
    return accepted, num_draft_accepted
```

### 2.4 Nuances Críticas e Casos de Borda

1. **Simetria no Processamento de *Logits*:** Se temperatura $T$, `top_k`, `top_p` ou máscaras de gramática forem aplicadas a $M_p$, a **distribuição *target* transformada exata** $p_i(x)$ deve ser usada no *rejection sampling*. Aplicar temperatura/top-$p$ a $q_i(x)$ também aumenta o alinhamento ($\alpha$ maior) sem nunca comprometer a exatidão — porque a exatidão depende *apenas* de $p_i(x)$ ser a distribuição *target* desejada.
2. **Estabilidade Numérica ($q_i(x) = 0$):** Se $x_i$ foi genuinamente amostrado de $q_i$, então $q_i(x_i) > 0$. Entretanto, em aritmética *FP16*/*BF16* ou após *bugs* de truncamento de *top-$p$*, $q_i(x_i)$ pode sofrer *underflow* para $0$. Sempre compute probabilidades e `residual = max(0, p - q)` em ***FP32***.
3. **Progresso Garantido:** Toda rodada emite **pelo menos 1 *token*** (mesmo se $x_1$ for rejeitado imediatamente, $x'_1$ é reamostrado de $p'_1$ e emitido) e **no máximo $\gamma + 1$ *tokens***.
4. ***Rollback* do *KV Cache*:** Durante a verificação de $[x_0, x_1, \dots, x_\gamma]$, o modelo *target* escreve entradas de *KV* para as posições $\text{pos}_0, \text{pos}_0 + 1, \dots, \text{pos}_0 + \gamma$. Pense no *KV cache* como um buffer pré-alocado em PyTorch `k_cache[:, :max_len, :]` pareado com um cursor inteiro `seq_len` que marca quantos *tokens* são válidos no momento. Fazer *rollback* não exige zerar memória da GPU; ele simplesmente decrementa `seq_len` de volta para a última posição aceita para que passos futuros sobrescrevam os *slots* da cauda rejeitada (ou, no *PagedAttention*, decrementa contadores de referência e libera quaisquer blocos físicos de memória que pertençam exclusivamente ao sufixo rejeitado). Especificamente, se $x_k$ for o primeiro *token* rejeitado ($1 \le k \le \gamma$), apenas $x_0, \dots, x_{k-1}$ são *tokens* de prefixo válidos; entradas de *KV* para $x_k, \dots, x_\gamma$ devem ser descartadas, e $x'_k$ será alimentado como o $x_0$ da próxima rodada. Note que, mesmo se todos os $\gamma$ *tokens* forem aceitos, a entrada de *KV* para $x_\gamma$ *foi* computada durante a verificação, enquanto o *bonus token* $x_{\gamma+1}$ ainda não teve sua entrada de *KV* computada — logo $x_{\gamma+1}$ se torna o $x_0$ da próxima rodada!

---

## 3. Prova Matemática de Preservação sem Perdas da Distribuição

**Teorema:** Sejam $p(x)$ e $q(x)$ distribuições de probabilidade discretas arbitrárias sobre o vocabulário finito $\mathcal{V}$. Sob o procedimento de *modified rejection sampling*, a probabilidade marginal $P(X = x)$ de emitir o *token* $x \in \mathcal{V}$ na posição $i$ é **identicamente igual a $p(x)$**.

### Prova

Um *token* $x \in \mathcal{V}$ pode ser emitido na posição $i$ por meio de **dois eventos mutuamente exclusivos**:
* **Evento $A_x$:** O modelo *draft* propõe $x$ (probabilidade $q(x)$), e o verificador o **aceita** (probabilidade $\min\left(1, \frac{p(x)}{q(x)}\right)$).
* **Evento $R_x$:** O modelo *draft* propõe *algum* *token* $y \in \mathcal{V}$, o verificador **rejeita** $y$, e a reamostragem subsequente de $p'(x) = \text{norm}(\max(0, p(x) - q(x)))$ produz $x$.

Portanto, pela lei da probabilidade total:
$$P(X = x) = P(A_x) + P(R_x) = P(\text{aceito } x) + P(\text{rejeitado}) \cdot P(\text{reamostrado } x \mid \text{rejeitado})$$

#### Passo 1: Probabilidade de Aceitação $P(A_x)$
Se $q(x) = 0$, o *draft* nunca propõe $x$, logo $P(A_x) = 0 = \min(p(x), q(x))$.
Se $q(x) > 0$:
$$P(A_x) = q(x) \cdot \min\left(1, \frac{p(x)}{q(x)}\right) = \min\big(q(x),\, p(x)\big)$$

#### Passo 2: Probabilidade Total de Rejeição $\beta_{\text{rej}}$
A probabilidade de que a proposta *draft* $y \sim q$ seja aceita sobre todo $y \in \mathcal{V}$ é:
$$P(\text{aceito}) = \sum_{y \in \mathcal{V}} P(A_y) = \sum_{y \in \mathcal{V}} \min\big(p(y),\, q(y)\big)$$

Assim, a probabilidade total de rejeição é:
$$P(\text{rejeitado}) = 1 - \sum_{y \in \mathcal{V}} \min\big(p(y),\, q(y)\big)$$

Observe a identidade algébrica para quaisquer números reais $p(y), q(y)$:
$$p(y) - \min\big(p(y),\, q(y)\big) = \max\big(0,\, p(y) - q(y)\big)$$

Como $\sum_{y \in \mathcal{V}} p(y) = 1$, podemos substituir $1 = \sum_{y \in \mathcal{V}} p(y)$:
$$P(\text{rejeitado}) = \sum_{y \in \mathcal{V}} p(y) - \sum_{y \in \mathcal{V}} \min\big(p(y),\, q(y)\big) = \sum_{y \in \mathcal{V}} \max\big(0,\, p(y) - q(y)\big)$$

Isto prova que o denominador normalizador $Z = \sum_{y \in \mathcal{V}} \max(0, p(y) - q(y))$ da distribuição residual $p'(x)$ é **identicamente igual a $P(\text{rejeitado})$** (que é igual à Distância de Variação Total $\text{TV}(p, q) = \frac{1}{2}\sum_y |p(y) - q(y)|$).

#### Passo 3: Probabilidade de Rejeição + Reamostragem $P(R_x)$
Se $P(\text{rejeitado}) = 0$, então $p(y) = q(y)$ em toda parte, nenhuma rejeição ocorre, e $P(X = x) = \min(p(x), q(x)) = p(x)$.

Se $P(\text{rejeitado}) > 0$:
$$P(R_x) = P(\text{rejeitado}) \cdot p'(x) = P(\text{rejeitado}) \cdot \frac{\max\big(0,\, p(x) - q(x)\big)}{P(\text{rejeitado})} = \max\big(0,\, p(x) - q(x)\big)$$

#### Passo 4: Combinando Ambos os Casos
Somando os dois eventos mutuamente exclusivos:
$$P(X = x) = \min\big(p(x),\, q(x)\big) + \max\big(0,\, p(x) - q(x)\big)$$

Considere os dois casos exaustivos para qualquer $x \in \mathcal{V}$:
* **Caso 1 ($p(x) \le q(x)$):**
  $$\min\big(p(x),\, q(x)\big) = p(x), \qquad \max\big(0,\, p(x) - q(x)\big) = 0 \implies P(X = x) = p(x)$$
* **Caso 2 ($p(x) > q(x)$):**
  $$\min\big(p(x),\, q(x)\big) = q(x), \qquad \max\big(0,\, p(x) - q(x)\big) = p(x) - q(x) \implies P(X = x) = q(x) + p(x) - q(x) = p(x)$$

Em ambos os casos, $P(X = x) = p(x)$ para todo $x \in \mathcal{V}$. Além disso, se todos os $\gamma$ *tokens* de *draft* forem aceitos, o *bonus token* é amostrado diretamente de $p_{\gamma+1}(\cdot)$, que trivialmente possui distribuição $p_{\gamma+1}$. Por indução sobre as posições de *token* $t = 1, 2, \dots, T$, a distribuição conjunta sobre toda a sequência gerada $P(x_1, \dots, x_T)$ corresponde ao modelo *target* autorregressivo **exatamente**. $\blacksquare$

---

## 4. *Speedup* Esperado e Comprimento Ótimo de Especulação $\gamma^*$

### 4.1 Taxa de Aceitação Esperada $\alpha$

Defina a **probabilidade de aceitação em passo único** $\alpha$ (em média sobre os prefixos $c$):
$$\alpha = \mathbb{E}_{c}\Big[ P(\text{aceitar no passo } i \mid c) \Big] = \mathbb{E}_{c}\left[ \sum_{x \in \mathcal{V}} \min\big(p(x \mid c),\, q(x \mid c)\big) \right] = 1 - \mathbb{E}_c\big[\text{TV}(p, q)\big]$$

Note que $\alpha \in [0, 1]$ é estritamente determinado pela distância de Variação Total entre as distribuições *draft* e *target*. Para modelos *draft* bem alinhados (ex.: `Llama-3.2-1B` fazendo *draft* para `Llama-3.1-70B`, ou *EAGLE-2*), $\alpha$ tipicamente varia de $0.65$ a $0.88$ dependendo da entropia da tarefa (maior em código/texto estruturado/sumarização, menor em escrita criativa).

### 4.2 *Tokens* Esperados Gerados por Rodada de Verificação

Faça a suposição simplificadora padrão (Leviathan et al., 2023) de que os eventos de aceitação de *token* $A_1, A_2, \dots, A_\gamma$ dentro de uma rodada são tentativas i.i.d. *Bernoulli*($\alpha$). Seja $N \in \{1, 2, \dots, \gamma + 1\}$ o número de *tokens* emitidos em uma rodada especulativa:
* $N = 1$ se $x_1$ for rejeitado (prob. $1 - \alpha$).
* $N = k$ (para $1 \le k \le \gamma$) se $x_1, \dots, x_{k-1}$ forem aceitos e $x_k$ for rejeitado (prob. $\alpha^{k-1}(1 - \alpha)$).
* $N = \gamma + 1$ se todos os $\gamma$ *tokens* de *draft* forem aceitos, produzindo $\gamma$ *tokens* de *draft* mais $1$ *bonus token* (prob. $\alpha^\gamma$).

O número esperado de *tokens* emitidos por rodada é uma série geométrica truncada:
$$\mathbb{E}[N] = \sum_{k=1}^{\gamma} k \cdot \alpha^{k-1}(1 - \alpha) + (\gamma + 1)\alpha^\gamma$$

Expandindo a soma usando $P(N \ge k) = \alpha^{k-1}$ para $k = 1, \dots, \gamma + 1$:
$$\mathbb{E}[N] = \sum_{k=1}^{\gamma+1} P(N \ge k) = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \quad (\text{para } \alpha < 1)$$
(E $\mathbb{E}[N] = \gamma + 1$ quando $\alpha = 1$.)

**Verificação de sanidade com números:**
* Se $\alpha = 0.8$ e $\gamma = 5$: $\mathbb{E}[N] = \frac{1 - 0.8^6}{1 - 0.8} = \frac{1 - 0.262144}{0.2} \approx 3.69\text{ tokens/rodada}$.
* Conforme $\gamma \to \infty$, $\mathbb{E}[N] \to \frac{1}{1 - \alpha}$ (ex.: no máximo $5.0$ *tokens*/rodada para $\alpha = 0.8$, porque uma eventual rejeição encerra a cadeia).

### 4.3 Modelo de Custo *Wall-Clock* e *Speedup* Esperado

Seja $T_{\text{target}}(1)$ o tempo real (*wall-clock*) de um *forward pass* autorregressivo padrão do *target*. Defina a **razão de custo *draft-to-target*** $c$:
$$c = \frac{T_{\text{draft}}(1)}{T_{\text{target}}(1)}$$
(Por exemplo, um modelo *draft* 1B vs. um modelo *target* 70B dá $c \approx \frac{1}{70} \approx 0.014$ teoricamente, ou $c \approx 0.03\text{--}0.08$ na prática após *overhead* de Python/lançamento de *kernels*.)

Uma rodada especulativa executa:
1. $\gamma$ *forward passes* seriais de *draft*: $\gamma \cdot c \cdot T_{\text{target}}(1)$.
2. $1$ passagem paralela de verificação do *target* de $\gamma + 1$ *tokens*: $T_{\text{verify}}(\gamma + 1) = \tau(\gamma) \cdot T_{\text{target}}(1)$, onde $\tau(\gamma) \approx 1$ no regime *memory-bound*.

Assim, o tempo real de uma rodada é:
$$T_{\text{round}} = \big(\gamma c + \tau(\gamma)\big) \cdot T_{\text{target}}(1)$$

Na decodificação *memory-bound* padrão ($\tau(\gamma) \approx 1$), o ***speedup* esperado em *wall-clock*** $S(\alpha, \gamma, c)$ sobre a decodificação base do *target* é:
$$S(\alpha, \gamma, c) = \frac{\mathbb{E}[N] \cdot T_{\text{target}}(1)}{T_{\text{round}}} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha)(\gamma c + 1)}$$

#### Exemplo Numérico
Suponha $\alpha = 0.80$, $c = 0.05$ e $\gamma = 5$:
$$S = \frac{1 - 0.8^6}{(1 - 0.8)(5 \times 0.05 + 1)} = \frac{3.689}{1.25} \approx \mathbf{2.95\times}$$

Se em vez disso superespecularmos com $\gamma = 20$ (mesmos $\alpha = 0.80, c = 0.05$):
$$S = \frac{1 - 0.8^{21}}{0.2 \times (20 \times 0.05 + 1)} = \frac{4.954}{2.00} \approx 2.48\times \quad (\text{mais lento!})$$

### 4.4 Derivando o Comprimento Ótimo de Especulação $\gamma^*$ e o Colapso por *Batch Size*

Por que $\gamma = 20$ teve desempenho pior que $\gamma = 5$? Porque o numerador $1 - \alpha^{\gamma+1}$ satura exponencialmente em direção a $1$, enquanto o denominador $\gamma c + 1$ cresce linearmente sem limites.

Tratando $\gamma$ como contínuo e diferenciando $\ln S(\gamma)$ em relação a $\gamma$:
$$\frac{d}{d\gamma} \ln S(\gamma) = \frac{-\alpha^{\gamma+1} \ln \alpha}{1 - \alpha^{\gamma+1}} - \frac{c}{\gamma c + 1} = 0$$

No ótimo $\gamma^*$:
$$\alpha^{\gamma^* + 1} \left( c - (\gamma^* c + 1)\ln \alpha \right) = c$$

Na prática, como $\gamma \in \mathbb{Z}^+$ é pequeno ($2 \le \gamma \le 12$), os *serving engines* avaliam $S(\alpha, \gamma, c)$ diretamente ou adaptam $\gamma$ dinamicamente com base nas taxas de aceitação móveis (ex.: aumentando $\gamma$ em $1$ quando todos os $\gamma$ *tokens* são aceitos, e diminuindo $\gamma$ quando rejeições acontecem cedo).

#### Por que *Batch Size* Alto $B$ Encolhe o *Speedup* Especulativo
Ao servir com *batch size* grande $B$ (ex.: $B = 64$ ou $128$), $\tau(\gamma)$ **não é mais $\approx 1$**:
* Em $B = 64$ e $\gamma = 5$, a passagem de verificação do *target* processa $B(\gamma + 1) = 384$ *tokens* simultaneamente — empurrando o modelo *target* além do *ridge point* do *Roofline* da GPU ($295\text{ FLOPs/byte}$ na H100) para o **regime *compute-bound***!
* Uma vez *compute-bound*, $\tau(\gamma)$ escala linearmente com $\gamma + 1$: $\tau(\gamma) \approx \frac{B(\gamma+1)}{I_{\text{ridge}}}$.
* Pior: cada *token* rejeitado desperdiça *FLOPs* que poderiam ter computado *tokens* úteis para outras requisições. Consequentemente, o *speculative decoding* entrega ***speedup* máximo ($2\times\text{--}3.5\times$) em *batch sizes* baixos a médios ($B \le 16\text{--}32$)** e diminui — ou até degrada o *throughput* — em *batch sizes* saturados e *compute-bound*, a menos que $c \ll 1$ e $\alpha > 0.85$.

---

## 5. Fluxo de Controle e Linha do Tempo de Execução

### 5.1 Laço de Decisão Especulativo *Verify-and-Rollback*

```mermaid
flowchart TD
    Start["Iniciar Passo de Decode (Comprimento do Prefixo L_ctx)"] --> DraftLoop["Fase de Draft: Propor gamma tokens x_1..x_gamma com probs q_1..q_gamma"]
    DraftLoop --> Verify["Target Parallel Verify: 1 Forward Pass em x_0..x_gamma -> p_1..p_gamma+1"]
    Verify --> InitIdx["Definir i = 1, accepted = vazio"]
    InitIdx --> CheckBound{"i <= gamma ?"}
    CheckBound -- "Sim" --> DrawR["Sortear r ~ Uniform(0, 1) e ratio = min(1, p_i(x_i) / q_i(x_i))"]
    DrawR --> AcceptCond{"r <= ratio ?"}
    AcceptCond -- "Sim (Aceitar)" --> AppendTok["Anexar x_i a accepted; i = i + 1"]
    AppendTok --> CheckBound
    AcceptCond -- "Não (Rejeitar em i)" --> Resample["Calcular residual p_res = norm(max(0, p_i - q_i)); Amostrar x'_i ~ p_res"]
    Resample --> Rollback["KV Cache Rollback: Manter slots L_ctx + (i - 1); Descartar slots i..gamma"]
    Rollback --> EmitPartial["Emitir accepted + x'_i; Próximo x_0 = x'_i"]
    CheckBound -- "Não (Todos os gamma aceitos)" --> Bonus["Amostrar Bonus Token x_gamma+1 ~ p_gamma+1"]
    Bonus --> KeepKV["Manter slots KV do Target até L_ctx + gamma"]
    KeepKV --> EmitAll["Emitir accepted + x_gamma+1; Próximo x_0 = x_gamma+1"]
    EmitPartial --> Done["Atualizar Comprimento do Prefixo e Checar EOS/Max Tokens"]
    EmitAll --> Done
```

### 5.2 Sequência de Interação *Draft-Verify-Rollback*

```mermaid
sequenceDiagram
    participant Sched as "Inference Scheduler"
    participant Draft as "Draft Model M_q"
    participant Target as "Target Model M_p"
    participant KV as "Paged KV Cache"

    Sched->>Draft: Propor gamma=4 tokens a partir de x_0
    activate Draft
    Note over Draft: 4 passos seriais leves (x_1, x_2, x_3, x_4)
    Draft-->>Sched: Retornar tokens [x_1, x_2, x_3, x_4] e probs [q_1..q_4]
    deactivate Draft

    Sched->>Target: Verificação paralela [x_0, x_1, x_2, x_3, x_4] (1 forward pass em batch)
    activate Target
    Target->>KV: Ler KV histórico + Escrever KV candidato para pos..pos+4
    KV-->>Target: Contexto de atenção carregado uma vez
    Target-->>Sched: Retornar logits/probs [p_1, p_2, p_3, p_4, p_5]
    deactivate Target

    Note over Sched: Laço de Rejection Sampling
    Note over Sched: i=1: r_1 <= min(1, p_1/q_1) -> Aceitar x_1
    Note over Sched: i=2: r_2 <= min(1, p_2/q_2) -> Aceitar x_2
    Note over Sched: i=3: r_3 > min(1, p_3/q_3) -> Rejeitar x_3 (descartar x_4)
    Note over Sched: Reamostrar x'_3 de norm(max(0, p_3 - q_3))

    Sched->>KV: Rollback dos ponteiros KV de Target e Draft para pos + 2 (liberar blocos x_3, x_4)
    Sched-->>Sched: Emitir [x_1, x_2, x'_3] e definir próximo x_0 = x'_3
```

---

## 6. Principais Conclusões e Modos de Falha

| Modo de Falha / Armadilha | Causa Raiz | Mitigação |
| :--- | :--- | :--- |
| **Desvio silencioso de distribuição** | Computar $p_i(x)$ antes de aplicar temperatura/máscara *top-$p$*, ou estado aleatório incompatível / *underflow* *FP16* em $p_i - q_i$ | Aplicar processadores de *logits* idênticos antes de computar $p_i$; converter probabilidades para ***FP32*** antes da subtração e normalização |
| **Desaceleração da especulação em alta concorrência** | A passagem do *target* atinge o regime *compute-bound* quando $B(\gamma + 1) > I_{\text{ridge}}$ | Desabilitar dinamicamente ou encolher $\gamma \to 0$ quando a contagem de *tokens* do *batch* exceder o limiar do *ridge* do hardware |
| **Divergência do *KV cache* do *draft*** | O modelo *draft* perde o *token* reamostrado $x'_k$ ou pula *tokens* rejeitados sem retroceder seu próprio estado *KV* | Sincronizar o *rollback* de *KV* do *draft* para `L_ctx + num_accepted` e alimentar *tokens* aceitos + reamostrado como entradas de atualização do *draft* |
| **Incompatibilidade de vocabulário / *tokenizer*** | *Tokenizers* *draft* e *target* dividem *strings* de forma diferente (ex.: diferenças de *byte fallback*) | Exigir vocabulário/*tokenizer* compartilhado exato (ou usar *drafting* da mesma família / cabeças *EAGLE* / *Medusa*; ver Tópico 2) |

---

[Índice do Estágio 7](./README.md) | [Próximo: Arquiteturas de *Drafting*](./02-drafting-architectures.md) | [Syllabus Completo](../../syllabus.md)