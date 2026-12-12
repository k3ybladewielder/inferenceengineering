# 03. Memória de Atenção e Contextos Longos

[← 02. Matemática do KV Cache](./02-kv-cache-mathematics.md) | [Visão Geral do Estágio 3](./README.md) | [Próximo: 04. Arquiteturas Mixture-of-Experts →](./04-mixture-of-experts-architectures.md)

Lidar com *prompts* de dezenas ou centenas de milhares de *tokens* esbarra em duas paredes de memória distintas: as tabelas temporárias de pontuação criadas dentro da Atenção durante o processamento do *prompt*, e o *buffer* de histórico em crescimento contínuo durante a geração de *tokens*. Este documento explica a matemática exata por trás de ambos os gargalos e os algoritmos — *tiling*, *online softmax*, escalonamento de posição e janelas deslizantes — que tornam viável a inferência de contexto longo.

---

## Conceitos e Terminologia Central

Cada conceito abaixo é ordenado de modo que definições posteriores dependam apenas das anteriores:

* ***Token*, Comprimento de Sequência ($N$ ou $S$) e *Batch Size* ($B$):** Um *token* é a unidade básica de texto; $N$ (ou $S$) é o número de *tokens* em uma sequência; $B$ é o número de sequências processadas juntas.
* ***Self-Attention* ($Q, K, V$, $d_{\text{head}}$), Máscara Causal ($M_{\text{causal}}$) e *Softmax*:** Cada cabeça de atenção multiplica matrizes *Query* ($Q$) e *Key* ($K$) para obter pontuações brutas $S = QK^T / \sqrt{d_{\text{head}}}$, aplica uma **máscara causal** $M_{\text{causal}}$ (definindo posições futuras $j > i$ como $-\infty$), aplica *softmax* (convertendo pontuações em pesos positivos que somam $1$) e multiplica por *Value* ($V$) para produzir a saída $O = PV$.
* **Notação Assintótica ($O(\cdot)$, $\Theta(\cdot)$) e Complexidade Quadrática ($O(N^2)$):** $O(N^2)$ significa que a memória ou computação cresce com o quadrado do comprimento da sequência $N$ (dobrar $N$ quadruplica o custo); $\Theta(\cdot)$ denota limites justos superior e inferior de crescimento.
* **HBM (*High Bandwidth Memory*, ex.: HBM3), VRAM e OOM:** **HBM** é a memória principal fora do chip da GPU (**VRAM**, ex.: 80 GB em uma H100). Excedê-la causa uma falha **OOM (*Out-of-Memory*)**.
* **SRAM (*On-Chip Shared Memory*) e SM (*Streaming Multiprocessor*):** Memória minúscula e ultrarrápida construída diretamente dentro de cada bloco de computação da GPU (**SM**, ex.: ~228 KB por SM na H100).
* ***Kernel* de GPU, GEMM e *Kernel Fusion*:** Um *kernel* é uma função lançada na GPU. **GEMM** é *General Matrix-Matrix Multiplication*. ***Kernel fusion*** mescla múltiplos passos consecutivos em um único *kernel* para que resultados intermediários permaneçam na SRAM em vez de viajar de ida e volta para a HBM.
* ***Tiling* e FlashAttention:** ***Tiling*** divide $Q, K, V$ em pequenos blocos ($B_r, B_c$) que cabem dentro da SRAM. **FlashAttention** usa *tiling* para computar atenção exata usando apenas $O(N)$ de memória HBM em vez de $O(N^2)$.
* ***Online Softmax*:** Um método em *streaming* que computa o *softmax* exato em uma única passagem sobre blocos $K, V$ rastreando um máximo corrente por linha $m_i$ e reescalando somas parciais anteriores com $\alpha = \exp(m_i^{(j-1)} - m_i^{(j)})$.
* **RoPE (*Rotary Position Embedding*), Frequência ($\theta_i$), Comprimento de Onda ($\lambda_i$) e *Perplexity*:** **RoPE** codifica a posição do *token* $m$ rotacionando pares de dimensões do vetor pelo ângulo $m\theta_i$, onde $\theta_i$ é a **frequência** de rotação e $\lambda_i = 2\pi / \theta_i$ é seu **comprimento de onda** (*tokens* por rotação completa de $2\pi$). ***Perplexity*** mede o erro de predição do modelo no texto (menor é melhor; um pico súbito significa que a qualidade colapsou).
* **Escalonamento RoPE ($L_{\text{train}}$, $s = L_{\text{target}} / L_{\text{train}}$): Linear PI, NTK-Aware e YaRN:** Métodos para estender um modelo além de seu comprimento de treinamento $L_{\text{train}}$ por um fator $s$:
  * ***Linear Position Interpolation* (PI):** Divide posições por $s$ para comprimi-las em $[0, L_{\text{train}}]$.
  * **Escalonamento *NTK-Aware*:** Aumenta a base RoPE $\theta_{\text{base}}$ para que dimensões de rotação rápida (locais) fiquem intactas enquanto dimensões de rotação lenta (longo alcance) se esticam.
  * **YaRN (*Yet another RoPE extensioN*):** Mistura o escalonamento entre bandas de frequência por comprimento de onda ("NTK por partes") e ajusta a **temperatura** de atenção $t$ para manter as pontuações nítidas em contextos longos.
* ***Prefill*, *Decode*, TTFT, *KV Cache* e Ativações:** *Prefill* processa todos os $N$ *tokens* do *prompt* em paralelo (definindo **TTFT**, *Time to First Token*); *Decode* gera 1 *token* por passo enquanto lê o *KV Cache* (vetores $K, V$ salvos para *tokens* passados). **Ativações** são tensores temporários por camada (como *buffers* $d_{\text{ffn}}$ da **SwiGLU MLP**) descartados após cada camada.
* ***Preemption*, *KV Eviction* e *CPU Offloading*:** Ações de contingência do motor quando *KV Caches* concorrentes excedem a VRAM: pausar requisições (*preemption*), descartar seus blocos KV em cache (*eviction*) ou copiá-los para a RAM mais lenta da CPU (*offloading*).
* ***Sliding Window Attention* (SWA), *Ring Buffer* e Campo Receptivo (*Receptive Field*):** **SWA** restringe cada *token* a atender apenas aos $W$ *tokens* mais recentes usando um *ring buffer* circular de tamanho fixo. Através de $L$ camadas empilhadas, a informação ainda se propaga por um **campo receptivo** de $L \times W$ *tokens*.
* ***Attention Sinks* (StreamingLLM) e *Token* `<bos>`:** Como pesos *softmax* precisam somar $1$, cabeças despejam massa de probabilidade não utilizada nos primeiros *tokens* (como `<bos>`, o *token* de início de sequência), chamados de *attention sinks*. Fixar $k_{\text{sink}}$ *tokens* iniciais junto à janela deslizante evita colapso de qualidade em fluxos longos.

---

## 1. Complexidade Quadrática $O(N^2)$ da Atenção vs. Linearização de Memória

Durante o *Prefill* (ou treinamento), a *Self-Attention* recebe matrizes $Q, K, V \in \mathbb{R}^{N \times d_{\text{head}}}$ por cabeça (para comprimento de sequência $N$) e computa:

$$S = \frac{Q K^T}{\sqrt{d_{\text{head}}}} \in \mathbb{R}^{N \times N}, \qquad P = \text{softmax}(S + M_{\text{causal}}) \in \mathbb{R}^{N \times N}, \qquad O = P V \in \mathbb{R}^{N \times d_{\text{head}}}$$

No PyTorch padrão (`scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_h); P = torch.softmax(scores + mask, dim=-1); O = P @ V`), cada linha lança um *kernel* de GPU separado que lê entradas da **HBM** (VRAM fora do chip) e escreve o tensor intermediário completo de volta na HBM. Isso cria **dois gargalos quadráticos distintos** conforme o comprimento da sequência $N$ cresce:

1. **Computação Quadrática ($O(N^2 d)$ FLOPs):**
   * $Q K^T$ exige $2 N^2 d_{\text{head}}$ FLOPs por cabeça.
   * $P V$ exige $2 N^2 d_{\text{head}}$ FLOPs por cabeça.
   * Com mascaramento causal (pulando o triângulo superior onde $j > i$), os FLOPs exatos de atenção através de $B$ sequências e $n_q$ cabeças são:
     $$\text{FLOPs}_{\text{causal\_attn}} \approx 2 \cdot B \cdot n_q \cdot N^2 \cdot d_{\text{head}}$$
   * Mesmo com algoritmos de memória $O(N)$, a **computação exata da atenção permanece $O(N^2)$** (motivo pelo qual o TTFT do *Prefill* escala quadraticamente uma vez que $N$ fica muito grande, ex.: $128\text{k}\to 1\text{M}$).

2. **Materialização Quadrática de Memória na HBM ($O(N^2)$ Bytes):**
   * A atenção padrão ("ingênua") executa três *kernels* separados, forçando a GPU a alocar e escrever duas matrizes de pontuação massivas `[B, n_q, N, N]` na HBM mesmo que a saída final $O$ seja apenas `[B, n_q, N, d_head]`:
     1. GEMM escreve $S \in \mathbb{R}^{B \times n_q \times N \times N}$ na HBM.
     2. *Softmax* lê $S$ da HBM e escreve $P \in \mathbb{R}^{B \times n_q \times N \times N}$ na HBM.
     3. GEMM lê $P$ e $V$ da HBM e escreve $O$ na HBM.
   * Veja a pegada de memória na HBM ao materializar $S$ e $P$ para **uma única camada** do Llama-3 8B ($n_q = 32$, BF16 = 2 bytes, $B = 1$):
     $$\text{Bytes}(S) = 1 \times 32 \times N^2 \times 2 = 64 N^2\text{ bytes}$$
     * Em $N = 8.192$: $64 \times 8192^2 = 4{,}00\text{ GiB}$ ($4{,}29\text{ GB}$) apenas para $S$ (mais $4{,}00\text{ GiB}$ para $P$ = **$8{,}0\text{ GiB}$**)!
     * Em $N = 32.768$: $64 \times 32768^2 = 64{,}00\text{ GiB}$ ($68{,}72\text{ GB}$) só para $S$ (**OOM instantâneo em uma H100 de 80 GB**)!
     * Em $N = 131.072$: $64 \times 131072^2 = \mathbf{1.024\text{ GiB}\ (1{,}10\text{ TB})}$ por camada!

### 1.1 Linearização de Memória ($O(N)$) via *Tiling* e *Online Softmax*

O **FlashAttention** (Dao et al., 2022/2023) elimina completamente a alocação $O(N^2)$ na HBM, reduzindo a memória HBM da atenção para **$O(N)$** enquanto computa a saída matemática **exata** da atenção (zero aproximação).

Ele realiza isso fusionando $QK^T$, mascaramento, *softmax* e $PV$ em um **único *kernel* de GPU** que particiona $Q$ em blocos de linha de tamanho $B_r$ e $K, V$ em blocos de coluna de tamanho $B_c$ dentro da **SRAM *on-chip*** rápida (*Shared Memory*, ~228 KB/SM na H100) — nunca escrevendo $S$ ou $P$ na HBM.

Por que não podíamos simplesmente dividir `torch.softmax` em *tiles* ingenuamente? Porque o *softmax* padrão exige duas passagens sobre uma linha inteira de comprimento $N$: primeiro para encontrar o máximo global da linha $m = \max_j(s_j)$ (para estabilidade numérica de modo que `exp` nunca dê *overflow*) e o denominador global $\ell = \sum_j e^{s_j - m}$, e segundo para dividir cada $e^{s_j - m}$ por $\ell$ antes de multiplicar por $V_j$. O ***Online Softmax*** (Milakov & Gimelshein, 2018) resolve isso transformando o *softmax* em uma recorrência em *streaming* de passagem única sobre blocos $K, V$ $j = 1, \dots, T_c$: sempre que um novo *tile* produz um máximo maior $m_i^{(j)}$, simplesmente multiplicamos nossa soma previamente acumulada $\ell_i^{(j-1)}$ e a saída $O_i^{(j-1)}$ pelo fator de correção exato $\alpha = \exp(m_i^{(j-1)} - m_i^{(j)})$ para reescalá-las para o referencial do novo máximo.

Para um dado *tile* de $Q$ $Q_i \in \mathbb{R}^{B_r \times d_h}$, inicialize o estado corrente em registradores/SRAM:
$$m_i^{(0)} = -\infty, \qquad \ell_i^{(0)} = 0, \qquad O_i^{(0)} = 0$$

Para cada bloco $K_j, V_j \in \mathbb{R}^{B_c \times d_h}$ carregado na SRAM:
1. Compute o *tile* de pontuação local em SRAM/*Tensor Cores*: $S_{i,j} = Q_i K_j^T / \sqrt{d_h}$ (aplique a máscara causal).
2. Compute o máximo de linha local do bloco: $\tilde{m}_{i,j} = \text{rowmax}(S_{i,j})$.
3. Atualize o máximo corrente global: $m_i^{(j)} = \max\!\left(m_i^{(j-1)},\; \tilde{m}_{i,j}\right)$.
4. Compute exponenciais locais não normalizadas: $\tilde{P}_{i,j} = \exp\!\left(S_{i,j} - m_i^{(j)}\right)$ e soma de linha local $\tilde{\ell}_{i,j} = \text{rowsum}(\tilde{P}_{i,j})$.
5. Reescale o denominador anterior e o acumulador usando o fator de correção $\alpha = \exp\!\left(m_i^{(j-1)} - m_i^{(j)}\right)$:
   $$\ell_i^{(j)} = \alpha \cdot \ell_i^{(j-1)} + \tilde{\ell}_{i,j}$$
   $$O_i^{(j)} = \text{diag}(\alpha) \cdot O_i^{(j-1)} + \tilde{P}_{i,j} V_j$$

Após o bloco final $K_{T_c}, V_{T_c}$, normalize uma vez e escreva $O_i = \text{diag}(\ell_i^{(T_c)})^{-1} O_i^{(T_c)}$ de volta para a HBM.

**Complexidade Resultante:**
* **Pegada de Memória na HBM:** $O(N \cdot d_{\text{head}})$ para $Q, K, V, O$ mais $O(N)$ para estatísticas *log-sum-exp* se necessário — completamente independente de $N^2$!
* **Tráfego de E/S na HBM:** Cai de $\Theta(N d + N^2)$ leituras/escritas para $\Theta\!\left(\frac{N^2 d^2}{M_{\text{SRAM}}}\right)$ leituras (já que *tiles* $K, V$ fluem pela SRAM sem idas e vindas de $S, P$ pela HBM), entregando acelerações de tempo real de $3\times\text{--}9\times$ junto com memória $O(N)$.

```mermaid
flowchart LR
    subgraph Naive["Atenção Ingênua: O(N^2) HBM"]
        N1["HBM: Ler Q, K"] --> N2["Computar S = Q K^T"]
        N2 --> N3["HBM ESCREVER S (N x N)"]
        N3 --> N4["HBM LER S -> Softmax -> HBM ESCREVER P (N x N)"]
        N4 --> N5["HBM LER P, V -> O = P V -> HBM ESCREVER O"]
    end

    subgraph Tiled["FlashAttention Online Softmax em Tiles: O(N) HBM"]
        T1["HBM: Carregar bloco Q_i para SRAM"] --> T2["Loop j: Transmitir blocos K_j, V_j para SRAM"]
        T2 --> T3["SRAM: S_ij = Q_i K_j^T"]
        T3 --> T4["SRAM: Atualizar max corrente m_i, soma l_i, reescalar O_i"]
        T4 -->|"Próximo tile K_j, V_j"| T2
        T4 -->|"Todos os tiles concluídos"| T5["HBM ESCREVER O_i final normalizado (N x d)"]
    end
```

---

## 2. Escalonamento RoPE para Extrapolação de Contexto Longo

*LLMs* modernos (Llama, Mistral, Qwen, DeepSeek) codificam posições de *tokens* via ***Rotary Position Embeddings* (RoPE)** em vez de tabelas absolutas de posição aprendidas. Para um subespaço 2D $(x_{2i}, x_{2i+1})$ na posição de *token* $m$, o RoPE rotaciona o vetor pelo ângulo $m \theta_i$:

$$R_{\Theta, m}^{(i)} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix} \begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix}, \qquad \theta_i = \theta_{\text{base}}^{-2i / d_{\text{head}}}$$

onde $i \in \{0, 1, \dots, d_{\text{head}}/2 - 1\}$ e $\theta_{\text{base}}$ é tipicamente $10.000$ (Llama-2) ou $500.000$ (Llama-3) ou $1.000.000$ (Qwen2.5).

### Por que a Extrapolação Falha Além de $L_{\text{train}}$
Pense em cada par 2D $(x_{2i}, x_{2i+1})$ no RoPE como o ponteiro de um relógio girando à velocidade angular $\theta_i$. Dimensões de índice baixo ($i = 0, 1, \dots$) giram rapidamente como um ponteiro de segundos, completando muitas rotações completas de $2\pi$ dentro de um *prompt* curto para que o modelo consiga distinguir *tokens* adjacentes.
* Dimensões de índice alto ($i \approx d_{\text{head}}/2$) têm frequências muito pequenas $\theta_i$ (comprimentos de onda longos $\lambda_i = 2\pi / \theta_i \gg L_{\text{train}}$) — elas giram como um ponteiro de horas. Durante o pré-treinamento até $L_{\text{train}}$ (ex.: $4.096$), essas dimensões rotacionaram apenas por um arco estreito $[0, L_{\text{train}} \theta_i]$ — nunca experimentaram ciclos completos de $2\pi$.
* Avaliar em $m > L_{\text{train}}$ empurra essas dimensões de movimento lento para ângulos de fase nunca vistos, fazendo os produtos escalares da atenção divergirem e a *perplexity* explodir imediatamente após $L_{\text{train}}$.

Três métodos matemáticos de escalonamento estendem o comprimento de contexto por um fator $s = L_{\text{target}} / L_{\text{train}}$:

| Método | Transformação Matemática | Intuição Física e *Trade-offs* |
| :--- | :--- | :--- |
| ***Linear Position Interpolation* (PI)** | $m' = \frac{m}{s} \iff \theta'_i = \frac{\theta_i}{s}$ | Comprime todas as posições uniformemente em $[0, L_{\text{train}}]$. Corrige a extrapolação de baixa frequência, **mas** encolhe a separação de fase das dimensões de alta frequência ($i \approx 0$), amontoando *tokens* adjacentes e degradando a atenção local fina a menos que passe por *fine-tuning* pesado. |
| **Escalonamento *NTK-Aware*** | $\theta'_{\text{base}} = \theta_{\text{base}} \cdot s^{\frac{d}{d - 2}}$ | Aumenta a base RoPE em vez de escalar $m$ linearmente. Componentes de alta frequência ($i=0, \theta'_0 = 1$) permanecem **intactos**, preservando a ordem local dos *tokens*, enquanto componentes de baixa frequência ($i \approx d/2$) diminuem em $\approx s^{-1}$, evitando extrapolação. |
| **YaRN (*Yet another RoPE extensioN*)** | Interpolação por banda de frequência $\gamma(r_i)$ + Temperatura de Atenção $t$ | Reconhece que o NTK ainda comprime levemente as frequências médias. Divide dimensões pela razão de comprimento de onda $r_i = L_{\text{train}} / \lambda_i$ ("NTK-by-parts"): deixa altas frequências sem escala ($\gamma=1$), interpola linearmente baixas frequências ($\gamma=0$) e mistura suavemente frequências médias. Adiciona escalonamento de temperatura de *logits* $\sqrt{1/t} = 0{,}1 \ln(s) + 1$ antes do *softmax* para contrabalançar a dispersão de entropia em contextos mais longos. |

*(No Llama-3.1, a Meta usa uma variante de YaRN/NTK-by-parts com $\theta_{\text{base}} = 500.000$, $s = 8$ para estender $8\text{k} \to 128\text{k}$ de forma limpa; o DeepSeek-V3 aplica YaRN em suas chaves RoPE desacopladas $k_t^R$ com ajuste de temperatura de logits $m_{\text{scale}}$.)*

---

## 3. Por que o *KV Cache* Domina a Memória de Ativações Durante o *Decode* de Contexto Longo

Durante o ***Prefill*** de $N$ *tokens*, ativações transientes ($X, \text{intermediários de MLP } 3 \times N \times d_{\text{ffn}}$) são grandes porque $M = N$, embora o FlashAttention mantenha os intermediários de atenção em $O(N)$.

Durante o ***Decode***, porém, o modelo processa apenas $M = B$ *tokens* por passo ($1$ *token* por sequência). Compare os dois consumidores de memória na VRAM durante o *Decode* para **Llama-3 8B ($B = 8, S = 65.536$, BF16)**:
1. **Memória Instantânea de Ativações da Camada:**
   * Estado oculto de entrada/saída: $8 \times 1 \times 4096 \times 2\text{ B} = 64\text{ KiB}$.
   * Maior tensor transiente (intermediário SwiGLU $d_{\text{ffn}} = 14336$): $8 \times 1 \times 14336 \times 2\text{ B} = 224\text{ KiB}$.
   * *Buffer* total instantâneo de ativações de *decode*: **$< 5\text{ MiB}$** (reutilizado camada a camada).
2. **Memória Persistente do *KV Cache*:**
   * $8 \times 65.536 \times 128\text{ KiB/tok} = \mathbf{64{,}00\text{ GiB}\ (68{,}72\text{ GB})}$!

O *KV Cache* é mais de **13.000x maior** do que os tensores instantâneos de ativação durante o *decode* de contexto longo, crescendo estritamente de forma linear como **$O(B \cdot S)$**. Mesmo em uma única requisição ($B=1$), cada turno de uma sessão agêntica ou de programação multi-turno anexa milhares de saídas de ferramentas e arquivos de código ao *KV Cache* até saturar a HBM.

```mermaid
sequenceDiagram
    participant User as "Cliente Agente Multi-Turno"
    participant Engine as "Motor de Inferência"
    participant VRAM as "Pool HBM3 da GPU (Orçamento KV de 60 GiB)"

    Note over VRAM: Llama-3 8B GQA = 128 KiB/token (8192 tok = 1,0 GiB)
    User->>Engine: Turno 1: System Prompt + Base de Código (16k tokens)
    Engine->>VRAM: Alocar blocos KV de 16k (2,0 GiB usado / 58,0 GiB livre)
    Engine-->>User: Turno 1 do Assistente (2k tokens -> 18k total, 2,25 GiB)

    User->>Engine: Turno 2: Saída de Ferramenta + Diff de Repo (46k novos tokens -> 64k total)
    Engine->>VRAM: Alocar blocos KV de 46k (8,0 GiB usado / 52,0 GiB livre)
    Engine-->>User: Turno 2 do Assistente (4k tokens -> 68k total, 8,5 GiB)

    Note over Engine,VRAM: Pico de Carga Concorrente: 7 sessões similares de 68k chegam
    Engine->>VRAM: Tentar manter B = 8 sessões x 68k tokens
    VRAM-->>Engine: Alocado 68,0 GiB > Orçamento KV de 60,0 GiB -> VRAM ESGOTADA!
    Engine->>Engine: Acionar Preemption / KV Eviction / Offloading para RAM da CPU
```

---

## 4. Limitando o Crescimento em Contexto Longo: *Sliding Window Attention* e *Attention Sinks*

Para impedir o crescimento ilimitado $O(B \cdot S)$ do *KV Cache* em cargas de trabalho de *streaming* ou contexto ultralongo, dois mecanismos complementares são utilizados:

### 4.1 *Sliding Window Attention* (SWA)
* **Mecanismo:** Usado no Mistral 7B ($W = 4096$), Gemma-2/3 (alternando camadas locais SWA e globais) e Longformer. Cada *token* na posição $t$ atende **apenas** aos $W$ *tokens* mais recentes $[t - W + 1, t]$.
* **Limite de Memória:** Como *tokens* mais antigos que $t - W$ nunca mais são consultados por camadas ou passos subsequentes, o *KV Cache* por camada SWA é implementado como um ***ring buffer*** de tamanho fixo de comprimento $W$:
  $$\text{KV Cache por Camada SWA} = O(B \cdot W) \quad (\text{constante em relação a } S \text{ para } S > W)$$
* **Campo Receptivo Empilhado:** Através de $L$ camadas Transformer empilhadas, a informação ainda se propaga para trás a uma taxa de $W$ *tokens* por camada, rendendo um campo receptivo efetivo teórico de **$L \times W$** *tokens* (ex.: $32 \times 4096 = 131.072$ *tokens* para o Mistral 7B), embora a fidelidade decaia para recuperação exata literal além de $W$.
* **Padrão Híbrido Global + SWA:** Modelos como Gemma-2/3 e Command-A alternam por exemplo 5 camadas SWA locais ($W = 512\text{--}4096$) com 1 camada global de contexto completo, cortando a pegada total do *KV Cache* em $4\times\text{--}6\times$ enquanto mantêm recuperação exata do tipo *needle-in-a-haystack*.

### 4.2 *Attention Sinks* (StreamingLLM)
Uma política ingênua de despejo por janela deslizante em um modelo treinado com atenção causal completa falha catastroficamente assim que o *token* $0$ (tipicamente `<bos>` ou os primeiros *tokens*) é despejado da janela: a *perplexity* dispara de $\sim 5$ para $> 1000$.

**Por que *Attention Sinks* Ocorrem (Xiao et al., 2023):**
O *softmax* exige que pesos de atenção sobre as chaves $1 \dots t$ somem estritamente para $1{,}0$: $\sum_{j=1}^t P_{t,j} = 1$. Sempre que uma cabeça não encontra correspondência semântica relevante no contexto atual (uma cabeça *"no-op"*), ela ainda precisa despejar sua massa de probabilidade em algum lugar. Como os *tokens* iniciais ($j \in \{0, 1, 2, 3\}$) são visíveis a **todo** *token* subsequente no pré-treinamento causal, o modelo aprende a empurrar pontuações de viés massivas para esses *tokens* iniciais para agirem como um coletor de lixo de probabilidade — frequentemente recebendo $>50\%\text{--}90\%$ do peso total da atenção *softmax* apesar de carregarem conteúdo semântico mínimo.

* **Modo de Falha do Despejo Ingênuo:** Se o *token* $0$ for despejado uma vez que $t > W$, o denominador $\sum e^{s_j}$ cai bruscamente, redistribuindo a massa *"no-op"* por *tokens* de conteúdo aleatórios dentro da janela e corrompendo o fluxo residual de cada camada.
* **A Solução do *Attention Sink*:** Mantenha os primeiros $k_{\text{sink}}$ *tokens* iniciais (tipicamente $k_{\text{sink}} = 4$) fixados permanentemente no *KV Cache*, mais a janela deslizante mais recente de $W$ *tokens* (atribuindo posições RoPE relativas $[0, 1, \dots, k_{\text{sink}}+W-1]$ às entradas em cache em vez de suas posições absolutas no fluxo, para que o RoPE nunca extrapole):
  $$\text{Índices KV em Cache no passo } t = \{0, 1, \dots, k_{\text{sink}}-1\} \;\cup\; \{t - W + 1, \dots, t\}$$
  Isso mantém a memória estritamente constante em $O(B \cdot (k_{\text{sink}} + W))$ enquanto sustenta *perplexity* estável ao longo de $4\text{M}+$ *tokens* em *streaming*.

---

**Navegação:** [← 02. Matemática do KV Cache](./02-kv-cache-mathematics.md) | [Visão Geral do Estágio 3](./README.md) | [Próximo: 04. Arquiteturas Mixture-of-Experts →](./04-mixture-of-experts-architectures.md)
