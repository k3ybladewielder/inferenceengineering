# 04 — *Constrained Decoding* e Saídas Estruturadas

[Anterior: 03 — Arquiteturas de *Engines*](./03-engine-architectures.md) | [Visão Geral do Estágio 4](./README.md) | [Próximo: 05 — *Logit Masking* e *Jump-Forward Decoding*](./05-logit-masking-and-jump-forward-decoding.md)

---

Instruir um modelo de linguagem via *prompt* para "retornar apenas JSON válido" sempre deixa uma pequena chance de erros de sintaxe que quebram *pipelines* de software *downstream*. Este módulo explica como os *serving engines* embutem reconhecedores de gramáticas formais diretamente na geração de *tokens* para garantir saídas estruturadas 100% válidas.

## Conceitos e Terminologia

Todos os termos de linguagens formais, *tokenization* e *constrained decoding* usados neste módulo são definidos abaixo em ordem de dependência:

* **Vocabulário ($V$) e *Token* ($t \in V$):** O **vocabulário** é o dicionário fixo de todos os fragmentos de texto (***tokens***, tipicamente $|V| \approx 32{,}000\text{–}152{,}000$) que um modelo pode emitir.
* ***BPE* (*Byte-Pair Encoding*), *SentencePiece* e *Byte-Fallback UTF-8*:** ***BPE*** e ***SentencePiece*** são métodos de *tokenization* de subpalavras que fundem sequências frequentes de caracteres em únicos *tokens* multi-caractere ($s_t = c_1 \dots c_m$). O ***Byte-fallback BPE*** representa caracteres ***UTF-8*** raros ou multi-byte (ex.: `é` = `0xC3 0xA9`) como *tokens* individuais de *bytes* brutos (`0x00..0xFF`).
* ***TTFT*, *KV Cache* e `<EOS>` (`EOS_TOKEN_ID`):** ***TTFT*** (*Time To First Token*) é a espera até o primeiro *token* de saída; o ***KV Cache*** armazena o histórico de atenção; **`<EOS>`** (*End-of-Sequence*) é o *token* de parada que encerra a geração.
* **Contratos Estruturados (*Pydantic*, *JSON Schema*, `$ref`, *SQL*, *XML*, *DSL*, *AST*):** ***Pydantic*** e ***JSON Schema*** definem tipos de dados e campos exatos (com **`$ref`** habilitando objetos aninhados recursivos). ***SQL***, ***XML*** e ***DSLs*** (*Domain-Specific Languages*) são linguagens de sintaxe formal; uma ***AST*** (*Abstract Syntax Tree*) é a estrutura em árvore hierárquica de código/dados analisados (*parsed*).
* ***Constrained Decoding* e *Logit Masking* ($-\infty$):** ***Constrained decoding*** restringe quais *tokens* $V_{\text{valid}} \subseteq V$ o modelo tem permissão de escolher a cada passo, definindo as pontuações brutas (**logits**) de *tokens* inválidos como $-\infty$ antes da amostragem.
* **Hierarquia de Chomsky (*Type 3 Regular* vs. *Type 2 Context-Free*):** Uma classificação formal de linguagens pela memória necessária para reconhecê-las. ***Type 3 (Regular)*** precisa apenas de memória finita; ***Type 2 (Context-Free)*** permite recursão aninhada ilimitada.
* ***Regex*, *Thompson's Construction*, *NFA*, *Subset Construction* e *DFA* ($M = (Q, \Sigma, \delta, q_0, F)$):** Uma ***Regex*** (*Regular Expression*) define um padrão regular. A ***Thompson's Construction*** converte uma *Regex* em um ***NFA*** (*Nondeterministic Finite Automaton*), e a ***Subset Construction*** converte isso em um ***DFA*** (*Deterministic Finite Automaton*): uma máquina de estados finitos com estados $Q$, alfabeto $\Sigma$, função de transição determinística $\delta: Q \times \Sigma \to Q$, estado inicial $q_0$ e estados de aceitação $F$ (onde `<EOS>` é permitido).
* ***Pumping Lemma*:** Um teorema matemático que prova que *DFAs* de estados finitos não conseguem rastrear profundidade de aninhamento ilimitada (como objetos JSON `{{{...}}}` arbitrários).
* ***CFG*, *EBNF*, *Production Rules*, *Non-Terminals* e *Left-Recursion*:** Uma ***CFG*** (*Context-Free Grammar*, frequentemente escrita em ***EBNF***, *Extended Backus-Naur Form*) é uma tupla $G = (V_{\text{nt}}, \Sigma, R, S)$ de marcadores **não terminais** ($V_{\text{nt}}$), caracteres terminais ($\Sigma$), **regras de produção** ($A \to \alpha$) e símbolo inicial ($S$). ***Left-recursion*** é uma regra cujo símbolo mais à esquerda é ela mesma ($A \to A b$).
* ***PDA* (*Pushdown Automaton*) e *Persistent Stack*:** Um ***PDA*** é uma máquina de estados finitos aumentada com uma **pilha** ilimitada de regras gramaticais ativas para lidar com recursão. Uma ***persistent (copy-on-push) stack*** compartilha *frames* de pilha pais entre hipóteses ramificadas sem cópias completas.
* ***Lexing* vs. *Parsing* e *Earley Parser*:** ***Lexing*** agrupa *bytes* brutos em *tokens* terminais via *DFAs*; ***parsing*** verifica regras estruturais de *CFG*. Um ***Earley parser*** é um *parser* tabular (*chart parser*) geral de *CFGs* que rastreia itens `(rule, dot_pos, origin)` em $O(n^3)$ no pior caso ($O(n)$ em gramáticas não ambíguas).
* **Problema de Alinhamento de Fronteira de *Token* (*Token-Boundary Alignment Problem*):** O risco em que um único *token* *BPE* multi-caractere atravessa múltiplos estados gramaticais em nível de *byte* (ou cruza a fronteira de uma regra), exigindo validação multi-byte completa $\delta^*(q, s_t)$ em vez de verificar apenas o primeiro caractere.
* ***Vocabulary Prefix Trie* e *Pruning*:** Uma árvore que organiza todas as $|V|$ *strings* de *bytes* de *tokens* por prefixo compartilhado, de modo que rejeitar um prefixo de *byte* inválido poda imediatamente subárvores inteiras com milhares de *tokens*.
* ***Bitmask* (`uint32`) e Cópia *H2D*:** Um *array* compacto de *flags* de validade de 1 bit (`1` = permitido, `0` = mascarado) empacotado em inteiros sem sinal de 32 bits (`uint32`) e copiado do *Host* (CPU) para o *Device* (GPU) (**H2D**).
* ***Outlines*, *XGrammar* (*Context-Independent* vs. *Context-Dependent Tokens*) e `llguidance` (*LRU Cache*):** ***Outlines*** pré-computa *bitmasks* completos de *DFA*; ***XGrammar*** pré-computa máscaras para ~99% de *tokens* ***context-independent*** (que permanecem dentro da regra atual do *PDA*) e simula a pilha apenas para <1% de *tokens* ***context-dependent*** (que cruzam fronteiras de regra); **`llguidance`** percorre a *trie* de *tokens* sob demanda com um *Earley parser* e armazena *bitmasks* em um *cache* ***LRU*** (*Least-Recently-Used*).

---

## 1. Por que *Prompt Engineering* Falha em Contratos Determinísticos

Em *pipelines* agênticos, *function calling* e extração de dados estruturados, um LLM precisa emitir sintaxe analisável por máquina (JSON em conformidade com um esquema *Pydantic*, *SQL*, *XML* ou uma *DSL* customizada). Depender apenas de *prompting* ("Retorne APENAS JSON válido") falha matematicamente em escala:

* Mesmo que uma única saída tenha apenas $\epsilon = 0.5\%$ de probabilidade de erro estrutural (uma marcação *markdown* solta ```` ```json ````, uma vírgula sobrando, uma aspa sem *escape* ou uma chave de *enum* alucinada), ao longo de um fluxo multi-agente de 20 passos a probabilidade de pelo menos uma falha de *parse* é:
  $$P(\text{falha}) = 1 - (1 - 0.005)^{20} \approx 9.54\%$$
* *Loops* de retentativa multiplicam o *TTFT*, desperdiçam computação de *KV Cache* e degradam a experiência do usuário.

O ***Constrained Decoding* (Geração Guiada por Gramática)** elimina completamente erros estruturais ao embutir um **reconhecedor de linguagem formal** (*DFA* ou *PDA*/*Earley parser*) dentro do *loop* de amostragem de *tokens*. Antes de amostrar cada *token*, o reconhecedor calcula o subconjunto exato de *tokens* do vocabulário $V_{\text{valid}} \subseteq V$ que mantém o prefixo de saída em uma derivação parcial válida da gramática alvo, garantindo **100% de validade sintática por construção**.

---

## 2. Hierarquia de Linguagens Formais: *Regex*/*DFA* vs. *CFG*/*PDA*

Da teoria de linguagens formais (a Hierarquia de Chomsky), duas classes de linguagens governam a geração estruturada em LLMs:

### 2.1 Linguagens Regulares (Tipo 3): *Regex* $\to$ *NFA* $\to$ *DFA*

Uma ***Regular Expression* (*Regex*)** define uma linguagem regular, conversível via *Thompson's Construction* em um *Nondeterministic Finite Automaton* (*NFA*) e via *Subset Construction* em um ***Deterministic Finite Automaton* (*DFA*)** $M = (Q, \Sigma, \delta, q_0, F)$:
* $Q$: Conjunto finito de estados.
* $\Sigma$: Alfabeto de entrada (*bytes* ASCII/*UTF-8* ou caracteres Unicode).
* $\delta: Q \times \Sigma \to Q$: Função de transição determinística (busca em *array*/*hash* em $O(1)$ por caractere).
* $q_0 \in Q$: Estado inicial; $F \subseteq Q$: Estados de aceitação (onde `<EOS>` é permitido).

**Pontos Fortes:**
* Estado finito limitado $Q$ permite **avanço em tempo de execução em $O(1)$ por *token*** e **pré-computação antecipada completa de máscaras** (`state_id -> allowed_token_ids`).
* Suficiente para *enums*, datas, números de telefone, identificadores e ***JSON Schemas* não recursivos (ou com profundidade limitada)**.

**Limitação Fundamental (*Pumping Lemma*):**
Um *DFA* possui memória finita fixa — em tempo de execução ele rastreia apenas um único inteiro `state_id` de um conjunto fixo de $|Q|$ estados. Para reconhecer delimitadores balanceados de profundidade arbitrária, como objetos JSON aninhados `{"a": {"b": ...}}`, *arrays* aninhados `[[[1]]]`, expressões aritméticas `((1+2)*3)` ou *ASTs* recursivas (`$ref` em *JSON Schema*), um reconhecedor precisaria de um estado distinto para cada profundidade possível de aninhamento (`depth_1`, `depth_2`, ..., `depth_N`). Como $|Q|$ é finito, um *DFA* **não consegue** rastrear profundidade de aninhamento ilimitada; fazer isso exige um contador explícito ou uma pilha.

### 2.2 Linguagens Livres de Contexto (Tipo 2): *CFG* / *EBNF* $\to$ *PDA* / *Earley Parser*

Uma ***Context-Free Grammar* (*CFG*)** — tipicamente expressa em ***Extended Backus-Naur Form* (*EBNF*)** — é uma quádrupla $G = (V_{\text{nt}}, \Sigma, R, S)$ em que regras de produção $A \to \alpha$ permitem recursão autoembutida ($A \Rightarrow^* \dots A \dots$).

Reconhecer *CFGs* arbitrárias exige um ***Pushdown Automaton* (*PDA*)** (uma máquina de estados finitos aumentada com uma **pilha** explícita de símbolos gramaticais) ou algoritmos gerais de *parsing* tabular de *CFGs*:
* ***Earley Parser* (ex.: Lark, `llguidance`):** Mantém um conjunto dinâmico de itens Earley `(rule, dot_pos, origin)` em cada posição de entrada. Lida com **todas** as *CFGs* — incluindo gramáticas ambíguas e *left-recursion* — em $O(n^3)$ no pior caso e $O(n)$ para gramáticas determinísticas não ambíguas.
* ***Persistent Stack PDA* (ex.: *XGrammar*):** Mantém uma pilha de chamadas explícita de não terminais ativos com nós de pilha persistentes *copy-on-push*, de modo que hipóteses de *tokens* ramificadas compartilham prefixos de pilha sem copiar a pilha inteira.

| Propriedade | *Regex* / *DFA* | *CFG* (*EBNF*) / *PDA* / *Earley* |
| :--- | :--- | :--- |
| **Poder Expressivo** | Linguagens regulares (JSON plano / profundidade limitada) | Recursão aninhada arbitrária (JSON completo, SQL, Python, XML) |
| **Representação de Estado** | Inteiro único `state_id` $\in Q$ | Pilha ilimitada / estado tabular de *Earley* |
| **Custo por Passo de Caractere** | Busca em tabela $O(1)$ | $O(1)$ amortizado (LL/LR/*PDA*) até $O(|R|)$ (*Earley*) |
| **Pré-Computação Completa de Máscaras** | Viável para $|Q|$ moderado ($|Q| \times |V|$) | Impossível em geral (infinitos estados de pilha alcançáveis) |

---

## 3. Compilando Esquemas *JSON* / *Pydantic* em Gramáticas

Quando um usuário fornece um modelo *Pydantic* ou um *JSON Schema* OpenAPI, o compilador de *constrained decoding* traduz as restrições do esquema em regras de produção (seja uma *CFG* *EBNF* ou uma *Regex* desenrolada).

### 3.1 Exemplo Concreto de Tradução de Esquema para *EBNF*

Considere este modelo *Pydantic*:

```python
from typing import Literal
from pydantic import BaseModel

class UserAction(BaseModel):
    user_id: int
    role: Literal["admin", "viewer"]
    tags: list[str]
```

Seu *JSON Schema* correspondente impõe:
* `type: "object"` com ordem exata de chaves obrigatórias (a ordenação canônica elimina a explosão combinatória de $k!$ estados por permutação de chaves!),
* `user_id`: inteiro correspondendo a `-?(0|[1-9][0-9]*)`,
* `role`: *enum* fechado `"admin"` ou `"viewer"`,
* `tags`: *array* JSON recursivo de *strings* JSON escapadas.

O compilador emite uma *CFG* *EBNF*:

```ebnf
root      ::= "{" ws "\"user_id\"" ws ":" ws integer "," ws
              "\"role\"" ws ":" ws role_enum "," ws
              "\"tags\"" ws ":" ws string_array ws "}"
role_enum ::= "\"admin\"" | "\"viewer\""
integer   ::= "-"? ("0" | [1-9] [0-9]*)
string_array ::= "[" ws (string (ws "," ws string)*)? ws "]"
string    ::= "\"" ([^"\\] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}))* "\""
ws        ::= [ \t\n\r]*
```

**Otimização de Engenharia — Ordenação Fixa de Chaves:**
Como objetos JSON formalmente permitem chaves em qualquer ordem, suportar permutações arbitrárias de $K$ chaves cria $K!$ estados em um *DFA* (para $K=10$, $10! = 3{,}628{,}800$ estados!). Compiladores de produção (*Outlines*, *XGrammar*, OpenAI Structured Outputs) impõem a ordem declarada de propriedades do esquema (com *flags* opcionais de presença para campos não obrigatórios), mantendo o crescimento de estados linear $O(K)$ em vez de $O(K!)$.

---

## 4. O Problema de Alinhamento de Fronteira de *Token* (O Risco Central de Sistemas)

Um desenvolvedor ingênuo implementando *constrained decoding* pergunta: *"No estado gramatical $q$, quais caracteres são válidos? Permita todos os tokens que começam com esses caracteres."* **Isso está fatalmente quebrado.**

### 4.1 Por que Gramáticas de Caracteres e *Tokens* *BPE* Divergem

Gramáticas formais definem transições sobre **caracteres únicos ou *bytes* *UTF-8*** ($c \in \Sigma_{\text{char}}$), enquanto LLMs geram ***tokens* de subpalavras de comprimento variável** $t \in V$ ($|V| \approx 32{,}000\text{–}152{,}000$) produzidos por *Byte-Pair Encoding* (*BPE*) ou *SentencePiece*. No PyTorch, a `LM Head` pontua IDs inteiros de *tokens* `0..|V|-1`, e cada ID de *token* $t$ decodifica (`tokenizer.decode([t])`) para uma *string* multi-caractere $s_t = c_1 c_2 \dots c_m$ ($m \ge 1$).

Três modos concretos de falha ocorrem quando *tokens* cruzam fronteiras de estados gramaticais:

1. ***Tokens* Estruturais Multi-Caractere Atravessando Múltiplos Estados:**
   Suponha que a saída JSON até agora seja `{"role` e a gramática espere em seguida `"`, depois `:`, depois espaço em branco, depois `"`.
   Nos vocabulários *BPE* do Llama-3 / GPT-4o, `": "` é um **único *token*** (`m = 3` caracteres).
   * Se você verificasse apenas transições de um caractere, `"` é válido, logo `"` sozinho passaria — mas `": "` avança por **três estados gramaticais** de uma vez (`expect_quote` $\to$ `expect_colon` $\to$ `expect_ws` $\to$ `expect_value`).
   * Inversamente, um *token* como `": null` começa com o válido `": `, mas viola o esquema porque `role` precisa ser `"admin"` ou `"viewer"`, não `null`! Você precisa validar a ***string* inteira $s_t$** sequencialmente através do autômato: $\delta^*(q, s_t) = \delta(\dots\delta(\delta(q, c_1), c_2)\dots, c_m)$.
2. **Divisões em Fronteiras de Literais:**
   Se o esquema espera `"admin"`, o modelo pode escolher emitir `"` + `admin` + `"` (3 *tokens*), OU `"` + `adm` + `in"` (em que `in"` atravessa o fim da *string* literal e a aspa de fechamento!), OU `"` + `admin",` (atravessando para a vírgula que separa o próximo campo!).
   Absolutamente cada uma dessas tokenizações precisa permanecer válida para que o modelo não seja forçado a divisões artificiais e de baixa probabilidade que corrompem a qualidade da saída.
3. **Sequências Parciais de *Bytes* *UTF-8* (*Byte-Fallback BPE*):**
   Caracteres *UTF-8* multi-byte (ex.: `é` = `0xC3 0xA9`, ou emojis = 4 *bytes*) podem ser divididos em 2–4 *tokens* em nível de *byte* (`<0xC3>`, `<0xA9>`). Uma *regex* em nível de caractere falha se receber `<0xC3>` sozinho; *engines* modernos (*XGrammar*, `llguidance`, *Outlines*) compilam autômatos sobre ***bytes* *UTF-8* brutos** (`0x00..0xFF`), garantindo que estados intermediários de continuação *UTF-8* sejam representados de forma limpa dentro do *DFA*/*PDA*.

---

## 5. Pré-Computando Tabelas de Índice de *Tokens* e Implementações de *Engines*

Verificar todas as $|V| = 128{,}256$ *strings* de *tokens* sequencialmente contra um *parser* a cada passo de *decode* levaria $5\text{–}50\text{ ms}$ na CPU — destruindo completamente a latência de *decode* da GPU! *Engines* modernos de *constrained decoding* resolvem isso usando ***vocabulary tries*** e **tabelas de índice pré-computadas de estado para *token***.

### 5.1 *Outlines* (Pré-Computação de Índice Completo *FSM* / *DFA*)

Introduzido por Willard & Louf (2023), o ***Outlines*** converte uma *Regex* (ou *JSON schema* limitado) em um *DFA* mínimo $M = (Q, \Sigma_{\text{byte}}, \delta, q_0, F)$ e pré-computa o **Índice de Transição de *Tokens*** uma vez por esquema:

```python
# Construção Conceitual de Índice do Outlines (Acelerada via Vocabulary Prefix Trie)
# state_to_allowed_tokens[q] -> List[int] (ou bitmask uint32)
# transition_map[(q, token_id)] -> próximo estado q'

for q in dfa.states:
    allowed = []
    for token_id, token_bytes in vocab.items():
        curr_q = q
        valid = True
        for b in token_bytes:
            if (curr_q, b) not in dfa.transitions:
                valid = False
                break
            curr_q = dfa.transitions[(curr_q, b)]
        if valid and curr_q in dfa.states_reaching_accept:
            allowed.append(token_id)
            transition_map[(q, token_id)] = curr_q
    if q in dfa.accepting_states:
        allowed.append(EOS_TOKEN_ID)
    state_to_allowed_tokens[q] = pack_bitmask(allowed)
```

* **Aceleração por *Trie*:** Percorrer cada um dos $|V| = 128\text{k}$ *tokens* independentemente repete prefixos compartilhados (ex.: `"a"`, `"ab"`, `"abc"`). O *Outlines* organiza $V$ em uma ***Prefix Trie* em nível de *byte*** de modo que prefixos compartilhados sejam percorridos apenas uma vez por estado $q$ — no momento em que um *byte* de prefixo como `"a"` falha em uma transição, toda a subárvore abaixo dele é podada em um passo, cortando o tempo de compilação do índice em $5\text{–}10\times$.
* **Custo em Tempo de Execução:** **$O(1)$ por passo!** No passo de *decode* $t$, a CPU consulta `state_to_allowed_tokens[q_curr]` (um *bitmask* pré-empacotado de 16 KB), copia-o para a GPU e, após amostrar $t^*$, atualiza `q_curr = transition_map[(q_curr, t*)]`.
* **Limitação:** Não lida nativamente com recursão ilimitada (*CFGs* completas) e, para esquemas massivos ($|Q| > 10^4$), pré-computar $|Q| \times |V|$ consome de centenas de milissegundos a segundos de latência de compilação e bastante RAM.

### 5.2 *XGrammar* (Divisão *Context-Independent* vs. *Context-Dependent* para *CFGs*)

O ***XGrammar*** (Dong et al., 2024 — *engine* padrão no vLLM e SGLang) generaliza a pré-computação rápida para ***Context-Free Grammars* (*PDAs*) arbitrárias** sem pagar o custo de *parsing* em tempo de execução de $O(|V|)$:

1. **Intuição Principal — Particionamento do Vocabulário:**
   Para qualquer estado gramatical de *PDA* $s$ (definido pela posição atual da regra no topo da pilha, ignorando *frames* de pilha mais profundos), o *XGrammar* classifica cada *token* $t \in V$ em dois conjuntos disjuntos:
   * ***Tokens* *Context-Independent* (~99% de $V$):** Se $t$ é válido depende **apenas** do estado local da regra $s$ (nunca faz *pop* além do *frame* atual da pilha). Exemplo: dentro da regra `string`, `"hello"` ou `"123"` permanece puramente dentro de `string` sem tocar a aspa de fechamento `"`!
   * ***Tokens* *Context-Dependent* (<1% de $V$, tipicamente algumas centenas de *tokens*):** *Tokens* cuja *string* sai da regra atual (ex.: `"` ou `", "` que fazem *pop* da regra `string` e inspecionam a pilha pai do *PDA* para decidir se `,` ou `}` ou `]` é válido em seguida!).
2. ***Adaptive Token Mask Cache*:**
   * Em tempo de compilação da gramática, o *XGrammar* pré-computa um ***Adaptive Token Mask*** compacto sobre os ~99% de *tokens* *context-independent* para cada estado local de regra $s$ do *PDA*.
   * No passo de *decode* $t$, o *XGrammar* busca a máscara pré-computada em $O(1)$ e **simula a pilha do *PDA* apenas para os ~100–500 *tokens* *context-dependent*** (usando uma pilha persistente *zero-copy* com *rollback* rápido), aplica `OR` com seus bits de validade no *bitmask* e emite o *bitmask* completo de 16 KB em **$< 40\,\mu\text{s}$** por requisição!

### 5.3 `llguidance` (*Earley Parser* + *Lexer DFA* + *Token Trie Pruning*)

O **`llguidance`** (Microsoft Guidance) mira compilação ultrarrápida (~$1\text{–}5\text{ ms}$ de inicialização de esquema) e suporte completo a *CFG*/*regex*:
* Separa ***Lexing*** (*tokens*/terminais via *DFAs* em nível de *byte*) de ***Parsing*** (regras estruturais de *CFG* via um ***Earley parser*** otimizado).
* Em vez de pré-computar uma matriz gigante $|Q| \times |V|$ antecipadamente, o `llguidance` percorre a ***Vocabulary Byte Trie*** sob demanda em tempo de execução, consultando o estado do *lexer DFA*/*Earley* em cada nó da *trie*:
  * No instante em que um prefixo de *byte* (ex.: `"{` quando um inteiro é esperado) falha na verificação do *Earley*/*DFA*, **toda a subárvore da *trie* abaixo daquele prefixo** (milhares de *tokens*!) é podada imediatamente sem sequer inspecionar suas folhas!
* Armazena em *cache* os *bitmasks* computados por `(parser_state_hash)` em um *cache* *LRU* entre requisições e passos, alcançando $< 50\,\mu\text{s}$ de geração de máscara por *token* com latência de compilação desprezível.

---

## 6. Diagramas de Compilação e Execução

### 6.1 *Pipeline* de Compilação: Esquema $\to$ Autômato $\to$ *Bitmask* de Vocabulário

```mermaid
flowchart TD
    Schema["JSON Schema / Modelo Pydantic\n(ou EBNF / Regex Brutos)"] --> Compile{"Classe de Linguagem?"}
    Compile -->|"Regular / Profundidade Limitada"| Regex["Regex Desenrolada\n(Ordem Fixa de Chaves)"]
    Compile -->|"Recursão Arbitrária ($ref)"| CFG["Context-Free Grammar\n(Produções EBNF)"]

    Regex --> DFA["DFA em Nível de Byte\n(Thompson + Subset + Minimização)"]
    CFG --> PDA["PDA / Earley Parser\n+ Lexer Byte DFAs"]

    Trie["Vocabulary Byte Trie do Modelo\n(|V| = 128k Tokens BPE)"] --> Walk

    DFA --> Walk["Percurso de Autômato Guiado pela Trie\n(Poda Cedo Prefixos Inválidos)"]
    PDA --> Walk

    Walk --> Cache["Índice Pré-Computado / Adaptativo\nestado -> Bitmask de Tokens Permitidos (16 KB)\n+ (estado, token_id) -> próximo_estado"]
```

### 6.2 Sequência em Tempo de Execução: Avanço Incremental do *Parser* em Fronteiras *BPE*

```mermaid
sequenceDiagram
    autonumber
    participant App as Chamador / Schema
    participant Comp as Grammar Compiler
    participant Parser as Estado do Parser em Execução
    participant GPU as Amostrador na GPU

    App->>Comp: Compila JSON Schema UserAction
    Comp-->>Parser: Índice Gramatical (DFA/PDA + Adaptive Masks)
    Note over Parser: Estado inicial q0 (espera chave de abertura)

    Note over Parser,GPU: Passo 1 de Decode (Token BPE Cruzando Fronteira)
    Parser->>GPU: Consulta bitmask[q0] -> Copia máscara uint32 de 16 KB (H2D)
    GPU->>GPU: Aplica máscara -inf nos logits & amostra token multi-caractere t1
    GPU-->>Parser: Retorna token_id amostrado t1 (chave user_id + dois-pontos + aspa)
    Parser->>Parser: Percorre bytes de t1 pelo DFA/PDA (q0 -> q_key -> q_colon -> q_int)

    Note over Parser,GPU: Passo 2 de Decode (Estado de Valor q_int)
    Parser->>GPU: Consulta bitmask[q_int] (dígitos & menos permitidos, letras mascaradas)
    GPU->>GPU: Amostra token t2 (42 seguido por vírgula)
    GPU-->>Parser: Retorna token_id amostrado t2
    Parser->>Parser: Percorre bytes de t2 -> avança após inteiro & vírgula até q_role_key
```

---

## Navegação

* **Anterior:** [03 — Arquiteturas de *Engines*](./03-engine-architectures.md)
* [Visão Geral do Estágio 4](./README.md)
* **Próximo:** [05 — *Logit Masking* e *Jump-Forward Decoding*](./05-logit-masking-and-jump-forward-decoding.md)
