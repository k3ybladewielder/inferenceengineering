# 04 — *Constrained Decoding* 与结构化输出

[上一篇：03 — Engine 架构解析](./03-engine-architectures.md) | [关卡 4 概览](./README.md) | [下一篇：05 — *Logit Masking* 与 *Jump-Forward Decoding*](./05-logit-masking-and-jump-forward-decoding.md)

---

仅靠提示词要求大语言模型“只输出合法 JSON”，始终存在一定的语法出错概率，进而破坏下游软件流水线。本模块将阐述 *serving engine* 如何将形式文法识别器直接嵌入 *token* 生成过程，从构造上保证 100% 合法的结构化输出。

## 核心概念与基础术语

本模块中使用的所有形式语言、分词与受限解码术语均按依赖顺序定义如下：

* **词表（Vocabulary，$V$）与 Token（$t \in V$）：** **词表**是模型所能输出的全部文本片段（***tokens***，通常 $|V| \approx 32{,}000\text{–}152{,}000$）构成的固定字典。
* **BPE（Byte-Pair Encoding）、SentencePiece 与 Byte-Fallback UTF-8：** **BPE** 与 **SentencePiece** 是将高频字符序列合并为单个多字符 *token*（$s_t = c_1 \dots c_m$）的子词分词方法。***Byte-fallback BPE*** 将罕见或多字节 **UTF-8** 字符（例如 `é` = `0xC3 0xA9`）表示为独立的原始字节 *token*（`0x00..0xFF`）。
* **TTFT、KV Cache 与 `<EOS>`（`EOS_TOKEN_ID`）：** **TTFT**（*Time To First Token*）是等待首个输出 *token* 的时间；***KV Cache*** 存储注意力历史；**`<EOS>`**（*End-of-Sequence*）是终止生成的停止 *token*。
* **结构化契约（Pydantic、JSON Schema、`$ref`、SQL、XML、DSL、AST）：** **Pydantic** 与 **JSON Schema** 精确定义数据类型与字段（其中 **`$ref`** 支持递归嵌套对象）。**SQL**、**XML** 与 **DSL**（*Domain-Specific Languages*）是形式语法语言；**AST**（*Abstract Syntax Tree*，抽象语法树）是代码/数据解析后的层级树结构。
* **Constrained Decoding 与 Logit Masking（$-\infty$）：** ***Constrained decoding*** 通过在采样前将非法 *token* 的原始分数（***logits***）设为 $-\infty$，把模型每一步允许选择的 *token* 限制在合法子集 $V_{\text{valid}} \subseteq V$ 内。
* **乔姆斯基层级（Chomsky Hierarchy：Type 3 正则语言 vs. Type 2 上下文无关语言）：** 按识别所需内存能力对形式语言进行分类的体系。**Type 3（正则语言）**仅需有限内存；**Type 2（上下文无关语言）**允许无界嵌套递归。
* **Regex、Thompson 构造法、NFA、子集构造法与 DFA（$M = (Q, \Sigma, \delta, q_0, F)$）：** **Regex**（正则表达式）定义正则模式。**Thompson 构造法**将 Regex 转为 **NFA**（非确定性有限自动机），**子集构造法**再将其转为 **DFA**（确定性有限自动机）：一种由状态集合 $Q$、字母表 $\Sigma$、确定性转移函数 $\delta: Q \times \Sigma \to Q$、起始状态 $q_0$ 以及接受状态集合 $F$（允许在此输出 `<EOS>`）构成的有限状态机。
* **泵引理（Pumping Lemma）：** 一项数学定理，证明有限状态的 DFA 无法追踪无界嵌套深度（例如任意层级的 `{{{...}}}` JSON 对象）。
* **CFG、EBNF、产生式规则、非终结符与左递归：** **CFG**（*Context-Free Grammar*，上下文无关文法，通常用 **EBNF** *Extended Backus-Naur Form* 书写）是一个四元组 $G = (V_{\text{nt}}, \Sigma, R, S)$，包含**非终结符**占位符（$V_{\text{nt}}$）、终结字符（$\Sigma$）、**产生式规则**（$A \to \alpha$）与起始符号（$S$）。**左递归**指规则右侧最左符号即为自身的规则（$A \to A b$）。
* **PDA（下推自动机）与持久化栈（Persistent Stack）：** **PDA**（*Pushdown Automaton*）是在有限状态机基础上增加了一个无界活动文法规则**栈**的模型，用于处理递归。**持久化（写时压栈复制 / *copy-on-push*）栈**可在分支假设间共享父栈帧，无需完整拷贝整个栈。
* **词法分析（Lexing）vs. 语法分析（Parsing）与 Earley 解析器：** **Lexing** 通过 DFA 将原始字节组合为终结符 *token*；**parsing** 检查结构化的 CFG 规则。**Earley 解析器**是一种通用 CFG 图表解析器，在每个位置追踪 `(rule, dot_pos, origin)` 项，最坏复杂度为 $O(n^3)$（在无歧义文法上为 $O(n)$）。
* **Token 边界对齐问题（Token-Boundary Alignment Problem）：** 单个多字符 BPE *token* 横跨多个字节级文法状态（或跨越规则边界）所引发的隐患，因此必须对整个多字节串执行顺序校验 $\delta^*(q, s_t)$，而不能只检查首字符。
* **词表前缀树（Vocabulary Prefix Trie）与剪枝：** 按共享前缀组织全部 $|V|$ 个 *token* 字节串的树结构，一旦某个字节前缀被判定非法，便可立即剪除其下数千个 *token* 构成的整棵子树。
* **Bitmask（`uint32`）与 H2D 拷贝：** 将 1 比特有效性标志（`1` = 允许，`0` = 屏蔽）打包进 32 位无符号整数（`uint32`）的紧凑数组，并从 CPU Host 拷贝至 GPU Device（**H2D**）。
* **Outlines、XGrammar（上下文无关 vs. 上下文相关 *Token*）与 `llguidance`（LRU 缓存）：** **Outlines** 预先计算完整的 DFA *bitmask*；**XGrammar** 为约 99% 的**上下文无关 *token***（停留在当前 PDA 规则内）预计算掩码，仅对不到 1% 的**上下文相关 *token***（跨越规则边界）模拟栈；**`llguidance`** 结合 Earley 解析器在运行时按需遍历 *token* 前缀树，并将 *bitmask* 缓存在 **LRU**（最近最少使用）缓存中。

---

## 1. 为何 *Prompt Engineering* 无法保障确定性契约

在智能体流水线、函数调用（*function calling*）与结构化数据抽取中，LLM 必须输出可被机器解析的语法（符合 Pydantic *schema* 的 JSON、SQL、XML 或自定义 DSL）。单纯依赖提示词（“仅返回合法 JSON”）在规模化下从数学上注定会失败：

* 即便单次输出出现结构错误的概率仅有 $\epsilon = 0.5\%$（多余的 markdown 代码块标记 ```` ```json ````、尾部多余逗号、未转义引号或幻觉枚举键），在一个 20 步的多智能体工作流中，至少发生一次解析失败的概率为：
  $$P(\text{failure}) = 1 - (1 - 0.005)^{20} \approx 9.54\%$$
* 重试循环会成倍拉高 *TTFT*、浪费 *KV Cache* 计算，并恶化用户体验。

***Constrained Decoding*（文法引导生成）**通过在 *token* 采样循环内部嵌入一个**形式语言识别器**（DFA 或 PDA / Earley 解析器），彻底消除了结构性错误。在采样每个 *token* 之前，识别器都会精确计算出使输出前缀保持在目标文法合法部分推导中的所有词表 *token* 子集 $V_{\text{valid}} \subseteq V$，从而**按构造保证 100% 的语法合法性**。

---

## 2. 形式语言层级：*Regex*/*DFA* vs. *CFG*/*PDA*

根据形式语言理论（乔姆斯基层级），有两类语言主导着 LLM 的结构化生成：

### 2.1 正则语言（Type 3）：Regex $\to$ NFA $\to$ DFA

**正则表达式（Regex）**定义了一种正则语言，可通过 Thompson 构造法转换为非确定性有限自动机（NFA），再通过子集构造法转换为**确定性有限自动机（DFA）** $M = (Q, \Sigma, \delta, q_0, F)$：
* $Q$：有限状态集合。
* $\Sigma$：输入字母表（ASCII/UTF-8 字节或 Unicode 字符）。
* $\delta: Q \times \Sigma \to Q$：确定性转移函数（每个字符仅需 $O(1)$ 数组/哈希查找）。
* $q_0 \in Q$：初始状态；$F \subseteq Q$：接受状态集合（允许输出 `<EOS>` 的状态）。

**优势：**
* 有界的有限状态集 $Q$ 使得运行时每 *token* 推进成本为 **$O(1)$**，并支持**完整的提前掩码预计算**（`state_id -> allowed_token_ids`）。
* 足以覆盖枚举值、日期、电话号码、标识符以及**非递归（或深度有界）的 JSON Schema**。

**根本局限（泵引理）：**
DFA 只有固定大小的有限内存——运行时它仅追踪来自固定集合 $|Q|$ 的单个整数 `state_id`。若要匹配任意深度的平衡分隔符，如嵌套 JSON 对象 `{"a": {"b": ...}}`、嵌套数组 `[[[1]]]`、算术表达式 `((1+2)*3)` 或递归 AST（JSON Schema 中的 `$ref`），识别器就需要为每一种可能的嵌套深度分配独立状态（`depth_1`, `depth_2`, ..., `depth_N`）。由于 $|Q|$ 有限，DFA **无法**追踪无界嵌套深度；要做到这一点必须引入显式计数器或栈。

### 2.2 上下文无关语言（Type 2）：CFG / EBNF $\to$ PDA / Earley 解析器

**上下文无关文法（CFG）**——通常以**扩展巴科斯范式（EBNF）**表达——是一个四元组 $G = (V_{\text{nt}}, \Sigma, R, S)$，其中产生式规则 $A \to \alpha$ 允许自嵌入递归（$A \Rightarrow^* \dots A \dots$）。

识别任意 CFG 需要**下推自动机（PDA）**（带有显式文法符号**栈**的有限状态机）或通用的 CFG 图表/解析算法：
* **Earley 解析器（如 Lark、`llguidance`）：** 在每个输入位置维护一组动态的 Earley 项 `(rule, dot_pos, origin)`。能够处理**全部** CFG——包括歧义文法与左递归——最坏复杂度为 $O(n^3)$，对于无歧义确定性文法为 $O(n)$。
* **持久化栈 PDA（如 XGrammar）：** 维护一个记录活动非终结符的显式调用栈，采用写时复制（*copy-on-push*）持久化栈节点，使分支中的候选 *token* 假设能够共享栈前缀，无需拷贝整条栈。

| 属性 | Regex / DFA | CFG (EBNF) / PDA / Earley |
| :--- | :--- | :--- |
| **表达能力** | 正则语言（扁平 / 有界深度的 JSON） | 任意递归嵌套（完整 JSON、SQL、Python、XML） |
| **状态表示** | 单个整数 `state_id` $\in Q$ | 无界栈 / Earley 图表状态 |
| **单字符步进代价** | $O(1)$ 查表 | 摊还 $O(1)$（LL/LR/PDA）至 $O(|R|)$（Earley） |
| **完整掩码预计算** | 在中等 $|Q|$ 下可行（$|Q| \times |V|$） | 一般情况下不可行（可达栈状态无限多） |

---

## 3. 将 JSON / Pydantic *Schema* 编译为文法

当用户提供一个 Pydantic 模型或 OpenAPI JSON Schema 时，*constrained decoding* 编译器会将 *schema* 约束翻译为产生式规则（要么是 EBNF CFG，要么是展开后的 Regex）。

### 3.1 *Schema* 转 EBNF 的具体示例

考虑以下 Pydantic 模型：

```python
from typing import Literal
from pydantic import BaseModel

class UserAction(BaseModel):
    user_id: int
    role: Literal["admin", "viewer"]
    tags: list[str]
```

其对应的 JSON Schema 强制要求：
* `type: "object"` 且严格遵循键顺序（规范顺序消除了组合级 $k!$ 键排列带来的状态爆炸！），
* `user_id`：匹配 `-?(0|[1-9][0-9]*)` 的整数，
* `role`：封闭枚举 `"admin"` 或 `"viewer"`，
* `tags`：包含转义 JSON 字符串的递归 JSON 数组。

编译器会生成如下 EBNF CFG：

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

**工程优化——固定键顺序（Fixed Key Ordering）：**
由于 JSON 对象在形式上允许键以任意顺序出现，支持 $K$ 个键的任意排列会在 DFA 中产生 $K!$ 个状态（当 $K=10$ 时，$10! = 3{,}628{,}800$ 个状态！）。生产级编译器（Outlines、XGrammar、OpenAI Structured Outputs）强制要求按 *schema* 声明的属性顺序输出（对非必填字段附加可选存在标志），从而将状态增长控制在 $O(K)$ 线性规模，而非 $O(K!)$。

---

## 4. *Token* 边界对齐问题（核心系统陷阱）

一位缺乏经验的开发者在实现 *constrained decoding* 时往往会想：*“在文法状态 $q$ 下，哪些字符是合法的？允许所有以这些字符开头的 token 就行了。”* **这种做法是致命错误的。**

### 4.1 为何字符级文法与 *BPE Token* 会发生错位

形式文法是在**单字符或 UTF-8 字节**（$c \in \Sigma_{\text{char}}$）上定义转移的，而 LLM 生成的却是由 Byte-Pair Encoding（BPE）或 SentencePiece 产出的**变长子词 *token*** $t \in V$（$|V| \approx 32{,}000\text{–}152{,}000$）。在 PyTorch 中，`LM Head` 对整数 *token* ID `0..|V|-1` 打分，每个 *token* ID $t$ 解码（`tokenizer.decode([t])`）后对应一个多字符字符串 $s_t = c_1 c_2 \dots c_m$（$m \ge 1$）。

当 *token* 跨越文法状态边界时，会出现三种具体的失效模式：

1. **跨越多重状态的单 *Token* 结构片段：**
   假设目前已生成的 JSON 为 `{"role`，文法接下来依次期望 `"`、`:`、空格以及 `"`。
   在 Llama-3 / GPT-4o 的 BPE 词表中，`": "` 是**单个 *token***（$m = 3$ 个字符）。
   * 如果你只检查单字符转移，`"` 是合法的，放行 `"` 本身没错——但 `": "` 会一次性推进**三个文法状态**（`expect_quote` $\to$ `expect_colon` $\to$ `expect_ws` $\to$ `expect_value`）。
   * 反过来，像 `": null` 这样的 *token* 虽然以合法的 `": ` 开头，却违反了 *schema*，因为 `role` 只能是 `"admin"` 或 `"viewer"`，而不能是 `null`！你必须让**整个字符串 $s_t$** 依次穿过自动机进行校验：$\delta^*(q, s_t) = \delta(\dots\delta(\delta(q, c_1), c_2)\dots, c_m)$。
2. **字面量边界切分：**
   如果 *schema* 期望 `"admin"`，模型可能会选择输出 `"` + `admin` + `"`（3 个 *token*），或者 `"` + `adm` + `in"`（其中 `in"` 跨越了字符串字面量结尾与右引号！），又或者 `"` + `admin",`（跨越到了分隔下一个字段的逗号！）。
   必须确保上述每一种分词方式都保持合法，否则模型就会被强迫走上反常的低概率分词路径，从而严重损害输出质量。
3. **残缺的 UTF-8 字节序列（Byte-Fallback BPE）：**
   多字节 UTF-8 字符（例如 `é` = `0xC3 0xA9`，或占 4 字节的 emoji）可能会被拆成 2–4 个字节级 *token*（`<0xC3>`、`<0xA9>`）。若单独将 `<0xC3>` 喂给字符级正则表达式则会直接失败；现代引擎（XGrammar、`llguidance`、Outlines）都在**原始 UTF-8 字节**（`0x00..0xFF`）上编译自动机，确保中间的 UTF-8 续传字节状态在 DFA/PDA 内部得到干净一致的表达。

---

## 5. 预计算 *Token* 索引表与引擎实现

在每一步 *decode* 中都在 CPU 上顺序检查全部 $|V| = 128{,}256$ 个 *token* 字符串是否符合解析器规则，将耗时 $5\text{–}50\text{ ms}$——这会彻底摧毁 GPU 的 *decode* 延迟！现代 *constrained-decoding* 引擎利用**词表前缀树（*vocabulary tries*）**和**预计算状态到 *token* 的索引表**解决了这一问题。

### 5.1 Outlines（FSM / DFA 全量索引预计算）

由 Willard & Louf（2023）提出的 **Outlines** 将 Regex（或有界 JSON *schema*）转换为最小 DFA $M = (Q, \Sigma_{\text{byte}}, \delta, q_0, F)$，并针对每个 *schema* 一次性预计算 ***Token* 转移索引**：

```python
# Outlines 索引构建概念代码（通过词表前缀树加速）
# state_to_allowed_tokens[q] -> List[int] (或 uint32 bitmask)
# transition_map[(q, token_id)] -> 下一状态 q'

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

* **前缀树加速：** 独立遍历 $|V| = 128\text{k}$ 个 *token* 会重复检验大量共享前缀（例如 `"a"`、`"ab"`、`"abc"`）。Outlines 将 $V$ 组织为一棵**字节级前缀树（*Prefix Trie*）**，使每个状态 $q$ 仅需遍历一次共享前缀——一旦前缀字节（如 `"a"`）转移失败，其下整棵子树便一步被剪除，将索引编译时间缩短 $5\text{–}10\times$。
* **运行时开销：** **每步 $O(1)$！** 在 *decode* 第 $t$ 步，CPU 直接查表获取 `state_to_allowed_tokens[q_curr]`（预先打包好的 16 KB *bitmask*），拷贝至 GPU，并在采样出 $t^*$ 后更新 `q_curr = transition_map[(q_curr, t*)]`。
* **局限性：** 无法原生处理无界递归（完整 CFG），且对于超大 *schema*（$|Q| > 10^4$），预计算 $|Q| \times |V|$ 会消耗数百毫秒乃至数秒的编译延迟以及大量 RAM。

### 5.2 XGrammar（面向 CFG 的上下文无关 vs. 上下文相关切分）

**XGrammar**（Dong 等人，2024——vLLM 与 SGLang 的默认引擎）将高速预计算推广到了**任意上下文无关文法（PDA）**，同时避免付出 $O(|V|)$ 的运行时解析代价：

1. **核心洞察——词表划分：**
   对于任意 PDA 文法状态 $s$（仅由当前栈顶规则位置决定，忽略更深层的栈帧），XGrammar 将词表中的每个 *token* $t \in V$ 划分为两个互不相交的集合：
   * **上下文无关 *Tokens*（约占 $V$ 的 ~99%）：** $t$ 是否合法**仅**取决于局部规则状态 $s$（绝不会弹栈越过当前栈帧）。例如：在 `string` 规则内部，`"hello"` 或 `"123"` 完全停留在 `string` 内部，不会触及闭合引号 `"`！
   * **上下文相关 *Tokens*（占 $V$ 的 <1%，通常仅数百个 *token*）：** 其字符串会跨越并退出当前规则的 *token*（例如 `"` 或 `", "`，它们会弹出 `string` 规则并检查父 PDA 栈，以判定接下来合法的是 `,`、`}` 还是 `]`！）。
2. **自适应 *Token* 掩码缓存（Adaptive Token Mask Cache）：**
   * 在文法编译期，XGrammar 为每个局部 PDA 规则状态 $s$ 预计算一张覆盖 ~99% 上下文无关 *token* 的紧凑 **Adaptive Token Mask**。
   * 在 *decode* 第 $t$ 步，XGrammar 以 $O(1)$ 取出预计算掩码，**仅对那 ~100–500 个上下文相关 *token* 模拟 PDA 栈**（利用支持快速回滚的零拷贝持久化栈），将它们的有效位按位或（OR）并入 *bitmask*，在每请求 **$< 40\,\mu\text{s}$** 内输出完整的 16 KB *bitmask*！

### 5.3 `llguidance`（Earley 解析器 + 词法 DFA + *Token* 前缀树剪枝）

**`llguidance`**（Microsoft Guidance）专注于极速编译（约 $1\text{–}5\text{ ms}$ 的 *schema* 启动耗时）与完整的 CFG/正则支持：
* 将**词法分析（*Lexing*）**（通过字节级 DFA 识别 *token*/终结符）与**语法分析（*Parsing*）**（通过优化的 **Earley 解析器**检查结构化 CFG 规则）分离。
* `llguidance` 不预先构造庞大的 $|Q| \times |V|$ 矩阵，而是在运行时按需遍历**词表字节前缀树（*Vocabulary Byte Trie*）**，在每个树节点查询词法 DFA / Earley 状态：
  * 一旦某个字节前缀（例如在期望整数时遇到 `"{`）未能通过 Earley/DFA 检查，**该前缀之下的整棵前缀树子树**（成千上万个 *token*！）会立即被剪枝，完全无需查看其叶节点！
* 按 `(parser_state_hash)` 将计算出的 *bitmask* 保存在跨请求、跨步的 LRU 缓存中，在编译延迟几乎可忽略的同时，实现每 *token* $< 50\,\mu\text{s}$ 的掩码生成速度。

---

## 6. 编译与执行流程图

### 6.1 编译流水线：*Schema* $\to$ 自动机 $\to$ 词表 *Bitmask*

```mermaid
flowchart TD
    Schema["JSON Schema / Pydantic 模型\n(或原始 EBNF / Regex)"] --> Compile{"语言类别?"}
    Compile -->|"正则 / 有界深度"| Regex["展开后的 Regex\n(固定键顺序)"]
    Compile -->|"任意递归 ($ref)"| CFG["上下文无关文法\n(EBNF 产生式)"]

    Regex --> DFA["字节级 DFA\n(Thompson + 子集构造 + 最小化)"]
    CFG --> PDA["PDA / Earley 解析器\n+ 词法字节 DFA"]

    Trie["模型词表字节前缀树\n(|V| = 128k BPE Tokens)"] --> Walk

    DFA --> Walk["前缀树引导的自动机遍历\n(尽早剪除非法前缀)"]
    PDA --> Walk

    Walk --> Cache["预计算 / 自适应索引\nstate -> 允许的 Token Bitmask (16 KB)\n+ (state, token_id) -> next_state"]
```

### 6.2 运行时序图：跨 *BPE* 边界的增量解析器推进

```mermaid
sequenceDiagram
    autonumber
    participant App as 调用方 / Schema
    participant Comp as 文法编译器
    participant Parser as 运行时解析器状态
    participant GPU as GPU 采样器

    App->>Comp: 编译 UserAction JSON Schema
    Comp-->>Parser: 文法索引 (DFA/PDA + 自适应掩码)
    Note over Parser: 初始状态 q0 (期望左花括号)

    Note over Parser,GPU: Decode 第 1 步 (跨边界 BPE Token)
    Parser->>GPU: 查询 bitmask[q0] -> 拷贝 16 KB uint32 掩码 (H2D)
    GPU->>GPU: 施加 -inf logit 掩码并采样多字符 token t1
    GPU-->>Parser: 返回采样 token_id t1 (user_id 键 + 冒号 + 引号)
    Parser->>Parser: 将 t1 的字节流输入 DFA/PDA (q0 -> q_key -> q_colon -> q_int)

    Note over Parser,GPU: Decode 第 2 步 (值状态 q_int)
    Parser->>GPU: 查询 bitmask[q_int] (允许数字与负号，屏蔽字母)
    GPU->>GPU: 采样 token t2 (42 后接逗号)
    GPU-->>Parser: 返回采样 token_id t2
    Parser->>Parser: 遍历 t2 字节 -> 越过整数与逗号推进至 q_role_key
```

---

## 导航

* **上一篇：** [03 — Engine 架构解析](./03-engine-architectures.md)
* [关卡 4 概览](./README.md)
* **下一篇：** [05 — *Logit Masking* 与 *Jump-Forward Decoding*](./05-logit-masking-and-jump-forward-decoding.md)
