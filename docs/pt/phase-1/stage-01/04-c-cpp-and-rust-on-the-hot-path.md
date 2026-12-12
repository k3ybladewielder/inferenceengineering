# 04 — C/C++ e Rust no *Hot Path*

[Anterior: 03 — Internals do Linux para E/S e Memória](./03-linux-internals-for-io-and-memory.md) | [Índice do Estágio 1](./README.md) | [Próximo: 05 — Profiling em Python](./05-python-profiling.md)

---

Este documento explica por que o Python se torna um gargalo nos passos de CPU entre operações da GPU, e como linguagens de sistemas (C, C++ e Rust) eliminam esse *overhead* por meio de gerenciamento previsível de memória, *layouts* de dados amigáveis à cache, execução paralela e compartilhamento de tensores *zero-copy*. Cada termo de sistemas, hardware e inferência de IA usado abaixo é definido primeiro em linguagem clara.

## Conceitos e Terminologia Central

### 1. *Overhead* do Python e Por que Linguagens de Sistemas Importam
* ***Hot Path* (Caminho Crítico):** A sequência exata de código que executa em cada único *token* gerado — qualquer atraso aqui aumenta diretamente a latência percebida pelo usuário.
* **CPython, *Bytecode* e *Boxing*:** O Python padrão (**CPython**) compila o código-fonte em instruções de *bytecode* e as executa uma a uma dentro de um *interpreter loop* em software (`_PyEval_EvalFrameDefault`). Todo inteiro Python (`PyLongObject`) ou *float* (`PyFloatObject`) sofre *boxing* — é envolvido em um objeto de *heap* de ~28 bytes com um contador de referências (*reference count*) — em vez de ser armazenado como um número bruto de 4 bytes.
* ***Pointer Chasing* e GIL:** Uma `list[int]` do Python é um *array* de endereços de memória (**ponteiros**) espalhados pela RAM. Seguir esses endereços aleatórios (*pointer chasing*) causa *misses* lentos na memória **DDR5**. Além disso, o **GIL (*Global Interpreter Lock*)** do CPython permite que apenas uma *thread* execute *bytecode* Python por vez, bloqueando o paralelismo *multi-core* na CPU.

### 2. Paradigmas de Gerenciamento de Memória (C, C++ e Rust)
* ***Heap* vs. *Stack*, `malloc`/`free` e Contenção de Alocador:** Programas armazenam variáveis locais temporárias em uma *stack* rápida por *thread*, e dados de tamanho dinâmico no *heap* compartilhado (via `malloc`/`free` ou `aligned_alloc` alinhado). Alocadores de propósito geral como o **`ptmalloc2`** da glibc usam travas internas que deixam código *multi-threaded* lento. `malloc`/`free` manuais trazem risco de vazamentos de memória (*memory leaks* — esquecer de liberar), *use-after-free* (ler memória liberada) e *bugs* de *double-free*.
* ***Arena / Bump Allocator*:** Em vez de alocar e liberar milhares de objetos pequenos, um *arena (bump) allocator* reserva antecipadamente um grande bloco contíguo de memória e aloca simplesmente somando a um ponteiro de *offset*, redefinindo o *offset* para `0` ao final de um passo.
* **RAII em C++, `std::unique_ptr`, `std::span` e *Sanitizers*:** **RAII (*Resource Acquisition Is Initialization*)** vincula a limpeza de recursos (memória *heap*, descritores de arquivo, regiões **`mmap`**, *CUDA streams*, *buffers pinned*) ao tempo de vida de objetos: o **construtor** adquire o recurso e o **destrutor** o libera automaticamente ao sair de escopo, evitando pausas de *Garbage Collector* (GC). **`std::unique_ptr`** impõe posse única; **`std::span`** é uma visão leve `(ponteiro, comprimento)` (embora C++ ainda permita *dangling views* ou *iterator invalidation* se o *buffer* subjacente redimensionar, capturados durante testes com *Sanitizers* como `-fsanitize=address,thread`).
* ***Ownership* em Rust, *Affine Types*, *Borrow Checker*, *Lifetimes* e `Send`/`Sync`:** Rust impõe segurança de memória e de *threads* em tempo de compilação com custo zero em tempo de execução. Seu **sistema de tipos afim (*affine type system*)** dá a cada valor um **único dono (*single owner*)** (mover transfere o *ownership* e invalida a variável antiga). O *Borrow Checker* impõe a **Regra de Mutabilidade XOR**: a qualquer momento, um valor pode ter *ou* muitas referências compartilhadas somente leitura (`&T`) *ou* uma referência mutável exclusiva (`&mut T`), enquanto *lifetimes* (`'a`) provam que nenhuma referência sobrevive ao seu dono. Os *traits* **`Send`** (seguro para mover entre *threads*) e **`Sync`** (seguro para compartilhar `&T` entre *threads*) eliminam *data races* em tempo de compilação.

### 3. Caches de CPU, *Layouts* de Dados e Concorrência *Multi-Core*
* **Caches L1d / L2 / L3, *Cache Lines* de 64 Bytes e *Hardware Prefetcher*:** *Cores* de CPU leem a RAM para caches rápidas *on-die* **L1d/L2/L3** em *cache lines* fixas de **64 bytes**. Um *hardware stride prefetcher* prevê leituras sequenciais e busca antecipadamente as próximas *cache lines*.
* **AoS (*Array of Structures*) vs. SoA (*Structure of Arrays*):** Armazenar um lote de itens como uma *struct* por item (**AoS**) mistura campos não relacionados, desperdiçando espaço de cache quando um *loop* precisa apenas de um campo. Agrupar cada campo em seu próprio *array* contíguo (**SoA**) empacota 16 valores de 4 bytes em cada *cache line* de 64 bytes para máxima eficiência de cache e vetorização.
* **Coerência de Cache, RFO e *False Sharing*:** *Cores* de CPU mantêm caches L1/L2 privadas sincronizadas por uma interconexão *ring/mesh* em granularidade de 64 bytes. Escrever em um único byte reivindica posse exclusiva de toda a sua *line* de 64 bytes via **RFO (*Read-For-Ownership*)**, invalidando cópias de outros *cores*. *False sharing* acontece quando duas *threads* atualizam variáveis *diferentes* que residem na *mesma* *cache line* de 64 bytes; corrigir isso exige preencher/alinhar cada *slot* a 64 bytes (`alignas(64)` em C++, `#[repr(align(64))]` em Rust).

### 4. Vetorização SIMD e *Threading Multi-Core*
* **SIMD (*Single Instruction, Multiple Data*), AVX-512 e ARM NEON:** Instruções **SIMD** realizam a mesma operação matemática em um vetor inteiro de números de uma vez — por exemplo, 16 `float`s em um registrador **`__m512`** de 512 bits em **x86 AVX-512** (usando **FMA**, *Fused Multiply-Add*, ou instruções *gather* como `vpgatherdd`), ou 4 `float`s em um registrador **`float32x4_t`** de 128 bits em **ARM64 NEON**.
* ***Auto-Vectorization*, *Intrinsics*, *Aliasing* e Associatividade de Ponto Flutuante:** Compiladores tentam gerar SIMD automaticamente (*auto-vectorization*), mas frequentemente desistem se ponteiros puderem se sobrepor (*pointer aliasing*, resolvido por `__restrict__` em C++ ou pelas regras `&mut` do Rust) ou se um *loop* soma sequencialmente (*loop-carried dependency*, já que a matemática **IEEE-754 de ponto flutuante** é não associativa: $(a+b)+c \neq a+(b+c)$ a menos que `-ffast-math` ou *unrolling* de múltiplos acumuladores seja usado). *Compiler intrinsics* permitem aos programadores chamar instruções SIMD diretamente.
* ***Thread Pools*, *Barriers*, OpenMP e Rayon:** Em vez de criar novas *threads* de SO por tarefa, um *thread pool* reutiliza *threads* trabalhadoras persistentes (sincronizando em uma *barrier*). **OpenMP** (C/C++) paraleliza *loops* via `#pragma omp parallel for` (`schedule(static)` vs. `schedule(dynamic, 1)`), ajustado com `OMP_PROC_BIND`, `OMP_PLACES` e `OMP_NUM_THREADS` para manter *threads* dentro de um único domínio **NUMA / L3 CCX (*Core Complex*)** sem *oversubscription*. **Rayon** (Rust) usa *work-stealing deques* para que *threads* ociosas roubem trabalho automaticamente das ocupadas.

### 5. FFI *Zero-Copy* e o Protocolo DLPack
* **FFI (*Foreign Function Interface*), C ABI e `.so`:** **FFI** permite que Python chame funções compiladas em C/C++/Rust empacotadas em uma biblioteca compartilhada (**`.so`**). Uma **ABI (*Application Binary Interface*)** define *layouts* binários exatos de memória e convenções de chamada (a **C ABI** é o padrão universal).
* **`PyO3` / `maturin` e `nanobind`:** **`PyO3`** (com **`maturin`** e a ferramenta de *build* **Cargo** do Rust) constrói pacotes Python **PEP-517** a partir do Rust, liberando o GIL via `py.allow_threads()`. **`nanobind`** (um sucessor mais rápido e menor do `pybind11`) expõe funções C++17 e visões **`nb::ndarray`** para o Python, liberando o GIL via `nb::gil_scoped_release`.
* **DLPack (`dlpack.h`, `DLManagedTensor`, `PyCapsule`):** **DLPack** é um padrão C ABI *zero-copy* para compartilhar tensores multidimensionais entre *frameworks* (PyTorch, NumPy, C++, Rust) sem copiar bytes pelo **PCIe** (**H2D** = *Host-to-Device*) ou dentro da **HBM da GPU** (**D2D** = *Device-to-Device*). Um `DLTensor` descreve o ponteiro bruto `data`, `DLDevice`, `DLDataType`, `shape`, **`strides`** (espaçamento de elementos por dimensão) e `byte_offset`. **`__dlpack__`** envolve um `DLManagedTensor` (mais um *callback* **`deleter`** de limpeza) em uma **`PyCapsule`** Python chamada `"dltensor"`; **`from_dlpack`** a renomeia para `"used_dltensor"` e sincroniza na *CUDA stream* ativa para que ambos os lados compartilhem exatamente a mesma memória *pinned* do *host* ou HBM da GPU.

### 6. Tarefas de *Hot Path* na Inferência de LLMs
* ***Decode Loop*, ITL, SLA e *Speculative Decoding*:** Durante a geração de *tokens* (*decode loop*), **ITL (*Inter-Token Latency*)** é o tempo entre *tokens* de saída consecutivos, governado por rigorosos **SLAs** de latência. *Speculative decoding* rascunha múltiplos *tokens* candidatos por passo, encolhendo ainda mais os orçamentos de latência por passo.
* ***Tokenization*, Mascaramento Gramatical, *Sampling* e Quantização:** *Tokenization* **BPE (*Byte-Pair Encoding*)** (com *pré-tokenization* por regex e varredura **ASCII/UTF-8**) converte texto em IDs de *tokens*. *Logits* (pontuações brutas de vocabulário) podem ser filtrados por uma ***vocabulary bitmask* de FSM (*Finite State Machine*)** para impor saída estruturada, seguida por *sampling* **Top-$k$** e **Softmax**. Outros *hot paths* de CPU incluem **desquantização de pesos INT4/FP8**, **similaridade de cosseno** em roteadores semânticos, ***beam search***, escalonadores de *Continuous Batching* e **tabelas de blocos KV**.

---

## 1. Por que o Python Falha no *Hot Path* da Inferência

Em treinamento *offline* de modelos ou análises em lote, o Python parece rápido porque uma única chamada PyTorch (`y = x @ W`) passa 99,9% de seu tempo dentro de *kernels* compilados C++/CUDA operando em grandes tensores. No **serviço *online* de LLMs**, entretanto, o ***decode loop* por *token*** roda em Python entre cada passagem *forward* da GPU — atualizando filas de requisições, checando *tokens* de parada, aplicando máscaras gramaticais e despachando o próximo *batch*. Cada microssegundo gasto em Python senta-se diretamente no caminho crítico da **ITL (*Inter-Token Latency*)**. Para um modelo rápido de 8B decodificando a 10 ms/*token* (ou 2 ms/*token* sob *speculative decoding*), gastar 3 ms em Python destrói os SLAs de latência:

* **Despacho de *Bytecode* e *Boxing*:** O CPython executa um *loop* interpretador (`_PyEval_EvalFrameDefault`) levando ~30–100 ns por *opcode* de *bytecode*. Todo inteiro (`PyLongObject`) ou *float* (`PyFloatObject`) é alocado no *heap* e contado por referências (~28+ bytes em vez de 4 bytes), destruindo a densidade de cache L1/L2 da CPU.
* ***Pointer Chasing*:** Uma `list[int]` em Python de 128.256 *tokens* de vocabulário é um *array* de ponteiros de 8 bytes espalhados pelo *heap* — garantindo *cache misses* na DDR5 e derrotando a vetorização SIMD.
* **O GIL:** Impede paralelismo *multi-core* para *tokenization* BPE limitada por CPU, *pré-tokenization* com regex, mascaramento de *bitmask* gramatical JSON e escalonamento de *batch*.

Mover esses *hot paths* para **C/C++** ou **Rust** elimina o *overhead* do interpretador, habilita memória contígua alinhada à cache, destrava paralelismo *multi-core* + SIMD e faz interface limpa com PyTorch/CUDA via **FFI *zero-copy*** e **DLPack**.

---

## 2. Paradigmas de Gerenciamento de Memória: Manual, RAII e *Ownership*/*Borrowing*

### 2.1 Gerenciamento Manual de Memória (C) e *Arenas* Customizadas

Todo programa usa duas regiões da RAM: uma *stack* rápida por *thread* (que aloca e desempilha automaticamente variáveis locais de tamanho fixo conforme funções entram e retornam) e um *heap* compartilhado (para *buffers* dinâmicos cujo tamanho ou tempo de vida ultrapassa uma única chamada de função). Em C puro (`malloc`/`free`, `aligned_alloc(64, size)`), o tempo de vida da alocação no *heap* é completamente manual:
* **Modos de Falha:** Vazamentos de memória (*memory leaks* — processos de serviço de longa duração sofrem OOM lentamente ao longo de dias), *use-after-free* (corrompendo metadados do alocador ou *logits*), *double-free* e contenção de travas do alocador de propósito geral (travas de arena do `ptmalloc2` entre *threads*).
* **Padrão de Inferência — *Arena / Bump Allocators*:** Em vez de chamar `malloc`/`free` por requisição ou passo de *token*, motores pré-alocam um bloco contíguo (*slab*, ex. 64 MB alinhados a 64B/2MB) e avançam um único ponteiro de *offset* (`offset += aligned_size`) em **1–2 instruções de CPU**, redefinindo `offset = 0` ao final do passo de *decode* com zero chamadas `free()` por objeto.

### 2.2 RAII em C++ (*Resource Acquisition Is Initialization*)

C++ vincula tempos de vida de recursos (memória *heap*, descritores de arquivo, regiões `mmap`, *CUDA streams*, *buffers pinned* no *host*) a escopos léxicos de objetos:
* O construtor adquire o recurso (`cudaHostAlloc` / `mmap`); o destrutor (`~PinnedBuffer()`) o libera deterministicamente (`cudaFreeHost` / `munmap`) quando o objeto sai de escopo — mesmo se uma exceção ocorrer, com **zero pausas de *garbage collector***.
* **Idiomas Modernos:**
  * `std::unique_ptr<T, CustomDeleter>` para *ownership* exclusivo de *handles* brutos/CUDA/MMAP.
  * `std::span<T>` (C++20) para fatias não proprietárias (*non-owning*) de *overhead* zero `(ponteiro, comprimento)` sobre *buffers*.
* **Perigo Sutil:** C++ ainda permite *dangling views* (`std::span` sobrevivendo ao seu `std::vector` de suporte após uma realocação) e *iterator invalidation* entre *threads* — exigindo disciplina rigorosa de engenharia e *sanitizers* (`-fsanitize=address,thread`).

### 2.3 *Ownership*, *Borrowing* e Concorrência Sem Medo em Rust

Rust impõe RAII **mais** segurança de *aliasing*/tempo de vida estaticamente em tempo de compilação através de seu sistema de tipos afim — com custo zero em tempo de execução:

1. **Dono Único (*Single Owner*):** Todo valor tem exatamente um dono; mover um `Vec<u32>` transfere a tripla `(ptr, len, cap)` por valor e invalida a vinculação anterior em tempo de compilação (eliminando *double-free*).
2. **Regra de Mutabilidade XOR (*Borrow Checker*):** Em qualquer ponto no tempo, um recurso pode ter **ou**:
   * **Qualquer número de referências compartilhadas imutáveis (`&T`)**, OU
   * **Exatamente uma referência mutável exclusiva (`&mut T`)**.
3. ***Lifetimes* (`'a`):** O compilador prova estaticamente que nenhuma referência/fatia (`&'a [f32]`) sobrevive ao *buffer* do qual empresta — tornando *dangling spans* impossíveis.
4. ***Traits* `Send` e `Sync`:**
   * `Send`: Seguro para transferir *ownership* entre *threads*.
   * `Sync`: Seguro para compartilhar `&T` entre *threads* concorrentemente.
   * **Impacto na Inferência:** Rust captura *data races* em escalonadores *multi-threaded* de *continuous-batch*, tabelas de blocos KV e *tokenizers* paralelos **em tempo de compilação**, sem precisar de um GIL ou travas em tempo de execução ao redor de tabelas de vocabulário/*trie* compartilhadas somente leitura.

---

## 3. *Layout* de Memória Orientado a Dados e Mecânica de Cache

### 3.1 *Array of Structures* (AoS) vs. *Structure of Arrays* (SoA)

Considere rastrear `N = 4.096` estados de sequência ativos em um escalonador ou amostrador de *beam search* (cada um rastreando `seq_id`, `cur_len`, `max_len`, `temperature`, `top_p`, `is_finished`, além de um ponteiro/*padding* de 64B):

* **AoS (`struct SeqState { ... }; SeqState states[4096];`):**
  Se um *hot loop* precisa apenas verificar `is_finished` e incrementar `cur_len` em todas as 4.096 sequências, cada salto avança por exemplo 64 ou 128 bytes — carregando campos não usados (`temperature`, `top_p`, *strings* de *prompt*) para a cache L1d e **impedindo cargas SIMD contíguas** (forçando instruções caras *gather* `vpgatherdd` do AVX-512).
* **SoA (`struct SeqBatch { uint32_t* cur_len; float* temp; uint8_t* finished; ... };`):**
  Todos os 4.096 valores de `cur_len` residem contiguamente em `4096 * 4 = 16 KB` (**cabe dentro da cache L1d de 32 KB!**). Cada *cache line* de 64 bytes empacota **16 valores `cur_len` simultaneamente**, *hardware stride prefetchers* rodam com eficiência máxima e AVX-512 processa 16 elementos por instrução.

### 3.2 *False Sharing* em *Lines* de Coerência de 64 Bytes

Mesmo quando *threads* escrevem em variáveis completamente disjuntas, a coerência de cache da CPU opera em ***cache lines* de 64 bytes** (veja [01 — Hierarquia de Memória e Barramentos](./01-memory-hierarchy-and-buses.md)):

```cpp
// RUIM: Thread 0..7 incrementam contadores adjacentes dentro da MESMA cache line de 64 bytes!
uint64_t tokens_processed[8]; // 8 * 8B = 64 bytes -> 1 única cache line!
```

Cada incremento pelo Core 0 emite uma invalidação *Read-For-Ownership* (RFO) para os Cores 1–7, quicando a única *line* de 64 bytes pela interconexão *ring*/*mesh* (**~40–100 ns de *stall* por escrita** — uma desaceleração de 20x–50x!).

**Correção — Alinhamento/*Padding* Explícito de *Cache Line*:**
```cpp
// C++17: Alinhar/preencher cada slot por thread para 64 bytes
struct alignas(64) AlignedCounter {
    uint64_t count = 0;
};
AlignedCounter tokens_processed[8];
```
```rust
// Rust: Alinhar struct para 64 bytes para que elementos do array nunca compartilhem uma cache line
#[repr(align(64))]
struct AlignedCounter {
    count: u64,
}
```

---

## 4. Instruções Vetoriais SIMD (AVX-512 e ARM NEON)

*Hot paths* na CPU como **desquantização de pesos INT4/FP8 na CPU**, **filtragem de *logits* *top-$k$* / *softmax***, **similaridade de cosseno em roteadores semânticos** e **varredura ASCII/UTF-8 em *tokenizers*** podem ser acelerados em **4x–16x** com SIMD.

### 4.1 Limites da *Auto-Vectorization* vs. *Intrinsics* Explícitos

Compiladores (`gcc -O3`, `clang -O3`, `rustc -C target-cpu=native`) tentam *auto-vectorization*, mas frequentemente desistem silenciosamente devido a:
1. ***Pointer Aliasing*:** O compilador não consegue provar que `out` não se sobrepõe a `in_a` ou `in_b` (corrigido em C/C++ via `__restrict__`, ou garantido automaticamente pelas regras `&mut` vs. `&` do Rust!).
2. ***Loop-Carried Dependencies*:** ex.: acumulação sequencial `sum += x[i]` viola a não associatividade de ponto flutuante IEEE-754 a menos que `-ffast-math` ou *unrolling* manual com múltiplos acumuladores seja usado.
3. **Fluxo de Controle / Desvios:** Desvios imprevisíveis dentro do *loop*.

### 4.2 Exemplo Concreto: Produto Escalar Vetorizado AVX-512 vs. ARM NEON

Acumular 4 somas vetoriais independentes quebra a cadeia de dependência de 4 ciclos do *pipeline* FMA:

```cpp
// Produto Escalar AVX-512 em C++ (16 floats/lane, 4x unrolled = 64 floats/iter)
#include <immintrin.h>
#include <cstddef>

float dot_avx512(const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), acc1);
    }
    acc0 = _mm512_add_ps(acc0, acc1);
    float sum = _mm512_reduce_add_ps(acc0);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
```

```cpp
// Equivalente ARM64 NEON (4 floats/lane, ex. AWS Graviton3/4 ou Apple Silicon)
#include <arm_neon.h>

float dot_neon(const float* __restrict__ a, const float* __restrict__ b, size_t n) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        acc = vfmaq_f32(acc, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
```

---

## 5. Paralelismo de *Threads*: OpenMP (C/C++) e Rayon (Rust)

Uma vez que o GIL é deixado para trás, tarefas de inferência na CPU (*tokenization* em lote, construção paralela de máscaras gramaticais para $B$ requisições, consultas de *embeddings* na CPU) escalam linearmente pelos *cores* físicos:

### 5.1 OpenMP (C/C++)
```cpp
#pragma omp parallel for schedule(static) num_threads(8)
for (int b = 0; b < batch_size; ++b) {
    apply_grammar_bitmask(logits[b], fsm_states[b], vocab_size);
}
```
* **Por Baixo dos Panos:** Reutiliza um *thread pool* persistente de trabalhadores (`libgomp` / `libomp`) após a primeira inicialização (~50 $\mu$s de criação inicial, ~1–3 $\mu$s por barreira).
* **Ajuste Operacional:** Sempre defina `OMP_PROC_BIND=close` e `OMP_PLACES=cores` para que as *threads* fiquem dentro do mesmo domínio NUMA/L3 CCX, e alinhe `OMP_NUM_THREADS` aos *cores* físicos (evitando *oversubscription* quando o PyTorch cria seu próprio *pool* OpenMP!).

### 5.2 Rayon (Rust)
```rust
use rayon::prelude::*;

pub fn batch_tokenize(tokenizer: &BpeTokenizer, prompts: &[&str]) -> Vec<Vec<u32>> {
    // Thread pool work-stealing; `&BpeTokenizer` é Sync -> zero travas, livre de data-race em tempo de compilação
    prompts.par_iter().map(|p| tokenizer.encode(p)).collect()
}
```
* ***Work-Stealing Deques*:** Crucial para *tokenization* em lote de *LLM*, onde o *prompt* 0 pode ter 8.192 *tokens* e os *prompts* 1–31 têm 20 *tokens*! O escalonamento estático do OpenMP deixa 31 *cores* ociosos esperando o *core* 0, enquanto o *work-stealing* do Rayon (ou `schedule(dynamic, 1)` do OpenMP) mantém todos os *cores* balanceados.

---

## 6. FFI *Zero-Copy* e o Protocolo DLPack

Para acelerar motores de serviço em Python sem reescrever toda a *stack* em C++/Rust, extensões nativas precisam cruzar a **fronteira FFI Python $\leftrightarrow$ Nativo** com:
1. *Overhead* mínimo de despacho de chamada,
2. **Liberação imediata do GIL** durante trabalho nativo, e
3. **Zero cópias de dados** ao passar tensores de múltiplos megabytes (`logits`, índices de blocos KV, *buffers* de *tokens*) entre PyTorch, NumPy, C++ e Rust.

### 6.1 `PyO3` / `maturin` (Rust) e `nanobind` (C++)

* **`PyO3` + `maturin` (Rust):** Constrói *wheels* Python PEP-517 diretamente de *crates* Cargo (`tokenizers` e `safetensors` são construídos dessa forma).
  ```rust
  use pyo3::prelude::*;

  #[pyfunction]
  fn encode_batch_parallel(py: Python<'_>, texts: Vec<String>) -> PyResult<Vec<Vec<u32>>> {
      // Libera o GIL para que threads do asyncio / despachante do PyTorch rodem concorrentemente!
      let results = py.allow_threads(|| {
          texts.par_iter().map(|t| native_bpe_encode(t)).collect()
      });
      Ok(results)
  }
  ```
* **`nanobind` (C++17):** Sucessor do `pybind11` (usado em extensões C++ modernas do PyTorch e *kernels* de serviço). Armazena metadados de tipos C++ em tabelas compactas em vez de objetos no *heap* do Python por tipo, entregando **despacho de chamada Python-para-C++ ~3x–5x mais rápido**, **binários `.so` ~2x–4x menores** e *wrappers zero-copy* nativos `nb::ndarray<nb::pytorch, float, nb::device::cuda>` com negociação automática de DLPack:
  ```cpp
  #include <nanobind/nanobind.h>
  #include <nanobind/ndarray.h>
  namespace nb = nanobind;

  void mask_logits_cpu(nb::ndarray<float, nb::ndim<2>, nb::c_contig, nb::device::cpu> logits,
                       nb::ndarray<const uint32_t, nb::ndim<2>, nb::device::cpu> allowed_mask) {
      float* ptr = logits.data();
      size_t B = logits.shape(0), V = logits.shape(1);
      nb::gil_scoped_release release; // Libera o GIL do Python durante o loop nativo OpenMP/SIMD
      // Opera diretamente na memória do tensor CPU de suporte do PyTorch!
  }
  ```

### 6.2 O Protocolo DLPack (`dlpack.h`, `DLManagedTensor`)

Ao passar um **tensor CUDA da GPU** (ou tensor da CPU) entre *frameworks* (ex.: PyTorch $\leftrightarrow$ Rust `candle`/CUDA customizado $\leftrightarrow$ C++ $\leftrightarrow$ JAX/CuPy), copiar dados pelo PCIe ou mesmo `cudaMemcpy` *device-to-device* na HBM é desperdício. **DLPack** é um **padrão C ABI** mínimo e estável (um único cabeçalho `dlpack.h`) que compartilha o ponteiro bruto do dispositivo e metadados sem copiar um único byte de tensor.

#### Anatomia Exata da *Struct* C (`dlpack.h`)
```c
typedef struct {
    DLDeviceType device_type; // ex., kDLCPU = 1, kDLCUDA = 2, kDLCUDAHost = 3 (pinned)
    int32_t device_id;        // Ordinal da GPU (0, 1, ...)
} DLDevice;

typedef struct {
    uint8_t code;  // kDLInt=0, kDLUInt=1, kDLFloat=2, kDLBfloat=4
    uint8_t bits;  // 8, 16, 32, 64
    uint16_t lanes;
} DLDataType;

typedef struct {
    void* data;          // Ponteiro bruto para GPU HBM ou RAM do Host
    DLDevice device;
    int32_t ndim;
    DLDataType dtype;
    int64_t* shape;      // Array com tamanhos das dimensões
    int64_t* strides;    // Strides em elementos (NULL ou array de comprimento ndim)
    uint64_t byte_offset;
} DLTensor;

typedef struct DLManagedTensor {
    DLTensor dl_tensor;
    void* manager_ctx;                            // Contexto com refcount do produtor (ex., c10::TensorImpl*)
    void (*deleter)(struct DLManagedTensor* self); // Callback invocado quando o consumidor termina!
} DLManagedTensor;
```

#### Protocolo de *Ownership* e Tempo de Vida Através da FFI
1. **Exportar (`__dlpack__`):** O produtor (ex.: PyTorch `tensor.__dlpack__()`) incrementa seu contador interno de referências de armazenamento, envolve um `DLManagedTensor` alocado no *heap* dentro de uma `PyCapsule` Python chamada **`"dltensor"`** e retorna a cápsula.
2. **Consumir (`from_dlpack`):** O consumidor (extensão Rust/C++) extrai o `DLManagedTensor*` da `PyCapsule`, valida `device_type`, `dtype` e `strides`, e **renomeia a cápsula de `"dltensor"` para `"used_dltensor"`** (para que o destrutor de cápsula do Python não faça *double-free*!).
3. **Computação *Zero-Copy*:** O consumidor lê/escreve `dl_tensor.data` diretamente no mesmo endereço de HBM da GPU ou RAM do *Host* (sincronizando em `__dlpack__(stream=...)` para que produtor e consumidor usem a *CUDA stream* correta!).
4. **Liberar:** Quando o consumidor descarta seu *handle* do tensor, ele chama `managed_tensor->deleter(managed_tensor)`, que decrementa o contador de referências do `StorageImpl` subjacente do PyTorch e libera o *wrapper* `DLManagedTensor`.

```mermaid
flowchart LR
    Py["Tensor Python (torch.Tensor na GPU 0)"] -->|"tensor.__dlpack__(stream)"| Cap["PyCapsule name='dltensor'"]
    Cap -->|"Extrair e renomear para 'used_dltensor'"| DMT["Struct C DLManagedTensor (ptr data, shape, strides, device, deleter)"]
    DMT -->|"Empréstimo Zero-Copy (Sem H2D/D2D)"| Native["Extensão Nativa C++ / Rust (Lê/Escreve o Mesmo Ponteiro HBM)"]
    Py -.->|"Aponta para"| HBM["Alocação Física na HBM da GPU 0"]
    Native -.->|"Aponta para a mesma"| HBM
    Native -->|"Ao Descartar: invoca deleter(self)"| DecRef["Decrementa Refcount do Produtor"]
```

---

## 7. Sequência *Hot Path Zero-Copy* de Ponta a Ponta

Os diagramas abaixo traçam um único passo de controle de inferência: *tokenization* em lote em Rust *multi-core* (com o GIL liberado), passagem de IDs de *tokens pinned* para o PyTorch via DLPack, lançamento da passagem *forward* na GPU e aplicação de uma máscara de *logits zero-copy* na GPU/CPU de volta através da FFI:

```mermaid
sequenceDiagram
    autonumber
    participant Py as "Loop de Serviço Python (GIL Retido)"
    participant Rust as "Extensão Rust PyO3 (Rayon + SIMD)"
    participant Pinned as "Memória Pinned Host / HBM"
    participant GPU as "CUDA Stream da GPU"

    Py->>Rust: encode_batch(prompts)
    Rust->>Py: py.allow_threads() - Libera o GIL
    Note over Py: Servidor Asyncio / HTTP trata novas requisições concorrentemente
    Rust->>Rust: BPE paralelo com Rayon + varredura UTF-8 SIMD em 8 cores
    Rust->>Pinned: Escreve token_ids no buffer alinhado DLManagedTensor
    Rust-->>Py: Readquire GIL, retorna PyCapsule("dltensor")
    Py->>Py: torch.from_dlpack(capsule) (wrap 0-copy, renomeia para "used_dltensor")
    Py->>GPU: cudaMemcpyAsync(H2D) + lança passagem forward do Transformer
    GPU-->>Pinned: Escreve logits [B, V] diretamente na HBM da GPU
    Py->>Rust: apply_grammar_mask(logits.__dlpack__(stream))
    Rust->>Py: Libera GIL, valida ponteiro kDLCUDA + strides
    Rust->>GPU: Lança kernel fusionado de máscara na mesma CUDA stream (0 cópias)
    Rust-->>Py: Readquire GIL, retorna, e invoca deleter() ao descartar cápsula
```

---

## Navegação

* **Anterior:** [03 — Internals do Linux para E/S e Memória](./03-linux-internals-for-io-and-memory.md)
* **Subir:** [Índice do Estágio 1](./README.md)
* **Próximo:** [05 — Profiling em Python](./05-python-profiling.md)
