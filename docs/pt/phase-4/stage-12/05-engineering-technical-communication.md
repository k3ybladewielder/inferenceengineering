# 05 — Comunicação Técnica de Engenharia

[← Análise de Fronteira de *Pareto*](./04-pareto-frontier-analysis.md) · [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md) · [Próximo: Visão Geral do Estágio 12 →](./README.md)

---

Escrever um *teardown* de sistemas confiável significa conectar números de latência de alto nível da aplicação até as instruções exatas executando no silício da GPU, enquanto empacota tudo para que outro engenheiro consiga reproduzir o resultado de forma independente. Este guia define a estrutura, o fluxo de inspeção de compilador e os padrões de artefatos para relatórios rigorosos de engenharia de inferência.

## Conceitos e Terminologia Fundamentais

Cada termo técnico, representação de compilador, contador de hardware de GPU e conceito de reprodutibilidade usado neste documento é definido abaixo em ordem de dependência:

* ***Engineering Teardown*, Hipótese Falseável e *Ablation Toggles*:** Um ***teardown*** é um relatório empírico de sistemas que prova *por que* uma mudança de desempenho funciona. Ele começa com uma **hipótese falseável** (uma predição quantitativa específica que os dados podem refutar) e usa ***ablation toggles*** (habilitando ou desabilitando uma *flag* de otimização por vez) para que cada aceleração seja atribuída à sua causa exata.
* ***SLA*, Joelho de *Pareto*, `TTFT`/`ITL`/`TPOT`/`E2E`, `P50`/`P95`/`P99` e *eCDF*:** Um ***Service Level Agreement* (*SLA*)** define limites rígidos de latência; o **joelho de *Pareto*** é o ponto operacional ótimo de *throughput*-versus-latência na curva de *trade-off* em conformidade com o *SLA*. Latências ***TTFT*** (*Time to First Token*), ***ITL*** (*Inter-Token Latency*), ***TPOT*** (*Time Per Output Token*) e ***E2E*** (*End-to-End*) são reportadas nos percentis ***P50*/*P95*/*P99*** e plotadas como ***eCDFs*** (*Empirical Cumulative Distribution Functions*) em vez de médias.
* ***Open-Loop Poisson* ($\lambda$), `ignore_eos` e `client_dispatch_skew`:** ***Open-loop Poisson* ($\lambda$)** despacha requisições em um cronograma exponencial independente do tempo de conclusão do servidor. **`ignore_eos`** força contagens fixas de *tokens* de saída para comparação justa de sistemas. **`client_dispatch_skew`** mede quão atrasado o *event loop* do cliente enviou uma requisição em relação ao seu *timestamp* agendado.
* **Invariantes de Hardware/Software (`SKU`, `VBIOS`, `CUDA`/`cuBLAS`/`NCCL`, `NVLink`, `NUMA`, `DVFS`):** Propriedades fixas do ambiente registradas antes do *benchmarking*: ***GPU SKU*** (modelo exato do *chip*), ***VBIOS*** (*firmware* da GPU), ***CUDA*/*cuBLAS*/*NCCL*** (bibliotecas NVIDIA de computação, álgebra linear e comunicação multi-GPU), **`nvidia-smi topo -m`** (topologia de interconexão *PCIe* vs. ***NVLink***), ***NUMA*** (vinculação de memória de CPU multi-soquete) e *clocks* travados para impedir deriva de *boost* por ***DVFS*** (*Dynamic Voltage and Frequency Scaling*).
* **Limites *Roofline*, Utilização de Largura de Banda de Memória e *Warp*:** **Limites *Roofline*** classificam um *kernel* como limitado por largura de banda de memória ou velocidade de computação. Em GPUs NVIDIA, um ***warp*** é um grupo síncrono de 32 *threads* executando juntas dentro de um ***Streaming Multiprocessor* (*SM*)** — o bloco computacional central de uma GPU.
* **Hierarquia de Memória da GPU (`HBM`, `L1/L2`, `Shared Memory / SMEM`, `Local Memory`, `TMA`, `cp.async`):** ***HBM*** é memória grande e mais lenta fora do *chip* da GPU; ***L1*/*L2*** são *caches* em hardware; ***Shared Memory* (*SMEM*)** é memória *scratchpad* rápida no *chip* compartilhada por um ***CTA* (*Cooperative Thread Array* / *threadblock*)** de *warps*. **`cp.async`** e o ***TMA* (*Tensor Memory Accelerator*, `UTMALDG`)** da arquitetura Hopper copiam dados da *HBM* para a *SMEM* assincronamente em segundo plano enquanto os ***Tensor Cores*** executam matemática matricial (**`wgmma` / `QGMMA`**).
* **Pilha de *Lowering* do Compilador de GPU (`DSL`, `MLIR`, `SSA`, `LLVM IR`, `TTIR`, `TTGIR`, `PTX`, `SASS`):** *Kernels* Python de alto nível do ***Triton*** (uma ***DSL***, *Domain-Specific Language*) passam por quatro estágios de *lowering*:
  1. ***TTIR* (*Triton IR*, `.ttir`):** ***MLIR*** (*Multi-Level Intermediate Representation*) independente de alvo em forma ***SSA* (*Static Single Assignment*)**, onde cada variável é atribuída uma única vez para que fusão algébrica (ex.: unir ***RMSNorm***, escala ***FP8*** e *casting*) possa ser verificada.
  2. ***TTGIR* (*Triton GPU IR*, `.ttgir`):** Atribuição de *layout* ciente do alvo verificando cargas de memória de 128 bits **coalescidas** (combinando leituras de *threads* adjacentes em uma única transação) e *pipelining* assíncrono (`num_stages`).
  3. ***PTX* (*Parallel Thread Execution*, `.ptx`):** *Assembly* virtual e portátil da NVIDIA emitido a partir do ***LLVM IR*** usando registradores virtuais infinitos.
  4. ***SASS* (*Streaming Assembler*):** O código de máquina binário nativo real para arquiteturas específicas de GPU (`sm_80` Ampere, `sm_89` Ada, `sm_90a` Hopper, `sm_100a` Blackwell), compilado pelo **`ptxas`** em um binário **`.cubin`** e extraído via **`cuobjdump --dump-sass`**.
* **Diagnósticos de *SASS* e *Nsight Compute* (`ncu`):** **`ncu`** é o *profiler* de contadores de hardware da NVIDIA. Sinais-chave incluem:
  * ***Register Spilling* (`STL`/`LDL`, `.local`):** Transbordamento do limite de 255 registradores por *thread* para a memória **`.local`** lenta fora do *chip* na *HBM*.
  * ***Occupancy*:** Razão de *warps* ativos em um *SM* para o máximo do hardware, necessária para esconder latência da *HBM*.
  * **Barreiras de *Scoreboard* (`DEPBAR`) e `stall_long_scoreboard`:** Instruções de espera em hardware onde *warps* pausam até cargas assíncronas de memória terminarem.
  * **Conflitos de Banco na *Shared-Memory* e *XOR Swizzling*:** Contenção quando *threads* atingem o mesmo banco de memória *SMEM* simultaneamente; eliminada permutando índices de *tile* (***XOR swizzling***).
  * ***Warp Divergence* vs. Predicação:** Serialização quando *threads* em um *warp* seguem ramificações `if/else` diferentes (`bra`), versus execução condicional sem desvio (**predicação**, `selp`).
  * **Saturação de *Pipe* (`ALU` / `MIO` / *Tensor*):** Se a execução está gargalada na matemática matricial de *Tensor Cores* ou nos *pipes* vetoriais ***ALU*** (*Arithmetic Logic Unit*) / ***MIO*** (*Memory Input/Output*, ex.: codificação posicional ***RoPE*** ou *softmax*).
* ***Digest* de Contêiner *OCI* (`@sha256`), `JSONL` (`.jsonl.zst`), `Makefile` e `Polars`:** Um ***digest* de contêiner *OCI* (`@sha256:...`)** é uma impressão digital criptográfica imutável de uma imagem Docker/contêiner (diferentemente de *tags* mutáveis `:latest`). ***JSONL*** (*JSON Lines*, comprimido com Zstandard como **`.jsonl.zst`**) armazena um registro bruto de requisição por linha. Um **`Makefile`** automatiza a reprodução (`make reproduce`), e **`Polars`** é uma biblioteca rápida de *DataFrame* usada para agregar *traces* em gráficos.

---

## 1. Estruturando *Teardowns* Arquiteturais de Engenharia de Sistemas

Um *teardown* credível de engenharia de inferência **não** é um *post* de *blog* de *marketing* exibindo gráficos de barras sem rótulos ("*Engine X* é 2,4× mais rápida!"). É um artigo empírico de sistemas projetado para que um engenheiro sênior cético possa verificar a cadeia causal desde o ***SLA* da aplicação** até os ***slots* de emissão de instruções da GPU** e reproduzir cada número em hardware independente.

### A Estrutura Canônica de *Teardown* em 6 Seções

| Seção | Propósito e Conteúdo Obrigatório | Modo de Falha Prevenido |
| :--- | :--- | :--- |
| **1. Hipótese e Afirmação Falseável** | Declare antecipadamente uma predição quantitativa fundamentada na física (ex.: *"Habilitar KV Cache FP8 + FlashInfer reduz o TPOT de decode do Llama-3-70B em 28% em $B=64$, movendo o joelho de Pareto conforme P99 de 1.450 para 1.920 tok/s/GPU"*). | Seleção tendenciosa *post-hoc* e afirmações qualitativas vagas. |
| **2. Configuração Experimental e Carga** | ID exato do modelo + SHA-256 dos pesos, receita de quantização, distribuições de *tokens* de *prompt*/saída (histogramas/quantis), grade *open-loop Poisson* $\lambda$, ajuste de `ignore_eos` e limites explícitos de *SLA*. | Comparar orçamentos incompatíveis de *tokens* ou artefatos sintéticos de comprimento fixo. |
| **3. Invariantes de Hardware e Software** | *SKU* da GPU, *VBIOS*, versão do *driver*, versões de *CUDA*/*cuBLAS*/*NCCL*, *SHA* de *commit git* da *engine*, *clocks* travados de *SM*/*HBM*, `nvidia-smi topo -m` (topologia *PCIe*/*NVLink*), vinculação *NUMA* e *digest* do contêiner. | Atribuir deriva de hardware/*driver* ou *boost DVFS* a mudanças de software. |
| **4. Medições Empíricas** | Tabelas completas de percentis (`P50/P95/P99` para *TTFT*, *ITL*, *TPOT*, *E2E*), gráficos *eCDF*, curvas de *Pareto* mascaradas por *SLA* e ***ablation toggles* passo a passo** (isolando cada *flag*/*kernel* independentemente). | Esconder latência de cauda atrás de médias ou empacotar 5 mudanças em um único delta não atribuído. |
| **5. Análise de Causa Raiz no Silício** | Conecte deltas macro de latência a limites *Roofline*, contadores de hardware do *Nsight Compute* (`ncu`), utilização de largura de banda de memória, distribuições de *stall* de *warps* e inspeção de *IR*/*PTX*/*SASS*. | Tratar *engines* como caixas-pretas mágicas sem provar *por que* uma mudança funcionou. |
| **6. Artefatos de Reprodutibilidade** | *Digests* de contêiner *OCI* fixados, *seeds* determinísticas, *script* executor de comando único, *traces JSONL* brutos por requisição e código automatizado de geração de figuras. | Capturas de tela não verificáveis e irreprodutibilidade do tipo "funciona no meu *cluster*". |

---

## 2. Lendo e Anotando a Pilha de *Lowering* do Compilador de GPU (*IR* → *PTX* → *SASS*)

Para provar que uma otimização de *kernel* eliminou genuinamente idas e vindas redundantes à *HBM*, *spills* de registradores ou conflitos de banco na memória compartilhada, engenheiros de sistemas inspecionam todos os quatro estágios de *lowering* do código Python/*Triton* de alto nível até o código de máquina nativo do hardware — rastreando como um `tl.load` ou `torch.matmul` de alto nível compila para instruções reais de silício:

### 2.1 Estágios 1 e 2: *Triton TTIR* e *TTGIR*

Ao escrever ou auditar *kernels Triton* (`TRITON_DUMP_IR=1` ou inspecionando `~/.triton/cache/<hash>/`), o *Triton* emite duas representações intermediárias *MLIR* antes do *LLVM*:

1. ***TTIR* (*Triton IR* — `.ttir`):** Forma *SSA* de *tensor-tile* independente de alvo (`tt.load`, `tt.dot`, `arith.mulf`, `tt.store`). Verifica fusão algébrica: ex., confirmando que `RMSNorm` + `FP8 scale` + `cast` fundiram-se em um único `tt.store` em vez de materializar um tensor *FP16* intermediário na *HBM* global.
2. ***TTGIR* (*Triton GPU IR* — `.ttgir`):** Atribuição de *layout* físico ciente do alvo. Anotações cruciais para auditar:
   * `#triton_gpu.blocked<{sizePerThread = [1, 8], threadsPerWarp = [4, 8], warpsPerCTA = [4, 1]}>` — verifica cargas vetoriais contíguas coalescidas de 128 bits (`8 x fp16`) ao longo da dimensão interna.
   * `triton_gpu.async_copy_global_to_shared` / `tt_nvgpu.wgmma` — confirma que o *pipelining* assíncrono `cp.async` / *TMA* do Hopper (`num_stages >= 3`) sobrepõe a latência da memória global à matemática dos *Tensor Cores*.
   * **Bandeira Vermelha — `triton_gpu.convert_layout`:** Conversões excessivas de *layout* passando pela memória compartilhada (`alloc_tensor`) indicam *layouts* incompatíveis entre produtor/consumidor que queimam largura de banda da memória compartilhada e barreiras (`gpu.barrier`).

### 2.2 Estágio 3: *NVIDIA PTX* (*ISA* Virtual — `.ptx`)

O `ptxas` compila *LLVM IR* para ***PTX* (*Parallel Thread Execution*)** — uma linguagem *assembly* tipada, com registradores virtuais infinitos e portátil entre gerações de *SM* da NVIDIA:

```ptx
// Trecho exemplo de PTX: carga global não coerente vetorizada de 128 bits + MMA Hopper
ld.global.nc.v4.b32 {%r12, %r13, %r14, %r15}, [%rd4];   // Carga coalescida de 16 bytes
cp.async.cg.shared.global [%r20], [%rd8], 16;          // Cópia assíncrona 16B contorna L1 -> SMEM
wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16 ... // MMA Tensor Core Warp-Group Hopper
```

**O que Procurar no *PTX*:**
* **Largura de Vetorização:** `ld.global.v4.b32` (128 bits) vs. escalar `ld.global.f16` (16 bits, desperdiçando $8\times$ *slots* de emissão de instruções!).
* **Predicação e Ramificações Divergentes:** `@%p1 bra BB_SLOW;` dentro de *loops* internos sinaliza divergência de *warp*; simples `@%p1 selp.b32` indica predicação sem desvio.
* **Qualificadores de Espaço de Memória:** Verifique `.shared`, `.global` intencionais e ausência de cargas/armazenamentos não intencionais `.local` (`.local` significa registradores transbordados — *spilled registers*!).

### 2.3 Estágio 4: *SASS* (*Streaming Assembler* Nativo via `cuobjdump` / `ncu`)

*PTX* **não** é o que executa no silício — o `ptxas` executa alocação de registradores, escalonamento de instruções e inserção de barreiras de *scoreboard* para emitir ***SASS***, a *ISA* microarquitetural binária real para `sm_80` (Ampere), `sm_89` (Ada), `sm_90a` (Hopper) ou `sm_100a` (Blackwell).

Extraia o *SASS* diretamente de um `.cubin` compilado ou objeto compartilhado PyTorch/*Triton*:
```bash
# Extrair SASS para todos os cubins embutidos em uma extensão compilada ou cache Triton
cuobjdump --dump-sass kernel.cubin > kernel.sass

# Ou inspecionar SASS do kernel ao vivo correlacionado com linhas-fonte + motivos de stall via Nsight Compute
ncu --set full --kernel-name regex:flash_fwd -o profile_report python bench_step.py
```

**Lendo e Anotando Instruções *SASS* Reais:**

```text
/*01a0*/  LDG.E.128.CONSTANT R4, [R2.64] ;       /* Carga global coalescida de 128 bits em R4..R7 */
/*01b0*/  LDGSTS.E.BYPASS.128 [UR4], [R8.64] ;   /* Assíncrono global->shared contornando cache L1 */
/*01c0*/  UTMALDG.2D [UR6], [UR8] ;              /* Carga assíncrona de tensor 2D Hopper TMA para SMEM */
/*01d0*/  DEPBAR.LE SB0, 0x0 ;                   /* Aguarda Scoreboard 0 até carga assíncrona pousar */
/*01e0*/  QGMMA.64x128x16.F32.F16.F16 R16, descA, descB ; /* MMA Tensor Core Warp-Group Hopper */
/*01f0*/  STS.128 [R12], R24 ;                   /* Escrita 128 bits em Shared Memory (checar conflitos de banco) */
/*0200*/  STL.64 [R1+0x10], R30 ;                /* BANDEIRA VERMELHA: Spill de registrador em memória local! */
```

**Cinco Diagnósticos de Alto Sinal em *SASS* e `ncu` para *Teardowns*:**
1. ***Register Spilling* (`STL` / `LDL`):** Indica que a pressão de registradores da *thread* excedeu o limite de hardware de 255 registradores (ou teto `--maxrregcount`), transbordando variáveis para **memória local fora do *chip* na *HBM*** (cacheada em L1/L2, catastrófica sob pressão). Correção: reduza o tamanho do *tile* (`BLOCK_M/N`) ou a profundidade de *unroll*.
2. **Ocupação vs. Contagem de Registradores:** Impresso em `cuobjdump --dump-resource-usage` (`REG:128 STACK:0 SHARED:49152`). No Hopper ($65.536$ registradores de 32 bits/*SM*), $128$ registradores/*thread* limita *threads* ativas a $65.536 / 128 = 512$ *threads*/*SM* ($25\%$ de ocupação teórica), o que pode ser insuficiente para esconder a latência da *HBM* durante o *decode*.
3. **Travamentos Longos de *Scoreboard* (`stall_long_scoreboard` no `ncu`):** *Warps* travados esperando no `DEPBAR` por retornos globais de memória `LDG` / `UTMALDG` — a assinatura direta em hardware de um ***kernel* de *decode* limitado por largura de banda de memória** ou *pipelining* de software `num_stages` insuficiente.
4. **Conflitos de Banco na *Shared-Memory* (`l1tex__data_bank_conflicts_pipe_lsu_mem_shared`):** Instruções `LDS`/`STS` repetindo entre os 32 bancos da memória compartilhada; resolvido em *TTGIR*/*CUDA* via *XOR swizzling* dos índices de coluna do *tile*.
5. **Emissão Dupla (*Dual-Issue*) e Saturação de *Pipe*:** Checar `sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed` no `ncu` prova se o *prefill* realmente satura os *Tensor Cores* ($>75\%$) ou trava nos *pipes* `ALU`/`MIO` em *softmax*/*RoPE*/desempacotamento de desquantização.

---

## 3. Empacotando Artefatos 100% Reproduzíveis

Um *teardown* de engenharia sem artefatos reproduzíveis decai em semanas conforme contêineres *upstream* e dependências `pip` mudam. Empacote todo *benchmark* publicado como um **pacote de verificação autocontido e imutável**:

### 3.1 *Checklist* de Artefatos

1. ***Digest* de Contêiner *OCI* Fixado (Nunca `:latest`):**
   ```dockerfile
   # Fixar digest exato do manifesto SHA-256, não tag mutável
   FROM nvcr.io/nvidia/vllm@sha256:8f3c9e1a... AS runtime
   ```
2. **Manifesto Automatizado de Ambiente (`env_manifest.json`):** Capturado automaticamente na inicialização antes da fase de *warmup*:
   * `nvidia-smi --query-gpu=name,vbios_version,driver_version,clocks.sm,clocks.mem,power.limit --format=csv`
   * `nvidia-smi topo -m` (verificação de *switch NVLink*/*PCIe*)
   * `pip freeze`, `git rev-parse HEAD`, `uname -a`, `lscpu` e todas as *flags* de *CLI* da *engine* + variáveis de ambiente (`NCCL_*`, `VLLM_ATTENTION_BACKEND`, `FLASHINFER_*`).
3. ***Seeds* Determinísticas:** Passe *seeds* explícitas para amostradores de *dataset*, geradores de entre-chegadas *open-loop Poisson* e amostragem de requisição (`temperature=0` ou *seed* fixa) para que execuções independentes reproduzam deslocamentos idênticos de chegada e sequências idênticas de *prompts*.
4. ***Traces JSONL* Brutos Imutáveis por Requisição (`traces/<config_id>.jsonl.zst`):** Nunca publique apenas CSVs agregados ou gráficos PNG! Reter registros brutos por requisição permite que terceiros recomputem qualquer quantil, verifiquem `client_dispatch_skew`, filtrem casos de borda ou plotem limiares alternativos de *SLA*:
   ```json
   {
     "config_id": "vllm-0.6.4-llama70b-fp8-tp4-rps16",
     "req_id": 412,
     "seed": 42,
     "prompt_tokens": 1842,
     "output_tokens": 318,
     "t_scheduled_ns": 1732482012045120000,
     "t_dispatch_ns": 1732482012045410000,
     "t_first_token_ns": 1732482012289100000,
     "token_timestamps_ns": [1732482012289100000, 1732482012316400000, "..."],
     "status": "ok"
   }
   ```
5. **Plotagem e Verificação Declarativas em Um Comando (`Makefile`):** `make reproduce` baixa o *digest* fixado, executa o *warmup* + varredura *open-loop*, grava `.jsonl.zst`, roda o *script* de agregação Python/*Polars* e regenera cada gráfico de *Pareto* SVG/PNG e *eCDF* publicado no artigo.

---

## 4. Fluxo de Trabalho de *Teardown* Reproduzível e Verificação

```mermaid
flowchart TD
    Hyp["1. Hipótese Falseável (Predição Física e Roofline)"] --> Env["2. Digest OCI Fixado + Clocks GPU Travados + Manifesto Env"]
    Env --> Run["3. Varredura Open-Loop Determinística (Poisson com Seed + ShareGPT)"]
    Run --> Raw["4. Telemetria JSONL Bruta por Requisição (.jsonl.zst)"]
    Run --> Prof["5. Auditoria de Silício (Triton TTIR/TTGIR -> PTX -> cuobjdump SASS e ncu)"]
    Raw --> Plot["6. Filtro SLA Automatizado e Script de Gráfico Pareto"]
    Prof --> Teardown["7. Teardown Publicado (Afirmações + Ablações + Prova no Silício)"]
    Plot --> Teardown
```

---

## 5. Sequência de Reprodução por Leitor Externo e Validação de Afirmações

```mermaid
sequenceDiagram
    participant Reader as "Revisor Externo"
    participant Repo as "Repo de Artefatos do Teardown"
    participant Docker as "Contêiner OCI Fixado"
    participant Prof as "cuobjdump e Nsight Compute"

    Reader->>Repo: "1. Clonar repo + inspecionar Makefile e digests SHA-256"
    Reader->>Repo: "2. Rodar plot_pareto.py nos traces JSONL arquivados (verificar matemática e máscara SLA)"
    Repo-->>Reader: "Gráficos Pareto exatos e tabelas P50/P95/P99 batem com figuras publicadas"
    Reader->>Docker: "3. Iniciar contêiner fixado na GPU alvo com clocks travados"
    Docker->>Docker: "4. Executar warmup + harness open-loop Poisson com seed"
    Docker-->>Reader: "Emitir novo trace JSONL bruto + env_manifest.json"
    Reader->>Prof: "5. Rodar ncu + cuobjdump --dump-sass no kernel alvo"
    Prof-->>Reader: "Confirmar zero spills STL, LDG/WGMMA 128-bit e motivos de stall batem com afirmação"
```

---

## Navegação

* **Anterior:** [← 04 — Análise de Fronteira de *Pareto*](./04-pareto-frontier-analysis.md)
* **Subir:** [Visão Geral do Estágio 12](./README.md) · [Docs Principais](../../README.md) · [Syllabus](../../syllabus.md)
