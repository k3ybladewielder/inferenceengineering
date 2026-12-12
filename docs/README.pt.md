# LLM Inference Engineering — Roadmap de Estudos

[English (Default)](./README.md) · **Português** · [简体中文](./README.zh-cn.md)

Base documental e curricular de **Engenharia de Inferência de LLMs (24 Semanas · 4 Fases · 12 Estágios · 60 Módulos · 12 Projetos com *Benchmarks*)**, projetada para conduzir engenheiros da física de hardware *bare-metal*, hierarquias de memória e *kernels* de GPU customizados até *serving engines* em produção, quantização, inferência distribuída e desagregada, *autoscaling* FinOps, roteamento inteligente e arquiteturas de *fallback* em *edge*.

Acesse também o [**Roadmap Interativo (`index.html`)**](../index.html) para navegar visualmente pelas fases e acompanhar o progresso diretamente no navegador.

## Idiomas Disponíveis

* **English (`en/`, padrão):** [Overview](./en/README.md) · [Complete Syllabus](./en/syllabus.md) · [24-Week Schedule](./en/schedule.md)
* **Português (`pt/`):** [Visão Geral](./pt/README.md) · [Syllabus Completo](./pt/syllabus.md) · [Cronograma de 24 Semanas](./pt/schedule.md)
* **简体中文 (`zh-cn/`):** [课程概览](./zh-cn/README.md) · [完整教学大纲](./zh-cn/syllabus.md) · [24周执行计划](./zh-cn/schedule.md)

---

## Como Estudar Iterativamente Usando a Página

O roadmap foi desenhado para funcionar como um ambiente de estudo iterativo em ciclo contínuo, integrando a página interativa ([`index.html`](../index.html)), os guias de estágio em HTML (`pages/`) e os módulos teóricos em Markdown (`docs/`).

1. **Abra a página principal e configure o ambiente**
   * Abra [`../index.html`](../index.html) diretamente no navegador ou sirva a raiz do repositório localmente (`python3 -m http.server`).
   * Escolha o idioma no seletor superior (`PT`, `EN` ou `简体中文`). A preferência de idioma fica salva em `localStorage` (`ie_lang_v1`) e é compartilhada entre todas as páginas.

2. **Escolha o foco da iteração usando filtros e busca**
   * Na página principal, utilize os filtros de status (`Todos`, `Pendentes`, `Concluídos`) para isolar o que ainda falta estudar e a barra de busca para localizar conceitos ou ferramentas específicas (por exemplo: `KV Cache`, `Triton`, `PagedAttention`, `RDMA`).
   * Siga a ordem sequencial das **Fases 1 a 4** caso esteja começando do zero, pois cada estágio assume domínio gradual da física de hardware, primitivas de *serving* e fundamentos de *kernels* introduzidos nos estágios anteriores.

3. **Estude pela página do estágio e pelos módulos detalhados**
   * Entre na página de cada fase (por exemplo, [Fase 1 em Português](../pages/pt/phase-1/index.html)) ou abra diretamente a página do estágio (por exemplo, [Estágio 01](../pages/pt/phase-1/stage-01.html)) para consultar a visão geral do estágio (`.stage-guide`), índice de tópicos, entregável ou projeto prático e o status de conclusão.
   * Aprofunde cada tópico pelos **5 módulos por estágio** em `pages/docs/` (com equações renderizadas via KaTeX, diagramas Mermaid e barra superior de progresso de leitura) ou leia os arquivos originais em Markdown dentro de `docs/<idioma>/`.

4. **Execute os *benchmarks* e projetos antes de marcar a conclusão**
   * Marque um estágio como concluído somente após implementar e validar empiricamente seu entregável ou projeto de portfólio (*scripts* de *profiling*, calculadoras de *KV Cache*, *kernels* em Triton, *serving engines* ou *pipelines* de FinOps).
   * O progresso fica salvo localmente no navegador (`inference_engineering_roadmap_v1`) e sincroniza automaticamente entre o roadmap principal, as páginas de fase, as páginas de estágio e os três idiomas.

5. **Revise empiricamente antes de avançar**
   * Ao iniciar uma nova fase, filtre por `Concluídos` para revisar rapidamente limites do modelo *Roofline*, fórmulas de *KV Cache* e *trade-offs* de SLO das fases anteriores — em especial a **Fase 1**, que fundamenta todos os cálculos de latência, largura de banda de memória e *MFU*.
   * Siga a cadência recomendada de **segunda a sábado** ao longo de 24 semanas detalhada no [Cronograma de 24 Semanas](./pt/schedule.md), ou utilize `Resetar progresso` quando quiser reiniciar um ciclo completo de estudos.

---

## Estrutura de Pastas

```text
inferenceengineering/
├── index.html                        # Página inicial interativa (PT / EN / ZH-CN)
├── docs/
│   ├── README.md                     # Guia central da documentação (Inglês, padrão)
│   ├── README.pt.md                  # Guia central em Português
│   ├── README.zh-cn.md               # Guia central em Chinês Simplificado
│   ├── infe-eng-page2.gif            # GIF de demonstração do roadmap interativo
│   ├── en/                           # Currículo completo em Inglês
│   │   ├── README.md · syllabus.md · schedule.md
│   │   └── phase-1/ .. phase-4/      # 12 estágios · 60 módulos teóricos
│   ├── pt/                           # Currículo completo em Português
│   │   ├── README.md · syllabus.md · schedule.md
│   │   └── phase-1/ .. phase-4/
│   └── zh-cn/                        # Currículo completo em Chinês Simplificado
│       ├── README.md · syllabus.md · schedule.md
│       └── phase-1/ .. phase-4/
└── pages/
    ├── en/ · pt/ · zh-cn/            # Páginas HTML de fases e estágios com sincronização
    └── docs/                         # Páginas HTML renderizadas dos Markdowns
```
