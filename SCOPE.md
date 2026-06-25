# SCOPE — Triagem Automática de Bug Reports com LLMs

> Documento de fechamento de escopo para **aprovação antes da implementação**.
> Leia, comente e aprove (ou ajuste os "Pontos em aberto" no final).

---

## 1. Objetivo e pergunta de pesquisa

Avaliar a capacidade de **LLMs** de automatizar a triagem de bugs, prevendo a
**severidade** de um relatório a partir apenas da sua **descrição textual**.

**Pergunta:** um LLM open-source pequeno, ajustado com PEFT/LoRA neste dataset,
consegue se aproximar (ou superar) de um modelo proprietário via API na
classificação de severidade — e quanto o fine-tuning melhora sobre o baseline
zero/few-shot?

---

## 2. Dataset (real vs. descrição inicial)

Fonte: [`AndressaStefany/bug-reports`](https://huggingface.co/datasets/AndressaStefany/bug-reports)
— ~**421.006** linhas, split único `train`, origem Eclipse/Bugzilla.

⚠️ **A inspeção do dataset revelou diferenças em relação ao briefing inicial.**
Ajustei o escopo ao que de fato existe:

| Briefing original | Realidade do dataset | Decisão |
|---|---|---|
| Features: `summary` + `description` | Só existe **`description`** (não há `summary`) | Usar apenas `description` como entrada |
| Alvos: `severity`, `priority`, `component` | Existe `bug_severity`; **não há** `priority` nem `component` | Alvo principal = **`bug_severity`** |
| — | Também há `bug_status` e `resolution` (categóricos) | Não usar como alvo (são estados de workflow, não previsíveis pela descrição) |

**Colunas:** `_id`, `bug_id`, `description`, `bug_severity`, `bug_status`, `resolution`.

**Alvo `bug_severity` (7 classes, padrão Bugzilla):**
`blocker`, `critical`, `major`, `normal`, `minor`, `trivial`, `enhancement`.

Dois pontos críticos da tarefa:
- **`enhancement` não é severidade** (é tipo de issue). Proposta: **removê-la** →
  problema com 6 classes. *(configurável em `config.yaml`)*
- **Forte desbalanceamento** (a classe `normal` domina). Por isso o **F1-macro** é a
  métrica principal, não a acurácia. A EDA (notebook 01) vai quantificar a
  distribuição exata e podemos discutir uma variante **binária**
  (severo: blocker/critical/major × não-severo: normal/minor/trivial) se o
  multiclasse ficar instável.

---

## 3. Metodologia — três cenários comparados

Todos resolvem a **mesma** tarefa (descrição → severidade) e são avaliados no
**mesmo conjunto de teste**, garantindo comparação justa.

| # | Cenário | Modelo (proposta) | Abordagem |
|---|---|---|---|
| 1 | **Baseline** | Qwen2.5-1.5B-Instruct (open-source) | Zero-shot e few-shot prompting |
| 2 | **Fine-tuning** | Mesmo modelo do baseline | PEFT/**LoRA** (QLoRA 4-bit) via `trl` SFTTrainer |
| 3 | **Benchmark** | **Claude Haiku 4.5** (API) | Few-shot prompting |

Comparar 1↔2 isola o ganho do fine-tuning; comparar 2↔3 posiciona o modelo
ajustado frente a um proprietário de ponta.

> **Nota sobre o modelo de benchmark:** o briefing citou "Claude 3 Haiku", que
> está **descontinuado**. O equivalente atual é **Claude Haiku 4.5**
> (`claude-haiku-4-5`) — mais capaz e mais barato. Mantemos GPT-4o-mini como
> alternativa configurável. Decisão final em "Pontos em aberto".

> A escolha do LLM open-source (Qwen2.5-1.5B) é uma sugestão; alternativas
> igualmente válidas: Llama-3.2-3B-Instruct, Phi-3.5-mini. Definimos na EDA.

---

## 4. Pré-processamento e divisão dos dados

1. **Carga** do dataset via `datasets`; conversão para **Polars** (ETL principal).
2. **Limpeza:** remover descrições nulas/curtas (< 20 chars); truncar textos muito
   longos (o dataset tem descrições de até ~373k chars); normalizar rótulos.
3. **Filtro de classes:** remover `enhancement` (configurável).
4. **Subamostragem estratificada:** o dataset tem 421k linhas — desnecessário e
   caro para LLMs. Proposta: amostra de **~10.000** exemplos preservando a
   proporção das classes *(ajustável)*.
5. **Split estratificado:** treino / validação / teste = **70 / 10 / 20**, com
   `random_seed` fixo para reprodutibilidade. O **mesmo split de teste** alimenta
   os três cenários.
6. Persistir em `data/processed/` (Parquet).

---

## 5. Métricas e avaliação

- **Acurácia**, **F1-macro** (principal, por causa do desbalanceamento) e
  **F1-weighted**.
- **Matriz de confusão** (seaborn) por cenário.
- Tabela comparativa final dos três cenários + análise qualitativa de erros.
- Saídas em `results/metrics/` (JSON/CSV) e `results/figures/` (PNG).

---

## 6. Ambiente e hardware ⚠️

Ponto prático importante para o cronograma:

- **`bitsandbytes` (quantização 4/8-bit) é essencialmente CUDA-only.** No seu
  **macOS (Apple Silicon)** ele não roda. Por isso ele está marcado como
  dependência **apenas-Linux** no `pyproject.toml`.
- **Plano de execução por etapa:**
  - **Local (Mac):** EDA, pré-processamento (Polars), baseline em CPU/MPS (modelos
    pequenos) e o benchmark via API rodam bem.
  - **Fine-tuning QLoRA (Cenário 2):** precisa de **GPU NVIDIA** → recomendo
    **Google Colab / Kaggle** (GPU grátis) ou uma instância cloud. O `config.yaml`
    e os scripts serão escritos para rodar nos dois ambientes.
- Decisão sobre onde treinar está em "Pontos em aberto".

---

## 7. Estrutura de diretórios (já criada)

```
tcc-ingrid/
├── pyproject.toml          # Poetry: dependências e ferramentas
├── README.md
├── SCOPE.md                # este documento
├── .env.example            # chaves de API (copiar para .env)
├── config/
│   └── config.yaml         # todos os parâmetros do experimento
├── data/
│   ├── raw/                # dataset baixado (não versionado)
│   ├── interim/            # dados limpos/filtrados
│   └── processed/          # splits treino/val/teste
├── notebooks/
│   ├── 01_eda.ipynb        # análise exploratória (a criar)
│   └── 02_results.ipynb    # análise dos resultados (a criar)
├── src/bugtriage/          # pacote Python (src layout)
│   ├── data/               # load.py, preprocess.py (Polars)
│   ├── models/             # baseline.py, finetune.py, benchmark.py
│   ├── evaluation/         # metrics.py, plots.py
│   └── prompts/            # templates.py
├── scripts/                # pontos de entrada (CLI)
│   ├── prepare_data.py
│   ├── run_baseline.py
│   ├── train_lora.py
│   ├── run_benchmark.py
│   └── evaluate.py
├── results/                # figures/ e metrics/
└── tests/
```

Separação clara: notebooks p/ exploração, `src/` p/ lógica reutilizável,
`scripts/` p/ execução, `config/` p/ parâmetros, `results/` p/ artefatos.

---

## 8. Dependências (resumo do `pyproject.toml`)

- **Dados:** `polars` (principal), `pandas` (interop), `pyarrow`, `datasets`.
- **ML/Fine-tuning:** `torch`, `transformers`, `peft`, `trl`, `accelerate`,
  `bitsandbytes` *(só Linux)*, `sentencepiece`.
- **API/Benchmark:** `anthropic`, `openai`.
- **Avaliação:** `scikit-learn`, `matplotlib`, `seaborn`.
- **Ambiente:** `jupyter`, `ipywidgets`, `python-dotenv`, `tqdm`, `pyyaml`.
- **Dev:** `ruff`, `ipykernel`.

---

## 9. Etapas de execução (cronograma proposto)

| Etapa | Entregável | Onde |
|---|---|---|
| 0. Setup | `poetry install` + `.env` | Local |
| 1. EDA | `notebooks/01_eda.ipynb` — distribuição de classes, tamanho de textos, decisão final de rótulos | Local |
| 2. Preparação | `scripts/prepare_data.py` → splits em `data/processed/` | Local |
| 3. Baseline | `scripts/run_baseline.py` → métricas zero/few-shot | Local |
| 4. Fine-tuning | `scripts/train_lora.py` → adaptador LoRA + métricas | **Colab/GPU** |
| 5. Benchmark | `scripts/run_benchmark.py` → métricas API | Local |
| 6. Avaliação | `scripts/evaluate.py` + `notebooks/02_results.ipynb` → matrizes de confusão e tabela comparativa | Local |
| 7. Redação | Resultados e discussão para o TCC | — |

---

## 10. Pontos em aberto (preciso da sua decisão) 🟡

1. **Classes:** manter 6 classes (remover `enhancement`) ou já partir para a
   variante **binária** (severo × não-severo)? *(Sugiro decidir após a EDA.)*
2. **Tamanho da amostra:** 10.000 exemplos é um bom equilíbrio custo/qualidade?
   Podemos aumentar se a GPU permitir.
3. **Modelo open-source:** ok com **Qwen2.5-1.5B-Instruct**, ou prefere
   Llama-3.2-3B / outro?
4. **Modelo de benchmark:** **Claude Haiku 4.5** (recomendado), GPT-4o-mini, ou
   ambos para uma comparação extra?
5. **Ambiente de fine-tuning:** Google Colab, Kaggle, ou cloud paga?

---

**➡️ Próximo passo:** com sua aprovação (e respostas aos pontos acima), começo
pela Etapa 1 (EDA) para confirmar a distribuição de classes e fechar a definição
da tarefa.
