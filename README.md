# TCC — Triagem Automática de Bug Reports com LLMs

Classificação de texto para prever a **severidade** de relatórios de bug a partir
da descrição em linguagem natural, comparando três cenários:

1. **Baseline** — LLM open-source menor em *zero/few-shot*.
2. **Fine-tuning** — o mesmo modelo ajustado com PEFT/LoRA (QLoRA).
3. **Benchmark** — modelo proprietário via API (Claude Haiku 4.5 / GPT-4o-mini).

> O escopo completo, decisões e cronograma estão em **[SCOPE.md](SCOPE.md)** —
> leia e aprove antes de iniciarmos a implementação.

## Dataset
[`AndressaStefany/bug-reports`](https://huggingface.co/datasets/AndressaStefany/bug-reports)
(Hugging Face) — ~421 mil bug reports de issue trackers (Eclipse/Bugzilla).
Feature: `description`. Alvo: `bug_severity` (7 classes).

## Setup rápido
```bash
poetry lock                 # atualiza o arquivo de criação do ambiente
poetry install              # cria o ambiente e instala dependências
cp .env.example .env        # preencha as chaves de API
poetry run jupyter lab      # exploração de dados
```

## Estrutura
```
config/        config.yaml — parâmetros do experimento
data/          raw → interim → processed (não versionado)
notebooks/     EDA e análise de resultados
src/bugtriage/ código modular (data, models, evaluation, prompts)
scripts/       pontos de entrada (preparar dados, treinar, avaliar)
results/       figuras (matriz de confusão) e métricas
```

## Pipeline (após aprovação do SCOPE)
```bash
poetry run python scripts/prepare_data.py
poetry run python scripts/run_baseline.py
poetry run python scripts/train_lora.py        # requer GPU CUDA
poetry run python scripts/run_benchmark.py
poetry run python scripts/evaluate.py
```
