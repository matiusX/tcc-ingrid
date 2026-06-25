**[Contexto do Projeto: TCC em Inteligência Artificial e Teste de Software]**

Atue como um Engenheiro de Machine Learning sênior me auxiliando na estruturação do meu Trabalho de Conclusão de Curso (TCC).

**1. Descrição do Dataset (`AndressaStefany/bug-reports` no Hugging Face):**
O projeto utilizará uma base de dados pública de relatórios de bugs (bug reports). Este dataset contém dados textuais originados de sistemas de rastreamento de problemas (issue trackers).

* **Features (Entradas):** Textos não estruturados em linguagem natural, tipicamente compostos por um `summary` (título/resumo do bug) e uma `description` (detalhes técnicos, passos para reproduzir, comportamento esperado vs. atual).
* **Targets (Saídas/Rótulos):** Metadados categóricos associados ao bug, como `severity` (crítico, maior, menor), `priority` (alta, média, baixa) ou `component` (área do sistema afetada).

**2. Escopo do Projeto:**
O objetivo é um experimento clássico e fechado de Processamento de Linguagem Natural (NLP) focado em **Classificação de Texto**. Queremos avaliar a capacidade de Large Language Models (LLMs) de automatizar a triagem de bugs (ex: prever a severidade com base apenas na descrição do usuário).
A metodologia será comparar três cenários:

* **Baseline:** Um LLM open-source menor atuando em *zero-shot* ou *few-shot prompting*.
* **Modelo Ajustado:** O mesmo LLM open-source passando por um processo de Parameter-Efficient Fine-Tuning (PEFT/LoRA) treinado neste dataset.
* **Benchmark:** Comparação dos resultados com um modelo proprietário via API (ex: GPT-4o-mini ou Claude 3 Haiku).

As métricas de avaliação serão Acurácia, F1-Score e Matriz de Confusão.

**3. Suas Tarefas Imediatas:**

Com base nesse escopo, execute as seguintes ações no meu repositório:

* **A. Inicialização do Ambiente:** Crie a configuração do `Poetry` (`pyproject.toml`) incluindo as seguintes dependências (e suas versões estáveis adequadas para esse fluxo):
* *Manipulação de Dados:* `pandas`, `datasets` (Hugging Face).
* *Machine Learning & Fine-Tuning:* `torch`, `transformers`, `peft`, `trl`, `accelerate`, `bitsandbytes` (para quantização 4-bit/8-bit).
* *Avaliação e Métricas:* `scikit-learn`, `matplotlib`, `seaborn` (para a matriz de confusão).
* *Ambiente:* `jupyter`, `python-dotenv` (para gerenciar chaves de API).


* **B. Estrutura de Diretórios:** Proponha e crie uma estrutura de pastas limpa e modular (ex: separando cadernos de exploração de dados, scripts de fine-tuning, módulos de avaliação e arquivos de configuração).
* **C. Fechamento de Escopo:** Escreva um breve documento em Markdown (ex: `SCOPE.md`) resumindo as etapas de execução do projeto para eu aprovar antes de começarmos a codar.