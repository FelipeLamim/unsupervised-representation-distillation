# Destilação de Representações Não Supervisionadas em Modelos Pequenos

Projeto da disciplina Aprendizado Não Supervisionado (MO433/MC934) da Universidade Estadual de Campinas (UNICAMP).

Código público: <https://github.com/FelipeLamim/unsupervised-representation-distillation>

## Objetivo

Investigar em que condições a destilação de representações de um modelo autossupervisionado pré-treinado traz
vantagem sobre o treino não supervisionado direto de redes convolucionais pequenas. O estudo usa o STL-10 e um
DINO ViT-S/16 congelado como professor, e varia o tamanho do aluno, a quantidade de dados não rotulados e a fração
de rótulos usada nas sondas.

## Metodologia

| Linha | Codificador |
|---|---|
| A | CNN com inicialização aleatória, sem treino |
| B | a mesma CNN treinada diretamente com VICReg |
| C | a mesma CNN, com os mesmos pesos iniciais de B, treinada por destilação das características do DINO |
| D | DINO ViT-S/16 pré-treinado e congelado |

B e C compartilham arquitetura, pesos iniciais, imagens, ordem das amostras, lote, épocas, número de atualizações
e otimizador. A, B, C e D são avaliados pela mesma extração de características e pelas mesmas sondas.

| Modelo | Parâmetros | Dimensão das características |
|---|---:|---:|
| CNN pequena (larguras 16/32/64/128) | 700.176 | 128 |
| CNN grande (larguras 32/64/128/256) | 2.795.040 | 256 |
| DINO ViT-S/16 | 21.665.664 | 384 |

- Dados: STL-10. 10.000 imagens não rotuladas no experimento principal e 5.000 na ablação (subconjunto aninhado).
- Treino: 20 épocas, lote 64, AdamW (taxa 0,001, decaimento de pesos 0,01), decaimento cosseno.
- Sementes: 17, 29 e 43 no aluno pequeno; 17 e 29 no grande. Matriz final: 20 treinos.
- Avaliação: k-NN, SVM linear e SVM RBF com 1%, 10%, 50% e 100% dos rótulos (três sorteios estratificados por
  fração abaixo de 100%), k-means (NMI e ARI), t-SNE, diagnósticos de colapso, parâmetros, MACs e latência.

## Resultado principal

Diferença pareada C − B na acurácia de teste da SVM linear com 10% dos rótulos (média ± desvio padrão entre
sementes, pontos percentuais):

| Aluno | 5.000 imagens | 10.000 imagens |
|---|---:|---:|
| CNN pequena | +10,6 ± 1,1 | +11,7 ± 0,7 |
| CNN grande | +12,9 ± 0,5 | +13,7 ± 0,4 |

As 48 combinações de quantidade de dados, tamanho, sonda e fração de rótulos favorecem C pelo critério descritivo
do estudo (a média supera o maior desvio padrão entre sementes e todas as sementes concordam no sinal). O critério
não é um teste de significância. Todos os valores são regenerados a partir de `artifacts/` pelos comandos abaixo.

O relatório (PDF e fontes LaTeX) é entregue separadamente e não faz parte deste repositório. O uso de ferramentas
de IA generativa no desenvolvimento está declarado no relatório, conforme a política da disciplina.

## Estrutura

```text
.
├── artifacts/       # registros científicos compactos e verificados (somente leitura)
├── configs/         # study.json (estudo), compact.json (registros publicados), smoke.json (teste), assets.json
├── requirements/    # wsl.txt e wsl.lock.txt (estudo completo), analysis.lock.txt (tabelas e figuras)
├── scripts/         # preparação, execução, reprodução e testes
├── src/mo433/       # implementação
└── tests/           # testes automatizados
```

## Reprodução leve a partir dos registros publicados

Não exige GPU, PyTorch nem LaTeX. Os comandos são executados na raiz do repositório.

1. Verificar os registros e regenerar o resumo e todas as tabelas em CSV (somente biblioteca padrão do Python 3):

   ```bash
   bash scripts/reproduce.sh --skip-figures
   ```

2. Regenerar também as figuras (NumPy e Matplotlib nas versões do ambiente experimental, Python 3.12):

   ```bash
   PYTHON=python3.12 bash scripts/setup_compact.sh
   bash scripts/reproduce.sh
   ```

O comando confere o SHA-256 de cada um dos 264 registros listados em `artifacts/publication_manifest.json` e a
completude da matriz (20 treinos, 26 codificadores, 10 avaliações rotuladas por codificador e sonda). Em seguida
escreve:

- `reproduced/summary.json`: resumo de todas as métricas;
- `reproduced/tables/*.csv`: tabelas com precisão completa e unidades no nome das colunas;
- `reproduced/figures/*.pdf`: figuras.

`artifacts/` não é modificado. Para verificar apenas os registros:
`PYTHONPATH=src python3 -m mo433 --config configs/compact.json verify`.

Esta reprodução recalcula as análises a partir das métricas registradas. Ela não repete os treinos nem a extração
de características, cujos pesos e caches não são versionados.

### Correspondência com o relatório

| Relatório | Arquivo regenerado |
|---|---|
| Tabela 1 (orçamento) | `tables/training_budget.csv`, por execução em `tables/training_runs.csv` |
| Tabela 2 (benchmark) | `tables/benchmark.csv` |
| Tabela 3 (calibração das SVMs) | `tables/svm_calibration.csv` |
| Tabela 4 (correção de B) | `tables/overflow_correction.csv`, `tables/superseded_B_runs.csv` |
| Tabelas 5, 13–17 (acurácias) | `tables/accuracy_summary.csv` (colunas `mean_accuracy_pct`, `sd_between_seeds_pct`) |
| Tabelas 6 e 18 (C − B pareado) | `tables/paired_differences.csv` |
| Tabelas 7, 22 e 23 (sementes do aluno grande) | `tables/seed_scores.csv` |
| Tabelas 8 e 19 (k-means) | `tables/clustering_summary.csv`, por codificador em `tables/clustering.csv` |
| Tabela 9 (diagnósticos de colapso) | `tables/diagnostics_summary.csv` |
| Tabela 10 (eficiência) | `tables/efficiency.csv` |
| Tabela 11 (ablação) | `tables/ablation_grid.csv` |
| Tabela 12 (custos) | `tables/costs_by_cell.csv`, `tables/costs_totals.csv`, `tables/costs_marginal.csv` |
| Tabelas 20 e 21 (variação entre sorteios) | `tables/accuracy_summary.csv` (coluna `within_seed_draw_sd_pct`) |
| Figuras 1 e 5 (eficiência de rótulos) | `figures/fig_label_efficiency_full.pdf`, `figures/fig_label_efficiency_half.pdf` |
| Figuras 2 e 3 (t-SNE) | `figures/fig_tsne_small.pdf`, `figures/fig_tsne_large.pdf` |
| Figura 4 (C − B × parâmetros) | `figures/fig_gap_vs_params.pdf` |
| Figura 6 (perdas de treino) | `figures/fig_training_loss.pdf` |
| Números citados no texto | `tables/derived_numbers.csv`, `tables/retention.csv`, `tables/agreement.csv` |
| Observações individuais | `tables/metrics_tidy.csv` (uma linha por codificador, fração, sorteio e sonda) |

Depois de `scripts/reproduce.sh`, uma figura isolada pode ser refeita com
`PYTHONPATH=src .venv/bin/python -m mo433 --config configs/compact.json figures --only tsne_small`, e uma tabela com
`PYTHONPATH=src python3 -m mo433 --config configs/compact.json tables --only paired_differences.csv`.

## Reprodução completa dos experimentos

Exige Linux ou WSL2 com GPU NVIDIA, Python 3.10–3.12 e cerca de 15 GB livres. Os experimentos publicados foram
executados com Python 3.12.3, PyTorch 2.5.1 (CUDA 12.4) numa NVIDIA GeForce RTX 4070 Laptop GPU (8 GB).

```bash
PYTHON=python3.12 bash scripts/setup_wsl.sh --locked   # .venv com as versões do ambiente experimental
bash scripts/fetch_assets.sh                           # STL-10 e pesos do DINO (único passo com internet)
bash scripts/preflight.sh                              # Python, pacotes, CUDA, disco e entradas
bash scripts/smoke_test.sh                             # teste de ponta a ponta com dados sintéticos
bash scripts/run_all.sh                                # estudo completo, offline e retomável
```

`run_all.sh` executa a preparação dos dados, a verificação do professor, o benchmark e a trava da configuração,
os 20 treinos, a avaliação e, por fim, o resumo, as tabelas CSV e as figuras em `outputs/reproduced/`. Se for
interrompido, o mesmo comando retoma a partir da última época completa. `bash scripts/status.sh` mostra o progresso.
Depois de concluído, `bash scripts/reproduce.sh --full` refaz as tabelas e figuras a partir de `outputs/`.

Os dados e pesos também podem ser colocados manualmente: `data/downloads/stl10_binary.tar.gz` (ou os arquivos
extraídos em `data/stl10_binary/`) e `data/weights/dino_deitsmall16_pretrain.pth`, seguidos de
`bash scripts/fetch_assets.sh --no-download`. Fontes oficiais: [STL-10](https://cs.stanford.edu/~acoates/stl10/) e
[DINO](https://github.com/facebookresearch/dino). O SHA-256 esperado dos pesos está em `configs/assets.json`.

Etapas individuais (com o `.venv` do estudo completo):

```bash
PYTHONPATH=src .venv/bin/python -m mo433 plan
PYTHONPATH=src .venv/bin/python -m mo433 study --through benchmark
PYTHONPATH=src .venv/bin/python -m mo433 train --run-id full_small_B_s17
PYTHONPATH=src .venv/bin/python -m mo433 evaluate
PYTHONPATH=src .venv/bin/python -m mo433 verify
PYTHONPATH=src .venv/bin/python -m mo433 reproduce
PYTHONPATH=src .venv/bin/python -m mo433 export-records --dest outputs_export   # novo export compacto
```

## Testes

```bash
bash scripts/run_tests.sh
```

Executa a verificação estática do código e os testes unitários. Os testes que dependem de PyTorch, NumPy,
scikit-learn ou lightly são pulados quando essas bibliotecas não estão instaladas. Os demais rodam só com a
biblioteca padrão e incluem a verificação dos registros publicados, o recálculo independente dos resultados
principais e a correspondência entre o código científico e os hashes registrados em
`artifacts/provenance/revision.json`. `scripts/smoke_test.sh` executa todos os testes no ambiente completo.

## Registros publicados (`artifacts/`)

| Caminho | Conteúdo |
|---|---|
| `locked_config.json`, `benchmark/` | configuração escolhida pelo benchmark e medições de vazão e memória |
| `splits/` | permutação do conjunto não rotulado, sorteios rotulados e subconjuntos fixos, com hashes |
| `init_states/registry.json` | hash dos pesos iniciais de cada tamanho e semente (comuns a A, B e C) |
| `runs/<run_id>/` | especificação, histórico por época, tentativas e registro final de cada treino |
| `features/*.json` | identidade e hash das características extraídas |
| `results/` | sondas, diagnósticos, k-means, t-SNE, calibração das SVMs, eficiência e treinos B substituídos |
| `teacher/`, `data_checks/` | identidade e verificação do professor; verificação do STL-10 |
| `provenance/` | ambiente e configuração da primeira execução (`latest.json`), da reexecução corretiva de B (`revision.json`) e hashes das entradas (`assets.json`) |
| `publication_manifest.json` | SHA-256 de cada registro exportado |

Na primeira versão, o GradScaler descartou algumas atualizações de B com overflow em FP16. Os dez treinos B foram
refeitos com uma atualização aplicada por lote programado, e os treinos C, que não perderam atualizações, foram
mantidos. Os registros dessa correção estão em `results/superseded_budget.json` e `provenance/revision.json`.
Conjuntos de dados, pesos, caches de características e ambientes virtuais não são versionados.

## Autor

Felipe Lamim de Almeida Santos. Aprendizado Não Supervisionado, UNICAMP, 2026.
