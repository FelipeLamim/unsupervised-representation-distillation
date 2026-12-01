# Destilação de Representações Não Supervisionadas em Modelos Pequenos

Projeto desenvolvido para a disciplina de Aprendizado Não Supervisionado (MO433/MC934) da Universidade Estadual de Campinas (UNICAMP).

## Objetivo

Investigar em quais condições a destilação de representações de um modelo auto-supervisionado pré-treinado apresenta vantagens em relação ao treinamento não supervisionado direto de redes neurais convolucionais de menor capacidade.

O estudo utiliza o conjunto de dados STL-10 e um Vision Transformer DINO ViT-S/16 como modelo professor, comparando diferentes tamanhos de alunos, quantidades de dados não rotulados e frações de dados rotulados para avaliação.

## Metodologia

São comparadas quatro abordagens:

| Modelo | Descrição |
|---|---|
| A | CNN com inicialização aleatória, sem pré-treinamento |
| B | CNN treinada diretamente com VICReg |
| C | CNN treinada por destilação das representações do DINO |
| D | DINO ViT-S/16 pré-treinado e congelado |

As redes B e C compartilham a mesma arquitetura, inicialização, quantidade de dados, tamanho de lote, número de épocas, número de atualizações e configuração do otimizador.

### Arquiteturas

| Modelo | Parâmetros | Dimensão das representações |
|---|---:|---:|
| CNN pequena | 700.176 | 128 |
| CNN grande | 2.795.040 | 256 |
| DINO ViT-S/16 | 21.665.664 | 384 |

As CNNs utilizam uma arquitetura residual com quatro estágios convolucionais e global average pooling. A variante maior é obtida duplicando a largura dos canais.

### Configuração experimental

- Dataset: STL-10.
- Imagens não rotuladas: 10.000 no experimento principal e 5.000 na ablação.
- Épocas: 20.
- Batch size: 64.
- Otimizador: AdamW.
- Sementes do aluno pequeno: 17, 29 e 43.
- Sementes do aluno grande: 17 e 29.
- Total de treinamentos da matriz experimental final: 20.
- Frações de rótulos para avaliação: 1%, 10%, 50% e 100%.

As representações são avaliadas utilizando k-NN, SVM linear, SVM com kernel RBF, k-means, NMI, ARI e projeções t-SNE.

## Resultados

No experimento principal, utilizando 10% dos rótulos e SVM linear, foram observados os seguintes ganhos de acurácia da destilação em relação ao treinamento direto com VICReg:

| Modelo | Diferença de acurácia (C − B) |
|---|---:|
| CNN pequena | +11,7 ± 0,7 pp |
| CNN grande | +13,7 ± 0,4 pp |

Os valores representam a média e o desvio padrão entre sementes de treinamento. As diferenças são analisadas por um critério descritivo baseado na dispersão dos resultados, sem constituir um teste de significância estatística.

Os resultados completos, incluindo a ablação, os diagnósticos das representações, os custos computacionais e as limitações experimentais, estão disponíveis no relatório.

**[Relatório completo (PDF)](report/main.pdf)**

## Estrutura do repositório

```text
.
├── artifacts/       # Registros e resultados experimentais
├── configs/         # Configurações dos experimentos
├── metadata/        # Metadados do relatório
├── report/          # Relatório, fontes LaTeX e figuras
├── requirements/    # Dependências e respectivas versões
├── scripts/         # Scripts de execução e reprodução
├── src/mo433/       # Implementação dos métodos
├── tests/           # Testes automatizados
└── README.md
```

## Ambiente

Os experimentos foram realizados com:

- Linux / WSL2
- Python 3.12.3
- PyTorch 2.5.1
- CUDA 12.4
- NVIDIA GeForce RTX 4070 Laptop GPU (8 GB)

As principais bibliotecas utilizadas são PyTorch, torchvision, lightly, NumPy, scikit-learn e Matplotlib.

Recomenda-se aproximadamente 15 GB de espaço disponível para dependências, dados e resultados.

## Reprodução dos experimentos

Clone o repositório:

```bash
git clone https://github.com/FelipeLamim/unsupervised-representation-distillation.git
cd unsupervised-representation-distillation
```

### Instalação e preparação

```bash
PYTHON=python3.12 bash scripts/setup_wsl.sh --locked
bash scripts/fetch_assets.sh
bash scripts/preflight.sh
```

Os scripts de preparação obtêm o conjunto de dados STL-10 e os pesos oficiais do DINO, verificando a integridade dos arquivos.

Os dados e pesos também podem ser obtidos diretamente de suas fontes oficiais:

- [STL-10](https://cs.stanford.edu/~acoates/stl10/)
- [DINO](https://github.com/facebookresearch/dino)

### Testes

```bash
bash scripts/run_tests.sh
bash scripts/smoke_test.sh
```

### Execução completa

```bash
bash scripts/run_all.sh
```

Esse comando executa a preparação dos dados, a verificação do professor, o benchmark computacional, os treinamentos, a extração das representações, as avaliações e a geração das tabelas, figuras e relatório.

Em caso de interrupção, o mesmo comando pode ser executado novamente para retomar os experimentos a partir dos registros disponíveis.

### Execução de etapas individuais

```bash
PYTHONPATH=src .venv/bin/python -m mo433 plan
PYTHONPATH=src .venv/bin/python -m mo433 study --through benchmark
PYTHONPATH=src .venv/bin/python -m mo433 init-states
PYTHONPATH=src .venv/bin/python -m mo433 train --run-id full_small_B_s17
PYTHONPATH=src .venv/bin/python -m mo433 evaluate
PYTHONPATH=src .venv/bin/python -m mo433 verify
```

As configurações dos experimentos estão disponíveis em `configs/study.json`.

## Reprodução das figuras, tabelas e relatório

O repositório disponibiliza os registros experimentais necessários para reconstruir o relatório sem repetir os treinamentos e sem utilizar GPU.

Instale as dependências:

```bash
sudo apt install python3.12-venv latexmk texlive-latex-base \
  texlive-latex-recommended texlive-latex-extra \
  texlive-fonts-recommended texlive-lang-portuguese poppler-utils

python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/report.lock.txt
```

Para reproduzir todas as figuras e tabelas:

```bash
bash scripts/reproduce.sh all --compact
```

Também é possível reproduzir resultados individualmente:

```bash
bash scripts/reproduce.sh label_efficiency_full --compact
bash scripts/reproduce.sh label_efficiency_half --compact
bash scripts/reproduce.sh tsne_small --compact
bash scripts/reproduce.sh tsne_large --compact
bash scripts/reproduce.sh gap_vs_params --compact
bash scripts/reproduce.sh training_loss --compact
bash scripts/reproduce.sh acc_full_linear_svm --compact
```

A lista completa de resultados disponíveis está documentada em `scripts/reproduce.sh`.

Para reconstruir o relatório em PDF:

```bash
bash scripts/build_report.sh --compact
```

O documento compilado estará disponível em `report/main.pdf`.

## Reprodutibilidade

O diretório `artifacts/` contém os registros dos experimentos, incluindo métricas, sementes, índices dos subconjuntos, configurações, tempos de execução e informações de integridade dos arquivos.

A correção das atualizações do otimizador em precisão mista e as respectivas reexecuções estão documentadas em `artifacts/results/superseded_budget.json` e `artifacts/provenance/revision.json`.

Datasets, checkpoints, caches de representações e ambientes virtuais não são versionados devido ao tamanho desses arquivos.

A reconstrução do relatório a partir dos registros publicados não equivale à repetição integral dos treinamentos.

## Referências principais

- Bardes et al. VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. ICLR, 2022.
- Caron et al. Emerging Properties in Self-Supervised Vision Transformers. ICCV, 2021.
- Hinton et al. Distilling the Knowledge in a Neural Network. 2015.
- He et al. Deep Residual Learning for Image Recognition. CVPR, 2016.
- Coates et al. An Analysis of Single-Layer Networks in Unsupervised Feature Learning. AISTATS, 2011.

A bibliografia completa está disponível no relatório.

## Autor

Felipe Lamim de Almeida Santos

Engenharia de Computação — UNICAMP

Aprendizado Não Supervisionado — 2026
