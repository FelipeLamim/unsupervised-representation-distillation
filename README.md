# Destilação de representações não supervisionadas

Quando destilar um professor auto-supervisionado ajuda mais que treinar uma CNN pequena diretamente?
Este estudo usa STL-10, DINO ViT-S/16 congelado (21,67 milhões de parâmetros) e uma família residual
com largura ×2: 700.176 e 2.795.040 parâmetros. Compara A (aleatório), B (VICReg/lightly),
C (destilação cosseno na mesma vista) e D (professor), com 3/2 sementes e uma ablação de 5.000/10.000
imagens não rotuladas, 20 épocas e lote 64.

O relatório em português está em [`report/main.pdf`](report/main.pdf). O desfecho principal é a diferença
pareada C−B da SVM linear em quatro frações de rótulos. O critério baseado em dispersão é descritivo,
sem teste de significância. Objetivos diferentes, orçamento curto e possível sobreposição com ImageNet
limitam a interpretação.

Repositório privado: [FelipeLamim/unsupervised-representation-distillation](https://github.com/FelipeLamim/unsupervised-representation-distillation). O clone exige acesso concedido pelo proprietário.

```bash
gh repo clone FelipeLamim/unsupervised-representation-distillation
cd unsupervised-representation-distillation
```

## Regenerar o relatório sem treinar

Execute na raiz do clone, com Python 3.12 e TeX Live:

```bash
sudo apt install python3.12-venv latexmk texlive-latex-base texlive-latex-recommended \
  texlive-latex-extra texlive-fonts-recommended texlive-lang-portuguese poppler-utils
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements/report.lock.txt
bash scripts/build_report.sh --compact
```

Esse caminho verifica os checksums dos registros em `artifacts/`, recalcula os agregados, redesenha as
seis figuras e compila `report/main.pdf`, incluindo citações e referências. Não exige CUDA, imagens,
pesos ou caches de features. Verifica a integridade dos registros; não revalida os binários de treino
omitidos. O manifesto informa a verificação completa realizada antes da exportação.

```bash
# Agregação, figuras e tabelas separadamente
PYTHONPATH=src .venv/bin/python -m mo433 --config configs/compact.json analyze
bash scripts/reproduce.sh all --compact
bash scripts/reproduce.sh tsne_small --compact
bash scripts/reproduce.sh acc_full_linear_svm --compact
```

Todos os alvos de figuras/tabelas estão no cabeçalho de `scripts/reproduce.sh`. `all` inclui todas as
frações, sondas, sementes individuais, custos e diagnósticos. As tabelas avulsas ficam em
`artifacts/results/tables/`; a fonte do artigo é `report/main.tex`, com seções editáveis em
`report/sections/`. Fragmentos de `report/generated/` são produzidos por `src/mo433/report/` e as
figuras vetoriais por `src/mo433/analysis/figures.py`; edite esses geradores para mudanças persistentes.

## Reproduzir os experimentos completos

Ambiente utilizado: Linux/WSL2, Python 3.12.3, PyTorch 2.5.1/CUDA 12.4 e NVIDIA GeForce RTX 4070 Laptop
GPU de 8 GiB. Em WSL, o driver NVIDIA deve estar instalado no Windows. Reserve cerca de 15 GB para
ambiente, dados e resultados. Os tempos por treino medidos são da ordem de poucos minutos nessa GPU;
a matriz final consumiu 0,684 GPU-h em B e 0,745 GPU-h em C. Consulte os tempos exatos por execução em `artifacts/runs/*/complete.json`. Sondas SVM usam CPU e
podem dominar o tempo total. GPU-h locais não equivalem a GPU-h do pré-treino externo do professor.

```bash
PYTHON=python3.12 bash scripts/setup_wsl.sh --locked
bash scripts/fetch_assets.sh
bash scripts/preflight.sh
bash scripts/run_tests.sh
bash scripts/smoke_test.sh
bash scripts/run_all.sh
```

A aquisição usa as distribuições públicas de [STL-10](https://cs.stanford.edu/~acoates/stl10/) e dos
[pesos oficiais DINO](https://github.com/facebookresearch/dino). URLs e checksums estão em
`configs/assets.json` e na proveniência exportada. STL-10 é verificado contra os MD5 de referência;
o SHA-256 do professor corresponde ao arquivo oficial utilizado no estudo e é conferido na aquisição e nas retomadas. Para usar arquivos já baixados,
coloque o tarball em `data/downloads/stl10_binary.tar.gz` e o checkpoint em
`data/weights/dino_deitsmall16_pretrain.pth`, depois execute `bash scripts/fetch_assets.sh --no-download`.
Após a instalação e aquisição, o pipeline científico bloqueia conexões de rede.

```bash
# Retomar toda a matriz (pula resultados completos e verificados)
bash scripts/run_all.sh
# Etapas avulsas; após preparar dados e executar o benchmark
PYTHONPATH=src .venv/bin/python -m mo433 plan
PYTHONPATH=src .venv/bin/python -m mo433 study --through benchmark
PYTHONPATH=src .venv/bin/python -m mo433 init-states
PYTHONPATH=src .venv/bin/python -m mo433 train --run-id full_small_B_s17
PYTHONPATH=src .venv/bin/python -m mo433 evaluate
PYTHONPATH=src .venv/bin/python -m mo433 verify
bash scripts/build_report.sh
# Criar uma nova exportação compacta a partir de uma matriz local completa
PYTHONPATH=src .venv/bin/python -m mo433.publication
```

O treino retoma da última época completa. Para testar uma pausa controlada, acrescente
`--stop-after-epochs 1` ao comando `train` e depois repita sem essa opção. Use outra raiz de saída
via um JSON que estenda `configs/study.json` ao alterar o desenho; resultados incompatíveis são recusados.
O modo compacto lê os resultados publicados; o modo completo escreve em `outputs/`.

## Registros e revisão numérica

A versão inicial consumia lotes mesmo quando GradScaler rejeitava uma atualização de B:
19/7.800 passos com metade dos dados e 19/15.600 com todos. O scheduler avançava por tentativa.
A correção repete o backward com escala menor sobre o mesmo forward, mantendo vistas, BatchNorm e
posição do scheduler até aplicar a atualização. Os dez treinos B foram refeitos desde a inicialização;
Os codificadores C, A e D foram preservados. A calibração mudou o γ da SVM RBF de 0,001 para 0,01;
as duas SVMs foram reavaliadas para os 26 codificadores. Foram refeitos também features, k-NN,
diagnósticos e k-means dos dez B, e os dois t-SNE de B. Latência e benchmark foram reaproveitados. Os contadores
anteriores estão em `artifacts/results/superseded_budget.json`; o custo dos treinos substituídos é
separado do custo da matriz final. Isso é uma correção numérica, não uma nova ablação.

| Diretório | Conteúdo publicado |
|---|---|
| `src/`, `tests/` | Implementação e testes de invariantes científicos |
| `configs/`, `requirements/`, `scripts/` | Desenho, dependências e comandos de reprodução |
| `artifacts/runs/`, `artifacts/features/` | Registros de treino e metadados das features, sem binários dos modelos/features |
| `artifacts/results/` | Probes completos, calibração, diagnósticos, projeções e medidas de eficiência |
| `artifacts/splits/`, `artifacts/provenance/` | Índices NPZ, sementes, versões, GPU e checksums |
| `report/`, `metadata/` | Fontes, bibliografia, figuras e um PDF final; dados da capa |

Dados, pesos, checkpoints, caches, ambientes, logs locais e intermediários LaTeX ficam fora do Git.
Os registros originais são mantidos localmente; a exportação torna caminhos portáveis sem alterar
medições, sementes ou hashes de origem. Reexecutar toda a matriz do zero é um procedimento distinto
da reconstrução do relatório a partir desses registros.

Validação realizada: 61 testes, análise estática e fluxo sintético completo em cópia limpa, incluindo
interrupção/retomada e recusa de resultados sintéticos no relatório final. O relatório foi reconstruído
em outra cópia limpa com um ambiente Python 3.12 novo, apenas com `report.lock.txt`, sem PyTorch,
dados ou checkpoints; os agregados, as seis figuras e as 23 tabelas foram regenerados. A matriz real
inteira não foi repetida do zero: as reexecuções corretivas estão discriminadas acima.
