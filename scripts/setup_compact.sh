#!/usr/bin/env bash
# Lightweight environment for reproducing tables and figures from artifacts/ (no PyTorch, no CUDA, no LaTeX).
# Creates the project-local .venv and installs the pinned NumPy/Matplotlib stack of
# requirements/analysis.lock.txt (the versions of the experimental environment, Python 3.12).
# Usage: PYTHON=python3.12 bash scripts/setup_compact.sh
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
PYBIN="${PYTHON:-python3}"
if ! command -v "$PYBIN" >/dev/null 2>&1; then
  echo "ERRO: $PYBIN não encontrado. Pré-requisito do sistema: sudo apt install python3 python3-venv" >&2
  exit 1
fi
"$PYBIN" - <<'EOF'
import sys
v = sys.version_info
if not ((3, 10) <= (v.major, v.minor) <= (3, 12)):
    sys.exit("ERRO: Python %d.%d não suportado para as versões fixadas; use 3.12 (testado) ou 3.10/3.11" % (v.major, v.minor))
print("Python %d.%d.%d ok" % (v.major, v.minor, v.micro))
EOF
if [ ! -x "$PY" ]; then
  echo "criando .venv"
  "$PYBIN" -m venv "$VENV" || { echo "ERRO: instale o pacote do sistema python3-venv" >&2; exit 1; }
fi
if compgen -G "$PROJECT_ROOT/wheelhouse/*" >/dev/null; then
  "$PY" -m pip install --no-index --find-links "$PROJECT_ROOT/wheelhouse" -r requirements/analysis.lock.txt
else
  "$PY" -m pip install --only-binary=:all: -r requirements/analysis.lock.txt
fi
echo "Pronto. Reprodução a partir dos registros publicados: bash scripts/reproduce.sh"
