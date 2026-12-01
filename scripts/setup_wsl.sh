#!/usr/bin/env bash
# One-time setup on WSL2 Ubuntu: creates the project-local .venv and installs
# pinned public release wheels from PyPI (or from ./wheelhouse if present).
# Usage: bash scripts/setup_wsl.sh [--locked]
#   --locked  reinstall exactly the versions in requirements/wsl.lock.txt
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"

PYBIN="${PYTHON:-python3}"
if ! command -v "$PYBIN" >/dev/null 2>&1; then
  echo "ERRO: python3 não encontrado. Pré-requisito do sistema: sudo apt install python3 python3-venv" >&2
  exit 1
fi
"$PYBIN" - <<'EOF'
import sys
v = sys.version_info
if not ((3, 10) <= (v.major, v.minor) <= (3, 12)):
    sys.exit("ERRO: Python %d.%d não suportado; use 3.10, 3.11 ou 3.12 (Ubuntu 22.04 ou 24.04)" % (v.major, v.minor))
print("Python %d.%d.%d ok" % (v.major, v.minor, v.micro))
EOF

if [ ! -x "$PY" ]; then
  echo "criando .venv"
  "$PYBIN" -m venv "$VENV" || { echo "ERRO: instale o pacote do sistema python3-venv (sudo apt install python3-venv)" >&2; exit 1; }
fi

REQ="requirements/wsl.txt"
if [ "${1:-}" = "--locked" ]; then
  REQ="requirements/wsl.lock.txt"
  [ -f "$REQ" ] || { echo "ERRO: $REQ não existe" >&2; exit 1; }
fi

# Wheels only; antlr4-python3-runtime (a pure-Python dependency of hydra-core, required by
# lightly) is published on PyPI only as a source release and is built locally by pip.
FORMAT=(--only-binary=:all: --no-binary=antlr4-python3-runtime)
if compgen -G "$PROJECT_ROOT/wheelhouse/*" >/dev/null; then
  echo "instalando a partir de ./wheelhouse (sem rede)"
  "$PY" -m pip install --no-index --find-links "$PROJECT_ROOT/wheelhouse" "pip==24.2" || true
  "$PY" -m pip install --no-index --find-links "$PROJECT_ROOT/wheelhouse" -r "$REQ"
else
  "$PY" -m pip install "pip==24.2" || echo "aviso: pip não atualizado; seguindo com a versão existente"
  "$PY" -m pip install "${FORMAT[@]}" -r "$REQ"
fi

if [ "${1:-}" != "--locked" ]; then
"$PY" - <<'EOF'
from importlib import metadata
names = sorted({(d.metadata["Name"] or "").lower(): d.version for d in metadata.distributions()}.items())
with open("requirements/wsl.lock.txt", "w") as f:
    f.write("# resolved by scripts/setup_wsl.sh; reinstall with: bash scripts/setup_wsl.sh --locked\n")
    for n, v in names:
        if n and n not in ("pip", "setuptools", "wheel"):
            f.write("%s==%s\n" % (n, v))
print("versões registradas em requirements/wsl.lock.txt")
EOF
fi

"$PY" -m mo433 preflight || true
echo
echo "Setup concluído. Próximos passos:"
echo "  bash scripts/fetch_assets.sh     # etapa explícita com internet (ou coloque os arquivos manualmente)"
echo "  bash scripts/preflight.sh        # verificação de CUDA, TeX e entradas"
echo "  bash scripts/run_all.sh          # estudo completo, offline"
