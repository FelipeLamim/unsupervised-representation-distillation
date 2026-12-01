# shellcheck shell=bash
# Sourced by every entry point. Keeps caches, temporary files, bytecode and TeX
# state inside the project, disables user configs/telemetry and selects the
# project-local virtualenv. Never modifies the shell profile or the system.
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PROJECT_ROOT
export MO433_ROOT="$PROJECT_ROOT"
cd "$PROJECT_ROOT"

LOCAL_STATE="$PROJECT_ROOT/.local_state"
mkdir -p "$LOCAL_STATE"/{tmp,cache,config,data_home,state,mpl,torch,pip-cache,texmf-var,texmf-config,texmf-home}
export TMPDIR="$LOCAL_STATE/tmp" TMP="$LOCAL_STATE/tmp" TEMP="$LOCAL_STATE/tmp"
export XDG_CACHE_HOME="$LOCAL_STATE/cache" XDG_CONFIG_HOME="$LOCAL_STATE/config"
export XDG_DATA_HOME="$LOCAL_STATE/data_home" XDG_STATE_HOME="$LOCAL_STATE/state"
export MPLCONFIGDIR="$LOCAL_STATE/mpl" TORCH_HOME="$LOCAL_STATE/torch" PIP_CACHE_DIR="$LOCAL_STATE/pip-cache"
export TEXMFVAR="$LOCAL_STATE/texmf-var" TEXMFCONFIG="$LOCAL_STATE/texmf-config" TEXMFHOME="$LOCAL_STATE/texmf-home"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PROJECT_ROOT/src"
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1
export LIGHTLY_DID_VERSION_CHECK=True
export CUBLAS_WORKSPACE_CONFIG=":4096:8"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"

VENV="$PROJECT_ROOT/.venv"
PY="$VENV/bin/python"

need_venv() {
  if [ ! -x "$PY" ]; then
    echo "ERRO: o ambiente .venv não existe. Rode primeiro: bash scripts/setup_wsl.sh" >&2
    exit 1
  fi
}

code_hash() {
  # Hash of the authored code and configs; used to skip a smoke test that already passed.
  "$PY" - <<'EOF'
import hashlib, pathlib
h = hashlib.sha256()
for pat in ("src/**/*.py", "configs/*.json", "scripts/*.sh", "tests/*.py", "report/main.tex", "report/sections/*.tex", "report/*.bib"):
    for p in sorted(pathlib.Path(".").glob(pat)):
        h.update(p.as_posix().encode()); h.update(p.read_bytes())
print(h.hexdigest())
EOF
}
