#!/usr/bin/env bash
# Rebuild every table (CSV) and figure (PDF) from saved records, without training and without GPU.
# Usage: bash scripts/reproduce.sh [--full] [--skip-figures]
#   default         published compact records in artifacts/  -> reproduced/
#   --full          records of a complete local run in outputs/ -> outputs/reproduced/
#   --skip-figures  only the pure-Python steps (record verification, summary, CSV tables)
# Steps: verify record integrity and completeness -> summary.json -> tables/*.csv -> figures/*.pdf.
# Python: .venv if present (scripts/setup_compact.sh or scripts/setup_wsl.sh), otherwise python3.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
CONFIG=configs/compact.json
EXTRA=()
for a in "$@"; do
  case "$a" in
    --full) CONFIG=configs/study.json ;;
    --skip-figures) EXTRA+=(--skip-figures) ;;
    -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
    *) echo "opção desconhecida: $a" >&2; exit 2 ;;
  esac
done
RUNPY="$PY"; [ -x "$RUNPY" ] || RUNPY="$(command -v python3)"
"$RUNPY" -m mo433 --config "$CONFIG" reproduce ${EXTRA[@]+"${EXTRA[@]}"}
