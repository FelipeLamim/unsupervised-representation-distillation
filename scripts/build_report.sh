#!/usr/bin/env bash
# Report-only rebuild from saved results (no training): strict completeness check,
# analysis, figures, tables, LaTeX compilation and PDF checks. Use it after filling
# metadata/report_metadata.json or after editing report/main.tex or report/sections/.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
CONFIG=configs/study.json
if [ "${1:-}" = "--compact" ]; then CONFIG=configs/compact.json; shift; fi
"$PY" -m mo433 --config "$CONFIG" report --mode final "$@"
