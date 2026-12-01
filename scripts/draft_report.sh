#!/usr/bin/env bash
# Methods-only draft, clearly marked, without any result numbers. Built in
# report_draft/ (never in report/). Compiles only if TeX is installed.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
RUNPY="$PY"; [ -x "$RUNPY" ] || RUNPY="$(command -v python3)"
"$RUNPY" -m mo433 report --mode draft --out report_draft "$@"
