#!/usr/bin/env bash
# Hardware benchmark and configuration lock (also run automatically by run_all.sh).
# Requires prepared data and a passing teacher check. Usage: bash scripts/benchmark.sh [--force]
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
"$PY" -m mo433 prepare-data
"$PY" -m mo433 teacher-check
"$PY" -m mo433 benchmark "$@"
