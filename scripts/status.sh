#!/usr/bin/env bash
# Progress of the 20 trainings and completeness of the study (read-only).
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
"$PY" -m mo433 status "$@"
