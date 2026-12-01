#!/usr/bin/env bash
# Unit tests (scientific invariants). Tests needing numpy/torch/sklearn/lightly are
# skipped automatically where those libraries are absent.
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
RUNPY="$PY"; [ -x "$RUNPY" ] || RUNPY="$(command -v python3)"
"$RUNPY" tests/static_check.py
"$RUNPY" -m unittest discover -s tests -t . "$@"
