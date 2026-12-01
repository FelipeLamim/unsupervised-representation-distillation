#!/usr/bin/env bash
# Prerequisite check: Python/venv, packages, CUDA from PyTorch, TeX packages, disk, inputs.
# System prerequisites you supply on your own WSL if missing (labelled FAIL/WARN below):
#   - NVIDIA Windows driver with WSL2 support (provides /usr/lib/wsl/lib/libcuda.so, nvidia-smi)
#   - sudo apt install python3 python3-venv
#   - sudo apt install latexmk texlive-latex-base texlive-latex-recommended texlive-latex-extra \
#                      texlive-fonts-recommended texlive-lang-portuguese
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
"$PY" -m mo433 preflight --require-gpu --require-tex --require-assets "$@"
