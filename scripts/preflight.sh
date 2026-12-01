#!/usr/bin/env bash
# Prerequisite check: Python/venv, packages, CUDA from PyTorch, disk, inputs.
# System prerequisites to supply on your own WSL if missing (labelled FAIL/WARN below):
#   - NVIDIA Windows driver with WSL2 support (provides /usr/lib/wsl/lib/libcuda.so, nvidia-smi)
#   - sudo apt install python3 python3-venv
. "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
need_venv
"$PY" -m mo433 preflight --require-gpu --require-assets "$@"
