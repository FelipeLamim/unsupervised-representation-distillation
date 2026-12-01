"""MO433 project: distilling a frozen DINO ViT-S/16 into small convnets on STL-10.

Importing this package sets offline-friendly defaults before any third-party
library (in particular ``lightly``) is imported:

* ``LIGHTLY_DID_VERSION_CHECK=True`` disables lightly's import-time version
  check, which would otherwise contact the Lightly API.
* ``CUBLAS_WORKSPACE_CONFIG`` enables deterministic cuBLAS kernels.
"""
from __future__ import annotations

import os

os.environ.setdefault("LIGHTLY_DID_VERSION_CHECK", "True")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("DO_NOT_TRACK", "1")

__version__ = "1.0.0"
