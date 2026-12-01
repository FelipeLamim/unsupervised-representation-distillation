"""Shared helpers: optional-dependency detection and project-local scratch directories."""
from __future__ import annotations

import importlib
import os
import shutil
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MO433_ROOT", str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def has(*modules: str) -> bool:
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception:
            return False
    return True


HAS_NUMPY = has("numpy")
HAS_SKLEARN = has("numpy", "sklearn")
HAS_TORCH = has("numpy", "torch")
HAS_ML = has("numpy", "torch", "sklearn", "lightly", "PIL")

needs_numpy = unittest.skipUnless(HAS_NUMPY, "numpy not installed (runs on WSL)")
needs_sklearn = unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed (runs on WSL)")
needs_torch = unittest.skipUnless(HAS_TORCH, "PyTorch not installed (runs on WSL)")
needs_ml = unittest.skipUnless(HAS_ML, "PyTorch/scikit-learn/lightly not installed (runs on WSL)")


def scratch(name: str) -> Path:
    """Fresh directory under <project>/.test_tmp/ (never outside the project)."""
    base = ROOT / ".test_tmp" / "unit" / name
    if base.exists():
        shutil.rmtree(str(base))
    base.mkdir(parents=True)
    return base


def rel(p: Path) -> str:
    return p.resolve().relative_to(ROOT.resolve()).as_posix()


def load_cfg(path: str = "configs/study.json"):
    from mo433.config import load_config

    return load_config(path)
