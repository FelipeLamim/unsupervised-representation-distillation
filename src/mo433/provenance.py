"""Reproducibility record: effective config, software versions, device, input hashes.

Deliberately excluded: user names, host names, environment dumps, paths
outside the project. Versions are read with importlib.metadata (no pip/Git).
"""
from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import Any, Dict

from mo433.config import config_hash
from mo433.ioutil import atomic_write_json, now_iso, read_json_or_none

PACKAGES = ["torch", "torchvision", "lightly", "numpy", "scipy", "scikit-learn", "matplotlib", "pillow", "pypdf",
            "threadpoolctl"]


def package_versions() -> Dict[str, str]:
    try:
        from importlib import metadata  # Python 3.8+
    except ImportError:  # pragma: no cover
        return {}
    out = {}
    for name in PACKAGES:
        try:
            out[name] = metadata.version(name)
        except Exception:
            out[name] = "not installed"
    return out


def write_provenance(ctx, stage: str) -> Path:
    lay = ctx.layout
    lay.provenance.mkdir(parents=True, exist_ok=True)
    rec: Dict[str, Any] = {
        "created": now_iso(), "stage": stage, "python": sys.version.split()[0],
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "packages": package_versions(), "config_hash": config_hash(ctx.eff), "effective_config": ctx.eff,
        "config_sources": ctx.cfg.get("_source"), "synthetic": ctx.synthetic,
        "inputs": {
            "stl10_verification": (read_json_or_none(lay.data_checks / "stl10_verification.json") or {}).get("files"),
            "teacher_identity": read_json_or_none(lay.teacher_dir / "teacher_identity.json"),
            "splits_identity": (read_json_or_none(lay.splits / "splits.json") or {}).get("identity"),
            "init_states": read_json_or_none(lay.init_states / "registry.json"),
        },
    }
    try:
        rec["device"] = ctx.device_info()
    except Exception as exc:  # e.g. CUDA unavailable during a CPU-only stage
        rec["device"] = {"error": str(exc)}
    path = lay.provenance / ("%s_%s.json" % (rec["created"].replace(":", "").replace("-", ""), stage))
    atomic_write_json(path, rec)
    atomic_write_json(lay.provenance / "latest.json", rec)
    return path
