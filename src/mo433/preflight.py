"""Prerequisite check for the WSL machine: Python, packages, CUDA, TeX, disk, inputs."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Tuple

from mo433.paths import project_root, resolve_inside

TEX_FILES = ["article.cls", "size11.clo", "geometry.sty", "fontenc.sty", "inputenc.sty", "babel.sty", "brazil.ldf",
             "lmodern.sty", "microtype.sty", "amsmath.sty", "amssymb.sty", "graphicx.sty", "booktabs.sty", "array.sty",
             "caption.sty", "xcolor.sty", "adjustbox.sty", "url.sty", "hyperref.sty", "glyphtounicode.tex", "plain.bst"]
REQUIRED_PY = ["torch", "torchvision", "lightly", "numpy", "sklearn", "matplotlib", "PIL", "pypdf", "threadpoolctl"]


def _check(name: str, ok: bool, detail: str, required: bool) -> Dict[str, Any]:
    return {"check": name, "ok": bool(ok), "detail": detail, "required": required}


def run_preflight(cfg: Dict[str, Any], require_gpu: bool, require_tex: bool, require_assets: bool) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    v = sys.version_info
    out.append(_check("python 3.10-3.12", (3, 10) <= (v.major, v.minor) <= (3, 12), sys.version.split()[0], True))
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    venv_local = in_venv and str(project_root()) in str(sys.prefix)
    out.append(_check("project-local virtualenv", venv_local, sys.prefix if in_venv else "not in a virtualenv", True))
    for mod in REQUIRED_PY:
        try:
            m = __import__(mod)
            out.append(_check("import %s" % mod, True, str(getattr(m, "__version__", "ok")), True))
        except Exception as exc:
            out.append(_check("import %s" % mod, False, str(exc), True))
    try:
        import torch

        cuda = torch.cuda.is_available()
        detail = "torch %s, CUDA runtime %s" % (torch.__version__, torch.version.cuda)
        if cuda:
            p = torch.cuda.get_device_properties(0)
            detail += ", %s, %.1f GiB, sm_%d%d" % (p.name, p.total_memory / 2 ** 30, p.major, p.minor)
            x = torch.ones(1, device="cuda") * 2
            cuda = bool(x.item() == 2.0)
        out.append(_check("CUDA GPU usable from PyTorch", cuda, detail, require_gpu))
    except Exception as exc:
        out.append(_check("CUDA GPU usable from PyTorch", False, str(exc), require_gpu))
    wsl_smi = "/usr/lib/wsl/lib/nvidia-smi"
    smi = shutil.which("nvidia-smi") or (wsl_smi if os.path.exists(wsl_smi) else None)
    out.append(_check("nvidia-smi (WSL driver)", smi is not None, smi or "not found (install the NVIDIA Windows driver with WSL support)", False))
    tex_bins = {b: shutil.which(b) for b in ("latexmk", "pdflatex", "bibtex", "kpsewhich")}
    out.append(_check("TeX binaries", all(tex_bins.values()), ", ".join("%s=%s" % (k, "ok" if v else "missing") for k, v in tex_bins.items()), require_tex))
    if tex_bins["kpsewhich"]:
        missing = []
        for f in TEX_FILES:
            r = subprocess.run(["kpsewhich", f], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True)
            if not r.stdout.strip():
                missing.append(f)
        out.append(_check("TeX packages", not missing, "missing: %s" % ", ".join(missing) if missing else "all found", require_tex))
    du = shutil.disk_usage(str(project_root()))
    free_gb = du.free / 1e9
    out.append(_check("free disk >= 20 GB", free_gb >= 20, "%.1f GB free in the project filesystem" % free_gb, False))
    root = str(project_root())
    out.append(_check("project on the Linux filesystem", not root.startswith("/mnt/"), root, False))
    stl = resolve_inside(cfg["paths"]["stl10_dir"])
    have = all((stl / n).exists() for n in ("train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin", "unlabeled_X.bin"))
    out.append(_check("STL-10 binaries present", have, str(stl), require_assets))
    w = resolve_inside(cfg["paths"]["teacher_weights"])
    out.append(_check("teacher weights present", w.exists(), str(w), require_assets))
    from mo433.ioutil import read_json_or_none

    man = read_json_or_none(resolve_inside(cfg["paths"]["asset_manifest"]))
    ok_man = bool(man and (man.get("stl10") or {}).get("ok") and (man.get("teacher") or {}).get("sha256"))
    out.append(_check("asset manifest verified", ok_man, "data/manifests/assets.json" if man else "run scripts/fetch_assets.sh", require_assets))
    return out


def format_table(rows: List[Dict[str, Any]]) -> Tuple[str, bool]:
    lines = []
    ok_all = True
    for r in rows:
        status = "PASS" if r["ok"] else ("FAIL" if r["required"] else "WARN")
        if not r["ok"] and r["required"]:
            ok_all = False
        lines.append("[%s] %-34s %s" % (status, r["check"], r["detail"]))
    return "\n".join(lines), ok_all
