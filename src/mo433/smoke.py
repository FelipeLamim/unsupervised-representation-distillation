"""Synthetic inputs for the offline smoke test (isolated under smoke/).

Creates STL-10-format binary files with class-dependent colour/texture
patterns (so probes have signal) and a randomly initialised test teacher
saved as a plain state dict. Everything produced here is synthetic and can
never satisfy the strict final-report target.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

from mo433.data.stl10 import H, W, encode_chw
from mo433.ioutil import atomic_write_json, now_iso, sha256_file
from mo433.paths import resolve_inside
from mo433.seeding import STREAM_SMOKE, derive_seed32


def _image(rng: np.random.Generator, cls: int) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) / H
    hue = cls / 10.0
    base = np.stack([0.5 + 0.4 * np.cos(2 * np.pi * (hue + k / 3.0)) for k in range(3)])[:, None, None]
    angle = np.pi * cls / 10.0
    freq = 3 + cls
    stripes = 0.5 + 0.5 * np.sin(2 * np.pi * freq * (np.cos(angle) * xx + np.sin(angle) * yy) + rng.uniform(0, 6.28))
    img = 0.6 * base + 0.3 * stripes[None] + 0.1 * rng.random((3, H, W))
    # top brighter than bottom, like natural photographs
    img = img * (1.05 - 0.1 * yy)[None]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def write_split(path_x: Path, path_y, n: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 10
    rng.shuffle(labels)
    path_x.parent.mkdir(parents=True, exist_ok=True)
    with open(path_x, "wb") as f:
        for c in labels:
            f.write(encode_chw(_image(rng, int(c))))
    if path_y is not None:
        (labels + 1).astype(np.uint8).tofile(str(path_y))


def make_smoke_inputs(cfg: Dict[str, Any]) -> Dict[str, Any]:
    import torch

    if not cfg["study"].get("synthetic"):
        raise RuntimeError("smoke inputs can only be generated for a synthetic configuration")
    for key in ("stl10_dir", "teacher_weights", "asset_manifest", "output_root"):
        if Path(cfg["paths"][key]).parts[:1] in (("data",), ("outputs",), ("report",)):
            raise RuntimeError("synthetic inputs/outputs must not live in the real data/, outputs/ or report/ trees")
    stl = resolve_inside(cfg["paths"]["stl10_dir"])
    counts = cfg["data"]["expected_counts"]
    write_split(stl / "train_X.bin", stl / "train_y.bin", int(counts["train"]), derive_seed32(STREAM_SMOKE, "train"))
    write_split(stl / "test_X.bin", stl / "test_y.bin", int(counts["test"]), derive_seed32(STREAM_SMOKE, "test"))
    write_split(stl / "unlabeled_X.bin", None, int(counts["unlabeled"]), derive_seed32(STREAM_SMOKE, "unlabeled"))
    from mo433.models.vit import build_vit

    torch.manual_seed(derive_seed32(STREAM_SMOKE, "teacher"))
    teacher = build_vit(cfg["teacher"]["arch"])
    wpath = resolve_inside(cfg["paths"]["teacher_weights"])
    wpath.parent.mkdir(parents=True, exist_ok=True)
    torch.save(teacher.state_dict(), str(wpath))
    rec = {"created": now_iso(), "synthetic": True, "note": "random test teacher and synthetic images; smoke test only",
           "teacher_sha256": sha256_file(wpath), "counts": counts}
    atomic_write_json(resolve_inside(cfg["paths"]["asset_manifest"]), rec)
    return rec
