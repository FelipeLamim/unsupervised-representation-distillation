"""Canonical hashing and safe save/load of tensor state dicts."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Dict

import torch


def state_dict_sha256(state: Dict[str, torch.Tensor]) -> str:
    """Hash of keys, dtypes, shapes and values, independent of the file format."""
    h = hashlib.sha256()
    for key in sorted(state):
        t = state[key].detach().cpu().contiguous()
        h.update(key.encode("utf-8"))
        h.update(str(t.dtype).encode("utf-8"))
        h.update(repr(tuple(t.shape)).encode("utf-8"))
        if t.dtype == torch.bfloat16:
            t = t.view(torch.int16)
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def save_state(state: Dict[str, torch.Tensor], path: Path) -> str:
    """Atomic save; returns the canonical hash."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    torch.save({k: v.detach().cpu() for k, v in state.items()}, str(tmp))
    os.replace(str(tmp), str(path))
    return state_dict_sha256(state)


def load_state(path: Path) -> Dict[str, torch.Tensor]:
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise RuntimeError("%s is not a plain tensor state dict" % path)
    return state


def save_object(obj: dict, path: Path) -> None:
    """Atomic torch.save for training checkpoints (state dicts and plain Python values)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    torch.save(obj, str(tmp))
    os.replace(str(tmp), str(path))


def load_object(path: Path) -> dict:
    # Checkpoints contain only tensors, numbers, strings, lists and dicts written by this project.
    return torch.load(str(path), map_location="cpu", weights_only=True)
