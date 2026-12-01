"""Project-root confinement for every path the pipeline reads or writes."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

PathLike = Union[str, "os.PathLike[str]"]


class PathEscapeError(RuntimeError):
    """Raised when a path (or a symlink inside it) resolves outside the project."""


def project_root() -> Path:
    """Return the project root (``MO433_ROOT`` or the directory above ``src``)."""
    env = os.environ.get("MO433_ROOT")
    root = Path(env) if env else Path(__file__).resolve().parents[2]
    return root.resolve()


def is_inside(path: Path, root: Path) -> bool:
    path = path.resolve()
    root = root.resolve()
    return path == root or root in path.parents


def resolve_inside(path: PathLike, root: Optional[Path] = None, must_exist: bool = False) -> Path:
    """Resolve ``path`` (relative paths are taken from the project root).

    Symlinks are followed by ``Path.resolve``; the final location must stay
    inside the root, so a symlink pointing elsewhere is rejected.
    """
    base = (root or project_root()).resolve()
    p = Path(path)
    if not p.is_absolute():
        p = base / p
    resolved = p.resolve()
    if not is_inside(resolved, base):
        raise PathEscapeError("path escapes the project root: %s -> %s" % (path, resolved))
    if must_exist and not resolved.exists():
        raise FileNotFoundError(str(resolved))
    return resolved


def rel(path: PathLike, root: Optional[Path] = None) -> str:
    """Project-relative POSIX string for logs and manifests."""
    base = (root or project_root()).resolve()
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(base).as_posix()
    except ValueError:
        raise PathEscapeError("path escapes the project root: %s" % path)


def ensure_dir(path: PathLike, root: Optional[Path] = None) -> Path:
    p = resolve_inside(path, root)
    p.mkdir(parents=True, exist_ok=True)
    return p
