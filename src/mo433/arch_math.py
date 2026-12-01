"""Closed-form parameter and MAC counts (pure Python).

Used for the methods-only draft and cross-checked against the hook-based
counter on real models by the WSL test-suite. Convention as in
``mo433.eval.efficiency``: 1 MAC per multiply-accumulate in convolutions,
linear layers and attention products; FLOPs = 2 x MACs.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence


def _down(s: int) -> int:
    """Output size of a 3x3/stride-2/pad-1 (or 1x1/stride-2) convolution."""
    return (s - 1) // 2 + 1


def student_params(widths: Sequence[int], blocks: Sequence[int] = (2, 2, 2, 2)) -> int:
    w0 = int(widths[0])
    total = 3 * w0 * 9 + 2 * w0
    cin = w0
    for i, (w, n) in enumerate(zip(widths, blocks)):
        w = int(w)
        for j in range(int(n)):
            stride = 2 if (i > 0 and j == 0) else 1
            total += cin * w * 9 + 2 * w + w * w * 9 + 2 * w
            if stride != 1 or cin != w:
                total += cin * w + 2 * w
            cin = w
    return int(total)


def student_spatial(res: int, n_stages: int = 4) -> List[int]:
    out, s = [], int(res)
    for i in range(n_stages):
        if i > 0:
            s = _down(s)
        out.append(s)
    return out


def student_macs(widths: Sequence[int], res: int, blocks: Sequence[int] = (2, 2, 2, 2)) -> int:
    w0 = int(widths[0])
    total = res * res * 3 * w0 * 9
    cin, s = w0, int(res)
    for i, (w, n) in enumerate(zip(widths, blocks)):
        w = int(w)
        for j in range(int(n)):
            stride = 2 if (i > 0 and j == 0) else 1
            s_out = _down(s) if stride == 2 else s
            total += s_out * s_out * (cin * w * 9 + w * w * 9)
            if stride != 1 or cin != w:
                total += s_out * s_out * cin * w
            cin, s = w, s_out
    return int(total)


def vit_params(arch: Dict[str, Any]) -> int:
    d, p, depth = int(arch["embed_dim"]), int(arch["patch_size"]), int(arch["depth"])
    n = (int(arch["img_size"]) // p) ** 2
    h = int(d * float(arch["mlp_ratio"]))
    c = int(arch.get("in_chans", 3))
    total = c * p * p * d + d + d + (n + 1) * d
    block = 2 * d + (d * 3 * d + 3 * d) + (d * d + d) + 2 * d + (d * h + h) + (h * d + d)
    return int(total + depth * block + 2 * d)


def vit_macs(arch: Dict[str, Any]) -> int:
    d, p, depth = int(arch["embed_dim"]), int(arch["patch_size"]), int(arch["depth"])
    n = (int(arch["img_size"]) // p) ** 2
    t = n + 1
    h = int(d * float(arch["mlp_ratio"]))
    c = int(arch.get("in_chans", 3))
    patch = n * d * c * p * p
    block = t * d * 3 * d + 2 * t * t * d + t * d * d + t * d * h + t * h * d
    return int(patch + depth * block)


def head_params(in_dim: int, hidden: int, out_dim: int, kind: str) -> int:
    """B: Linear(no bias)-BN-ReLU-Linear ; C: Linear-BN-GELU-Linear."""
    if kind == "B":
        return int(in_dim * hidden + 2 * hidden + hidden * out_dim + out_dim)
    return int(in_dim * hidden + hidden + 2 * hidden + hidden * out_dim + out_dim)
