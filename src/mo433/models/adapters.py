"""Deterministic, model-specific input adapters applied on the device.

Every image reaching a network passes through exactly one adapter:
uint8 -> float [0, 1] -> resize (bicubic, clamped) -> center crop -> normalize.
The same class serves evaluation (all encoders) and training (B, C and the
teacher inside C), so normalization is never applied twice.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class InputAdapter(nn.Module):
    def __init__(self, size: int, mean: Sequence[float], std: Sequence[float], crop_ratio: float = 1.0,
                 interpolation: str = "bicubic"):
        super().__init__()
        self.size = int(size)
        self.crop_ratio = float(crop_ratio)
        if not (0.0 < self.crop_ratio <= 1.0):
            raise ValueError("crop_ratio must be in (0, 1]")
        self.resize_to = int(round(self.size / self.crop_ratio))
        self.interpolation = interpolation
        self.register_buffer("mean", torch.tensor([float(m) for m in mean]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([float(s) for s in std]).view(1, 3, 1, 1), persistent=False)

    def describe(self) -> Dict[str, Any]:
        return {"size": self.size, "crop_ratio": self.crop_ratio, "resize_to": self.resize_to,
                "interpolation": self.interpolation, "mean": [float(v) for v in self.mean.flatten().tolist()],
                "std": [float(v) for v in self.std.flatten().tolist()], "order": "resize->center_crop->normalize"}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float().div_(255.0)
        else:
            x = x.float()
        h, w = x.shape[-2], x.shape[-1]
        if h != self.resize_to or w != self.resize_to:
            down = self.resize_to < min(h, w)
            x = F.interpolate(x, size=(self.resize_to, self.resize_to), mode=self.interpolation,
                              align_corners=False, antialias=down)
            x = x.clamp_(0.0, 1.0)
        if self.resize_to != self.size:
            top = (self.resize_to - self.size) // 2
            x = x[..., top:top + self.size, top:top + self.size]
        return (x - self.mean) / self.std


def adapter_from_cfg(input_cfg: Dict[str, Any], size: int = None) -> InputAdapter:
    return InputAdapter(int(size if size is not None else input_cfg["size"]), input_cfg["mean"], input_cfg["std"],
                        float(input_cfg.get("crop_ratio", 1.0)), input_cfg.get("interpolation", "bicubic"))
