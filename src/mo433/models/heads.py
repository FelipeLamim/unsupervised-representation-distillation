"""Training-only heads. Both are discarded before evaluation.

* B (VICReg): lightly ``VICRegProjectionHead`` with two layers,
  Linear(d, 1024, no bias) -> BatchNorm1d -> ReLU -> Linear(1024, 1024).
* C (distillation): Linear(d, 1024) -> BatchNorm1d -> GELU -> Linear(1024, 384),
  matching the teacher's 384-dimensional CLS feature.
"""
from __future__ import annotations

import torch.nn as nn


def build_distill_projector(in_dim: int, hidden: int, out_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, out_dim))


def build_vicreg_projector(in_dim: int, hidden: int, out_dim: int, num_layers: int) -> nn.Module:
    from lightly.models.modules.heads import VICRegProjectionHead

    return VICRegProjectionHead(input_dim=int(in_dim), hidden_dim=int(hidden), output_dim=int(out_dim),
                                num_layers=int(num_layers))


def describe_heads(student_dim: int, cfg_training: dict) -> dict:
    hid = int(cfg_training["projector_hidden"])
    vic = cfg_training["vicreg"]
    return {
        "B_vicreg_projector": "lightly VICRegProjectionHead: Linear(%d,%d,bias=False)-BN-ReLU-Linear(%d,%d)" % (
            student_dim, hid, hid, int(vic["projector_output_dim"])),
        "C_distill_projector": "Linear(%d,%d)-BN-GELU-Linear(%d,%d)" % (
            student_dim, hid, hid, int(cfg_training["distill"]["projector_output_dim"])),
    }
