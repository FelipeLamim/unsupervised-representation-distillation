"""Student family: a residual CNN designed for 96 x 96 STL-10 inputs.

* Stem: one 3x3 stride-1 convolution + BatchNorm + ReLU, no max-pool. At 96 px
  an ImageNet stem (7x7 stride 2 + max-pool) would discard 15/16 of the
  spatial positions before the first residual block.
* Four stages of two BasicBlocks (two 3x3 convolutions with BatchNorm and
  ReLU each). The first block of stages 2-4 has stride 2, so feature maps are
  96 -> 48 -> 24 -> 12 for a 96 px input; the final 12x12 map is averaged.
* Projection shortcut (1x1 convolution + BatchNorm) whenever the shape changes.
* Widths: small [16, 32, 64, 128], large [32, 64, 128, 256]. Width x2 is the
  only difference between the sizes.
* Global average pooling is implemented with ``mean`` (deterministic
  backward on CUDA, unlike ``AdaptiveAvgPool2d``). No classification head.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class StudentNet(nn.Module):
    def __init__(self, widths: Sequence[int], blocks_per_stage: Sequence[int] = (2, 2, 2, 2)):
        super().__init__()
        widths = [int(w) for w in widths]
        if len(widths) != 4 or len(blocks_per_stage) != 4:
            raise ValueError("four stages expected")
        self.widths = widths
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, stride=1, padding=1, bias=False),
                                  nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True))
        stages = []
        in_ch = widths[0]
        for i, (w, n) in enumerate(zip(widths, blocks_per_stage)):
            blocks = []
            for j in range(int(n)):
                stride = 2 if (i > 0 and j == 0) else 1
                blocks.append(BasicBlock(in_ch, w, stride))
                in_ch = w
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.Sequential(*stages)
        self.feature_dim = widths[-1]
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_map(x).mean(dim=(2, 3))


def build_student(cfg_student: dict, size: str) -> StudentNet:
    return StudentNet(cfg_student["sizes"][size], cfg_student["blocks_per_stage"])


def make_initial_state(cfg_student: dict, size: str, seed: int) -> dict:
    """Seeded initial weights for (size, seed); shared by A, B and C."""
    from mo433.seeding import init_seed

    gen_state = torch.get_rng_state()
    try:
        torch.default_generator.manual_seed(init_seed(size, seed))
        model = build_student(cfg_student, size)  # built on the CPU, so only the CPU generator matters
    finally:
        torch.set_rng_state(gen_state)
    return {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}
