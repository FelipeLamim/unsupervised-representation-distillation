"""Training augmentation: lightly's VICReg view transform with per-call seeding.

The VICReg transform from lightly samples its parameters from three global
generators (torch for torchvision ops, numpy for lightly's GaussianBlur and
RandomSolarization, and Python's ``random``). We seed all three from a key
(training seed, epoch, image index, view) before each call and restore them
afterwards, so augmentations do not depend on worker count, scheduling or
resumption, and they are independent of the sampler stream.

Normalization is disabled here (``normalize=None``): model-specific
normalization is applied exactly once, on the device, by ``InputAdapter``.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

import numpy as np
import torch

from mo433.seeding import augmentation_seed


def build_vicreg_views(aug_resolution: int) -> List[Any]:
    """Return lightly's two VICReg view transforms (identical distributions)."""
    from lightly.transforms.vicreg_transform import VICRegTransform, VICRegViewTransform

    transform = VICRegTransform(input_size=int(aug_resolution), normalize=None)
    views = list(getattr(transform, "transforms", []))
    if len(views) != 2 or not all(isinstance(v, VICRegViewTransform) for v in views):
        raise RuntimeError("unexpected lightly VICRegTransform structure; expected two VICRegViewTransform views")
    return views


def describe_vicreg_views(aug_resolution: int) -> Dict[str, Any]:
    """Text description of the lightly transform used (recorded in run metadata)."""
    views = build_vicreg_views(aug_resolution)
    return {"lightly_class": "lightly.transforms.vicreg_transform.VICRegTransform",
            "input_size": int(aug_resolution), "normalize": None,
            "view_pipeline": repr(getattr(views[0], "transform", views[0]))}


def to_uint8(t: torch.Tensor) -> torch.Tensor:
    """Float image in [0, 1] (multiples of 1/255) -> plain uint8 tensor, losslessly."""
    if isinstance(t, torch.Tensor) and type(t) is not torch.Tensor:
        t = t.as_subclass(torch.Tensor)  # e.g. torchvision tv_tensors.Image
    t = torch.as_tensor(t)
    if t.dtype == torch.uint8:
        return t
    return (t.float() * 255.0).round_().clamp_(0, 255).to(torch.uint8)


class SeededView:
    """Apply one lightly view transform with an explicit seed; return uint8 CHW."""

    def __init__(self, view_transform: Any):
        self.view_transform = view_transform

    def __call__(self, pil_image: Any, seed: int) -> torch.Tensor:
        torch_state = torch.get_rng_state()
        np_state = np.random.get_state()
        py_state = random.getstate()
        try:
            torch.default_generator.manual_seed(int(seed))  # CPU generator only (used by torchvision)
            np.random.seed(int(seed) & 0xFFFFFFFF)  # used by lightly's GaussianBlur/RandomSolarization
            random.seed(int(seed))
            out = self.view_transform(pil_image)
        finally:
            torch.set_rng_state(torch_state)
            np.random.set_state(np_state)
            random.setstate(py_state)
        return to_uint8(out)


def view_seed(train_seed: int, epoch: int, image_index: int, view: int) -> int:
    return augmentation_seed(train_seed, epoch, image_index, view)
