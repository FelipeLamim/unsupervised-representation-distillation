"""Deterministic, platform-independent seed derivation.

Every random stream in the study is derived from a tuple of labels with
SHA-256, so streams are independent by construction (different labels) and
reproducible across processes, worker counts and resumptions.
"""
from __future__ import annotations

import hashlib
from typing import Any

# Stream labels. Changing them changes every derived seed.
STREAM_INIT = "student-init"
STREAM_HEAD = "train-head-init"
STREAM_SAMPLER = "sampler"
STREAM_AUG = "augmentation"
STREAM_SMOKE = "smoke-synthetic"


def derive_seed(*parts: Any) -> int:
    """Return a 63-bit non-negative integer seed derived from ``parts``."""
    text = "|".join(repr(p) if not isinstance(p, str) else p for p in parts).encode("utf-8")
    value = int.from_bytes(hashlib.sha256(text).digest()[:8], "little")
    return value & ((1 << 63) - 1)


def derive_seed32(*parts: Any) -> int:
    return derive_seed(*parts) & 0xFFFFFFFF


def init_seed(size: str, seed: int) -> int:
    return derive_seed(STREAM_INIT, size, int(seed))


def head_seed(method: str, size: str, seed: int, amount: str) -> int:
    return derive_seed(STREAM_HEAD, method, size, int(seed), amount)


def sampler_seed(seed: int, n_images: int, epoch: int) -> int:
    # Deliberately independent of the method so B and C share the order.
    return derive_seed(STREAM_SAMPLER, int(seed), int(n_images), int(epoch))


def augmentation_seed(seed: int, epoch: int, image_index: int, view: int) -> int:
    # Independent of the method: C's single view equals B's first view.
    return derive_seed(STREAM_AUG, int(seed), int(epoch), int(image_index), int(view))
