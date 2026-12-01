"""Torch datasets and the epoch-aware batch sampler.

* ``UnlabeledViews`` (training, rows B and C) returns only augmented views:
  no labels exist in the unlabeled split and none are returned.
* ``EvalImages`` (feature extraction) returns raw uint8 images and sample IDs.
"""
from __future__ import annotations

import hashlib
from typing import Iterator, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from mo433.data.augment import SeededView, view_seed
from mo433.data.stl10 import STL10Images
from mo433.seeding import sampler_seed


class UnlabeledViews(Dataset):
    """Unlabeled pool -> tuple of ``n_views`` uint8 views per image.

    Keys are ``(epoch, position)`` pairs produced by :class:`EpochBatchSampler`;
    the augmentation seed is a function of (training seed, epoch, global image
    index, view), so B's view 0 and C's single view coincide.
    """

    def __init__(self, images: STL10Images, pool: Sequence[int], views: Sequence[SeededView], train_seed: int):
        self.images = images
        self.pool = np.asarray(pool, dtype=np.int64)
        self.views = list(views)
        self.train_seed = int(train_seed)

    def __len__(self) -> int:
        return int(len(self.pool))

    def __getitem__(self, key: Tuple[int, int]) -> Tuple[torch.Tensor, ...]:
        from PIL import Image

        epoch, position = int(key[0]), int(key[1])
        gidx = int(self.pool[position])
        pil = Image.fromarray(self.images.get_hwc(gidx), "RGB")
        return tuple(v(pil, view_seed(self.train_seed, epoch, gidx, k)) for k, v in enumerate(self.views))


class EvalImages(Dataset):
    """Deterministic access to a labeled split: (uint8 CHW image, sample ID)."""

    def __init__(self, images: STL10Images, indices: Sequence[int] = None):
        self.images = images
        self.indices = np.arange(len(images), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return int(len(self.indices))

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        sid = int(self.indices[i])
        return torch.from_numpy(self.images.get_chw(sid)), sid


def epoch_permutation(train_seed: int, n_images: int, epoch: int) -> np.ndarray:
    return np.random.default_rng(sampler_seed(train_seed, n_images, epoch)).permutation(int(n_images))


def order_hash(perm: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(perm, dtype=np.int64).tobytes()).hexdigest()


class EpochBatchSampler(Sampler):
    """Yields batches of (epoch, position) keys for epochs [start_epoch, end_epoch).

    The order of each epoch depends only on (training seed, pool size, epoch),
    never on the method, so B and C see identical batches. Incomplete tail
    batches are dropped, which also rules out singleton BatchNorm batches.
    """

    def __init__(self, n_images: int, batch_size: int, train_seed: int, start_epoch: int, end_epoch: int):
        if batch_size < 2:
            raise ValueError("BatchNorm needs batches of at least 2")
        if n_images < batch_size:
            raise ValueError("pool smaller than one batch")
        self.n_images = int(n_images)
        self.batch_size = int(batch_size)
        self.train_seed = int(train_seed)
        self.start_epoch = int(start_epoch)
        self.end_epoch = int(end_epoch)
        self.steps_per_epoch = self.n_images // self.batch_size

    def __iter__(self) -> Iterator[List[Tuple[int, int]]]:
        for epoch in range(self.start_epoch, self.end_epoch):
            perm = epoch_permutation(self.train_seed, self.n_images, epoch)
            for b in range(self.steps_per_epoch):
                chunk = perm[b * self.batch_size:(b + 1) * self.batch_size]
                yield [(epoch, int(j)) for j in chunk]

    def __len__(self) -> int:
        return self.steps_per_epoch * max(0, self.end_epoch - self.start_epoch)


def worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)
