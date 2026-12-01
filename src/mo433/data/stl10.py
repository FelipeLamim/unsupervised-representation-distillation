"""Bounded-memory reader for the official STL-10 binary files.

Format (README of the official release): each image is 3 x 96 x 96 uint8,
stored channel by channel (R, G, B) and, within a channel, in column-major
order. Labels are uint8 in 1..10. We memory-map the files and decode one image
at a time, so a worker never loads the 2.76 GB unlabeled file to read a subset.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from mo433.ioutil import file_digest

H = W = 96
C = 3
IMG_BYTES = C * H * W  # 27,648

FILES = {
    "train": ("train_X.bin", "train_y.bin"),
    "test": ("test_X.bin", "test_y.bin"),
    "unlabeled": ("unlabeled_X.bin", None),
}
OFFICIAL_COUNTS = {"train": 5000, "test": 8000, "unlabeled": 100000}
# Reference MD5s of the official files, as listed in torchvision's STL10 metadata.
REFERENCE_MD5 = {
    "train_X.bin": "918c2871b30a85fa023e0c44e0bee87f",
    "train_y.bin": "5a34089d4802c674881badbb80307741",
    "unlabeled_X.bin": "5242ba1fed5e4be9e1e742405eb56ca4",
    "test_X.bin": "7f263ba9f9e0b06b93213547f721ac82",
    "test_y.bin": "36f9794fa4beb8a2c72628de14fa638e",
}
REFERENCE_TARBALL_MD5 = "91f7769df0f17e558f3565bffb0c7dfb"
CLASS_NAMES = ["airplane", "bird", "car", "cat", "deer", "dog", "horse", "monkey", "ship", "truck"]


class STL10FormatError(RuntimeError):
    pass


def decode_raw(raw: np.ndarray) -> np.ndarray:
    """Decode raw STL-10 bytes to row-major CHW uint8.

    ``raw`` has shape (N, 27648) or (27648,). The stored layout is
    [channel][column][row]; we return [channel][row][column].
    """
    a = np.asarray(raw, dtype=np.uint8)
    single = a.ndim == 1
    a = a.reshape(-1, C, W, H)  # (N, c, x=column, y=row)
    out = np.ascontiguousarray(a.transpose(0, 1, 3, 2))  # (N, c, row, column)
    return out[0] if single else out


def encode_chw(img_chw: np.ndarray) -> bytes:
    """Inverse of :func:`decode_raw` written directly from the format description.

    Used by tests and the synthetic smoke dataset: for each channel, emit the
    pixels column by column (column-major).
    """
    img = np.asarray(img_chw, dtype=np.uint8)
    if img.shape != (C, H, W):
        raise ValueError("expected (3, 96, 96)")
    out = bytearray()
    for c in range(C):
        for col in range(W):
            out.extend(img[c, :, col].tobytes())
    return bytes(out)


class STL10Images:
    """Lazy memory-mapped image file. Safe to pickle into DataLoader workers."""

    def __init__(self, path: os.PathLike, count: int):
        self.path = str(path)
        self.count = int(count)
        size = os.path.getsize(self.path)
        if size != self.count * IMG_BYTES:
            raise STL10FormatError("%s has %d bytes, expected %d images x %d" % (self.path, size, self.count, IMG_BYTES))
        self._mm: Optional[np.memmap] = None

    def _map(self) -> np.memmap:
        if self._mm is None:
            self._mm = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(self.count, IMG_BYTES))
        return self._mm

    def __len__(self) -> int:
        return self.count

    def get_chw(self, index: int) -> np.ndarray:
        """One decoded image (3, 96, 96), copied out of the map."""
        if index < 0 or index >= self.count:
            raise IndexError(index)
        return decode_raw(np.array(self._map()[index]))

    def get_hwc(self, index: int) -> np.ndarray:
        return np.ascontiguousarray(self.get_chw(index).transpose(1, 2, 0))

    def get_many_chw(self, indices: Sequence[int]) -> np.ndarray:
        idx = np.asarray(indices, dtype=np.int64)
        return decode_raw(np.asarray(self._map()[idx]))

    def __getstate__(self) -> Dict[str, Any]:
        state = dict(self.__dict__)
        state["_mm"] = None  # each process maps the file itself
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)


def read_labels(path: os.PathLike, count: int) -> np.ndarray:
    raw = np.fromfile(str(path), dtype=np.uint8)
    if raw.shape[0] != count:
        raise STL10FormatError("%s has %d labels, expected %d" % (path, raw.shape[0], count))
    if raw.min() < 1 or raw.max() > 10:
        raise STL10FormatError("labels must be in 1..10")
    return raw.astype(np.int64) - 1  # 0..9


def split_paths(stl10_dir: Path, split: str):
    xname, yname = FILES[split]
    return stl10_dir / xname, (stl10_dir / yname if yname else None)


def open_split(stl10_dir: Path, split: str, count: int):
    xp, yp = split_paths(stl10_dir, split)
    images = STL10Images(xp, count)
    labels = read_labels(yp, count) if yp is not None else None
    return images, labels


def verify_files(stl10_dir: Path, counts: Dict[str, int], check_md5: bool, official: bool) -> Dict[str, Any]:
    """Structural checks always; reference MD5s when ``official`` and ``check_md5``."""
    report: Dict[str, Any] = {"dir": str(stl10_dir), "files": {}, "ok": True, "problems": []}
    for split, (xname, yname) in FILES.items():
        n = int(counts[split])
        for name, unit in ((xname, IMG_BYTES), (yname, 1)):
            if name is None:
                continue
            p = stl10_dir / name
            entry: Dict[str, Any] = {"exists": p.exists()}
            if not p.exists():
                report["ok"] = False
                report["problems"].append("missing %s" % name)
                report["files"][name] = entry
                continue
            size = p.stat().st_size
            entry["bytes"] = size
            entry["expected_bytes"] = n * unit
            if size != n * unit:
                report["ok"] = False
                report["problems"].append("%s: %d bytes, expected %d" % (name, size, n * unit))
            entry["sha256"] = file_digest(p, "sha256")
            if official:
                entry["md5"] = file_digest(p, "md5")
                entry["reference_md5"] = REFERENCE_MD5[name]
                entry["md5_match"] = entry["md5"] == REFERENCE_MD5[name]
                if check_md5 and not entry["md5_match"]:
                    report["ok"] = False
                    report["problems"].append("%s: MD5 %s does not match reference %s" % (name, entry["md5"], REFERENCE_MD5[name]))
            report["files"][name] = entry
    if report["ok"]:
        for split in ("train", "test"):
            _, yp = split_paths(stl10_dir, split)
            y = read_labels(yp, int(counts[split]))
            bincount = np.bincount(y, minlength=10).tolist()
            report["%s_class_counts" % split] = bincount
            if official and len(set(bincount)) != 1:
                report["ok"] = False
                report["problems"].append("%s split is not class balanced: %s" % (split, bincount))
    return report


def orientation_statistics(images: STL10Images, indices: Sequence[int]) -> Dict[str, Any]:
    """Cheap statistical checks of channel order and orientation on real data.

    Natural photographs are brighter at the top (sky) than at the bottom and
    roughly mirror-symmetric left/right; ImageNet-like images have a higher
    mean red than mean blue. A transposed decode swaps the first two
    statistics; a BGR decode flips the colour statistic.
    """
    idx = np.asarray(indices, dtype=np.int64)
    sum_rgb = np.zeros(3, dtype=np.float64)
    sum_lum = np.zeros((H, W), dtype=np.float64)
    for start in range(0, len(idx), 500):  # bounded memory
        batch = images.get_many_chw(idx[start:start + 500]).astype(np.float32) / 255.0  # (n, 3, H, W)
        sum_rgb += batch.sum(axis=(0, 2, 3), dtype=np.float64)
        lum = 0.299 * batch[:, 0] + 0.587 * batch[:, 1] + 0.114 * batch[:, 2]
        sum_lum += lum.sum(axis=0, dtype=np.float64)
    n = float(len(idx))
    mean_rgb = sum_rgb / (n * H * W)
    mean_img = sum_lum / n
    top_minus_bottom = float(mean_img[: H // 2].mean() - mean_img[H // 2:].mean())
    left_minus_right = float(mean_img[:, : W // 2].mean() - mean_img[:, W // 2:].mean())
    stats = {
        "n_images": int(len(indices)),
        "mean_rgb": [float(v) for v in mean_rgb],
        "top_minus_bottom_luminance": top_minus_bottom,
        "left_minus_right_luminance": left_minus_right,
    }
    stats["channel_order_ok"] = bool(mean_rgb[0] > mean_rgb[2])
    stats["orientation_ok"] = bool(abs(top_minus_bottom) > abs(left_minus_right) and top_minus_bottom > 0)
    return stats


def write_contact_sheet(images: STL10Images, labels: np.ndarray, out_png: Path, per_class: int = 8) -> None:
    """Grid of training images (rows = classes) for a visual orientation check."""
    from PIL import Image

    rows = []
    for c in range(10):
        idx = np.flatnonzero(labels == c)[:per_class]
        rows.append(np.concatenate([images.get_hwc(int(i)) for i in idx], axis=1))
    sheet = np.concatenate(rows, axis=0)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet, "RGB").save(str(out_png))
