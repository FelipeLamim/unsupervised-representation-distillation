"""Persisted index sets: unlabeled pool, labeled draws, diagnostic and display subsets."""
from __future__ import annotations

import pickle
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

from mo433.ioutil import atomic_write_json, hash_obj, read_json, sha256_bytes

SPLITS_VERSION = 1


def k_for_labels(labels: Iterable[int], k_max: int = 20) -> int:
    """k = min(k_max, smallest per-class count in the labeled draw)."""
    counts = Counter(int(v) for v in labels)
    if not counts:
        raise ValueError("empty labeled draw")
    return int(min(k_max, min(counts.values())))


def unlabeled_permutation(seed: int, n_total: int) -> np.ndarray:
    return np.random.default_rng(int(seed)).permutation(int(n_total)).astype(np.int64)


def nested_pool(perm: np.ndarray, main_count: int, half_count: int) -> Dict[str, np.ndarray]:
    if not (0 < half_count < main_count <= len(perm)):
        raise ValueError("need 0 < half < main <= pool size")
    return {"full": perm[:main_count].copy(), "half": perm[:half_count].copy()}


def label_subsets(y_train: np.ndarray, fractions: Sequence[float], draws: Sequence[int]) -> Dict[Tuple[float, int], np.ndarray]:
    """Stratified labeled draws, exactly as in the assignment's reference code."""
    from sklearn.model_selection import train_test_split

    subsets: Dict[Tuple[float, int], np.ndarray] = {}
    for frac in fractions:
        frac = float(frac)
        for draw in draws:
            if frac == 1.0:
                subsets[(frac, int(draw))] = np.arange(len(y_train))
            else:
                idx, _ = train_test_split(np.arange(len(y_train)), train_size=frac, stratify=y_train, random_state=int(draw))
                subsets[(frac, int(draw))] = np.sort(np.asarray(idx, dtype=np.int64))
    return subsets


def diagnostic_split(y_train: np.ndarray, seed: int, eval_fraction: float) -> Tuple[np.ndarray, np.ndarray]:
    from sklearn.model_selection import train_test_split

    fit_idx, eval_idx = train_test_split(np.arange(len(y_train)), test_size=float(eval_fraction),
                                         stratify=y_train, random_state=int(seed))
    return np.sort(fit_idx).astype(np.int64), np.sort(eval_idx).astype(np.int64)


def stratified_subset(y: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    picks = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        take = min(int(per_class), len(idx))
        picks.append(np.sort(rng.choice(idx, size=take, replace=False)))
    return np.sort(np.concatenate(picks)).astype(np.int64)


def _arr_hash(a: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(a, dtype=np.int64).tobytes())


def build_and_save(out_dir: Path, cfg: Dict[str, Any], y_train: np.ndarray, y_test: np.ndarray,
                   n_unlabeled: int) -> Dict[str, Any]:
    """Create every index set once and persist it (npz + json manifest + pickle)."""
    d = cfg["data"]
    out_dir.mkdir(parents=True, exist_ok=True)
    perm = unlabeled_permutation(d["unlabeled_permutation_seed"], n_unlabeled)
    subsets = label_subsets(y_train, d["label_fractions"], d["label_draw_seeds"])
    fit_idx, eval_idx = diagnostic_split(y_train, d["diagnostic_split_seed"], d["diagnostic_eval_fraction"])
    tsne_idx = stratified_subset(y_test, d["tsne_per_class"], d["tsne_subset_seed"])
    arrays = {"unlabeled_permutation": perm, "diag_fit": fit_idx, "diag_eval": eval_idx, "tsne_test_subset": tsne_idx}
    for (frac, draw), idx in subsets.items():
        arrays["label_f%s_d%d" % (repr(float(frac)), draw)] = idx
    np.savez(str(out_dir / "splits.npz"), **arrays)
    with open(out_dir / "label_subsets.pkl", "wb") as f:  # format used in the assignment
        pickle.dump(subsets, f)
    manifest = {
        "version": SPLITS_VERSION,
        "unlabeled_permutation_seed": int(d["unlabeled_permutation_seed"]),
        "n_unlabeled_total": int(n_unlabeled),
        "label_fractions": [float(x) for x in d["label_fractions"]],
        "label_draw_seeds": [int(x) for x in d["label_draw_seeds"]],
        "diagnostic_split_seed": int(d["diagnostic_split_seed"]),
        "diagnostic_eval_fraction": float(d["diagnostic_eval_fraction"]),
        "tsne_per_class": int(d["tsne_per_class"]),
        "tsne_subset_seed": int(d["tsne_subset_seed"]),
        "hashes": {k: _arr_hash(v) for k, v in sorted(arrays.items())},
        "sizes": {k: int(len(v)) for k, v in sorted(arrays.items())},
        "label_draw_k": {k: k_for_labels(y_train[v], int(cfg["evaluation"]["knn"]["k_max"]))
                         for k, v in sorted(arrays.items()) if k.startswith("label_")},
    }
    manifest["identity"] = hash_obj({k: v for k, v in manifest.items() if k != "label_draw_k"})
    atomic_write_json(out_dir / "splits.json", manifest)
    return manifest


class Splits:
    """Read-only access to the persisted index sets, verified against their hashes."""

    def __init__(self, out_dir: Path):
        self.dir = Path(out_dir)
        self.manifest = read_json(self.dir / "splits.json")
        with np.load(str(self.dir / "splits.npz")) as z:
            self.arrays = {k: z[k].astype(np.int64) for k in z.files}
        for k, h in self.manifest["hashes"].items():
            if k not in self.arrays or _arr_hash(self.arrays[k]) != h:
                raise RuntimeError("split array %s does not match its recorded hash" % k)

    @property
    def identity(self) -> str:
        return str(self.manifest["identity"])

    def pool(self, n_images: int) -> np.ndarray:
        """First ``n_images`` of the fixed permutation (nested by construction)."""
        perm = self.arrays["unlabeled_permutation"]
        if n_images > len(perm):
            raise ValueError("pool larger than the unlabeled split")
        return perm[: int(n_images)].copy()

    def label_draw(self, fraction: float, draw: int) -> np.ndarray:
        return self.arrays["label_f%s_d%d" % (repr(float(fraction)), int(draw))]

    def evaluations(self) -> List[Tuple[float, Any, np.ndarray]]:
        """(fraction, draw, indices) for every evaluated draw; 100% only once."""
        out = []
        for frac in self.manifest["label_fractions"]:
            if float(frac) >= 1.0:
                out.append((1.0, "all", self.label_draw(1.0, self.manifest["label_draw_seeds"][0])))
            else:
                for draw in self.manifest["label_draw_seeds"]:
                    out.append((float(frac), int(draw), self.label_draw(frac, draw)))
        return out

    def diag(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.arrays["diag_fit"], self.arrays["diag_eval"]

    def tsne_subset(self) -> np.ndarray:
        return self.arrays["tsne_test_subset"]
