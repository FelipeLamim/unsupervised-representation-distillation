"""Unsupervised diagnostics: collapse checks, k-means NMI/ARI and t-SNE.

Conventions shared by every encoder:
* L2-normalize each feature vector.
* Standardize with a StandardScaler fitted on the 5,000 labeled-training
  features of the same encoder (features only; labels are not used).
* Labels enter only the scoring of k-NN/k-means.
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np

from mo433.data.splits import k_for_labels
from mo433.eval.probes import fit_score


def l2_normalize(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def coordinate_std(X: np.ndarray) -> Dict[str, float]:
    """Per-coordinate SD of L2-normalized features. Isotropic features give mean SD ~ 1/sqrt(d)."""
    Z = l2_normalize(X.astype(np.float64))
    sd = Z.std(axis=0)
    d = Z.shape[1]
    return {"mean_sd": float(sd.mean()), "min_sd": float(sd.min()), "max_sd": float(sd.max()),
            "dead_fraction": float(np.mean(sd < 1e-6)), "std_ratio": float(sd.mean() * np.sqrt(d)), "dim": int(d)}


def _standardizer(train_X: np.ndarray):
    from sklearn.preprocessing import StandardScaler

    return StandardScaler().fit(l2_normalize(train_X.astype(np.float64)))


def kmeans_scores(fit_X: np.ndarray, X: np.ndarray, y: np.ndarray, cfg_kmeans: Dict[str, Any]) -> Dict[str, float]:
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    Z = _standardizer(fit_X).transform(l2_normalize(X.astype(np.float64)))
    km = KMeans(n_clusters=int(cfg_kmeans["n_clusters"]), n_init=int(cfg_kmeans["n_init"]),
                random_state=int(cfg_kmeans["seed"]))
    pred = km.fit_predict(Z)
    return {"nmi": float(normalized_mutual_info_score(y, pred)), "ari": float(adjusted_rand_score(y, pred)),
            "n": int(len(y))}


def collapse_diagnostics(train_X: np.ndarray, train_y: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray,
                         cfg_eval: Dict[str, Any], num_classes: int) -> Dict[str, Any]:
    """k-NN on a fixed stratified split inside the labeled train set, coordinate SD and k-means NMI."""
    thr = cfg_eval["diagnostics"]
    knn = fit_score("knn", train_X[fit_idx], train_y[fit_idx], train_X[eval_idx], train_y[eval_idx], None, cfg_eval)
    chance = 1.0 / float(num_classes)
    sd = coordinate_std(train_X)
    km = kmeans_scores(train_X, train_X, train_y, cfg_eval["kmeans"])
    checks = {
        "knn_above_chance": knn["accuracy"] >= float(thr["knn_min_ratio_to_chance"]) * chance,
        "coordinate_sd_nonzero": sd["std_ratio"] >= float(thr["min_std_ratio"]),
        "kmeans_nmi_nonzero": km["nmi"] >= float(thr["min_nmi"]),
    }
    return {"knn_accuracy": knn["accuracy"], "knn_k": k_for_labels(train_y[fit_idx], int(cfg_eval["knn"]["k_max"])),
            "chance": chance, "coordinate_sd": sd, "kmeans_train": km, "checks": checks,
            "passed": bool(all(checks.values())), "thresholds": dict(thr),
            "split": {"fit": int(len(fit_idx)), "eval": int(len(eval_idx))}}


def tsne_embedding(train_X: np.ndarray, subset_X: np.ndarray, cfg_tsne: Dict[str, Any]) -> np.ndarray:
    import inspect

    from sklearn.manifold import TSNE

    Z = _standardizer(train_X).transform(l2_normalize(subset_X.astype(np.float64)))
    kwargs = dict(n_components=2, perplexity=float(cfg_tsne["perplexity"]), init=cfg_tsne["init"],
                  learning_rate=cfg_tsne["learning_rate"], random_state=int(cfg_tsne["seed"]))
    params = inspect.signature(TSNE.__init__).parameters
    kwargs["max_iter" if "max_iter" in params else "n_iter"] = int(cfg_tsne["max_iter"])
    return TSNE(**kwargs).fit_transform(Z).astype(np.float32)
