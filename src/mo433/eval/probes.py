"""The single probing implementation used identically for A, B, C and D.

Preprocessing (inside one sklearn Pipeline, so it is refit on every training
set, including every CV training fold): L2-normalize each feature vector,
then StandardScaler fitted on that draw's labeled training features only.
Probes: cosine k-NN with k = min(20, smallest class count in the draw),
LinearSVC and RBF SVC with hyperparameters chosen once by training-only CV.
"""
from __future__ import annotations

import time
import warnings
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from mo433.data.splits import k_for_labels

PROBE_CODE_VERSION = 1


def make_probe(probe: str, hyper: Optional[Dict[str, Any]], k: Optional[int], cfg_eval: Dict[str, Any]):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import Normalizer, StandardScaler
    from sklearn.svm import SVC, LinearSVC

    if probe == "knn":
        clf = KNeighborsClassifier(n_neighbors=int(k), metric=cfg_eval["knn"]["metric"], algorithm="brute")
    elif probe == "linear_svm":
        ls = cfg_eval["linear_svm"]
        clf = LinearSVC(C=float(hyper["C"]), dual=bool(ls["dual"]), max_iter=int(ls["max_iter"]), tol=float(ls["tol"]),
                        random_state=0)
    elif probe == "rbf_svm":
        clf = SVC(kernel="rbf", C=float(hyper["C"]), gamma=float(hyper["gamma"]),
                  cache_size=float(cfg_eval["rbf_svm"]["cache_size_mb"]))
    else:
        raise ValueError(probe)
    return make_pipeline(Normalizer(norm="l2"), StandardScaler(), clf)


def fit_score(probe: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
              hyper: Optional[Dict[str, Any]], cfg_eval: Dict[str, Any]) -> Dict[str, Any]:
    from sklearn.exceptions import ConvergenceWarning

    k = k_for_labels(y_tr, int(cfg_eval["knn"]["k_max"])) if probe == "knn" else None
    model = make_probe(probe, hyper, k, cfg_eval)
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    return {
        "probe": probe,
        "accuracy": float(np.mean(pred == y_te)),
        "n_labeled": int(len(y_tr)),
        "k": k,
        "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
        "seconds": time.perf_counter() - t0,
    }


def evaluate(train_X: np.ndarray, train_y: np.ndarray, test_X: np.ndarray, test_y: np.ndarray,
             evaluations: Sequence, probes: Sequence[str], hyper: Dict[str, Dict[str, Any]],
             cfg_eval: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run ``probes`` on every (fraction, draw, indices) in ``evaluations``."""
    rows = []
    for fraction, draw, idx in evaluations:
        idx = np.asarray(idx, dtype=np.int64)
        for probe in probes:
            res = fit_score(probe, train_X[idx], train_y[idx], test_X, test_y, hyper.get(probe), cfg_eval)
            res.update({"fraction": float(fraction), "draw": draw})
            rows.append(res)
    return rows


def limit_threads(n: int):
    """Context manager capping BLAS/OpenMP threads (no-op if threadpoolctl is missing)."""
    try:
        from threadpoolctl import threadpool_limits

        return threadpool_limits(limits=int(n))
    except ImportError:  # pragma: no cover
        import contextlib

        return contextlib.nullcontext()
