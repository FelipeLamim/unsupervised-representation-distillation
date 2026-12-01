"""One-time SVM hyperparameter choice by stratified CV inside the labeled training set.

Calibration encoder: full-data small B checkpoint, seed 17, 100% labels. The
test split is never touched. The chosen numeric values are then frozen and
applied to every encoder.
"""
from __future__ import annotations

import itertools
from typing import Any, Dict, List

import numpy as np

from mo433.eval.probes import make_probe


def _cv_score(probe: str, hyper: Dict[str, Any], X: np.ndarray, y: np.ndarray, folds, cfg_eval: Dict[str, Any],
              n_jobs: int) -> Dict[str, Any]:
    from sklearn.model_selection import cross_val_score

    scores = cross_val_score(make_probe(probe, hyper, None, cfg_eval), X, y, cv=folds, scoring="accuracy",
                             n_jobs=int(n_jobs))
    return {"probe": probe, "hyper": dict(hyper), "mean": float(np.mean(scores)), "std": float(np.std(scores, ddof=1)),
            "fold_scores": [float(s) for s in scores]}


def _pick(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Highest mean CV accuracy; ties broken by smaller C, then smaller gamma."""
    best = max(r["mean"] for r in rows)
    tied = [r for r in rows if abs(r["mean"] - best) <= 1e-12]
    tied.sort(key=lambda r: (r["hyper"]["C"], r["hyper"].get("gamma", 0.0)))
    return tied[0]


def calibrate(X: np.ndarray, y: np.ndarray, cfg_eval: Dict[str, Any]) -> Dict[str, Any]:
    from sklearn.model_selection import StratifiedKFold

    cal = cfg_eval["svm_calibration"]
    folds = StratifiedKFold(n_splits=int(cal["cv_folds"]), shuffle=True, random_state=int(cal["cv_seed"]))
    n_jobs = int(cfg_eval.get("cpu_jobs", 1))
    lin = [_cv_score("linear_svm", {"C": float(c)}, X, y, folds, cfg_eval, n_jobs) for c in cal["C_grid"]]
    rbf = [_cv_score("rbf_svm", {"C": float(c), "gamma": float(g)}, X, y, folds, cfg_eval, n_jobs)
           for c, g in itertools.product(cal["C_grid"], cal["gamma_grid"])]
    chosen_lin, chosen_rbf = _pick(lin), _pick(rbf)
    return {
        "chosen": {"linear_svm": chosen_lin["hyper"], "rbf_svm": chosen_rbf["hyper"]},
        "cv_mean_accuracy": {"linear_svm": chosen_lin["mean"], "rbf_svm": chosen_rbf["mean"]},
        "grid": {"linear_svm": lin, "rbf_svm": rbf},
        "folds": int(cal["cv_folds"]), "cv_seed": int(cal["cv_seed"]),
        "preprocessing": "L2 normalize -> StandardScaler fitted inside each training fold",
        "n_samples": int(len(y)),
        "note": "training split only; the test split is not used",
    }
