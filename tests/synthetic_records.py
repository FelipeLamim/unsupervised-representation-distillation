"""Synthetic result records for tests of the record gate and of the CSV export (pure Python).

Writes a structurally complete but fake output tree into a *test* directory.
Every record carries ``synthetic: true``; the strict real-data gate (``verify``
on real configs, ``export-records``) refuses such trees, so these numbers can
never be mistaken for results.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Dict

from mo433.config import effective_config
from mo433.design import encoder_id_A, encoders, label_evaluations, training_matrix
from mo433.ioutil import atomic_write_json, hash_obj, now_iso, sha256_file, write_jsonl
from mo433.pipeline.layout import Layout
from mo433.seeding import derive_seed

SCENARIOS = {
    # (gap small, gap large, noise SD) in accuracy units
    "c_wins": (0.06, 0.04, 0.004),
    "b_wins": (-0.05, -0.06, 0.004),
    "mixed": (0.05, -0.05, 0.004),
    "inconclusive": (0.002, -0.001, 0.012),
}


def _acc(row: str, size: str, fraction: float, scenario: str, rng: random.Random) -> float:
    g_small, g_large, noise = SCENARIOS[scenario]
    lf = math.log10(fraction * 100.0) / 2.0  # 0 at 1%, 1 at 100%
    base = {"A": 0.30 + 0.12 * lf, "B": 0.42 + 0.20 * lf, "D": 0.90 + 0.06 * lf}
    if row == "C":
        v = base["B"] + (g_small if size == "small" else g_large) * (1.2 - 0.4 * lf)
    else:
        v = base[row]
    if size == "large" and row in ("A", "B", "C"):
        v += 0.02
    return min(0.99, max(0.05, v + rng.gauss(0.0, noise)))


def _dummy_file(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("SYNTHETIC TEST ARTIFACT - not a model or feature file\n" + text, encoding="utf-8")
    return sha256_file(path)


def _synthetic_tsne(path: Path, eid: str) -> None:
    """A loadable fake 2-D embedding when numpy is available; a marker file otherwise."""
    try:
        import numpy as np
    except ImportError:
        _dummy_file(path, eid)
        return
    rng = np.random.default_rng(derive_seed("synthetic-tsne", eid) & 0xFFFFFFFF)
    labels = np.repeat(np.arange(10), 20)
    centers = rng.normal(scale=5.0, size=(10, 2))
    emb = (centers[labels] + rng.normal(size=(200, 2))).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(path), embedding=emb, sample_ids=np.arange(200), labels=labels)


def write_synthetic_outputs(cfg: Dict[str, Any], root: Path, scenario: str = "c_wins") -> Dict[str, Any]:
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    lay = Layout(root)
    decisions = {"main_unlabeled_count": int(cfg["data"]["main_unlabeled_count"]), "epochs": int(cfg["training"]["epochs"]),
                 "student_input_size": int(cfg["student"]["input"]["size"]),
                 "batch_size": int(cfg["training"]["target_batch_size"]), "num_workers": 2}
    eff = effective_config(cfg, decisions)
    counts = eff["amount_counts"]
    atomic_write_json(lay.lock_file, {"created": now_iso(), "decisions": decisions, "synthetic": True,
                                      "projected_total_gpu_hours": 3.5, "target_gpu_hours": 48.0, "fits_target": True,
                                      "physical_batch": decisions["batch_size"], "effective_batch": decisions["batch_size"],
                                      "gradient_accumulation": 1})
    b = decisions["batch_size"]
    trials = {str(x): {k: {"ok": True, "peak_bytes": int(1.5e9 * x / 64)} for k in ("B_small", "B_large", "C_small", "C_large")}
              for x in (64, 48, 32)}
    timing = {"compute": {k: {"images_per_s": v, "seconds_per_step": b / v} for k, v in
                          (("B_small", 2400.0), ("C_small", 1500.0), ("B_large", 1100.0), ("C_large", 900.0))},
              "end_to_end": {k: {"images_per_s": v, "seconds_per_step": b / v} for k, v in
                             (("B_small", 1800.0), ("C_small", 1300.0), ("B_large", 1000.0), ("C_large", 800.0))},
              "extraction_images_per_s": {"small": 9000.0, "large": 5000.0, "teacher": 1200.0}}
    atomic_write_json(lay.benchmark / "benchmark.json", {
        "created": now_iso(), "device": {"type": "cuda", "name": "SYNTHETIC GPU"}, "memory_trials": trials,
        "chosen_batch": b, "loader": {"B_two_views": [{"workers": 4, "images_per_s": 2500.0}],
                                      "C_one_view": {"workers": 4, "images_per_s": 4800.0}, "chosen_workers": 4},
        "teacher_forward": {"images_per_s": 1500.0, "precision": "fp16 autocast"},
        "timings_by_resolution": {str(decisions["student_input_size"]): timing},
        "plan": {"chosen": {"candidate": decisions, "total_hours": 3.5, "fits": True}, "evaluated": [], "target_hours": 48.0},
        "benchmark_seconds": 240.0, "synthetic": True})
    rng = random.Random(derive_seed("synthetic-report", scenario))
    hyper = {"linear_svm": {"C": 1.0}, "rbf_svm": {"C": 10.0, "gamma": 0.01}}
    # Training records.
    for r in training_matrix(cfg, counts):
        d = lay.run_dir(r.run_id)
        steps = decisions["epochs"] * (r.n_images // b)
        losses = [2.0 * math.exp(-0.12 * e) + 0.3 for e in range(decisions["epochs"])]
        spec = {"spec_hash": hash_obj(["synthetic", r.run_id]), "synthetic": True}
        atomic_write_json(d / "spec.json", spec)
        fsha = _dummy_file(d / "final_backbone.pt", r.run_id)
        gpu_h = steps * (0.05 if r.method == "B" else 0.07) * (2.0 if r.size == "large" else 1.0) / 3600.0
        atomic_write_json(d / "complete.json", {
            "run_id": r.run_id, "status": "complete", "spec_hash": spec["spec_hash"], "run": r.to_dict(), "method": r.method,
            "size": r.size, "seed": r.seed, "amount": r.amount, "n_images": r.n_images, "epochs": decisions["epochs"],
            "steps_per_epoch": r.n_images // b, "total_steps": steps, "optimizer_steps_applied": steps,
            "optimizer_steps_skipped": 0, "images_seen": steps * b, "views_per_image": 2 if r.method == "B" else 1,
            "physical_batch": b, "effective_batch": b, "gradient_accumulation": 1, "train_seconds": gpu_h * 3600.0,
            "gpu_hours": gpu_h, "teacher_forward_seconds": (0.4 * gpu_h * 3600.0) if r.method == "C" else 0.0,
            "teacher_forward_gpu_hours": (0.4 * gpu_h) if r.method == "C" else 0.0, "final_loss": losses[-1],
            "order_sha256": [hash_obj([r.seed, r.n_images, e]) for e in range(decisions["epochs"])],
            "init_state_sha256": hash_obj([r.size, r.seed]), "backbone_sha256": "synthetic",
            "backbone_file_sha256": fsha, "optimizer": dict(cfg["training"]["optimizer"]),
            "scheduler": dict(cfg["training"]["scheduler"]), "device": {"type": "cuda", "name": "SYNTHETIC GPU"},
            "synthetic": True, "n_attempts": 1, "overhead_seconds_outside_epochs": 5.0})
        write_jsonl(d / "epochs.jsonl", [{"epoch": e, "loss_mean": lv, "elapsed_s": gpu_h * 3600.0 / decisions["epochs"],
                                          "data_wait_s": 0.1, "optimizer_steps_applied": r.n_images // b} for e, lv in enumerate(losses)])
        write_jsonl(d / "attempts.jsonl", [{"status": "complete", "attempt_seconds": gpu_h * 3600.0 + 5.0}])
    # Per-encoder records.
    evals = label_evaluations(cfg)
    for e in encoders(cfg, counts):
        keys = {}
        for split in ("train", "test"):
            npz = lay.features / ("%s__%s.npz" % (e.encoder_id, split))
            sha = _dummy_file(npz, e.encoder_id + split)
            keys[split] = hash_obj([e.encoder_id, split, "synthetic"])
            atomic_write_json(npz.with_suffix(".json"), {"key": keys[split], "npz_sha256": sha, "seconds": 3.0,
                                                         "device": "cuda", "synthetic": True})
        knn_acc = _acc(e.row, e.size if e.row != "D" else "teacher", 1.0, scenario, rng) - 0.03
        atomic_write_json(lay.diagnostics / ("%s.json" % e.encoder_id), {
            "identity": {"train_key": keys["train"]}, "knn_accuracy": knn_acc, "passed": True,
            "checks": {"knn_above_chance": True, "coordinate_sd_nonzero": True, "kmeans_nmi_nonzero": True},
            "coordinate_sd": {"std_ratio": 0.4, "mean_sd": 0.03}, "kmeans_train": {"nmi": 0.2 + 0.5 * knn_acc}})
        seed_rng = random.Random(derive_seed("synthetic-acc", scenario, e.encoder_id))
        for kind, probes in (("knn", ["knn"]), ("svm", ["linear_svm", "rbf_svm"])):
            rows = []
            for ev in evals:
                for p in probes:
                    a = _acc(e.row, e.size if e.row != "D" else "teacher", float(ev["fraction"]), scenario, seed_rng)
                    a += {"knn": -0.02, "linear_svm": 0.0, "rbf_svm": 0.01}[p]
                    rows.append({"probe": p, "accuracy": a, "fraction": ev["fraction"], "draw": ev["draw"],
                                 "n_labeled": int(5000 * ev["fraction"]), "k": 5 if p == "knn" else None, "converged": True})
            atomic_write_json(lay.probes / ("%s__%s.json" % (e.encoder_id, kind)), {
                "identity": {"train_key": keys["train"], "test_key": keys["test"], "hyper": hyper if kind == "svm" else None},
                "encoder": e.to_dict(), "rows": rows, "synthetic": True})
        atomic_write_json(lay.clustering / ("%s.json" % e.encoder_id), {"nmi": 0.15 + 0.55 * knn_acc, "ari": 0.05 + 0.5 * knn_acc,
                                                                       "synthetic": True})
    seed = int(cfg["evaluation"]["display_seed"])
    for size in cfg["student"]["size_order"]:
        for eid in (encoder_id_A(size, seed), "full_%s_B_s%d" % (size, seed), "full_%s_C_s%d" % (size, seed), "D_teacher"):
            _synthetic_tsne(lay.tsne / ("%s.npz" % eid), eid)
    atomic_write_json(lay.calibration_file, {
        "chosen": hyper, "encoder_id": "full_small_B_s17", "folds": 5, "cv_seed": 0, "synthetic": True,
        "grid": {"linear_svm": [{"hyper": {"C": c}, "mean": 0.6 + 0.01 * i, "std": 0.01} for i, c in enumerate((0.1, 1.0, 10.0))],
                 "rbf_svm": [{"hyper": {"C": c, "gamma": g}, "mean": 0.62, "std": 0.01}
                             for c in (0.1, 1.0, 10.0) for g in (0.001, 0.01, 0.1)]}})
    from mo433.arch_math import student_params, vit_params, student_macs, vit_macs

    models = {}
    for size in cfg["student"]["size_order"]:
        w = cfg["student"]["sizes"][size]
        res = decisions["student_input_size"]
        macs = student_macs(w, res)
        models[size] = {"params": student_params(w), "feature_dim": int(w[-1]), "input_size": res,
                        "macs": {"macs": macs, "flops": 2 * macs},
                        "latency": {"fp32": {"mean_ms": 1.2 if size == "small" else 1.6},
                                    "fp16": {"mean_ms": 1.5 if size == "small" else 1.7}},
                        "train_only_heads_params": {"B_vicreg_projector": 1000000, "C_distill_projector": 500000}}
    tm = vit_macs(cfg["teacher"]["arch"])
    models["teacher"] = {"params": vit_params(cfg["teacher"]["arch"]), "feature_dim": 384, "input_size": 224,
                         "macs": {"macs": tm, "flops": 2 * tm},
                         "latency": {"fp32": {"mean_ms": 4.8}, "fp16": {"mean_ms": 3.9}}, "train_only_heads_params": {}}
    for model in models.values():
        for latency in model["latency"].values():
            latency.update(median_ms=latency["mean_ms"], warmup=50, iters=300)
    atomic_write_json(lay.efficiency_file, {"models": models, "device": {"name": "SYNTHETIC GPU"}, "synthetic": True,
                                            "teacher_to_large_param_ratio": models["teacher"]["params"] / models["large"]["params"]})
    atomic_write_json(lay.teacher_dir / "teacher_check.json", {"diagnostics_passed": True, "synthetic": True})
    atomic_write_json(lay.data_checks / "stl10_verification.json", {"ok": True, "synthetic": True, "files": {}})
    return {"root": str(root), "scenario": scenario}
