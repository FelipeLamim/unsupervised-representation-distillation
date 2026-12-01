"""CSV exports of every result table and of the derived numbers cited in the text.

Pure Python (no third-party imports). Input: the ``summary`` dictionary built by
``mo433.analysis.summary.build_summary`` from the experiment records. Output: one
CSV per table, with full precision and explicit units in the column names:

* ``*_pct``  accuracy in percent (0-100);
* ``*_pp``   difference in percentage points;
* ``*_gpu_hours`` / ``*_minutes`` measured local GPU time;
* fractions of labels are written as ``label_fraction_pct`` (1, 10, 50, 100).

The mapping from report tables/figures to these files is documented in README.md.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from mo433.analysis import stats
from mo433.ioutil import atomic_write_json, now_iso, write_csv

SETTINGS = ("half", "full")
SIZES = ("small", "large")
ROWS = ("A", "B", "C", "D")
PROBES = ("knn", "linear_svm", "rbf_svm")


def fkey(f: float) -> str:
    return repr(float(f))


def _fractions(summary: Dict[str, Any]) -> List[float]:
    return sorted({float(e["fraction"]) for e in summary["label_evaluations"]})


def _pct(x: Optional[float]) -> Optional[float]:
    return None if x is None else 100.0 * float(x)


def _seed_str(d: Dict[str, float], scale: float = 100.0) -> str:
    return ";".join("%s:%.6f" % (k, scale * float(v)) for k, v in sorted(d.items(), key=lambda kv: str(kv[0])))


def _sizes_for(row: str) -> Iterable[str]:
    return ("teacher",) if row == "D" else SIZES


# ----------------------------------------------------------------- accuracy
def accuracy_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Mean/SD per (setting, row, size, probe, fraction). A and D are shared and repeated in both settings."""
    out = []
    for st in SETTINGS:
        for row in ROWS:
            for size in _sizes_for(row):
                for probe in PROBES:
                    for f in _fractions(summary):
                        r = summary["accuracy"][st][row][size][probe][fkey(f)]
                        if not r:
                            continue
                        out.append({
                            "data_setting": st, "row": row, "size": size, "probe": probe,
                            "label_fraction_pct": 100.0 * f, "records_setting": r["setting"],
                            "n_seeds": r["n_seeds"], "n_draws": r["n_draws"],
                            "mean_accuracy_pct": _pct(r["mean"]), "sd_between_seeds_pct": _pct(r["sd_seed"]),
                            "within_seed_draw_sd_pct": _pct(r["within_seed_draw_sd"]),
                            "seed_scores_pct": _seed_str(r["seed_scores"]),
                        })
    return out


def seed_score_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Seed-level scores (mean over labeled draws), one row per training seed."""
    out = []
    seen = set()
    for st in SETTINGS:
        for row in ROWS:
            for size in _sizes_for(row):
                for probe in PROBES:
                    for f in _fractions(summary):
                        r = summary["accuracy"][st][row][size][probe][fkey(f)]
                        if not r:
                            continue
                        key = (r["setting"], row, size, probe, f)
                        if key in seen:  # A and D appear once (records_setting = shared)
                            continue
                        seen.add(key)
                        for seed, score in sorted(r["seed_scores"].items(), key=lambda kv: str(kv[0])):
                            out.append({"records_setting": r["setting"], "row": row, "size": size,
                                        "seed": "" if seed in ("None", None) else seed, "probe": probe,
                                        "label_fraction_pct": 100.0 * f, "n_draws": r["n_draws"],
                                        "seed_accuracy_pct": _pct(score)})
    return out


def paired_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    params = {}
    eff = summary.get("efficiency") or {}
    for size in SIZES:
        m = (eff.get("models") or {}).get(size)
        if m:
            params[size] = m["params"]
    out = []
    for st in SETTINGS:
        for size in SIZES:
            for probe in PROBES:
                for f in _fractions(summary):
                    g = summary["paired"][st][size][probe][fkey(f)]
                    if not g:
                        continue
                    out.append({
                        "data_setting": st, "size": size, "student_params": params.get(size, ""), "probe": probe,
                        "label_fraction_pct": 100.0 * f, "n_seeds": g["n_seeds"],
                        "mean_B_pct": _pct(g["mean_B"]), "sd_B_pct": _pct(g["sd_B"]),
                        "mean_C_pct": _pct(g["mean_C"]), "sd_C_pct": _pct(g["sd_C"]),
                        "mean_gap_C_minus_B_pp": _pct(g["mean_gap"]), "sd_gap_pp": _pct(g["sd_gap"]),
                        "spread_max_sd_pp": _pct(g["spread"]),
                        "within_seed_draw_sd_gap_pp": _pct(g["within_seed_draw_sd_gap"]),
                        "verdict_descriptive": g["verdict"], "seed_gaps_pp": _seed_str(g["seed_gaps"]),
                    })
    return out


def ablation_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    ab = summary["ablation_grid"]
    out = []
    for size in SIZES:
        h, fu = ab["cells"]["half"][size], ab["cells"]["full"][size]
        ch = ab["change_full_minus_half"].get(size)
        out.append({"size": size, "probe": ab["probe"], "label_fraction_pct": 100.0 * float(ab["fraction"]),
                    "half_mean_gap_pp": _pct(h["mean_gap"]), "half_sd_gap_pp": _pct(h["sd_gap"]),
                    "half_verdict": h["verdict"], "full_mean_gap_pp": _pct(fu["mean_gap"]),
                    "full_sd_gap_pp": _pct(fu["sd_gap"]), "full_verdict": fu["verdict"],
                    "change_full_minus_half_pp": _pct(ch),
                    "same_direction_for_both_sizes": ab["same_direction_for_both_sizes"]})
    return out


def retention_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for st in SETTINGS:
        for size in SIZES:
            for probe in PROBES:
                for f in _fractions(summary):
                    cell = summary["retention"][st][size][probe][fkey(f)] or {}
                    acc = summary["accuracy"][st]
                    a, b = acc["A"][size][probe][fkey(f)], acc["B"][size][probe][fkey(f)]
                    out.append({"data_setting": st, "size": size, "probe": probe, "label_fraction_pct": 100.0 * f,
                                "A_over_D": cell.get("A_over_D"), "B_over_D": cell.get("B_over_D"),
                                "C_over_D": cell.get("C_over_D"), "C_minus_D_pp": _pct(cell.get("C_minus_D")),
                                "B_minus_A_pp": _pct(b["mean"] - a["mean"]) if (a and b) else None})
    return out


# ----------------------------------------------------------------- representation structure
def clustering_summary_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for st in SETTINGS:
        for row in ROWS:
            for size in _sizes_for(row):
                c = summary["clustering_summary"][st].get(row, {}).get(size)
                if c:
                    out.append({"data_setting": st, "row": row, "size": size, "n_encoders": c["n"],
                                "nmi_mean": c["nmi_mean"], "nmi_sd": c["nmi_sd"],
                                "ari_mean": c["ari_mean"], "ari_sd": c["ari_sd"]})
    return out


def diagnostics_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    groups: Dict[tuple, List[Dict[str, Any]]] = {}
    for d in summary["diagnostics"].values():
        groups.setdefault((d["setting"], d["row"], d["size"]), []).append(d)
    order = [("shared", "D", "teacher"), ("shared", "A", "small"), ("shared", "A", "large")]
    order += [(st, row, s) for st in SETTINGS for row in ("B", "C") for s in SIZES]
    out = []
    for key in order:
        g = groups.get(key)
        if not g:
            continue
        out.append({"records_setting": key[0], "row": key[1], "size": key[2], "n_encoders": len(g),
                    "knn_diag_accuracy_pct": _pct(stats.mean([x["knn_accuracy"] for x in g])),
                    "coordinate_std_ratio": stats.mean([x["std_ratio"] for x in g]),
                    "kmeans_nmi_train": stats.mean([x["nmi_train"] for x in g]),
                    "n_passed_all_checks": sum(1 for x in g if x["passed"])})
    return out


def agreement_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [{"label_fraction_pct": 100.0 * float(f), "n_encoders": v["n_encoders"],
             "spearman_nmi_vs_linear_svm": v["spearman_nmi_vs_linear_svm"]}
            for f, v in sorted(summary["agreement"].items(), key=lambda kv: float(kv[0]))]


# ----------------------------------------------------------------- efficiency and budget
def efficiency_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    eff = summary["efficiency"]
    out = []
    for name in ("small", "large", "teacher"):
        m = eff["models"][name]
        lat = m["latency"]
        heads = m.get("train_only_heads_params") or {}
        out.append({
            "model": name, "input_size_px": m["input_size"], "feature_dim": m["feature_dim"], "params": m["params"],
            "macs": m["macs"]["macs"], "flops": m["macs"]["flops"],
            "latency_fp32_mean_ms": lat.get("fp32", {}).get("mean_ms"),
            "latency_fp32_median_ms": lat.get("fp32", {}).get("median_ms"),
            "latency_fp16_mean_ms": lat.get("fp16", {}).get("mean_ms"),
            "latency_fp16_median_ms": lat.get("fp16", {}).get("median_ms"),
            "latency_batch_size": lat.get("fp32", {}).get("batch_size"),
            "latency_warmup": lat.get("fp32", {}).get("warmup"), "latency_iters": lat.get("fp32", {}).get("iters"),
            "train_head_params_B": heads.get("B_vicreg_projector", ""),
            "train_head_params_C": heads.get("C_distill_projector", ""),
            "device": (eff.get("device") or {}).get("name", ""),
        })
    return out


def budget_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for st in SETTINGS:
        for method in ("B", "C"):
            rs = [t for t in summary["training"].values() if t["amount"] == st and t["method"] == method]
            if not rs:
                continue
            t = rs[0]
            out.append({"data_setting": st, "method": method, "n_images": t["n_images"], "epochs": t["epochs"],
                        "steps_per_epoch": t["steps_per_epoch"], "scheduled_steps_per_run": t["total_steps"],
                        "n_runs": len(rs), "applied_updates_total": sum(r["optimizer_steps_applied"] for r in rs),
                        "scheduled_steps_total": sum(r["total_steps"] for r in rs),
                        "views_per_image": t["views_per_image"], "physical_batch": t["physical_batch"],
                        "effective_batch": t["effective_batch"], "gradient_accumulation": t["gradient_accumulation"]})
    return out


def _loss_drop_last3(curve: List[float]) -> Optional[float]:
    if len(curve) < 4 or not curve[-4]:
        return None
    return (curve[-4] - curve[-1]) / abs(curve[-4])


def training_run_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for rid, t in sorted(summary["training"].items()):
        drop = _loss_drop_last3(t.get("loss_curve") or [])
        out.append({"run_id": rid, "method": t["method"], "size": t["size"], "seed": t["seed"],
                    "data_setting": t["amount"], "n_images": t["n_images"], "epochs": t["epochs"],
                    "scheduled_steps": t["total_steps"], "optimizer_steps_applied": t["optimizer_steps_applied"],
                    "optimizer_steps_skipped": t["optimizer_steps_skipped"],
                    "overflow_backward_retries": t.get("overflow_retries") or 0,
                    "train_minutes": 60.0 * t["gpu_hours"], "gpu_hours": t["gpu_hours"],
                    "teacher_forward_gpu_hours": t["teacher_forward_gpu_hours"], "final_loss": t["final_loss"],
                    "loss_drop_last3_epochs_pct": _pct(drop), "n_attempts": t.get("n_attempts")})
    return out


def overflow_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    old = summary.get("superseded_budget")
    if not old:
        return []
    rec = {r["run_id"]: r for r in old["runs"]}
    pairs = sorted({(t["size"], t["seed"]) for t in summary["training"].values()},
                   key=lambda p: (p[0] == "large", p[1]))
    out = []
    for size, seed in pairs:
        row = {"size": size, "seed": seed}
        for st in SETTINGS:
            rid = "%s_%s_B_s%d" % (st, size, seed)
            row["v1_skipped_updates_%s" % st] = rec[rid]["optimizer_steps_skipped"]
            row["v1_applied_updates_%s" % st] = rec[rid]["optimizer_steps_applied"]
            row["v1_scheduled_steps_%s" % st] = rec[rid]["total_steps"]
            row["final_overflow_retries_%s" % st] = summary["training"][rid].get("overflow_retries") or 0
        out.append(row)
    return out


def superseded_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    old = summary.get("superseded_budget") or {}
    return [{k: r.get(k) for k in ("run_id", "total_steps", "optimizer_steps_applied", "optimizer_steps_skipped",
                                   "gpu_hours", "backbone_sha256")} for r in old.get("runs", [])]


def cost_cell_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    c = summary["costs"]
    out = []
    for st in SETTINGS:
        for size in SIZES:
            for m in ("B", "C"):
                cell = c["by_cell"].get("%s_%s_%s" % (st, size, m))
                if not cell:
                    continue
                share = (cell["teacher_forward_gpu_hours_mean"] / cell["gpu_hours_mean"]
                         if m == "C" and cell["gpu_hours_mean"] > 0 else None)
                out.append({"data_setting": st, "size": size, "method": m, "n_runs": cell["n_runs"],
                            "gpu_minutes_per_run_mean": 60.0 * cell["gpu_hours_mean"],
                            "gpu_hours_per_run_mean": cell["gpu_hours_mean"], "gpu_hours_per_run_sd": cell["gpu_hours_sd"],
                            "teacher_forward_minutes_per_run_mean": 60.0 * cell["teacher_forward_gpu_hours_mean"],
                            "teacher_forward_share_pct": _pct(share)})
    return out


def cost_marginal_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    c = summary["costs"]
    out = []
    for key, m in sorted(c["marginal"].items()):
        st, size = key.split("_", 1)
        out.append({"data_setting": st, "size": size, "probe": c["grid_probe"],
                    "label_fraction_pct": 100.0 * float(c["grid_fraction"]), "gap_C_minus_B_pp": m["gap_pp"],
                    "B_minutes_per_run": 60.0 * m["B_gpu_hours"], "C_minutes_per_run": 60.0 * m["C_gpu_hours"],
                    "delta_C_minus_B_minutes": 60.0 * m["delta_gpu_hours"],
                    "teacher_forward_minutes_per_run": 60.0 * m["teacher_forward_gpu_hours"],
                    "nominal_total_C_reference_gpu_hours": m.get("nominal_total_C_reference_gpu_hours"),
                    "nominal_incremental_reference_gpu_hours": m.get("nominal_incremental_reference_gpu_hours"),
                    "nominal_total_C_extrapolated_gpu_hours": m.get("nominal_total_C_extrapolated_gpu_hours"),
                    "nominal_incremental_extrapolated_gpu_hours": m.get("nominal_incremental_extrapolated_gpu_hours")})
    return out


def cost_total_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    c = summary["costs"]
    t = dict(c["totals_gpu_hours"])
    t["teacher_pretraining_reference_external"] = c["teacher_pretraining_reference_gpu_hours"]
    t["teacher_pretraining_extrapolated_external"] = c["teacher_pretraining_extrapolated_gpu_hours"]
    return [{"quantity": k, "gpu_hours": v} for k, v in sorted(t.items())]


def benchmark_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    b = summary.get("benchmark")
    if not b:
        return []
    res = str(summary["decisions"]["student_input_size"])
    tim = b["timings_by_resolution"].get(res) or list(b["timings_by_resolution"].values())[0]
    lb = b["loader"]
    best_b = max(lb["B_two_views"], key=lambda r: r["images_per_s"])
    out = [{"measurement": "loader", "method": "B", "size": "", "images_per_s": best_b["images_per_s"],
            "workers": best_b["workers"], "peak_memory_gib": "", "note": "two augmented views"},
           {"measurement": "loader", "method": "C", "size": "", "images_per_s": lb["C_one_view"]["images_per_s"],
            "workers": lb["C_one_view"]["workers"], "peak_memory_gib": "", "note": "one augmented view"},
           {"measurement": "teacher_forward_224", "method": "", "size": "teacher",
            "images_per_s": b["teacher_forward"]["images_per_s"], "workers": "", "peak_memory_gib": "",
            "note": b["teacher_forward"]["precision"]}]
    for size in SIZES:
        for m in ("B", "C"):
            k = "%s_%s" % (m, size)
            peak = b["memory_trials"][str(b["chosen_batch"])][k].get("peak_bytes", 0) / 2 ** 30
            out.append({"measurement": "synthetic_batch_step", "method": m, "size": size,
                        "images_per_s": tim["compute"][k]["images_per_s"], "workers": "", "peak_memory_gib": peak,
                        "note": "adapter, host-to-device copy, forward, backward, update; no loader"})
            out.append({"measurement": "end_to_end_step", "method": m, "size": size,
                        "images_per_s": tim["end_to_end"][k]["images_per_s"], "workers": "", "peak_memory_gib": "",
                        "note": "real data and augmentations"})
    return out


def calibration_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    cal = summary.get("calibration")
    if not cal:
        return []
    out = []
    for probe in ("linear_svm", "rbf_svm"):
        for r in cal["grid"][probe]:
            out.append({"probe": probe, "C": r["hyper"]["C"], "gamma": r["hyper"].get("gamma", ""),
                        "cv_mean_accuracy_pct": _pct(r["mean"]), "cv_fold_sd_pct": _pct(r["std"]),
                        "chosen": r["hyper"] == cal["chosen"][probe], "folds": cal.get("folds"),
                        "calibration_encoder": cal.get("encoder_id")})
    return out


# ----------------------------------------------------------------- scalars cited in the text
def derived_number_rows(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def add(key: str, value: Any, unit: str, description: str) -> None:
        out.append({"key": key, "value": value, "unit": unit, "description": description})

    em = summary["efficiency"]["models"]
    for size in SIZES:
        add("teacher_over_%s_params" % size, em["teacher"]["params"] / float(em[size]["params"]), "ratio",
            "teacher parameters / %s student parameters" % size)
        for prec in ("fp32", "fp16"):
            t, s = em["teacher"]["latency"].get(prec, {}), em[size]["latency"].get(prec, {})
            if t.get("mean_ms") and s.get("mean_ms"):
                add("teacher_over_%s_latency_%s" % (size, prec), t["mean_ms"] / s["mean_ms"], "ratio",
                    "batch-1 mean latency, teacher / %s student, %s" % (size, prec))
    main = "full"
    fr = _fractions(summary)
    for f in fr:
        gs = summary["paired"][main]["small"]["linear_svm"][fkey(f)]
        gl = summary["paired"][main]["large"]["linear_svm"][fkey(f)]
        if gs and gl:
            add("size_gap_difference_linear_svm_%g" % (100 * f), _pct(gl["mean_gap"] - gs["mean_gap"]), "pp",
                "(C-B large) - (C-B small), linear SVM, full data, %g%% labels" % (100 * f))
    for m in ("B", "C"):
        drops = [_loss_drop_last3(t["loss_curve"]) for t in summary["training"].values()
                 if t["method"] == m and t["amount"] == main and len(t["loss_curve"]) >= 4]
        drops = [d for d in drops if d is not None]
        if drops:
            add("loss_drop_last3_epochs_%s" % m, _pct(stats.mean(drops)), "percent",
                "mean relative drop of the epoch loss from epoch 17 to 20, full data, method %s" % m)
    verdicts = [g["verdict"] for st in SETTINGS for size in SIZES for p in PROBES for g in
                summary["paired"][st][size][p].values() if g]
    for v in ("C", "B", "inconclusive"):
        add("paired_cells_verdict_%s" % v, sum(1 for x in verdicts if x == v), "count",
            "paired C-B cells (2 settings x 2 sizes x 3 probes x 4 fractions) with this descriptive verdict")
    old = summary.get("superseded_budget")
    if old:
        for st in SETTINGS:
            rr = [r for r in old["runs"] if r["run_id"].startswith(st + "_")]
            if rr:
                att = sum(r["total_steps"] for r in rr)
                sk = sum(r["optimizer_steps_skipped"] for r in rr)
                add("v1_B_applied_updates_%s" % st, att - sk, "count", "superseded B runs, %s data" % st)
                add("v1_B_scheduled_steps_%s" % st, att, "count", "superseded B runs, %s data" % st)
                add("v1_B_lost_updates_%s_pct" % st, 100.0 * sk / att, "percent", "superseded B runs, %s data" % st)
    add("final_overflow_backward_retries_total",
        sum(t.get("overflow_retries") or 0 for t in summary["training"].values()), "count",
        "backward retries after FP16 overflow in the final matrix (no scheduled batch consumed)")
    lock = summary.get("lock") or {}
    if lock.get("projected_total_gpu_hours") is not None:
        add("benchmark_projected_total_gpu_hours", lock["projected_total_gpu_hours"], "GPU-h",
            "benchmark projection for the full study (planning estimate)")
        add("benchmark_target_gpu_hours", lock.get("target_gpu_hours"), "GPU-h", "planning target")
    return out


TABLES = {
    # file name: (builder, columns)
    "accuracy_summary.csv": (accuracy_rows, ["data_setting", "row", "size", "probe", "label_fraction_pct",
                                             "records_setting", "n_seeds", "n_draws", "mean_accuracy_pct",
                                             "sd_between_seeds_pct", "within_seed_draw_sd_pct", "seed_scores_pct"]),
    "seed_scores.csv": (seed_score_rows, ["records_setting", "row", "size", "seed", "probe", "label_fraction_pct",
                                          "n_draws", "seed_accuracy_pct"]),
    "paired_differences.csv": (paired_rows, ["data_setting", "size", "student_params", "probe", "label_fraction_pct",
                                             "n_seeds", "mean_B_pct", "sd_B_pct", "mean_C_pct", "sd_C_pct",
                                             "mean_gap_C_minus_B_pp", "sd_gap_pp", "spread_max_sd_pp",
                                             "within_seed_draw_sd_gap_pp", "verdict_descriptive", "seed_gaps_pp"]),
    "ablation_grid.csv": (ablation_rows, ["size", "probe", "label_fraction_pct", "half_mean_gap_pp", "half_sd_gap_pp",
                                          "half_verdict", "full_mean_gap_pp", "full_sd_gap_pp", "full_verdict",
                                          "change_full_minus_half_pp", "same_direction_for_both_sizes"]),
    "retention.csv": (retention_rows, ["data_setting", "size", "probe", "label_fraction_pct", "A_over_D", "B_over_D",
                                       "C_over_D", "C_minus_D_pp", "B_minus_A_pp"]),
    "clustering_summary.csv": (clustering_summary_rows, ["data_setting", "row", "size", "n_encoders", "nmi_mean",
                                                         "nmi_sd", "ari_mean", "ari_sd"]),
    "diagnostics_summary.csv": (diagnostics_rows, ["records_setting", "row", "size", "n_encoders",
                                                   "knn_diag_accuracy_pct", "coordinate_std_ratio", "kmeans_nmi_train",
                                                   "n_passed_all_checks"]),
    "agreement.csv": (agreement_rows, ["label_fraction_pct", "n_encoders", "spearman_nmi_vs_linear_svm"]),
    "efficiency.csv": (efficiency_rows, ["model", "input_size_px", "feature_dim", "params", "macs", "flops",
                                         "latency_fp32_mean_ms", "latency_fp32_median_ms", "latency_fp16_mean_ms",
                                         "latency_fp16_median_ms", "latency_batch_size", "latency_warmup",
                                         "latency_iters", "train_head_params_B", "train_head_params_C", "device"]),
    "training_budget.csv": (budget_rows, ["data_setting", "method", "n_images", "epochs", "steps_per_epoch",
                                          "scheduled_steps_per_run", "n_runs", "applied_updates_total",
                                          "scheduled_steps_total", "views_per_image", "physical_batch",
                                          "effective_batch", "gradient_accumulation"]),
    "training_runs.csv": (training_run_rows, ["run_id", "method", "size", "seed", "data_setting", "n_images", "epochs",
                                              "scheduled_steps", "optimizer_steps_applied", "optimizer_steps_skipped",
                                              "overflow_backward_retries", "train_minutes", "gpu_hours",
                                              "teacher_forward_gpu_hours", "final_loss", "loss_drop_last3_epochs_pct",
                                              "n_attempts"]),
    "overflow_correction.csv": (overflow_rows, ["size", "seed", "v1_skipped_updates_half", "v1_skipped_updates_full",
                                                "final_overflow_retries_half", "final_overflow_retries_full",
                                                "v1_applied_updates_half", "v1_scheduled_steps_half",
                                                "v1_applied_updates_full", "v1_scheduled_steps_full"]),
    "superseded_B_runs.csv": (superseded_rows, ["run_id", "total_steps", "optimizer_steps_applied",
                                                "optimizer_steps_skipped", "gpu_hours", "backbone_sha256"]),
    "costs_by_cell.csv": (cost_cell_rows, ["data_setting", "size", "method", "n_runs", "gpu_minutes_per_run_mean",
                                           "gpu_hours_per_run_mean", "gpu_hours_per_run_sd",
                                           "teacher_forward_minutes_per_run_mean", "teacher_forward_share_pct"]),
    "costs_marginal.csv": (cost_marginal_rows, ["data_setting", "size", "probe", "label_fraction_pct",
                                                "gap_C_minus_B_pp", "B_minutes_per_run", "C_minutes_per_run",
                                                "delta_C_minus_B_minutes", "teacher_forward_minutes_per_run",
                                                "nominal_total_C_reference_gpu_hours",
                                                "nominal_incremental_reference_gpu_hours",
                                                "nominal_total_C_extrapolated_gpu_hours",
                                                "nominal_incremental_extrapolated_gpu_hours"]),
    "costs_totals.csv": (cost_total_rows, ["quantity", "gpu_hours"]),
    "benchmark.csv": (benchmark_rows, ["measurement", "method", "size", "images_per_s", "workers", "peak_memory_gib",
                                       "note"]),
    "svm_calibration.csv": (calibration_rows, ["probe", "C", "gamma", "cv_mean_accuracy_pct", "cv_fold_sd_pct",
                                               "chosen", "folds", "calibration_encoder"]),
    "derived_numbers.csv": (derived_number_rows, ["key", "value", "unit", "description"]),
}


def export_tables(summary: Dict[str, Any], out_dir: Path, only: Optional[List[str]] = None) -> Dict[str, Any]:
    """Write the CSV tables into ``out_dir``; returns {file: number of rows}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Any] = {}
    for name, (builder, columns) in TABLES.items():
        stem = name[:-4]
        if only and name not in only and stem not in only:
            continue
        rows = builder(summary)
        write_csv(out_dir / name, rows, columns)
        written[name] = len(rows)
    atomic_write_json(out_dir / "tables_manifest.json",
                      {"created": now_iso(), "synthetic": bool(summary.get("synthetic")), "files": written})
    return written
