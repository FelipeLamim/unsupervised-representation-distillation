"""Collect every saved record into tidy CSVs and one summary.json (pure Python).

No number is typed by hand: tables, figures and the paper text are generated
from this summary, which is generated from the run, probe and cost records.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from mo433.analysis import stats
from mo433.config import effective_config
from mo433.design import encoders, label_evaluations, training_matrix
from mo433.ioutil import atomic_write_json, now_iso, read_json_or_none, read_jsonl, write_csv
from mo433.pipeline.layout import Layout


def fkey(fraction: float) -> str:
    return repr(float(fraction))


def tidy_rows(cfg: Dict[str, Any], lay: Layout, counts: Dict[str, int]) -> List[Dict[str, Any]]:
    rows = []
    for e in encoders(cfg, counts):
        for kind in ("knn", "svm"):
            rec = read_json_or_none(lay.probes / ("%s__%s.json" % (e.encoder_id, kind)))
            if rec is None:
                continue
            ident = rec["identity"]
            for r in rec["rows"]:
                rows.append({
                    "data_setting": e.data_setting, "row": e.row, "size": e.size,
                    "seed": "" if e.seed is None else int(e.seed), "fraction": float(r["fraction"]),
                    "draw": str(r["draw"]), "probe": r["probe"], "accuracy": float(r["accuracy"]),
                    "encoder_id": e.encoder_id, "shared_across_settings": e.row in ("A", "D"),
                    "train_feature_key": ident["train_key"], "test_feature_key": ident["test_key"],
                    "n_labeled": int(r["n_labeled"]), "k": "" if r.get("k") is None else int(r["k"]),
                    "converged": bool(r.get("converged", True)),
                })
    rows.sort(key=lambda r: (r["data_setting"], r["row"], r["size"], str(r["seed"]), r["fraction"], r["draw"], r["probe"]))
    return rows


def _settings(cfg: Dict[str, Any]) -> List[str]:
    return list(cfg["amounts"]["order"])


def _fractions(cfg: Dict[str, Any]) -> List[float]:
    return [float(x) for x in cfg["data"]["label_fractions"]]


def build_summary(cfg: Dict[str, Any], root: Path) -> Dict[str, Any]:
    lay = Layout(root)
    lock = read_json_or_none(lay.lock_file) or {}
    eff = effective_config(cfg, lock.get("decisions"))
    counts = eff["amount_counts"]
    rows = tidy_rows(cfg, lay, counts)
    sl = stats.seed_level(rows)
    sizes = list(cfg["student"]["size_order"])
    probes = list(cfg["evaluation"]["probes"])
    out: Dict[str, Any] = {"created": now_iso(), "decisions": eff["decisions"], "amount_counts": counts,
                           "synthetic": bool(cfg["study"].get("synthetic", False)), "lock": lock,
                           "label_evaluations": label_evaluations(cfg)}

    # Accuracy summaries per row.
    acc: Dict[str, Any] = {}
    for st in _settings(cfg):
        acc[st] = {}
        for row in ("A", "B", "C", "D"):
            acc[st][row] = {}
            for size in (sizes if row != "D" else ["teacher"]):
                acc[st][row][size] = {}
                for p in probes:
                    acc[st][row][size][p] = {}
                    for f in _fractions(cfg):
                        acc[st][row][size][p][fkey(f)] = stats.row_summary(sl, st, row, size, f, p)
    out["accuracy"] = acc

    paired: Dict[str, Any] = {}
    for st in _settings(cfg):
        paired[st] = {}
        for size in sizes:
            paired[st][size] = {}
            for p in probes:
                paired[st][size][p] = {fkey(f): stats.paired_gap(rows, st, size, f, p) for f in _fractions(cfg)}
    out["paired"] = paired

    # Retention of the teacher's accuracy.
    ret: Dict[str, Any] = {}
    for st in _settings(cfg):
        ret[st] = {}
        for size in sizes:
            ret[st][size] = {}
            for p in probes:
                ret[st][size][p] = {}
                for f in _fractions(cfg):
                    d = acc[st]["D"]["teacher"][p][fkey(f)]
                    cell = {}
                    for row in ("A", "B", "C"):
                        r = acc[st][row][size][p][fkey(f)]
                        if d and r and d["mean"] > 0:
                            cell[row + "_over_D"] = r["mean"] / d["mean"]
                            cell[row + "_minus_D"] = r["mean"] - d["mean"]
                    ret[st][size][p][fkey(f)] = cell
    out["retention"] = ret

    # Ablation grid (data amount x size) at the configured display fraction/probe.
    gp, gf = cfg["report"]["grid_probe"], float(cfg["report"]["grid_fraction"])
    cells = {st: {size: paired[st][size][gp][fkey(gf)] for size in sizes} for st in _settings(cfg)}
    change = {}
    for size in sizes:
        h, fu = cells.get("half", {}).get(size), cells.get("full", {}).get(size)
        if h and fu:
            change[size] = fu["mean_gap"] - h["mean_gap"]
    same_dir = None  # undefined if a change is missing or below 0.1 pp
    if len(change) == len(sizes) and all(abs(v) >= 0.001 for v in change.values()):
        same_dir = all(v > 0 for v in change.values()) or all(v < 0 for v in change.values())
    out["ablation_grid"] = {"probe": gp, "fraction": gf, "cells": cells, "change_full_minus_half": change,
                            "same_direction_for_both_sizes": same_dir}

    # Efficiency, costs, clustering, diagnostics, calibration, training records.
    effrec = read_json_or_none(lay.efficiency_file)
    out["efficiency"] = effrec
    out["calibration"] = read_json_or_none(lay.calibration_file)
    out["benchmark"] = read_json_or_none(lay.benchmark / "benchmark.json")
    out["superseded_budget"] = read_json_or_none(lay.results / "superseded_budget.json")
    out["teacher_check"] = read_json_or_none(lay.teacher_dir / "teacher_check.json")
    out["data_check"] = read_json_or_none(lay.data_checks / "stl10_verification.json")

    out["gap_vs_params"] = []
    if effrec:
        for st in _settings(cfg):
            for size in sizes:
                for f in _fractions(cfg):
                    g = paired[st][size]["linear_svm"][fkey(f)]
                    if g:
                        out["gap_vs_params"].append({"setting": st, "size": size, "fraction": f,
                                                     "params": effrec["models"][size]["params"], "mean_gap": g["mean_gap"],
                                                     "sd_gap": g["sd_gap"], "seed_gaps": g["seed_gaps"],
                                                     "verdict": g["verdict"]})

    clus = {}
    for e in encoders(cfg, counts):
        c = read_json_or_none(lay.clustering / ("%s.json" % e.encoder_id))
        if c:
            clus[e.encoder_id] = {"row": e.row, "size": e.size, "seed": e.seed, "setting": e.data_setting,
                                  "nmi": c["nmi"], "ari": c["ari"]}
    out["clustering"] = clus
    out["clustering_summary"] = clustering_summary(cfg, clus)
    out["agreement"] = agreement(cfg, clus, sl)

    diags = {}
    for e in encoders(cfg, counts):
        d = read_json_or_none(lay.diagnostics / ("%s.json" % e.encoder_id))
        if d:
            diags[e.encoder_id] = {"row": e.row, "size": e.size, "seed": e.seed, "setting": e.data_setting,
                                   "knn_accuracy": d["knn_accuracy"], "std_ratio": d["coordinate_sd"]["std_ratio"],
                                   "mean_sd": d["coordinate_sd"]["mean_sd"], "nmi_train": d["kmeans_train"]["nmi"],
                                   "passed": d["passed"], "checks": d["checks"]}
    out["diagnostics"] = diags

    training = {}
    for r in training_matrix(cfg, counts):
        comp = read_json_or_none(lay.run_dir(r.run_id) / "complete.json")
        epochs = read_jsonl(lay.run_dir(r.run_id) / "epochs.jsonl")
        attempts = read_jsonl(lay.run_dir(r.run_id) / "attempts.jsonl")
        if comp:
            training[r.run_id] = {k: comp.get(k) for k in (
                "method", "size", "seed", "amount", "n_images", "epochs", "steps_per_epoch", "total_steps",
                "optimizer_steps_applied", "optimizer_steps_skipped", "overflow_retries", "images_seen", "views_per_image", "physical_batch",
                "effective_batch", "gradient_accumulation", "train_seconds", "gpu_hours", "teacher_forward_seconds",
                "teacher_forward_gpu_hours", "final_loss", "n_attempts", "overhead_seconds_outside_epochs")}
            training[r.run_id]["loss_curve"] = [e["loss_mean"] for e in epochs]
            training[r.run_id]["data_wait_share"] = (sum(e["data_wait_s"] for e in epochs) /
                                                     max(1e-9, sum(e["elapsed_s"] for e in epochs)))
            training[r.run_id]["attempt_statuses"] = [a.get("status") for a in attempts]
    out["training"] = training
    out["costs"] = costs(cfg, lay, training, paired, gp, gf, sizes)
    out["crossovers"] = crossovers(cfg, paired, sizes, probes)
    out["events"] = events(out, rows)
    return out


def clustering_summary(cfg: Dict[str, Any], clus: Dict[str, Any]) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    for st in _settings(cfg):
        res[st] = {}
        for row in ("A", "B", "C", "D"):
            res[st][row] = {}
            for size in (cfg["student"]["size_order"] if row != "D" else ["teacher"]):
                target = "shared" if row in ("A", "D") else st
                vals = [v for v in clus.values() if v["row"] == row and v["size"] == size and v["setting"] == target]
                if not vals:
                    continue
                res[st][row][size] = {"nmi_mean": stats.mean([v["nmi"] for v in vals]),
                                      "nmi_sd": stats.sd([v["nmi"] for v in vals]),
                                      "ari_mean": stats.mean([v["ari"] for v in vals]),
                                      "ari_sd": stats.sd([v["ari"] for v in vals]), "n": len(vals)}
    return res


def agreement(cfg: Dict[str, Any], clus: Dict[str, Any], sl: Dict) -> Dict[str, Any]:
    """Rank agreement between k-means NMI and linear-SVM accuracy across encoders."""
    res = {}
    main = cfg["report"]["main_setting"]
    for f in _fractions(cfg):
        xs, ys, ids = [], [], []
        for eid, c in clus.items():
            setting = c["setting"]
            if setting not in ("shared", main):
                continue
            key = (setting, c["row"], c["size"], c["seed"], f, "linear_svm")
            if key in sl:
                xs.append(c["nmi"])
                ys.append(sl[key]["mean"])
                ids.append(eid)
        res[fkey(f)] = {"spearman_nmi_vs_linear_svm": stats.spearman(xs, ys), "n_encoders": len(xs)}
    return res


def costs(cfg: Dict[str, Any], lay: Layout, training: Dict[str, Any], paired: Dict[str, Any], gp: str, gf: float,
          sizes: List[str]) -> Dict[str, Any]:
    pc = cfg["teacher"]["pretraining_cost"]
    ref = float(pc["reference_wall_clock_hours"]) * float(pc["reference_gpus"])
    extrap = ref * float(pc["assumed_released_epochs"]) / float(pc["reference_epochs"])
    by_cell: Dict[str, Any] = {}
    for st in _settings(cfg):
        for size in sizes:
            for m in ("B", "C"):
                vals = [t for t in training.values() if t["method"] == m and t["size"] == size and t["amount"] == st]
                if vals:
                    by_cell["%s_%s_%s" % (st, size, m)] = {
                        "gpu_hours_mean": stats.mean([v["gpu_hours"] for v in vals]),
                        "gpu_hours_sd": stats.sd([v["gpu_hours"] for v in vals]),
                        "teacher_forward_gpu_hours_mean": stats.mean([v["teacher_forward_gpu_hours"] for v in vals]),
                        "n_runs": len(vals)}
    marginal = {}
    for st in _settings(cfg):
        for size in sizes:
            b, c = by_cell.get("%s_%s_B" % (st, size)), by_cell.get("%s_%s_C" % (st, size))
            g = paired.get(st, {}).get(size, {}).get(gp, {}).get(fkey(gf))
            if not (b and c and g):
                continue
            delta_h = c["gpu_hours_mean"] - b["gpu_hours_mean"]
            gap_pp = 100.0 * g["mean_gap"]
            cell = {"gap_pp": gap_pp, "delta_gpu_hours": delta_h, "C_gpu_hours": c["gpu_hours_mean"],
                    "B_gpu_hours": b["gpu_hours_mean"], "teacher_forward_gpu_hours": c["teacher_forward_gpu_hours_mean"]}
            cell["pp_per_extra_local_gpu_hour"] = gap_pp / delta_h if delta_h > 0 else None
            for label, pre in (("reference", ref), ("extrapolated", extrap)):
                cell["nominal_total_C_%s_gpu_hours" % label] = pre + c["gpu_hours_mean"]
                cell["nominal_incremental_%s_gpu_hours" % label] = pre + delta_h
            marginal["%s_%s" % (st, size)] = cell
    totals = {"B": sum(t["gpu_hours"] for t in training.values() if t["method"] == "B"),
              "C": sum(t["gpu_hours"] for t in training.values() if t["method"] == "C"),
              "teacher_forward_within_C": sum(t["teacher_forward_gpu_hours"] for t in training.values() if t["method"] == "C")}
    extraction_seconds = 0.0
    for meta_path in sorted(lay.features.glob("*.json")) if lay.features.exists() else []:
        meta = read_json_or_none(meta_path) or {}
        if meta.get("device") == "cuda":
            extraction_seconds += float(meta.get("seconds", 0.0))
    bench = read_json_or_none(lay.benchmark / "benchmark.json") or {}
    totals["feature_extraction"] = extraction_seconds / 3600.0
    totals["benchmark_one_time"] = float(bench.get("benchmark_seconds", 0.0)) / 3600.0
    previous = read_json_or_none(lay.results / "superseded_budget.json") or {}
    totals["superseded_B_training"] = float(previous.get("superseded_B_gpu_hours", 0.0))
    totals["study_total_local"] = totals["B"] + totals["C"] + totals["feature_extraction"] + totals["benchmark_one_time"]
    totals["recorded_training_including_superseded"] = totals["B"] + totals["C"] + totals["superseded_B_training"]
    return {"teacher_pretraining_reference_gpu_hours": ref, "teacher_pretraining_extrapolated_gpu_hours": extrap,
            "reference": pc, "by_cell": by_cell, "marginal": marginal, "totals_gpu_hours": totals,
            "grid_probe": gp, "grid_fraction": gf,
            "note": "teacher-forward time is a component of C's measured time and is not added again"}


def crossovers(cfg: Dict[str, Any], paired: Dict[str, Any], sizes: List[str], probes: List[str]) -> List[Dict[str, Any]]:
    """Sign changes of the mean C-B gap across size, data amount or label fraction."""
    out = []
    settings = _settings(cfg)
    fr = _fractions(cfg)
    for p in probes:
        for st in settings:
            for f in fr:
                gs = [paired[st][s][p][fkey(f)] for s in sizes]
                if all(gs) and gs[0]["mean_gap"] * gs[1]["mean_gap"] < 0:
                    out.append({"axis": "size", "probe": p, "setting": st, "fraction": f,
                                "gaps": {s: g["mean_gap"] for s, g in zip(sizes, gs)},
                                "verdicts": {s: g["verdict"] for s, g in zip(sizes, gs)}})
        for size in sizes:
            for f in fr:
                gs = [paired[st][size][p][fkey(f)] for st in settings]
                if all(gs) and gs[0]["mean_gap"] * gs[1]["mean_gap"] < 0:
                    out.append({"axis": "data", "probe": p, "size": size, "fraction": f,
                                "gaps": {st: g["mean_gap"] for st, g in zip(settings, gs)},
                                "verdicts": {st: g["verdict"] for st, g in zip(settings, gs)}})
            for st in settings:
                gs = [paired[st][size][p][fkey(f)] for f in fr]
                for f0, f1, g0, g1 in zip(fr, fr[1:], gs, gs[1:]):
                    if g0 and g1 and g0["mean_gap"] * g1["mean_gap"] < 0:
                        out.append({"axis": "fraction", "probe": p, "setting": st, "size": size,
                                    "between": [f0, f1], "gaps": [g0["mean_gap"], g1["mean_gap"]]})
    return out


def events(summary: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Facts from logs used to ground the 'difficulties' section."""
    ev: List[Dict[str, Any]] = []
    bench = summary.get("benchmark") or {}
    trials = bench.get("memory_trials") or {}
    ooms = sorted({(int(b), k) for b, cases in trials.items() for k, v in cases.items() if not v.get("ok")})
    if ooms:
        ev.append({"kind": "oom_trials", "cases": ["batch %d %s" % x for x in ooms]})
    if bench:
        ev.append({"kind": "batch_choice", "chosen": bench.get("chosen_batch"), "plan": bench.get("plan", {}).get("chosen")})
        loader = bench.get("loader", {})
        ev.append({"kind": "loader", "workers": loader.get("chosen_workers"),
                   "B_images_per_s": max((r["images_per_s"] for r in loader.get("B_two_views", [])), default=None),
                   "C_images_per_s": (loader.get("C_one_view") or {}).get("images_per_s")})
    for rid, t in sorted((summary.get("training") or {}).items()):
        if t.get("n_attempts", 1) and int(t.get("n_attempts", 1)) > 1:
            ev.append({"kind": "resumed_run", "run_id": rid, "attempts": t.get("attempt_statuses")})
        if t.get("optimizer_steps_skipped"):
            ev.append({"kind": "amp_skipped_steps", "run_id": rid, "skipped": t["optimizer_steps_skipped"]})
        if t.get("data_wait_share", 0) > 0.3:
            ev.append({"kind": "loader_bound_run", "run_id": rid, "data_wait_share": t["data_wait_share"]})
    for eid, d in sorted((summary.get("diagnostics") or {}).items()):
        if not d.get("passed"):
            ev.append({"kind": "diagnostic_flag", "encoder_id": eid, "checks": d.get("checks")})
    nonconv = sorted({r["encoder_id"] for r in rows if not r.get("converged", True)})
    if nonconv:
        ev.append({"kind": "linear_svm_convergence", "encoders": nonconv,
                   "n_fits": sum(1 for r in rows if not r.get("converged", True))})
    return ev


def write_analysis(cfg: Dict[str, Any], root: Path, out_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Build summary.json and the tidy CSVs from the records under ``root``.

    With ``out_dir`` the derived files go to ``out_dir/summary.json`` and
    ``out_dir/tables/``, so the record tree (e.g. the published ``artifacts/``)
    is only read. Without it they are written next to the records (legacy layout).
    """
    lay = Layout(root)
    lock = read_json_or_none(lay.lock_file) or {}
    counts = effective_config(cfg, lock.get("decisions"))["amount_counts"]
    rows = tidy_rows(cfg, lay, counts)
    tables_dir = Path(out_dir) / "tables" if out_dir is not None else lay.results
    summary_path = Path(out_dir) / "summary.json" if out_dir is not None else lay.summary_file
    tables_dir.mkdir(parents=True, exist_ok=True)
    write_csv(tables_dir / "metrics_tidy.csv", rows, stats.TIDY_FIELDS)
    summary = build_summary(cfg, root)
    # Tidy secondary tables.
    clus_rows = [dict(encoder_id=k, **{kk: ("" if vv is None else vv) for kk, vv in v.items()}) for k, v in
                 sorted(summary["clustering"].items())]
    write_csv(tables_dir / "clustering.csv", clus_rows, ["encoder_id", "row", "size", "seed", "setting", "nmi", "ari"])
    pg_rows = []
    for st, by_size in summary["paired"].items():
        for size, by_probe in by_size.items():
            for p, by_f in by_probe.items():
                for f, g in by_f.items():
                    if g:
                        pg_rows.append({"data_setting": st, "size": size, "probe": p, "fraction": f,
                                        "mean_gap_pp": 100 * g["mean_gap"],
                                        "sd_gap_pp": "" if g["sd_gap"] is None else 100 * g["sd_gap"],
                                        "spread_pp": "" if g["spread"] is None else 100 * g["spread"],
                                        "verdict": g["verdict"], "n_seeds": g["n_seeds"],
                                        "seed_gaps_pp": ";".join("%s:%.4f" % (s, 100 * v) for s, v in g["seed_gaps"].items())})
    write_csv(tables_dir / "paired_gaps.csv", pg_rows,
              ["data_setting", "size", "probe", "fraction", "mean_gap_pp", "sd_gap_pp", "spread_pp", "verdict", "n_seeds",
               "seed_gaps_pp"])
    atomic_write_json(summary_path, _clean(summary))
    return summary


def _clean(obj: Any) -> Any:
    """JSON-safe copy (NaN/inf -> None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj


def load_summary(root: Path) -> Optional[Dict[str, Any]]:
    return read_json_or_none(Layout(root).summary_file)


def load_summary_file(path: Path) -> Optional[Dict[str, Any]]:
    return read_json_or_none(path)
