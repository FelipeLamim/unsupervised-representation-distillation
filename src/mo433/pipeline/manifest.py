"""Completeness and provenance verification (pure Python; no torch needed).

``verify_study`` is the gate of the strict final report: every one of the 20
trainings, all baseline features, probe outputs, diagnostics, clustering,
t-SNE panels, efficiency and cost records must exist, match their recorded
hashes and come from a real (non-synthetic) CUDA run under the locked
configuration. Paired B/C runs must share initial weights and sample order.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from mo433.config import effective_config
from mo433.design import (PROBES, TEACHER_ENCODER_ID, calibration_run_id, encoder_id_A, encoders,
                          expected_steps_per_epoch, label_evaluations, training_matrix)
from mo433.ioutil import atomic_write_json, now_iso, read_json_or_none, read_jsonl, sha256_file
from mo433.pipeline.layout import Layout


class IncompleteStudyError(RuntimeError):
    def __init__(self, problems: List[str]):
        self.problems = problems
        head = "\n  - ".join(problems[:40])
        more = "" if len(problems) <= 40 else "\n  ... and %d more" % (len(problems) - 40)
        super().__init__("the study is incomplete or inconsistent:\n  - %s%s" % (head, more))


def _feature_ok(lay: Layout, encoder_id: str, split: str, problems: List[str], check_files: bool = True) -> Optional[Dict[str, Any]]:
    npz = lay.features / ("%s__%s.npz" % (encoder_id, split))
    meta = read_json_or_none(npz.with_suffix(".json"))
    if meta is None or (check_files and not npz.exists()):
        problems.append("features missing: %s/%s" % (encoder_id, split))
        return None
    if check_files and sha256_file(npz) != meta.get("npz_sha256"):
        problems.append("feature file hash mismatch: %s/%s" % (encoder_id, split))
        return None
    return meta


def verify_study(cfg: Dict[str, Any], root: Path, require_real: bool = True, check_files: bool = True) -> Dict[str, Any]:
    lay = Layout(root)
    problems: List[str] = []
    lock = read_json_or_none(lay.lock_file)
    if lock is None:
        raise IncompleteStudyError(["no locked configuration (benchmark stage not run)"])
    eff = effective_config(cfg, lock["decisions"])
    counts = eff["amount_counts"]
    if require_real and (lock.get("synthetic") or cfg["study"].get("synthetic")):
        problems.append("synthetic configuration/lock: final numbers may only come from real runs")
    runs = training_matrix(cfg, counts)
    epochs = int(eff["training"]["epochs"])
    batch = int(eff["training"]["batch_size"])
    completes: Dict[str, Dict[str, Any]] = {}
    for r in runs:
        d = lay.run_dir(r.run_id)
        comp = read_json_or_none(d / "complete.json")
        spec = read_json_or_none(d / "spec.json")
        if comp is None or comp.get("status") != "complete":
            problems.append("training incomplete: %s" % r.run_id)
            continue
        if spec is None or spec.get("spec_hash") != comp.get("spec_hash"):
            problems.append("spec mismatch: %s" % r.run_id)
        if check_files:
            fb = d / "final_backbone.pt"
            if not fb.exists() or sha256_file(fb) != comp.get("backbone_file_sha256"):
                problems.append("final backbone missing or modified: %s" % r.run_id)
        exp_steps = epochs * expected_steps_per_epoch(r.n_images, batch, True)
        if int(comp.get("epochs", -1)) != epochs or int(comp.get("total_steps", -1)) != exp_steps:
            problems.append("budget mismatch in %s: epochs=%s steps=%s (expected %d/%d)" % (
                r.run_id, comp.get("epochs"), comp.get("total_steps"), epochs, exp_steps))
        if int(comp.get("optimizer_steps_applied", -1)) != exp_steps:
            problems.append("applied optimizer updates differ from scheduled budget: %s" % r.run_id)
        if int(comp.get("n_images", -1)) != int(r.n_images) or int(comp.get("physical_batch", -1)) != batch:
            problems.append("data amount or batch mismatch in %s" % r.run_id)
        for key in ("train_seconds", "gpu_hours", "teacher_forward_seconds"):
            if key not in comp:
                problems.append("cost record %s missing in %s" % (key, r.run_id))
        if require_real:
            if comp.get("synthetic"):
                problems.append("synthetic run record: %s" % r.run_id)
            if (comp.get("device") or {}).get("type") != "cuda":
                problems.append("run %s did not run on CUDA" % r.run_id)
        history = read_jsonl(d / "epochs.jsonl")
        if len(history) != epochs or sum(e.get("optimizer_steps_applied", 0) for e in history) != comp.get("optimizer_steps_applied"):
            problems.append("epoch history/update totals inconsistent: %s" % r.run_id)
        completes[r.run_id] = comp
    # Pairing: identical starts, identical sample order, identical optimizer/budget.
    for r in runs:
        if r.method != "B":
            continue
        c_id = r.run_id.replace("_B_", "_C_")
        b, c = completes.get(r.run_id), completes.get(c_id)
        if b is None or c is None:
            continue
        if b["init_state_sha256"] != c["init_state_sha256"]:
            problems.append("B/C start from different weights: %s" % r.pair_key)
        if b["order_sha256"] != c["order_sha256"]:
            problems.append("B/C sample order differs: %s" % r.pair_key)
        for key in ("epochs", "total_steps", "physical_batch", "n_images", "optimizer", "scheduler"):
            if b.get(key) != c.get(key):
                problems.append("B/C %s differs: %s" % (key, r.pair_key))
    cal = read_json_or_none(lay.calibration_file)
    encs = encoders(cfg, counts)
    evals = label_evaluations(cfg)
    for e in encs:
        tr = _feature_ok(lay, e.encoder_id, "train", problems, check_files)
        te = _feature_ok(lay, e.encoder_id, "test", problems, check_files)
        for meta in (tr, te):
            if meta and e.row in ("B", "C") and e.encoder_id in completes:
                weights = meta.get("identity", {}).get("model", {}).get("weights_sha256")
                if (require_real or weights is not None) and weights != completes[e.encoder_id].get("backbone_sha256"):
                    problems.append("features refer to a different backbone: %s" % e.encoder_id)
        diag = read_json_or_none(lay.diagnostics / ("%s.json" % e.encoder_id))
        if diag is None or (tr is not None and diag.get("identity", {}).get("train_key") != tr["key"]):
            problems.append("diagnostics missing or stale: %s" % e.encoder_id)
        elif e.row == "D" and not diag.get("passed"):
            problems.append("teacher diagnostics failed")
        for kind, probes in (("knn", ["knn"]), ("svm", ["linear_svm", "rbf_svm"])):
            rec = read_json_or_none(lay.probes / ("%s__%s.json" % (e.encoder_id, kind)))
            if rec is None:
                problems.append("probe output missing: %s/%s" % (e.encoder_id, kind))
                continue
            ident = rec.get("identity", {})
            if tr is not None and te is not None and (ident.get("train_key") != tr["key"] or ident.get("test_key") != te["key"]):
                problems.append("probe output stale: %s/%s" % (e.encoder_id, kind))
            if kind == "svm" and cal and ident.get("hyper") != cal.get("chosen"):
                problems.append("SVM hyperparameters differ from the single calibration: %s" % e.encoder_id)
            if len(rec.get("rows", [])) != len(evals) * len(probes):
                problems.append("unexpected probe observation count: %s/%s" % (e.encoder_id, kind))
            have = {(float(x["fraction"]), str(x["draw"]), x["probe"]) for x in rec.get("rows", [])}
            for ev in evals:
                for p in probes:
                    if (float(ev["fraction"]), str(ev["draw"]), p) not in have:
                        problems.append("probe row missing: %s %s f=%s d=%s" % (e.encoder_id, p, ev["fraction"], ev["draw"]))
        clu = read_json_or_none(lay.clustering / ("%s.json" % e.encoder_id))
        if clu is None:
            problems.append("k-means scores missing: %s" % e.encoder_id)
        elif require_real and tr and te and (clu.get("identity", {}).get("train_key") != tr["key"] or
                                             clu.get("identity", {}).get("test_key") != te["key"]):
            problems.append("k-means refers to stale features: %s" % e.encoder_id)
    cal = read_json_or_none(lay.calibration_file)
    if cal is None:
        problems.append("SVM calibration missing")
    elif cal.get("encoder_id") != calibration_run_id(cfg):
        problems.append("SVM calibration used the wrong encoder")
    seed = int(cfg["evaluation"]["display_seed"])
    setting = cfg["report"]["main_setting"]
    for size in cfg["student"]["size_order"]:
        for eid in (encoder_id_A(size, seed), "%s_%s_B_s%d" % (setting, size, seed), "%s_%s_C_s%d" % (setting, size, seed),
                    TEACHER_ENCODER_ID):
            if not (lay.tsne / ("%s.npz" % eid)).exists():
                problems.append("t-SNE embedding missing: %s" % eid)
    eff_rec = read_json_or_none(lay.efficiency_file)
    if eff_rec is None:
        problems.append("efficiency record missing")
    else:
        for name in list(cfg["student"]["size_order"]) + ["teacher"]:
            m = eff_rec.get("models", {}).get(name)
            if m is None or "latency" not in m or "macs" not in m:
                problems.append("efficiency entry incomplete: %s" % name)
    if read_json_or_none(lay.benchmark / "benchmark.json") is None:
        problems.append("benchmark record missing")
    if problems:
        raise IncompleteStudyError(problems)
    summary = {"verified": now_iso(), "n_runs": len(runs), "n_encoders": len(encs), "n_label_evaluations": len(evals),
               "probes": list(PROBES), "decisions": lock["decisions"], "require_real": require_real}
    return summary


def write_manifest(cfg: Dict[str, Any], root: Path) -> Dict[str, Any]:
    """Status overview for humans (never raises)."""
    lay = Layout(root)
    lock = read_json_or_none(lay.lock_file)
    eff = effective_config(cfg, lock["decisions"] if lock else None)
    runs = []
    for r in training_matrix(cfg, eff["amount_counts"]):
        d = lay.run_dir(r.run_id)
        comp = read_json_or_none(d / "complete.json")
        ckpt = d / "checkpoint_last.pt"
        status = "complete" if comp and comp.get("status") == "complete" else ("in_progress" if ckpt.exists() else "pending")
        runs.append({"run_id": r.run_id, "order": r.order, "status": status,
                     "gpu_hours": comp.get("gpu_hours") if comp else None})
    man = {"updated": now_iso(), "locked": lock is not None, "decisions": eff["decisions"], "runs": runs,
           "n_complete": sum(1 for r in runs if r["status"] == "complete"), "n_total": len(runs)}
    try:
        verify_study(cfg, root, require_real=not cfg["study"].get("synthetic", False))
        man["study_complete"] = True
    except IncompleteStudyError as exc:
        man["study_complete"] = False
        man["problems"] = exc.problems[:200]
    lay.root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(lay.manifest_file, man)
    return man
