"""Budget planning from benchmark timings (pure Python, unit-tested on any machine).

Preregistered reduction order when the projection exceeds the target:
unlabeled count (10k -> 8k -> 6k, half nested), then epochs (20 -> 15 -> 10),
then student resolution (96 -> 80 -> 64; the teacher stays at 224). Seeds,
probes and cells are never dropped. If even the minimum design exceeds the
target, the minimum complete design is kept and the estimate is reported.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional


def ladder(counts: List[int], epochs: List[int], resolutions: List[int]) -> List[Dict[str, int]]:
    out = []
    for c in counts:
        out.append({"main_unlabeled_count": int(c), "epochs": int(epochs[0]), "student_input_size": int(resolutions[0])})
    for e in epochs[1:]:
        out.append({"main_unlabeled_count": int(counts[-1]), "epochs": int(e), "student_input_size": int(resolutions[0])})
    for r in resolutions[1:]:
        out.append({"main_unlabeled_count": int(counts[-1]), "epochs": int(epochs[-1]), "student_input_size": int(r)})
    return out


def projected_hours(candidate: Dict[str, int], step_seconds: Dict[str, float], runs: List[Dict[str, Any]],
                    batch_size: int, half_fraction: float, eval_hours: float) -> Dict[str, Any]:
    """Training hours = sum over runs of epochs x floor(n/batch) x seconds/step(method, size)."""
    main = int(candidate["main_unlabeled_count"])
    counts = {"full": main, "half": int(round(main * half_fraction))}
    per_run = []
    total = 0.0
    for r in runs:
        steps = int(candidate["epochs"]) * (counts[r["amount"]] // int(batch_size))
        sec = steps * float(step_seconds["%s_%s" % (r["method"], r["size"])])
        per_run.append({"run_id": r["run_id"], "steps": steps, "hours": sec / 3600.0})
        total += sec
    return {"training_hours": total / 3600.0, "evaluation_hours": float(eval_hours),
            "total_hours": total / 3600.0 + float(eval_hours), "per_run": per_run, "counts": counts}


def choose(candidates: List[Dict[str, int]], estimate: Callable[[Dict[str, int]], Dict[str, Any]],
           target_hours: float) -> Dict[str, Any]:
    evaluated = []
    chosen: Optional[Dict[str, Any]] = None
    for cand in candidates:
        est = estimate(cand)
        row = {"candidate": dict(cand), "total_hours": est["total_hours"], "training_hours": est["training_hours"],
               "evaluation_hours": est["evaluation_hours"], "fits": est["total_hours"] <= target_hours}
        evaluated.append(row)
        if row["fits"]:
            chosen = row
            break
    if chosen is None:
        chosen = dict(evaluated[-1])
        chosen["note"] = ("even the minimum complete design exceeds the %.1f GPU-hour target; it is retained and "
                          "the estimate is reported" % target_hours)
    return {"chosen": chosen, "evaluated": evaluated, "target_hours": float(target_hours)}


def largest_common_batch(trials: Dict[int, Dict[str, Dict[str, Any]]], safety_fraction: float, total_bytes: int) -> Optional[int]:
    """Largest candidate batch for which every case ran without OOM and under the memory margin."""
    ok = []
    for batch, cases in trials.items():
        if cases and all(c.get("ok") and c.get("peak_bytes", 0) <= safety_fraction * total_bytes for c in cases.values()):
            ok.append(int(batch))
    return max(ok) if ok else None
