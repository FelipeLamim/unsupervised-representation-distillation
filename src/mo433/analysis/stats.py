"""Aggregation and paired statistics (pure Python, unit-tested on any machine).

Conventions
-----------
* A seed-level score is the mean over labeled draws (three draws at 1/10/50%,
  one evaluation at 100%; the 100% draw is never triplicated).
* Between-seed spread: sample SD (ddof=1) of seed-level scores.
* Within-seed draw variability is reported separately (pooled SD over draws).
* Paired C-B: per matching seed and draw, averaged over draws within a seed,
  then mean and SD across seeds.
* D has no training-seed variance: only its draw SD is reported.
* Descriptive rule (not a significance test): a gap is favorable only if |mean gap| > max(SD_B, SD_C,
  SD_gap) and every seed-level gap has the same sign; otherwise inconclusive.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

TIDY_FIELDS = ["data_setting", "row", "size", "seed", "fraction", "draw", "probe", "accuracy", "encoder_id",
               "shared_across_settings", "train_feature_key", "test_feature_key", "n_labeled", "k", "converged"]


def mean(xs: Sequence[float]) -> float:
    xs = list(xs)
    if not xs:
        raise ValueError("mean of empty sequence")
    return math.fsum(xs) / len(xs)


def sd(xs: Sequence[float], ddof: int = 1) -> Optional[float]:
    xs = list(xs)
    if len(xs) - ddof <= 0:
        return None
    m = mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def pooled_sd(groups: Iterable[Sequence[float]]) -> Optional[float]:
    """sqrt of the mean within-group variance (ddof=1), over groups with >= 2 values."""
    variances = []
    for g in groups:
        s = sd(g, 1)
        if s is not None:
            variances.append(s * s)
    if not variances:
        return None
    return math.sqrt(mean(variances))


def _f(v: Any) -> float:
    return float(v)


def _seed_key(v: Any) -> Optional[int]:
    if v is None or v == "":
        return None
    return int(v)


# ------------------------------------------------------------------------ tidy rows
def normalize_rows(rows: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        r = dict(r)
        r["fraction"] = _f(r["fraction"])
        r["accuracy"] = _f(r["accuracy"])
        r["seed"] = _seed_key(r.get("seed"))
        r["draw"] = str(r["draw"])
        out.append(r)
    return out


def seed_level(rows: Iterable[Dict[str, Any]]) -> Dict[Tuple, Dict[str, Any]]:
    """(setting, row, size, seed, fraction, probe) -> mean over draws (+ draw values)."""
    groups: Dict[Tuple, Dict[str, float]] = defaultdict(dict)
    for r in normalize_rows(rows):
        key = (r["data_setting"], r["row"], r["size"], r["seed"], r["fraction"], r["probe"])
        if r["draw"] in groups[key]:
            raise ValueError("duplicate observation for %s draw %s" % (key, r["draw"]))
        groups[key][r["draw"]] = r["accuracy"]
    out = {}
    for key, draws in groups.items():
        vals = [draws[d] for d in sorted(draws)]
        out[key] = {"mean": mean(vals), "n_draws": len(vals), "draws": dict(draws), "draw_sd": sd(vals, 1)}
    return out


def _settings_for(row: str, setting: str) -> str:
    return "shared" if row in ("A", "D") else setting


def row_summary(sl: Dict[Tuple, Dict[str, Any]], setting: str, row: str, size: str, fraction: float,
                probe: str) -> Optional[Dict[str, Any]]:
    st = _settings_for(row, setting)
    items = {k[3]: v for k, v in sl.items() if k[0] == st and k[1] == row and k[2] == size and k[4] == fraction
             and k[5] == probe}
    if not items:
        return None
    seeds = sorted(items, key=lambda s: (-1 if s is None else s))
    scores = [items[s]["mean"] for s in seeds]
    return {
        "setting": st, "row": row, "size": size, "fraction": fraction, "probe": probe,
        "n_seeds": len([s for s in seeds if s is not None]),
        "mean": mean(scores), "sd_seed": sd(scores, 1) if row != "D" else None,
        "seed_scores": {str(s): items[s]["mean"] for s in seeds},
        "within_seed_draw_sd": pooled_sd([list(items[s]["draws"].values()) for s in seeds]),
        "n_draws": items[seeds[0]]["n_draws"],
    }


def verdict(mean_gap: float, seed_gaps: Sequence[float], spread: Optional[float]) -> str:
    """'C', 'B' or 'inconclusive' under the configured rule."""
    if spread is None or len(seed_gaps) < 2:
        return "inconclusive"
    same_sign = all(g > 0 for g in seed_gaps) or all(g < 0 for g in seed_gaps)
    if abs(mean_gap) > spread and same_sign:
        return "C" if mean_gap > 0 else "B"
    return "inconclusive"


def paired_gap(rows: Iterable[Dict[str, Any]], setting: str, size: str, fraction: float, probe: str) -> Optional[Dict[str, Any]]:
    rows = normalize_rows(rows)
    sel = [r for r in rows if r["data_setting"] == setting and r["size"] == size and r["fraction"] == fraction
           and r["probe"] == probe and r["row"] in ("B", "C")]
    if not sel:
        return None
    by: Dict[Tuple[int, str], Dict[str, float]] = defaultdict(dict)
    for r in sel:
        by[(r["seed"], r["draw"])][r["row"]] = r["accuracy"]
    missing = [k for k, v in by.items() if set(v) != {"B", "C"}]
    if missing:
        raise ValueError("unpaired B/C observations: %s" % missing)
    per_seed: Dict[int, List[float]] = defaultdict(list)
    for (seed, _draw), v in by.items():
        per_seed[seed].append(v["C"] - v["B"])
    seeds = sorted(per_seed)
    seed_gaps = [mean(per_seed[s]) for s in seeds]
    sl = seed_level(sel)
    b = row_summary(sl, setting, "B", size, fraction, probe)
    c = row_summary(sl, setting, "C", size, fraction, probe)
    gap_sd = sd(seed_gaps, 1)
    spreads = [x for x in (b["sd_seed"], c["sd_seed"], gap_sd) if x is not None]
    spread = max(spreads) if spreads else None
    mg = mean(seed_gaps)
    return {
        "setting": setting, "size": size, "fraction": fraction, "probe": probe, "n_seeds": len(seeds),
        "mean_gap": mg, "sd_gap": gap_sd, "seed_gaps": {str(s): g for s, g in zip(seeds, seed_gaps)},
        "within_seed_draw_sd_gap": pooled_sd([per_seed[s] for s in seeds]),
        "mean_B": b["mean"], "sd_B": b["sd_seed"], "mean_C": c["mean"], "sd_C": c["sd_seed"],
        "spread": spread, "verdict": verdict(mg, seed_gaps, spread),
    }


def spearman(xs: Sequence[float], ys: Sequence[float]) -> Optional[float]:
    if len(xs) != len(ys) or len(xs) < 3:
        return None

    def ranks(v: Sequence[float]) -> List[float]:
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = math.fsum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(math.fsum((a - mx) ** 2 for a in rx) * math.fsum((b - my) ** 2 for b in ry))
    return None if den == 0 else num / den
