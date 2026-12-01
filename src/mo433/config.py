"""Configuration loading, validation and the locked effective configuration."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional

from mo433.ioutil import hash_obj, read_json
from mo433.paths import project_root, resolve_inside

DEFAULT_CONFIG = "configs/study.json"

# Fields the benchmark may change, in the configured reduction order.
LOCKABLE_FIELDS = ("main_unlabeled_count", "epochs", "student_input_size", "batch_size", "num_workers")


class ConfigError(ValueError):
    pass


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load a JSON config. ``"extends": "<relative path>"`` merges onto a base."""
    cfg_path = resolve_inside(path or DEFAULT_CONFIG, must_exist=True)
    raw = read_json(cfg_path)
    parent = raw.pop("extends", None)
    if parent:
        base = load_config(parent)
        raw = deep_merge(base, raw)
    raw.setdefault("_source", [])
    try:
        src = str(cfg_path.relative_to(project_root()).as_posix())
    except ValueError:
        src = str(cfg_path)
    raw["_source"] = list(raw["_source"]) + [src]
    validate_config(raw)
    return raw


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def validate_config(cfg: Dict[str, Any]) -> None:
    """Check the configured scientific invariants. Raise ConfigError on violation."""
    for key in ("paths", "data", "teacher", "student", "seeds", "amounts", "training", "evaluation", "benchmark", "report"):
        _require(key in cfg, "missing config section: %s" % key)
    d, s, t, e = cfg["data"], cfg["student"], cfg["training"], cfg["evaluation"]
    sizes = s["sizes"]
    _require(list(s["size_order"]) == ["small", "large"], "size_order must be [small, large]")
    _require(set(sizes) == {"small", "large"}, "student sizes must be small and large")
    small, large = sizes["small"], sizes["large"]
    _require(len(small) == 4 and len(large) == 4, "four stages per student")
    _require([2 * w for w in small] == list(large), "large widths must be exactly 2x small widths (single scaling rule)")
    _require(list(s["blocks_per_stage"]) == [2, 2, 2, 2], "two basic blocks per stage")
    seeds = cfg["seeds"]
    _require(len(seeds["small"]) >= 3, "at least three seeds for the small student")
    _require(len(seeds["large"]) >= 2, "at least two seeds for the large student")
    _require(set(seeds["large"]).issubset(set(seeds["small"])), "large seeds must be a subset of small seeds")
    _require(list(cfg["amounts"]["order"]) == ["half", "full"], "half-data condition runs first")
    _require(0.0 < float(d["half_fraction"]) < 1.0, "half_fraction in (0,1)")
    fr = [float(x) for x in d["label_fractions"]]
    _require(fr == sorted(fr) and fr[-1] == 1.0, "label fractions ascending and ending at 1.0")
    _require(len(d["label_draw_seeds"]) >= 3, "at least three labeled draws")
    ladder = list(d["unlabeled_count_ladder"])
    _require(ladder[0] == d["main_unlabeled_count"], "unlabeled ladder starts at the main count")
    _require(ladder == sorted(ladder, reverse=True), "unlabeled ladder decreasing")
    _require(list(t["epoch_ladder"])[0] == t["epochs"], "epoch ladder starts at configured epochs")
    _require(list(s["input_size_ladder"])[0] == s["input"]["size"], "resolution ladder starts at the configured size")
    vic = t["vicreg"]
    _require((vic["invariance"], vic["variance"], vic["covariance"]) == (25.0, 25.0, 1.0), "VICReg weights must be 25/25/1")
    _require(t["optimizer"]["name"] == "AdamW", "AdamW optimizer")
    _require(t["drop_last"] is True, "drop_last avoids ragged and singleton BatchNorm batches")
    _require(int(t["target_batch_size"]) in [int(b) for b in t["batch_candidates"]], "target batch must be a candidate")
    _require(int(t["distill"]["projector_output_dim"]) == int(cfg["teacher"]["arch"]["embed_dim"]), "C projector outputs teacher dim")
    _require(list(e["probes"]) == ["knn", "linear_svm", "rbf_svm"], "probe set is fixed")
    cal = e["svm_calibration"]
    _require(cal["encoder"]["row"] == "B" and cal["encoder"]["data_setting"] == "full", "calibrate on a full-data B checkpoint")
    _require(float(cal["label_fraction"]) == 1.0, "calibrate at 100% labels")
    _require(int(cal["encoder"]["seed"]) in seeds[cal["encoder"]["size"]], "calibration seed must be a study seed")
    _require(cfg["teacher"]["input"]["size"] == cfg["teacher"]["arch"]["img_size"], "teacher input = architecture size")
    _require(int(e["display_seed"]) in seeds["large"], "display seed must exist for both sizes")


def default_decisions(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "main_unlabeled_count": int(cfg["data"]["main_unlabeled_count"]),
        "epochs": int(cfg["training"]["epochs"]),
        "student_input_size": int(cfg["student"]["input"]["size"]),
        "batch_size": int(cfg["training"]["target_batch_size"]),
        "num_workers": int(cfg["training"]["num_workers"]),
    }


def amount_counts(cfg: Dict[str, Any], main_count: int) -> Dict[str, int]:
    half = int(round(main_count * float(cfg["data"]["half_fraction"])))
    return {"half": half, "full": int(main_count)}


def effective_config(cfg: Dict[str, Any], decisions: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Config with locked decisions applied (or the defaults before locking)."""
    dec = default_decisions(cfg)
    if decisions:
        unknown = set(decisions) - set(LOCKABLE_FIELDS)
        if unknown:
            raise ConfigError("unknown locked fields: %s" % sorted(unknown))
        dec.update({k: int(v) for k, v in decisions.items()})
    eff = copy.deepcopy(cfg)
    eff.pop("_source", None)
    eff["decisions"] = dec
    eff["data"]["main_unlabeled_count"] = dec["main_unlabeled_count"]
    eff["training"]["epochs"] = dec["epochs"]
    eff["student"]["input"]["size"] = dec["student_input_size"]
    eff["training"]["batch_size"] = dec["batch_size"]
    eff["training"]["num_workers"] = dec["num_workers"]
    eff["amount_counts"] = amount_counts(cfg, dec["main_unlabeled_count"])
    return eff


def config_hash(cfg: Dict[str, Any]) -> str:
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hash_obj(clean)


def scientific_subset(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Fields whose change invalidates trained runs (paths and worker counts excluded)."""
    keep = {}
    for key in ("data", "teacher", "student", "seeds", "amounts", "training", "decisions", "amount_counts", "study"):
        if key in cfg:
            keep[key] = copy.deepcopy(cfg[key])
    if "training" in keep:
        for volatile in ("num_workers", "prefetch_factor", "pin_memory"):
            keep["training"].pop(volatile, None)
    if "decisions" in keep:
        keep["decisions"].pop("num_workers", None)
    return keep


def output_root(cfg: Dict[str, Any]) -> Path:
    return resolve_inside(cfg["paths"]["output_root"])


def list_seeds(cfg: Dict[str, Any], size: str) -> List[int]:
    return [int(x) for x in cfg["seeds"][size]]
