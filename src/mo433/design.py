"""The configured experimental matrix (pure Python, no third-party imports)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

ROWS = ("A", "B", "C", "D")
METHODS = ("B", "C")
PROBES = ("knn", "linear_svm", "rbf_svm")
SHARED = "shared"  # data_setting label of A and D, which never see the unlabeled pool


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    amount: str  # "half" or "full"
    n_images: int
    size: str  # "small" or "large"
    method: str  # "B" or "C"
    seed: int
    order: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def pair_key(self) -> str:
        return "%s_%s_s%d" % (self.amount, self.size, self.seed)


@dataclass(frozen=True)
class EncoderSpec:
    encoder_id: str
    row: str
    size: str  # "small", "large" or "teacher"
    seed: Optional[int]
    data_setting: str  # "half", "full" or SHARED
    run_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_id(amount: str, size: str, method: str, seed: int) -> str:
    return "%s_%s_%s_s%d" % (amount, size, method, int(seed))


def encoder_id_A(size: str, seed: int) -> str:
    return "A_%s_s%d" % (size, int(seed))


TEACHER_ENCODER_ID = "D_teacher"


def calibration_key(cfg: Dict[str, Any]) -> Dict[str, Any]:
    enc = cfg["evaluation"]["svm_calibration"]["encoder"]
    return {"amount": enc["data_setting"], "size": enc["size"], "method": enc["row"], "seed": int(enc["seed"])}


def calibration_run_id(cfg: Dict[str, Any]) -> str:
    k = calibration_key(cfg)
    return run_id(k["amount"], k["size"], k["method"], k["seed"])


def training_matrix(cfg: Dict[str, Any], amount_counts: Dict[str, int]) -> List[RunSpec]:
    """All B/C trainings in execution order.

    Half-data first; within an amount, small seeds then large seeds, B before C.
    In the full condition the SVM-calibration run is moved to the front so the
    single calibration can happen as early as possible.
    """
    cal = calibration_run_id(cfg)
    runs: List[RunSpec] = []
    order = 0
    for amount in cfg["amounts"]["order"]:
        block: List[RunSpec] = []
        for size in cfg["student"]["size_order"]:
            for seed in cfg["seeds"][size]:
                for method in METHODS:
                    block.append(RunSpec(run_id(amount, size, method, seed), amount, int(amount_counts[amount]),
                                         size, method, int(seed), -1))
        block.sort(key=lambda r: 0 if r.run_id == cal else 1)  # stable: keeps the rest in place
        for r in block:
            runs.append(RunSpec(r.run_id, r.amount, r.n_images, r.size, r.method, r.seed, order))
            order += 1
    return runs


def encoders(cfg: Dict[str, Any], amount_counts: Dict[str, int]) -> List[EncoderSpec]:
    """Every encoder that is evaluated: A per size/seed, D once, B/C per run."""
    out: List[EncoderSpec] = []
    for size in cfg["student"]["size_order"]:
        for seed in cfg["seeds"][size]:
            out.append(EncoderSpec(encoder_id_A(size, seed), "A", size, int(seed), SHARED))
    out.append(EncoderSpec(TEACHER_ENCODER_ID, "D", "teacher", None, SHARED))
    for r in training_matrix(cfg, amount_counts):
        out.append(EncoderSpec(r.run_id, r.method, r.size, r.seed, r.amount, r.run_id))
    return out


def expected_steps_per_epoch(n_images: int, batch_size: int, drop_last: bool = True) -> int:
    if batch_size <= 0:
        raise ValueError("batch size must be positive")
    if drop_last:
        return n_images // batch_size
    return -(-n_images // batch_size)


def tail_batch_size(n_images: int, batch_size: int) -> int:
    return n_images % batch_size


def check_no_singleton_batches(n_images: int, batch_size: int, drop_last: bool) -> None:
    if n_images < batch_size:
        raise ValueError("fewer images (%d) than one batch (%d)" % (n_images, batch_size))
    if not drop_last and tail_batch_size(n_images, batch_size) == 1:
        raise ValueError("a singleton tail batch would break BatchNorm")


def label_evaluations(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """(fraction, draw) pairs that are actually evaluated. 100% is evaluated once."""
    out = []
    for frac in cfg["data"]["label_fractions"]:
        frac = float(frac)
        if frac >= 1.0:
            out.append({"fraction": 1.0, "draw": "all"})
        else:
            for draw in cfg["data"]["label_draw_seeds"]:
                out.append({"fraction": frac, "draw": int(draw)})
    return out


def describe_matrix(cfg: Dict[str, Any], amount_counts: Dict[str, int]) -> str:
    runs = training_matrix(cfg, amount_counts)
    lines = ["Training matrix (%d runs, execution order):" % len(runs)]
    for r in runs:
        lines.append("  %2d  %-22s amount=%-4s n_images=%-6d size=%-5s method=%s seed=%d"
                     % (r.order, r.run_id, r.amount, r.n_images, r.size, r.method, r.seed))
    encs = encoders(cfg, amount_counts)
    lines.append("Encoders evaluated: %d (A=%d, D=1, B/C=%d)" % (
        len(encs), sum(1 for e in encs if e.row == "A"), len(runs)))
    lines.append("Calibration run: %s" % calibration_run_id(cfg))
    lines.append("Label evaluations per encoder and probe: %d" % len(label_evaluations(cfg)))
    return "\n".join(lines)
