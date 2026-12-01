"""Runtime context shared by pipeline stages (lazy access to data, teacher, device)."""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mo433.config import effective_config
from mo433.ioutil import read_json_or_none
from mo433.paths import resolve_inside
from mo433.pipeline.layout import Layout

LOG = logging.getLogger("mo433")


class DeviceError(RuntimeError):
    pass


class Context:
    def __init__(self, cfg: Dict[str, Any], allow_cpu: bool = False, require_lock: bool = False,
                 device_override: Optional[str] = None):
        self.cfg = cfg
        self.device_override = device_override  # unit tests pin "cpu" for exact reproducibility
        self.out = resolve_inside(cfg["paths"]["output_root"])
        self.layout = Layout(self.out)
        lock = read_json_or_none(self.layout.lock_file)
        if require_lock and lock is None:
            raise RuntimeError("no locked configuration at %s; run the benchmark stage first" % self.layout.lock_file)
        self.lock = lock
        self.eff = effective_config(cfg, lock["decisions"] if lock else None)
        self.allow_cpu = bool(allow_cpu)
        self.synthetic = bool(cfg["study"].get("synthetic", False))
        self.stl10_dir = resolve_inside(cfg["paths"]["stl10_dir"])
        self.teacher_path = resolve_inside(cfg["paths"]["teacher_weights"])
        self._device = None
        self._images: Dict[str, Any] = {}
        self._labels: Dict[str, Any] = {}
        self._splits = None
        self._teacher: Optional[Tuple[Any, Dict[str, Any]]] = None

    # ------------------------------------------------------------------ device
    @property
    def device(self):
        if self._device is None:
            import torch

            if self.device_override == "cpu" and self.allow_cpu:
                self._device = torch.device("cpu")
            elif torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif self.allow_cpu:
                LOG.warning("CUDA is not available: running on CPU because --allow-cpu was given")
                self._device = torch.device("cpu")
            else:
                raise DeviceError("CUDA is not available. Training on CPU is refused; check the NVIDIA WSL driver "
                                  "(scripts/preflight.sh) or pass --allow-cpu for tiny synthetic tests only")
            configure_determinism(bool(self.cfg["training"].get("deterministic", True)))
        return self._device

    def device_info(self) -> Dict[str, Any]:
        import torch

        dev = self.device
        info: Dict[str, Any] = {"type": dev.type, "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                                "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
        if dev.type == "cuda":
            props = torch.cuda.get_device_properties(dev)
            info.update({"name": props.name, "total_memory_bytes": int(props.total_memory),
                         "capability": "%d.%d" % (props.major, props.minor),
                         "multiprocessors": int(props.multi_processor_count)})
        else:
            info["name"] = "cpu"
        return info

    # -------------------------------------------------------------------- data
    def counts(self) -> Dict[str, int]:
        return {k: int(v) for k, v in self.cfg["data"]["expected_counts"].items()}

    def images(self, split: str):
        if split not in self._images:
            from mo433.data.stl10 import STL10Images, split_paths

            xp, _ = split_paths(self.stl10_dir, split)
            self._images[split] = STL10Images(xp, self.counts()[split])
        return self._images[split]

    def labels(self, split: str):
        if split not in self._labels:
            from mo433.data.stl10 import read_labels, split_paths

            _, yp = split_paths(self.stl10_dir, split)
            if yp is None:
                raise ValueError("the unlabeled split has no labels")
            self._labels[split] = read_labels(yp, self.counts()[split])
        return self._labels[split]

    @property
    def splits(self):
        if self._splits is None:
            from mo433.data.splits import Splits

            self._splits = Splits(self.layout.splits)
        return self._splits

    def data_identity(self) -> Dict[str, Any]:
        rec = read_json_or_none(self.layout.data_checks / "stl10_verification.json")
        if rec is None or not rec.get("ok"):
            raise RuntimeError("STL-10 has not been verified; run the prepare-data stage")
        return {"files": {k: v.get("sha256") for k, v in sorted(rec["files"].items())}, "synthetic": self.synthetic}

    # ----------------------------------------------------------------- teacher
    def teacher(self):
        if self._teacher is None:
            from mo433.models.vit import load_teacher

            model, info = load_teacher(self.teacher_path, self.cfg["teacher"])
            recorded = read_json_or_none(self.layout.teacher_dir / "teacher_identity.json")
            if recorded is not None and recorded.get("file_sha256") != info["file_sha256"]:
                raise RuntimeError("teacher file changed since it was first verified (%s != %s); refusing to mix"
                                   % (info["file_sha256"], recorded.get("file_sha256")))
            model = model.to(self.device)
            self._teacher = (model, info)
        return self._teacher

    # ------------------------------------------------------------ init states
    def init_state_path(self, size: str, seed: int) -> Path:
        return self.layout.init_states / ("%s_seed%d.pt" % (size, int(seed)))

    def init_state_record(self, size: str, seed: int) -> Dict[str, Any]:
        rec = read_json_or_none(self.layout.init_states / "registry.json") or {}
        key = "%s_seed%d" % (size, int(seed))
        if key not in rec:
            raise RuntimeError("initial state %s missing; run the init-states stage" % key)
        return rec[key]


def configure_determinism(deterministic: bool) -> None:
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
