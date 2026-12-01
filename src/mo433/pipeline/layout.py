"""Output directory layout (pure Python). Everything lives under one output root."""
from __future__ import annotations

from pathlib import Path


class Layout:
    def __init__(self, root: Path):
        self.root = Path(root)

    # inputs prepared once
    @property
    def splits(self) -> Path:
        return self.root / "splits"

    @property
    def data_checks(self) -> Path:
        return self.root / "data_checks"

    @property
    def init_states(self) -> Path:
        return self.root / "init_states"

    @property
    def teacher_dir(self) -> Path:
        return self.root / "teacher"

    # planning
    @property
    def benchmark(self) -> Path:
        return self.root / "benchmark"

    @property
    def lock_file(self) -> Path:
        return self.root / "locked_config.json"

    # training
    @property
    def runs(self) -> Path:
        return self.root / "runs"

    def run_dir(self, run_id: str) -> Path:
        return self.runs / run_id

    # evaluation
    @property
    def features(self) -> Path:
        return self.root / "features"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def probes(self) -> Path:
        return self.results / "probes"

    @property
    def diagnostics(self) -> Path:
        return self.results / "diagnostics"

    @property
    def clustering(self) -> Path:
        return self.results / "clustering"

    @property
    def tsne(self) -> Path:
        return self.results / "tsne"

    @property
    def calibration_file(self) -> Path:
        return self.results / "svm_hyperparameters.json"

    @property
    def efficiency_file(self) -> Path:
        return self.results / "efficiency.json"

    @property
    def tables(self) -> Path:
        return self.results / "tables"

    @property
    def summary_file(self) -> Path:
        return self.results / "summary.json"

    @property
    def stages(self) -> Path:
        return self.root / "stages"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def provenance(self) -> Path:
        return self.root / "provenance"

    @property
    def manifest_file(self) -> Path:
        return self.root / "manifest.json"
