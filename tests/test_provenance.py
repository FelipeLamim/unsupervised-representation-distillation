"""The scientific code in this repository is the code that produced the published records.

``artifacts/provenance/revision.json`` stores the SHA-256 of every source file at the
time of the corrective B reruns. Data loading, models, training, evaluation, the
experimental design and the statistics must be byte-identical to those hashes.
Entry points, documentation helpers and path settings may change without affecting
the records (their identities exclude paths), so they are not checked here.
"""
from __future__ import annotations

import hashlib
import json
import unittest

from tests._util import ROOT

SCIENTIFIC_PREFIXES = ("src/mo433/data/", "src/mo433/models/", "src/mo433/train/", "src/mo433/eval/",
                       "src/mo433/pipeline/", "src/mo433/bench/")
SCIENTIFIC_FILES = {"src/mo433/design.py", "src/mo433/seeding.py", "src/mo433/config.py", "src/mo433/arch_math.py",
                    "src/mo433/analysis/stats.py", "src/mo433/analysis/figures.py", "src/mo433/publication.py",
                    "src/mo433/assets.py", "src/mo433/smoke.py", "src/mo433/ioutil.py", "src/mo433/paths.py",
                    "configs/assets.json"}


class CodeProvenanceTests(unittest.TestCase):
    def test_scientific_sources_match_recorded_hashes(self):
        recorded = json.loads((ROOT / "artifacts/provenance/revision.json").read_text(encoding="utf-8"))["source_sha256"]
        checked = [k for k in recorded if k.startswith(SCIENTIFIC_PREFIXES) or k in SCIENTIFIC_FILES]
        self.assertGreater(len(checked), 30)
        for name in checked:
            with self.subTest(file=name):
                data = (ROOT / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), recorded[name])

    def test_scientific_sections_of_the_study_config_are_unchanged(self):
        """Only report-only path keys were replaced; the identity used by run specs excludes paths."""
        from mo433.config import load_config, scientific_subset, effective_config

        cfg = load_config("configs/study.json")
        lock = json.loads((ROOT / "artifacts/locked_config.json").read_text(encoding="utf-8"))
        spec = json.loads((ROOT / "artifacts/runs/full_small_B_s17/spec.json").read_text(encoding="utf-8"))
        self.assertEqual(scientific_subset(effective_config(cfg, lock["decisions"])), spec["science"])


if __name__ == "__main__":
    unittest.main()
