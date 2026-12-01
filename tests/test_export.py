"""CSV export of all result tables, from synthetic trees and from the published records (pure Python)."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import unittest
from collections import defaultdict
from pathlib import Path

from tests._util import ROOT, load_cfg, rel, scratch
from tests.synthetic_records import write_synthetic_outputs

from mo433.analysis.export import TABLES, export_tables
from mo433.analysis.summary import write_analysis
from mo433.pipeline.manifest import verify_study
from mo433.publication import verify_export

ARTIFACTS = ROOT / "artifacts"


def read_rows(path: Path):
    with open(str(path), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(p.relative_to(root).as_posix().encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def sample_sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


class SyntheticExportTests(unittest.TestCase):
    def test_every_table_is_written_for_every_outcome_type(self):
        cfg = load_cfg()
        expected_verdict = {"c_wins": "C", "b_wins": "B", "mixed": None, "inconclusive": None}
        for scenario, verdict in expected_verdict.items():
            with self.subTest(scenario=scenario):
                d = scratch("export_" + scenario)
                write_synthetic_outputs(cfg, d / "outputs", scenario)
                verify_study(cfg, d / "outputs", require_real=False)
                summary = write_analysis(cfg, d / "outputs", out_dir=d / "reproduced")
                written = export_tables(summary, d / "reproduced" / "tables")
                self.assertEqual(set(written), set(TABLES))
                for name in TABLES:
                    self.assertTrue((d / "reproduced" / "tables" / name).stat().st_size > 0, name)
                for name in ("metrics_tidy.csv", "paired_gaps.csv", "clustering.csv"):
                    self.assertTrue((d / "reproduced" / "tables" / name).exists(), name)
                self.assertFalse((d / "outputs" / "results" / "summary.json").exists())  # records are only read
                acc = read_rows(d / "reproduced" / "tables" / "accuracy_summary.csv")
                self.assertEqual(len(acc), 2 * 7 * 3 * 4)  # settings x (A,B,C per size + D) x probes x fractions
                paired = read_rows(d / "reproduced" / "tables" / "paired_differences.csv")
                self.assertEqual(len(paired), 2 * 2 * 3 * 4)
                if verdict:
                    self.assertTrue(all(r["verdict_descriptive"] == verdict for r in paired))
                keys = {r["key"] for r in read_rows(d / "reproduced" / "tables" / "derived_numbers.csv")}
                for k in ("teacher_over_small_params", "teacher_over_large_latency_fp32", "loss_drop_last3_epochs_B",
                          "paired_cells_verdict_C", "size_gap_difference_linear_svm_10"):
                    self.assertIn(k, keys)


class PublishedRecordsTests(unittest.TestCase):
    """The compact records in artifacts/ verify and reproduce the published headline numbers."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = load_cfg("configs/compact.json")
        cls.before = tree_digest(ARTIFACTS)
        cls.out = scratch("published_records")
        cls.integrity = verify_export(ARTIFACTS)
        cls.verified = verify_study(cls.cfg, ARTIFACTS, require_real=True, check_files=False)
        cls.summary = write_analysis(cls.cfg, ARTIFACTS, out_dir=cls.out)
        export_tables(cls.summary, cls.out / "tables")

    def test_records_are_complete_and_untouched(self):
        self.assertEqual(self.integrity["verified_export_files"], 264)
        self.assertEqual((self.verified["n_runs"], self.verified["n_encoders"]), (20, 26))
        self.assertEqual(tree_digest(ARTIFACTS), self.before)

    def _independent_gap(self, setting: str, size: str, fraction: float):
        """C-B recomputed from raw probe records: pair by seed and draw, average draws, then mean/SD over seeds."""
        seeds = self.cfg["seeds"][size]
        per_seed = []
        for seed in seeds:
            acc = {}
            for method in ("B", "C"):
                name = "%s_%s_%s_s%d__svm.json" % (setting, size, method, seed)
                rec = json.loads((ARTIFACTS / "results" / "probes" / name).read_text(encoding="utf-8"))
                acc[method] = {str(r["draw"]): r["accuracy"] for r in rec["rows"]
                               if r["probe"] == "linear_svm" and abs(r["fraction"] - fraction) < 1e-12}
            self.assertEqual(set(acc["B"]), set(acc["C"]))
            gaps = [acc["C"][k] - acc["B"][k] for k in sorted(acc["B"])]
            per_seed.append(100 * sum(gaps) / len(gaps))
        return sum(per_seed) / len(per_seed), sample_sd(per_seed)

    def test_headline_paired_gaps_match_raw_records_and_readme(self):
        rows = {(r["data_setting"], r["size"], r["probe"], float(r["label_fraction_pct"])): r
                for r in read_rows(self.out / "tables" / "paired_differences.csv")}
        published = {("full", "small"): (11.7, 0.7), ("full", "large"): (13.7, 0.4),
                     ("half", "small"): (10.6, 1.1), ("half", "large"): (12.9, 0.5)}
        for (setting, size), (mean_pub, sd_pub) in published.items():
            mean_ind, sd_ind = self._independent_gap(setting, size, 0.1)
            row = rows[(setting, size, "linear_svm", 10.0)]
            self.assertAlmostEqual(float(row["mean_gap_C_minus_B_pp"]), mean_ind, places=9)
            self.assertAlmostEqual(float(row["sd_gap_pp"]), sd_ind, places=9)
            self.assertEqual(round(mean_ind, 1), mean_pub)
            self.assertEqual(round(sd_ind, 1), sd_pub)
            self.assertEqual(row["verdict_descriptive"], "C")
        self.assertTrue(all(r["verdict_descriptive"] == "C" for r in rows.values()))
        self.assertEqual(len(rows), 48)

    def test_training_budget_and_costs_match_run_records(self):
        totals = defaultdict(float)
        for p in sorted((ARTIFACTS / "runs").glob("*/complete.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(rec["optimizer_steps_applied"], rec["total_steps"])
            totals[rec["method"]] += rec["gpu_hours"]
            totals["teacher"] += rec["teacher_forward_gpu_hours"]
        costs = {r["quantity"]: float(r["gpu_hours"]) for r in read_rows(self.out / "tables" / "costs_totals.csv")}
        self.assertAlmostEqual(costs["B"], totals["B"], places=12)
        self.assertAlmostEqual(costs["C"], totals["C"], places=12)
        self.assertAlmostEqual(costs["teacher_forward_within_C"], totals["teacher"], places=12)
        self.assertEqual((round(costs["B"], 3), round(costs["C"], 3)), (0.684, 0.745))
        budget = read_rows(self.out / "tables" / "training_budget.csv")
        self.assertEqual(sorted((r["data_setting"], r["method"], r["applied_updates_total"]) for r in budget),
                         [("full", "B", "15600"), ("full", "C", "15600"), ("half", "B", "7800"), ("half", "C", "7800")])

    def test_cli_reproduction_without_figures(self):
        from mo433.cli import main

        out = scratch("cli_reproduce")
        cfg_path = out / "compact_scratch.json"
        cfg_path.write_text(json.dumps({"extends": "configs/compact.json",
                                        "paths": {"reproduction_dir": rel(out / "reproduced")}}), encoding="utf-8")
        self.assertEqual(main(["--config", rel(cfg_path), "reproduce", "--skip-figures"]), 0)
        self.assertTrue((out / "reproduced" / "summary.json").exists())
        self.assertTrue((out / "reproduced" / "tables" / "accuracy_summary.csv").exists())
        self.assertEqual(tree_digest(ARTIFACTS), self.before)


if __name__ == "__main__":
    unittest.main()
