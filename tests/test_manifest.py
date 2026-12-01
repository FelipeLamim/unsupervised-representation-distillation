"""Strict record gate, planner, path confinement and JSONL helpers (pure Python)."""
from __future__ import annotations
import json
import os
import unittest
from tests._util import ROOT, load_cfg, rel, scratch
from tests.synthetic_records import write_synthetic_outputs
from mo433.bench import planner
from mo433.config import deep_merge
from mo433.ioutil import read_json, write_jsonl
from mo433.paths import PathEscapeError, resolve_inside
from mo433.pipeline.layout import Layout
from mo433.pipeline.manifest import IncompleteStudyError, verify_study
class PlannerTests(unittest.TestCase):
    def test_reduction_order(self):
        lad = planner.ladder([10000, 8000, 6000], [20, 15, 10], [96, 80, 64])
        self.assertEqual([tuple(c.values()) for c in lad], [
            (10000, 20, 96), (8000, 20, 96), (6000, 20, 96), (6000, 15, 96), (6000, 10, 96), (6000, 10, 80), (6000, 10, 64)])

    def test_choose_and_minimum_retained(self):
        lad = planner.ladder([10000, 8000, 6000], [20, 15, 10], [96, 80, 64])
        est = lambda c: {"total_hours": c["main_unlabeled_count"] * c["epochs"] / 4000.0, "training_hours": 0, "evaluation_hours": 0}  # noqa: E731
        res = planner.choose(lad, est, 35.0)
        self.assertEqual(res["chosen"]["candidate"]["main_unlabeled_count"], 6000)
        self.assertEqual(res["chosen"]["candidate"]["epochs"], 20)
        res = planner.choose(lad, est, 1.0)
        self.assertEqual(res["chosen"]["candidate"], lad[-1])
        self.assertIn("minimum complete design", res["chosen"]["note"])

    def test_common_batch(self):
        trials = {64: {"B_small": {"ok": True, "peak_bytes": 10}, "C_large": {"ok": False}},
                  48: {"B_small": {"ok": True, "peak_bytes": 10}, "C_large": {"ok": True, "peak_bytes": 95}},
                  32: {"B_small": {"ok": True, "peak_bytes": 10}, "C_large": {"ok": True, "peak_bytes": 50}}}
        self.assertEqual(planner.largest_common_batch(trials, 0.9, 100), 32)

    def test_projection(self):
        runs = [{"run_id": "r", "amount": "full", "method": "C", "size": "small"},
                {"run_id": "h", "amount": "half", "method": "C", "size": "small"}]
        est = planner.projected_hours({"main_unlabeled_count": 6400, "epochs": 10, "student_input_size": 96},
                                      {"C_small": 0.36}, runs, 64, 0.5, 0.5)
        self.assertAlmostEqual(est["training_hours"], (100 * 10 + 50 * 10) * 0.36 / 3600.0)
        self.assertAlmostEqual(est["total_hours"], est["training_hours"] + 0.5)


class PathTests(unittest.TestCase):
    def test_escape_is_rejected(self):
        with self.assertRaises(PathEscapeError):
            resolve_inside("../outside.txt")
        d = scratch("paths")
        link = d / "link"
        try:
            os.symlink(str(ROOT.parent), str(link))
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unavailable")
        with self.assertRaises(PathEscapeError):
            resolve_inside(rel(d) + "/link/x")


class StrictGateTests(unittest.TestCase):
    """The real-data gate refuses synthetic, incomplete, stale or inconsistent outputs."""

    def setUp(self):
        self.cfg = load_cfg()
        self.dir = scratch("gate")
        self.root = self.dir / "outputs"
        write_synthetic_outputs(self.cfg, self.root, "c_wins")

    def test_complete_synthetic_tree_passes_relaxed_gate_but_not_real_gate(self):
        res = verify_study(self.cfg, self.root, require_real=False)
        self.assertEqual(res["n_runs"], 20)
        with self.assertRaises(IncompleteStudyError) as ctx:
            verify_study(self.cfg, self.root, require_real=True)
        self.assertTrue(any("synthetic" in p for p in ctx.exception.problems))

    def test_missing_run_is_refused(self):
        os.remove(str(Layout(self.root).run_dir("full_large_C_s29") / "complete.json"))
        with self.assertRaises(IncompleteStudyError) as ctx:
            verify_study(self.cfg, self.root, require_real=False)
        self.assertIn("training incomplete: full_large_C_s29", ctx.exception.problems)

    def test_tampered_checkpoint_and_stale_probe_are_refused(self):
        lay = Layout(self.root)
        with open(str(lay.run_dir("half_small_C_s17") / "final_backbone.pt"), "a") as f:
            f.write("tamper")
        p = lay.probes / "A_small_s17__svm.json"
        rec = read_json(p)
        rec["identity"]["train_key"] = "stale"
        p.write_text(json.dumps(rec))
        with self.assertRaises(IncompleteStudyError) as ctx:
            verify_study(self.cfg, self.root, require_real=False)
        probs = "\n".join(ctx.exception.problems)
        self.assertIn("final backbone missing or modified: half_small_C_s17", probs)
        self.assertIn("probe output stale: A_small_s17/svm", probs)

    def test_unpaired_starts_or_orders_are_refused(self):
        lay = Layout(self.root)
        p = lay.run_dir("full_small_C_s29") / "complete.json"
        rec = read_json(p)
        rec["init_state_sha256"] = "different"
        rec["order_sha256"] = rec["order_sha256"][::-1]
        p.write_text(json.dumps(rec))
        with self.assertRaises(IncompleteStudyError) as ctx:
            verify_study(self.cfg, self.root, require_real=False)
        probs = "\n".join(ctx.exception.problems)
        self.assertIn("B/C start from different weights: full_small_s29", probs)
        self.assertIn("B/C sample order differs: full_small_s29", probs)

    def test_missing_probe_row_is_refused(self):
        lay = Layout(self.root)
        p = lay.probes / "D_teacher__knn.json"
        rec = read_json(p)
        rec["rows"] = rec["rows"][:-1]
        p.write_text(json.dumps(rec))
        with self.assertRaises(IncompleteStudyError):
            verify_study(self.cfg, self.root, require_real=False)

    def test_export_refuses_synthetic_records(self):
        from mo433.publication import export_results
        cfg = deep_merge(self.cfg, {"paths": {"output_root": rel(self.root)}})
        with self.assertRaises(IncompleteStudyError) as ctx:
            export_results(cfg, destination=rel(self.dir / "export"))
        self.assertTrue(any("synthetic" in p for p in ctx.exception.problems))
        self.assertFalse((self.dir / "export" / "publication_manifest.json").exists())
    def test_reproduction_refuses_incomplete_tree(self):
        from mo433.cli import _verify_records
        cfg = deep_merge(self.cfg, {"paths": {"output_root": rel(self.dir / "empty_outputs")}})
        with self.assertRaises(IncompleteStudyError):
            _verify_records(cfg)
class JsonlTests(unittest.TestCase):
    def test_write_jsonl_rewrites(self):
        from mo433.ioutil import read_jsonl

        d = scratch("jsonl")
        write_jsonl(d / "a.jsonl", [{"epoch": 0}, {"epoch": 1}])
        write_jsonl(d / "a.jsonl", [{"epoch": 0}])
        self.assertEqual(read_jsonl(d / "a.jsonl"), [{"epoch": 0}])


if __name__ == "__main__":
    unittest.main()
