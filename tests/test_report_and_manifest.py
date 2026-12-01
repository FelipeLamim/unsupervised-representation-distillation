"""Report generation, strict final-report gate and planner (pure Python)."""
from __future__ import annotations

import json
import os
import unittest

from tests._util import ROOT, load_cfg, rel, scratch

from mo433.bench import planner
from mo433.config import deep_merge
from mo433.ioutil import read_json, write_jsonl
from mo433.paths import PathEscapeError, resolve_inside
from mo433.pipeline.layout import Layout
from mo433.pipeline.manifest import IncompleteStudyError, verify_study
from mo433.report import checks
from mo433.report.build import ReportError, build_report
from mo433.report.latex import num, pm_signed
from mo433.report.lint import lint
from mo433.report.metadata import metadata_tex
from mo433.report.synthetic import write_synthetic_outputs


class LatexHelperTests(unittest.TestCase):
    def test_number_format_pt_br(self):
        self.assertEqual(num(1161.6, 1), "1.161{,}6")
        self.assertEqual(num(0.5, 2), "0{,}50")
        self.assertEqual(num(-12.34, 1), "-12{,}3")
        self.assertEqual(num(None), "---")
        self.assertEqual(pm_signed(0.031, 0.012), "+3{,}1 $\\pm$ 1{,}2")

    def test_missing_metadata_is_marked(self):
        tex = metadata_tex({"course_name": "X", "student_full_name": None, "student_ra": "", "submission_date": "1/1"},
                           ["student_full_name", "student_ra"])
        self.assertIn("FALTANDO: nome completo", tex)
        self.assertIn("FALTANDO: RA", tex)
        self.assertIn("\\newcommand{\\CourseName}{X}", tex)

    def test_pdf_text_normalization(self):
        self.assertIn(checks.normalize("Conclusão e sugestões de aprimoramento"),
                      checks.normalize("Conclus˜ao e sugest˜oes de\naprimoramento"))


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
    """The final paper refuses synthetic, incomplete, stale or inconsistent outputs."""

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

    def test_final_mode_refuses_synthetic_config(self):
        smoke = load_cfg("configs/smoke.json")
        with self.assertRaises(ReportError):
            build_report(smoke, "final", compile_pdf=False)

    def test_final_mode_refuses_incomplete_real_tree(self):
        cfg = deep_merge(self.cfg, {"paths": {"output_root": rel(self.dir / "empty_outputs")}})
        with self.assertRaises(IncompleteStudyError):
            build_report(cfg, "final", compile_pdf=False)


class RenderingTests(unittest.TestCase):
    """Synthetic report rendering in a separate test directory, for every outcome type."""

    def test_all_scenarios_render_and_lint(self):
        cfg = load_cfg()
        expect = {"c_wins": "favorável a C pelo critério descritivo", "b_wins": "favorável a B pelo critério descritivo",
                  "mixed": "misto", "inconclusive": "inconclusiva"}
        for scenario, phrase in expect.items():
            with self.subTest(scenario=scenario):
                out = scratch("render_" + scenario)
                write_synthetic_outputs(cfg, out / "outputs", scenario)
                res = build_report(cfg, "synthetic", out_dir=rel(out), compile_pdf=False, source_root=rel(out / "outputs"))
                self.assertEqual(res["lint_problems"], [])
                gen = out / "generated"
                resumo = (gen / "resumo.tex").read_text(encoding="utf-8")
                self.assertIn(phrase, resumo)
                self.assertIn("\\syntheticreporttrue", (gen / "mode.tex").read_text(encoding="utf-8"))
                for name in ("results.tex", "discussion.tex", "conclusion.tex", "ablation.tex", "costs.tex", "appendix.tex"):
                    self.assertTrue((gen / name).stat().st_size > 200, name)
                self.assertFalse((ROOT / "report" / "generated" / "SYNTHETIC").exists())

    def test_draft_has_no_numbers_and_lints(self):
        cfg = load_cfg()
        out = scratch("draft")
        res = build_report(cfg, "draft", out_dir=rel(out), compile_pdf=False)
        self.assertEqual(res["lint_problems"], [])
        results = (out / "generated" / "results.tex").read_text(encoding="utf-8")
        self.assertIn("RASCUNHO", results)
        self.assertNotIn("$\\pm$", results)

    def test_lint_catches_problems(self):
        d = scratch("lint")
        (d / "sections").mkdir()
        (d / "main.tex").write_text("\\documentclass[11pt,letterpaper]{article}\n\\begin{document}\n"
                                    "\\input{sections/a}\\ref{nope}\\cite{missing}\n\\end{document}\n", encoding="utf-8")
        (d / "sections" / "a.tex").write_text("\\begin{itemize}\\item x\n", encoding="utf-8")
        (d / "references.bib").write_text("@misc{k, title={t}}\n", encoding="utf-8")
        probs = "\n".join(lint(d))
        self.assertIn("undefined reference: nope", probs)
        self.assertIn("citation without BibTeX entry: missing", probs)
        self.assertIn("unclosed environments", probs)

    def test_static_report_sources_cite_existing_entries(self):
        from mo433.report.lint import bib_keys, cited_keys

        keys = bib_keys(ROOT / "report" / "references.bib")
        cited = cited_keys(ROOT / "report")
        self.assertFalse(cited - keys)
        for required in ("chen2020simclr", "grill2020byol", "caron2021dino", "bardes2022vicreg", "assran2023ijepa",
                         "he2022mae", "hinton2015distilling", "fang2021seed", "koohpayegani2020compress",
                         "gao2022disco", "liu2022crossarch", "coates2011stl10", "dino_vits16_weights", "caron2021dinosupp"):
            self.assertIn(required, cited)

    def test_class_line(self):
        main = (ROOT / "report" / "main.tex").read_text(encoding="utf-8")
        self.assertTrue(main.startswith("\\documentclass[11pt,letterpaper]{article}"))
        self.assertIn("letterpaper", main.split("\\usepackage[", 1)[1].split("]", 1)[0])


class JsonlTests(unittest.TestCase):
    def test_write_jsonl_rewrites(self):
        from mo433.ioutil import read_jsonl

        d = scratch("jsonl")
        write_jsonl(d / "a.jsonl", [{"epoch": 0}, {"epoch": 1}])
        write_jsonl(d / "a.jsonl", [{"epoch": 0}])
        self.assertEqual(read_jsonl(d / "a.jsonl"), [{"epoch": 0}])


if __name__ == "__main__":
    unittest.main()
