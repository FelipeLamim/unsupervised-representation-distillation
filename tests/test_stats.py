"""Paired statistics and aggregation conventions (pure Python)."""
from __future__ import annotations

import math
import unittest

from mo433.analysis import stats


def rows_for(setting, row, size, seed, frac, accs, probe="linear_svm"):
    draws = ["all"] if frac == 1.0 else ["0", "1", "2"]
    return [{"data_setting": setting, "row": row, "size": size, "seed": seed, "fraction": frac, "draw": d,
             "probe": probe, "accuracy": a} for d, a in zip(draws, accs)]


class StatsTests(unittest.TestCase):
    def test_seed_level_averages_draws_then_sd_between_seeds(self):
        rows = []
        rows += rows_for("full", "B", "small", 17, 0.1, [0.50, 0.52, 0.54])
        rows += rows_for("full", "B", "small", 29, 0.1, [0.60, 0.60, 0.60])
        rows += rows_for("full", "B", "small", 43, 0.1, [0.55, 0.56, 0.57])
        sl = stats.seed_level(rows)
        r = stats.row_summary(sl, "full", "B", "small", 0.1, "linear_svm")
        self.assertEqual(r["n_seeds"], 3)
        self.assertAlmostEqual(r["mean"], (0.52 + 0.60 + 0.56) / 3)
        self.assertAlmostEqual(r["sd_seed"], stats.sd([0.52, 0.60, 0.56]))
        self.assertAlmostEqual(r["within_seed_draw_sd"], math.sqrt((0.02 ** 2 + 0 + 0.01 ** 2) / 3))

    def test_full_label_fraction_is_not_triplicated(self):
        rows = rows_for("full", "B", "small", 17, 1.0, [0.7])
        sl = stats.seed_level(rows)
        self.assertEqual(sl[("full", "B", "small", 17, 1.0, "linear_svm")]["n_draws"], 1)
        with self.assertRaises(ValueError):
            stats.seed_level(rows + rows)  # duplicated observation

    def test_teacher_has_no_seed_variance(self):
        rows = rows_for("shared", "D", "teacher", "", 0.1, [0.9, 0.92, 0.91])
        r = stats.row_summary(stats.seed_level(rows), "full", "D", "teacher", 0.1, "linear_svm")
        self.assertIsNone(r["sd_seed"])
        self.assertAlmostEqual(r["mean"], 0.91)
        self.assertIsNotNone(r["within_seed_draw_sd"])

    def _pair_rows(self, gap):
        rows = []
        for seed, base in ((17, 0.50), (29, 0.55), (43, 0.60)):
            rows += rows_for("full", "B", "small", seed, 0.01, [base, base + 0.01, base + 0.02])
            rows += rows_for("full", "C", "small", seed, 0.01, [base + gap, base + gap + 0.01, base + gap + 0.02])
        return rows

    def test_paired_gap_matches_seed_and_draw(self):
        g = stats.paired_gap(self._pair_rows(0.08), "full", "small", 0.01, "linear_svm")
        self.assertAlmostEqual(g["mean_gap"], 0.08)
        self.assertAlmostEqual(g["sd_gap"], 0.0, places=12)
        self.assertAlmostEqual(g["spread"], 0.05)  # between-seed SD of B and of C
        self.assertEqual(g["verdict"], "C")
        self.assertEqual(sorted(g["seed_gaps"]), ["17", "29", "43"])
        # A consistent gap smaller than the seed-to-seed spread is inconclusive.
        g2 = stats.paired_gap(self._pair_rows(0.03), "full", "small", 0.01, "linear_svm")
        self.assertEqual(g2["verdict"], "inconclusive")

    def test_verdict_rule(self):
        self.assertEqual(stats.verdict(0.05, [0.04, 0.06, 0.05], 0.01), "C")
        self.assertEqual(stats.verdict(-0.05, [-0.04, -0.06], 0.01), "B")
        self.assertEqual(stats.verdict(0.05, [0.12, -0.01, 0.04], 0.01), "inconclusive")  # sign disagreement
        self.assertEqual(stats.verdict(0.005, [0.004, 0.006], 0.01), "inconclusive")  # within spread
        self.assertEqual(stats.verdict(0.05, [0.05], 0.0), "inconclusive")  # one seed only

    def test_unpaired_observations_are_rejected(self):
        rows = rows_for("full", "B", "small", 17, 0.1, [0.5, 0.5, 0.5]) + rows_for("full", "C", "small", 17, 0.1, [0.6, 0.6])
        with self.assertRaises(ValueError):
            stats.paired_gap(rows, "full", "small", 0.1, "linear_svm")

    def test_spearman(self):
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(stats.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertIsNone(stats.spearman([1, 2], [1, 2]))


if __name__ == "__main__":
    unittest.main()
