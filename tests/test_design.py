"""Preregistered design: config invariants, run matrix, budgets (pure Python)."""
from __future__ import annotations

import copy
import unittest

from tests._util import load_cfg

from mo433.config import ConfigError, amount_counts, effective_config, validate_config
from mo433.design import (calibration_run_id, check_no_singleton_batches, encoders, expected_steps_per_epoch,
                          label_evaluations, training_matrix)
from mo433.seeding import augmentation_seed, derive_seed, head_seed, init_seed, sampler_seed


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_cfg()

    def test_study_and_smoke_configs_validate(self):
        validate_config(self.cfg)
        validate_config(load_cfg("configs/smoke.json"))

    def _bad(self, mutate):
        cfg = copy.deepcopy(self.cfg)
        mutate(cfg)
        with self.assertRaises(ConfigError):
            validate_config(cfg)

    def test_invariants_are_enforced(self):
        self._bad(lambda c: c["student"]["sizes"].__setitem__("large", [32, 64, 128, 512]))
        self._bad(lambda c: c["training"]["vicreg"].__setitem__("variance", 10.0))
        self._bad(lambda c: c["seeds"].__setitem__("small", [17, 29]))
        self._bad(lambda c: c["seeds"].__setitem__("large", [17]))
        self._bad(lambda c: c["amounts"].__setitem__("order", ["full", "half"]))
        self._bad(lambda c: c["training"].__setitem__("drop_last", False))
        self._bad(lambda c: c["evaluation"]["svm_calibration"]["encoder"].__setitem__("row", "C"))
        self._bad(lambda c: c["evaluation"].__setitem__("probes", ["knn", "linear_svm"]))

    def test_preregistered_values(self):
        t = self.cfg["training"]
        self.assertEqual((t["optimizer"]["lr"], t["optimizer"]["weight_decay"], t["epochs"], t["target_batch_size"],
                          t["projector_hidden"]), (0.001, 0.01, 20, 64, 1024))
        self.assertEqual(self.cfg["seeds"], {"small": [17, 29, 43], "large": [17, 29]})
        self.assertEqual(self.cfg["data"]["main_unlabeled_count"], 10000)
        self.assertEqual(self.cfg["student"]["sizes"], {"small": [16, 32, 64, 128], "large": [32, 64, 128, 256]})
        self.assertEqual(self.cfg["benchmark"]["planning_target_gpu_hours"], 48.0)


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_cfg()
        self.counts = amount_counts(self.cfg, 10000)

    def test_twenty_runs_half_first(self):
        runs = training_matrix(self.cfg, self.counts)
        self.assertEqual(len(runs), 20)
        self.assertEqual([r.amount for r in runs[:10]], ["half"] * 10)
        self.assertEqual([r.amount for r in runs[10:]], ["full"] * 10)
        self.assertEqual(self.counts, {"half": 5000, "full": 10000})
        self.assertEqual(runs[10].run_id, calibration_run_id(self.cfg))
        self.assertEqual(calibration_run_id(self.cfg), "full_small_B_s17")
        for amount in ("half", "full"):
            for size, seeds in self.cfg["seeds"].items():
                for seed in seeds:
                    ids = {r.method for r in runs if (r.amount, r.size, r.seed) == (amount, size, seed)}
                    self.assertEqual(ids, {"B", "C"})
        self.assertEqual(len({r.run_id for r in runs}), 20)

    def test_encoders_and_evaluations(self):
        encs = encoders(self.cfg, self.counts)
        self.assertEqual(len(encs), 26)
        self.assertEqual(sum(1 for e in encs if e.row == "A"), 5)
        self.assertTrue(all(e.data_setting == "shared" for e in encs if e.row in ("A", "D")))
        ev = label_evaluations(self.cfg)
        self.assertEqual(len(ev), 10)  # 3 fractions x 3 draws + 100% once
        self.assertEqual(sum(1 for e in ev if e["fraction"] == 1.0), 1)

    def test_budget_and_batches(self):
        self.assertEqual(expected_steps_per_epoch(10000, 64), 156)
        self.assertEqual(expected_steps_per_epoch(5000, 64), 78)
        check_no_singleton_batches(10000, 64, True)
        with self.assertRaises(ValueError):
            check_no_singleton_batches(65, 64, False)

    def test_effective_config_applies_lock(self):
        eff = effective_config(self.cfg, {"main_unlabeled_count": 8000, "epochs": 20, "student_input_size": 96,
                                          "batch_size": 48, "num_workers": 4})
        self.assertEqual(eff["amount_counts"], {"half": 4000, "full": 8000})
        self.assertEqual(eff["training"]["batch_size"], 48)
        with self.assertRaises(ConfigError):
            effective_config(self.cfg, {"lr": 0.1})


class SeedTests(unittest.TestCase):
    def test_streams_are_deterministic_and_independent(self):
        self.assertEqual(derive_seed("x", 1), derive_seed("x", 1))
        self.assertNotEqual(derive_seed("x", 1), derive_seed("x", 2))
        self.assertNotEqual(sampler_seed(17, 10000, 0), augmentation_seed(17, 0, 0, 0))
        self.assertNotEqual(init_seed("small", 17), init_seed("large", 17))
        self.assertNotEqual(head_seed("B", "small", 17, "full"), head_seed("C", "small", 17, "full"))
        # Augmentation keys carry no method: C's single view equals B's first view by construction.
        self.assertEqual(augmentation_seed(17, 3, 42, 0), augmentation_seed(17, 3, 42, 0))
        self.assertNotEqual(augmentation_seed(17, 3, 42, 0), augmentation_seed(17, 3, 42, 1))
        self.assertNotEqual(augmentation_seed(17, 3, 42, 0), augmentation_seed(17, 4, 42, 0))
        self.assertTrue(0 <= derive_seed("a") < 2 ** 63)


if __name__ == "__main__":
    unittest.main()
