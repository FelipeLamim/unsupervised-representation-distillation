"""Scientific invariants of training and evaluation on tiny synthetic data (CPU).

Covers: identical B/C starts and sample order, paired views (same pixels for
student and teacher), frozen teacher without gradients, label-free training
loader, augmentation determinism, exact resume, deterministic evaluation,
cache identity, shared labeled indices and the k rule, and the teacher gate.
"""
from __future__ import annotations

import shutil
import unittest

from tests._util import needs_ml, rel, scratch


def make_ctx(name: str, epochs: int = 2, overrides=None):
    import torch

    from mo433.config import deep_merge, load_config, validate_config
    from mo433.ioutil import atomic_write_json
    from mo433.pipeline.context import Context
    from mo433.smoke import make_smoke_inputs

    torch.set_num_threads(1)
    d = scratch(name)
    cfg = load_config("configs/smoke.json")
    cfg = deep_merge(cfg, {
        "paths": {"stl10_dir": rel(d / "data" / "stl10_binary"), "downloads_dir": rel(d / "data" / "downloads"),
                  "teacher_weights": rel(d / "data" / "weights" / "teacher.pth"),
                  "asset_manifest": rel(d / "data" / "manifests" / "assets.json"), "output_root": rel(d / "outputs")},
        "data": {"expected_counts": {"train": 1000, "test": 200, "unlabeled": 96}, "main_unlabeled_count": 64,
                 "unlabeled_count_ladder": [64, 48, 32]},
        "training": {"epochs": epochs, "epoch_ladder": [epochs, epochs, 1], "target_batch_size": 16, "num_workers": 0},
    })
    if overrides:
        cfg = deep_merge(cfg, overrides)
    validate_config(cfg)
    make_smoke_inputs(cfg)
    out = d / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out / "locked_config.json", {"decisions": {"main_unlabeled_count": 64, "epochs": epochs,
                                                                 "student_input_size": 96, "batch_size": 16, "num_workers": 0},
                                                   "synthetic": True})
    ctx = Context(cfg, allow_cpu=True, require_lock=True, device_override="cpu")
    from mo433.pipeline.stages import stage_init_states, stage_prepare_data

    stage_prepare_data(ctx)
    stage_init_states(ctx)
    return ctx


def run_of(ctx, run_id):
    from mo433.design import training_matrix

    return {r.run_id: r for r in training_matrix(ctx.cfg, ctx.eff["amount_counts"])}[run_id]


@needs_ml
class PairingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = make_ctx("pairing")

    def test_identical_starts_orders_and_budget(self):
        from mo433.train.loop import train_run

        b = train_run(self.ctx, run_of(self.ctx, "full_small_B_s17"))
        c = train_run(self.ctx, run_of(self.ctx, "full_small_C_s17"))
        self.assertEqual(b["init_state_sha256"], c["init_state_sha256"])
        self.assertEqual(b["order_sha256"], c["order_sha256"])
        for key in ("epochs", "total_steps", "physical_batch", "effective_batch", "n_images", "optimizer", "scheduler"):
            self.assertEqual(b[key], c[key], key)
        self.assertEqual(b["total_steps"], 2 * (64 // 16))
        self.assertEqual((b["views_per_image"], c["views_per_image"]), (2, 1))
        self.assertGreater(c["teacher_forward_seconds"], 0.0)
        self.assertEqual(b["teacher_forward_seconds"], 0.0)
        self.assertNotEqual(b["backbone_sha256"], c["backbone_sha256"])
        # A rerun of a verified complete run is skipped, not duplicated.
        again = train_run(self.ctx, run_of(self.ctx, "full_small_B_s17"))
        self.assertEqual(again["backbone_sha256"], b["backbone_sha256"])

    def test_views_and_loader(self):
        import torch

        from mo433.data.augment import SeededView, build_vicreg_views
        from mo433.data.datasets import UnlabeledViews

        views = [SeededView(v) for v in build_vicreg_views(96)]
        pool = self.ctx.splits.pool(64)
        self.assertTrue(set(pool.tolist()) <= set(range(96)))  # indices into the unlabeled split only
        self.assertTrue(set(self.ctx.splits.pool(32).tolist()) <= set(pool.tolist()))  # half nested in full
        b_ds = UnlabeledViews(self.ctx.images("unlabeled"), pool, views, 17)
        self.assertTrue(b_ds.images.path.endswith("unlabeled_X.bin"))
        c_ds = UnlabeledViews(self.ctx.images("unlabeled"), pool, views[:1], 17)
        item_b, item_c = b_ds[(3, 5)], c_ds[(3, 5)]
        self.assertEqual(len(item_b), 2)
        self.assertEqual(len(item_c), 1)  # no labels: only views
        self.assertTrue(all(t.dtype == torch.uint8 and tuple(t.shape) == (3, 96, 96) for t in item_b))
        self.assertTrue(torch.equal(item_b[0], item_c[0]))  # C's view is B's first view
        self.assertFalse(torch.equal(item_b[0], item_b[1]))
        torch.rand(10)  # global RNG activity must not change augmentations
        self.assertTrue(torch.equal(b_ds[(3, 5)][0], item_b[0]))
        self.assertFalse(torch.equal(b_ds[(4, 5)][0], item_b[0]))  # new epoch, new augmentation

    def test_teacher_and_student_see_the_same_pixels_and_teacher_gets_no_gradients(self):
        import torch
        import torch.nn.functional as F

        from mo433.data.augment import SeededView, build_vicreg_views
        from mo433.data.datasets import UnlabeledViews
        from mo433.models.student import build_student
        from mo433.train.loop import DistillMethod, build_head

        ctx = self.ctx
        views = [SeededView(build_vicreg_views(96)[0])]
        ds = UnlabeledViews(ctx.images("unlabeled"), ctx.splits.pool(64), views, 29)
        batch = [torch.stack([ds[(0, i)][0] for i in range(4)])]
        student = build_student(ctx.eff["student"], "small")
        head = build_head(ctx, "C", student.feature_dim)
        m = DistillMethod(ctx, run_of(ctx, "full_small_C_s29"), student, head, torch.device("cpu"))
        seen = {}
        orig_student_forward = student.forward
        orig_teacher_forward = m.teacher.forward

        def s_fwd(x):
            seen["student"] = x.detach().clone()
            return orig_student_forward(x)

        def t_fwd(x):
            seen["teacher"] = x.detach().clone()
            return orig_teacher_forward(x)

        student.forward = s_fwd
        m.teacher.forward = t_fwd
        try:
            out = m.step(batch)
            out["loss"].backward()
        finally:
            del m.teacher.forward  # restore the shared teacher's class method
            del student.forward
        mean = torch.tensor(ctx.eff["student"]["input"]["mean"]).view(1, 3, 1, 1)
        std = torch.tensor(ctx.eff["student"]["input"]["std"]).view(1, 3, 1, 1)
        raw = batch[0].float() / 255
        self.assertTrue(torch.allclose(seen["student"], (raw - mean) / std, atol=1e-6))
        t_size = ctx.eff["teacher"]["input"]["size"]
        t_ref = F.interpolate(raw, size=(t_size, t_size), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        self.assertTrue(torch.allclose(seen["teacher"], (t_ref - mean) / std, atol=1e-5))
        self.assertFalse(m.teacher.training)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in m.teacher.parameters()))
        self.assertTrue(any(p.grad is not None for p in student.parameters()))

    def test_vicreg_loss_weights(self):
        import torch

        from mo433.models.student import build_student
        from mo433.train.loop import VICRegMethod, build_head

        s = build_student(self.ctx.eff["student"], "small")
        m = VICRegMethod(self.ctx, run_of(self.ctx, "full_small_B_s17"), s, build_head(self.ctx, "B", s.feature_dim),
                         torch.device("cpu"))
        self.assertEqual((m.criterion.lambda_param, m.criterion.mu_param, m.criterion.nu_param), (25.0, 25.0, 1.0))


@needs_ml
class ResumeTests(unittest.TestCase):
    def test_interrupted_run_resumes_exactly(self):
        from mo433.ioutil import read_jsonl
        from mo433.train.loop import train_run

        ctx = make_ctx("resume")
        run = run_of(ctx, "half_small_C_s29")
        paused = train_run(ctx, run, stop_after_epochs=1)
        self.assertEqual(paused["status"], "paused")
        self.assertEqual(len(read_jsonl(ctx.layout.run_dir(run.run_id) / "epochs.jsonl")), 1)
        resumed = train_run(ctx, run)
        d = ctx.layout.run_dir(run.run_id)
        self.assertEqual(len(read_jsonl(d / "epochs.jsonl")), 2)
        self.assertEqual([a["status"] for a in read_jsonl(d / "attempts.jsonl")], ["paused", "complete"])
        shutil.move(str(d), str(d.with_name(run.run_id + "_resumed")))
        fresh = train_run(ctx, run)
        self.assertEqual(resumed["backbone_sha256"], fresh["backbone_sha256"])
        self.assertEqual(resumed["order_sha256"], fresh["order_sha256"])


@needs_ml
class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = make_ctx("evaluation")

    def test_deterministic_features_and_cache_identity(self):
        import numpy as np

        from mo433.design import EncoderSpec
        from mo433.eval.features import feature_identity, get_features, load_encoder
        from mo433.ioutil import hash_obj

        enc = EncoderSpec("A_small_s17", "A", "small", 17, "shared")
        f1, ids, m1 = get_features(self.ctx, enc, "test")
        npz = self.ctx.layout.features / "A_small_s17__test.npz"
        f2, _, m2 = get_features(self.ctx, enc, "test")
        self.assertTrue(np.array_equal(f1, f2))
        self.assertEqual(m1["key"], m2["key"])
        self.assertTrue(np.array_equal(ids, np.arange(200)))
        with open(npz, "ab") as f:
            f.write(b"corrupt")
        f3, _, _ = get_features(self.ctx, enc, "test")  # corrupt cache is recomputed, not reused
        self.assertTrue(np.array_equal(f1, f3))
        _, _, ident = load_encoder(self.ctx, enc)
        k1 = hash_obj(feature_identity(self.ctx, enc, "test", ident))
        k2 = hash_obj(feature_identity(self.ctx, enc, "test", dict(ident, weights_sha256="other")))
        self.assertNotEqual(k1, k2)  # new weights -> new cache identity

    def test_probes_use_persisted_draws_and_k_rule(self):
        import numpy as np

        from mo433.data.splits import k_for_labels
        from mo433.design import EncoderSpec
        from mo433.pipeline.stages import stage_probes

        for eid in ("A_small_s17", "A_large_s17"):
            enc = EncoderSpec(eid, "A", eid.split("_")[1], 17, "shared")
            rec = stage_probes(self.ctx, enc, "knn")
            y = self.ctx.labels("train")
            for row in rec["rows"]:
                if row["draw"] == "all":
                    idx = np.arange(1000)
                else:
                    idx = self.ctx.splits.label_draw(row["fraction"], row["draw"])
                self.assertEqual(row["n_labeled"], len(idx))
                self.assertEqual(row["k"], k_for_labels(y[idx], 20))
            self.assertEqual(len(rec["rows"]), 10)

    def test_calibration_uses_training_split_only(self):
        from mo433.eval.calibrate import calibrate

        import numpy as np

        rng = np.random.default_rng(0)
        y = np.repeat(np.arange(10), 30)
        X = rng.normal(size=(300, 8)) + y[:, None] * 0.5
        res = calibrate(X, y, self.ctx.eff["evaluation"])
        self.assertIn(res["chosen"]["linear_svm"]["C"], [0.1, 1.0, 10.0])
        self.assertIn(res["chosen"]["rbf_svm"]["gamma"], [0.001, 0.01, 0.1])
        self.assertEqual(len(res["grid"]["rbf_svm"]), 9)

    def test_teacher_gate_rejects_collapsed_teacher(self):
        import torch

        from mo433.ioutil import read_json
        from mo433.pipeline.stages import TeacherCheckFailed, stage_teacher_check

        from tests._util import ROOT

        strict = read_json(ROOT / "configs" / "study.json")["evaluation"]["diagnostics"]
        ctx = make_ctx("collapsed_teacher", overrides={"evaluation": {"diagnostics": strict}})
        state = torch.load(str(ctx.teacher_path), map_location="cpu", weights_only=True)
        torch.save({k: torch.zeros_like(v) for k, v in state.items()}, str(ctx.teacher_path))
        with self.assertRaises(TeacherCheckFailed):
            stage_teacher_check(ctx)


if __name__ == "__main__":
    unittest.main()
