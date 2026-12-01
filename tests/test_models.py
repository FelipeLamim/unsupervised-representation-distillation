"""Student family, strict teacher loading, MAC counting and input adapters (PyTorch)."""
from __future__ import annotations

import unittest

from tests._util import load_cfg, needs_torch, scratch


@needs_torch
class StudentTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_cfg()

    def test_architecture_counts_and_shapes(self):
        import torch

        from mo433 import arch_math
        from mo433.eval.efficiency import count_macs, count_params
        from mo433.models.student import build_student

        for size in ("small", "large"):
            m = build_student(self.cfg["student"], size).eval()
            w = self.cfg["student"]["sizes"][size]
            self.assertEqual(count_params(m), arch_math.student_params(w))
            self.assertEqual(m.feature_dim, w[-1])
            x = torch.zeros(2, 3, 96, 96)
            self.assertEqual(tuple(m.forward_map(x).shape), (2, w[-1], 12, 12))
            self.assertEqual(tuple(m(x).shape), (2, w[-1]))
            self.assertFalse(any(isinstance(mod, torch.nn.MaxPool2d) for mod in m.modules()))
            for res in (96, 80, 64):
                self.assertEqual(count_macs(m, res, torch.device("cpu"))["macs"], arch_math.student_macs(w, res))
        small = [type(x).__name__ for x in build_student(self.cfg["student"], "small").modules()]
        large = [type(x).__name__ for x in build_student(self.cfg["student"], "large").modules()]
        self.assertEqual(small, large)  # width is the only change

    def test_initial_states_are_seeded(self):
        from mo433.models.student import make_initial_state
        from mo433.models.weights import state_dict_sha256

        a = state_dict_sha256(make_initial_state(self.cfg["student"], "small", 17))
        b = state_dict_sha256(make_initial_state(self.cfg["student"], "small", 17))
        c = state_dict_sha256(make_initial_state(self.cfg["student"], "small", 29))
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_random_init_eval_is_batch_independent(self):
        import torch

        from mo433.models.student import build_student, make_initial_state

        m = build_student(self.cfg["student"], "small")
        m.load_state_dict(make_initial_state(self.cfg["student"], "small", 17))
        m.eval()
        x = torch.rand(8, 3, 96, 96)
        with torch.no_grad():
            full = m(x)
            single = torch.cat([m(x[i:i + 1]) for i in range(8)])
        self.assertTrue(torch.allclose(full, single, rtol=1e-4, atol=1e-4))


@needs_torch
class TeacherTests(unittest.TestCase):
    def test_vit_s16_matches_the_dino_backbone_layout(self):
        import torch

        from mo433 import arch_math
        from mo433.eval.efficiency import count_macs
        from mo433.models.vit import build_vit

        cfg = load_cfg()
        vit = build_vit(cfg["teacher"]["arch"])
        sd = vit.state_dict()
        self.assertEqual(len(sd), 150)
        self.assertEqual(sum(p.numel() for p in vit.parameters()), 21665664)
        self.assertEqual(tuple(sd["pos_embed"].shape), (1, 197, 384))
        self.assertEqual(tuple(sd["patch_embed.proj.weight"].shape), (384, 3, 16, 16))
        self.assertIn("blocks.11.mlp.fc2.weight", sd)
        self.assertEqual(count_macs(vit, 224, torch.device("cpu"))["macs"], arch_math.vit_macs(cfg["teacher"]["arch"]))
        with torch.no_grad():
            self.assertEqual(tuple(vit.eval()(torch.zeros(1, 3, 224, 224)).shape), (1, 384))

    def test_strict_loader_refuses_substitutes(self):
        import torch

        from mo433.models.vit import TeacherLoadError, build_vit, load_teacher

        cfg = load_cfg("configs/smoke.json")["teacher"]
        d = scratch("teacher_loader")
        good = build_vit(cfg["arch"]).state_dict()
        torch.save(good, str(d / "ok.pth"))
        model, info = load_teacher(d / "ok.pth", cfg)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        self.assertEqual(info["n_keys"], len(good))
        bad_cases = {
            "missing": {k: v for k, v in good.items() if k != "norm.weight"},
            "extra": dict(good, **{"head.weight": torch.zeros(10, 48)}),
            "shape": dict(good, **{"pos_embed": torch.zeros(1, 5, 48)}),
            "wrapped": {"state_dict": good, "epoch": 3},
        }
        for name, sd in bad_cases.items():
            torch.save(sd, str(d / ("%s.pth" % name)))
            with self.assertRaises(TeacherLoadError, msg=name):
                load_teacher(d / ("%s.pth" % name), cfg)
        with self.assertRaises(TeacherLoadError):
            load_teacher(d / "ok.pth", dict(cfg, expected_sha256="0" * 64))
        with self.assertRaises(TeacherLoadError):
            load_teacher(d / "ok.pth", dict(cfg, expected_param_count=1))


@needs_torch
class AdapterTests(unittest.TestCase):
    def test_single_normalization_and_resizing(self):
        import torch
        import torch.nn.functional as F

        from mo433.models.adapters import InputAdapter

        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        x = torch.randint(0, 256, (2, 3, 96, 96), dtype=torch.uint8)
        same = InputAdapter(96, mean, std)(x)
        ref = (x.float() / 255 - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
        self.assertTrue(torch.allclose(same, ref, atol=1e-6))
        up = InputAdapter(224, mean, std)(x)
        self.assertEqual(tuple(up.shape), (2, 3, 224, 224))
        ref_up = F.interpolate(x.float() / 255, size=(224, 224), mode="bicubic", align_corners=False).clamp(0, 1)
        ref_up = (ref_up - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1)
        self.assertTrue(torch.allclose(up, ref_up, atol=1e-5))
        self.assertTrue(torch.equal(up, InputAdapter(224, mean, std)(x)))  # deterministic
        crop = InputAdapter(64, mean, std, crop_ratio=0.8)(x)
        self.assertEqual(tuple(crop.shape), (2, 3, 64, 64))


if __name__ == "__main__":
    unittest.main()
