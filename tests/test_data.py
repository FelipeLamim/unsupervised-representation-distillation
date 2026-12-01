"""STL-10 format, bounded-memory reader, orientation checks and persisted splits (numpy/sklearn)."""
from __future__ import annotations

import unittest

from tests._util import needs_numpy, needs_sklearn, scratch


@needs_numpy
class STL10FormatTests(unittest.TestCase):
    def test_decoder_matches_the_column_major_specification(self):
        import numpy as np

        from mo433.data.stl10 import decode_raw, encode_chw

        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (3, 96, 96), dtype=np.uint8)
        raw = np.frombuffer(encode_chw(img), dtype=np.uint8)
        self.assertEqual(raw.size, 27648)
        # The first 96 stored bytes are the first column (top to bottom) of the red channel.
        self.assertTrue(np.array_equal(raw[:96], img[0, :, 0]))
        # The green channel starts after 96*96 red bytes.
        self.assertTrue(np.array_equal(raw[9216:9216 + 96], img[1, :, 0]))
        self.assertTrue(np.array_equal(decode_raw(raw), img))
        self.assertEqual(decode_raw(np.stack([raw, raw])).shape, (2, 3, 96, 96))

    def test_memmap_reader_and_labels(self):
        import numpy as np

        from mo433.data.stl10 import STL10FormatError, STL10Images, encode_chw, read_labels

        d = scratch("stl10_reader")
        rng = np.random.default_rng(1)
        imgs = rng.integers(0, 256, (5, 3, 96, 96), dtype=np.uint8)
        with open(d / "x.bin", "wb") as f:
            for im in imgs:
                f.write(encode_chw(im))
        reader = STL10Images(d / "x.bin", 5)
        for i in (0, 3, 4):
            self.assertTrue(np.array_equal(reader.get_chw(i), imgs[i]))
        self.assertTrue(np.array_equal(reader.get_hwc(2), imgs[2].transpose(1, 2, 0)))
        self.assertTrue(np.array_equal(reader.get_many_chw([4, 1]), imgs[[4, 1]]))
        import pickle

        clone = pickle.loads(pickle.dumps(reader))  # workers re-map lazily
        self.assertIsNone(clone.__dict__["_mm"])
        self.assertTrue(np.array_equal(clone.get_chw(1), imgs[1]))
        with self.assertRaises(STL10FormatError):
            STL10Images(d / "x.bin", 6)
        np.array([1, 10, 3], dtype=np.uint8).tofile(str(d / "y.bin"))
        self.assertEqual(read_labels(d / "y.bin", 3).tolist(), [0, 9, 2])
        np.array([0, 1, 2], dtype=np.uint8).tofile(str(d / "bad.bin"))
        with self.assertRaises(STL10FormatError):
            read_labels(d / "bad.bin", 3)

    def test_orientation_heuristics_detect_transposition_and_bgr(self):
        import numpy as np

        from mo433.data.stl10 import STL10Images, encode_chw, orientation_statistics

        d = scratch("orientation")
        rng = np.random.default_rng(2)
        yy = np.linspace(1.0, 0.3, 96)[:, None] * np.ones((96, 96))  # bright sky at the top
        good = []
        for _ in range(20):
            base = np.stack([0.9 * yy, 0.8 * yy, 0.6 * yy]) + 0.05 * rng.random((3, 96, 96))
            good.append((np.clip(base, 0, 1) * 255).astype(np.uint8))
        for name, transform in (("ok", lambda im: im), ("transposed", lambda im: im.transpose(0, 2, 1)),
                                ("bgr", lambda im: im[::-1])):
            with open(d / ("%s.bin" % name), "wb") as f:
                for im in good:
                    f.write(encode_chw(np.ascontiguousarray(transform(im))))
            s = orientation_statistics(STL10Images(d / ("%s.bin" % name), 20), range(20))
            if name == "ok":
                self.assertTrue(s["orientation_ok"] and s["channel_order_ok"])
            elif name == "transposed":
                self.assertFalse(s["orientation_ok"])
            else:
                self.assertFalse(s["channel_order_ok"])


@needs_sklearn
class SplitTests(unittest.TestCase):
    def setUp(self):
        import numpy as np

        self.y = np.repeat(np.arange(10), 500)
        np.random.default_rng(0).shuffle(self.y)

    def test_label_draws_are_stratified_shared_and_deterministic(self):
        import numpy as np

        from mo433.data.splits import k_for_labels, label_subsets

        a = label_subsets(self.y, [0.01, 0.1, 0.5, 1.0], [0, 1, 2])
        b = label_subsets(self.y, [0.01, 0.1, 0.5, 1.0], [0, 1, 2])
        for key in a:
            self.assertTrue(np.array_equal(a[key], b[key]))
        self.assertEqual(len(a[(0.01, 0)]), 50)
        self.assertEqual(np.bincount(self.y[a[(0.01, 0)]]).tolist(), [5] * 10)
        self.assertEqual(k_for_labels(self.y[a[(0.01, 0)]]), 5)
        self.assertEqual(k_for_labels(self.y[a[(0.1, 1)]]), 20)
        self.assertFalse(np.array_equal(a[(0.1, 0)], a[(0.1, 1)]))
        for d in (0, 1, 2):
            self.assertTrue(np.array_equal(a[(1.0, d)], np.arange(5000)))

    def test_diag_split_and_display_subset(self):
        import numpy as np

        from mo433.data.splits import diagnostic_split, nested_pool, stratified_subset, unlabeled_permutation

        fit, ev = diagnostic_split(self.y, 2026, 0.2)
        self.assertEqual(len(set(fit) & set(ev)), 0)
        self.assertEqual(len(fit) + len(ev), 5000)
        sub = stratified_subset(self.y, 100, 2026)
        self.assertEqual(np.bincount(self.y[sub]).tolist(), [100] * 10)
        perm = unlabeled_permutation(433, 100000)
        pool = nested_pool(perm, 10000, 5000)
        self.assertTrue(np.array_equal(pool["half"], pool["full"][:5000]))
        self.assertEqual(len(np.unique(pool["full"])), 10000)

    def test_persisted_splits_verify_hashes(self):
        import numpy as np

        from tests._util import load_cfg

        from mo433.data.splits import Splits, build_and_save

        cfg = load_cfg()
        d = scratch("splits")
        man = build_and_save(d, cfg, self.y, np.repeat(np.arange(10), 800), 100000)
        s = Splits(d)
        self.assertEqual(s.identity, man["identity"])
        evals = s.evaluations()
        self.assertEqual(len(evals), 10)
        self.assertEqual([e[1] for e in evals if e[0] == 1.0], ["all"])
        self.assertTrue((d / "label_subsets.pkl").exists())
        with np.load(str(d / "splits.npz")) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["diag_fit"] = arrays["diag_fit"][::-1].copy()
        np.savez(str(d / "splits.npz"), **arrays)
        with self.assertRaises(RuntimeError):
            Splits(d)


if __name__ == "__main__":
    unittest.main()
