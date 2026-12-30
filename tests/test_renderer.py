import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jute_grader.dataset import build_dataset, labels, tray_ids  # noqa: E402
from jute_grader.renderer import (GRADE_NAMES, IMAGE_H, IMAGE_W,  # noqa: E402
                                  grade_parameters, render_bundle, render_tray)


class TestRenderer(unittest.TestCase):
    def test_image_shape_and_dtype(self):
        s = render_bundle(2, np.random.default_rng(0))
        self.assertEqual(s.image.shape, (IMAGE_H, IMAGE_W, 3))
        self.assertEqual(s.image.dtype, np.uint8)

    def test_masks_shape_and_subset(self):
        s = render_bundle(3, np.random.default_rng(1))
        self.assertEqual(s.fibre_mask.shape, (IMAGE_H, IMAGE_W))
        self.assertTrue(np.all(s.defect_mask <= s.fibre_mask))

    def test_determinism_same_seed(self):
        a = render_bundle(1, np.random.default_rng(5))
        b = render_bundle(1, np.random.default_rng(5))
        self.assertTrue(np.array_equal(a.image, b.image))
        self.assertTrue(np.array_equal(a.fibre_mask, b.fibre_mask))

    def test_different_seed_differs(self):
        a = render_bundle(1, np.random.default_rng(5))
        b = render_bundle(1, np.random.default_rng(6))
        self.assertFalse(np.array_equal(a.image, b.image))

    def test_invalid_grade_raises(self):
        with self.assertRaises(ValueError):
            render_bundle(5, np.random.default_rng(0))
        with self.assertRaises(ValueError):
            grade_parameters(-1)

    def test_invalid_lighting_raises(self):
        with self.assertRaises(ValueError):
            render_bundle(0, np.random.default_rng(0), lighting="neon")

    def test_grade_names(self):
        self.assertEqual(len(GRADE_NAMES), 5)

    def test_best_grade_brighter_than_worst_on_average(self):
        bright = [render_bundle(0, np.random.default_rng(i)).image.mean()
                  for i in range(6)]
        dull = [render_bundle(4, np.random.default_rng(i)).image.mean()
                for i in range(6)]
        self.assertGreater(np.mean(bright), np.mean(dull) + 20)

    def test_worst_grade_more_defects_on_average(self):
        best = [render_bundle(0, np.random.default_rng(i)).true_defect_fraction
                for i in range(8)]
        worst = [render_bundle(4, np.random.default_rng(i)).true_defect_fraction
                 for i in range(8)]
        self.assertGreater(np.mean(worst), np.mean(best) + 0.08)

    def test_worst_grade_coarser_strands(self):
        self.assertGreater(grade_parameters(4)["strand_width"],
                           grade_parameters(0)["strand_width"])

    def test_lustre_decreases_with_grade(self):
        lustres = [grade_parameters(g)["lustre"] for g in range(5)]
        self.assertEqual(lustres, sorted(lustres, reverse=True))

    def test_warm_dim_darker_and_warmer(self):
        normal = render_bundle(2, np.random.default_rng(9), lighting="normal")
        shifted = render_bundle(2, np.random.default_rng(9), lighting="warm_dim")
        self.assertLess(shifted.image.mean(), normal.image.mean())
        # Blue suppressed more than red: R/B ratio rises.
        self.assertGreater(shifted.image[..., 0].mean() / shifted.image[..., 2].mean(),
                           normal.image[..., 0].mean() / normal.image[..., 2].mean())

    def test_tray_bundles_share_tray_id(self):
        tray = render_tray(17, 8, np.random.default_rng(3))
        self.assertEqual(len(tray), 8)
        self.assertTrue(all(s.tray_id == 17 for s in tray))
        self.assertEqual([s.bundle_id for s in tray], list(range(8)))

    def test_dataset_splits_tray_disjoint(self):
        splits = build_dataset(seed=1, n_train_trays=4, n_val_trays=2,
                               n_test_trays=3)
        seen = set()
        for samples in splits.values():
            ids = tray_ids(samples)
            self.assertFalse(seen & ids)
            seen |= ids

    def test_dataset_sizes_and_labels(self):
        splits = build_dataset(seed=1, bundles_per_tray=4, n_train_trays=3,
                               n_val_trays=2, n_test_trays=2)
        self.assertEqual(len(splits["train"]), 12)
        self.assertEqual(len(splits["test_lighting_shift"]), 8)
        self.assertTrue(set(labels(splits["train"]).tolist()) <= set(range(5)))
        self.assertTrue(all(s.lighting == "warm_dim"
                            for s in splits["test_lighting_shift"]))

    def test_fibre_coverage_reasonable(self):
        s = render_bundle(2, np.random.default_rng(2))
        self.assertGreater(s.fibre_mask.mean(), 0.35)
        self.assertLess(s.fibre_mask.mean(), 0.95)


if __name__ == "__main__":
    unittest.main()
