import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jute_grader.renderer import render_bundle  # noqa: E402
from jute_grader.segmentation import (closing, component_sizes,  # noqa: E402
                                      connected_components, dilate, erode,
                                      mask_iou, opening, otsu_threshold,
                                      rgb_to_hsv, segment_defects, segment_fibre)


class TestSegmentation(unittest.TestCase):
    def test_hsv_pure_red(self):
        hsv = rgb_to_hsv(np.array([[[255, 0, 0]]], dtype=np.uint8))
        self.assertAlmostEqual(hsv[0, 0, 0], 0.0, places=5)
        self.assertAlmostEqual(hsv[0, 0, 1], 1.0, places=5)
        self.assertAlmostEqual(hsv[0, 0, 2], 1.0, places=5)

    def test_hsv_grey_has_zero_saturation(self):
        hsv = rgb_to_hsv(np.array([[[128, 128, 128]]], dtype=np.uint8))
        self.assertAlmostEqual(hsv[0, 0, 1], 0.0, places=5)

    def test_hsv_green_hue(self):
        hsv = rgb_to_hsv(np.array([[[0, 255, 0]]], dtype=np.uint8))
        self.assertAlmostEqual(hsv[0, 0, 0], 120.0, places=4)

    def test_otsu_separates_bimodal(self):
        rng = np.random.default_rng(0)
        values = np.concatenate([rng.normal(20, 3, 500), rng.normal(180, 5, 500)])
        thr = otsu_threshold(values)
        self.assertGreater(thr, 25)
        self.assertLess(thr, 160)

    def test_erode_shrinks_block(self):
        mask = np.zeros((7, 7), bool); mask[2:5, 2:5] = True
        self.assertEqual(erode(mask).sum(), 1)

    def test_dilate_grows_point(self):
        mask = np.zeros((7, 7), bool); mask[3, 3] = True
        self.assertEqual(dilate(mask).sum(), 5)  # cross structuring element

    def test_opening_removes_single_pixel(self):
        mask = np.zeros((9, 9), bool); mask[4, 4] = True; mask[1:4, 1:4] = True
        opened = opening(mask)
        self.assertFalse(opened[4, 4])
        self.assertTrue(opened[2, 2])

    def test_closing_fills_single_hole(self):
        mask = np.ones((7, 7), bool); mask[3, 3] = False
        self.assertTrue(closing(mask)[3, 3])

    def test_connected_components_two_blobs(self):
        mask = np.zeros((10, 10), bool)
        mask[1:3, 1:3] = True; mask[7:9, 7:9] = True
        labels, count = connected_components(mask)
        self.assertEqual(count, 2)
        self.assertEqual(sorted(component_sizes(mask).tolist()), [4, 4])
        self.assertNotEqual(labels[1, 1], labels[7, 7])

    def test_connected_components_diagonal_not_connected(self):
        mask = np.zeros((3, 3), bool); mask[0, 0] = True; mask[1, 1] = True
        _, count = connected_components(mask)
        self.assertEqual(count, 2)  # 4-connectivity

    def test_connected_components_empty(self):
        labels, count = connected_components(np.zeros((4, 4), bool))
        self.assertEqual(count, 0)
        self.assertEqual(component_sizes(np.zeros((4, 4), bool)).size, 0)

    def test_connected_components_u_shape_one(self):
        mask = np.zeros((5, 5), bool)
        mask[:, 0] = True; mask[:, 4] = True; mask[4, :] = True
        _, count = connected_components(mask)
        self.assertEqual(count, 1)

    def test_mask_iou_identical_and_disjoint(self):
        a = np.zeros((4, 4), bool); a[:2] = True
        b = np.zeros((4, 4), bool); b[2:] = True
        self.assertEqual(mask_iou(a, a), 1.0)
        self.assertEqual(mask_iou(a, b), 0.0)
        self.assertEqual(mask_iou(np.zeros((2, 2), bool),
                                  np.zeros((2, 2), bool)), 1.0)

    def test_segment_fibre_iou_on_rendered_bundles(self):
        ious = []
        for grade in range(5):
            s = render_bundle(grade, np.random.default_rng(grade))
            ious.append(mask_iou(segment_fibre(s.image), s.fibre_mask))
        self.assertGreater(np.mean(ious), 0.75)

    def test_segment_fibre_iou_under_lighting_shift(self):
        s = render_bundle(2, np.random.default_rng(4), lighting="warm_dim")
        self.assertGreater(mask_iou(segment_fibre(s.image), s.fibre_mask), 0.65)

    def test_segment_defects_subset_and_fraction_order(self):
        best = render_bundle(0, np.random.default_rng(3))
        worst = render_bundle(4, np.random.default_rng(3))
        fracs = []
        for s in (best, worst):
            mask = segment_fibre(s.image)
            defects = segment_defects(s.image, mask)
            self.assertTrue(np.all(defects <= mask))
            fracs.append(defects.sum() / mask.sum())
        self.assertGreater(fracs[1], fracs[0])

    def test_segment_defects_empty_mask(self):
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        out = segment_defects(img, np.zeros((10, 10), bool))
        self.assertEqual(out.sum(), 0)


if __name__ == "__main__":
    unittest.main()
