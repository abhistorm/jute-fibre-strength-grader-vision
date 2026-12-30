import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jute_grader.baselines import (colour_rule_grade,  # noqa: E402
                                  naive_defect_count_grade)
from jute_grader.features import (FEATURE_NAMES, extract_features,  # noqa: E402
                                 feature_matrix, feature_vector)
from jute_grader.model import MLPGrader  # noqa: E402
from jute_grader.renderer import render_bundle, render_tray  # noqa: E402


class TestFeatures(unittest.TestCase):
    def test_feature_names_unique_and_complete(self):
        s = render_bundle(2, np.random.default_rng(0))
        feats = extract_features(s.image)
        self.assertEqual(set(feats), set(FEATURE_NAMES))
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))

    def test_feature_vector_shape_and_finite(self):
        s = render_bundle(1, np.random.default_rng(0))
        vec = feature_vector(s.image)
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(vec)))

    def test_chromaticity_sums_to_one(self):
        s = render_bundle(2, np.random.default_rng(0))
        f = extract_features(s.image)
        self.assertAlmostEqual(f["chroma_r"] + f["chroma_g"] + f["chroma_b"],
                               1.0, places=5)

    def test_defect_feature_tracks_true_fraction(self):
        est, true = [], []
        for grade in range(5):
            for seed in range(4):
                s = render_bundle(grade, np.random.default_rng(seed))
                est.append(extract_features(s.image)["defect_fraction"])
                true.append(s.true_defect_fraction)
        self.assertGreater(np.corrcoef(est, true)[0, 1], 0.7)

    def test_lustre_feature_higher_for_best_grade(self):
        best = np.mean([extract_features(
            render_bundle(0, np.random.default_rng(i)).image)["lustre_fraction"]
            for i in range(5)])
        worst = np.mean([extract_features(
            render_bundle(4, np.random.default_rng(i)).image)["lustre_fraction"]
            for i in range(5)])
        self.assertGreater(best, worst)

    def test_strand_width_feature_coarser_for_worst(self):
        best = np.mean([extract_features(
            render_bundle(0, np.random.default_rng(i)).image)["strand_width_est"]
            for i in range(5)])
        worst = np.mean([extract_features(
            render_bundle(4, np.random.default_rng(i)).image)["strand_width_est"]
            for i in range(5)])
        self.assertGreaterEqual(worst, best)

    def test_feature_matrix_shape(self):
        tray = render_tray(0, 6, np.random.default_rng(0))
        X = feature_matrix(tray)
        self.assertEqual(X.shape, (6, len(FEATURE_NAMES)))

    def test_baselines_return_valid_grades(self):
        for grade in range(5):
            s = render_bundle(grade, np.random.default_rng(grade))
            self.assertIn(colour_rule_grade(s.image), range(5))
            self.assertIn(naive_defect_count_grade(s.image), range(5))

    def test_colour_rule_orders_extremes(self):
        best = render_bundle(0, np.random.default_rng(1))
        worst = render_bundle(4, np.random.default_rng(1))
        self.assertLess(colour_rule_grade(best.image),
                        colour_rule_grade(worst.image))


class TestMLP(unittest.TestCase):
    def _toy(self, n=250, seed=0):
        rng = np.random.default_rng(seed)
        centres = rng.normal(0, 2.2, (5, 8))
        y = rng.integers(0, 5, n)
        X = centres[y] + rng.normal(0, 0.7, (n, 8))
        return X, y

    def test_gradient_check(self):
        rng = np.random.default_rng(0)
        X = rng.normal(0, 1, (12, 6)); y = rng.integers(0, 5, 12)
        model = MLPGrader(6, hidden=7, seed=1)
        model.mean_ = X.mean(axis=0); model.scale_ = X.std(axis=0) + 1e-9
        _, grads = model.loss_and_grads(X, y)
        params = [model.W1, model.b1, model.W2, model.b2]
        eps = 1e-6
        for param, grad in zip(params, grads):
            idx = tuple(rng.integers(0, s) for s in param.shape) \
                if param.ndim == 2 else (int(rng.integers(0, param.shape[0])),)
            original = param[idx]
            param[idx] = original + eps
            plus = model.loss(X, y)
            param[idx] = original - eps
            minus = model.loss(X, y)
            param[idx] = original
            numeric = (plus - minus) / (2 * eps)
            self.assertAlmostEqual(numeric, grad[idx], places=4)

    def test_predict_proba_rows_sum_to_one(self):
        X, y = self._toy()
        model = MLPGrader(8, seed=0).fit(X, y, epochs=5)
        probs = model.predict_proba(X[:10])
        np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-9)
        self.assertTrue(np.all(probs >= 0))

    def test_training_reduces_loss_and_learns(self):
        X, y = self._toy()
        model = MLPGrader(8, hidden=32, seed=0).fit(X, y, epochs=250)
        self.assertLess(model.history_[-1], model.history_[0])
        self.assertGreater((model.predict(X) == y).mean(), 0.9)

    def test_deterministic_with_same_seed(self):
        X, y = self._toy(n=80)
        a = MLPGrader(8, seed=4).fit(X, y, epochs=30)
        b = MLPGrader(8, seed=4).fit(X, y, epochs=30)
        np.testing.assert_allclose(a.W1, b.W1)

    def test_predict_shape_and_range(self):
        X, y = self._toy(n=50)
        model = MLPGrader(8, seed=0).fit(X, y, epochs=10)
        pred = model.predict(X)
        self.assertEqual(pred.shape, (50,))
        self.assertTrue(set(pred.tolist()) <= set(range(5)))


if __name__ == "__main__":
    unittest.main()
