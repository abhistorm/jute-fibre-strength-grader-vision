import contextlib
import io
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from jute_grader.cli import main as cli_main  # noqa: E402
from jute_grader.evaluation import (accuracy, confusion_matrix, grade_mae,  # noqa: E402
                                   macro_f1, per_grade_accuracy, summarise,
                                   within_one_accuracy)


class TestEvaluation(unittest.TestCase):
    def test_accuracy_perfect_and_zero(self):
        self.assertEqual(accuracy([0, 1, 2], [0, 1, 2]), 1.0)
        self.assertEqual(accuracy([0, 1], [1, 0]), 0.0)

    def test_confusion_matrix_counts(self):
        cm = confusion_matrix([0, 0, 1, 4], [0, 1, 1, 4])
        self.assertEqual(cm[0, 0], 1)
        self.assertEqual(cm[0, 1], 1)
        self.assertEqual(cm[4, 4], 1)
        self.assertEqual(cm.sum(), 4)

    def test_macro_f1_perfect(self):
        y = [0, 1, 2, 3, 4] * 4
        self.assertAlmostEqual(macro_f1(y, y), 1.0)

    def test_macro_f1_penalises_missing_class(self):
        y_true = [0, 1, 2, 3, 4] * 4
        y_pred = [0, 1, 2, 3, 3] * 4
        self.assertLess(macro_f1(y_true, y_pred), 0.9)

    def test_grade_mae(self):
        self.assertAlmostEqual(grade_mae([0, 4], [1, 2]), 1.5)
        self.assertEqual(grade_mae([2, 2], [2, 2]), 0.0)

    def test_within_one(self):
        self.assertAlmostEqual(within_one_accuracy([0, 2, 4], [1, 2, 2]),
                               2 / 3)

    def test_per_grade_accuracy(self):
        accs = per_grade_accuracy([0, 0, 1, 1], [0, 1, 1, 1], n_classes=2)
        self.assertEqual(accs, [0.5, 1.0])

    def test_summarise_keys(self):
        out = summarise([0, 1, 2], [0, 2, 2])
        for key in ("n", "accuracy", "macro_f1", "grade_mae",
                    "within_one_accuracy", "per_grade_accuracy",
                    "confusion_matrix"):
            self.assertIn(key, out)
        self.assertEqual(out["n"], 3)


class TestCLI(unittest.TestCase):
    def _run(self, argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli_main(argv)
        return code, json.loads(buf.getvalue())

    def test_cli_demo_default(self):
        code, report = self._run(["--grade", "1", "--seed", "7"])
        self.assertEqual(code, 0)
        self.assertEqual(report["true_grade"], 1)
        self.assertIn(report["colour_rule_grade"], range(5))
        self.assertGreater(report["segmentation_iou_vs_ground_truth"], 0.5)
        self.assertIn("features", report)

    def test_cli_lighting_shift(self):
        code, report = self._run(["--grade", "4", "--seed", "2",
                                  "--lighting", "warm_dim"])
        self.assertEqual(code, 0)
        self.assertEqual(report["lighting"], "warm_dim")

    def test_cli_rejects_bad_grade(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                cli_main(["--grade", "9"])


if __name__ == "__main__":
    unittest.main()
