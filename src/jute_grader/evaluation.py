"""Classification and segmentation metrics, implemented from scratch."""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true, y_pred, n_classes: int = 5) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(np.asarray(y_true, dtype=int), np.asarray(y_pred, dtype=int)):
        cm[t, p] += 1
    return cm


def accuracy(y_true, y_pred) -> float:
    return float((np.asarray(y_true) == np.asarray(y_pred)).mean())


def macro_f1(y_true, y_pred, n_classes: int = 5) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes).astype(float)
    f1s = []
    for c in range(n_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1s.append(2 * precision * recall / (precision + recall)
                   if precision + recall > 0 else 0.0)
    return float(np.mean(f1s))


def grade_mae(y_true, y_pred) -> float:
    """Mean absolute error in grade steps (ordinal-aware)."""
    return float(np.abs(np.asarray(y_true, dtype=float) -
                        np.asarray(y_pred, dtype=float)).mean())


def within_one_accuracy(y_true, y_pred) -> float:
    return float((np.abs(np.asarray(y_true, dtype=int) -
                         np.asarray(y_pred, dtype=int)) <= 1).mean())


def per_grade_accuracy(y_true, y_pred, n_classes: int = 5) -> list[float]:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    return [float(cm[c, c] / cm[c].sum()) if cm[c].sum() else 0.0
            for c in range(n_classes)]


def summarise(y_true, y_pred, n_classes: int = 5) -> dict:
    return {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, n_classes),
        "grade_mae": grade_mae(y_true, y_pred),
        "within_one_accuracy": within_one_accuracy(y_true, y_pred),
        "per_grade_accuracy": per_grade_accuracy(y_true, y_pred, n_classes),
        "confusion_matrix": confusion_matrix(y_true, y_pred, n_classes).tolist(),
    }
