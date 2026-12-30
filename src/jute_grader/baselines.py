"""Two honest baselines the MLP must beat.

1. Colour-rule grader: absolute mean fibre brightness thresholds (the kind of
   rule a quick prototype would use). It has no lighting normalisation, so it
   is expected to degrade under the warm/dim lighting shift.
2. Naive threshold counting: grade from the dark-defect pixel fraction alone,
   ignoring colour, lustre and fineness.
"""
from __future__ import annotations

import numpy as np

from .segmentation import segment_defects, segment_fibre


def colour_rule_grade(image: np.ndarray) -> int:
    img = np.asarray(image, dtype=float)
    mask = segment_fibre(image)
    if mask.sum() < 10:
        return 2
    brightness = img[mask].mean()
    # Thresholds sit between the renderer's grade base brightnesses.
    for grade, thr in enumerate([149.0, 128.0, 109.0, 91.0]):
        if brightness >= thr:
            return grade
    return 4


def naive_defect_count_grade(image: np.ndarray) -> int:
    mask = segment_fibre(image)
    if mask.sum() < 10:
        return 2
    defects = segment_defects(image, mask)
    frac = defects.sum() / mask.sum()
    for grade, thr in enumerate([0.035, 0.075, 0.135, 0.21]):
        if frac <= thr:
            return grade
    return 4


def predict_baseline(samples, fn) -> np.ndarray:
    return np.array([fn(s.image) for s in samples], dtype=int)
