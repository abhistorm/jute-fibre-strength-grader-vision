"""Tray-disjoint dataset construction.

Bundles on one tray share background tint and illumination, so splitting by
bundle would leak tray identity. Splits are therefore made by tray id:
train / validation / test trays are disjoint, and the lighting-shift test
set uses its own fresh trays rendered under warm, dim light.
"""
from __future__ import annotations

import numpy as np

from .renderer import render_tray


def build_dataset(seed: int = 42, bundles_per_tray: int = 8,
                  n_train_trays: int = 60, n_val_trays: int = 15,
                  n_test_trays: int = 20) -> dict[str, list]:
    rng = np.random.default_rng(seed)
    splits: dict[str, list] = {}
    tray_id = 0
    for name, n_trays, lighting in [
            ("train", n_train_trays, "normal"),
            ("val", n_val_trays, "normal"),
            ("test", n_test_trays, "normal"),
            ("test_lighting_shift", n_test_trays, "warm_dim")]:
        samples = []
        for _ in range(n_trays):
            samples.extend(render_tray(tray_id, bundles_per_tray, rng,
                                       lighting=lighting))
            tray_id += 1
        splits[name] = samples
    return splits


def labels(samples) -> np.ndarray:
    return np.array([s.grade for s in samples], dtype=int)


def tray_ids(samples) -> set[int]:
    return {s.tray_id for s in samples}
