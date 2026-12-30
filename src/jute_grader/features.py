"""Per-bundle feature extraction from a segmented jute image.

Features are deliberately lighting-robust where possible: chromaticity
(channel shares), channel ratios, and quantities relative to the bundle's
own median brightness, alongside texture (gradient) and fineness
(horizontal run-length = strand width) descriptors.
"""
from __future__ import annotations

import numpy as np

from .segmentation import connected_components, rgb_to_hsv, segment_defects, segment_fibre

FEATURE_NAMES = [
    "coverage", "chroma_r", "chroma_g", "chroma_b", "ratio_r_g", "ratio_r_b",
    "hue_mean", "sat_mean", "val_mean", "val_std", "val_p10_rel", "val_p90_rel",
    "defect_fraction", "lustre_fraction", "dark_fraction",
    "grad_mag_mean", "grad_mag_std", "grad_anisotropy", "texture_entropy",
    "strand_width_est", "strand_width_std", "components_per_kpx",
    "component_size_mean", "colour_std_rel",
]


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Horizontal run lengths of True pixels, row by row."""
    runs = []
    for row in mask:
        padded = np.concatenate([[False], row, [False]])
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]
        runs.extend((ends - starts).tolist())
    return np.array(runs, dtype=float)


def _entropy(values: np.ndarray, bins: int = 16) -> float:
    hist, _ = np.histogram(values, bins=bins, range=(0.0, 1.0))
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def extract_features(image: np.ndarray, fibre_mask: np.ndarray | None = None) -> dict:
    img = np.asarray(image, dtype=float)
    if fibre_mask is None:
        fibre_mask = segment_fibre(image)
    defect_mask = segment_defects(image, fibre_mask)
    if fibre_mask.sum() < 10:  # degenerate: fall back to whole image
        fibre_mask = np.ones(img.shape[:2], dtype=bool)
    px = img[fibre_mask]
    brightness = img.mean(axis=-1)
    b_px = brightness[fibre_mask]
    median_b = max(np.median(b_px), 1e-6)
    channel_sum = px.sum(axis=1, keepdims=True)
    chroma = (px / np.maximum(channel_sum, 1e-6)).mean(axis=0)
    hsv = rgb_to_hsv(image)[fibre_mask]
    mean_rgb = px.mean(axis=0)

    gy, gx = np.gradient(brightness / 255.0)
    grad_mag = np.hypot(gx, gy)[fibre_mask]
    # Strands run vertically, so horizontal gradients dominate; the ratio
    # captures strand fineness/texture direction.
    anisotropy = float(np.abs(gx[fibre_mask]).mean() /
                       (np.abs(gy[fibre_mask]).mean() + 1e-9))

    runs = _run_lengths(fibre_mask)
    runs = runs[(runs >= 1) & (runs <= 12)] if runs.size else np.array([0.0])
    labels, n_comp = connected_components(fibre_mask[::2, ::2])
    sizes = np.bincount(labels.ravel())[1:] if n_comp else np.array([0])

    feats = {
        "coverage": float(fibre_mask.mean()),
        "chroma_r": float(chroma[0]), "chroma_g": float(chroma[1]),
        "chroma_b": float(chroma[2]),
        "ratio_r_g": float(mean_rgb[0] / max(mean_rgb[1], 1e-6)),
        "ratio_r_b": float(mean_rgb[0] / max(mean_rgb[2], 1e-6)),
        "hue_mean": float(hsv[:, 0].mean() / 360.0),
        "sat_mean": float(hsv[:, 1].mean()),
        "val_mean": float(hsv[:, 2].mean()),
        "val_std": float(hsv[:, 2].std()),
        "val_p10_rel": float(np.percentile(b_px, 10) / median_b),
        "val_p90_rel": float(np.percentile(b_px, 90) / median_b),
        "defect_fraction": float(defect_mask.sum() / fibre_mask.sum()),
        # Lustre: share of fibre pixels in the bright specular range.
        # (A median-relative version inverts: defects depress the median of
        # poor grades, making their weak streaks look relatively bright.)
        "lustre_fraction": float((b_px > 0.56 * 255).mean()),
        "dark_fraction": float((b_px < 0.62 * median_b).mean()),
        "grad_mag_mean": float(grad_mag.mean()),
        "grad_mag_std": float(grad_mag.std()),
        "grad_anisotropy": anisotropy,
        "texture_entropy": _entropy(b_px / 255.0),
        "strand_width_est": float(np.median(runs)) if runs.size else 0.0,
        "strand_width_std": float(runs.std()) if runs.size else 0.0,
        "components_per_kpx": float(n_comp / max(fibre_mask.sum() / 1000.0, 1e-6)),
        "component_size_mean": float(sizes.mean()),
        "colour_std_rel": float(px.std(axis=0).mean() / max(mean_rgb.mean(), 1e-6)),
    }
    return feats


def feature_vector(image: np.ndarray, fibre_mask: np.ndarray | None = None) -> np.ndarray:
    feats = extract_features(image, fibre_mask)
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=float)


def feature_matrix(samples) -> np.ndarray:
    return np.stack([feature_vector(s.image) for s in samples])
