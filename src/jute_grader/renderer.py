"""Procedural synthetic jute fibre bundle tray renderer.

Every image is synthetic. A *tray* groups bundles that share a background
tint and illumination, so dataset splits can be made tray-disjoint (no tray
appears in two splits). A *bundle* is one rendered image: many near-vertical
fibre strands with grade-dependent colour, lustre (specular streaks),
root/defect patches and fineness (strand width).

Grades run 0 (best, bright golden, fine, lustrous, few defects) to
4 (worst, dull grey-brown, coarse, many root patches). The ordering mirrors
the qualitative direction of real jute grading (colour, lustre, fineness and
defect content all matter) but the numbers are invented for this synthetic
benchmark and must not be read as a real grading standard.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRADE_NAMES = ["Grade 1 (best)", "Grade 2", "Grade 3", "Grade 4", "Grade 5 (worst)"]
N_GRADES = 5
IMAGE_H, IMAGE_W = 96, 72

# base_rgb, lustre, defect_fraction_target, strand_width_px, colour_std
_GRADE_PARAMS = [
    ((214, 180, 106), 0.92, 0.02, 2.0, 7.0),
    ((200, 162, 94), 0.74, 0.05, 2.5, 8.0),
    ((180, 142, 86), 0.54, 0.10, 3.0, 9.0),
    ((156, 120, 76), 0.35, 0.17, 3.6, 10.0),
    ((130, 98, 66), 0.18, 0.26, 4.4, 11.0),
]


@dataclass
class BundleSample:
    image: np.ndarray          # uint8 HxWx3
    fibre_mask: np.ndarray     # bool HxW, ground-truth fibre pixels
    defect_mask: np.ndarray    # bool HxW, ground-truth defect pixels (subset)
    grade: int
    tray_id: int
    bundle_id: int
    true_defect_fraction: float
    true_strand_width: float
    lighting: str = "normal"


def grade_parameters(grade: int) -> dict:
    if not 0 <= grade < N_GRADES:
        raise ValueError(f"grade must be in [0,{N_GRADES}), got {grade}")
    base, lustre, defect, width, std = _GRADE_PARAMS[grade]
    return {"base_rgb": np.array(base, dtype=float), "lustre": lustre,
            "defect_fraction": defect, "strand_width": width, "colour_std": std}


def _apply_lighting(img: np.ndarray, gains: np.ndarray, offset: float) -> np.ndarray:
    return np.clip(img * gains + offset, 0, 255)


def render_bundle(grade: int, rng: np.random.Generator, tray_id: int = 0,
                  bundle_id: int = 0, lighting: str = "normal",
                  tray_tint: np.ndarray | None = None,
                  tray_gain: float = 1.0) -> BundleSample:
    """Render one synthetic jute bundle image with ground-truth masks."""
    p = grade_parameters(grade)
    h, w = IMAGE_H, IMAGE_W
    if tray_tint is None:
        tray_tint = np.array([38.0, 52.0, 54.0])
    # Per-bundle jitter: neighbouring grades overlap, so grading is not trivial.
    # Correlated brightness jitter (independent per-channel jitter would
    # produce pink/green strands); a little per-channel noise on top.
    base = (p["base_rgb"] + rng.normal(0, 9.0) * np.array([1.0, 0.85, 0.6])
            + rng.normal(0, 3.0, size=3))
    lustre = float(np.clip(p["lustre"] + rng.normal(0, 0.09), 0.0, 1.0))
    defect_target = float(np.clip(p["defect_fraction"] * rng.lognormal(0, 0.35), 0.0, 0.6))
    strand_w = float(max(1.2, p["strand_width"] + rng.normal(0, 0.35)))

    img = np.tile(tray_tint, (h, w, 1)).astype(float)
    img += rng.normal(0, 3.0, size=(h, w, 1))
    fibre_mask = np.zeros((h, w), dtype=bool)
    defect_mask = np.zeros((h, w), dtype=bool)

    rows = np.arange(h)
    gap = max(1.0, strand_w * 0.55)
    x = rng.uniform(0, gap)
    strand_index = 0
    while x < w:
        width_px = max(1, int(round(strand_w + rng.normal(0, 0.4))))
        phase = rng.uniform(0, 2 * np.pi)
        amp = rng.uniform(0.4, 1.6)
        centre = x + amp * np.sin(2 * np.pi * rows / rng.uniform(40, 90) + phase)
        strand_tint = (base * rng.normal(1.0, p["colour_std"] / 140.0)
                       + rng.normal(0, 3.0, size=3))
        # Slight vertical shading along the strand.
        shade = 1.0 + 0.06 * np.sin(2 * np.pi * rows / h + phase)
        for dx in range(width_px):
            cols = np.round(centre + dx - width_px / 2).astype(int)
            valid = (cols >= 0) & (cols < w)
            edge = 0.82 if dx in (0, width_px - 1) and width_px > 2 else 1.0
            colour = strand_tint[None, :] * shade[:, None] * edge
            # Lustre: a bright specular streak near the strand centre.
            if dx == width_px // 2:
                colour = colour + lustre * np.array([46.0, 42.0, 30.0])[None, :]
            img[rows[valid], cols[valid]] = colour[valid] + rng.normal(
                0, 4.0, size=(int(valid.sum()), 1))
            fibre_mask[rows[valid], cols[valid]] = True
        x += width_px + gap + rng.uniform(0, 1.2)
        strand_index += 1

    # Root / defect patches: dark brown ellipses over the fibre.
    fibre_px = max(1, int(fibre_mask.sum()))
    target_px = defect_target * fibre_px
    painted = 0
    yy, xx = np.mgrid[0:h, 0:w]
    guard = 0
    while painted < target_px and guard < 60:
        guard += 1
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        ry, rx = rng.uniform(3, 9), rng.uniform(2, 6)
        ellipse = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1.0
        patch = ellipse & fibre_mask & ~defect_mask
        if patch.sum() == 0:
            continue
        dark = np.array([82.0, 70.0, 58.0])  # grey-brown root patch, low warmth + rng.normal(0, 6.0, size=3)
        img[patch] = dark + rng.normal(0, 5.0, size=(int(patch.sum()), 1))
        defect_mask |= patch
        painted += int(patch.sum())

    # Sparse dark speckles (bark bits), more in worse grades.
    n_speck = int(rng.poisson(4 + 26 * defect_target))
    if n_speck:
        sy = rng.integers(0, h, n_speck); sx = rng.integers(0, w, n_speck)
        on_fibre = fibre_mask[sy, sx]
        img[sy[on_fibre], sx[on_fibre]] *= 0.45
        defect_mask[sy[on_fibre], sx[on_fibre]] = True

    # Gentle vignette, then illumination.
    vy = np.linspace(-1, 1, h)[:, None]; vx = np.linspace(-1, 1, w)[None, :]
    img *= (1.0 - 0.08 * (vy ** 2 + vx ** 2))[..., None]
    if lighting == "normal":
        gains = np.array([tray_gain, tray_gain, tray_gain])
        img = _apply_lighting(img, gains, 0.0)
    elif lighting == "warm_dim":
        # Lighting shift: dimmer and much warmer (blue channel suppressed).
        img = _apply_lighting(img, np.array([0.74, 0.63, 0.46]) * tray_gain, 4.0)
    elif lighting == "cool_bright":
        img = _apply_lighting(img, np.array([0.95, 1.05, 1.22]) * tray_gain, 6.0)
    else:
        raise ValueError(f"unknown lighting {lighting!r}")

    return BundleSample(
        image=np.clip(np.round(img), 0, 255).astype(np.uint8),
        fibre_mask=fibre_mask, defect_mask=defect_mask, grade=grade,
        tray_id=tray_id, bundle_id=bundle_id,
        true_defect_fraction=float(defect_mask.sum() / fibre_px),
        true_strand_width=strand_w, lighting=lighting)


def render_tray(tray_id: int, n_bundles: int, rng: np.random.Generator,
                lighting: str = "normal") -> list[BundleSample]:
    """Render a tray: bundles sharing background tint and illumination gain."""
    tint = np.array([38.0, 52.0, 54.0]) + rng.normal(0, 5.0, size=3)
    gain = float(rng.uniform(0.92, 1.08))
    grades = rng.integers(0, N_GRADES, size=n_bundles)
    return [render_bundle(int(g), rng, tray_id=tray_id, bundle_id=i,
                          lighting=lighting, tray_tint=tint, tray_gain=gain)
            for i, g in enumerate(grades)]
