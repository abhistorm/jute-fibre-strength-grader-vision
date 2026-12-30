"""From-scratch segmentation in NumPy: colour conversion, Otsu thresholding,
binary morphology and connected components. No OpenCV / scikit-image."""
from __future__ import annotations

import numpy as np


def rgb_to_hsv(image: np.ndarray) -> np.ndarray:
    """Convert uint8/float RGB (HxWx3, 0-255) to HSV with H in [0,360), S,V in [0,1]."""
    rgb = np.asarray(image, dtype=float) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(axis=-1); mn = rgb.min(axis=-1)
    diff = np.maximum(mx - mn, 1e-9)  # safe divisor; hue forced 0 where flat
    hue = np.zeros_like(mx)
    nz = diff > 1e-9
    idx = nz & (mx == r); hue[idx] = (60 * ((g - b) / diff) + 360)[idx] % 360
    idx = nz & (mx == g); hue[idx] = (60 * ((b - r) / diff) + 120)[idx]
    idx = nz & (mx == b); hue[idx] = (60 * ((r - g) / diff) + 240)[idx]
    sat = np.where(mx > 1e-9, diff / np.maximum(mx, 1e-9), 0.0)
    return np.stack([hue, sat, mx], axis=-1)


def otsu_threshold(values: np.ndarray, bins: int = 64) -> float:
    """Otsu threshold maximising between-class variance (from scratch)."""
    v = np.asarray(values, dtype=float).ravel()
    hist, edges = np.histogram(v, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    hist = hist.astype(float)
    weight_bg = np.cumsum(hist)
    weight_fg = np.cumsum(hist[::-1])[::-1]
    mean_bg = np.cumsum(hist * centres) / np.maximum(weight_bg, 1e-9)
    total_mean = (hist * centres).sum() / max(hist.sum(), 1e-9)
    mean_fg = (total_mean * hist.sum() - np.cumsum(hist * centres)) / np.maximum(weight_fg, 1e-9)
    between = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
    between[weight_bg == 0] = -1
    between[weight_fg == 0] = -1
    return float(centres[int(np.argmax(between))])


def _shift(mask: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(mask)
    h, w = mask.shape
    ys = slice(max(0, dy), h + min(0, dy)); xs = slice(max(0, dx), w + min(0, dx))
    yt = slice(max(0, -dy), h + min(0, -dy)); xt = slice(max(0, -dx), w + min(0, -dx))
    out[ys, xs] = mask[yt, xt]
    return out


def erode(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out &= _shift(m, dy, dx)
    return out


def dilate(mask: np.ndarray) -> np.ndarray:
    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out |= _shift(m, dy, dx)
    return out


def opening(mask: np.ndarray) -> np.ndarray:
    return dilate(erode(mask))


def closing(mask: np.ndarray) -> np.ndarray:
    return erode(dilate(mask))


def connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Two-pass union-find labelling, 4-connectivity. Returns (labels, count);
    background is 0, components are 1..count."""
    m = np.asarray(mask, dtype=bool)
    h, w = m.shape
    labels = np.zeros((h, w), dtype=int)
    parent: list[int] = [0]

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    next_label = 1
    for y in range(h):
        for x in range(w):
            if not m[y, x]:
                continue
            neighbours = []
            if y > 0 and labels[y - 1, x]:
                neighbours.append(labels[y - 1, x])
            if x > 0 and labels[y, x - 1]:
                neighbours.append(labels[y, x - 1])
            if not neighbours:
                labels[y, x] = next_label
                parent.append(next_label)
                next_label += 1
            else:
                labels[y, x] = min(neighbours)
                for n in neighbours:
                    union(int(labels[y, x]), int(n))
    roots = {}
    out = np.zeros_like(labels)
    count = 0
    for y in range(h):
        for x in range(w):
            if labels[y, x]:
                root = find(int(labels[y, x]))
                if root not in roots:
                    count += 1
                    roots[root] = count
                out[y, x] = roots[root]
    return out, count


def component_sizes(mask: np.ndarray) -> np.ndarray:
    labels, count = connected_components(mask)
    if count == 0:
        return np.array([], dtype=int)
    return np.bincount(labels.ravel())[1:]


def fill_holes(mask: np.ndarray, image: np.ndarray | None = None) -> np.ndarray:
    """Fill enclosed holes in the mask.

    Defect patches are grey-brown, so the warm-colour threshold leaves them
    as holes inside the fibre mask. Wavy strands also enclose pockets of
    tray background, so when the image is given only holes whose mean colour
    looks like a defect patch (warm-ish grey-brown, mean R-B > 12) are
    filled; cool tray pockets (R-B < 0) are left alone.
    """
    m = np.asarray(mask, dtype=bool)
    labels, count = connected_components(~m)
    if count == 0:
        return m
    border = set(np.unique(np.concatenate(
        [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])).tolist())
    candidates = [c for c in range(1, count + 1) if c not in border]
    if image is not None and candidates:
        img = np.asarray(image, dtype=float)
        warm = (img[..., 0] - img[..., 2]).ravel()
        sums = np.bincount(labels.ravel(), weights=warm, minlength=count + 1)
        sizes = np.bincount(labels.ravel(), minlength=count + 1)
        candidates = [c for c in candidates
                      if sizes[c] > 0 and sums[c] / sizes[c] > 12.0]
    holes = np.isin(labels, candidates)
    return m | holes


def segment_fibre(image: np.ndarray) -> np.ndarray:
    """Segment warm-toned fibre from the cool tray background.

    Score is the red-minus-blue channel difference (fibre is warm, tray is
    teal-grey), thresholded with Otsu, then cleaned with closing + opening.
    Red-minus-blue survives warm/dim lighting shifts far better than an
    absolute brightness threshold.
    """
    img = np.asarray(image, dtype=float)
    score = img[..., 0] - img[..., 2]
    # Otsu on R-B, clipped to a physically sensible warm/cool band: the
    # unclipped Otsu cut can sit above grey-brown defect patches (R-B ~24)
    # and punch them out of the fibre mask.
    thr = float(np.clip(otsu_threshold(score), 8.0, 16.0))
    mask = score > thr
    # NOTE: no opening/closing here. Fine (best-grade) strands are ~2 px
    # wide: opening would erase them and closing would bridge the gaps
    # between strands, both in a grade-dependent way. Morphology helpers
    # above are used for defect cleanup instead.
    # Drop specks smaller than 12 px.
    labels, count = connected_components(mask[::2, ::2])
    if count:
        sizes = np.bincount(labels.ravel())
        small = np.isin(labels, np.where(sizes < 3)[0])
        drop = np.zeros_like(mask)
        drop[::2, ::2] = small
        mask &= ~dilate(drop)
    return fill_holes(mask, image)


def segment_defects(image: np.ndarray, fibre_mask: np.ndarray) -> np.ndarray:
    """Dark root/defect patches inside the fibre mask, relative to the
    bundle's own median fibre brightness (lighting-robust by construction)."""
    img = np.asarray(image, dtype=float)
    brightness = img.mean(axis=-1)
    if fibre_mask.sum() == 0:
        return np.zeros_like(fibre_mask)
    median = np.median(brightness[fibre_mask])
    warm = img[..., 0] - img[..., 2]
    defects = fibre_mask & (brightness < 0.95 * median) & (warm < 40.0)
    # Keep patch interiors; drop isolated speckle noise via opening union.
    return opening(defects) | (defects & erode(dilate(defects)))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=bool); b = np.asarray(b, dtype=bool)
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)
