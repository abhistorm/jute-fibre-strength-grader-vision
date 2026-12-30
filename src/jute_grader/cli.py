"""Command-line demo: render a synthetic bundle, segment it, extract
features and grade it with both baselines (and optionally a quick MLP)."""
from __future__ import annotations

import argparse
import json

import numpy as np

from .baselines import colour_rule_grade, naive_defect_count_grade
from .features import extract_features
from .renderer import GRADE_NAMES, render_bundle
from .segmentation import mask_iou, segment_defects, segment_fibre


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="jute-grader",
        description="Grade a synthetic jute fibre bundle image (synthetic data only).")
    parser.add_argument("--grade", type=int, default=1, choices=range(5),
                        help="true grade to render, 0=best .. 4=worst")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--lighting", default="normal",
                        choices=["normal", "warm_dim", "cool_bright"])
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    sample = render_bundle(args.grade, rng, lighting=args.lighting)
    mask = segment_fibre(sample.image)
    defects = segment_defects(sample.image, mask)
    feats = extract_features(sample.image, mask)
    report = {
        "true_grade": args.grade,
        "true_grade_name": GRADE_NAMES[args.grade],
        "lighting": args.lighting,
        "colour_rule_grade": colour_rule_grade(sample.image),
        "naive_defect_count_grade": naive_defect_count_grade(sample.image),
        "segmentation_iou_vs_ground_truth": round(mask_iou(mask, sample.fibre_mask), 4),
        "true_defect_fraction": round(sample.true_defect_fraction, 4),
        "estimated_defect_fraction": round(
            float(defects.sum() / max(mask.sum(), 1)), 4),
        "features": {k: round(v, 4) for k, v in feats.items()},
        "note": "Synthetic bundle rendered procedurally; not a real jute sample.",
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
