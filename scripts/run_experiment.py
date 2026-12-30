"""Run the full experiment: build tray-disjoint synthetic dataset, train the
NumPy MLP, evaluate MLP + baselines on normal and lighting-shifted test
trays, and write results.json plus figures in docs/images/.

Usage:  PYTHONPATH=src python3 scripts/run_experiment.py
All data is synthetic (procedural renderer); see README honesty notes.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from jute_grader.baselines import (colour_rule_grade,  # noqa: E402
                                   naive_defect_count_grade, predict_baseline)
from jute_grader.dataset import build_dataset, labels, tray_ids  # noqa: E402
from jute_grader.evaluation import summarise  # noqa: E402
from jute_grader.features import FEATURE_NAMES, extract_features, feature_matrix  # noqa: E402
from jute_grader.model import MLPGrader  # noqa: E402
from jute_grader.renderer import GRADE_NAMES, render_bundle  # noqa: E402
from jute_grader.segmentation import mask_iou, segment_defects, segment_fibre  # noqa: E402

IMG = ROOT / "docs" / "images"


def fig_examples() -> None:
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
    for grade, ax in enumerate(axes):
        rng = np.random.default_rng(100 + grade)
        sample = render_bundle(grade, rng)
        ax.imshow(sample.image)
        ax.set_title(GRADE_NAMES[grade], fontsize=10)
        ax.axis("off")
    fig.suptitle("Synthetic jute bundles by grade (procedural renderer)", fontsize=12)
    fig.tight_layout()
    fig.savefig(IMG / "example_bundles_by_grade.png", dpi=130)
    plt.close(fig)


def fig_segmentation() -> dict:
    rng = np.random.default_rng(2024)
    sample = render_bundle(2, rng)
    mask = segment_fibre(sample.image)
    defects = segment_defects(sample.image, mask)
    overlay = sample.image.astype(float).copy()
    overlay[defects] = [230, 40, 40]
    edge = mask & ~np.roll(mask, 1, axis=0)
    overlay[edge] = [40, 220, 120]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    axes[0].imshow(sample.image); axes[0].set_title("Bundle (Grade 3)")
    axes[1].imshow(mask, cmap="gray"); axes[1].set_title("Fibre mask (Otsu+morphology)")
    axes[2].imshow(defects, cmap="Reds"); axes[2].set_title("Defect mask")
    axes[3].imshow(overlay.astype(np.uint8))
    axes[3].set_title("Overlay: defects red, mask edge green")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(IMG / "segmentation_overlay.png", dpi=130)
    plt.close(fig)
    return {"example_iou": mask_iou(mask, sample.fibre_mask)}


def fig_confusion(cm: np.ndarray, title: str, fname: str) -> None:
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks(range(5), [f"G{i+1}" for i in range(5)])
    ax.set_yticks(range(5), [f"G{i+1}" for i in range(5)])
    ax.set_xlabel("Predicted grade"); ax.set_ylabel("True grade")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(IMG / fname, dpi=130)
    plt.close(fig)


def fig_lighting(results: dict) -> None:
    methods = ["mlp", "colour_rule", "naive_defect_count"]
    labels_ = ["MLP grader", "Colour-rule baseline", "Naive defect-count"]
    normal = [results["test"][m]["accuracy"] for m in methods]
    shifted = [results["test_lighting_shift"][m]["accuracy"] for m in methods]
    x = np.arange(len(methods)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    b1 = ax.bar(x - w / 2, normal, w, label="Normal lighting test")
    b2 = ax.bar(x + w / 2, shifted, w, label="Warm/dim lighting-shift test")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.3f}", ha="center", fontsize=9)
    ax.set_xticks(x, labels_)
    ax.set_ylabel("Accuracy"); ax.set_ylim(0, 1.08)
    ax.set_title("Lighting-shift robustness (tray-disjoint test sets)")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(IMG / "lighting_shift_accuracy.png", dpi=130)
    plt.close(fig)


def main() -> int:
    t0 = time.time()
    IMG.mkdir(parents=True, exist_ok=True)
    splits = build_dataset(seed=42)
    for name, samples in splits.items():
        print(f"{name}: {len(samples)} bundles, {len(tray_ids(samples))} trays, "
              f"grade counts {np.bincount(labels(samples), minlength=5).tolist()}")
    assert not (tray_ids(splits["train"]) & tray_ids(splits["test"]))

    X = {k: feature_matrix(v) for k, v in splits.items()}
    y = {k: labels(v) for k, v in splits.items()}

    # Colour-jitter augmentation (disclosed): each training bundle also
    # contributes a copy under random illumination gains, so the MLP learns
    # some lighting invariance instead of memorising absolute brightness.
    # The jitter is generic (random per-channel gains), not the specific
    # warm/dim test transform. Baselines get no augmentation.
    from jute_grader.features import feature_vector
    aug_rng = np.random.default_rng(123)
    aug_rows = []
    for s in splits["train"]:
        base_gain = aug_rng.uniform(0.55, 1.10)
        gains = base_gain * aug_rng.uniform(0.78, 1.22, size=3)
        jittered = np.clip(s.image.astype(float) * gains +
                           aug_rng.uniform(-5, 8), 0, 255).astype(np.uint8)
        aug_rows.append(feature_vector(jittered))
    X_train = np.vstack([X["train"], np.array(aug_rows)])
    y_train = np.concatenate([y["train"], y["train"]])
    print(f"training rows with colour-jitter augmentation: {len(X_train)}")

    model = MLPGrader(n_features=len(FEATURE_NAMES), hidden=48, seed=3)
    model.fit(X_train, y_train, epochs=500, lr=0.01,
              X_val=X["val"], y_val=y["val"])
    print(f"MLP trained, final train loss {model.history_[-1]:.4f}, "
          f"epochs run {len(model.history_)}")

    results: dict = {
        "data": "100% synthetic procedural renderer; no real jute images",
        "seed": 42,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "split_trays": {k: len(tray_ids(v)) for k, v in splits.items()},
        "feature_names": FEATURE_NAMES,
        "train_loss_final": model.history_[-1],
        "training_augmentation": "one generic colour-jitter copy per training bundle (random per-channel gains); baselines unaugmented",
        "epochs_run": len(model.history_),
    }
    for split in ("val", "test", "test_lighting_shift"):
        results[split] = {
            "mlp": summarise(y[split], model.predict(X[split])),
            "colour_rule": summarise(
                y[split], predict_baseline(splits[split], colour_rule_grade)),
            "naive_defect_count": summarise(
                y[split], predict_baseline(splits[split], naive_defect_count_grade)),
        }

    # Segmentation quality + defect/width estimation error on test trays.
    ious, defect_err, width_true, width_est = [], [], [], []
    for s in splits["test"]:
        mask = segment_fibre(s.image)
        ious.append(mask_iou(mask, s.fibre_mask))
        feats = extract_features(s.image, mask)
        defect_err.append(abs(feats["defect_fraction"] - s.true_defect_fraction))
        width_true.append(s.true_strand_width)
        width_est.append(feats["strand_width_est"])
    results["segmentation_test"] = {
        "mean_iou": float(np.mean(ious)), "min_iou": float(np.min(ious)),
        "defect_fraction_mae": float(np.mean(defect_err)),
        "strand_width_corr": float(np.corrcoef(width_true, width_est)[0, 1]),
    }

    fig_examples()
    results["segmentation_example"] = fig_segmentation()
    fig_confusion(np.array(results["test"]["mlp"]["confusion_matrix"]),
                  "MLP confusion matrix - normal test", "confusion_matrix_test.png")
    fig_lighting(results)
    results["runtime_seconds"] = round(time.time() - t0, 2)

    out = ROOT / "results.json"
    out.write_text(json.dumps(results, indent=2))
    for split in ("test", "test_lighting_shift"):
        for method in ("mlp", "colour_rule", "naive_defect_count"):
            r = results[split][method]
            print(f"{split:22s} {method:20s} acc={r['accuracy']:.4f} "
                  f"macroF1={r['macro_f1']:.4f} gradeMAE={r['grade_mae']:.4f} "
                  f"within1={r['within_one_accuracy']:.4f}")
    print("segmentation:", results["segmentation_test"])
    print(f"Wrote {out} and figures in {IMG} in {results['runtime_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
