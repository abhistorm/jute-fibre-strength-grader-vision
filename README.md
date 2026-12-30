# Jute Fibre Strength Grader — Vision Pipeline from Scratch

Grade jute fibre bundles into 5 quality grades from tray images, using only
NumPy: a procedural synthetic renderer, from-scratch segmentation
(colour-space thresholding, Otsu, binary morphology, connected components),
hand-designed per-bundle features (colour, lustre, defect fraction, strand
fineness/texture), and a NumPy MLP grader trained with analytic backprop and
Adam. No OpenCV, no scikit-learn, no PyTorch.

![Synthetic jute bundles by grade](docs/images/example_bundles_by_grade.png)

## Honesty first: the data is synthetic

There are **no real jute photographs in this project**. Every image is drawn
by the procedural renderer in `src/jute_grader/renderer.py`: near-vertical
fibre strands on a cool-toned tray, with grade-dependent base colour, lustre
(specular streaks), grey-brown root/defect patches, and strand width
(fineness). Grade 1 is bright golden, fine, lustrous and nearly defect-free;
Grade 5 is dull, coarse and heavily patched. That ordering mirrors the
qualitative direction of real jute grading (colour, lustre, fineness and
defect content all matter, and they correlate with fibre strength), but the
parameter values are invented for this benchmark — **this is not a real
grading standard and the accuracies below say nothing about performance on
real jute**. What the project does demonstrate is a complete, tested,
from-scratch CV pipeline with honest baselines and a lighting-robustness
evaluation. Per-bundle jitter makes neighbouring grades overlap, so the task
is not trivially separable.

## Results (exact, from `results.json`, seed 42)

Dataset: tray-disjoint splits (bundles on one tray share background tint and
illumination, so splitting by bundle would leak). Train 480 bundles / 60
trays, validation 120 / 15, test 160 / 20, plus a separate lighting-shift
test set of 160 bundles / 20 fresh trays rendered under warm, dim light
(channel gains 0.74 / 0.63 / 0.46). The MLP additionally trains on one
generic colour-jitter copy of each training bundle (random per-channel
gains — not the specific test transform); the baselines are unaugmented.

### Normal-lighting test (160 bundles)

| Method | Accuracy | Macro-F1 | Grade MAE | Within-1-grade |
|---|---|---|---|---|
| **MLP grader (this project)** | **0.9062** | **0.9035** | **0.1250** | 0.9875 |
| Colour-rule baseline (mean brightness thresholds) | 0.8375 | 0.8228 | 0.1625 | 1.0000 |
| Naive defect-count baseline (dark-patch fraction only) | 0.7000 | 0.6788 | 0.3063 | 0.9938 |

Validation accuracy of the MLP was 0.9250 (macro-F1 0.9305). Per-grade test
accuracy: Grade 1 0.952, Grade 2 0.875, Grade 3 0.828, Grade 4 0.893,
Grade 5 0.966. Almost all errors are to a neighbouring grade (within-1
accuracy 0.9875); the confusion matrix is in
`docs/images/confusion_matrix_test.png`.

### Lighting-shift test (warm/dim, 160 unseen trays)

| Method | Accuracy | Macro-F1 | Grade MAE | Within-1-grade |
|---|---|---|---|---|
| **MLP grader** | **0.7688** | **0.7506** | **0.2500** | 0.9938 |
| Colour-rule baseline | 0.2250 | 0.0986 | 1.4000 | 0.4813 |
| Naive defect-count baseline | 0.7438 | 0.7424 | 0.2562 | 1.0000 |

This is the interesting result: the colour rule collapses under changed
lighting (0.8375 → 0.2250) because it thresholds absolute brightness, while
the defect-count baseline barely moves (its feature is relative to each
bundle's own median) and the colour-jitter-trained MLP degrades gracefully
(0.9062 → 0.7688) and stays best on every metric.

![Lighting-shift robustness](docs/images/lighting_shift_accuracy.png)

### Segmentation and measurement quality (normal test set)

- Fibre segmentation mean IoU vs renderer ground truth: **0.9988**
  (min 0.9884). This is near-perfect because the synthetic tray is a flat
  cool colour — real trays, shadows and overlapping bundles would be far
  harder. Reported because it is measured, not because it is impressive.
- Estimated defect fraction MAE vs ground truth: **0.0076**.
- Estimated strand width (horizontal run-length median) correlation with
  true strand width: **0.939**.

![Segmentation overlay](docs/images/segmentation_overlay.png)

## How it works

1. **Renderer** (`renderer.py`) — draws strands with wavy centrelines, edge
   shading, a specular lustre streak, elliptical root/defect patches and
   bark speckles; returns ground-truth fibre and defect masks. Trays share
   tint/illumination; `warm_dim` and `cool_bright` lighting modes exist.
2. **Segmentation** (`segmentation.py`) — RGB→HSV from scratch; fibre score
   is red-minus-blue (warm fibre vs cool tray), Otsu-thresholded with the cut
   clipped to a physical warm/cool band so grey-brown defect patches are not
   punched out of the mask; speck removal via connected components;
   enclosed defect holes filled only when their mean colour looks like a
   defect patch, not tray. Binary erosion/dilation/opening/closing and a
   two-pass union-find connected-components labeller are implemented in
   NumPy. (Opening/closing are deliberately *not* applied to the fibre
   mask: best-grade strands are ~2 px wide, so opening would erase them and
   closing would bridge strand gaps, both in a grade-dependent way.)
3. **Features** (`features.py`) — 24 per-bundle features: coverage,
   chromaticity and channel ratios, HSV statistics, brightness percentiles
   relative to the bundle median, defect fraction, lustre fraction, gradient
   magnitude/anisotropy (vertical strands ⇒ horizontal gradients dominate),
   texture entropy, strand-width run-length statistics, component statistics.
4. **Model** (`model.py`) — MLP with standardised inputs, 48-unit tanh
   hidden layer, softmax cross-entropy, L2, Adam, validation-based early
   stopping with best-weight restore. Backprop is gradient-checked in tests.
5. **Baselines** (`baselines.py`) — absolute-brightness colour rule and
   defect-fraction-only counting, both with fixed thresholds.
6. **Evaluation** (`evaluation.py`) — confusion matrix, accuracy, macro-F1,
   ordinal grade MAE, within-1 accuracy, per-grade accuracy, from scratch.

## Run it

```bash
pip install -r requirements.txt

# Full experiment: writes results.json and docs/images/*.png (~90 s)
PYTHONPATH=src python3 scripts/run_experiment.py

# Tests (58 unittest tests)
PYTHONPATH=src python3 -m unittest discover -s tests -v

# CLI demo: render one synthetic bundle and grade it
PYTHONPATH=src python3 -m jute_grader.cli --grade 1 --seed 7
PYTHONPATH=src python3 -m jute_grader.cli --grade 4 --seed 2 --lighting warm_dim
```

## Project structure

```
src/jute_grader/
  renderer.py      procedural synthetic bundle/tray renderer + ground truth
  segmentation.py  HSV, Otsu, morphology, connected components, defect masks
  features.py      24 per-bundle features
  model.py         NumPy MLP grader (Adam, gradient-checked backprop)
  baselines.py     colour-rule and naive defect-count baselines
  evaluation.py    metrics from scratch
  dataset.py       tray-disjoint split construction
  cli.py           command-line demo
scripts/run_experiment.py   end-to-end experiment, results.json + figures
tests/                      58 unittest tests
docs/images/                figures generated from actual runs
results.json                exact metrics from the run reported above
```

## Limitations

- Synthetic data only; renderer parameters are invented, not calibrated to
  any real jute grading standard, and strength itself is never measured —
  grade is a visual proxy.
- Segmentation IoU is flattered by the flat synthetic background; real
  images would need handling of shadows, overlapping/crossed bundles, dust,
  and camera variation.
- The MLP sees hand-designed features, not raw pixels; a CNN on real photos
  would be the natural next step, along with colour-calibration targets in
  frame to remove lighting shift at the source.
- Lighting robustness is tested against one synthetic warm/dim transform;
  the colour-jitter augmentation is generic, but real illumination changes
  are richer.

## Licence

MIT — see `LICENSE`.
