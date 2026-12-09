# Experiment Log

## Traceability

The combined manifest contains explicit `annotation_json` and `mask_path`
columns. This allows each model row to be traced back to:

```text
color_path -> segmented_path -> annotation_json -> mask_path
```

Current audit: 1,152 manifest rows; split assignments remain unchanged.
There are 355 JSON annotations and 355 referenced masks. The annotation
distribution is 239 train, 52 validation, and 64 test. A further 355 PNG masks
are unreferenced legacy outputs; the audit warns about them and leaves them
untouched.

## Historical classical baseline

The following baseline predates the new runner's Healthy negative examples and
validation-selected RF threshold. Keep these values as historical context;
they are not directly comparable to the current pipeline run below.

Dataset:

- Annotated masks: 355
- Train: 239
- Validation: 52
- Test: 64

Validation metrics:

| Method | Dice | IoU | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| HSV threshold | 0.5472 | 0.3996 | 0.4828 | 0.7428 | 0.9047 |
| Lab threshold | 0.1343 | 0.0741 | 0.0766 | 0.7481 | 0.1756 |
| Otsu | 0.0141 | 0.0072 | 0.0088 | 0.0449 | 0.3743 |
| Adaptive | 0.1531 | 0.0850 | 0.1256 | 0.2513 | 0.7711 |
| Random Forest | 0.7442 | 0.6082 | 0.7127 | 0.8367 | 0.9567 |

Current conclusion:

- Random Forest is the strongest classical method on validation.
- Random Forest test: Dice 0.7391, IoU 0.6064, Precision 0.7164,
  Recall 0.8357 across 64 Late Blight test annotations.
- HSV test: Dice 0.5747, IoU 0.4274, Precision 0.5208,
  Recall 0.7355 across the same 64 test annotations.
- HSV is a simple, useful fallback baseline.
- Lab, Otsu and adaptive threshold need parameter tuning or leaf-mask
  constraints before comparison on test.
- The legacy test scores above are historical; the current protocol selects
  parameters on validation and reports final test results separately below.

## Group 1 parameter search

The HSV, Lab, Otsu, and Adaptive configurations were searched on the 345
training samples using five stratified image-level folds (239 annotated Late
Blight, 106 Healthy). The test split was not loaded. Since these methods do
not fit model weights, folds were used to measure each candidate configuration
on held-out training images.

Selection rule: maximize mean fold Dice on Late Blight, subject to mean Healthy
false-positive area being no greater than that of the initial configuration;
use lower Healthy false-positive area as a tie-break. Candidate ranges and
initial settings are recorded in `configs/tuning/classical_group1.yaml`.
Validation below confirms the selected configuration and is not used to search
additional candidates.

| Method | Selected parameters (changed values in bold) | CV Dice mean ± std | CV Healthy FP area | Val Dice | Val Healthy FP area |
|---|---|---:|---:|---:|---:|
| HSV | hue 45, sat 20, value 220 | 0.5851 ± 0.0201 | 1.2923% | 0.5472 | 1.1891% |
| Lab | L threshold 150 | 0.1352 ± 0.0177 | 87.6893% | 0.1343 | 89.7108% |
| Otsu | channel **a** (was v) | 0.1217 ± 0.0204 | 49.4018% | 0.1193 | 48.8902% |
| Adaptive | block 21, offset 5 | 0.1594 ± 0.0149 | 19.9624% | 0.1531 | 18.9033% |

The search selected the initial HSV, Lab, and Adaptive settings because no
tested alternative improved Dice without increasing Healthy false-positive
area. Otsu on Lab channel `a` improved validation Dice from the initial
0.0141 to 0.1193 and slightly lowered Healthy false-positive area, but the
false-positive area remains high. This indicates the current simple threshold
methods, especially Lab/Otsu/Adaptive on segmented images with dark background,
remain weak; parameter search did not make them competitive with RF/U-Net.

All candidate fold results are in `results/tables/classical_cv_tuning.csv`;
selected-configuration validation results are in
`results/tables/classical_tuned_val.csv`. The original
`results/tables/classical_val.csv` remains unchanged as the initial baseline.
Per-image validation predictions and overlays are under
`experiments/classical_group1_tuning/validation/`.

The selected configurations were then evaluated once on the held-out test
split; no parameters were changed based on these results. The test contains 64
annotated Late Blight images and 23 Healthy images.

| Method | Selected parameters | Test Dice | Healthy FP area |
|---|---|---:|---:|
| HSV | hue 45, sat 20, value 220; open 3, close 5 | 0.5747 | 1.1258% |
| Lab | L threshold 150; open 3, close 5 | 0.1487 | 87.7211% |
| Otsu | channel a; open 3, close 5 | 0.1555 | 49.0650% |
| Adaptive | block 21, offset 5 | 0.1677 | 18.6596% |

For comparison on the same segmented test images, Random Forest scored Dice
0.7599 with 0.1356% Healthy FP area, and the segmented Small U-Net scored
Dice 0.8353 with 0.0568% Healthy FP area. Thus HSV is the strongest of the
tuned classical methods, but it remains below RF and U-Net. The other three
classical methods have substantial Healthy false positives. Full test metrics
for Group 1 are in `results/tables/classical_tuned_test.csv`; per-image reports
are saved under each `experiments/baseline_<method>_segmented/test/` directory.

## Current color and segmented results

Protocol: existing manifest split; 239 annotated Late Blight train samples,
52 validation samples, and 64 test samples. Healthy images (106 train, 23
validation, 23 test) are included in U-Net/RF training where applicable and
reported separately as negatives. U-Net uses seed 20261117, 10 epochs, batch
size 8, Adam at 0.001, base width 8, BCE + Dice, and synchronized flips and
90-degree rotations. The color and segmented U-Nets used the same protocol and
samples. RF threshold and each U-Net checkpoint threshold were selected on
validation only. Test evaluation used the selected validation thresholds and
did not drive parameter updates.

| Model | Input | Split | Threshold | Dice | IoU | Precision | Recall |
|---|---|---|---:|---:|---:|---:|---:|
| Random Forest | segmented | Validation | 0.75 | 0.7612 | 0.6288 | 0.8040 | 0.7671 |
| Random Forest | segmented | Test | 0.75 | 0.7599 | 0.6275 | 0.8083 | 0.7616 |
| Small U-Net | segmented | Validation | 0.60 | 0.8427 | 0.7365 | 0.8283 | 0.8843 |
| Small U-Net | segmented | Test | 0.60 | 0.8353 | 0.7257 | 0.8260 | 0.8722 |
| Small U-Net | color | Validation | 0.60 | 0.8016 | 0.6782 | 0.7782 | 0.8549 |
| Small U-Net | color | Test | 0.60 | 0.7709 | 0.6431 | 0.7509 | 0.8378 |

Healthy test negatives (23 images):

| Model | Input | Mean false-positive area | Mean specificity | Images with any FP |
|---|---|---:|---:|---:|
| Random Forest | segmented | 0.1356% | 99.8644% | 95.65% |
| Small U-Net | segmented | 0.0568% | 99.9432% | 21.74% |
| Small U-Net | color | 0.2945% | 99.7055% | 65.22% |

In this experiment, segmented input improves the U-Net test Dice by 0.0644
relative to color input and yields less false-positive area on Healthy images.
This conclusion is limited to this image-level split and approximate
annotations.

Per-image predictions, overlays, CSV metrics, and JSON summaries are saved
under the corresponding ignored `experiments/` output directories.

## Reproducible pipeline work

- The classical runner now includes Healthy training images with in-memory
  zero targets and reports Healthy false-positive area separately from
  Late Blight overlap metrics.
- Random Forest probability threshold selection is performed on validation;
  test evaluation requires a saved validation selection.
- Every evaluated sample gets a prediction mask, color overlay, and per-image
  CSV row so errors can be traced by manifest index and image path.
- The small U-Net pipeline uses the fixed manifest split, BCE + Dice loss,
  synchronized flips/rotations, and a validation-selected threshold. Separate
  runs compare color and segmented inputs.
- Color-input training/evaluation remains separate and uses the same fixed
  samples, splits, loss, and training protocol for comparison.
