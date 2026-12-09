# Potato Lesion Segmentation

Binary segmentation of visible Late Blight lesions on potato leaves. The
repository contains a Labelme annotation pipeline, classical baselines, a
small U-Net, split-aware evaluation, and a local Gradio demo.

## Data and traceability

- Source images: `data/raw/{healthy,late_blight}/{color,segmented}`.
- `data/manifest/manifest.csv` is the canonical sample registry and retains the
  existing train/val/test assignments.
- Annotated Late Blight rows link through `annotation_json` and `mask_path`.
- Healthy rows have no persisted disease mask; training/evaluation builds their
  all-zero masks in memory.
- An absent Labelme JSON means unannotated, not a negative Late Blight example.

The current data audit reports 1,152 paired images, 355 annotations
(239 train, 52 validation, 64 test), and additional unreferenced legacy mask
files. The legacy files are reported but not removed.

## Setup

Install the package and optional training/demo dependencies:

```powershell
conda run -n vsc_py_env python -m pip install -e ".[train,demo]"
```

## Main workflow

Run the audit first. It checks paths, annotation/mask pairing, dimensions,
polygon bounds, binary mask values, and split counts. It does not repartition:

```powershell
python scripts\02_audit_data.py
```

Rebuild binary masks from the existing Labelme JSON only when annotations have
changed:

```powershell
python scripts\03_labelme_to_masks.py
```

Fit/evaluate a classical method on validation. Random Forest selects its pixel
probability threshold on validation and writes a threshold selection file:

```powershell
python scripts\04_run_baseline.py --method random_forest --split val
python scripts\04_run_baseline.py --method random_forest --split test
```

Other supported methods are `hsv`, `lab`, `otsu`, and `adaptive`. For a fair
input comparison, run the same method and split with `--input-variant color`
and `--input-variant segmented`.

To tune the four classical threshold methods, run the bounded parameter search
over five stratified folds from the training split. The selected parameters are
saved to the corresponding model configs; validation reports are written
separately, and the test split is not used:

```powershell
python scripts\08_tune_classical.py
```

The search specification is in
[`configs/tuning/classical_group1.yaml`](configs/tuning/classical_group1.yaml).
CV candidate scores are saved to `results/tables/classical_cv_tuning.csv`;
selected-configuration validation scores are saved to
`results/tables/classical_tuned_val.csv`. The original
`classical_val.csv` remains the untuned baseline record.

The search selected the original settings for HSV, Lab, and Adaptive; Otsu
changed from channel `v` to Lab channel `a`. Tuned validation Dice was 0.5472
(HSV), 0.1343 (Lab), 0.1193 (Otsu), and 0.1531 (Adaptive). Lab, Otsu, and
Adaptive still produce substantial false positives on Healthy images; see the
experiment log for the full metrics and selection rule.

Train separate U-Nets for each input variant, then evaluate the selected
checkpoint. Evaluation uses the checkpoint's validation-selected threshold;
threshold selection is restricted to validation:

```powershell
python scripts\05_train_unet.py --input-variant segmented
python scripts\06_evaluate.py --checkpoint experiments\u1_unet_segmented\best.pt --split test
python scripts\05_train_unet.py --input-variant color --name u2_unet_color
python scripts\06_evaluate.py --checkpoint experiments\u2_unet_color\best.pt --split test
```

To open the local demo with a trained checkpoint:

```powershell
python scripts\07_run_demo.py --checkpoint experiments\u1_unet_segmented\best.pt
```

The demo expects the input type named by the checkpoint (`segmented` or
`color`). Its threshold slider changes inference display only; it does not
retrain or update validation-selected parameters.

For visual validation error analysis, open
[`notebooks/error_analysis.ipynb`](notebooks/error_analysis.ipynb) and select a
saved run in the configuration cell. It displays the lowest-Dice Late Blight
cases, Healthy false positives, masks, predictions, and overlays. The notebook
is restricted to validation results so test is not used for model selection.

To export a freshly initialized U-Net architecture for inspection in Netron,
open [`notebooks/export_unet_onnx.ipynb`](notebooks/export_unet_onnx.ipynb).
This notebook does not load a trained checkpoint; the exported model's
predictions are random and are only for visualizing the network structure.

Run tests with:

```powershell
python -m pytest
```

## Experiment outputs

`experiments/` is ignored by Git. Each run stores its configuration,
checkpoint/history or per-image predictions, overlays, CSV metrics, and JSON
summary. Late Blight Dice/IoU/precision/recall are reported separately from
Healthy false-positive area fraction. Test results are for final evaluation;
do not tune model settings or thresholds against test.

## Color and segmented input comparison

The same small U-Net configuration and fixed manifest samples were used for
both input variants. Thresholds were selected on validation; test was
evaluated with the selected threshold.

| Model | Input | Split | Threshold | Dice | IoU | Precision | Recall |
|---|---|---|---:|---:|---:|---:|---:|
| Random Forest | segmented | Validation | 0.75 | 0.7612 | 0.6288 | 0.8040 | 0.7671 |
| Random Forest | segmented | Test | 0.75 | 0.7599 | 0.6275 | 0.8083 | 0.7616 |
| Small U-Net | segmented | Validation | 0.60 | 0.8427 | 0.7365 | 0.8283 | 0.8843 |
| Small U-Net | segmented | Test | 0.60 | 0.8353 | 0.7257 | 0.8260 | 0.8722 |
| Small U-Net | color | Validation | 0.60 | 0.8016 | 0.6782 | 0.7782 | 0.8549 |
| Small U-Net | color | Test | 0.60 | 0.7709 | 0.6431 | 0.7509 | 0.8378 |

On the 23 Healthy test images, mean false-positive area was 0.1356% for
Random Forest, 0.0568% for the segmented-input U-Net, and 0.2945% for the
color-input U-Net. Under this split and labeling protocol, the segmented-input
U-Net performed better than color-input U-Net on both Late Blight Dice and
Healthy false-positive area. These are image-level results, not evidence of
leaf-level generalization.

## Limitations

See [docs/limitations.md](docs/limitations.md) and
[docs/experiment_log.md](docs/experiment_log.md). The dataset has no verified
leaf identifiers, and Labelme polygons are approximate. Results therefore
measure image-level splits, not proven leaf-level generalization.
