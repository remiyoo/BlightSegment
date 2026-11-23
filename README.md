# Potato Lesion Segmentation

Baseline and deep-learning experiments for binary segmentation of Late Blight
lesions in potato leaves.

## Layout

- `data/raw`: source Healthy and Late Blight images.
- `data/manifest`: paired, split manifest.
- `data/annotations`: Labelme JSON and generated masks.
- `src/potato_seg`: reusable data, model, evaluation and visualization code.
- `scripts`: thin command-line entry points.
- `experiments`: checkpoints and outputs (ignored by Git).

## Annotation and mask traceability

`data/manifest/manifest.csv` is the registry between source image, split,
Labelme JSON, and generated binary mask.

For every annotated Late Blight row:

```text
segmented_path -> annotation_json -> mask_path
```

Healthy rows leave `annotation_json` and `mask_path` empty. A missing JSON or
mask means the sample is not yet annotated, not that the source pair is missing.

Regenerate masks and update the manifest with:

```powershell
python scripts\03_labelme_to_masks.py
python scripts\02_make_splits.py
```

## Setup

```powershell
conda run -n vsc_py_env python -m pip install -e .
```

## Main commands

```powershell
python scripts\01_build_manifest.py
python scripts\03_labelme_to_masks.py
python scripts\04_run_baseline.py --method hsv
python scripts\04_run_baseline.py --method otsu
python scripts\04_run_baseline.py --method random_forest
python scripts\05_train_unet.py
```

## Current classical validation result

With 355 Labelme annotations (`239 train`, `52 val`, `64 test`), Random Forest
is the strongest classical baseline on validation:

| Method | Dice | IoU | Precision | Recall |
|---|---:|---:|---:|---:|
| HSV threshold | 0.5472 | 0.3996 | 0.4828 | 0.7428 |
| Lab threshold | 0.1343 | 0.0741 | 0.0766 | 0.7481 |
| Otsu | 0.0141 | 0.0072 | 0.0088 | 0.0449 |
| Adaptive | 0.1531 | 0.0850 | 0.1256 | 0.2513 |
| Random Forest | 0.7442 | 0.6082 | 0.7127 | 0.8367 |

Full log: [docs/experiment_log.md](docs/experiment_log.md)