# Experiment Log

## Classical validation baseline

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
- Test remains locked until baseline selection is finalized.
