from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from blight_segment.data.dataset import SegmentationSample
from .metrics import binary_metrics
from blight_segment.viz.overlay import segmentation_overlay


def write_evaluation_report(
    samples: list[SegmentationSample],
    predictions: list[np.ndarray],
    output_dir: Path,
    model_name: str,
    input_variant: str,
    split: str,
    threshold: float | None,
) -> dict[str, object]:
    if not samples or len(samples) != len(predictions):
        raise ValueError("samples and predictions must be non-empty and aligned")

    per_image: list[dict[str, object]] = []
    disease_metrics = []
    healthy_fp_fractions = []
    healthy_fp_image_flags = []
    worst_cases = []
    prediction_dir = output_dir / "predictions"
    overlay_dir = output_dir / "overlays"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    overlay_dir.mkdir(parents=True, exist_ok=True)

    for sample, prediction in zip(samples, predictions):
        prediction = (prediction > 0).astype(np.uint8)
        if prediction.shape != sample.mask.shape:
            raise ValueError(
                f"prediction/target size mismatch for manifest index "
                f"{sample.row['index']}"
            )
        result: dict[str, object] = {
            "index": sample.row["index"],
            "class_name": sample.row["class_name"],
            "image_path": sample.row[f"{input_variant}_path"],
        }
        if sample.row["class_name"] == "late_blight":
            metrics = binary_metrics(prediction, sample.mask)
            result.update(metrics)
            result.update(
                {
                    "false_positive_area_fraction": None,
                    "specificity": None,
                    "false_positive_image": None,
                }
            )
            disease_metrics.append(metrics)
            worst_cases.append((metrics["dice"], sample.row["index"]))
        else:
            fp_fraction = float(prediction.mean())
            result.update(
                {
                    "dice": None,
                    "iou": None,
                    "precision": None,
                    "recall": None,
                    "accuracy": None,
                    "false_positive_area_fraction": fp_fraction,
                    "specificity": 1.0 - fp_fraction,
                    "false_positive_image": bool(prediction.any()),
                }
            )
            healthy_fp_fractions.append(fp_fraction)
            healthy_fp_image_flags.append(float(prediction.any()))

        stem = Path(sample.row[f"{input_variant}_path"]).stem
        Image.fromarray(prediction * 255).save(prediction_dir / f"{stem}.png")
        Image.fromarray(
            segmentation_overlay(sample.image, sample.mask, prediction)
        ).save(overlay_dir / f"{stem}.png")
        per_image.append(result)

    if not disease_metrics:
        raise ValueError("evaluation split contains no annotated Late Blight samples")
    columns = list(per_image[0])
    with (output_dir / "per_image_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(per_image)

    summary: dict[str, object] = {
        "method": model_name,
        "input_variant": input_variant,
        "split": split,
        "threshold": threshold,
        "late_blight_images": len(disease_metrics),
        "late_blight_mean_metrics": {
            name: float(np.mean([metric[name] for metric in disease_metrics]))
            for name in disease_metrics[0]
        },
        "healthy_images": len(healthy_fp_fractions),
        "healthy_mean_false_positive_area_fraction": (
            float(np.mean(healthy_fp_fractions)) if healthy_fp_fractions else None
        ),
        "healthy_mean_specificity": (
            1.0 - float(np.mean(healthy_fp_fractions))
            if healthy_fp_fractions
            else None
        ),
        "healthy_false_positive_image_rate": (
            float(np.mean(healthy_fp_image_flags))
            if healthy_fp_image_flags
            else None
        ),
        "worst_late_blight_indices": [
            index for _, index in sorted(worst_cases)[:10]
        ],
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary
