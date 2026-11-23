#!/usr/bin/env python3
"""Run a classical segmentation baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from blight_segment.evaluation.metrics import binary_metrics
from blight_segment.models.classical.color_threshold import HSVThreshold, LABThreshold
from blight_segment.models.classical.otsu import AdaptiveThreshold, OtsuThreshold
from blight_segment.models.ml.random_forest import PixelRandomForest


def mask_path(project_root: Path, row: dict[str, str]) -> Path:
    if row.get("mask_path"):
        return project_root / row["mask_path"]
    return (
        project_root
        / "data"
        / "annotations"
        / "masks"
        / row["split"]
        / f"{int(row['index']):05d}.png"
    )


def load_split(
    project_root: Path,
    manifest_path: Path,
    split: str,
) -> tuple[list[np.ndarray], list[np.ndarray], list[dict[str, str]]]:
    images: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    rows: list[dict[str, str]] = []
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["class_name"] != "late_blight":
                continue
            if row["split"] != split:
                continue
            target_path = mask_path(project_root, row)
            if not target_path.is_file():
                continue
            with Image.open(project_root / row["segmented_path"]) as image:
                images.append(np.asarray(image.convert("RGB")).copy())
            with Image.open(target_path) as mask:
                masks.append(
                    (np.asarray(mask) > 127).astype(np.uint8)
                )
            rows.append(row)
    return images, masks, rows


def mean_metrics(metrics: list[dict[str, float]]) -> dict[str, float]:
    if not metrics:
        return {}
    names = metrics[0]
    return {
        name: float(np.mean([item[name] for item in metrics]))
        for name in names
    }


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=("hsv", "lab", "otsu", "adaptive", "random_forest"),
        default="hsv",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data" / "manifest" / "manifest.csv",
    )
    args = parser.parse_args()

    train_images, train_masks, _ = load_split(
        project_root,
        args.manifest,
        "train",
    )
    eval_images, eval_masks, eval_rows = load_split(
        project_root,
        args.manifest,
        args.split,
    )
    if not train_images or not eval_images:
        raise RuntimeError(
            f"Need masks in train and {args.split}; "
            f"train={len(train_images)}, {args.split}={len(eval_images)}"
        )

    if args.method == "hsv":
        model = HSVThreshold()
    elif args.method == "lab":
        model = LABThreshold()
    elif args.method == "otsu":
        model = OtsuThreshold()
    elif args.method == "adaptive":
        model = AdaptiveThreshold()
    else:
        model = PixelRandomForest()
        model.fit(train_images, train_masks)

    per_image: list[dict[str, float]] = []
    output_dir = (
        project_root
        / "experiments"
        / f"baseline_{args.method}"
        / args.split
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (image, target, row) in enumerate(
        zip(eval_images, eval_masks, eval_rows)
    ):
        prediction = model.predict(image)
        metrics = binary_metrics(prediction, target)
        per_image.append(metrics)
        Image.fromarray(prediction * 255, mode="L").save(
            output_dir / f"{index:05d}.png"
        )

    summary = mean_metrics(per_image)
    summary_path = output_dir.parent / "metrics.json"
    summary_path.write_text(
        json.dumps(
            {
                "method": args.method,
                "split": args.split,
                "num_images": len(per_image),
                "mean": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
