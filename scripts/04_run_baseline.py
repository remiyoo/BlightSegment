#!/usr/bin/env python3
"""Fit and evaluate a classical segmentation baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from blight_segment.data.dataset import load_manifest_samples
from blight_segment.evaluation.metrics import binary_metrics
from blight_segment.evaluation.report import write_evaluation_report
from blight_segment.models.classical.color_threshold import HSVThreshold, LABThreshold
from blight_segment.models.classical.otsu import AdaptiveThreshold, OtsuThreshold
from blight_segment.models.ml.random_forest import PixelRandomForest


def _create_model(method: str, config: dict[str, object]) -> object:
    if method == "hsv":
        return HSVThreshold(**config)
    if method == "lab":
        return LABThreshold(**config)
    if method == "otsu":
        return OtsuThreshold(**config)
    if method == "adaptive":
        return AdaptiveThreshold(**config)
    return PixelRandomForest(
        estimators=int(config["estimators"]),
        max_depth=int(config["max_depth"]),
        random_seed=int(config["random_seed"]),
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=("hsv", "lab", "otsu", "adaptive", "random_forest"),
        default="hsv",
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument(
        "--input-variant", choices=("color", "segmented"), default="segmented"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data" / "manifest" / "manifest.csv",
    )
    args = parser.parse_args()

    config_name = (
        "random_forest"
        if args.method == "random_forest"
        else f"{args.method}_threshold"
        if args.method in {"hsv", "lab"}
        else args.method
    )
    config_path = project_root / "configs" / "model" / f"{config_name}.yaml"
    model_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    train_samples = (
        load_manifest_samples(
            args.manifest,
            project_root,
            "train",
            args.input_variant,
            include_healthy=True,
        )
        if args.method == "random_forest"
        else []
    )
    eval_samples = load_manifest_samples(
        args.manifest,
        project_root,
        args.split,
        args.input_variant,
        include_healthy=True,
    )
    disease_eval = [
        sample for sample in eval_samples if sample.row["class_name"] == "late_blight"
    ]
    if (args.method == "random_forest" and not train_samples) or not disease_eval:
        raise RuntimeError(
            "Need training samples for Random Forest and "
            f"annotated Late Blight {args.split} samples"
        )

    model = _create_model(args.method, model_config)
    if args.method == "random_forest":
        model.fit(
            [sample.image for sample in train_samples],
            [sample.mask for sample in train_samples],
            max_pixels=int(model_config["sample_pixels"]),
        )

    experiment_dir = (
        project_root / "experiments" / f"baseline_{args.method}_{args.input_variant}"
    )
    threshold: float | None = None
    probabilities: list[np.ndarray] | None = None
    if args.method == "random_forest":
        selection_path = experiment_dir / "selection.json"
        if args.split == "test":
            if not selection_path.is_file():
                raise RuntimeError(
                    "Run this method on --split val first to select its threshold; "
                    "test is not used for threshold tuning."
                )
            selection = json.loads(selection_path.read_text(encoding="utf-8"))
            if (
                selection.get("split") != "val"
                or selection.get("method") != args.method
                or selection.get("input_variant") != args.input_variant
            ):
                raise ValueError("saved threshold selection does not match this run")
            threshold = float(selection["threshold"])
        probabilities = [model.predict_proba(sample.image) for sample in eval_samples]
        if args.split == "val":
            candidates = [round(value, 2) for value in np.arange(0.1, 0.91, 0.05)]
            scores = []
            for candidate in candidates:
                metrics = [
                    binary_metrics(probability >= candidate, sample.mask)
                    for probability, sample in zip(probabilities, eval_samples)
                    if sample.row["class_name"] == "late_blight"
                ]
                scores.append(float(np.mean([item["dice"] for item in metrics])))
            best_index = int(np.argmax(scores))
            threshold = candidates[best_index]
            selection_path = experiment_dir / "selection.json"
            selection_path.parent.mkdir(parents=True, exist_ok=True)
            selection_path.write_text(
                json.dumps(
                    {
                        "method": args.method,
                        "input_variant": args.input_variant,
                        "split": "val",
                        "threshold": threshold,
                        "validation_dice": scores[best_index],
                        "threshold_sweep": dict(zip(candidates, scores)),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    if probabilities is None:
        predictions = [model.predict(sample.image) for sample in eval_samples]
    else:
        predictions = [
            probability >= float(threshold) for probability in probabilities
        ]
    output_dir = experiment_dir / args.split
    summary = write_evaluation_report(
        eval_samples,
        [np.asarray(prediction, dtype=np.uint8) for prediction in predictions],
        output_dir,
        args.method,
        args.input_variant,
        args.split,
        threshold,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
