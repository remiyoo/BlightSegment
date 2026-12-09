#!/usr/bin/env python3
"""Evaluate a trained U-Net on an existing manifest split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from blight_segment.data.dataset import load_manifest_samples
from blight_segment.evaluation.report import write_evaluation_report
from blight_segment.models.deep.inference import (
    load_unet_checkpoint,
    predict_probability,
)
from blight_segment.models.deep.trainer import select_threshold, threshold_sweep


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data" / "manifest" / "manifest.csv",
    )
    parser.add_argument("--select-threshold", action="store_true")
    args = parser.parse_args()
    if args.select_threshold and args.split != "val":
        raise ValueError("threshold selection is allowed only on validation")

    model, checkpoint, device = load_unet_checkpoint(args.checkpoint)
    input_variant = str(checkpoint["input_variant"])
    samples = load_manifest_samples(
        args.manifest,
        project_root,
        args.split,
        input_variant,
        include_healthy=True,
    )
    disease_samples = [
        sample for sample in samples if sample.row["class_name"] == "late_blight"
    ]
    if not disease_samples:
        raise RuntimeError(f"no annotated Late Blight samples in {args.split}")
    probabilities = [
        predict_probability(model, sample.image, device) for sample in samples
    ]

    selection_path = args.checkpoint.parent / "selection.json"
    threshold = float(checkpoint["threshold"])
    if args.split == "test" and selection_path.is_file():
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        if selection.get("split", "val") != "val":
            raise ValueError("saved threshold selection was not made on validation")
        if selection.get("input_variant", input_variant) != input_variant:
            raise ValueError("saved threshold selection has a different input variant")
        threshold = float(selection["threshold"])
    if args.select_threshold:
        disease_probabilities = [
            probability
            for probability, sample in zip(probabilities, samples)
            if sample.row["class_name"] == "late_blight"
        ]
        targets = [sample.mask for sample in disease_samples]
        candidates = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
        threshold, selected_metrics = select_threshold(
            disease_probabilities, targets, candidates
        )
        scores = threshold_sweep(disease_probabilities, targets, candidates)
        selection_path.write_text(
            json.dumps(
                {
                    "split": "val",
                    "input_variant": input_variant,
                    "threshold": threshold,
                    "metrics": selected_metrics,
                    "threshold_sweep": {
                        str(key): value for key, value in scores.items()
                    },
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    predictions = [
        np.asarray(probability >= threshold, dtype=np.uint8)
        for probability in probabilities
    ]
    output_dir = args.checkpoint.parent / "evaluations" / args.split
    summary = write_evaluation_report(
        samples,
        predictions,
        output_dir,
        "small_unet",
        input_variant,
        args.split,
        threshold,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
