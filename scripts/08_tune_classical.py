#!/usr/bin/env python3
"""Tune Group 1 classical threshold methods using stratified train folds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import yaml
from sklearn.model_selection import StratifiedKFold

from blight_segment.data.dataset import SegmentationSample, load_manifest_samples
from blight_segment.evaluation.classical_search import (
    choose_best_candidate,
    expand_parameter_grid,
)
from blight_segment.evaluation.metrics import binary_metrics
from blight_segment.evaluation.report import write_evaluation_report
from blight_segment.models.classical.color_threshold import HSVThreshold, LABThreshold
from blight_segment.models.classical.otsu import AdaptiveThreshold, OtsuThreshold

METHODS = ("hsv", "lab", "otsu", "adaptive")
CONFIG_NAMES = {
    "hsv": "hsv_threshold.yaml",
    "lab": "lab_threshold.yaml",
    "otsu": "otsu.yaml",
    "adaptive": "adaptive.yaml",
}


def create_model(method: str, config: dict[str, Any]) -> Any:
    constructors = {
        "hsv": HSVThreshold,
        "lab": LABThreshold,
        "otsu": OtsuThreshold,
        "adaptive": AdaptiveThreshold,
    }
    return constructors[method](**config)


def evaluate_candidate(
    model: Any,
    samples: list[SegmentationSample],
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    predictions = [model.predict(sample.image) for sample in samples]
    fold_dice: list[float] = []
    fold_healthy_fp: list[float] = []
    fold_disease_counts: list[int] = []
    fold_healthy_counts: list[int] = []

    for _, validation_indices in folds:
        disease_metrics = []
        healthy_fp_fractions = []
        for index in validation_indices:
            sample = samples[int(index)]
            prediction = np.asarray(predictions[int(index)]) > 0
            if sample.row["class_name"] == "late_blight":
                disease_metrics.append(
                    binary_metrics(prediction, sample.mask)["dice"]
                )
            elif sample.row["class_name"] == "healthy":
                healthy_fp_fractions.append(float(prediction.mean()))
            else:
                raise ValueError(
                    f"Unexpected class in train manifest: {sample.row['class_name']}"
                )
        if not disease_metrics or not healthy_fp_fractions:
            raise ValueError("Each stratified fold must contain both classes")
        fold_dice.append(float(np.mean(disease_metrics)))
        fold_healthy_fp.append(float(np.mean(healthy_fp_fractions)))
        fold_disease_counts.append(len(disease_metrics))
        fold_healthy_counts.append(len(healthy_fp_fractions))

    return {
        "cv_dice_mean": mean(fold_dice),
        "cv_dice_std": stdev(fold_dice),
        "cv_healthy_fp_area_mean": mean(fold_healthy_fp),
        "cv_healthy_fp_area_std": stdev(fold_healthy_fp),
        "fold_dice": fold_dice,
        "fold_healthy_fp_area": fold_healthy_fp,
        "fold_late_blight_counts": fold_disease_counts,
        "fold_healthy_counts": fold_healthy_counts,
    }


def load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return config


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data" / "manifest" / "manifest.csv",
    )
    parser.add_argument(
        "--search-config",
        type=Path,
        default=project_root / "configs" / "tuning" / "classical_group1.yaml",
    )
    args = parser.parse_args()

    search_config = load_config(args.search_config)
    input_variant = str(search_config["input_variant"])
    split_count = int(search_config["n_splits"])
    seed = int(search_config["seed"])
    train_samples = load_manifest_samples(
        args.manifest,
        project_root,
        "train",
        input_variant,
        include_healthy=True,
    )
    val_samples = load_manifest_samples(
        args.manifest,
        project_root,
        "val",
        input_variant,
        include_healthy=True,
    )
    class_labels = np.asarray([sample.row["class_name"] for sample in train_samples])
    if not train_samples or not val_samples:
        raise ValueError("Train and validation samples must both be available")
    splitter = StratifiedKFold(
        n_splits=split_count,
        shuffle=True,
        random_state=seed,
    )
    folds = list(splitter.split(np.zeros(len(train_samples)), class_labels))

    output_root = project_root / "experiments" / "classical_group1_tuning"
    output_root.mkdir(parents=True, exist_ok=True)
    all_results: list[dict[str, Any]] = []
    selected_configs: dict[str, dict[str, Any]] = {}
    validation_summaries: list[dict[str, Any]] = []

    for method in METHODS:
        method_candidates = []
        for parameters in expand_parameter_grid(search_config["search"][method]):
            model = create_model(method, parameters)
            scores = evaluate_candidate(model, train_samples, folds)
            result = {
                "method": method,
                "input_variant": input_variant,
                "parameters": json.dumps(parameters, sort_keys=True),
                **parameters,
                "cv_dice_mean": scores["cv_dice_mean"],
                "cv_dice_std": scores["cv_dice_std"],
                "cv_healthy_fp_area_mean": scores["cv_healthy_fp_area_mean"],
                "cv_healthy_fp_area_std": scores["cv_healthy_fp_area_std"],
                "fold_dice": json.dumps(scores["fold_dice"]),
                "fold_healthy_fp_area": json.dumps(scores["fold_healthy_fp_area"]),
            }
            all_results.append(result)
            method_candidates.append({**parameters, **scores})

        starting_parameters = search_config["starting_configs"][method]
        starting_result = next(
            (
                candidate
                for candidate in method_candidates
                if all(
                    candidate.get(key) == value
                    for key, value in starting_parameters.items()
                )
            ),
            None,
        )
        if starting_result is None:
            raise ValueError(
                f"Starting config for {method} must be included in its search grid"
            )
        selected = choose_best_candidate(
            method_candidates,
            max_healthy_fp_area=float(
                starting_result["cv_healthy_fp_area_mean"]
            ),
        )
        selected_parameters = {
            key: value
            for key, value in selected.items()
            if key not in {
                "cv_dice_mean",
                "cv_dice_std",
                "cv_healthy_fp_area_mean",
                "cv_healthy_fp_area_std",
                "fold_dice",
                "fold_healthy_fp_area",
                "fold_late_blight_counts",
                "fold_healthy_counts",
            }
        }
        for result in all_results:
            if result["method"] == method:
                result["selected_by_cv"] = (
                    result["parameters"]
                    == json.dumps(selected_parameters, sort_keys=True)
                )
        selected_configs[method] = selected_parameters
        val_model = create_model(method, selected_parameters)
        val_predictions = [
            np.asarray(val_model.predict(sample.image), dtype=np.uint8)
            for sample in val_samples
        ]
        val_output_dir = output_root / "validation" / method
        val_summary = write_evaluation_report(
            val_samples,
            val_predictions,
            val_output_dir,
            method,
            input_variant,
            "val",
            None,
        )
        validation_summaries.append(
            {
                "method": method,
                "input_variant": input_variant,
                "parameters": json.dumps(selected_parameters, sort_keys=True),
                "initial_cv_dice": starting_result["cv_dice_mean"],
                "initial_cv_healthy_fp_area": starting_result[
                    "cv_healthy_fp_area_mean"
                ],
                "cv_dice_mean": selected["cv_dice_mean"],
                "cv_dice_std": selected["cv_dice_std"],
                "cv_healthy_fp_area_mean": selected[
                    "cv_healthy_fp_area_mean"
                ],
                "val_dice": val_summary["late_blight_mean_metrics"]["dice"],
                "val_iou": val_summary["late_blight_mean_metrics"]["iou"],
                "val_precision": val_summary["late_blight_mean_metrics"][
                    "precision"
                ],
                "val_recall": val_summary["late_blight_mean_metrics"]["recall"],
                "val_healthy_fp_area": val_summary[
                    "healthy_mean_false_positive_area_fraction"
                ],
                "val_healthy_fp_image_rate": val_summary[
                    "healthy_false_positive_image_rate"
                ],
            }
        )

    save_csv(output_root / "cv_search_results.csv", all_results)
    save_csv(
        project_root / "results" / "tables" / "classical_cv_tuning.csv",
        all_results,
    )
    save_csv(
        project_root / "results" / "tables" / "classical_tuned_val.csv",
        validation_summaries,
    )
    selected_path = output_root / "selected_configs.json"
    selected_path.write_text(
        json.dumps(
            {
                "input_variant": input_variant,
                "selection_metric": (
                    "highest mean 5-fold train Dice among configs whose Healthy "
                    "false-positive area does not exceed that of the initial config; "
                    "tie-break by lower Healthy false-positive area"
                ),
                "n_splits": split_count,
                "seed": seed,
                "starting_configs": search_config["starting_configs"],
                "configs": selected_configs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for method, parameters in selected_configs.items():
        config_path = project_root / "configs" / "model" / CONFIG_NAMES[method]
        config_path.write_text(
            yaml.safe_dump(parameters, sort_keys=False),
            encoding="utf-8",
        )

    print(f"Train samples: {len(train_samples)}")
    print(f"Validation samples: {len(val_samples)}")
    print(f"CV folds: {split_count}; test split was not loaded or evaluated.")
    print(json.dumps(validation_summaries, indent=2))
    print(f"Selected configs: {selected_path}")
    print(f"CV table: {project_root / 'results' / 'tables' / 'classical_cv_tuning.csv'}")
    print(f"Validation table: {project_root / 'results' / 'tables' / 'classical_tuned_val.csv'}")


if __name__ == "__main__":
    main()
