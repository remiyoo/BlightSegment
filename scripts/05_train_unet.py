#!/usr/bin/env python3
"""Train the small U-Net using the existing manifest splits."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import yaml

from blight_segment.data.dataset import load_manifest_samples
from blight_segment.models.deep.trainer import train_unet


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-variant", choices=("color", "segmented"), default="segmented")
    parser.add_argument("--name", default=None)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=project_root / "data" / "manifest" / "manifest.csv",
    )
    args = parser.parse_args()
    experiment_name = (
        "u1_unet_segmented"
        if args.input_variant == "segmented"
        else "u2_unet_color"
    )
    experiment_config_path = (
        project_root / "configs" / "experiment" / f"{experiment_name}.yaml"
    )
    experiment_config = yaml.safe_load(
        experiment_config_path.read_text(encoding="utf-8")
    )
    train_config_path = (
        project_root
        / "configs"
        / "train"
        / f"{experiment_config['train']}.yaml"
    )
    config_path = args.config or train_config_path
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_config_path = (
        project_root
        / "configs"
        / "model"
        / f"{experiment_config['model']}.yaml"
    )
    model_config = yaml.safe_load(model_config_path.read_text(encoding="utf-8"))
    config["base_channels"] = int(model_config["base_channels"])
    experiment_name = args.name or experiment_name
    output_dir = project_root / "experiments" / experiment_name
    train_samples = load_manifest_samples(
        args.manifest,
        project_root,
        "train",
        args.input_variant,
        include_healthy=True,
    )
    val_samples = load_manifest_samples(
        args.manifest,
        project_root,
        "val",
        args.input_variant,
        include_healthy=True,
    )
    metadata = train_unet(
        train_samples, val_samples, output_dir, config, args.input_variant
    )
    shutil.copy2(config_path, output_dir / "train_config.yaml")
    shutil.copy2(model_config_path, output_dir / "model_config.yaml")
    shutil.copy2(experiment_config_path, output_dir / "experiment_config.yaml")
    (output_dir / "run.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
