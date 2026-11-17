#!/usr/bin/env python3
"""Create minimal paired train/validation/test manifests from raw image data."""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")
SPLIT_RATIOS = (0.70, 0.15, 0.15)
CLASSES = {
    "healthy": "Potato__healthy",
    "late_blight": "Potato__Late_blight",
}


def source_key(path: Path, segmented: bool) -> str:
    """Normalize a source filename so color and segmented files can be paired."""
    key = re.sub(r"_\d+$", "", path.stem)
    if segmented:
        key = re.sub(r"_final_masked$", "", key, flags=re.IGNORECASE)
    return key


def image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def collect_pairs(data_root: Path, directory_name: str) -> list[tuple[Path, Path]]:
    class_root = data_root / directory_name
    color_by_key = {
        source_key(path, segmented=False): path
        for path in image_files(class_root / "color")
    }
    segmented_by_key = {
        source_key(path, segmented=True): path
        for path in image_files(class_root / "segmented")
    }

    color_keys = set(color_by_key)
    segmented_keys = set(segmented_by_key)
    missing_color = sorted(segmented_keys - color_keys)
    missing_segmented = sorted(color_keys - segmented_keys)
    if missing_color or missing_segmented:
        raise ValueError(
            f"Unpaired files in {directory_name}: "
            f"missing color={len(missing_color)}, "
            f"missing segmented={len(missing_segmented)}"
        )

    return [
        (color_by_key[key], segmented_by_key[key])
        for key in sorted(color_keys)
    ]


def split_indices(size: int, seed: int) -> list[str]:
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    train_size = int(size * SPLIT_RATIOS[0])
    val_size = round(size * SPLIT_RATIOS[1])
    assignments = ["test"] * size
    for index in indices[:train_size]:
        assignments[index] = "train"
    for index in indices[train_size : train_size + val_size]:
        assignments[index] = "val"
    return assignments


def write_manifest(
    pairs: list[tuple[Path, Path]],
    split_seed: int,
    project_root: Path,
    output_path: Path,
) -> None:
    assignments = split_indices(len(pairs), split_seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=("index", "color_path", "segmented_path", "split"),
        )
        writer.writeheader()
        for index, ((color_path, segmented_path), split) in enumerate(
            zip(pairs, assignments)
        ):
            writer.writerow(
                {
                    "index": index,
                    "color_path": color_path.relative_to(project_root).as_posix(),
                    "segmented_path": segmented_path.relative_to(
                        project_root
                    ).as_posix(),
                    "split": split,
                }
            )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Create separate Healthy and Late Blight split manifests."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=project_root / "data",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_root / "data" / "processed",
    )
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()

    for offset, (class_name, directory_name) in enumerate(CLASSES.items()):
        pairs = collect_pairs(args.data_root, directory_name)
        output_path = args.output_dir / f"{class_name}_manifest.csv"
        write_manifest(
            pairs=pairs,
            split_seed=args.seed + offset,
            project_root=project_root,
            output_path=output_path,
        )
        print(f"{class_name}: {len(pairs)} pairs -> {output_path}")


if __name__ == "__main__":
    main()
