#!/usr/bin/env python3
"""Audit existing Labelme JSON annotations."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image


def manifest_key(segmented_path: str) -> str:
    stem = Path(segmented_path).stem
    return stem.removesuffix("_final_masked")


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    manifest_path = (
        project_root / "data" / "processed" / "late_blight_manifest.csv"
    )
    annotation_dir = (
        project_root / "data" / "Potato__Late_blight" / "segmented"
    )

    with manifest_path.open(newline="", encoding="utf-8") as stream:
        manifest_rows = list(csv.DictReader(stream))

    manifest_by_key = {
        manifest_key(row["segmented_path"]): row for row in manifest_rows
    }
    json_paths = sorted(annotation_dir.glob("*.json"))
    issues: list[str] = []
    split_counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    shape_counts: list[int] = []
    valid_count = 0

    for json_path in json_paths:
        try:
            annotation = json.loads(json_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            issues.append(f"{json_path.name}: invalid JSON: {error}")
            continue

        key = json_path.stem.removesuffix("_final_masked")
        manifest_row = manifest_by_key.get(key)
        if manifest_row is None:
            issues.append(f"{json_path.name}: not found in manifest")
            continue

        image_path = project_root / manifest_row["segmented_path"]
        if not image_path.is_file():
            issues.append(f"{json_path.name}: segmented image missing")
            continue

        with Image.open(image_path) as image:
            expected_width, expected_height = image.size

        actual_width = annotation.get("imageWidth")
        actual_height = annotation.get("imageHeight")
        if (actual_width, actual_height) != (
            expected_width,
            expected_height,
        ):
            issues.append(
                f"{json_path.name}: size mismatch "
                f"{actual_width}x{actual_height} "
                f"instead of {expected_width}x{expected_height}"
            )

        shapes = annotation.get("shapes", [])
        shape_counts.append(len(shapes))
        for shape in shapes:
            label = shape.get("label")
            label_counts[str(label)] += 1
            if label != "disease":
                issues.append(f"{json_path.name}: unexpected label {label}")
            if shape.get("shape_type") != "polygon":
                issues.append(
                    f"{json_path.name}: shape is not polygon "
                    f"({shape.get('shape_type')})"
                )

            points = shape.get("points", [])
            if len(points) < 3:
                issues.append(f"{json_path.name}: polygon has < 3 points")
            for point in points:
                if len(point) != 2:
                    issues.append(
                        f"{json_path.name}: invalid point coordinate"
                    )
                    continue
                x, y = point
                if not (
                    0 <= x <= expected_width
                    and 0 <= y <= expected_height
                ):
                    issues.append(
                        f"{json_path.name}: polygon point outside image "
                        f"({x}, {y})"
                    )

        split_counts[manifest_row["split"]] += 1
        valid_count += 1

    print(f"json_count={len(json_paths)}")
    print(f"valid_mapped={valid_count}")
    print(f"issue_count={len(issues)}")
    print(
        "splits="
        + ", ".join(
            f"{split}={split_counts[split]}"
            for split in ("train", "val", "test")
        )
    )
    print(
        "labels="
        + ", ".join(
            f"{label}={count}"
            for label, count in sorted(label_counts.items())
        )
    )
    print(
        f"shapes_total={sum(shape_counts)} "
        f"min={min(shape_counts) if shape_counts else 0} "
        f"max={max(shape_counts) if shape_counts else 0}"
    )
    for issue in issues[:20]:
        print(issue)


if __name__ == "__main__":
    main()
