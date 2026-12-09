from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .manifest import read_manifest, validate_manifest


def audit_dataset(
    manifest_path: Path,
    project_root: Path,
    annotation_dir: Path,
    mask_dir: Path,
) -> tuple[dict[str, object], list[str], list[str]]:
    rows = read_manifest(manifest_path)
    errors = validate_manifest(rows, project_root)
    warnings: list[str] = []
    split_counts = Counter(
        (row.get("class_name", ""), row.get("split", "")) for row in rows
    )
    annotated_counts = Counter()
    referenced_annotations: set[Path] = set()
    referenced_masks: set[Path] = set()

    for row in rows:
        annotation_value = row.get("annotation_json", "")
        mask_value = row.get("mask_path", "")
        if not annotation_value:
            continue
        annotation_path = project_root / annotation_value
        mask_path = project_root / mask_value
        referenced_annotations.add(annotation_path.resolve())
        referenced_masks.add(mask_path.resolve())
        if not annotation_path.is_file() or not mask_path.is_file():
            continue
        annotated_counts[row.get("split", "unknown")] += 1
        try:
            annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
            width = int(annotation["imageWidth"])
            height = int(annotation["imageHeight"])
            with Image.open(project_root / row["color_path"]) as image:
                color_size = image.size
            with Image.open(project_root / row["segmented_path"]) as image:
                image_size = image.size
            with Image.open(mask_path) as image:
                mask = np.asarray(image.convert("L"))
                mask_size = image.size
            if (width, height) != image_size:
                errors.append(
                    f"annotation/image size mismatch: {annotation_value}"
                )
            if color_size != image_size:
                errors.append(
                    f"color/segmented image size mismatch: {row['index']}"
                )
            if mask_size != image_size:
                errors.append(f"mask/image size mismatch: {mask_value}")
            if not np.isin(mask, (0, 255)).all():
                errors.append(f"mask is not binary 0/255: {mask_value}")
            expected_mask = np.zeros((height, width), dtype=np.uint8)
            for shape in annotation.get("shapes", []):
                points = np.asarray(shape.get("points", []), dtype=float)
                if points.size and (
                    not np.isfinite(points).all()
                    or (points[:, 0] < 0).any()
                    or (points[:, 0] >= width).any()
                    or (points[:, 1] < 0).any()
                    or (points[:, 1] >= height).any()
                ):
                    errors.append(
                        f"polygon point outside image bounds: {annotation_value}"
                    )
                    break
                if shape.get("label") == "disease" and points.size:
                    cv2.fillPoly(
                        expected_mask,
                        [points.astype(np.int32)],
                        1,
                    )
            if not np.array_equal(mask > 127, expected_mask > 0):
                errors.append(f"mask does not match Labelme polygons: {mask_value}")
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            errors.append(f"invalid annotation/mask pair {annotation_value}: {error}")

    annotation_files = {
        path.resolve() for path in annotation_dir.glob("*.json") if path.is_file()
    }
    mask_files = {
        path.resolve() for path in mask_dir.rglob("*.png") if path.is_file()
    }
    unreferenced_annotations = annotation_files - referenced_annotations
    unreferenced_masks = mask_files - referenced_masks
    if unreferenced_annotations:
        warnings.append(
            f"{len(unreferenced_annotations)} Labelme JSON files are not referenced by the manifest"
        )
    if unreferenced_masks:
        warnings.append(
            f"{len(unreferenced_masks)} mask PNG files are not referenced by the manifest; "
            "left untouched"
        )

    summary: dict[str, object] = {
        "rows": len(rows),
        "split_counts": {
            f"{class_name}/{split}": count
            for (class_name, split), count in sorted(split_counts.items())
        },
        "annotated_by_split": dict(sorted(annotated_counts.items())),
        "annotation_json_files": len(annotation_files),
        "mask_png_files": len(mask_files),
        "referenced_annotations": len(referenced_annotations),
        "referenced_masks": len(referenced_masks),
    }
    return summary, errors, warnings
