from __future__ import annotations

import csv
from pathlib import Path

FIELD_NAMES = (
    "index",
    "class_name",
    "color_path",
    "segmented_path",
    "annotation_json",
    "mask_path",
    "split",
)


def write_manifest(rows: list[dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELD_NAMES)
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(manifest_path: Path) -> list[dict[str, str]]:
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def validate_manifest(
    rows: list[dict[str, str]],
    project_root: Path,
) -> list[str]:
    issues: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    for row in rows:
        color_path = project_root / row["color_path"]
        segmented_path = project_root / row["segmented_path"]
        if not color_path.is_file():
            issues.append(f"missing color: {row['color_path']}")
        if not segmented_path.is_file():
            issues.append(f"missing segmented: {row['segmented_path']}")
        pair = (row["color_path"], row["segmented_path"])
        if pair in seen_pairs:
            issues.append(f"duplicate pair: {pair}")
        seen_pairs.add(pair)
        if row.get("annotation_json"):
            annotation_path = project_root / row["annotation_json"]
            if not annotation_path.is_file():
                issues.append(
                    f"missing annotation JSON: {row['annotation_json']}"
                )
        if row.get("mask_path"):
            mask_path = project_root / row["mask_path"]
            if not mask_path.is_file():
                issues.append(f"missing mask: {row['mask_path']}")
        if row.get("annotation_json") and not row.get("mask_path"):
            issues.append(
                f"annotation has no mask path: {row['annotation_json']}"
            )
        if row.get("mask_path") and not row.get("annotation_json"):
            issues.append(f"mask has no annotation JSON: {row['mask_path']}")
        if row.get("class_name") == "healthy" and (
            row.get("annotation_json") or row.get("mask_path")
        ):
            issues.append(f"healthy row has disease annotation: {row['index']}")
        if row.get("annotation_json") and row.get("class_name") == "late_blight":
            annotation_stem = Path(row["annotation_json"]).stem
            segmented_stem = Path(row["segmented_path"]).stem
            if annotation_stem != segmented_stem:
                issues.append(
                    "annotation does not match segmented image: "
                    f"{row['annotation_json']} != {row['segmented_path']}"
                )
    return issues
