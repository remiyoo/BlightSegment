#!/usr/bin/env python3
"""Convert Labelme polygons to binary disease masks."""

from __future__ import annotations

import csv
from pathlib import Path

from blight_segment.data.annotations import labelme_json_to_mask
from blight_segment.data.manifest import write_manifest


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    manifest_path = project_root / "data" / "manifest" / "manifest.csv"
    labelme_dir = (
        project_root
        / "data"
        / "annotations"
        / "labelme_json"
    )
    with manifest_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))

    converted = 0
    missing = 0
    for row in rows:
        if row["class_name"] != "late_blight":
            continue
        segmented_name = Path(row["segmented_path"]).stem
        json_path = labelme_dir / f"{segmented_name}.json"
        if not json_path.is_file():
            missing += 1
            continue
        output_path = (
            project_root
            / "data"
            / "annotations"
            / "masks"
            / row["split"]
            / f"{segmented_name}.png"
        )
        labelme_json_to_mask(json_path, output_path)
        row["annotation_json"] = (
            json_path.relative_to(project_root).as_posix()
        )
        row["mask_path"] = (
            output_path.relative_to(project_root).as_posix()
        )
        converted += 1
    write_manifest(rows, manifest_path)
    print(f"converted={converted} missing_json={missing}")


if __name__ == "__main__":
    main()
