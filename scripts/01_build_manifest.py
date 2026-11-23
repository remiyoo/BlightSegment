#!/usr/bin/env python3
"""Build one combined manifest from the existing class manifests."""

from __future__ import annotations

import csv
from pathlib import Path

from blight_segment.data.manifest import validate_manifest, write_manifest


def rewrite_path(path: str) -> str:
    path = path.replace("\\", "/")
    path = path.replace(
        "data/Potato__healthy/",
        "data/raw/healthy/",
    )
    path = path.replace(
        "data/Potato__Late_blight/",
        "data/raw/late_blight/",
    )
    return path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    manifest_dir = project_root / "data" / "manifest"
    rows: list[dict[str, str]] = []
    for class_name, manifest_name in (
        ("healthy", "healthy_manifest.csv"),
        ("late_blight", "late_blight_manifest.csv"),
    ):
        source = manifest_dir / manifest_name
        if not source.is_file():
            raise FileNotFoundError(source)
        with source.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                rows.append(
                    {
                        "index": str(len(rows)),
                        "class_name": class_name,
                        "color_path": rewrite_path(row["color_path"]),
                        "segmented_path": rewrite_path(row["segmented_path"]),
                        "annotation_json": (
                            (
                                "data/annotations/labelme_json/"
                                f"{Path(rewrite_path(row['segmented_path'])).stem}.json"
                            )
                            if class_name == "late_blight"
                            and (
                                project_root
                                / "data"
                                / "annotations"
                                / "labelme_json"
                                / f"{Path(rewrite_path(row['segmented_path'])).stem}.json"
                            ).is_file()
                            else ""
                        ),
                        "mask_path": (
                            (
                                "data/annotations/masks/"
                                f"{row['split']}/"
                                f"{Path(rewrite_path(row['segmented_path'])).stem}.png"
                            )
                            if class_name == "late_blight"
                            and (
                                project_root
                                / "data"
                                / "annotations"
                                / "masks"
                                / row["split"]
                                / f"{Path(rewrite_path(row['segmented_path'])).stem}.png"
                            ).is_file()
                            else ""
                        ),
                        "split": row["split"],
                    }
                )

    output = manifest_dir / "manifest.csv"
    write_manifest(rows, output)
    issues = validate_manifest(rows, project_root)
    print(
        f"wrote {len(rows)} rows to {output.relative_to(project_root)} "
        f"with {len(issues)} path issues"
    )
    for issue in issues[:20]:
        print(issue)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
