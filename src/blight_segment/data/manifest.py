from __future__ import annotations

import csv
from pathlib import Path

FIELD_NAMES = ("index", "class_name", "color_path", "segmented_path", "split")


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
    return issues
