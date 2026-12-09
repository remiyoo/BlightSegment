#!/usr/bin/env python3
"""Audit manifest, annotations, masks, and existing splits without repartitioning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from blight_segment.data.audit import audit_dataset


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    manifest_path = project_root / "data" / "manifest" / "manifest.csv"
    summary, errors, warnings = audit_dataset(
        manifest_path,
        project_root,
        project_root / "data" / "annotations" / "labelme_json",
        project_root / "data" / "annotations" / "masks",
    )
    print(summary)
    print(f"errors={len(errors)} warnings={len(warnings)}")
    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors[:50]:
        print(f"ERROR: {error}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
