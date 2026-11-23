#!/usr/bin/env python3
"""Validate existing manifest splits; do not resplit annotated data."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from blight_segment.data.manifest import read_manifest, validate_manifest


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    manifest_path = project_root / "data" / "manifest" / "manifest.csv"
    rows = read_manifest(manifest_path)
    issues = validate_manifest(rows, project_root)
    counts = Counter(row["split"] for row in rows)
    print(f"rows={len(rows)} split_counts={dict(counts)} issues={len(issues)}")
    for issue in issues[:20]:
        print(issue)
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
