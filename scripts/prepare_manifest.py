"""Pair color and segmented images and record exact-content duplicates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
CLASS_DIRECTORIES = {
    "healthy": "Potato__healthy",
    "late_blight": "Potato__Late_blight",
}


@dataclass(frozen=True)
class Pair:
    class_name: str
    pair_key: str
    color_path: Path
    segmented_path: Path
    color_sha256: str
    segmented_sha256: str

    @property
    def pair_sha256(self) -> str: # Hash
        value = f"{self.color_sha256}:{self.segmented_sha256}"
        return hashlib.sha256(value.encode("ascii")).hexdigest()


def file_sha256(path: Path) -> str: # Bytewise comparison
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_key(stem: str, segmented: bool) -> str: 
    value = re.sub(r"_\d+$", "", stem)
    if segmented:
        value = re.sub(r"_final_masked$", "", value, flags=re.IGNORECASE)
    return value


def collect_pairs(class_name: str, class_root: Path) -> tuple[list[Pair], dict]:
    color_root = class_root / "color"
    segmented_root = class_root / "segmented"
    if not color_root.is_dir() or not segmented_root.is_dir():
        raise FileNotFoundError(
            f"Missing color or segmented directory under {class_root}"
        )

    colors: dict[str, list[Path]] = defaultdict(list)
    segmented: dict[str, list[Path]] = defaultdict(list)
    for path in sorted(color_root.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            colors[normalize_key(path.stem, False)].append(path)
    for path in sorted(segmented_root.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            segmented[normalize_key(path.stem, True)].append(path)

    pairs: list[Pair] = []
    for key in sorted(set(colors) & set(segmented)):
        if len(colors[key]) != len(segmented[key]):
            continue
        for color_path, segmented_path in zip(colors[key], segmented[key]):
            pairs.append(
                Pair(
                    class_name=class_name,
                    pair_key=key,
                    color_path=color_path,
                    segmented_path=segmented_path,
                    color_sha256=file_sha256(color_path),
                    segmented_sha256=file_sha256(segmented_path),
                )
            )

    summary = {
        "color_images": sum(len(paths) for paths in colors.values()),
        "segmented_images": sum(len(paths) for paths in segmented.values()),
        "paired_images": len(pairs),
        "missing_color_images": sum(
            len(paths) for key, paths in segmented.items() if key not in colors
        ),
        "missing_segmented_images": sum(
            len(paths) for key, paths in colors.items() if key not in segmented
        ),
        "pair_key_collisions": sum(
            len(paths) != len(segmented.get(key, [])) for key, paths in colors.items()
        ),
    }
    return pairs, summary


def relative_path(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def manifest_rows(pairs: list[Pair], root: Path) -> list[dict]:
    by_hash: dict[str, list[Pair]] = defaultdict(list)
    for pair in pairs:
        by_hash[f"{pair.class_name}:{pair.pair_sha256}"].append(pair)

    rows = []
    for pair in sorted(pairs, key=lambda p: (p.class_name, p.pair_key)):
        duplicate_group = by_hash[f"{pair.class_name}:{pair.pair_sha256}"]
        canonical = min(duplicate_group, key=lambda p: p.color_path.name)
        rows.append(
            {
                "sample_id": f"{pair.class_name}__{pair.pair_sha256[:12]}",
                "class_name": pair.class_name,
                "pair_key": pair.pair_key,
                "color_path": relative_path(pair.color_path, root),
                "segmented_path": relative_path(pair.segmented_path, root),
                "color_sha256": pair.color_sha256,
                "segmented_sha256": pair.segmented_sha256,
                "pair_sha256": pair.pair_sha256,
                "duplicate_group_size": len(duplicate_group),
                "is_exact_duplicate": len(duplicate_group) > 1,
                "is_canonical": pair == canonical,
                "split": "",
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "pairs_manifest.csv",
    )
    args = parser.parse_args()

    all_pairs: list[Pair] = []
    summary: dict[str, dict] = {}
    for class_name, directory in CLASS_DIRECTORIES.items():
        pairs, class_summary = collect_pairs(
            class_name, args.dataset_root / directory
        )
        all_pairs.extend(pairs)
        summary[class_name] = class_summary

    if not all_pairs:
        raise RuntimeError("No complete image pairs found.")

    rows = manifest_rows(all_pairs, args.dataset_root.parent)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    canonical = [row for row in rows if row["is_canonical"]]
    summary["total_rows"] = len(rows)
    summary["canonical_rows"] = len(canonical)
    summary["canonical_rows_by_class"] = dict(
        Counter(row["class_name"] for row in canonical)
    )
    summary["exact_duplicate_groups"] = sum(
        row["is_canonical"] and row["is_exact_duplicate"] for row in rows
    )
    summary["output"] = relative_path(args.output, args.dataset_root.parent)
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
