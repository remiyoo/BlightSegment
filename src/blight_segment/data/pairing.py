from __future__ import annotations

import re
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def source_key(path: Path, segmented: bool) -> str:
    key = re.sub(r"_\d+$", "", path.stem)
    if segmented:
        key = re.sub(r"_final_masked$", "", key, flags=re.IGNORECASE)
    return key


def image_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def pair_class(data_root: Path, class_name: str) -> list[tuple[Path, Path]]:
    directory_name = {
        "healthy": "healthy",
        "late_blight": "late_blight",
    }[class_name]
    class_root = data_root / directory_name
    colors = {
        source_key(path, segmented=False): path
        for path in image_files(class_root / "color")
    }
    segmented = {
        source_key(path, segmented=True): path
        for path in image_files(class_root / "segmented")
    }

    missing_color = sorted(set(segmented) - set(colors))
    missing_segmented = sorted(set(colors) - set(segmented))
    if missing_color or missing_segmented:
        raise ValueError(
            f"{class_name}: missing color={len(missing_color)}, "
            f"missing segmented={len(missing_segmented)}"
        )
    return [(colors[key], segmented[key]) for key in sorted(colors)]
