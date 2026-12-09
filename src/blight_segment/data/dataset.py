from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .manifest import read_manifest


@dataclass(frozen=True)
class SegmentationSample:
    image: np.ndarray
    mask: np.ndarray
    row: dict[str, str]


def load_manifest_samples(
    manifest_path: Path,
    project_root: Path,
    split: str,
    input_variant: str = "segmented",
    include_healthy: bool = False,
) -> list[SegmentationSample]:
    if input_variant not in {"color", "segmented"}:
        raise ValueError(f"unsupported input variant: {input_variant}")

    samples: list[SegmentationSample] = []
    for row in read_manifest(manifest_path):
        if row.get("split") != split:
            continue
        class_name = row.get("class_name")
        if class_name == "healthy":
            if not include_healthy:
                continue
            mask = None
        elif class_name == "late_blight":
            mask_value = row.get("mask_path", "")
            if not mask_value:
                continue
            mask_path = project_root / mask_value
            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)
            with Image.open(mask_path) as source:
                mask = (np.asarray(source.convert("L")) > 127).astype(np.uint8)
        else:
            raise ValueError(f"unknown class in manifest: {class_name}")

        image_path = project_root / row[f"{input_variant}_path"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        with Image.open(image_path) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.uint8)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
        elif mask.shape != image.shape[:2]:
            raise ValueError(
                f"image/mask size mismatch for manifest index {row['index']}: "
                f"{image.shape[:2]} != {mask.shape}"
            )
        samples.append(SegmentationSample(image=image, mask=mask, row=row))
    return samples
