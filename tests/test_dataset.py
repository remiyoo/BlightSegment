import csv
from pathlib import Path

import numpy as np
from PIL import Image

from blight_segment.data.dataset import load_manifest_samples


def test_healthy_samples_get_in_memory_zero_masks(tmp_path: Path) -> None:
    image_path = tmp_path / "healthy.png"
    Image.fromarray(np.full((8, 8, 3), 100, dtype=np.uint8)).save(image_path)
    manifest_path = tmp_path / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "index",
                "class_name",
                "color_path",
                "segmented_path",
                "annotation_json",
                "mask_path",
                "split",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "index": "0",
                "class_name": "healthy",
                "color_path": "healthy.png",
                "segmented_path": "healthy.png",
                "annotation_json": "",
                "mask_path": "",
                "split": "train",
            }
        )

    samples = load_manifest_samples(
        manifest_path, tmp_path, "train", input_variant="color", include_healthy=True
    )
    assert len(samples) == 1
    assert samples[0].mask.shape == (8, 8)
    assert not samples[0].mask.any()
