import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from blight_segment.data.audit import audit_dataset


def test_audit_warns_about_unreferenced_masks_without_deleting(tmp_path: Path) -> None:
    image_path = tmp_path / "data" / "leaf.png"
    image_path.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    annotation_dir = tmp_path / "data" / "annotations" / "labelme_json"
    mask_dir = tmp_path / "data" / "annotations" / "masks"
    annotation_dir.mkdir(parents=True)
    referenced_mask = mask_dir / "train" / "leaf.png"
    referenced_mask.parent.mkdir(parents=True)
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(referenced_mask)
    extra_mask = mask_dir / "legacy.png"
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(extra_mask)
    annotation_path = annotation_dir / "leaf.json"
    annotation_path.write_text(
        json.dumps(
            {
                "imageWidth": 8,
                "imageHeight": 8,
                "shapes": [],
            }
        ),
        encoding="utf-8",
    )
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
                "class_name": "late_blight",
                "color_path": "data/leaf.png",
                "segmented_path": "data/leaf.png",
                "annotation_json": "data/annotations/labelme_json/leaf.json",
                "mask_path": "data/annotations/masks/train/leaf.png",
                "split": "train",
            }
        )

    summary, errors, warnings = audit_dataset(
        manifest_path, tmp_path, annotation_dir, mask_dir
    )
    assert not errors
    assert summary["annotated_by_split"] == {"train": 1}
    assert any("not referenced" in warning for warning in warnings)
    assert extra_mask.is_file()
