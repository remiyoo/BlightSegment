from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def labelme_json_to_mask(
    json_path: Path,
    output_path: Path,
    label: str = "disease",
) -> tuple[int, int]:
    annotation = json.loads(json_path.read_text(encoding="utf-8"))
    width = int(annotation["imageWidth"])
    height = int(annotation["imageHeight"])
    mask = np.zeros((height, width), dtype=np.uint8)
    for shape in annotation["shapes"]:
        if shape.get("label") != label:
            continue
        points = np.asarray(shape["points"], dtype=np.int32)
        cv2.fillPoly(mask, [points], 1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask * 255, mode="L").save(output_path)
    return width, height
