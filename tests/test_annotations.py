import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from blight_segment.data.annotations import labelme_json_to_mask


def test_labelme_json_to_mask() -> None:
    annotation = {
        "imageWidth": 4,
        "imageHeight": 4,
        "shapes": [
            {
                "label": "disease",
                "shape_type": "polygon",
                "points": [[1, 1], [3, 1], [3, 3], [1, 3]],
            }
        ],
    }
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        json_path = directory / "sample.json"
        mask_path = directory / "mask.png"
        json_path.write_text(json.dumps(annotation), encoding="utf-8")
        labelme_json_to_mask(json_path, mask_path)
        mask = np.asarray(Image.open(mask_path))
        assert mask.shape == (4, 4)
        assert set(np.unique(mask)) <= {0, 255}
