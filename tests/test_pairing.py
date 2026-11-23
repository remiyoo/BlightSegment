from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from blight_segment.data.pairing import pair_class


def test_pair_missing_file_raises() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "healthy" / "color").mkdir(parents=True)
        (root / "healthy" / "segmented").mkdir(parents=True)
        Image.new("RGB", (2, 2)).save(
            root / "healthy" / "color" / "leaf.JPG"
        )
        try:
            pair_class(root, "healthy")
        except ValueError:
            return
        raise AssertionError("missing segmented pair should raise ValueError")
