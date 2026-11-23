from tempfile import TemporaryDirectory
from pathlib import Path

from blight_segment.data.manifest import validate_manifest


def test_manifest_reports_missing_annotation_and_mask() -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "color.jpg").touch()
        (root / "segmented.jpg").touch()
        rows = [
            {
                "color_path": "color.jpg",
                "segmented_path": "segmented.jpg",
                "annotation_json": "missing.json",
                "mask_path": "missing.png",
            }
        ]
        issues = validate_manifest(rows, root)
        assert any("missing annotation JSON" in issue for issue in issues)
        assert any("missing mask" in issue for issue in issues)
