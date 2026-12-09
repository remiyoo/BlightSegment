import csv
from pathlib import Path

import numpy as np

from blight_segment.data.dataset import SegmentationSample
from blight_segment.evaluation.report import write_evaluation_report


def test_report_separates_disease_metrics_from_healthy_false_positives(
    tmp_path: Path,
) -> None:
    disease_mask = np.array([[1, 0], [0, 0]], dtype=np.uint8)
    samples = [
        SegmentationSample(
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            mask=disease_mask,
            row={
                "index": "1",
                "class_name": "late_blight",
                "segmented_path": "leaf_a.png",
            },
        ),
        SegmentationSample(
            image=np.zeros((2, 2, 3), dtype=np.uint8),
            mask=np.zeros((2, 2), dtype=np.uint8),
            row={
                "index": "2",
                "class_name": "healthy",
                "segmented_path": "leaf_b.png",
            },
        ),
    ]
    summary = write_evaluation_report(
        samples,
        [disease_mask, np.array([[0, 1], [0, 0]], dtype=np.uint8)],
        tmp_path / "report",
        "test",
        "segmented",
        "val",
        0.5,
    )

    assert summary["late_blight_mean_metrics"]["dice"] == 1.0
    assert summary["healthy_mean_false_positive_area_fraction"] == 0.25
    with (tmp_path / "report" / "per_image_metrics.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["dice"] == "1.0"
    assert rows[1]["dice"] == ""
    assert rows[1]["false_positive_area_fraction"] == "0.25"
