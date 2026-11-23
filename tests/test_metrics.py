import numpy as np

from blight_segment.evaluation.metrics import binary_metrics


def test_perfect_mask() -> None:
    target = np.ones((4, 4), dtype=np.uint8)
    metrics = binary_metrics(target, target)
    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0


def test_empty_mask() -> None:
    prediction = np.zeros((4, 4), dtype=np.uint8)
    target = np.zeros((4, 4), dtype=np.uint8)
    metrics = binary_metrics(prediction, target)
    assert metrics["dice"] == 1.0
    assert metrics["iou"] == 1.0
