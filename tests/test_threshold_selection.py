import numpy as np
import pytest

pytest.importorskip("torch")
from blight_segment.models.deep.trainer import select_threshold


def test_threshold_selection_uses_validation_targets() -> None:
    probabilities = [np.array([[0.1, 0.8], [0.7, 0.4]])]
    targets = [np.array([[0, 1], [1, 0]], dtype=np.uint8)]
    threshold, metrics = select_threshold(probabilities, targets, [0.3, 0.5, 0.9])
    assert threshold == 0.5
    assert metrics["dice"] == 1.0
