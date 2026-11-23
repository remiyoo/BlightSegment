from __future__ import annotations

import numpy as np


def binary_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
) -> dict[str, float]:
    prediction = (prediction > 0).astype(np.uint8).ravel()
    target = (target > 0).astype(np.uint8).ravel()
    true_positive = np.count_nonzero(prediction * target)
    false_positive = np.count_nonzero(prediction * (1 - target))
    false_negative = np.count_nonzero((1 - prediction) * target)
    true_negative = np.count_nonzero((1 - prediction) * (1 - target))

    union = true_positive + false_positive + false_negative
    dice_denominator = 2 * true_positive + false_positive + false_negative
    return {
        "dice": float((2 * true_positive) / dice_denominator)
        if dice_denominator
        else 1.0,
        "iou": float(true_positive / union) if union else 1.0,
        "precision": float(true_positive / (true_positive + false_positive))
        if true_positive + false_positive
        else 1.0,
        "recall": float(true_positive / (true_positive + false_negative))
        if true_positive + false_negative
        else 1.0,
        "accuracy": float((true_positive + true_negative) / len(target)),
    }
