from __future__ import annotations

import numpy as np


def segmentation_overlay(
    image: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    overlay = image.astype(np.float32).copy()
    target = target > 0
    prediction = prediction > 0
    colors = np.zeros_like(overlay)
    colors[target & prediction] = (255, 220, 0)
    colors[target & ~prediction] = (0, 80, 255)
    colors[prediction & ~target] = (255, 40, 40)
    selected = target | prediction
    overlay[selected] = (
        (1.0 - alpha) * overlay[selected] + alpha * colors[selected]
    )
    return np.clip(overlay, 0, 255).astype(np.uint8)
