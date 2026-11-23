from __future__ import annotations

import cv2
import numpy as np


def apply_morphology(
    mask: np.ndarray,
    open_size: int = 3,
    close_size: int = 5,
) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8)
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (open_size, open_size),
    )
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_size, close_size),
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
