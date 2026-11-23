from __future__ import annotations

import cv2
import numpy as np


def pixel_features(image: np.ndarray) -> np.ndarray:
    rgb = image.astype(np.float32) / 255.0
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, :2] /= np.array([179.0, 255.0], dtype=np.float32)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab /= np.array([255.0, 255.0, 255.0], dtype=np.float32)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    local_mean = cv2.GaussianBlur(gray, (3, 3), 0)[..., None]
    local_std = cv2.Laplacian(gray, cv2.CV_32F)[..., None]
    height, width = gray.shape
    y, x = np.mgrid[0:height, 0:width]
    position = np.stack(
        (x / max(width - 1, 1), y / max(height - 1, 1)),
        axis=2,
    )
    return np.concatenate(
        (rgb, hsv, lab, local_mean, local_std, position),
        axis=2,
    ).reshape(-1, 13)
