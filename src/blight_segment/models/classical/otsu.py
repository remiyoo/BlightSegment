from __future__ import annotations

import cv2
import numpy as np

from .morphology import apply_morphology


class OtsuThreshold:
    def __init__(self, channel: str = "v", morph_open: int = 3, morph_close: int = 5) -> None:
        self.channel = channel.lower()
        self.morph_open = morph_open
        self.morph_close = morph_close

    def predict(self, image: np.ndarray) -> np.ndarray:
        if self.channel == "l":
            channel = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 0]
        elif self.channel == "a":
            channel = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[:, :, 1]
        else:
            channel = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[:, :, 2]
        channel = cv2.GaussianBlur(channel, (3, 3), 0)
        _, binary = cv2.threshold(
            channel,
            0,
            1,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )
        return apply_morphology(
            binary,
            open_size=self.morph_open,
            close_size=self.morph_close,
        )


class AdaptiveThreshold:
    def __init__(self, block_size: int = 21, offset: int = 5) -> None:
        self.block_size = block_size if block_size % 2 == 1 else block_size + 1
        self.offset = offset

    def predict(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        binary = cv2.adaptiveThreshold(
            gray,
            1,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            self.block_size,
            self.offset,
        )
        return apply_morphology(binary, open_size=3, close_size=5)
