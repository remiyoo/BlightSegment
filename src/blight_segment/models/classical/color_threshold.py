from __future__ import annotations

import cv2
import numpy as np

from .morphology import apply_morphology


class HSVThreshold:
    def __init__(
        self,
        sat_min: int = 20,
        hue_max: int = 45,
        value_max: int = 220,
        morph_open: int = 3,
        morph_close: int = 5,
    ) -> None:
        self.sat_min = sat_min
        self.hue_max = hue_max
        self.value_max = value_max
        self.morph_open = morph_open
        self.morph_close = morph_close

    def predict(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hue, saturation, value = cv2.split(hsv)
        candidate = (
            (hue <= self.hue_max)
            & (saturation >= self.sat_min)
            & (value <= self.value_max)
        )
        return apply_morphology(
            candidate,
            open_size=self.morph_open,
            close_size=self.morph_close,
        )


class LABThreshold:
    def __init__(
        self,
        dark_threshold: int = 150,
        morph_open: int = 3,
        morph_close: int = 5,
    ) -> None:
        self.dark_threshold = dark_threshold
        self.morph_open = morph_open
        self.morph_close = morph_close

    def predict(self, image: np.ndarray) -> np.ndarray:
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        candidate = lab[:, :, 0] <= self.dark_threshold
        return apply_morphology(
            candidate,
            open_size=self.morph_open,
            close_size=self.morph_close,
        )
