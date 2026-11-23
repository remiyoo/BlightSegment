from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SegmentationMethod(ABC):
    @abstractmethod
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Return a binary uint8 mask."""
