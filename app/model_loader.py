from __future__ import annotations

from pathlib import Path

import numpy as np

from blight_segment.models.deep.inference import (
    load_unet_checkpoint,
    predict_probability,
)


class SegmentationPredictor:
    def __init__(self, checkpoint_path: Path) -> None:
        self.model, self.checkpoint, self.device = load_unet_checkpoint(
            checkpoint_path
        )

    def predict(
        self,
        image: np.ndarray,
        threshold: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rgb = np.asarray(image, dtype=np.uint8)
        probability = predict_probability(self.model, rgb, self.device)
        mask = (probability >= threshold).astype(np.uint8) * 255
        overlay = rgb.copy()
        selected = mask > 0
        overlay[selected] = (
            0.55 * overlay[selected] + 0.45 * np.array([255, 40, 40])
        ).astype(np.uint8)
        return mask, np.clip(probability * 255, 0, 255).astype(np.uint8), overlay
