from __future__ import annotations

from pathlib import Path

import gradio as gr
import numpy as np

from app.model_loader import SegmentationPredictor


def build_demo(checkpoint_path: Path) -> gr.Interface:
    predictor = SegmentationPredictor(checkpoint_path)

    def segment(
        image: np.ndarray | None, threshold: float
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        if image is None:
            return None, None, None
        return predictor.predict(image, threshold)

    return gr.Interface(
        fn=segment,
        inputs=[
            gr.Image(type="numpy", image_mode="RGB", label="Input image"),
            gr.Slider(0.0, 1.0, value=float(predictor.checkpoint["threshold"]), step=0.01, label="Probability threshold"),
        ],
        outputs=[
            gr.Image(type="numpy", image_mode="L", label="Binary lesion mask"),
            gr.Image(type="numpy", image_mode="L", label="Probability map"),
            gr.Image(type="numpy", image_mode="RGB", label="Overlay"),
        ],
        title="Potato Late Blight Segmentation",
        description=(
            f"Checkpoint input variant: {predictor.checkpoint['input_variant']}. "
            "The slider changes only the display threshold."
        ),
    )
