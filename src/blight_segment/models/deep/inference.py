from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .unet import UNetSmall


def load_unet_checkpoint(
    checkpoint_path: Path,
    device: torch.device | None = None,
) -> tuple[UNetSmall, dict[str, object], torch.device]:
    selected_device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    checkpoint = torch.load(
        checkpoint_path, map_location=selected_device, weights_only=True
    )
    model = UNetSmall(base_channels=int(checkpoint["base_channels"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.to(selected_device)
    model.eval()
    return model, checkpoint, selected_device


def predict_probability(
    model: UNetSmall,
    image: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("expected an RGB image with shape (height, width, 3)")
    tensor = torch.from_numpy(
        np.ascontiguousarray(image.transpose(2, 0, 1))
    ).float()[None].to(device) / 255.0
    with torch.inference_mode():
        return torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
