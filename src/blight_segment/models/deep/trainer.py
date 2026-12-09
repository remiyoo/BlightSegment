from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from blight_segment.data.dataset import SegmentationSample
from blight_segment.evaluation.metrics import binary_metrics
from .dataset import TorchSegmentationDataset
from .losses import BCEDiceLoss
from .unet import UNetSmall


def threshold_sweep(
    probabilities: list[np.ndarray],
    targets: list[np.ndarray],
    candidates: list[float],
) -> dict[float, float]:
    if not probabilities or len(probabilities) != len(targets):
        raise ValueError("probabilities and targets must be non-empty and aligned")
    if not candidates:
        raise ValueError("threshold candidates must not be empty")
    scores: dict[float, float] = {}
    for threshold in candidates:
        metrics = [
            binary_metrics(probability >= threshold, target)
            for probability, target in zip(probabilities, targets)
        ]
        scores[threshold] = float(np.mean([item["dice"] for item in metrics]))
    return scores


def select_threshold(
    probabilities: list[np.ndarray],
    targets: list[np.ndarray],
    candidates: list[float],
) -> tuple[float, dict[str, float]]:
    scores = threshold_sweep(probabilities, targets, candidates)
    best_threshold = max(scores, key=scores.get)
    metrics = [
        binary_metrics(probability >= best_threshold, target)
        for probability, target in zip(probabilities, targets)
    ]
    return best_threshold, {
        name: float(np.mean([item[name] for item in metrics]))
        for name in metrics[0]
    }


def _predict_probabilities(
    model: UNetSmall,
    samples: list[SegmentationSample],
    device: torch.device,
) -> list[np.ndarray]:
    model.eval()
    tensors = [
        torch.from_numpy(
            np.ascontiguousarray(sample.image.transpose(2, 0, 1))
        ).float()
        / 255.0
        for sample in samples
    ]
    probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        batch_size = 8
        for start in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[start : start + batch_size]).to(device)
            batch_probabilities = torch.sigmoid(model(batch))[:, 0].cpu().numpy()
            probabilities.extend(batch_probabilities)
    return probabilities


def train_unet(
    train_samples: list[SegmentationSample],
    val_samples: list[SegmentationSample],
    output_dir: Path,
    config: dict[str, object],
    input_variant: str,
) -> dict[str, object]:
    if not train_samples or not val_samples:
        raise ValueError("training and validation samples must both be non-empty")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNetSmall(base_channels=int(config["base_channels"])).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["learning_rate"])
    )
    loss_function = BCEDiceLoss(float(config["dice_weight"]))
    train_loader = DataLoader(
        TorchSegmentationDataset(train_samples, augment=True),
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=0,
    )
    disease_indices = [
        index
        for index, sample in enumerate(val_samples)
        if sample.row["class_name"] == "late_blight"
    ]
    if not disease_indices:
        raise ValueError("validation split has no annotated Late Blight samples")
    validation_targets = [val_samples[index].mask for index in disease_indices]
    thresholds = [float(value) for value in config["thresholds"]]
    best_dice = -1.0
    history: list[dict[str, object]] = []
    output_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(int(config["epochs"])):
        model.train()
        losses = []
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(images), masks)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))

        validation_probabilities = _predict_probabilities(
            model, val_samples, device
        )
        disease_probabilities = [
            validation_probabilities[index] for index in disease_indices
        ]
        threshold, metrics = select_threshold(
            disease_probabilities, validation_targets, thresholds
        )
        sweep = threshold_sweep(
            disease_probabilities, validation_targets, thresholds
        )
        healthy_indices = [
            index
            for index, sample in enumerate(val_samples)
            if sample.row["class_name"] == "healthy"
        ]
        healthy_fp_fraction = (
            float(
                np.mean(
                    [
                        (validation_probabilities[index] >= threshold).mean()
                        for index in healthy_indices
                    ]
                )
            )
            if healthy_indices
            else 0.0
        )
        record = {
            "epoch": float(epoch + 1),
            "train_loss": float(np.mean(losses)),
            "val_dice": metrics["dice"],
            "val_iou": metrics["iou"],
            "val_threshold": threshold,
            "val_threshold_sweep": {
                str(key): value for key, value in sweep.items()
            },
            "val_healthy_false_positive_area_fraction": healthy_fp_fraction,
        }
        history.append(record)
        if metrics["dice"] > best_dice:
            best_dice = metrics["dice"]
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "input_variant": input_variant,
                    "base_channels": int(config["base_channels"]),
                    "threshold": threshold,
                    "epoch": epoch + 1,
                    "validation_metrics": metrics,
                    "validation_threshold_sweep": {
                        str(key): value for key, value in sweep.items()
                    },
                },
                output_dir / "best.pt",
            )
            (output_dir / "selection.json").write_text(
                json.dumps(
                    {
                        "split": "val",
                        "input_variant": input_variant,
                        "threshold": threshold,
                        "metrics": metrics,
                        "threshold_sweep": {
                            str(key): value for key, value in sweep.items()
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

    (output_dir / "history.json").write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )
    metadata = {
        "input_variant": input_variant,
        "device": str(device),
        "num_train_samples": len(train_samples),
        "num_validation_samples": len(val_samples),
        "best_validation_dice": best_dice,
        "best_checkpoint": "best.pt",
    }
    (output_dir / "metrics.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata
