from __future__ import annotations

import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    def __init__(self, dice_weight: float = 1.0) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.binary_cross_entropy = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        bce = self.binary_cross_entropy(logits, target)
        probabilities = torch.sigmoid(logits)
        dimensions = tuple(range(1, target.ndim))
        intersection = (probabilities * target).sum(dim=dimensions)
        denominator = probabilities.sum(dim=dimensions) + target.sum(dim=dimensions)
        dice_loss = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0))
        return bce + self.dice_weight * dice_loss.mean()
