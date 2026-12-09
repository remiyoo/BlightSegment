from __future__ import annotations

import random

import numpy as np
import torch
from torch.utils.data import Dataset

from blight_segment.data.dataset import SegmentationSample


class TorchSegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        samples: list[SegmentationSample],
        augment: bool = False,
    ) -> None:
        self.samples = samples
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[index]
        image = sample.image.copy()
        mask = sample.mask.copy()
        if self.augment:
            if random.random() < 0.5:
                image, mask = np.fliplr(image), np.fliplr(mask)
            if random.random() < 0.5:
                image, mask = np.flipud(image), np.flipud(mask)
            turns = random.randrange(4)
            if turns:
                image, mask = np.rot90(image, turns), np.rot90(mask, turns)
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image.transpose(2, 0, 1))
        ).float() / 255.0
        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(mask[None])
        ).float()
        return image_tensor, mask_tensor
