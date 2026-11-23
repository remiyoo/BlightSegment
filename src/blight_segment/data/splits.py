from __future__ import annotations

import random


def assign_split(size: int, seed: int) -> list[str]:
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    train_size = int(size * 0.70)
    val_size = round(size * 0.15)
    assignments = ["test"] * size
    for index in indices[:train_size]:
        assignments[index] = "train"
    for index in indices[train_size : train_size + val_size]:
        assignments[index] = "val"
    return assignments
