from __future__ import annotations

from itertools import product
from typing import Any


def expand_parameter_grid(
    grid: dict[str, list[Any]],
) -> list[dict[str, Any]]:
    if not grid:
        raise ValueError("parameter grid must not be empty")
    keys = list(grid)
    if any(not values for values in grid.values()):
        raise ValueError("parameter candidate lists must not be empty")
    return [
        dict(zip(keys, values))
        for values in product(*(grid[key] for key in keys))
    ]


def choose_best_candidate(
    candidates: list[dict[str, Any]],
    max_healthy_fp_area: float | None = None,
) -> dict[str, Any]:
    if not candidates:
        raise ValueError("candidate results must not be empty")
    eligible = candidates
    if max_healthy_fp_area is not None:
        eligible = [
            row
            for row in candidates
            if float(row["cv_healthy_fp_area_mean"])
            <= max_healthy_fp_area + 1e-12
        ]
    if not eligible:
        raise ValueError(
            "no candidate satisfies the Healthy false-positive constraint"
        )
    return max(
        eligible,
        key=lambda row: (
            float(row["cv_dice_mean"]),
            -float(row["cv_healthy_fp_area_mean"]),
        ),
    )
