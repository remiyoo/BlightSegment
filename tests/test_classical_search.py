import pytest

from blight_segment.evaluation.classical_search import (
    choose_best_candidate,
    expand_parameter_grid,
)


def test_expand_parameter_grid() -> None:
    assert expand_parameter_grid({"hue": [30, 45], "sat": [0, 20]}) == [
        {"hue": 30, "sat": 0},
        {"hue": 30, "sat": 20},
        {"hue": 45, "sat": 0},
        {"hue": 45, "sat": 20},
    ]


def test_choose_best_candidate_uses_healthy_false_positive_as_tie_break() -> None:
    results = [
        {"cv_dice_mean": 0.7, "cv_healthy_fp_area_mean": 0.02, "value": 1},
        {"cv_dice_mean": 0.7, "cv_healthy_fp_area_mean": 0.01, "value": 2},
        {"cv_dice_mean": 0.6, "cv_healthy_fp_area_mean": 0.0, "value": 3},
    ]
    assert choose_best_candidate(results)["value"] == 2


def test_choose_best_candidate_respects_healthy_false_positive_limit() -> None:
    results = [
        {"cv_dice_mean": 0.8, "cv_healthy_fp_area_mean": 0.9, "value": 1},
        {"cv_dice_mean": 0.6, "cv_healthy_fp_area_mean": 0.2, "value": 2},
    ]
    assert choose_best_candidate(results, max_healthy_fp_area=0.25)["value"] == 2


def test_expand_parameter_grid_rejects_empty_candidates() -> None:
    with pytest.raises(ValueError):
        expand_parameter_grid({"threshold": []})
