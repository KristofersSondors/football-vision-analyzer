import pytest

from football_vision.training.hard_player_sampling import (
    balanced_epoch_indices,
    difficult_context_cases,
    focused_bounds,
)


def test_tiny_and_overlap_are_measured_geometry_not_guessed_visibility():
    cases = difficult_context_cases(
        [[0, 0, 20, 30], [5, 0, 20, 30], [100, 0, 20, 60]],
        [[100, 0, 120, 60, 0.9], [200, 0, 220, 60, 0.8]],
    )
    assert [i for i, _ in cases["tiny"]] == [0, 1]
    assert [i for i, _ in cases["overlap"]] == [0, 1]
    assert cases["negative"] == [(1, 0.8)]


def test_confident_correct_boxes_are_not_hard_misses_and_crops_are_bounded():
    cases = difficult_context_cases([[0, 0, 20, 30]], [[0, 0, 20, 30, 0.9]])
    assert cases == {"tiny": [], "overlap": [], "negative": []}
    for cohort in cases:
        left, top, right, bottom = focused_bounds(
            [0, 0, 20, 30], width=1280, height=768, cohort=cohort, serial=0
        )
        assert 0 <= left < right <= 1280 and 0 <= top < bottom <= 768


def test_exact_balanced_epochs_have_replay_are_reproducible_and_vary_by_epoch():
    cohorts = {"replay": [0, 1, 2], "tiny": [3], "overlap": [4], "negative": [5]}
    a, count = balanced_epoch_indices(cohorts, seed=1, epoch=0)
    assert len(a) == 1800
    assert count == {"replay": 720, "tiny": 450, "overlap": 450, "negative": 180}
    assert (a, count) == balanced_epoch_indices(cohorts, seed=1, epoch=0)
    assert a != balanced_epoch_indices(cohorts, seed=1, epoch=1)[0]


def test_empty_or_overlapping_cohorts_cannot_silently_replace_hard_sampling():
    with pytest.raises(ValueError):
        balanced_epoch_indices(
            {"replay": [0], "tiny": [], "overlap": [1], "negative": [2]}, seed=1, epoch=0
        )
