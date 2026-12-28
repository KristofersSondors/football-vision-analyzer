import numpy as np
import pytest

from football_vision.training.detector_identity_sampling import appearance_hard_batch


def test_hard_batch_preserves_four_distinct_frames_per_person_and_is_reproducible():
    labels = np.repeat(np.arange(12), 6)
    frames = np.tile(np.arange(6), 12)
    teacher = np.repeat(np.eye(12), 6, axis=0)
    a, ids = appearance_hard_batch(labels, frames, teacher, rng=np.random.default_rng(42))
    b, ids_b = appearance_hard_batch(labels, frames, teacher, rng=np.random.default_rng(42))
    assert np.array_equal(a, b) and np.array_equal(ids, ids_b)
    assert len(a) == 32 and len(np.unique(ids)) == 8
    for key in np.unique(ids):
        assert len(set(frames[a[ids == key]])) == 4


def test_correlated_mirrors_cannot_supply_distinct_source_moments():
    with pytest.raises(ValueError):
        appearance_hard_batch(
            np.repeat(np.arange(8), 8), np.zeros(64), np.ones((64, 4)), rng=np.random.default_rng(0)
        )


def test_bad_feature_rows_and_nonfinite_values_are_rejected():
    for teacher in [np.ones((1, 4)), np.full((32, 4), np.nan)]:
        with pytest.raises(ValueError):
            appearance_hard_batch(
                np.repeat(np.arange(8), 4),
                np.tile(np.arange(4), 8),
                teacher,
                rng=np.random.default_rng(0),
            )
