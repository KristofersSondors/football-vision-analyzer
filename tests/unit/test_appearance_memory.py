import numpy as np
import pytest

from football_vision.tracking.appearance_memory import AppearanceMemory


def test_memory_does_not_admit_occluded_or_repeated_neighbour_views():
    bank = AppearanceMemory()
    assert not bank.add(1, [1, 0], timestamp_seconds=0, clean=False)
    assert bank.similarities(np.ones((1, 2)))[0] == []
    assert bank.add(1, [1, 0], timestamp_seconds=0, clean=True)
    assert not bank.add(1, [1, 0], timestamp_seconds=0.1, clean=True)
    assert bank.add(1, [0, 1], timestamp_seconds=0.5, clean=True)
    with pytest.raises(ValueError):
        bank.add(1, [0, 1], timestamp_seconds=0.5, clean=True)


def test_view_memory_is_bounded_normalized_and_reset_at_cut():
    bank = AppearanceMemory(capacity=3, top_k=2)
    for i in range(5):
        bank.add(1, [2, 0], timestamp_seconds=i, clean=True)
    ids, scores = bank.similarities(np.array([[1, 0], [0, 1]]))
    assert ids == [1] and len(bank._data[1]) == 3
    np.testing.assert_allclose(scores[:, 0], [1, 0])
    bank.reset()
    assert bank.similarities(np.ones((2, 2)))[1].shape == (2, 0)


def test_memory_rejects_zero_or_nonfinite_features_and_wrong_dimensions():
    bank = AppearanceMemory()
    with pytest.raises(ValueError):
        bank.add(1, [0, 0], timestamp_seconds=0, clean=True)
    bank.add(1, [1, 0], timestamp_seconds=0, clean=True)
    with pytest.raises(ValueError):
        bank.similarities(np.ones((1, 3)))
    with pytest.raises(ValueError):
        bank.similarities(np.array([[float("nan"), 0]]))
