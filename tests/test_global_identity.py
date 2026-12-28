import numpy as np
import pytest

from football_vision.tracking.global_identity import assign, optimize, paths


def test_optimum_beats_greedy():
    assert assign(4, {(0, 2): 0.9, (1, 2): 0.8, (0, 3): 0.7}) == {(1, 2), (0, 3)}


def test_illegal_edges():
    with pytest.raises(ValueError):
        assign(2, {(1, 0): 1})
    with pytest.raises(ValueError):
        paths(np.zeros((3, 7)), {(0, 2), (1, 2)})


def test_cover_preserves_boxes_and_splits():
    x = np.array([[i, 0, 0, 20, 50, 0.8, 1] for i in range(5)])
    y = paths(x, {(0, 1), (1, 3), (3, 4)})
    assert len(set(y[:, 6])) == 2 and y[2, 6] != y[0, 6]
    assert np.array_equal(x[:, :6], y[:, :6])


def test_short_context_rejected():
    x = np.array([[i, 0, 0, 20, 50, 0.8, int(i >= 2)] for i in range(5)])
    g = ({(0, 1): 1, (2, 3): 1, (3, 4): 1}, [(1, 2, 0.1, 30, 0.9)])
    assert len(set(optimize(x, g)[:, 6])) == 1
    assert np.array_equal(optimize(x, g, support=3), x)
