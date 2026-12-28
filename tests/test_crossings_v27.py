import numpy as np
from crossings_v27 import assign, correct, windows


def test_long_three_track_contact():
    x = np.array(
        [[t, k * 10, 0, k * 10 + 12, 40, 0.9, k] for t in range(90) for k in range(3)], float
    )
    assert list(windows(x))
    assert not list(windows(x[x[:, 6] < 2]))
    assert not list(windows(x[x[:, 0] < 25]))


def test_assignment_and_abstention():
    assert assign(np.array([[1.0, 0, 1], [1, 1, 0], [0, 1, 1]]), [0, 1, 2]).tolist() == [1, 2, 0]
    assert assign(np.zeros((3, 3)), [1, 0, 2]).tolist() == [1, 0, 2]


def test_overlapping_changes():
    x = np.array([[0, k, 0, k + 10, 40, 0.9, k] for k in range(3)], float)
    y, stats = correct(
        x, [(0.5, 4, 4, [(0, 1), (1, 0)]), (0.4, 4, 4, [(1, 2), (2, 1)])], 2, 0.5, 0.1
    )
    assert len(stats["moves"]) == 1 and y[:, 6].tolist() == [1, 0, 2]
    assert np.array_equal(x[:, :6], y[:, :6])
