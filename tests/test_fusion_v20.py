import numpy as np
from fusion_v20 import fuse


def test_short_bridge():
    y = np.array([[t, t, 0, t + 10, 30, 0.9, 1] for t in range(60)], float)
    for start, expected in [(13, 1), (40, 0)]:
        x = np.vstack((y[:10], y[start : start + 10]))
        x[10:, 6] = 2
        rows, links, fill = fuse(x, y, y, True, True, True)
        assert np.array_equal(rows[:, :6], x[:, :6])
        assert len(links) == expected and not fill
        assert len(set(rows[:, 6])) == 2 - expected
        assert not fuse(x, y, x, True, True, True)[1]


def test_fill():
    y = np.array([[t, t, 0, t + 10, 30, 0.9, 1] for t in range(20)], float)
    rows, links, fill = fuse(np.delete(y, 10, axis=0), y, y, True)
    assert np.array_equal(rows, y) and not links and len(fill) == 1
