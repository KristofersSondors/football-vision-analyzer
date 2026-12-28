import cv2
import numpy as np
from flow_v28 import trace
from score_flow_v28 import correct


def test_translation():
    rng = np.random.default_rng(42)
    a = rng.integers(0, 256, (160, 160), dtype=np.uint8)
    a = cv2.GaussianBlur(a, (5, 5), 1)
    b = np.roll(a, 3, axis=1)
    error, fraction = trace(a, b, np.array([60, 50, 80, 100]), np.array([63, 50, 83, 100]))
    assert error < 0.03 and fraction > 0.5


def test_jump():
    x = np.array(
        [
            [0, 0, 0, 10, 20, 0.8, 1],
            [1, 0, 14, 10, 34, 0.8, 2],
            [2, 0, 0, 10, 20, 0.8, 2],
            [3, 0, 14, 10, 34, 0.8, 2],
            [4, 0, 0, 10, 20, 0.8, 1],
        ],
        float,
    )
    c = [[2, 0, 4, 1, 3, 0.04, [0.05, 0.5], [0.05, 0.5], [0.7, 1], [0.7, 1]]]
    y, _ = correct(x, c, 0.1, 0.25, 0.3, "jump")
    assert y[2, 6] == 1 and np.array_equal(x[:, :6], y[:, :6])
    x[3, 1:5] += 10
    assert not correct(x, c, 0.1, 0.25, 0.3, "jump")[1]["moves"]
