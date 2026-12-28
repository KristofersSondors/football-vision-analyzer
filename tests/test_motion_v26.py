import numpy as np
from motion_v26 import curve, proposals, repair


def test_constant_velocity_and_reversal():
    p = np.array([20.0, 30.0])
    v = np.array([2.0, -0.8])
    q = p + 25 * v
    f = np.arange(26)
    np.testing.assert_allclose(curve(p, q, v, v, 25, f), p + f[:, None] * v)
    np.testing.assert_allclose(curve(p, q, v, v, 25, f), curve(q, p, -v, -v, 25, 25 - f))


def test_recover_mid_gap_without_inventing_boxes():
    x = np.array(
        [
            [t, t, 2, t + 10, 42, 0.91, 9 if t == 22 else 1]
            for t in range(45)
            if t <= 12 or t >= 32 or t == 22
        ],
        float,
    )
    choices = proposals(x, np.ones((len(x), 7)))
    y, _ = repair(x, choices, 0.24, ["fragment"])
    assert np.all(y[:, 6] == 1)
    assert np.array_equal(x[:, :6], y[:, :6]) and x[13, 6] == 9


def test_all_or_nothing_swap():
    x = np.array([[t, i, 2, i + 10, 42, 0.91, i] for t in range(40) for i in [1, 2]], float)
    y, stats = repair(
        x,
        [("paired", 0.5, 12, 25, 1, 2, [30, 31]), ("paired", 0.45, 12, 25, 1, 2, [30, 31])],
        0.3,
        ["paired"],
    )
    assert len(stats["moves"]) == 1 and y[30:32, 6].tolist() == [2, 1]
