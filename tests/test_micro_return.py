import numpy as np

from football_vision.tracking.micro_return import candidates, redirect, restore


def row(t, k, x):
    return [t, x, 80, x + 25, 140, 0.9, k]


def camera():
    return [{"transform": [[1.0, 0.0, 4.0], [0.0, 1.0, 0.0]]} for _ in range(15)]


def test_short_return():
    x = np.array([row(t, 2 if t == 5 else 1, 100 + 8 * t) for t in range(12)])
    cam = camera()
    y = restore(x, candidates(x, cam))
    assert (y[:, 6] == 1).all() and np.array_equal(x[:, :6], y[:, :6])
    cam[5]["transform"] = None
    assert not candidates(x, cam)


def test_reject_duplicate():
    x = np.array([row(1, 1, 80), row(1, 2, 82)])
    assert np.array_equal(restore(x, [(0.0, 0.9, 1, [1], 0, 1)]), x)


def test_redirect_requires_both_players():
    x = np.array(
        [
            row(t, k, 100 + 8 * t + delta)
            for t in range(14)
            for k, delta in (
                [(1, 0), (2, 250)] if t < 6 else [(2, 250)] if t < 8 else [(3, 0), (1, 250)]
            )
        ]
    )
    y = redirect(x, camera())
    assert (y[y[:, 1] < 300, 6] == 1).all() and (y[y[:, 1] > 300, 6] == 2).all()
    z = x[x[:, 6] != 3]
    assert np.array_equal(redirect(z, camera()), z)
