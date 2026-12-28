import numpy as np

from football_vision.tracking.visual_identity import build, solve


def example():
    x = np.array(
        [[t, 100, 100, 122, 160, 0.9, 1 if t < 6 else 2] for t in range(14) if t not in (6, 7)]
    )
    cam = [{"transform": [[1, 0, 0], [0, 1, 0]]} for _ in range(14)]
    z = np.tile([1.0, 0.0], (len(x), 1))
    return x, cam, z


def test_new_path():
    x, c, z = example()
    y, added, removed = solve(x, build(x, c, z), "joint")
    assert added == [(5, 6)] and not removed
    assert np.all(y[:, 6] == 1) and np.array_equal(x[:, :6], y[:, :6])
    assert x[-1, 6] == 2


def test_visual_veto():
    x, c, z = example()
    z[6:] = [0, 1]
    assert not solve(x, build(x, c, z), "joint")[1]


def test_global_margin():
    x = np.array([[0, 0, 0, 1, 1, 1, 1], [1, 0, 0, 1, 1, 1, 2], [1, 0, 0, 1, 1, 1, 3]], float)
    assert not solve(x, ({}, [(0, j, 1, 0.1, 0.91, 6) for j in (1, 2)]), "joint")[1]


def test_crossing():
    x = np.array([[t, 100, 100, 122, 160, 0.9, k] for t in range(20) for k in (1, 2)])
    z = np.eye(2)[[k ^ (t >= 10) for t in range(20) for k in (0, 1)]]
    cam = [{"transform": [[1, 0, 0], [0, 1, 0]]} for _ in range(20)]
    g = build(x, cam, z)
    assert not solve(x, g, "ends")[1]
    y, added, removed = solve(x, g, "stable")
    assert len(added) == len(removed) == 2
    assert y[0, 6] == y[-1, 6] and y[1, 6] == y[-2, 6]


def test_stable_rejects_unexplained_interior_gap():
    x, cam, z = example()
    assert not solve(x, build(x, cam, z), "stable")[1]


def test_stable_returns_to_same_edge():
    x = np.array(
        [[t, 1240, 100, 1275, 160, 0.9, 1 if t < 12 else 2] for t in range(42) if t < 12 or t >= 30]
    )
    cam = [{"transform": [[1, 0, 0], [0, 1, 0]]} for _ in range(42)]
    z = np.tile([1.0, 0.0], (len(x), 1))
    assert solve(x, build(x, cam, z), "stable")[1] == [(11, 12)]
    cam[25]["transform"] = None
    assert not solve(x, build(x, cam, z), "stable")[1]
