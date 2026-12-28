import numpy as np

from football_vision.tracking.pan_repair import repair, transport


def fixture():
    rows = np.array(
        [[t, 100 + 40 * t, 60, 130 + 40 * t, 130, 0.9, 1 if t < 3 else 2] for t in range(6)]
    )
    cam = [{"transform": [[1.0, 0.0, 20.0], [0.0, 1.0, 0.0]]} for _ in range(6)]
    return rows, cam


def test_pan_and_control():
    x, c = fixture()
    y = repair(x, c)
    assert np.all(y[:, 6] == 1) and np.array_equal(y[:, :6], x[:, :6])
    assert np.array_equal(repair(x, c, compensate=False), x)


def test_reject_cut_and_clipping():
    x, c = fixture()
    x[3, 3] -= 16
    assert np.array_equal(repair(x, c), x)
    x, c = fixture()
    c[3]["transform"] = None
    assert np.array_equal(repair(x, c), x)


def test_scale_composition():
    _, c = fixture()
    c[1]["transform"] = [[1.02, 0, 1], [0, 1.02, 2]]
    assert np.allclose(transport(c, 0, 2) @ [100.0, 100.0, 1.0], [144.0, 106.0, 1.0])


def test_competing_player_blocks_join():
    x, c = fixture()
    r = x[3].copy()
    r[6] = 3
    x = np.insert(x, 3, r, axis=0)
    assert np.array_equal(repair(x, c), x)
