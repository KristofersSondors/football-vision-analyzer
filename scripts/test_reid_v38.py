import numpy as np
from predict_reid_v38 import candidates, stitch


def example():
    x = np.array(
        [[t, 100, 100, 122, 160, 0.9, 1 if t < 6 else 2] for t in range(14) if t not in (6, 7)]
    )
    cam = [{"transform": [[1, 0, 0], [0, 1, 0]]} for _ in range(14)]
    z = np.tile([1.0, 0.0], (len(x), 1))
    return x, cam, z


def test_forward_join_preserves_boxes():
    x, c, z = example()
    y, log = stitch(x, z, list(candidates(x, c)), 0.8)
    assert len(log) == 1 and log[0]["accept"]
    assert np.array_equal(x[:, :6], y[:, :6]) and np.all(y[:, 6] == 1)
    assert x[-1, 6] == 2


def test_missing_camera_rejected():
    x, c, _z = example()
    c[7]["transform"] = None
    assert not list(candidates(x, c))


def test_wrong_appearance_rejected():
    x, c, z = example()
    z[6:] = [0, 1]
    assert np.array_equal(stitch(x, z, list(candidates(x, c)), 0.8)[0], x)


def test_ambiguous_teammate_rejected():
    x, c, z = example()
    y = x[6:].copy()
    y[:, 6] = 3
    x = np.vstack([x[:6], np.stack([x[6:], y], axis=1).reshape(-1, 7)])
    z = np.tile([1.0, 0.0], (len(x), 1))
    result, log = stitch(x, z, list(candidates(x, c)), 0.8)
    assert len(log) == 2 and np.array_equal(x, result)
