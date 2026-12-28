import numpy as np

from football_vision.tracking.temporary_identity import proposals, resolve


def scene():
    x = np.array([[t, 100, 100, 135, 170, 0.9, 1 if t != 7 else 2] for t in range(16)])
    z = np.tile([1.0, 0.0], (len(x), 1))
    cam = [{"transform": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]} for _ in x]
    return x, cam, z


def apply(x, c, z):
    return resolve(x, list(proposals(x, c, z)), "run")


def test_single():
    x, c, z = scene()
    y, log = apply(x, c, z)
    assert len(log) == 1 and (y[:, 6] == 1).all()
    assert np.array_equal(x[:, :6], y[:, :6]) and x[7, 6] == 2


def test_missing_motion():
    x, c, z = scene()
    c[8]["transform"] = None
    assert not apply(x, c, z)[1]


def test_wrong_player():
    x, c, z = scene()
    z[7] = [0.0, 1.0]
    assert not apply(x, c, z)[1]


def test_no_gap():
    x, c, z = scene()
    x[7, 6] = 1
    assert not apply(x, c, z)[1]


def test_whole_prefix():
    x, c, z = scene()
    x[:, 2:5] = [306, 135, 376]
    x[7:11, 6] = 2
    y, log = apply(x, c, z)
    assert len(log) == 1 and log[0]["rows"] == [7, 8, 9, 10]
    assert (y[:, 6] == 1).all()


def test_competing_identity():
    x, c, _z = scene()
    clone = x[x[:, 6] == 1].copy()
    clone[:, 6] = 3
    x = np.vstack([x, clone])
    x = x[x[:, 0].argsort()]
    assert not apply(x, c, np.tile([1.0, 0.0], (len(x), 1)))[1]
