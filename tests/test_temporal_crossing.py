import numpy as np

from football_vision.tracking.temporal_crossing import proposals, resolve


def scene(n):
    rows = []
    features = []
    cam = []
    for t in range(160):
        cam.append({"transform": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]})
        for k in range(n):
            u = 500 + (k - (n - 1) / 2) * (t - 80) * 2
            rows.append([t, u, 100, u + 30, 170, 0.9, k if t < 80 else (k + 1) % n])
            features.append(np.eye(n)[k])
    return np.array(rows), cam, np.array(features)


def test_group_permutation():
    for n in (2, 3, 4):
        x, c, z = scene(n)
        y, log = resolve(x, list(proposals(x, c, z)), "guarded")
        assert len(log) == 1 and len(log[0]["links"]) == n
        assert np.array_equal(x[:, :6], y[:, :6])
        assert np.array_equal(y[:, 6], np.arange(len(x)) % n)


def test_ambiguous():
    x, c, z = scene(3)
    assert not list(proposals(x, c, np.ones_like(z)))


def test_short_context():
    x, c, z = scene(3)
    assert not list(proposals(x[:270], c, z[:270]))


def test_missing_camera():
    x, c, z = scene(2)
    assert not list(proposals(x, [{"transform": None}] * len(c), z))


def test_no_swap():
    x, c, z = scene(3)
    x[:, 6] = np.arange(len(x)) % 3
    assert not list(proposals(x, c, z))
