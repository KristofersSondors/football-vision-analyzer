import numpy as np

from football_vision.tracking.precision_v44 import geometry, role_vectors, select


def sample(n=12):
    x = np.array([[t, 100, 100, 125, 175, 0.8, 1] for t in range(n)])
    return x, geometry(x, np.zeros((n, 14))), np.ones(n), np.zeros((n, 4))


def test_nested_geometry():
    x = np.array([[0, 100, 80, 150, 180, 0.9, 1], [0, 105, 145, 145, 177, 0.8, 2]])
    f = geometry(x, np.zeros((2, 14)))
    assert f[1, 3] == 1 and f[0, 3] == 0
    keep, why = select(x, f, np.array([0.9, 0.01]), np.zeros((2, 4)))
    assert list(keep) == [0] and why[1] == "duplicate"


def test_no_bridge():
    x, f, q, s = sample()
    q[[0, 5, -1]] = 0
    f[:, 8] = 1
    keep, _ = select(x, f, q, s)
    assert np.array_equal(keep, np.arange(1, 11))


def test_no_blind_rejection():
    x, f, q, s = sample()
    keep, _ = select(x, f, q * 0, s)
    assert len(keep) == len(x)
    s[:, 2] = 1
    assert len(select(x, f, q, s)[0]) == len(x)


def test_role_confirmation():
    x, f, q, s = sample()
    s[:, 2] = 1
    assert not len(select(x, f, q * 0.05, s)[0])
    s[:, 1] = 1.2
    assert len(select(x, f, q * 0.05, s)[0]) == len(x)


def test_ambiguous_clipping():
    x, f, q, s = sample()
    f[:, 8] = 1
    s[:, 2] = 0.5
    assert len(select(x, f, q * 0.10, s)[0]) == len(x)


def test_temporal_features():
    x, _, _, _ = sample(36)
    v, keys = role_vectors(x, np.zeros((36, 14)), np.ones((36, 512)))
    assert len(keys) == 3 and np.isfinite(v).all() and all(len(ix) == 12 for _, ix in keys)
