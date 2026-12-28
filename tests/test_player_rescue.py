import numpy as np

from football_vision.tracking.player_rescue import reidentify, rescue


def data():
    x = np.array([[f, 0, 0, 12, 30, 0.8, 1] for f in range(13) if f != 6], float)
    feat = np.full((12, 10), 100.0)
    feat[:, 0] = 0.8
    candidate = np.array([[6, 0, 0, 12, 30, 0.25, -1]], float)
    return x, feat, candidate


def test_tiny_requires_measurement_and_respects_exclusion():
    x, feat, p = data()
    y, stats = rescue(x, feat, p, p, set())
    assert stats["small"] == 1 and y[6, 5] == 0.25
    assert len(rescue(x, feat, p, p, {tuple(p[0, :6])})[0]) == 12
    assert len(rescue(x, feat, p[:0], p[:0], set())[0]) == 12


def test_overlap_keeps_distinct_observations_only():
    x, feat, p = data()
    neighbor = np.array([6, 5, 0, 17, 30, 0.9, 2])
    x = np.insert(x, 6, neighbor, axis=0)
    feat = np.insert(feat, 6, feat[0], axis=0)
    assert rescue(x, feat, p, p, set())[1]["occlusion"] == 1
    assert rescue(x, feat, p, neighbor[None, :], set())[1]["occlusion"] == 0


def test_reid_uses_kit_and_abstains_on_ties():
    x, feat, _ = data()
    x[6:, 6] = 2
    x[6:, 0] += 30
    linked, n = reidentify(x, feat)
    assert n == 1 and np.all(linked[:, 6] == 1)
    other = x[6:].copy()
    other[:, 6] = 3
    assert reidentify(np.vstack([x, other]), np.vstack([feat, feat[6:]]))[1] == 0
    feat[6:, 1:] += 100
    assert reidentify(x, feat)[1] == 0
