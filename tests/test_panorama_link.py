import numpy as np

from football_vision.tracking import panorama_link as pl


def test_speed_requires_stable_map():
    xy = np.array([[20.0, 30.0], [32.0, 30.0]])
    views = np.repeat(xy[:, None, :], 16, axis=1)
    assert pl.speed_reject(xy, views, 0, 1, 3)
    assert not pl.speed_reject(xy, views, 0, 1, 30)
    views[0, :5, 1] += 5
    assert not pl.speed_reject(xy, views, 0, 1, 3)


def test_project_center_ray():
    params = [700, 400, 0, 0, 0, 0, 0, 4000, 10, 52.5]
    assert np.allclose(pl.project([[700, 100]], params), [[52.5, 30]])


def test_history_and_endpoints_must_agree():
    rows = np.array([[i, 1, 2, 12, 30, 0.8, j] for j in (1, 2) for i in range(20 * j, 20 * j + 14)])
    features = np.tile([1.0, 0.0], (28, 1))
    memory = {1: np.array([1.0, 0.0]), 2: np.array([1.0, 0.0])}
    pairs = pl.mutual_history(rows, memory, [])
    assert pairs == [(1, 2)]
    y, stats = pl.reconcile(rows, features, memory, [], pairs)
    assert stats["added"] == 1 and np.array_equal(y[:, :6], rows[:, :6])
    features[14:] = [0.0, 1.0]
    assert pl.reconcile(rows, features, memory, [], pairs)[1]["links"] == 0
    assert pl.reconcile(rows, features, memory, pairs, pairs)[1]["links"] == 1
    assert pl.mutual_history(rows, memory, pairs) == []
    assert pl.reconcile(rows, features, memory, [], [(2, 1)])[1]["links"] == 0


def test_short_fragments_require_both_anchors_and_matching_kit():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, 2 if i == 7 else 1] for i in range(15)], float)
    colors = np.full((15, 10), 110.0)
    fixed, pairs = pl.bridge(x, colors)
    assert pairs == [[1, 2]] and np.all(fixed[:, 6] == 1)
    assert np.array_equal(fixed[:, :6], x[:, :6])
    colors[7] = 20
    assert not pl.bridge(x, colors)[1]
    assert not pl.bridge(x[:8], colors[:8])[1]


def test_bridge_rejects_tied_hosts():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, 2 if i == 7 else 1] for i in range(15)], float)
    y = x[x[:, 6] == 1].copy()
    y[:, 6] = 3
    x = np.vstack([x, y])
    x = x[x[:, 0].argsort()]
    assert not pl.bridge(x, np.full((len(x), 10), 110.0))[1]
