import numpy as np
import pytest

from football_vision.tracking.football_reid import connect, project, recover


def test_embedding_scale_and_invalid_cache():
    x = np.eye(512)[:3]
    assert np.allclose(project(3 * x, np.eye(512)), x)
    with pytest.raises(ValueError):
        project(x, np.zeros((512, 512)))
    with pytest.raises(ValueError):
        project(x, np.eye(128))


def test_link_preserves_observations_and_respects_appearance():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, int(i >= 12)] for i in range(24)], float)
    c = np.full((24, 10), 110.0)
    vec = {i: np.array([1.0, 0.0]) for i in range(24)}
    y, stats = connect(x, c, vec, "strict")
    assert stats["links"] == 1 and np.array_equal(x[:, :6], y[:, :6])
    assert np.all(y[:, 6] == 0)
    for i in range(12):
        vec[i] = np.array([0.0, 1.0])
    assert np.array_equal(connect(x, c, vec, "strict")[0], x)
    assert np.array_equal(connect(x, c, {}, "standard")[0], x)


def test_recovery_requires_two_sides():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, int(16 <= i < 20)] for i in range(40)], float)
    vec = {i: np.array([1.0, 0.0]) for i in range(40)}
    assert recover(x, vec)[1]["bridges"] == 1
    assert recover(x, {i: v for i, v in vec.items() if i < 20})[1]["bridges"] == 0
    assert recover(x[:19], vec)[1]["bridges"] == 0


def test_short_rule_requires_motion_and_rejects_similar_rivals():
    x = np.array([[i, i * 2, 0, i * 2 + 12, 32, 0.8, int(i >= 16)] for i in range(32)], float)
    c = np.full((32, 10), 110.0)
    vec = {i: np.array([1.0, 0.0]) for i in range(64)}
    assert connect(x, c, vec, "short")[1]["links"] == 1
    other = x.copy()
    other[:, 6] = 2
    both = np.vstack([x, other])
    both = both[both[:, 0].argsort()]
    assert connect(both, np.vstack([c, c]), vec, "short")[1]["links"] == 0
    x[:, 1] = 0
    x[:, 3] = 12
    assert connect(x, c, vec, "active")[1]["links"] == 0


def test_incremental_preserves_only_learned_edges():
    from football_vision.tracking.football_reid import incremental

    x = np.array([[i, i, 0, i + 12, 32, 0.8, i // 4] for i in range(12)], float)
    trained = x.copy()
    trained[:, 6] = 0
    base = x.copy()
    base[:8, 6] = 0
    result, stats = incremental(x, trained, base)
    assert stats["links"] == 1 and np.all(result[4:, 6] == 1)
    assert np.all(result[:4, 6] == 0)
    assert np.array_equal(incremental(x, trained, trained)[0], x)
