import numpy as np

from football_vision.tracking import edge_refinement as er


def sample():
    x = np.array([[f, f, 1, f + 12, 32, 0.8, 2 if 15 <= f <= 17 else 1] for f in range(40)], float)
    c = np.full((40, 10), 110.0)
    p = np.full((40, 2), 30.0)
    return x, c, p, np.repeat(p[:, None], 16, axis=1)


def test_return_requires_trajectory_and_kit():
    x, c, p, v = sample()
    y, pairs = er.short_returns(x, c, p, v)
    assert pairs == [[1, 2]] and np.all(y[:, 6] == 1)
    assert np.array_equal(x[:, :6], y[:, :6])
    c[15:18] += 100
    assert not er.short_returns(x, c, p, v)[1]
    c[:] = 110
    x[15:18, 1:5] += 30
    assert not er.short_returns(x, c, p, v)[1]


def test_reciprocal_match_and_ambiguity():
    x, c, p, v = sample()
    x[15:, 6] = 2
    y, pairs = er.extend(x, c, p, v)
    assert pairs == [[1, 2]] and np.array_equal(x[:, :6], y[:, :6])
    x[25:, 0] -= 10
    x[25:, 6] = 3
    x[25:, 1] -= 10
    x[25:, 3] -= 10
    assert not er.extend(x, c, p, v)[1]


def test_blend_preserves_center():
    a = np.array([700.0, 500, 0, 0, 0, 0, 0, 4000, 10, 52.5, 0, 0, 0, 0])
    b = a.copy()
    b[9] += 3
    uv = np.array([[700, 100], [1300, 80]])
    blended = er.blend(uv, a, b)
    assert np.allclose(blended[0], er.project(uv, a)[0])
    assert np.allclose(blended[1], (er.project(uv, a)[1] + 2 * er.project(uv, b)[1]) / 3)


def test_vacancy_requires_outlier_and_free_slot():
    rows = np.array(
        [[f, s, 0, s + 12, 32, 0.8, s] for f in range(15) for s in (0, 12) if f != 7 or s != 0],
        float,
    )
    c = np.tile(np.where(rows[:, 6:7] == 0, 60.0, 160.0), (1, 10))
    assert not er.vacancy(rows, c)[1]
    i = 14
    rows[i, [1, 3]] -= 12
    c[i] = 60
    result, changed = er.vacancy(rows, c)
    assert changed == [(14, 12, 0)] and result[i, 6] == 0
    assert np.array_equal(rows[:, :6], result[:, :6])
