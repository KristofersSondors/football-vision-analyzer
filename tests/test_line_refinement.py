import numpy as np

from football_vision.tracking import line_refinement as lr


def test_close_crossing_with_and_without_identity_swap():
    rows = np.array(
        [
            [f, (f - 20) * s, 0, (f - 20) * s + 12, 32, 0.8, s if f < 20 else -s]
            for f in range(41)
            for s in (1, -1)
        ]
    )
    colors = np.tile(np.repeat([50.0, 180.0], 10).reshape(2, 10), (41, 1))
    fixed, events = lr.crossings(rows, colors)
    assert len(events) == 1
    assert np.all(fixed[::2, 6] == 1)
    assert np.array_equal(fixed[:, :6], rows[:, :6])
    assert not lr.crossings(fixed, colors)[1]


def test_adjacent_requires_matching_kit():
    x = np.array([[f, f, 0, f + 12, 32, 0.85, int(f >= 6)] for f in range(12)], float)
    c = np.full((12, 10), 110.0)
    position = np.full((12, 2), 30.0)
    views = np.repeat(position[:, None], 16, axis=1)
    assert lr.adjacent(x, c, position, views)[1] == [[0, 1]]
    c[6:] = 200
    assert not lr.adjacent(x, c, position, views)[1]


def test_no_speed_decision_near_edges_or_unstable_points():
    x = np.array([[40.0, 30.0], [41.0, 30.0]])
    views = np.repeat(x[:, None], 16, axis=1)
    assert lr.stable(x, views, 0, 1)
    views[1, 0, 0] += 5
    assert not lr.stable(x, views, 0, 1)
    x[0, 0] = 2
    assert not lr.stable(x, np.repeat(x[:, None], 16, axis=1), 0, 1)


def test_fragment_inside_gap_only():
    rows = np.array(
        [[f, f, 1, f + 12, 32, 0.8, 2 if 10 <= f <= 12 else 1] for f in range(24)], float
    )
    c = np.full((24, 10), 110.0)
    p = np.full((24, 2), 30.0)
    v = np.repeat(p[:, None], 16, axis=1)
    result, joins = lr.contained(rows, c, p, v)
    assert joins == [[1, 2]] and np.all(result[:, 6] == 1)
    assert np.array_equal(rows[:, :6], result[:, :6])
    rows[10:13, 1:5] += 30
    assert not lr.contained(rows, c, p, v)[1]


def test_projection_has_positive_depth_and_finite_values():
    p = [700, 500, 0, 0, 0, 0, 0, 4000, 10, 52.5, 0, 0, 0, 0]
    assert np.allclose(lr.project([[700, 100]], p), [[52.5, 30]])
    assert np.isfinite(lr.project([[700, 0]], p)).all()
