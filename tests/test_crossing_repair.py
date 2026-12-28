import numpy as np
import pytest

from football_vision.tracking.crossing_repair import candidates, exchange


def scene():
    return np.array(
        [
            [f, 10 * k, 0, 10 * k + 10, 30, 0.9, k]
            for f in range(80)
            for k in range(3)
            if not (k == 0 and f in (20, 21))
        ],
        float,
    )


def test_direction_guard():
    rows = scene()
    option = [20, 0, 1, 0.8, 0.2, 0.1, 0.4, 0.3, 0.85]
    y, stats = exchange(rows, [option], "direction")
    assert len(stats["moves"]) == 1
    assert np.array_equal(rows[:, :6], y[:, :6])
    assert np.array_equal(rows[rows[:, 0] <= 20], y[y[:, 0] <= 20])
    assert np.all(y[(rows[:, 6] == 1) & (rows[:, 0] > 20), 6] == 0)
    assert np.all(y[rows[:, 6] == 2, 6] == 2)
    assert len(set(zip(y[:, 0], y[:, 6]))) == len(y)
    for k, v in [(0, 19), (3, 0.2), (4, 0), (6, 0), (7, 0), (8, 0.25)]:
        other = option.copy()
        other[k] = v
        assert np.array_equal(exchange(rows, [other], "direction")[0], rows)


def test_overlap_and_reverse_application():
    rows = scene()
    options = [
        [20, 0, 1, 0.8, 0.2, 0.1, 0.4, 0.3, 0.85],
        [22, 1, 2, 0.7, 0.2, 0.1, 0.4, 0.3, 0.85],
        [70, 1, 2, 0.7, 0.2, 0.1, 0.4, 0.3, 0.85],
    ]
    out, stats = exchange(rows, options, "motion")
    assert len(stats["moves"]) == 2
    assert out[-1, 6] == 0
    assert len(set(zip(out[:, 0], out[:, 6]))) == len(out)


def test_reject_invalid_slots_and_missing_evidence():
    r = scene()
    c = np.ones((len(r), 10))
    assert candidates(r, c, {}) == []
    with pytest.raises(ValueError):
        candidates(r[::-1], c, {})
    with pytest.raises(ValueError):
        candidates(np.vstack([r, r[-1]]), c, {})


def test_long_gap_requires_appearance_support():
    r = scene()
    option = [20, 0, 1, 0.4, 0.7, 0.7, 0.3, 0.2, 0.9]
    assert not exchange(r, [option], "duration")[1]["moves"]
    x = r[(r[:, 6] != 0) | (r[:, 0] < 18) | (r[:, 0] > 23)]
    assert exchange(x, [option], "duration")[1]["moves"]
    option[4] = 0.2
    assert not exchange(x, [option], "duration")[1]["moves"]
