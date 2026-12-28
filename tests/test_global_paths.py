import numpy as np
import pytest

from football_vision.tracking.global_paths import optimize, solve


def test_global_beats_greedy():
    # The best individual edge would block both links with a larger total.
    assert solve(4, [(0, 2, 0.9), (0, 3, 0.7), (1, 2, 0.6)]) == {3: 0, 2: 1}
    assert solve(3, [(0, 2, -1)]) == {}


@pytest.mark.parametrize("mode", ["whole", "gaps", "crowd"])
def test_joins_preserve_observations(mode):
    rows = np.array([[f, f, 0, f + 12, 32, 0.9, int(f >= 10)] for f in range(20) if f != 9], float)
    c = np.full((len(rows), 10), 110.0)
    fixed, stats = optimize(rows, c, mode)
    assert np.array_equal(fixed[:, :6], rows[:, :6])
    assert len(stats["joins"]) == 1 and np.all(fixed[:, 6] == 0)
    assert rows[-1, 6] == 1
    rows[9:, 1:4:2] += 300
    assert not optimize(rows, c, mode)[1]["joins"]


def test_same_frame_never_coalesces():
    rows = np.array([[f, i, 0, i + 12, 32, 0.9, i] for f in range(20) for i in [0, 1]], float)
    fixed, _ = optimize(rows, np.full((40, 10), 110.0), "crowd")
    assert np.array_equal(fixed, rows)
    with pytest.raises(ValueError):
        optimize(rows[::-1], np.ones((40, 10)))


def test_guard_excludes_disconnected_paths():
    x = np.array([[f, f, 1, f + 12, 32, 0.9, int(f >= 10)] for f in range(20)], float)
    c = np.full((20, 10), 110.0)
    guarded, stats = optimize(x, c, "crowd", 0.15, guard="internal")
    assert np.array_equal(guarded, x) and not stats["joins"]
    assert optimize(x, c, "crowd", 0.15, guard="strict")[1]["paths"] == 1


def test_overlap_keeps_each_frame_unique():
    x = np.array(
        [[t, s * t, 0, s * t + 12, 32, 0.85, s] for t in range(40) for s in [1, 2] if (t + s) % 7],
        float,
    )
    c = np.full((len(x), 10), 100.0)
    for guard in ["strict", "internal", "none", "balanced"]:
        fixed, stats = optimize(x, c, "crowd", 0.15, guard=guard)
        assert np.array_equal(x[:, :6], fixed[:, :6])
        assert len(set(zip(fixed[:, 0], fixed[:, 6]))) == len(x)
        assert all(x[a, 0] < x[b, 0] for a, b in stats["joins"])
