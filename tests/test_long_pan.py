import numpy as np

from football_vision.tracking.long_pan import guarded, proposals


def example():
    x = np.array(
        [
            [t, 100 + 4 * t, 100, 125 + 4 * t, 170, 0.91, int(t >= 30)]
            for t in [*range(12), *range(30, 42)]
        ]
    )
    c = [{"transform": [[1.0, 0.0, 2.0], [0.0, 1.0, 0.0]]} for _ in range(42)]
    colors = {i: np.zeros(18) for i in [0, 11, 12, 23]}
    return x, c, colors


def test_long_gap():
    x, c, f = example()
    y = guarded(x, proposals(x, c, f))
    assert np.array_equal(x[:, :6], y[:, :6])
    assert np.all(y[:, 6] == 0)


def test_cut_and_mismatched_shirt():
    x, c, f = example()
    c[20]["transform"] = None
    assert not proposals(x, c, f)
    x, c, f = example()
    f[12] += 180
    assert not proposals(x, c, f)


def test_reject_tile_fragment():
    x, c, f = example()
    x[:, [2, 4]] += 206
    jobs = proposals(x, c, f)
    assert jobs and np.array_equal(guarded(x, jobs), x)
