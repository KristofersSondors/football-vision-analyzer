import numpy as np

from football_vision.tracking.observed_gap_trial import reconnect, recover


def sample():
    return np.array([[i, 0, 0, 20, 40, 0.8, 1] for i in range(11) if i != 5], float)


def test_measurements_only():
    rows = sample()
    empty = np.empty((0, 7))
    weak = np.array([[5, 0, 0, 20, 40, 0.19, -1]])
    assert len(recover(rows, empty, empty)[0]) == 10
    x, c = recover(rows, weak, empty)
    assert c["weak"] == 1 and x[5, 5] == 0.19 and x[5, 6] == 1
    assert len(recover(rows, weak, empty, weak=False)[0]) == 10


def test_crossing_rejects_duplicate():
    raw = np.array([[5, 0, 0, 20, 40, 0.65, -1]])
    for offset, count in [(7, 1), (1, 0)]:
        rows = np.insert(sample(), 5, [5, offset, 0, offset + 20, 40, 0.8, 2], axis=0)
        _, c = recover(rows, raw, raw)
        assert c["overlap"] == count


def test_color_veto_and_link():
    rows = sample()
    rows[5:, 6] = 2
    colors = np.ones((10, 3)) * 50
    assert reconnect(rows, colors)[1] == 1
    colors[5:] = 200
    assert reconnect(rows, colors)[1] == 0
    assert rows[-1, 6] == 2
