import numpy as np
from football_vision.tracking.return_repair import repair_tracks


def track(start, count, identity, left=100, score=0.9):
    return [[t, left, 250, left + 30, 330, score, identity] for t in range(start, start + count)]


def repair(samples):
    rows = np.array(sorted(samples), dtype=float)
    vectors = np.ones((len(rows), 2))
    features = dict(vec=vectors, z=vectors, xy=rows[:, 1:3], h=rows[:, 4] - rows[:, 2])
    return repair_tracks(rows, features, np.eye(2))[0]


def test_reconnect_isolated_return():
    result = repair(track(0, 60, 1) + track(360, 40, 2))
    assert set(result[:, 6]) == {1}


def test_reject_equally_plausible_returns():
    result = repair(track(0, 60, 1) + track(360, 40, 2) + track(360, 40, 3, 140))
    assert set(result[:, 6]) == {1, 2, 3}


def test_fuse_weak_duplicate():
    result = repair(track(0, 120, 1) + track(10, 12, 2, 102, 0.4))
    assert len(result) == 120
    assert np.all(result[10:22, 1] == 101)


def test_keep_separate_players():
    assert len(repair(track(0, 120, 1) + track(10, 12, 2, 160, 0.4))) == 132
