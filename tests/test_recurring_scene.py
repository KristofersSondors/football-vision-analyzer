import numpy as np

from football_vision.tracking.recurring_scene import recurring_scene


def fixture():
    rows = np.array(
        [[i, 0, 0, 20, 40, 0.55, i // 300] for i in [*range(80), *range(300, 380)]], float
    )
    return rows, np.full(len(rows), 0.35)


def test_repeated_weak_scene():
    x, fg = fixture()
    assert recurring_scene(x, fg).all()
    x[:, 6] = 1
    assert not recurring_scene(x, fg).any()


def test_stationary_player():
    x, fg = fixture()
    x[:40, 5] = 0.9
    fg[40:80] = 0.8
    assert not recurring_scene(x, fg).any()


def test_passing_player_and_missing_evidence():
    x, fg = fixture()
    passing = x[:30].copy()
    passing[:, 0] += 150
    passing[:, 6] = 3
    passing[:, [1, 3]] += (np.arange(30) - 15)[:, None] * 3
    x = np.vstack([x[:80], passing, x[80:]])
    fg = np.full(len(x), 0.35)
    fg[0] = 0
    mask = recurring_scene(x, fg)
    assert mask[-1] and not mask[0] and not mask[80:110].any()
