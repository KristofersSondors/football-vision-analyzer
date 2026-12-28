import numpy as np

from football_vision.tracking.recovery_evidence import (
    kit_votes,
    persistent_background,
    prepare,
    refine,
)


def sample(n=11):
    rows = np.array([[i, 0, 0, 20, 40, 0.8 if i != 5 else 0.30, 1] for i in range(n)])
    feat = np.full((n, 10), 110.0)
    feat[:, 0] = 0.8
    return rows, feat


def test_two_colors_and_abstention():
    _, feat = sample(101)
    feat[:50, 1:4] = [200, 30, 30]
    feat[50:100, 1:4] = [30, 30, 200]
    votes = kit_votes(feat, np.ones(101, bool))
    assert votes[0] * votes[55] == -1 and votes[-1] == 0
    assert not kit_votes(feat, np.zeros(101, bool)).any()


def test_stationary_foreground_and_short_runs_survive():
    rows, feat = sample(100)
    assert not persistent_background(rows, feat[:, 0]).any()
    assert persistent_background(rows, np.zeros(100)).all()
    assert not persistent_background(rows[:20], np.zeros(20)).any()


def test_supported_observation_and_appearance_outlier():
    rows, feat = sample()
    ctx = prepare(rows, np.delete(rows, 5, 0), feat)
    assert np.array_equal(refine(rows, feat, ctx)[0], rows)
    feat[5, 4:] = 240
    assert refine(rows, feat, ctx)[1]["appearance"] == 1
    assert len(refine(rows, feat, ctx, appearance=False)[0]) == 11


def test_team_conflict_splits_and_removes_bridge():
    rows, feat = sample()
    base = np.delete(rows, 5, 0)
    base[5:, 6] = 2
    ctx = prepare(rows, base, feat)
    ctx[1][:5] = 1
    ctx[1][6:] = -1
    out, s = refine(rows, feat, ctx)
    assert s["vetoed_links"] == 1 and np.array_equal(out, base)
    assert np.array_equal(refine(rows, feat, ctx, teams=False)[0], rows)


def test_motion_outlier():
    rows, feat = sample()
    rows[5, [1, 3]] += 18
    ctx = prepare(rows, np.delete(rows, 5, 0), feat)
    assert refine(rows, feat, ctx)[1]["confidence"] == 1
    assert len(refine(rows, feat, ctx, confidence=False)[0]) == 11
