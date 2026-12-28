import numpy as np

from football_vision.tracking import pitch_memory as pm


def sample():
    rows = np.array(
        [[f, 0, 0, 20, 40, 0.9, j] for j in (0, 1) for f in range(15 * j, 15 * j + 12)], float
    )
    xy = np.zeros((24, 2))
    xy[12:, 0] = 12
    return rows, xy, np.repeat(xy[:, None, :], 12, axis=1)


def test_motion_requires_consensus():
    rows, xy, views = sample()
    _, stats = pm.refine(rows, [(0, 1)], xy, views)
    assert stats["speed_veto"] == 1
    views[:, :3] = 0
    assert pm.refine(rows, [(0, 1)], xy, views)[1]["links"] == 1


def test_mutual_memory_keeps_boxes_and_rejects_number_conflict():
    rows, xy, views = sample()
    mem = {i: np.array([1.0, 0.0]) for i in [0, 1]}
    result, stats = pm.refine(rows, [], xy * 0, views * 0, mem)
    assert stats["memory_links"] == 1 and np.array_equal(rows[:, :6], result[:, :6])
    assert pm.refine(rows, [(0, 1)], xy * 0, views * 0, mem, {0: 14, 1: 11})[1]["links"] == 0


def test_unreadable_crop_and_repeated_votes(monkeypatch):
    assert pm.jersey(np.zeros((128, 64, 3), np.uint8)) is None
    rows, _, _ = sample()
    monkeypatch.setattr(pm, "jersey", lambda img: img)
    assert pm.numbers(rows, {"index": [0, 1, 2, 12, 13], "shirts": [11, 11, 11, 15, 15]}) == (
        {0: 11},
        5,
    )


def test_mapping_is_finite():
    rows, _, _ = sample()
    for m in pm.LANDMARKS:
        xy, errors = pm.calibrate(m, rows)
        assert np.isfinite(xy).all() and len(errors) == 12
        assert pm.views(m, rows).shape == (24, 12, 2)


def test_memory_check_only_vetoes():
    rows, xy, views = sample()
    mem = {i: np.array([1.0, 0.0]) for i in [0, 1]}
    assert pm.refine(rows, [], xy * 0, views * 0, mem, veto_only=True)[1]["links"] == 0
    assert pm.refine(rows, [(0, 1)], xy, views, mem, veto_only=True)[1]["links"] == 1
    mem[1] = np.array([0.0, 1.0])
    assert pm.refine(rows, [(0, 1)], xy, views, mem, veto_only=True)[1]["memory_veto"] == 1
