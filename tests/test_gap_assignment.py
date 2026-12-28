import numpy as np

from football_vision.tracking.gap_assignment import apply, continuous, interpolate, proposals


def test_inside_requires_entire_fragment_and_kit():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, 2 if 16 <= i <= 19 else 1] for i in range(40)], float)
    c = np.full((40, 10), 110.0)
    fixed, _ = interpolate(x, c)
    assert np.all(fixed[:, 6] == 1) and np.array_equal(fixed[:, :6], x[:, :6])
    c[16:20] = 230
    assert np.array_equal(interpolate(x, c)[0], x)


def test_intact_paths_cannot_share_a_frame():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, int(i >= 12)] for i in range(24)], float)
    c = np.full((24, 10), 110.0)
    assert np.all(continuous(x, c)[0][:, 6] == 0)
    x[12, 0] = 11
    assert np.array_equal(continuous(x, c)[0], x)


def test_vacant_slot_requires_unique_winner():
    x = np.array(
        [[f, s, 0, s + 12, 32, 0.8, s] for f in range(15) for s in (0, 12) if f != 7 or s != 0],
        float,
    )
    c = np.tile(np.where(x[:, 6:7] == 0, 60.0, 160.0), (1, 10))
    assert not proposals(x, c)
    x[14, [1, 3]] -= 12
    c[14] = 60
    opts = proposals(x, c)
    result, _ = apply(x, opts, "joint")
    assert result[14, 6] == 0 and x[14, 6] == 12
    opts[14].append(opts[14][0])
    assert np.array_equal(apply(x, opts, "joint")[0], x)


def test_appearance_requires_multiple_matching_samples():
    x = np.array([[i, i, 0, i + 12, 32, 0.8, int(i >= 12)] for i in range(24)], float)
    c = np.full((24, 10), 110.0)
    vec = {i: np.array([1.0, 0.0]) for i in range(24)}
    assert np.all(continuous(x, c, vec, bidirectional=True)[0][:, 6] == 0)
    assert np.array_equal(continuous(x, c, {})[0], x)
    for i in range(12):
        vec[i] = np.array([0.0, 1.0])
    assert np.array_equal(continuous(x, c, vec)[0], x)


def test_static_paths_are_not_merged_by_movement_gate():
    x = np.array([[i, 0, 0, 12, 32, 0.8, int(i >= 12)] for i in range(24)], float)
    c = np.full((24, 10), 110.0)
    assert np.array_equal(continuous(x, c, moving=True)[0], x)
