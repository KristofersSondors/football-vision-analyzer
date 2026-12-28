import numpy as np

from football_vision.tracking.sports_link import link


def sample():
    rows = np.array(
        [
            [f, f, 0, f + 12, 32, 0.8, tid]
            for tid in [0, 1, 2]
            for f in range(20 * tid, 20 * tid + 10)
        ],
        float,
    )
    z = np.tile([1.0, 0.0], (30, 1))
    return rows, z


def test_transitive_link_preserves_all_measurements():
    rows, z = sample()
    out, stats = link(rows, z)
    assert stats["links"] == 2 and (out[:, 6] == 0).all()
    assert np.array_equal(rows[:, :6], out[:, :6])
    assert rows[-1, 6] == 2


def test_different_appearance_vetoes_plausible_motion():
    rows, z = sample()
    z[10:] = [0.0, 1.0]
    assert link(rows)[1]["links"] == 2
    assert link(rows, z)[1]["pairs"] == [[1, 2]]


def test_ambiguous_alternatives_and_overlapping_fragments():
    rows, z = sample()
    rows[20:, :6] = rows[10:20, :6]
    assert link(rows, z)[1]["links"] == 0


def test_long_gap_and_short_tracks_abstain():
    rows, z = sample()
    rows[10:, 0] += 100
    assert link(rows[:14], z)[1]["links"] == 0
    assert link(rows[:20], z)[1]["links"] == 0
    assert link(rows[:4], z)[1]["links"] == 0
