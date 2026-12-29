"""Synthetic regression checks for the detector-first and crossing stages."""

import numpy as np
import pytest

from football_vision.tracking.crossing_sequence import refine, repair
from football_vision.tracking.detector_first import confirm, track, verify


def test_pan_and_weak_detection():
    # A half-resolution camera shift of 10 moves the full frame by 20 pixels.
    cam = [{"transform": [[1, 0, 10], [0, 1, 0]]} for _ in range(5)]
    x = np.array(
        [[f, 10 + 20 * f, 10, 20 + 20 * f, 40, 0.35 if f == 2 else 0.9] for f in range(5)], float
    )
    z = np.tile([0.0, 0.0, 0.0, 1.0], (5, 1))
    result = track(x, cam, z)
    assert np.unique(result[:, 6]).tolist() == [0]
    assert len(confirm(result, z, "direct")) == 4
    np.testing.assert_array_equal(confirm(result, z, "confirmed"), result)
    np.testing.assert_array_equal(verify(result, result, 0.25), result)


def test_crossing_repair_only_exchanges_outgoing_ids():
    x = np.array(
        [[f, k * 20, 0, k * 20 + 10, 30, 0.9, k] for f in range(10) for k in (1, 2)], float
    )
    event = {
        "mid": 5,
        "i": 1,
        "j": 2,
        "reid": 1.0,
        "learned": 0.8,
        "votes": 2,
        "sep": 0.2,
        "appearance": 0.4,
        "table": [[4, 0.8], [5, 0.1], [6, 0.8]],
        "reidcost": [0.1, 0.1, 0.1],
    }
    y, _, decisions, joins = repair(x, [event], [], "all")
    assert decisions == [(5, 1, 2)] and not joins
    np.testing.assert_array_equal(y[:, :6], x[:, :6])
    np.testing.assert_array_equal(y[:, 6], np.where(x[:, 0] < 5, x[:, 6], 3 - x[:, 6]))
    untouched, *_ = repair(x, [dict(event, learned=0.1)], [], "all")
    np.testing.assert_array_equal(untouched, x)


def test_single_track_and_duplicate_guard():
    x = np.array([[f, 10, 10, 20, 40, 0.9, 1] for f in range(10)], float)
    z = np.ones((10, 2))
    cam = [{"transform": None}] * 10
    y, _, cuts, joins = refine(x, x, cam, z, z, z)
    assert not cuts and not joins
    np.testing.assert_array_equal(y, x)
    x[1] = x[0]
    with pytest.raises(ValueError, match="Duplicate"):
        refine(x, x, cam, z, z, z)
