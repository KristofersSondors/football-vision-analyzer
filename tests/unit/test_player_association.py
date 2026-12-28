from itertools import permutations

import numpy as np
import pytest

from football_vision.common.config import TrackingConfig
from football_vision.tracking.association import recent_first_assignment, thresholded_assignment
from football_vision.tracking.motion_candidates import MotionCandidateTracker


def test_invalid_edges_cannot_steal_a_valid_pair_before_thresholding():
    scores = np.array([[0.8, 0.49], [0.49, 0.0]])
    assert thresholded_assignment(scores, 0.5) == ([(0, 0)], [1], [1])


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (4, 0), (2, 4), (4, 2)])
def test_empty_and_all_invalid_rectangular_matrices(shape):
    matched, rows, cols = thresholded_assignment(np.zeros(shape), 0.2)
    assert matched == [] and rows == list(range(shape[0])) and cols == list(range(shape[1]))


def test_threshold_is_inclusive_and_scores_are_not_modified():
    scores = np.array([[0.5, 0.1], [0.2, 0.8]])
    original = scores.copy()
    assert thresholded_assignment(scores, 0.5) == ([(0, 0), (1, 1)], [], [])
    np.testing.assert_array_equal(scores, original)


def test_partial_assignment_matches_exhaustive_maximum_on_small_random_matrices():
    rng = np.random.default_rng(821)
    for _ in range(30):
        scores = rng.random((3, 3))
        matches, _, _ = thresholded_assignment(scores, 0.4)
        total = sum(scores[r, c] for r, c in matches)
        augmented = np.hstack([np.where(scores >= 0.4, scores, -1), np.zeros((3, 3))])
        brute = max(
            sum(augmented[r, c] for r, c in enumerate(cols)) for cols in permutations(range(6), 3)
        )
        assert total == pytest.approx(brute)
        assert len({r for r, _ in matches}) == len(matches)
        assert len({c for _, c in matches}) == len(matches)


@pytest.mark.parametrize(
    "matrix,threshold",
    [
        (np.array([0.5]), 0.5),
        (np.array([[np.nan]]), 0.5),
        (np.array([[1.1]]), 0.5),
        (np.array([[-0.1]]), 0.5),
        (np.array([[0.5]]), float("nan")),
        (np.array([[0.5]]), -0.1),
    ],
)
def test_invalid_input_rejected(matrix, threshold):
    with pytest.raises(ValueError):
        thresholded_assignment(matrix, threshold)


def test_tracker_enables_threshold_option_only_explicitly():
    default = MotionCandidateTracker(TrackingConfig(), frame_rate=25)
    candidate = MotionCandidateTracker(TrackingConfig(), frame_rate=25, gated_assignment=True)
    scores = np.array([[0.8, 0.49], [0.49, 0.0]])
    assert default._tracker._get_associated_indices(scores, 0.5)[0] == []
    assert candidate._tracker._get_associated_indices(scores, 0.5)[0] == [(0, 0)]
    with pytest.raises(ValueError):
        MotionCandidateTracker(
            TrackingConfig(), frame_rate=25, method="ocsort", gated_assignment=True
        )


def test_recent_track_has_first_refusal_and_lost_track_can_use_remaining_box():
    scores = np.array([[0.7, 0.1], [0.8, 0.6]])
    assert recent_first_assignment(scores, 0.5, [True, False]) == ([(0, 0), (1, 1)], [], [])
    assert recent_first_assignment(scores, 0.5, [False, True]) == ([(1, 0)], [0], [1])


def test_recency_cascade_does_not_force_recent_row_to_take_invalid_edge():
    scores = np.array([[0.4, 0.1], [0.8, 0.7]])
    assert recent_first_assignment(scores, 0.5, [True, False]) == ([(1, 0)], [0], [1])
    assert recent_first_assignment(np.empty((0, 2)), 0.5, []) == ([], [], [0, 1])
    with pytest.raises(ValueError):
        recent_first_assignment(scores, 0.5, [True])


def test_recency_candidate_preserves_sources_during_gap_and_reset():
    from dataclasses import replace

    from test_player_motion_candidates import player

    tracker = MotionCandidateTracker(TrackingConfig(), frame_rate=25, recency_cascade=True)
    assigned = []
    for f in range(9):
        source = [] if f == 5 else [player(f, x=30 + f)]
        rows = tracker.update(source, timestamp_seconds=f / 25)
        for row in rows:
            assert replace(row, track_id=None) == source[0]
            if row.track_id is not None:
                assigned.append(row.track_id)
    assert assigned and len(set(assigned)) == 1
    tracker.reset()
    for f in range(9, 13):
        rows = tracker.update([player(f, x=30 + f)], timestamp_seconds=f / 25)
    assert rows[0].track_id > assigned[-1]
