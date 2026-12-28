import numpy as np
import pytest

from football_vision.training.expanded_players import (
    bbox_iou_matrix,
    native_crop_bounds,
    project_player_boxes,
    unambiguous_identity_matches,
)


def row(identity, x, y, w, h):
    return [0, identity, x, y, w, h, -1, -1, -1, -1]


def test_crop_keeps_all_intersecting_players_and_publisher_ids():
    rows = np.array([row(1, 8, 0, 10, 20), row(2, 20, 0, 10, 20), row(3, 39, 0, 10, 20)])
    assert project_player_boxes(rows, (10, 0, 40, 20)) == [
        (1, [0.0, 0.0, 8.0, 20.0]),
        (2, [10.0, 0.0, 10.0, 20.0]),
    ]


def test_crop_rejects_invalid_source_geometry():
    with pytest.raises(ValueError):
        project_player_boxes([row(1, 0, 0, -1, 20)], (0, 0, 30, 30))


def test_prediction_identity_is_mutual_unambiguous_and_not_box_replacement():
    truth = np.array([row(1, 0, 0, 10, 20), row(2, 20, 0, 10, 20)])
    predictions = [[1, 0, 11, 20], [20, 1, 30, 21], [1, 1, 11, 21]]
    matches = unambiguous_identity_matches(predictions, truth)
    assert [(m[0], m[1]) for m in matches] == [(0, 1), (1, 2)]
    assert predictions[0] == [1, 0, 11, 20]


def test_ambiguous_occlusion_is_not_identity_training_truth():
    truth = np.array([row(1, 0, 0, 10, 20), row(2, 1, 0, 10, 20)])
    assert unambiguous_identity_matches([[0, 0, 11, 20]], truth) == []


def test_empty_and_nonfinite_iou():
    assert bbox_iou_matrix([], []).shape == (0, 0)
    with pytest.raises(ValueError):
        bbox_iou_matrix([[0, 0, np.nan, 2]], [[0, 0, 2, 2]])


def test_native_sampling_is_deterministic_bounded_and_distinct():
    rows = np.array([row(1, 100, 100, 10, 20), row(2, 105, 100, 10, 20), row(3, 1800, 600, 20, 80)])
    a = native_crop_bounds(rows, width=3840, height=1906, frame_index=25, seed=42)
    assert a == native_crop_bounds(rows, width=3840, height=1906, frame_index=25, seed=42)
    assert len(a) == len(set(a)) == 3
    assert all(0 <= x1 < x2 <= 3840 and 0 <= y1 < y2 <= 1906 for x1, y1, x2, y2 in a)
