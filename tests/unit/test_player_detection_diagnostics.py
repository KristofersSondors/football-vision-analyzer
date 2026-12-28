import numpy as np
import pytest

from football_vision.evaluation.player_detection_diagnostics import (
    complete_detection_counts,
    maximum_cardinality_matches,
    player_detection_counts,
    select_validation_candidate,
)


def test_matching_prefers_two_players_over_one_high_iou_pair():
    a, b = maximum_cardinality_matches([[0.9, 0.51], [0.6, 0.49]])
    assert list(zip(a, b)) == [(0, 1), (1, 0)]


def test_empty_proposals_are_real_misses_not_invented_boxes():
    count = complete_detection_counts(
        player_detection_counts(
            [[0, 0, 10, 30]],
            [],
            threshold=0.35,
            width=100,
            height=100,
        )
    )
    assert (count["TP"], count["FP"], count["FN"]) == (0, 0, 1)
    assert count["tiny_total"] == count["boundary_total"] == 1
    assert count["precision"] == count["recall"] == 0


def test_confidence_filter_and_geometry_cohorts_preserve_units():
    count = complete_detection_counts(
        player_detection_counts(
            [[1, 1, 11, 31], [5, 1, 15, 31]],
            [[1, 1, 11, 31, 0.8], [5, 1, 15, 31, 0.3]],
            threshold=0.35,
            width=100,
            height=100,
        )
    )
    assert (count["TP"], count["FP"], count["FN"]) == (1, 0, 1)
    assert count["tiny_matched"] == count["overlap_matched"] == 1
    assert count["tiny_total"] == count["overlap_total"] == 2


@pytest.mark.parametrize("matrix", [[[np.nan]], [[1.1]], [[-0.1]], [0.5]])
def test_invalid_iou_cannot_produce_a_valid_result(matrix):
    with pytest.raises(ValueError):
        maximum_cardinality_matches(matrix)


def test_low_confidence_or_recall_only_win_cannot_pass_selection():
    baseline = {"TP": 80, "FN": 20, "precision": 0.97, "tiny_matched": 40, "overlap_matched": 30}
    good = {
        "epoch": 0,
        "threshold": 0.35,
        "nms_iou": 0.4,
        "resolution": 1024,
        "counts": {"TP": 83, "precision": 0.97, "tiny_matched": 41, "overlap_matched": 31},
    }
    weak = {**good, "threshold": 0.25, "counts": {**good["counts"], "TP": 90}}
    imprecise = {**good, "counts": {**good["counts"], "precision": 0.95, "TP": 91}}
    lost_overlap = {**good, "counts": {**good["counts"], "overlap_matched": 29, "TP": 92}}
    assert select_validation_candidate([good, weak, imprecise, lost_overlap], baseline) is good
    assert select_validation_candidate([weak, imprecise, lost_overlap], baseline) is None
