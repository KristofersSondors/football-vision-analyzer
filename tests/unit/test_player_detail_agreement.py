from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.player_detail_agreement import corroborated_player_additions


def person(view=0, **changes):
    return replace(
        Detection(
            f"f00000000-native{view:02d}-p", 0, 0, "player", 0.8, BoundingBox(100, 100, 120, 140)
        ),
        **changes,
    )


def test_agreement_needs_two_distinct_actual_views_and_retains_score_geometry():
    a, b = person(), person(1, confidence=0.7, bbox=BoundingBox(101, 100, 121, 140))
    assert corroborated_player_additions([], [a]) == []
    assert corroborated_player_additions([], [a, person(detection_id=a.detection_id + "q")]) == []
    assert corroborated_player_additions([], [a, b]) == [a]
    assert corroborated_player_additions([], [b, a]) == [a]


def test_baseline_is_never_suppressed_replaced_or_duplicated_by_crops():
    baseline = person(detection_id="base", confidence=0.4, bbox=BoundingBox(100, 105, 120, 120))
    assert corroborated_player_additions([baseline], [person(), person(1)]) == [baseline]


def test_low_confidence_and_off_field_votes_cannot_corroborate_a_new_person():
    assert corroborated_player_additions([], [person(), person(1, confidence=0.5)]) == []
    assert (
        corroborated_player_additions([], [person(), person(1, field_filter_accepted=False)]) == []
    )


def test_agreement_rejects_unaligned_frames_and_missing_crop_provenance():
    with pytest.raises(ValueError, match="frame"):
        corroborated_player_additions(
            [], [person(), person(1, frame_index=2, timestamp_seconds=0.08)]
        )
    with pytest.raises(ValueError, match="provenance"):
        corroborated_player_additions([], [person(detection_id="plain")])
