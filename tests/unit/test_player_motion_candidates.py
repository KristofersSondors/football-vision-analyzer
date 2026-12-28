from dataclasses import replace

import pytest

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.motion_candidates import MotionCandidateTracker
from football_vision.tracking.player_observations import (
    BoundaryContinuationTracker,
    OcclusionAwarePlayerNMS,
)


def player(frame, x=30, *, identity=None, y=40, confidence=0.9, name="p"):
    return Detection(
        detection_id=f"{frame}-{name}",
        frame_index=frame,
        timestamp_seconds=frame / 25,
        label="player",
        confidence=confidence,
        bbox=BoundingBox(x, y, x + 20, y + 40),
        source_class_id=1,
        track_id=identity,
        participant_status="on_field",
    )


@pytest.mark.parametrize("method", ["cbiou", "ocsort"])
def test_candidate_preserves_exact_observations_and_identity(method):
    tracker = MotionCandidateTracker(TrackingConfig(), frame_rate=25, method=method)
    result = []
    for f in range(8):
        original = player(f, x=30.123456789 + f, confidence=0.7123456789)
        rows = tracker.update([original], timestamp_seconds=f / 25)
        for d in rows:
            assert replace(d, track_id=None) == original
        result.extend(d.track_id for d in rows if d.track_id is not None)
    assert result and len(set(result)) == 1
    assert tracker.update([], timestamp_seconds=8 / 25) == []


@pytest.mark.parametrize("method", ["cbiou", "ocsort"])
def test_candidate_does_not_birth_rejected_people_or_track_ball(method):
    tracker = MotionCandidateTracker(TrackingConfig(), frame_rate=25, method=method)
    for f in range(5):
        rejected = replace(player(f), field_filter_accepted=False, participant_status="off_field")
        ball = replace(player(f, name="ball"), label="ball", role="ball")
        assert tracker.update([rejected, ball], timestamp_seconds=f / 25) == []


@pytest.mark.parametrize("method", ["cbiou", "ocsort"])
def test_candidate_reset_never_recycles_id(method):
    tracker = MotionCandidateTracker(TrackingConfig(), frame_rate=25, method=method)
    for f in range(6):
        before = tracker.update([player(f)], timestamp_seconds=f / 25)
    tracker.reset()
    for f in range(6, 12):
        after = tracker.update([player(f)], timestamp_seconds=f / 25)
    assert before[0].track_id is not None and after[0].track_id > before[0].track_id


@pytest.mark.parametrize("timestamp", [float("nan"), -1, float("inf")])
def test_candidate_rejects_invalid_time(timestamp):
    tracker = MotionCandidateTracker(TrackingConfig(), frame_rate=25)
    with pytest.raises(ValueError, match="Timestamps"):
        tracker.update([], timestamp_seconds=timestamp)


def test_candidate_rejects_duplicate_sources_and_repeated_time():
    tracker = MotionCandidateTracker(TrackingConfig(), frame_rate=25)
    with pytest.raises(ValueError, match="Duplicate"):
        tracker.update([player(0), player(0)], timestamp_seconds=0)
    tracker.update([player(0)], timestamp_seconds=0)
    with pytest.raises(ValueError, match="Timestamps"):
        tracker.update([], timestamp_seconds=0)


def boundary():
    return BoundaryContinuationTracker(
        TrackingConfig(track_activation_threshold=0.35, high_confidence_threshold=0.35),
        frame_rate=25,
        polygon=[[0, 0], [1, 0], [1, 0.8], [0, 0.8]],
        width=100,
        height=100,
    )


def outside(frame, **kwargs):
    return replace(
        player(frame, **kwargs), field_filter_accepted=False, participant_status="off_field"
    )


def test_boundary_unknown_sideline_person_cannot_start_track():
    tracker = boundary()
    for f in range(30):
        assert tracker.update([outside(f, y=45)], timestamp_seconds=f / 25) == []


def test_boundary_keeps_off_field_flag_and_exact_score_then_recovers_identity():
    tracker = boundary()
    for f in range(7):
        before = tracker.update([player(f, y=39)], timestamp_seconds=f / 25)
    for f in range(7, 10):
        original = outside(f, y=42, confidence=0.87654321)
        rows = tracker.update([original], timestamp_seconds=f / 25)
        assert len(rows) == 1 and rows[0].track_id == before[0].track_id
        assert replace(rows[0], track_id=None) == original
    after = tracker.update([player(10, y=39)], timestamp_seconds=10 / 25)
    assert after[0].track_id == before[0].track_id


def test_boundary_anchor_cannot_be_refreshed_by_off_field_boxes():
    tracker = boundary()
    for f in range(7):
        tracker.update([player(f, y=39)], timestamp_seconds=f / 25)
    for f in range(7, 30):
        rows = tracker.update([outside(f, y=42)], timestamp_seconds=f / 25)
        if f > 21:
            assert rows == []


def test_boundary_does_not_guess_when_two_rejected_people_support_same_track():
    tracker = boundary()
    for f in range(7):
        tracker.update([player(f)], timestamp_seconds=f / 25)
    assert (
        tracker.update([outside(7, name="a"), outside(7, name="b", x=32)], timestamp_seconds=7 / 25)
        == []
    )


def test_boundary_does_not_recover_far_outside_or_across_reset():
    tracker = boundary()
    for f in range(7):
        tracker.update([player(f, y=39)], timestamp_seconds=f / 25)
    assert tracker.update([outside(7, y=100)], timestamp_seconds=7 / 25) == []
    tracker.reset()
    assert tracker.update([outside(8, y=41)], timestamp_seconds=8 / 25) == []


def test_occlusion_nms_does_not_keep_unsupported_duplicates():
    nms = OcclusionAwarePlayerNMS()
    a, b = player(5, name="a"), player(5, x=35, name="b", confidence=0.7)
    assert nms.filter([a, b], timestamp_seconds=0.2) == [a]


def test_occlusion_nms_keeps_two_supported_people_but_not_tile_duplicates():
    nms = OcclusionAwarePlayerNMS()
    # Boxes approach each other with distinct mature motion histories.
    for f in range(4):
        nms.observe(
            [
                player(f, x=20 + f * 2, identity=10, name="a"),
                player(f, x=44 - f * 2, identity=11, name="b"),
            ],
            timestamp_seconds=f / 25,
        )
    a = player(4, x=28, name="a")
    b = player(4, x=36, name="b", confidence=0.8)
    duplicate = player(4, x=28.1, name="tile", confidence=0.7)
    assert nms.filter([a, b, duplicate], timestamp_seconds=4 / 25) == [a, b]
    assert nms.rescued == 1
    nms.reset()
    assert nms.filter([a, b], timestamp_seconds=4 / 25) == [a]


def test_occlusion_nms_does_not_change_ball_suppression_or_score():
    nms = OcclusionAwarePlayerNMS()
    a = replace(player(0, name="a"), label="ball")
    b = replace(player(0, name="b", confidence=0.5), label="ball")
    assert nms.filter([a, b], timestamp_seconds=0) == [a]


def test_uncertain_only_track_expires_without_an_inside_anchor():
    nms = OcclusionAwarePlayerNMS()
    nms.observe(
        [replace(player(0, identity=42), participant_status="uncertain")], timestamp_seconds=0
    )
    nms.observe([], timestamp_seconds=2)
    assert nms.filter([player(51)], timestamp_seconds=51 / 25) == [player(51)]


def test_bytetrack_returns_original_detector_precision_not_float32_geometry():
    tracker = ByteTrackAdapter(TrackingConfig(), frame_rate=25)
    original = player(0, x=30.123456789, confidence=0.7123456789)
    rows = tracker.update([original], timestamp_seconds=0)
    assert replace(rows[0], track_id=None) == original


def test_boundary_rejects_repeated_time_and_mixed_frames():
    tracker = boundary()
    with pytest.raises(ValueError, match="one frame"):
        tracker.update([player(0), player(1)], timestamp_seconds=0)
    tracker.update([player(0)], timestamp_seconds=0)
    with pytest.raises(ValueError, match="Timestamps"):
        tracker.update([], timestamp_seconds=0)


def test_nms_history_does_not_count_same_frame_twice_or_duplicate_identities():
    nms = OcclusionAwarePlayerNMS()
    with pytest.raises(ValueError, match="identity"):
        nms.observe([player(0, identity=1), player(0, identity=1, name="b")], timestamp_seconds=0)
    nms.observe([player(0, identity=1)], timestamp_seconds=0)
    with pytest.raises(ValueError, match="Timestamps"):
        nms.observe([player(0, identity=1)], timestamp_seconds=0)


def test_candidate_rejects_unsupported_state():
    with pytest.raises(ValueError, match="states"):
        MotionCandidateTracker(TrackingConfig(state_representation="xcycsr"), frame_rate=25)
