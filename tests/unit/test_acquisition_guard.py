from dataclasses import replace

import pytest

from football_vision.common.config import BallTrackingConfig, PipelineConfig, TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.pipeline import run_analysis
from football_vision.tracking import BallTracker, ByteTrackAdapter


def ball(frame=0, x=100, confidence=0.9):
    return Detection(
        f"ball-{frame}-{x}",
        frame,
        frame / 10,
        "ball",
        confidence,
        BoundingBox(x, 100, x + 10, 110),
        source_class_id=0,
    )


def tracker():
    return BallTracker(
        BallTrackingConfig(require_on_field_start=True), frame_width=1000, frame_height=500
    )


def test_ball_start_guard_rejects_missing_or_empty_pitch_evidence():
    t = tracker()
    assert t.update([ball()], timestamp_seconds=0) == []
    assert t.update([ball(1)], timestamp_seconds=0.1, allowed_start_ids=set()) == []


def test_stationary_on_field_ball_can_start_despite_higher_confidence_spare():
    t = tracker()
    active = ball(confidence=0.7)
    spare = ball(x=500, confidence=0.99)
    result = t.update([spare, active], timestamp_seconds=0, allowed_start_ids={active.detection_id})
    assert result[0].detection_id == active.detection_id


def test_continuous_observation_can_leave_pitch_but_expired_track_cannot_restart_outside():
    t = tracker()
    first = ball()
    assert t.update([first], timestamp_seconds=0, allowed_start_ids={first.detection_id})
    assert t.update([ball(1, 105)], timestamp_seconds=0.1, allowed_start_ids=set())
    assert t.update([ball(20, 110)], timestamp_seconds=2.0, allowed_start_ids=set()) == []


def test_active_track_does_not_follow_off_field_spare_ball():
    t = tracker()
    first = ball(0, 100)
    assert t.update(
        [first], timestamp_seconds=0, allowed_start_ids={first.detection_id},
        allowed_tracking_ids={first.detection_id},
    )
    spare = ball(1, 105, confidence=0.99)
    active = ball(1, 110, confidence=0.7)
    tracked = t.update(
        [spare, active], timestamp_seconds=0.1,
        allowed_start_ids={active.detection_id},
        allowed_tracking_ids={active.detection_id},
    )
    assert [item.detection_id for item in tracked] == [active.detection_id]


def test_track_abstains_outside_pitch_and_reacquires_inside():
    t = tracker()
    first = ball(0, 100)
    assert t.update(
        [first], timestamp_seconds=0, allowed_start_ids={first.detection_id},
        allowed_tracking_ids={first.detection_id},
    )
    outside = ball(1, 105)
    assert t.update(
        [outside], timestamp_seconds=0.1, allowed_start_ids=set(),
        allowed_tracking_ids=set(),
    ) == []
    inside = ball(2, 110)
    assert t.update(
        [inside], timestamp_seconds=0.2, allowed_start_ids={inside.detection_id},
        allowed_tracking_ids={inside.detection_id},
    )[0].detection_id == inside.detection_id


def test_default_ball_policy_remains_compatible():
    t = BallTracker(BallTrackingConfig(), frame_width=1000, frame_height=500)
    assert t.update([ball()], timestamp_seconds=0)


def test_guard_configuration_requires_pitch_before_opening_source(tmp_path):
    config = PipelineConfig(ball_tracking=BallTrackingConfig(require_on_field_start=True))
    with pytest.raises(ValueError, match="pitch filter"):
        run_analysis(tmp_path / "not-opened.mp4", config)


def test_off_field_observations_never_enter_player_tracker():
    t = ByteTrackAdapter(TrackingConfig(track_rejected_people=False), frame_rate=10)
    for frame in range(4):
        d = replace(
            ball(frame),
            label="player",
            source_class_id=1,
            field_filter_accepted=False,
            participant_status="off_field",
        )
        assert t.update([d], timestamp_seconds=frame / 10) == []


def test_filtered_input_keeps_correct_detection_mapping():
    t = ByteTrackAdapter(
        TrackingConfig(minimum_consecutive_frames=1, track_rejected_people=False), frame_rate=10
    )
    for frame in range(4):
        excluded = replace(ball(frame, 400), label="player", field_filter_accepted=False)
        accepted = replace(ball(frame, 100), label="player", source_class_id=1)
        result = t.update([excluded, accepted], timestamp_seconds=frame / 10)
        assert all(d.detection_id == accepted.detection_id for d in result)
    assert result and result[0].track_id is not None
