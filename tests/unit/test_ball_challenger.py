from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import BallTracker


def ball(frame, x, confidence=0.9):
    return Detection(
        f"{frame}-{x}", frame, frame * 0.04, "ball", confidence, BoundingBox(x, 100, x + 6, 106)
    )


def run_sequence(enabled=True, moving=True, healthy=False, allowed=True):
    t = BallTracker(
        BallTrackingConfig(
            challenger_recovery_enabled=enabled,
            require_on_field_start=True,
            high_confidence_start=0.74,
        ),
        frame_width=1000,
        frame_height=500,
    )
    first = ball(0, 100)
    t.update([first], timestamp_seconds=0, allowed_start_ids={first.detection_id})
    person = Detection("person", 0, 0, "player", 0.9, BoundingBox(90, 60, 120, 108))
    outputs = []
    for frame in range(1, 5):
        old = ball(frame, 100, 0.9 if healthy else 0.4)
        new = ball(frame, 500 + frame * 3 if moving else 500)
        outputs.append(
            t.update(
                [old, new],
                timestamp_seconds=frame * 0.04,
                participant_detections=[person],
                allowed_start_ids={new.detection_id} if allowed else set(),
            )
        )
    return outputs


def test_four_consistent_moving_observations_recover_from_weak_foot():
    out = run_sequence()
    assert all(r[0].bbox.x1 == 100 for r in out[:3])
    assert out[-1][0].bbox.x1 == 512


def test_stationary_spare_does_not_trigger_switch():
    assert run_sequence(moving=False)[-1][0].bbox.x1 == 100


def test_healthy_track_not_displaced():
    assert run_sequence(healthy=True)[-1][0].bbox.x1 == 100


def test_default_off_and_outside_pitch_do_not_switch():
    assert run_sequence(enabled=False)[-1][0].bbox.x1 == 100
    assert run_sequence(allowed=False)[-1][0].bbox.x1 == 100


def prepared_tracker():
    tracker = BallTracker(
        BallTrackingConfig(challenger_recovery_enabled=True, high_confidence_start=0.74),
        frame_width=1000,
        frame_height=500,
    )
    tracker.update([ball(0, 100)], timestamp_seconds=0)
    person = Detection("person", 0, 0, "player", 0.9, BoundingBox(90, 60, 120, 108))
    return tracker, person


def test_equally_strong_moving_alternatives_abstain():
    tracker, person = prepared_tracker()
    for frame in range(1, 7):
        result = tracker.update(
            [ball(frame, 100, 0.4), ball(frame, 500 + frame * 3), ball(frame, 700 + frame * 3)],
            timestamp_seconds=frame * 0.04,
            participant_detections=[person],
        )
        assert result[0].bbox.x1 == 100


def test_duplicate_candidates_do_not_manufacture_confirmation():
    tracker, person = prepared_tracker()
    for frame in range(1, 4):
        new = ball(frame, 500 + frame * 3)
        result = tracker.update(
            [ball(frame, 100, 0.4), new, new, new],
            timestamp_seconds=frame * 0.04,
            participant_detections=[person],
        )
        assert result[0].bbox.x1 == 100


def test_missing_frame_clears_recovery_evidence():
    tracker, person = prepared_tracker()
    for frame in range(1, 4):
        tracker.update(
            [ball(frame, 100, 0.4), ball(frame, 500 + frame * 3)],
            timestamp_seconds=frame * 0.04,
            participant_detections=[person],
        )
    assert tracker.update([], timestamp_seconds=0.16) == []
    result = tracker.update(
        [ball(5, 100, 0.4), ball(5, 515)], timestamp_seconds=0.2, participant_detections=[person]
    )
    assert result[0].bbox.x1 == 100


def test_scene_reset_clears_challenger_evidence():
    tracker, person = prepared_tracker()
    for frame in range(1, 4):
        tracker.update(
            [ball(frame, 100, 0.4), ball(frame, 500 + frame * 3)],
            timestamp_seconds=frame * 0.04,
            participant_detections=[person],
        )
    tracker.reset()
    tracker.update([ball(4, 100)], timestamp_seconds=0.16)
    result = tracker.update(
        [ball(5, 100, 0.4), ball(5, 515)], timestamp_seconds=0.2, participant_detections=[person]
    )
    assert result[0].bbox.x1 == 100


def test_repeated_timestamp_cannot_confirm_recovery():
    tracker, person = prepared_tracker()
    for frame in range(1, 8):
        result = tracker.update(
            [ball(frame, 100, 0.4), ball(frame, 500 + frame * 3)],
            timestamp_seconds=0.04,
            participant_detections=[person],
        )
        assert result[0].bbox.x1 == 100
