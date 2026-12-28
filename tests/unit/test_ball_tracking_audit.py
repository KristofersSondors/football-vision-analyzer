from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.ball import BallTracker


def _ball(x: float, timestamp: float, confidence: float = 0.9) -> Detection:
    return Detection(
        detection_id=f"ball-{timestamp}-{x}", frame_index=round(timestamp * 30),
        timestamp_seconds=timestamp, label="ball", confidence=confidence,
        bbox=BoundingBox(x, 100, x + 8, 108), role="ball",
    )


def test_camera_cut_reset_drops_old_motion_without_changing_reserved_ball_id() -> None:
    tracker = BallTracker(BallTrackingConfig(), frame_width=1000, frame_height=500)
    first = tracker.update([_ball(100, 0.0)], timestamp_seconds=0.0)
    tracker.reset()
    after_cut = tracker.update([_ball(800, 1 / 30)], timestamp_seconds=1 / 30)
    assert after_cut[0].bbox.x1 == 800
    assert after_cut[0].track_id == first[0].track_id == 1_000_000


def test_reset_does_not_carry_tentative_weak_evidence_to_next_camera_shot() -> None:
    tracker = BallTracker(BallTrackingConfig(), frame_width=1000, frame_height=500)
    tracker.update([_ball(100, 0.0)], timestamp_seconds=0.0)
    assert tracker.update([_ball(100, 0.3, 0.2)], timestamp_seconds=0.3) == []
    tracker.reset()
    assert tracker.update([_ball(100, 0.34, 0.2)], timestamp_seconds=0.34) == []


def test_stationary_ball_remains_observable_without_motion() -> None:
    tracker = BallTracker(BallTrackingConfig(), frame_width=1000, frame_height=500)
    observations = [
        tracker.update([_ball(100, frame / 30)], timestamp_seconds=frame / 30)
        for frame in range(60)
    ]
    assert all(len(items) == 1 and items[0].bbox.x1 == 100 for items in observations)


def test_observed_match_ball_does_not_switch_to_distant_higher_score_spare() -> None:
    tracker = BallTracker(BallTrackingConfig(), frame_width=1000, frame_height=500)
    tracker.update([_ball(100, 0.0)], timestamp_seconds=0.0)
    result = tracker.update(
        [_ball(101, 1 / 30, 0.8), _ball(900, 1 / 30, 0.99)],
        timestamp_seconds=1 / 30,
    )
    assert len(result) == 1
    assert result[0].bbox.x1 == 101
