from dataclasses import replace

from football_vision.common.config import BallTrackingConfig, TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import BallTracker, ByteTrackAdapter


def _detection(frame_index: int, x: float) -> Detection:
    return Detection(
        detection_id=f"{frame_index}-0",
        frame_index=frame_index,
        timestamp_seconds=frame_index / 10,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(x, 10, x + 20, 50),
        source_class_id=1,
    )


def test_bytetrack_assigns_one_stable_id_to_a_moving_player() -> None:
    tracker = ByteTrackAdapter(TrackingConfig(), frame_rate=10.0)

    results = [
        tracker.update([_detection(frame, 20 + frame * 2)], timestamp_seconds=frame / 10)
        for frame in range(5)
    ]

    assigned_ids = [batch[0].track_id for batch in results if batch[0].track_id is not None]
    assert assigned_ids
    assert len(set(assigned_ids)) == 1


def test_bytetrack_handles_a_frame_with_no_detections() -> None:
    tracker = ByteTrackAdapter(TrackingConfig(), frame_rate=10.0)
    tracker.update([_detection(0, 20)], timestamp_seconds=0.0)

    assert tracker.update([], timestamp_seconds=0.1) == []


def test_bytetrack_reset_does_not_recycle_a_pre_cut_identity() -> None:
    tracker = ByteTrackAdapter(TrackingConfig(), frame_rate=10.0)
    for frame in range(4):
        before = tracker.update([_detection(frame, 20)], timestamp_seconds=frame / 10)
    tracker.reset()
    for frame in range(4, 8):
        after = tracker.update([_detection(frame, 20)], timestamp_seconds=frame / 10)

    assert before[0].track_id is not None
    assert after[0].track_id is not None
    assert before[0].track_id != after[0].track_id
    continued = tracker.update([_detection(8, 22)], timestamp_seconds=0.8)
    assert continued[0].track_id == after[0].track_id


def _ball(frame_index: int, x: float, *, confidence: float = 0.9, size: float = 10) -> Detection:
    return Detection(
        detection_id=f"ball-{frame_index}-{x}",
        frame_index=frame_index,
        timestamp_seconds=frame_index / 10,
        label="ball",
        confidence=confidence,
        bbox=BoundingBox(x, 100, x + size, 100 + size),
        source_class_id=37,
        role="ball",
    )


def _ball_tracker(**overrides) -> BallTracker:
    values = {
        "enabled": True,
        "minimum_confidence": 0.15,
        "high_confidence_start": 0.35,
        "maximum_distance_ratio": 0.12,
        "maximum_speed_ratio_per_second": 2.0,
        "maximum_area_ratio": 0.01,
    }
    values.update(overrides)
    config = BallTrackingConfig(**values)
    return BallTracker(config, frame_width=1000, frame_height=500)


def test_ball_tracker_keeps_reserved_id_across_short_missing_gap() -> None:
    tracker = _ball_tracker()

    first = tracker.update([_ball(0, 100)], timestamp_seconds=0.0)
    second = tracker.update([_ball(1, 120)], timestamp_seconds=0.1)
    missing = tracker.update([], timestamp_seconds=0.2)
    reacquired = tracker.update([_ball(3, 155)], timestamp_seconds=0.3)

    assert missing == []
    assert [batch[0].track_id for batch in (first, second, reacquired)] == [
        1_000_000,
        1_000_000,
        1_000_000,
    ]
    assert all(batch[0].role == "ball" for batch in (first, second, reacquired))


def test_ball_tracker_rejects_a_teleporting_candidate() -> None:
    tracker = _ball_tracker(
        maximum_distance_ratio=0.03,
        maximum_speed_ratio_per_second=0.5,
    )
    tracker.update([_ball(0, 20)], timestamp_seconds=0.0)

    assert tracker.update([_ball(1, 900)], timestamp_seconds=0.1) == []


def test_ball_tracker_rejects_oversize_and_does_not_start_from_weak_evidence() -> None:
    tracker = _ball_tracker(maximum_area_ratio=0.001)

    assert tracker.update([_ball(0, 20, size=40)], timestamp_seconds=0.0) == []
    assert tracker.update(
        [_ball(1, 20, confidence=0.2)], timestamp_seconds=0.1
    ) == []


def test_ball_tracker_suppresses_duplicate_candidates() -> None:
    tracker = _ball_tracker()
    candidates = [
        _ball(0, 100, confidence=0.8),
        _ball(0, 101, confidence=0.6),
    ]

    result = tracker.update(candidates, timestamp_seconds=0.0)

    assert len(result) == 1
    assert result[0].confidence == 0.8


def test_ball_tracker_rejects_weak_candidate_inside_a_player_box() -> None:
    tracker = _ball_tracker()
    participant = Detection(
        detection_id="player",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(90, 80, 130, 140),
    )

    result = tracker.update(
        [_ball(0, 100, confidence=0.3)],
        timestamp_seconds=0.0,
        participant_detections=[participant],
    )

    assert result == []


def test_ball_tracker_keeps_motion_gated_weak_candidate_near_players_feet() -> None:
    tracker = _ball_tracker()
    tracker.update([_ball(0, 100)], timestamp_seconds=0.0)
    participant = Detection(
        detection_id="player",
        frame_index=1,
        timestamp_seconds=0.1,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(95, 40, 125, 110),
    )

    result = tracker.update(
        [_ball(1, 105, confidence=0.3)],
        timestamp_seconds=0.1,
        participant_detections=[participant],
    )

    assert len(result) == 1
    assert result[0].track_id == 1_000_000


def test_ball_tracker_does_not_seed_reacquisition_from_weak_foot_candidate() -> None:
    tracker = _ball_tracker()
    tracker.update([_ball(0, 100)], timestamp_seconds=0.0)
    participant = Detection(
        detection_id="player",
        frame_index=3,
        timestamp_seconds=0.3,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(95, 40, 125, 110),
    )

    first = tracker.update(
        [_ball(3, 105, confidence=0.2)],
        timestamp_seconds=0.3,
        participant_detections=[participant],
    )
    second = tracker.update(
        [_ball(4, 110, confidence=0.2)],
        timestamp_seconds=0.34,
    )

    assert first == []
    assert second == []


def test_ball_tracker_can_confirm_stronger_foot_zone_reacquisition() -> None:
    tracker = _ball_tracker()
    tracker.update([_ball(0, 100)], timestamp_seconds=0.0)
    first_participant = Detection(
        detection_id="player-1",
        frame_index=3,
        timestamp_seconds=0.3,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(95, 40, 125, 110),
    )
    second_participant = replace(
        first_participant,
        detection_id="player-2",
        frame_index=4,
        timestamp_seconds=0.34,
    )

    first = tracker.update(
        [_ball(3, 105, confidence=0.3)],
        timestamp_seconds=0.3,
        participant_detections=[first_participant],
    )
    second = tracker.update(
        [_ball(4, 110, confidence=0.3)],
        timestamp_seconds=0.34,
        participant_detections=[second_participant],
    )

    assert first == []
    assert len(second) == 1
    assert second[0].track_id == 1_000_000


def test_ball_tracker_holds_isolated_weak_reacquisition_without_emitting_it() -> None:
    tracker = _ball_tracker()
    tracker.update([_ball(0, 100)], timestamp_seconds=0.0)
    tracker.update([], timestamp_seconds=0.2)

    result = tracker.update(
        [_ball(3, 125, confidence=0.2)],
        timestamp_seconds=0.3,
    )

    assert result == []


def test_ball_tracker_emits_only_second_consistent_weak_reacquisition() -> None:
    tracker = _ball_tracker()
    tracker.update([_ball(0, 100)], timestamp_seconds=0.0)

    pending = tracker.update(
        [_ball(3, 125, confidence=0.2)],
        timestamp_seconds=0.3,
    )
    confirmed = tracker.update(
        [_ball(4, 130, confidence=0.25)],
        timestamp_seconds=0.34,
    )

    assert pending == []
    assert len(confirmed) == 1
    assert confirmed[0].bbox.x1 == 130


def test_ball_tracker_emits_strong_reacquisition_immediately() -> None:
    tracker = _ball_tracker()
    tracker.update([_ball(0, 100)], timestamp_seconds=0.0)

    result = tracker.update(
        [_ball(3, 125, confidence=0.5)],
        timestamp_seconds=0.3,
    )

    assert len(result) == 1
    assert result[0].track_id == 1_000_000
