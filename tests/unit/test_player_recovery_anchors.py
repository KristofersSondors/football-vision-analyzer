from dataclasses import replace

import pytest

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import ByteTrackAdapter


def person(frame, confidence=0.9):
    return Detection(
        detection_id=f"anchor-{frame}",
        frame_index=frame,
        timestamp_seconds=frame / 25,
        label="player",
        confidence=confidence,
        bbox=BoundingBox(20, 10, 40, 60),
    )


def establish():
    tracker = ByteTrackAdapter(
        TrackingConfig(
            track_rejected_people=False,
            track_activation_threshold=0.35,
            high_confidence_threshold=0.35,
            minimum_iou_threshold=0.08,
            minimum_low_confidence_iou=0.25,
            low_confidence_max_gap_seconds=0.2,
            low_confidence_strong_anchor_seconds=0.08,
        ),
        frame_rate=25,
    )
    for frame in range(3):
        output = tracker.update([person(frame)], timestamp_seconds=frame / 25)
    assert output[0].track_id is not None
    return tracker, output[0].track_id


def test_weak_chain_cannot_refresh_strong_anchor():
    tracker, identity = establish()
    for frame in [3, 4]:
        output = tracker.update([person(frame, confidence=0.2)], timestamp_seconds=frame / 25)
        assert output[0].track_id == identity
    output = tracker.update([person(5, confidence=0.2)], timestamp_seconds=5 / 25)
    assert output[0].track_id is None


def test_strong_observation_refreshes_anchor():
    tracker, identity = establish()
    tracker.update([person(3, confidence=0.2)], timestamp_seconds=3 / 25)
    tracker.update([person(4)], timestamp_seconds=4 / 25)
    output = tracker.update([person(5, confidence=0.2)], timestamp_seconds=5 / 25)
    assert output[0].track_id == identity


def test_reset_clears_strong_anchors():
    tracker, _ = establish()
    assert tracker._last_strong_observation
    tracker.reset()
    assert not tracker._last_strong_observation


@pytest.mark.parametrize("value", [0, -0.1, float("nan"), float("inf")])
def test_invalid_anchor_rejected(value):
    tracker, _ = establish()
    with pytest.raises(ValueError, match="positive and finite"):
        replace(tracker._config, low_confidence_strong_anchor_seconds=value)


def test_anchor_requires_guarded_matching():
    with pytest.raises(ValueError, match="requires guarded"):
        TrackingConfig(low_confidence_strong_anchor_seconds=0.08)
