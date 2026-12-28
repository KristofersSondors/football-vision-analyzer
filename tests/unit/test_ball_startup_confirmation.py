from dataclasses import replace

import pytest

from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import BallTracker


def candidate(frame, x=100, confidence=0.8):
    return Detection(
        f"{frame}-{x}", frame, frame * 0.04, "ball", confidence, BoundingBox(x, 100, x + 6, 106)
    )


def tracker():
    return BallTracker(
        BallTrackingConfig(
            startup_confirmation_frames=3, startup_confirmation_max_gap_seconds=0.08
        ),
        frame_width=1000,
        frame_height=500,
    )


def test_stationary_ball_requires_three_observations_then_continues():
    t = tracker()
    assert not t.update([candidate(0)], timestamp_seconds=0)
    assert not t.update([candidate(1)], timestamp_seconds=0.04)
    assert t.update([candidate(2)], timestamp_seconds=0.08)
    assert t.update([candidate(3)], timestamp_seconds=0.12)


def test_transient_higher_confidence_candidate_does_not_hide_consistent_ball():
    t = tracker()
    assert not t.update([candidate(0), candidate(0, 800, 0.99)], timestamp_seconds=0)
    assert not t.update([candidate(1), candidate(1, 800, 0.99)], timestamp_seconds=0.04)
    result = t.update([candidate(2)], timestamp_seconds=0.08)
    assert result[0].bbox.x1 == 100


def test_empty_frame_reset_and_scene_reset_discard_confirmation():
    t = tracker()
    t.update([candidate(0)], timestamp_seconds=0)
    t.update([candidate(1)], timestamp_seconds=0.04)
    t.update([], timestamp_seconds=0.08)
    assert not t.update([candidate(3)], timestamp_seconds=0.12)
    assert not t.update([candidate(4)], timestamp_seconds=0.16)
    t.reset()
    assert not t.update([candidate(5)], timestamp_seconds=0.20)


def test_repeated_timestamp_and_duplicate_boxes_do_not_add_support():
    t = tracker()
    d = candidate(0)
    duplicates = [d, replace(d, detection_id="duplicate")]
    assert not t.update(duplicates, timestamp_seconds=0)
    assert not t.update(duplicates, timestamp_seconds=0)
    assert not t.update([candidate(1)], timestamp_seconds=0.04)
    assert t.update([candidate(2)], timestamp_seconds=0.08)


def test_expired_support_does_not_confirm_and_manual_seed_remains_authoritative():
    t = tracker()
    t.update([candidate(0)], timestamp_seconds=0)
    t.update([candidate(1)], timestamp_seconds=0.04)
    assert not t.update([candidate(10)], timestamp_seconds=0.4)
    t.seed_target(candidate(10).bbox, timestamp_seconds=0.4)
    assert t.update([candidate(11)], timestamp_seconds=0.44)


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_confirmation_count(value):
    with pytest.raises(ValueError):
        BallTrackingConfig(startup_confirmation_frames=value)
