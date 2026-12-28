from types import SimpleNamespace

import numpy as np
import pytest

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking import ByteTrackAdapter
from football_vision.tracking.boxmot_reid import LearnedReIDTracker


def person(frame, x=20, confidence=0.9, **changes):
    fields = {
        "detection_id": f"{frame}-{x}",
        "frame_index": frame,
        "timestamp_seconds": frame / 25,
        "label": "player",
        "confidence": confidence,
        "bbox": BoundingBox(x, 10, x + 20, 60),
    }
    fields.update(changes)
    return Detection(**fields)


def guarded():
    return ByteTrackAdapter(
        TrackingConfig(
            track_rejected_people=False,
            track_activation_threshold=0.35,
            high_confidence_threshold=0.35,
            minimum_iou_threshold=0.08,
            minimum_low_confidence_iou=0.25,
            low_confidence_max_gap_seconds=0.2,
        ),
        frame_rate=25,
    )


def establish(tracker):
    for f in range(3):
        output = tracker.update([person(f)], timestamp_seconds=f / 25)
    assert output[0].track_id is not None
    return output[0].track_id


def test_weak_box_continues_recent_confirmed_identity_without_score_change():
    tracker = guarded()
    identity = establish(tracker)
    weak = person(3, x=21, confidence=0.2)
    output = tracker.update([weak], timestamp_seconds=3 / 25)
    assert output[0].track_id == identity
    assert output[0].confidence == 0.2
    assert output[0].bbox == weak.bbox


def test_weak_boxes_never_create_an_identity():
    tracker = guarded()
    for f in range(12):
        output = tracker.update([person(f, confidence=0.2)], timestamp_seconds=f / 25)
        assert all(d.track_id is None for d in output)


def test_weak_box_cannot_confirm_an_immature_identity():
    tracker = guarded()
    tracker.update([person(0)], timestamp_seconds=0)
    output = tracker.update([person(1, confidence=0.2)], timestamp_seconds=1 / 25)
    assert all(d.track_id is None for d in output)


def test_weak_box_requires_stronger_spatial_overlap():
    tracker = guarded()
    establish(tracker)
    output = tracker.update([person(3, x=35, confidence=0.2)], timestamp_seconds=3 / 25)
    assert output[0].track_id is None


def test_strong_box_keeps_normal_spatial_threshold():
    tracker = guarded()
    identity = establish(tracker)
    output = tracker.update([person(3, x=35)], timestamp_seconds=3 / 25)
    assert output[0].track_id == identity


def test_weak_recovery_rejects_stale_track():
    tracker = guarded()
    establish(tracker)
    for f in range(3, 10):
        tracker.update([], timestamp_seconds=f / 25)
    output = tracker.update([person(10, confidence=0.2)], timestamp_seconds=10 / 25)
    assert output[0].track_id is None


def test_off_field_weak_person_is_not_tracked():
    tracker = guarded()
    establish(tracker)
    output = tracker.update(
        [person(3, confidence=0.2, participant_status="off_field")], timestamp_seconds=3 / 25
    )
    assert output == []


def test_guard_cannot_be_silently_overridden_by_appearance_backend():
    with pytest.raises(ValueError, match="plain bytetrack"):
        TrackingConfig(backend="bytetrack-appearance", minimum_low_confidence_iou=0.25)


def fake_external(rows):
    tracker = LearnedReIDTracker.__new__(LearnedReIDTracker)
    tracker._tracker = SimpleNamespace(
        update=lambda *args, **kwargs: np.asarray(rows, dtype=float), reset=lambda: None
    )
    tracker._offset = 0
    tracker._maximum_id = -1
    tracker.discarded_predictions = 0
    return tracker


def test_external_predicted_geometry_and_score_are_not_exported():
    tracker = fake_external([[0, 0, 80, 90, 7, 0.99, 0, 0]])
    original = person(0, confidence=0.4)
    output = tracker.update(
        [original], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0
    )
    assert output[0].bbox == original.bbox
    assert output[0].confidence == original.confidence
    assert output[0].track_id == 7


def test_external_forecast_is_not_counted_as_detection():
    tracker = fake_external([[0, 0, 80, 90, 7, 0.99, 0, -1]])
    output = tracker.update([], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0)
    assert output == []
    assert tracker.discarded_predictions == 1


def test_external_duplicate_observation_rejected():
    tracker = fake_external([[0, 0, 80, 90, 7, 0.99, 0, 0], [0, 0, 80, 90, 8, 0.99, 0, 0]])
    with pytest.raises(ValueError, match="repeated observation"):
        tracker.update([person(0)], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0)


@pytest.mark.parametrize(
    ("identity", "source_index"),
    [(-1, 0), (2.5, 0), (float("nan"), 0), (1, 0.5), (1, -2), (1, float("inf"))],
)
def test_external_invalid_id_or_observation_index_rejected(identity, source_index):
    tracker = fake_external([[0, 0, 80, 90, identity, 0.99, 0, source_index]])
    with pytest.raises(ValueError, match="invalid identity/observation"):
        tracker.update([person(0)], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0)


def test_external_out_of_range_observation_rejected():
    tracker = fake_external([[0, 0, 80, 90, 7, 0.99, 0, 5]])
    with pytest.raises(ValueError, match="invalid/repeated observation"):
        tracker.update([person(0)], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0)


def test_external_repeated_identity_in_one_frame_rejected():
    tracker = fake_external([[0, 0, 80, 90, 7, 0.99, 0, 0], [0, 0, 80, 90, 7, 0.99, 0, 1]])
    with pytest.raises(ValueError, match="repeated an ID"):
        tracker.update(
            [person(0), person(0, x=50)],
            frame=np.zeros((100, 100, 3), np.uint8),
            timestamp_seconds=0,
        )


def test_external_reset_does_not_recycle_published_ids():
    tracker = fake_external([[0, 0, 80, 90, 7, 0.99, 0, 0]])
    before = tracker.update(
        [person(0)], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0
    )
    tracker.reset()
    after = tracker.update(
        [person(1)], frame=np.zeros((100, 100, 3), np.uint8), timestamp_seconds=0.04
    )
    assert before[0].track_id != after[0].track_id
