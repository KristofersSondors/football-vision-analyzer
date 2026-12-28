import json
from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from football_vision.classification.kit_prototypes import PrototypeKitClassifier
from football_vision.common.config import TeamClassificationConfig, TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.player_appearance import (
    AppearanceByteTrackAdapter,
    _AppearanceIoU,
    appearance_distance,
    shirt_descriptor,
)


def person(index=0, track_id=None, **changes):
    values = {
        "detection_id": str(index),
        "frame_index": index,
        "timestamp_seconds": index / 25,
        "label": "player",
        "confidence": 0.9,
        "bbox": BoundingBox(80, 50, 110, 140),
        "track_id": track_id,
    }
    values.update(changes)
    return Detection(**values)


def test_descriptor_distinguishes_shirts_and_abstains_on_turf():
    white = np.full((200, 300, 3), 240, np.uint8)
    yellow = np.full((200, 300, 3), (20, 220, 220), np.uint8)
    grass = np.full((200, 300, 3), (30, 130, 30), np.uint8)
    a, b = shirt_descriptor(white, person()), shirt_descriptor(yellow, person())
    assert a.sum() == pytest.approx(1)
    assert appearance_distance(a, a) == pytest.approx(0)
    assert appearance_distance(a, b) > 0.72
    assert shirt_descriptor(grass, person()) is None


def test_appearance_metric_blocks_conflicting_clean_shirt():
    box = np.array([0, 0, 10, 20], np.float32)
    a, b = np.zeros(192), np.zeros(192)
    a[0], b[1] = 1, 1
    track = SimpleNamespace(tracker_id=3, get_state_bbox=lambda: box)
    owner = SimpleNamespace(
        _tracker=SimpleNamespace(tracks=[track]), _appearance={3: a}, _current={tuple(box): b}
    )
    metric = _AppearanceIoU(owner)
    assert metric.compute(box[None], box[None])[0, 0] == 0
    owner._current.clear()
    assert metric.compute(box[None], box[None])[0, 0] == 1


def test_camera_translation_keeps_id_and_returns_actual_detector_boxes():
    rng = np.random.default_rng(4)
    texture = rng.integers(40, 200, (240, 400), np.uint8)
    background = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    background[..., 1] = np.maximum(background[..., 1], 150)
    background[..., 0] //= 3
    background[..., 2] //= 3
    tracker = AppearanceByteTrackAdapter(
        TrackingConfig(backend="bytetrack-appearance", track_rejected_people=False), frame_rate=25
    )
    ids = []
    for index, shift in enumerate([0, 0, 0, 35, 70, 105]):
        frame = cv2.warpAffine(background, np.float32([[1, 0, shift], [0, 1, 0]]), (400, 240))
        d = person(index, bbox=BoundingBox(80 + shift, 50, 110 + shift, 140))
        cv2.rectangle(frame, (80 + shift, 50), (110 + shift, 140), (230, 230, 230), -1)
        result = tracker.update([d], timestamp_seconds=index / 25, frame=frame)
        assert result[0].bbox == d.bbox
        if result[0].track_id is not None:
            ids.append(result[0].track_id)
    assert len(ids) >= 4
    assert len(set(ids)) == 1
    assert tracker.motion_updates == 5


def test_off_field_observations_cannot_create_tracks():
    tracker = AppearanceByteTrackAdapter(
        TrackingConfig(backend="bytetrack-appearance", track_rejected_people=False), frame_rate=25
    )
    frame = np.full((200, 300, 3), 100, np.uint8)
    result = tracker.update(
        [person(participant_status="off_field")], timestamp_seconds=0, frame=frame
    )
    assert result == []


def test_role_profile_requires_repeated_evidence_and_backfills(tmp_path):
    colours = [(240, 240, 240), (20, 220, 220), (220, 210, 20)]
    profiles = []
    for colour, team, role in zip(
        colours, ["white", "yellow", "unknown"], ["player", "player", "referee"], strict=True
    ):
        frame = np.full((200, 300, 3), colour, np.uint8)
        profiles.append(
            {"team": team, "role": role, "descriptor": shirt_descriptor(frame, person()).tolist()}
        )
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"prototypes": profiles}))
    classifier = PrototypeKitClassifier(
        TeamClassificationConfig(
            backend="kit-prototypes",
            appearance_profile_path=str(path),
            light_team_label="white",
            green_team_label="yellow",
            lock_after_observations=4,
        )
    )
    frame = np.full((200, 300, 3), colours[2], np.uint8)
    for index in range(4):
        result = classifier.classify(frame, [person(index, track_id=7)])[0]
        if index < 3:
            assert result.team_label == "unknown"
            assert result.role == "player"
    assert result.role == "referee"
    assert classifier.final_role_assignments()[7][0] == "referee"
    assert classifier.final_track_assignments()[7][0] == "unknown"


def test_reset_never_recycles_ids():
    tracker = AppearanceByteTrackAdapter(TrackingConfig(), frame_rate=25)
    rng = np.random.default_rng(8)
    frame = rng.integers(0, 255, (200, 300, 3), np.uint8)
    # This test isolates explicit reset/id allocation from motion-estimation availability.
    tracker._motion = lambda *args: None
    before = []
    for i in range(4):
        before = tracker.update([person(i)], timestamp_seconds=i / 25, frame=frame)
    tracker.reset()
    after = []
    for i in range(4, 8):
        after = tracker.update([person(i)], timestamp_seconds=i / 25, frame=frame)
    assert before[0].track_id != after[0].track_id


def test_empty_crops_abstain():
    d = replace(person(), bbox=BoundingBox(400, 400, 410, 420))
    assert shirt_descriptor(np.zeros((200, 300, 3), np.uint8), d) is None
