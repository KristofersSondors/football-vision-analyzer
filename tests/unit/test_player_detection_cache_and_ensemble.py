import json
from dataclasses import replace

import pytest

from football_vision.common.detection_cache import read_detection_batches
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.player_ensemble import merge_player_detectors


def player(identifier="a", x=20, confidence=0.8, **kwargs):
    return Detection(
        identifier, 0, 0.0, "player", confidence, BoundingBox(x, 10, x + 20, 60), **kwargs
    )


def test_raw_reader_preserves_low_scores_other_labels_and_original_order(tmp_path):
    path = tmp_path / "raw.jsonl"
    rows = [player("low", confidence=0.05), replace(player("ball"), label="ball"), player("high")]
    path.write_text(
        json.dumps({"frame_index": 0, "detections": [d.to_dict() for d in rows]}) + "\n"
    )
    assert read_detection_batches(path) == {0: rows}


@pytest.mark.parametrize("kind", ["duplicate-frame", "duplicate-id", "tracked", "misaligned"])
def test_raw_reader_rejects_inconsistent_source_rows(tmp_path, kind):
    path = tmp_path / "bad.jsonl"
    d = player()
    if kind == "tracked":
        d = replace(d, track_id=3)
    if kind == "misaligned":
        d = replace(d, frame_index=1)
    detections = [d, d] if kind == "duplicate-id" else [d]
    row = json.dumps({"frame_index": 0, "detections": [r.to_dict() for r in detections]}) + "\n"
    path.write_text(row * (2 if kind == "duplicate-frame" else 1))
    with pytest.raises(ValueError):
        read_detection_batches(path)


def test_ensemble_preserves_baseline_and_only_adds_actual_separate_players():
    baseline = [player("generic")]
    added = player("learned", x=100, confidence=0.65, source_class_id=0)
    result = merge_player_detectors(baseline, [added], minimum_confidence=0.35)
    assert result[0] is baseline[0]
    assert result[1] == replace(added, detection_id="trained-player-learned")
    assert result[1].bbox is added.bbox and result[1].confidence == added.confidence


def test_ensemble_does_not_duplicate_players_add_weak_boxes_or_track_staff():
    baseline = [player("generic")]
    candidates = [
        player("duplicate"),
        player("weak", x=100, confidence=0.2),
        replace(player("staff", x=200), role="staff"),
        replace(player("off", x=300), field_filter_accepted=False),
        replace(player("ball", x=400), label="ball"),
    ]
    assert merge_player_detectors(baseline, candidates, minimum_confidence=0.35) == baseline


def test_ensemble_cannot_turn_forecasts_or_other_frames_into_detections():
    with pytest.raises(ValueError, match="frame"):
        merge_player_detectors(
            [player()], [replace(player("future"), frame_index=1)], minimum_confidence=0.35
        )
    with pytest.raises(ValueError, match="before identity"):
        merge_player_detectors([player(track_id=9)], [], minimum_confidence=0.35)
