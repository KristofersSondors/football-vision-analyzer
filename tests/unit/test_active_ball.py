import json
from dataclasses import replace

import pytest

from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.active_ball import ActiveBallTracker, load_controls, validate_event


def ball(frame, x=100, confidence=0.9):
    return Detection(f"b{frame}-{x}", frame, frame / 10, "ball", confidence,
                     BoundingBox(x, 100, x + 8, 108), role="ball")


def tracker(events=None):
    return ActiveBallTracker(BallTrackingConfig(enabled=True, maximum_gap_seconds=0.3),
                             frame_width=1000, frame_height=500, fps=10,
                             events=events or {0: {"action": "select", "bbox": [100,100,8,8]}})


def test_requires_selection_and_emits_provenance_for_human_anchor():
    t = tracker({2: {"action":"select", "bbox":[100,100,8,8]}})
    assert t.update([ball(0)], timestamp_seconds=0) == []
    result = t.update([], timestamp_seconds=0.2)
    assert result[0].detection_id.startswith("manual-active-")
    assert t.status == "manual_selection"


def test_assistant_anchor_is_distinct_from_human_and_model_evidence():
    from football_vision.reporting.video import ball_status_text
    event = validate_event({"action":"select", "bbox":[100,100,8,8], "author":"assistant"},
                           width=1000, height=500)
    assert event["author"] == "assistant"
    t = tracker({0:event})
    result = t.update([], timestamp_seconds=0)
    assert result[0].detection_id.startswith("assistant-active-")
    assert t.status == "assistant_selection"
    assert ball_status_text(result) == "BALL: AI DRAFT - VERIFY"
    with pytest.raises(ValueError, match="author"):
        validate_event({**event,"author":"unknown"}, width=1000, height=500)


def test_follows_nearby_evidence_not_distant_high_confidence_spare():
    t = tracker()
    t.update([], timestamp_seconds=0)
    result = t.update([ball(1, 101, .8), ball(1, 600, .99)], timestamp_seconds=.1)
    assert result[0].bbox.x1 == 101


def test_missing_does_not_emit_a_prediction_and_expiry_does_not_auto_restart():
    t = tracker()
    t.update([], timestamp_seconds=0)
    assert t.update([], timestamp_seconds=.1) == []
    assert t.status == "temporarily_missing"
    assert t.update([ball(4)], timestamp_seconds=.4) == []
    assert t.update([ball(5)], timestamp_seconds=.5) == []
    assert t.status == "lost"


def test_mark_lost_cut_and_new_selection():
    t = tracker({0:{"action":"select","bbox":[100,100,8,8]},
                 1:{"action":"lost","bbox":None},3:{"action":"select","bbox":[600,100,8,8]}})
    t.update([], timestamp_seconds=0)
    assert t.update([ball(1)], timestamp_seconds=.1) == []
    assert t.update([ball(2)], timestamp_seconds=.2) == []
    assert t.update([], timestamp_seconds=.3)[0].bbox.x1 == 600
    t.reset()
    assert t.update([ball(4,600)], timestamp_seconds=.4) == []


@pytest.mark.parametrize("bbox", [[-1,0,8,8],[0,0,0,8],[990,0,20,8],[0,0,float("nan"),8],
                                  [True,0,8,8],[0,0,400,400],"invalid"])
def test_invalid_human_box_rejected(bbox):
    with pytest.raises(ValueError):
        validate_event({"action":"select","bbox":bbox},width=1000,height=500)


def test_controls_bind_to_source_dimensions_and_sampling(tmp_path):
    path = tmp_path / "controls.json"
    payload = {"schema_version":"1.0","kind":"active-ball-controls","source_sha256":"source",
               "width":1000,"height":500,"events":{"2":{"action":"select","bbox":[1,2,8,8]}}}
    path.write_text(json.dumps(payload))
    options = {"source_sha256":"source","width":1000,"height":500,"stride":2,"frame_count":10}
    assert 2 in load_controls(path, **options)
    for changes in ({"source_sha256":"other"},{"width":200},{"stride":3},{"frame_count":2}):
        with pytest.raises(ValueError):
            load_controls(path, **{**options,**changes})


def test_selected_target_configuration_does_not_mutate_original():
    config = BallTrackingConfig(maximum_distance_ratio=.1)
    t = ActiveBallTracker(config,frame_width=1000,frame_height=500,events={},fps=10)
    assert t.config.maximum_distance_ratio == .02
    assert config.maximum_distance_ratio == .1
    assert replace(config).maximum_distance_ratio == .1
