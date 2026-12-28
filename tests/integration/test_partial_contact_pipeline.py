import json

import pytest

from football_vision.common.config import (
    BallTrackingConfig,
    CorroboratedDetailConfig,
    DetectorConfig,
    FieldFilterConfig,
    GlobalAnalysisConfig,
    PipelineConfig,
    RenderConfig,
    TrackingConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.detection.partial_contact_detector import PartialContactDetector
from football_vision.pipeline import run_analysis


@pytest.mark.parametrize("position,should_track", [("inside", True), ("outside", False), ("boundary", False)])
def test_partial_contact_observation_must_pass_real_pipeline_field_gate(
    sample_video, tmp_path, monkeypatch, position, should_track
):
    class Empty:
        name = "none"

        def detect(self, frame, **kwargs):
            return []

    class Located:
        name = "observed"

        def detect(self, frame, *, frame_index, timestamp_seconds):
            cx = frame.shape[1] * {"inside": .5, "outside": .03, "boundary": .2}[position]
            cy = frame.shape[0] * .5
            return [Detection(f"b-{frame_index}", frame_index, timestamp_seconds, "ball", .85,
                    BoundingBox(cx - 2, cy - 2, cx + 2, cy + 2), role="ball")]

    class Verifier:
        def __init__(self, score):
            self.score = score

        def score_boxes(self, frame, boxes):
            return [self.score] * len(boxes)

    baseline = CorroboratedDetailDetector(Empty(), Located, Located, Empty, Verifier(0.))
    wrapped = PartialContactDetector(baseline, Verifier(1.), Located)
    monkeypatch.setattr(CorroboratedDetailDetector, "from_config", classmethod(lambda cls, *args: wrapped))
    recovery = CorroboratedDetailConfig(enabled=True, primary_sha256="1" * 64,
        detail_checkpoint_path="d", detail_checkpoint_sha256="2" * 64,
        witness_checkpoint_path="w", witness_checkpoint_sha256="3" * 64,
        head_path="h", head_sha256="4" * 64, backbone_path="b", backbone_sha256="5" * 64,
        partial_contact_enabled=True, partial_contact_head_path="p", partial_contact_head_sha256="6" * 64,
        partial_contact_witness_path="c", partial_contact_witness_sha256="7" * 64)
    config = PipelineConfig(output_root=str(tmp_path / "jobs"), detector=DetectorConfig(backend="demo"),
        ball_detector=DetectorConfig(class_map={0: "ball"}), corroborated_detail=recovery,
        field_filter=FieldFilterConfig(enabled=True, boundary_margin_pixels=0,
            normalized_polygon=[[.2, .2], [.9, .2], [.9, .9], [.2, .9]]),
        ball_tracking=BallTrackingConfig(enabled=True, minimum_confidence=.5, high_confidence_start=.74,
            foot_zone_reacquisition_minimum_confidence=.74, require_on_field_start=True),
        tracking=TrackingConfig(enabled=False), global_analysis=GlobalAnalysisConfig(enabled=False),
        render=RenderConfig(enabled=False))
    job = run_analysis(sample_video, config, detector=Empty())
    manifest = json.loads((job / "manifest.json").read_text())
    assert manifest["status"] == "succeeded"
    assert manifest["summaries"]["corroborated_detail"]["partial_contact_enabled"]
    rows = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    tracked = [row for row in rows if row["label"] == "ball" and row.get("track_id") is not None]
    assert bool(tracked) == should_track
