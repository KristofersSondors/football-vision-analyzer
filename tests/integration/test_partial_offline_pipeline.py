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
    TeamClassificationConfig,
    TrackingConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.corroborated_detail_detector import CorroboratedDetailDetector
from football_vision.pipeline import run_analysis


@pytest.mark.parametrize("enabled", [False, True])
def test_opt_in_offline_body_confirmation_updates_file_and_counters(sample_video, tmp_path, monkeypatch, enabled):
    class People:
        name = "recorded-person-fixture"

        def detect(self, frame, *, frame_index, timestamp_seconds):
            return [Detection(f"p-{frame_index}", frame_index, timestamp_seconds, "player", .9,
                              BoundingBox(20, 10, 85, 75), role="player")]

    class Ball:
        name = "observations-fixture"

        def __init__(self):
            self.last_recovered_detection_ids = set()
            self.statistics = {"frames": 12, "recovered_frames": 1}

        def detect(self, frame, *, frame_index, timestamp_seconds):
            self.last_recovered_detection_ids = set()
            if frame_index not in (2, 4, 6):
                return []
            identifier = f"f{frame_index}-partial-contact-0" if frame_index == 4 else f"anchor-{frame_index}"
            if frame_index == 4:
                self.last_recovered_detection_ids = {identifier}
            cx = 36 + 2 * frame_index
            return [Detection(identifier, frame_index, timestamp_seconds, "ball", .65 if frame_index == 4 else .9,
                              BoundingBox(cx - 2, 43, cx + 2, 47), role="ball")]

    detector = Ball()
    monkeypatch.setattr(CorroboratedDetailDetector, "from_config", classmethod(lambda cls, *args: detector))
    recovery = CorroboratedDetailConfig(enabled=True, primary_sha256="1" * 64,
        detail_checkpoint_path="d", detail_checkpoint_sha256="2" * 64,
        witness_checkpoint_path="w", witness_checkpoint_sha256="3" * 64,
        head_path="h", head_sha256="4" * 64, backbone_path="b", backbone_sha256="5" * 64,
        partial_contact_enabled=True, partial_contact_head_path="p", partial_contact_head_sha256="6" * 64,
        partial_contact_witness_path="c", partial_contact_witness_sha256="7" * 64,
        partial_contact_offline_confirmation=enabled)
    config = PipelineConfig(output_root=str(tmp_path / "jobs"), detector=DetectorConfig(backend="demo"),
        ball_detector=DetectorConfig(class_map={0: "ball"}), corroborated_detail=recovery,
        field_filter=FieldFilterConfig(enabled=True, boundary_margin_pixels=0,
            normalized_polygon=[[.1, .1], [.9, .1], [.9, .9], [.1, .9]]),
        ball_tracking=BallTrackingConfig(enabled=True, minimum_confidence=.5, high_confidence_start=.74,
            foot_zone_reacquisition_minimum_confidence=.74, require_on_field_start=True,
            tentative_reacquisition_gap_seconds=.01),
        tracking=TrackingConfig(enabled=False), classification=TeamClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False), render=RenderConfig(enabled=False))
    job = run_analysis(sample_video, config, detector=People())
    manifest = json.loads((job / "manifest.json").read_text())
    rows = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    balls = [r for r in rows if r["label"] == "ball" and r.get("track_id") is not None]
    assert {r["frame_index"] for r in balls} == ({2, 4, 6} if enabled else {2, 6})
    assert manifest["counters"]["ball_observations"] == len(balls)
    assert manifest["counters"]["ball_visible_frames"] == len(balls)
    if enabled:
        assert (job / "detections.forward-only.jsonl").is_file()
        report = json.loads((job / "partial-offline-confirmation.json").read_text())
        assert report["added_observed_positions"] == 1 and not report["hidden_positions_invented"]
