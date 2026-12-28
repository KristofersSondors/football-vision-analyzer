import json

from football_vision.common.config import (
    BallTrackingConfig,
    DetectorConfig,
    GlobalAnalysisConfig,
    MotionDetailConfig,
    PipelineConfig,
    RenderConfig,
    TrackingConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.motion_detail_detector import MotionDetailDetector
from football_vision.pipeline import run_analysis


class NoPeople:
    name = "no-people-test"

    def detect(self,frame,*,frame_index,timestamp_seconds):
        return []


class RecordedBall:
    name = "research-motion-detail-test"

    def __init__(self):
        self.statistics = {"frames":0,"crop_search_frames":0,"recovered_frames":0}

    def reset(self):
        pass

    def detect(self,frame,*,frame_index,timestamp_seconds):
        self.statistics["frames"] += 1
        return [Detection(f"b{frame_index}",frame_index,timestamp_seconds,"ball",.9,
                          BoundingBox(40,30,45,35),role="ball")]


def test_opt_in_pipeline_records_research_mode_without_changing_defaults(sample_video,tmp_path,monkeypatch):
    wrapped = RecordedBall()
    monkeypatch.setattr(MotionDetailDetector,"from_config",classmethod(lambda cls,*args:wrapped))
    settings = MotionDetailConfig(enabled=True,checkpoint_sha256="0"*64,
        head_path="test",head_sha256="0"*64,backbone_path="test",backbone_sha256="0"*64)
    config = PipelineConfig(output_root=str(tmp_path/"jobs"),
        detector=DetectorConfig(backend="demo"),ball_detector=DetectorConfig(class_map={0:"ball"}),
        motion_detail=settings,ball_tracking=BallTrackingConfig(enabled=True,minimum_confidence=.5,
            high_confidence_start=.74,foot_zone_reacquisition_minimum_confidence=.74),
        tracking=TrackingConfig(enabled=False),global_analysis=GlobalAnalysisConfig(enabled=False),render=RenderConfig(enabled=False))
    job = run_analysis(sample_video,config,detector=NoPeople())
    manifest = json.loads((job/"manifest.json").read_text())
    assert manifest["status"] == "succeeded"
    assert manifest["configuration"]["ball_detector_runtime_name"] == wrapped.name
    assert manifest["summaries"]["motion_detail"]["frames"] == 12
    assert any("research-only" in warning for warning in manifest["warnings"])
    assert not PipelineConfig().motion_detail.enabled
