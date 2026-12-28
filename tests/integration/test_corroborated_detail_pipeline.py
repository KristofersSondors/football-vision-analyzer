import json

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
from football_vision.pipeline import run_analysis


class NoPeople:
    name="none"

    def detect(self,frame,*,frame_index,timestamp_seconds):
        return []


class Observations:
    name="corroborated-test-observations"

    def __init__(self):
        self.statistics={"frames":12,"detail_search_frames":12,"recovered_frames":12}

    def detect(self,frame,*,frame_index,timestamp_seconds):
        return [Detection(f"inside-{frame_index}",frame_index,timestamp_seconds,"ball",.85,
                    BoundingBox(40,30,45,35),role="ball"),
                Detection(f"spare-outside-{frame_index}",frame_index,timestamp_seconds,"ball",.99,
                    BoundingBox(2,2,5,5),role="ball")]


def test_real_pipeline_does_not_start_on_stronger_off_field_ball(sample_video,tmp_path,monkeypatch):
    monkeypatch.setattr(CorroboratedDetailDetector,"from_config",classmethod(lambda cls,*args:Observations()))
    recovery=CorroboratedDetailConfig(enabled=True,primary_sha256="1"*64,
        detail_checkpoint_path="detail",detail_checkpoint_sha256="2"*64,
        witness_checkpoint_path="witness",witness_checkpoint_sha256="3"*64,
        head_path="head",head_sha256="4"*64,backbone_path="backbone",backbone_sha256="5"*64)
    config=PipelineConfig(output_root=str(tmp_path/"jobs"),detector=DetectorConfig(backend="demo"),
        ball_detector=DetectorConfig(class_map={0:"ball"}),corroborated_detail=recovery,
        field_filter=FieldFilterConfig(enabled=True,boundary_margin_pixels=0,
            normalized_polygon=[[.2,.2],[.9,.2],[.9,.9],[.2,.9]]),
        ball_tracking=BallTrackingConfig(enabled=True,minimum_confidence=.5,high_confidence_start=.74,
            foot_zone_reacquisition_minimum_confidence=.74,require_on_field_start=True),tracking=TrackingConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False),render=RenderConfig(enabled=False))
    job=run_analysis(sample_video,config,detector=NoPeople())
    manifest=json.loads((job/"manifest.json").read_text())
    assert manifest["status"]=="succeeded"
    assert manifest["summaries"]["corroborated_detail"]["on_field_start_required"]
    output=[json.loads(line) for line in (job/"detections.jsonl").read_text().splitlines()]
    balls=[d for d in output if d["label"]=="ball" and d.get("track_id") is not None]
    assert balls and all(d["bbox"]["x1"]>=40 for d in balls)
    assert all(d["field_filter_accepted"] for d in balls)


def test_recovery_at_uncertain_boundary_cannot_take_over_existing_track(sample_video,tmp_path,monkeypatch):
    class BoundaryObservations(Observations):
        def __init__(self):
            super().__init__()
            self.last_recovered_detection_ids=set()

        def detect(self,frame,*,frame_index,timestamp_seconds):
            identifier=f"candidate-{frame_index}"
            self.last_recovered_detection_ids=set()
            box=BoundingBox(40,30,45,35)
            if frame_index>=3:
                left=frame.shape[1]*.2
                box=BoundingBox(left-2.5,30,left+2.5,35)
                self.last_recovered_detection_ids={identifier}
            return [Detection(identifier,frame_index,timestamp_seconds,"ball",.9,box,role="ball")]
    wrapped=BoundaryObservations()
    monkeypatch.setattr(CorroboratedDetailDetector,"from_config",classmethod(lambda cls,*args:wrapped))
    recovery=CorroboratedDetailConfig(enabled=True,primary_sha256="1"*64,
        detail_checkpoint_path="detail",detail_checkpoint_sha256="2"*64,
        witness_checkpoint_path="witness",witness_checkpoint_sha256="3"*64,
        head_path="head",head_sha256="4"*64,backbone_path="backbone",backbone_sha256="5"*64)
    config=PipelineConfig(output_root=str(tmp_path/"jobs"),detector=DetectorConfig(backend="demo"),
        ball_detector=DetectorConfig(class_map={0:"ball"}),corroborated_detail=recovery,
        field_filter=FieldFilterConfig(enabled=True,boundary_margin_pixels=0,
            normalized_polygon=[[.2,.2],[.9,.2],[.9,.9],[.2,.9]]),
        ball_tracking=BallTrackingConfig(enabled=True,minimum_confidence=.5,high_confidence_start=.74,
            foot_zone_reacquisition_minimum_confidence=.74,require_on_field_start=True),
        tracking=TrackingConfig(enabled=False),global_analysis=GlobalAnalysisConfig(enabled=False),
        render=RenderConfig(enabled=False))
    job=run_analysis(sample_video,config,detector=NoPeople())
    rows=[json.loads(line) for line in (job/"detections.jsonl").read_text().splitlines()]
    observed=[r for r in rows if r["label"]=="ball" and r.get("track_id") is not None]
    assert observed and {r["frame_index"] for r in observed}=={0,1,2}
