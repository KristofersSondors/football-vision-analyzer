import json

from football_vision.common.config import (
    BallTrackingConfig,
    DetectorConfig,
    FieldFilterConfig,
    GlobalAnalysisConfig,
    PipelineConfig,
    ProcessingConfig,
    RenderConfig,
    RoleClassificationConfig,
    TeamClassificationConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.pipeline import run_analysis


class BoundaryBallDetector:
    name = "boundary-ball-fixture"

    def detect(self, frame, *, frame_index, timestamp_seconds):
        return [
            Detection(
                f"uncertain-{frame_index}",
                frame_index,
                timestamp_seconds,
                "ball",
                0.99,
                BoundingBox(79, 62, 81, 64),
            ),
            Detection(
                f"inside-{frame_index}",
                frame_index,
                timestamp_seconds,
                "ball",
                0.8,
                BoundingBox(79, 29, 81, 31),
            ),
        ]


def test_ball_acquisition_does_not_treat_boundary_uncertainty_as_on_field(sample_video, tmp_path):
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "ball"}),
        processing=ProcessingConfig(max_frames=3),
        ball_tracking=BallTrackingConfig(
            enabled=True,
            require_on_field_start=True,
            minimum_confidence=0.5,
            high_confidence_start=0.5,
            foot_zone_reacquisition_minimum_confidence=0.5,
        ),
        field_filter=FieldFilterConfig(
            enabled=True,
            include_uncertain=True,
            normalized_polygon=[[0, 0], [1, 0], [1, 0.7], [0, 0.7]],
            boundary_margin_pixels=12,
        ),
        classification=TeamClassificationConfig(enabled=False),
        role_classification=RoleClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False, camera_motion_compensation=False),
        render=RenderConfig(enabled=False),
    )
    job = run_analysis(sample_video, config, detector=BoundaryBallDetector())
    records = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    assert len(records) == 3
    assert all(d["detection_id"].startswith("inside-") for d in records)


class BallLeavesPitchDetector:
    name = "ball-leaves-pitch-fixture"

    def detect(self, frame, *, frame_index, timestamp_seconds):
        y = 30 if frame_index != 1 else 85
        return [Detection(
            f"ball-{frame_index}", frame_index, timestamp_seconds, "ball", 0.9,
            BoundingBox(79, y - 1, 81, y + 1),
        )]


def test_pipeline_stops_following_ball_outside_pitch_and_reacquires(sample_video, tmp_path):
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "ball"}),
        processing=ProcessingConfig(max_frames=3),
        ball_tracking=BallTrackingConfig(
            enabled=True, require_on_field_start=True,
            minimum_confidence=0.5, high_confidence_start=0.5,
            foot_zone_reacquisition_minimum_confidence=0.5,
            maximum_distance_ratio=0.8, maximum_speed_ratio_per_second=10.0,
        ),
        field_filter=FieldFilterConfig(
            enabled=True, normalized_polygon=[[0, 0], [1, 0], [1, 0.7], [0, 0.7]],
            boundary_margin_pixels=5,
        ),
        classification=TeamClassificationConfig(enabled=False),
        role_classification=RoleClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False, camera_motion_compensation=False),
        render=RenderConfig(enabled=False),
    )
    job = run_analysis(sample_video, config, detector=BallLeavesPitchDetector())
    records = [json.loads(line) for line in (job / "detections.jsonl").read_text().splitlines()]
    assert [item["frame_index"] for item in records] == [0, 2]
