from __future__ import annotations

import json

from football_vision.common.config import (
    BallTrackingConfig,
    DetectorConfig,
    FieldFilterConfig,
    GlobalAnalysisConfig,
    PipelineConfig,
    ProcessingConfig,
    RenderConfig,
    TeamClassificationConfig,
    TrackingConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.ingestion import iter_video_frames, probe_video
from football_vision.pipeline import run_analysis


def test_probe_and_sampling(sample_video) -> None:
    metadata = probe_video(sample_video)
    frames = list(iter_video_frames(sample_video, every_n_frames=3))
    assert metadata.width == 160
    assert metadata.height == 90
    assert metadata.fps == 10.0
    assert metadata.frame_count == 12
    assert [frame.frame_index for frame in frames] == [0, 3, 6, 9]
    assert frames[-1].timestamp_seconds == 0.9


def test_demo_pipeline_creates_traceable_outputs(sample_video, tmp_path) -> None:
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "demo-object"}),
        processing=ProcessingConfig(every_n_frames=2, max_frames=4),
    )
    job_dir = run_analysis(sample_video, config)

    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    detections = [
        json.loads(line)
        for line in (job_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    ]

    assert manifest["status"] == "succeeded"
    assert manifest["counters"]["processed_frames"] == 4
    assert manifest["counters"]["detections"] == 4
    assert manifest["counters"]["tracked_observations"] >= 1
    assert manifest["counters"]["unique_tracks"] == 1
    assert manifest["configuration"]["detector_runtime_name"] == "demo-color-detector"
    assert manifest["configuration"]["tracker_runtime_name"] == "bytetrack-2.6.0"
    assert len(manifest["source_sha256"]) == 64
    assert len(detections) == 4
    assert all(item["label"] == "demo-object" for item in detections)
    track_ids = [item["track_id"] for item in detections if item["track_id"] is not None]
    assert len(set(track_ids)) == 1
    assert (job_dir / "annotated.mp4").stat().st_size > 0
    profile = json.loads((job_dir / "global-profile.json").read_text(encoding="utf-8"))
    assert profile["scanned_samples"] >= 1
    assert manifest["outputs"]["global_profile"].endswith("global-profile.json")


class _DuplicateDetector:
    @property
    def name(self) -> str:
        return "duplicate-test-detector"

    def detect(self, frame, *, frame_index: int, timestamp_seconds: float):
        return [
            Detection(
                detection_id=f"{frame_index}-best",
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                label="player",
                confidence=0.9,
                bbox=BoundingBox(40, 20, 60, 70),
            ),
            Detection(
                detection_id=f"{frame_index}-duplicate",
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                label="player",
                confidence=0.6,
                bbox=BoundingBox(41, 21, 61, 71),
            ),
        ]


class _SeparateBallDetector:
    @property
    def name(self) -> str:
        return "separate-ball-test-detector"

    def detect(self, frame, *, frame_index: int, timestamp_seconds: float):
        return [
            Detection(
                detection_id="shared-id",
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                label="ball",
                confidence=0.9,
                bbox=BoundingBox(100, 40, 106, 46),
                source_class_id=0,
                role="ball",
            ),
            Detection(
                detection_id="nearby-ball",
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                label="ball",
                confidence=0.8,
                bbox=BoundingBox(101, 41, 107, 47),
                source_class_id=0,
                role="ball",
            ),
        ]


class _MainPlayerDetector:
    @property
    def name(self) -> str:
        return "main-player-test-detector"

    def detect(self, frame, *, frame_index: int, timestamp_seconds: float):
        return [
            Detection(
                detection_id="shared-id",
                frame_index=frame_index,
                timestamp_seconds=timestamp_seconds,
                label="player",
                confidence=0.9,
                bbox=BoundingBox(40, 20, 60, 70),
                source_class_id=1,
            )
        ]


def test_field_filter_receives_duplicate_suppressed_detections(sample_video, tmp_path) -> None:
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "player"}),
        processing=ProcessingConfig(max_frames=1),
        tracking=TrackingConfig(enabled=False),
        classification=TeamClassificationConfig(enabled=False),
        field_filter=FieldFilterConfig(
            enabled=True,
            normalized_polygon=[[0, 0], [1, 0], [1, 1], [0, 1]],
            boundary_margin_pixels=0,
        ),
        global_analysis=GlobalAnalysisConfig(enabled=False),
        render=RenderConfig(enabled=False),
    )

    job_dir = run_analysis(sample_video, config, detector=_DuplicateDetector())
    detections = (job_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))

    assert len(detections) == 1
    assert manifest["counters"]["suppressed_duplicate_detections"] == 1


def test_separate_ball_detector_has_unique_ids_own_nms_and_accurate_warning(
    sample_video, tmp_path, monkeypatch
) -> None:
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(
            backend="demo",
            class_map={0: "player"},
            nms_iou_threshold=0.95,
        ),
        ball_detector=DetectorConfig(
            backend="rfdetr",
            checkpoint_path="models/checkpoints/ball.pth",
            expected_class_names=["ball"],
            class_map={0: "ball"},
            nms_iou_threshold=0.10,
        ),
        processing=ProcessingConfig(max_frames=1),
        tracking=TrackingConfig(enabled=False),
        ball_tracking=BallTrackingConfig(enabled=True),
        classification=TeamClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False),
        render=RenderConfig(enabled=False),
    )
    monkeypatch.setattr(
        "football_vision.pipeline.create_detector",
        lambda detector_config: _SeparateBallDetector(),
    )

    job_dir = run_analysis(sample_video, config, detector=_MainPlayerDetector())

    detections = [
        json.loads(line)
        for line in (job_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))

    assert {item["label"] for item in detections} == {"player", "ball"}
    assert {item["detection_id"] for item in detections} == {
        "main:shared-id",
        "ball:shared-id",
    }
    assert manifest["counters"]["detections"] == 3
    assert manifest["counters"]["suppressed_duplicate_detections"] == 1
    assert manifest["counters"]["raw_ball_candidates"] == 2
    assert any(
        "separate football-specific RF-DETR checkpoint" in warning
        for warning in manifest["warnings"]
    )
    assert all("generic COCO" not in warning for warning in manifest["warnings"])
    assert all("does not contain" not in warning for warning in manifest["warnings"])


def test_field_filter_rejects_off_field_ball_and_tracks_rejected_people(
    sample_video, tmp_path, monkeypatch
) -> None:
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "player"}),
        ball_detector=DetectorConfig(
            backend="rfdetr",
            checkpoint_path="models/checkpoints/ball.pth",
            expected_class_names=["ball"],
            class_map={0: "ball"},
            nms_iou_threshold=0.10,
        ),
        processing=ProcessingConfig(max_frames=3),
        tracking=TrackingConfig(enabled=True, minimum_consecutive_frames=1),
        ball_tracking=BallTrackingConfig(enabled=True),
        classification=TeamClassificationConfig(enabled=False),
        field_filter=FieldFilterConfig(
            enabled=True,
            normalized_polygon=[[0, 0], [0.2, 0], [0.2, 0.2], [0, 0.2]],
            boundary_margin_pixels=0,
            include_uncertain=False,
        ),
        global_analysis=GlobalAnalysisConfig(enabled=False),
        render=RenderConfig(enabled=False),
    )
    monkeypatch.setattr(
        "football_vision.pipeline.create_detector",
        lambda detector_config: _SeparateBallDetector(),
    )

    job_dir = run_analysis(sample_video, config, detector=_MainPlayerDetector())
    detections = [
        json.loads(line)
        for line in (job_dir / "detections.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    manifest = json.loads((job_dir / "manifest.json").read_text(encoding="utf-8"))
    balls = [item for item in detections if item["label"] == "ball"]
    people = [item for item in detections if item["label"] == "player"]

    assert balls == []
    assert people
    assert all(item["participant_status"] == "off_field" for item in people)
    assert any(item["track_id"] is not None for item in people)
    assert manifest["counters"]["raw_ball_candidates"] == 6
    assert manifest["counters"]["ball_observations"] == 0
    assert any("Clearly off-field ball candidates cannot continue" in warning
               for warning in manifest["warnings"])
