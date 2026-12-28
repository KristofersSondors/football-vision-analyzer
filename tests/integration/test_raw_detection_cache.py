import hashlib
import json

from football_vision.common.config import (
    DetectorConfig,
    GlobalAnalysisConfig,
    PipelineConfig,
    ProcessingConfig,
    RenderConfig,
    TeamClassificationConfig,
)
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.pipeline import run_analysis


class SparseDetector:
    name = "cache-test"

    def detect(self, frame, *, frame_index, timestamp_seconds):
        if frame_index == 1:
            return []
        return [
            Detection(
                str(frame_index),
                frame_index,
                timestamp_seconds,
                "player",
                0.9,
                BoundingBox(40, 20, 60, 70),
            )
        ]


def test_raw_cache_preserves_empty_frames_untracked_boxes_and_hash(sample_video, tmp_path):
    config = PipelineConfig(
        output_root=str(tmp_path / "jobs"),
        detector=DetectorConfig(backend="demo", class_map={0: "player"}),
        processing=ProcessingConfig(max_frames=3, save_raw_detections=True),
        classification=TeamClassificationConfig(enabled=False),
        global_analysis=GlobalAnalysisConfig(enabled=False, camera_motion_compensation=False),
        render=RenderConfig(enabled=False),
    )
    job = run_analysis(sample_video, config, detector=SparseDetector())
    raw = (job / "raw-detections.jsonl").read_bytes()
    batches = [json.loads(line) for line in raw.splitlines()]
    assert [b["frame_index"] for b in batches] == [0, 1, 2]
    assert batches[1]["detections"] == []
    assert all(d["track_id"] is None for b in batches for d in b["detections"])
    manifest = json.loads((job / "manifest.json").read_text())
    assert manifest["summaries"]["raw_detections_sha256"] == hashlib.sha256(raw).hexdigest()
