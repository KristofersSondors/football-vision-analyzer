from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from football_vision.common.config import BallTrackingConfig, DetectorConfig, PipelineConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.ingestion import iter_video_frames
from football_vision.pipeline import sha256_file


@pytest.mark.parametrize("source_kind", ["analysis", "cpu-postprocessing-replay", "guided-ball-replay", "guided-lost"])
def test_recovery_preserves_original_records_and_renders_all_frames(
    sample_video, tmp_path, monkeypatch, source_kind,
):
    path = Path(__file__).resolve().parents[2] / "scripts/recover_ball_gaps.py"
    spec = importlib.util.spec_from_file_location("recover_ball_gaps", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def ball(index):
        return Detection(f"b{index}", index, index / 10, "ball", 0.9,
                         BoundingBox(79, 44, 81, 46), track_id=1000000, role="ball")

    class Detector:
        def detect(self, frame, *, frame_index, timestamp_seconds):
            return [ball(frame_index)]

    monkeypatch.setattr(module, "create_detector", lambda config: Detector())
    checkpoint = tmp_path / "fixture.pth"
    checkpoint.write_bytes(b"mock-detector-fixture")
    config = PipelineConfig(
        ball_detector=DetectorConfig(checkpoint_path=str(checkpoint),
                                     expected_class_names=["ball"], class_map={0: "ball"}),
        ball_tracking=BallTrackingConfig(enabled=True),
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    job = tmp_path / "original"
    job.mkdir()
    records = [ball(0), Detection("p2", 2, 0.2, "player", 0.8,
                                  BoundingBox(20, 20, 30, 40), field_filter_accepted=False),
               ball(3)]
    source_records = job / "detections.jsonl"
    source_records.write_text("".join(json.dumps(item.to_dict()) + "\n" for item in records),
                              encoding="utf-8")
    original_hash = sha256_file(source_records)
    manifest = {"status": "succeeded", "source_video": str(sample_video),
                "source_sha256": sha256_file(sample_video),
                "kind": "guided-ball-replay" if source_kind == "guided-lost" else source_kind,
                "configuration": config.to_dict()}
    if source_kind != "cpu-postprocessing-replay":
        manifest["counters"] = {"processed_frames": 4}
    else:
        manifest["processed_frames"] = 4
    if source_kind.startswith("guided"):
        controls = job / "active-ball-controls.json"
        controls.write_text(json.dumps({"schema_version":"1.0", "kind":"active-ball-controls",
                                       "source_sha256":sha256_file(sample_video),
                                       "width":160, "height":90,
                                       "events":{"2":{"action":"lost","bbox":None}}
                                       if source_kind == "guided-lost" else {}}))
        manifest["controls_sha256"] = sha256_file(controls)
    (job / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    output = module.run(argparse.Namespace(source_job=job, config=config_path,
                                           output_root=tmp_path / "recovered",
                                           crop_size=512, no_render=False))
    report = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert report["status"] == "succeeded"
    if source_kind.startswith("guided"):
        assert report["kind"] == "guided-ball-gap-recovery"
        assert report["configuration"]["ball_controls"]["sha256"] == manifest["controls_sha256"]
    assert report["counters"]["recovered_ball_observations"] == (0 if source_kind == "guided-lost" else 2)
    assert sha256_file(source_records) == original_hash
    result = [json.loads(line) for line in (output / "detections.jsonl").read_text().splitlines()]
    by_id = {item["detection_id"]: item for item in result}
    assert all(by_id[item.detection_id] == item.to_dict() for item in records)
    assert len(list(iter_video_frames(output / "annotated.mp4"))) == 4
    with pytest.raises(ValueError, match="original job"):
        module.run(argparse.Namespace(source_job=output))
    if source_kind.startswith("guided"):
        controls.write_text("{}")
        with pytest.raises(ValueError, match="checksum"):
            module.run(argparse.Namespace(source_job=job, config=config_path,
                                           output_root=tmp_path / "tampered",
                                           crop_size=512, no_render=True))
