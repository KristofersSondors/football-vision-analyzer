import importlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from football_vision.common.config import BallTrackingConfig, FieldFilterConfig, PipelineConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.training.integrity import sha256_file


@pytest.mark.parametrize("include_batch_timestamps", [False, True])
def test_coverage_categories_and_cache_integrity(tmp_path, monkeypatch, include_batch_timestamps):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module("audit_ball_candidate_coverage")
    config = PipelineConfig(
        ball_tracking=BallTrackingConfig(enabled=True),
        field_filter=FieldFilterConfig(
            enabled=True,
            normalized_polygon=[[0, 0], [1, 0], [1, 1], [0, 1]],
            boundary_margin_pixels=5,
        ),
    )

    def ball(f, y=50):
        return Detection(f"b{f}", f, f / 25, "ball", 0.9, BoundingBox(49, y - 1, 51, y + 1))

    batches = [
        {"frame_index": f, "detections": [d.to_dict() for d in ds]}
        for f, ds in enumerate([[ball(0)], [], [ball(2, 1)], [ball(3)]])
    ]
    if include_batch_timestamps:
        for batch in batches:
            batch["timestamp_seconds"] = batch["frame_index"] / 25
    raw = tmp_path / "raw-detections.jsonl"
    raw.write_text("\n".join(map(json.dumps, batches)))
    (tmp_path / "detections.jsonl").write_text(
        json.dumps(replace(ball(0), track_id=1000000).to_dict())
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "status": "succeeded",
                "source_sha256": "fixture",
                "configuration": config.to_dict(),
                "summaries": {"raw_detections_sha256": sha256_file(raw)},
                "video": {"width": 100, "height": 100},
                "counters": {"processed_frames": 4},
            }
        )
    )
    result = module.audit(tmp_path)
    assert result["counts"] == {
        "selected": 1,
        "no_valid_candidate": 1,
        "no_certain_on_field_candidate": 1,
        "unselected_with_on_field_candidate": 1,
    }
    with raw.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="changed"):
        module.audit(tmp_path)
