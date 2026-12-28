import importlib
import json
from pathlib import Path

import pytest

from football_vision.training.integrity import sha256_file


@pytest.fixture
def example(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    module = importlib.import_module("evaluate_soccertrack_sample")
    job, sample = tmp_path / "job", tmp_path / "sample"
    job.mkdir()
    sample.mkdir()
    labels = sample / "117092.txt"
    labels.write_text(
        "\n".join(f"{f},{i},{i * 20},0,10,10,-1,-1,-1,-1" for f in range(4) for i in range(1, 23))
    )
    (sample / "import-manifest.json").write_text(
        json.dumps({"video_sha256": "fixture", "labels_sha256": sha256_file(labels)})
    )
    (job / "manifest.json").write_text(
        json.dumps(
            {
                "status": "succeeded",
                "source_sha256": "fixture",
                "configuration": {"processing": {"every_n_frames": 1}},
                "counters": {"processed_frames": 4},
            }
        )
    )
    records = []
    for f in range(4):
        records.append(
            {
                "frame_index": f,
                "field_filter_accepted": True,
                "participant_status": "on_field",
                "track_id": 1 if f < 2 else 2,
                "label": "player",
                "bbox": {"x1": 20, "y1": 0, "x2": 30, "y2": 10},
            }
        )
    records.append(
        {
            "frame_index": 0,
            "field_filter_accepted": True,
            "participant_status": "unknown",
            "track_id": 1000000,
            "label": "ball",
        }
    )
    (job / "detections.jsonl").write_text("\n".join(map(json.dumps, records)))
    return module, job, sample


def test_interval_excludes_other_frames_and_cross_boundary_id_changes(example):
    module, job, sample = example
    all_frames = module.evaluate(job, sample)
    later = module.evaluate(job, sample, frame_start=2, frame_end=4)
    assert all_frames["consecutive_matched_frame_id_changes"] == 1
    assert later["consecutive_matched_frame_id_changes"] == 0
    assert later["evaluated_frames"] == 2
    assert later["matched_player_boxes"] == 2
    assert later["missed_player_boxes"] == 42
    assert later["ball_marker_frames"] == 0
    assert all_frames["ball_marker_frames"] == 1


@pytest.mark.parametrize("start,end", [(-1, 2), (2, 2), (3, 2), (0, 5), (True, 2)])
def test_invalid_intervals_are_rejected(example, start, end):
    module, job, sample = example
    with pytest.raises(ValueError, match="interval"):
        module.evaluate(job, sample, frame_start=start, frame_end=end)
