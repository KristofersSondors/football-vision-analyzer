import hashlib
import json

import pytest

from football_vision.common.config import PipelineConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.offline_player_repair import repair_player_job


def source_job(tmp_path):
    folder = tmp_path / "source"
    folder.mkdir()
    rows = [
        Detection(
            f"frame-{f}",
            f,
            f / 25,
            "player",
            0.9,
            BoundingBox(f, 0, f + 10, 30),
            track_id=1 if f < 5 else 2,
        )
        for f in list(range(5)) + list(range(7, 12))
    ]
    rows.append(
        Detection("ball", 3, 3 / 25, "ball", 0.8, BoundingBox(50, 40, 54, 44), track_id=1000000)
    )
    (folder / "detections.jsonl").write_text(
        "".join(json.dumps(row.to_dict()) + "\n" for row in rows)
    )
    state = {
        "status": "succeeded",
        "configuration": PipelineConfig().to_dict(),
        "video": {"fps": 25},
        "counters": {"processed_frames": 12, "unique_tracks": 3},
        "summaries": {"final_team_assignments": {"2": {"label": "unknown"}}},
        "outputs": {"annotated_video": "old-video.mp4"},
    }
    (folder / "manifest.json").write_text(json.dumps(state))
    return folder


def test_export_is_non_destructive_and_replay_does_not_point_to_old_video(tmp_path):
    source = source_job(tmp_path)
    before = {file.name: file.read_bytes() for file in source.iterdir()}
    result = repair_player_job(source, tmp_path / "repaired", fixed_camera=True)
    assert {file.name: file.read_bytes() for file in source.iterdir()} == before
    assert (result / "detections-forward-only.jsonl").read_bytes() == before["detections.jsonl"]
    state = json.loads((result / "manifest.json").read_text())
    assert "annotated_video" not in state["outputs"]
    assert state["configuration"]["render"]["enabled"] is False
    assert not state["summaries"].get("final_team_assignments")
    audit = json.loads((result / "player-identity-repair.json").read_text())
    assert (
        audit["source_detections_sha256"] == hashlib.sha256(before["detections.jsonl"]).hexdigest()
    )
    rows = [json.loads(line) for line in (result / "detections.jsonl").read_text().splitlines()]
    assert {r["track_id"] for r in rows if r["label"] == "player"} == {1}
    assert rows[-1]["track_id"] == 1000000


def test_export_requires_explicit_camera_opt_in(tmp_path):
    with pytest.raises(ValueError, match="fixed-camera"):
        repair_player_job(source_job(tmp_path), tmp_path / "result")


def test_export_never_overwrites_existing_directory(tmp_path):
    folder = source_job(tmp_path)
    with pytest.raises(ValueError, match="already exists"):
        repair_player_job(folder, folder, fixed_camera=True)
