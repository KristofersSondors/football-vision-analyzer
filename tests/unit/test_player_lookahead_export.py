import json

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from scripts.resolve_player_job_lookahead import export_job


def make_job(path, status="succeeded"):
    path.mkdir()
    manifest = {
        "status": status,
        "configuration": {
            "tracking": {"backend": "bytetrack"},
            "processing": {"every_n_frames": 1},
            "render": {"enabled": True},
        },
        "counters": {"processed_frames": 5},
        "video": {"fps": 25},
        "summaries": {},
        "outputs": {"annotated_video": "old.mp4"},
    }
    (path / "manifest.json").write_text(json.dumps(manifest))
    rows = [
        Detection(f"{i}", i, i / 25, "player", 0.8, BoundingBox(10, 10, 30, 50), track_id=0)
        for i in range(5)
    ]
    (path / "detections.jsonl").write_text("".join(json.dumps(d.to_dict()) + "\n" for d in rows))
    return rows


def test_lookahead_export_never_overwrites_sources_or_reuses_stale_video(tmp_path):
    source, target = tmp_path / "source", tmp_path / "result"
    make_job(source)
    original = (source / "detections.jsonl").read_bytes()
    manifest = (source / "manifest.json").read_bytes()
    export_job(source, target, 1, fixed_camera=True)
    assert (source / "detections.jsonl").read_bytes() == original
    assert (source / "manifest.json").read_bytes() == manifest
    assert (target / "detections-forward-only.jsonl").read_bytes() == original
    result = json.loads((target / "manifest.json").read_text())
    assert "annotated_video" not in result["outputs"]
    assert not result["configuration"]["render"]["enabled"]
    with pytest.raises(ValueError, match="new output"):
        export_job(source, target, 1, fixed_camera=True)


def test_lookahead_export_requires_completed_source_and_fixed_camera(tmp_path):
    source, target = tmp_path / "source", tmp_path / "result"
    make_job(source, status="failed")
    with pytest.raises(ValueError, match="fixed-camera"):
        export_job(source, target, 1)
    with pytest.raises(ValueError, match="completed"):
        export_job(source, target, 1, fixed_camera=True)
    assert not target.exists()
