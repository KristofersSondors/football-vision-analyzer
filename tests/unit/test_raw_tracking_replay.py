import importlib
import json
from pathlib import Path

import pytest

from football_vision.common.config import load_config
from football_vision.training.integrity import sha256_file


@pytest.fixture
def replay_case(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    module = importlib.import_module("replay_raw_tracking")
    monkeypatch.setattr(module, "evaluate", lambda *args: {"test_only": True})
    config = load_config(root / "configs/soccertrack-117092-guarded.json").to_dict()
    config["processing"].update(every_n_frames=2, max_frames=2)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))
    source = tmp_path / "source"
    source.mkdir()
    video = tmp_path / "video.mp4"
    video.write_bytes(b"synthetic checksum fixture, not decoded")
    raw = source / "raw-detections.jsonl"
    raw.write_text(
        "\n".join(
            json.dumps({"frame_index": f, "timestamp_seconds": f / 25, "detections": []})
            for f in (0, 2)
        )
    )
    manifest = {
        "status": "succeeded",
        "configuration": config,
        "source_video": str(video),
        "source_sha256": sha256_file(video),
        "video": {"width": 160, "height": 90, "fps": 25},
        "summaries": {"raw_detections_sha256": sha256_file(raw), "scene_cut_frames": [2]},
        "counters": {"processed_frames": 2},
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    return module, source, cfg, tmp_path / "result", tmp_path


def test_replay_counts_empty_frames_and_preserves_sampling(replay_case):
    module, source, cfg, output, sample = replay_case
    module.replay(source, cfg, output, sample)
    result = json.loads((output / "manifest.json").read_text())
    assert result["status"] == "succeeded"
    assert result["counters"]["processed_frames"] == 2
    assert (output / "detections.jsonl").read_text() == ""


def test_replay_refuses_modified_prediction_cache(replay_case):
    module, source, cfg, output, sample = replay_case
    with (source / "raw-detections.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        module.replay(source, cfg, output, sample)
    assert not output.exists()


def test_replay_refuses_changed_inference_or_scene_cuts(replay_case):
    module, source, cfg, output, sample = replay_case
    config = json.loads(cfg.read_text())
    config["detector"]["threshold"] = 0.25
    cfg.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="inference settings"):
        module.replay(source, cfg, output, sample)
    config["detector"]["threshold"] = 0.15
    config["global_analysis"]["scene_cut_threshold"] = 60
    cfg.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="scene-cut settings"):
        module.replay(source, cfg, output, sample)
