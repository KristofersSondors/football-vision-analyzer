import importlib
import json
import sys
from pathlib import Path

import pytest


def evaluation():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    return importlib.import_module("evaluate_expanded_players")


def test_calibrated_weak_observations_do_not_lower_new_track_birth_threshold(monkeypatch, tmp_path):
    module = evaluation()
    monkeypatch.setattr(module, "OUT", tmp_path)
    (tmp_path / "operating-point.json").write_text(
        json.dumps({"candidate_sha256": "chosen", "selected_threshold": 0.15})
    )
    config = module.configuration(
        "118575", candidate={"sha256": "chosen", "checkpoint": "local-selected.pth"}
    )
    assert config.detector.threshold == 0.15
    assert config.detector.class_thresholds == {0: 0.15}
    assert config.tracking.track_activation_threshold == 0.35
    assert config.tracking.high_confidence_threshold == 0.35
    assert config.detector.tiled_class_ids == [0]


def test_unrelated_checkpoint_cannot_reuse_calibration(monkeypatch, tmp_path):
    module = evaluation()
    monkeypatch.setattr(module, "OUT", tmp_path)
    (tmp_path / "operating-point.json").write_text(
        json.dumps({"candidate_sha256": "other", "selected_threshold": 0.15})
    )
    with pytest.raises(ValueError, match="different detector"):
        module.configuration(
            "118575", candidate={"sha256": "chosen", "checkpoint": "local-selected.pth"}
        )


def test_fresh_camera_never_inherits_a_different_cameras_polygon():
    module = evaluation()
    assert module.configuration("118575").field_filter.enabled
    assert not module.configuration("132831").field_filter.enabled


def test_saved_json_cache_reuses_all_frames_without_running_detector(monkeypatch, tmp_path):
    module = evaluation()
    monkeypatch.setattr(module, "OUT", tmp_path)
    folder = tmp_path / "long-evaluation/118575/baseline"
    folder.mkdir(parents=True)
    raw = folder / "raw.jsonl"
    raw.write_text(
        "".join(json.dumps({"frame_index": i, "detections": []}) + "\n" for i in range(3000))
    )
    receipt = {
        "sha256": module.sha256_file(raw),
        "pipeline": module.configuration("118575").to_dict(),
    }
    manifest = folder / "raw-manifest.json"
    manifest.write_text(json.dumps(receipt))

    def no_new_inference(*args, **kwargs):
        raise AssertionError("A completed cache must not rerun the detector")

    monkeypatch.setattr(module, "RFDETRDetector", no_new_inference)
    batches, _ = module.raw_batches("118575", "baseline", {})
    assert list(batches) == list(range(3000))
    receipt["pipeline"]["detector"]["threshold"] = 0.15
    manifest.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="fixed policy"):
        module.raw_batches("118575", "baseline", {})
