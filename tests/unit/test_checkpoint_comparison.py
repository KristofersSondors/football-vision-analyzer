from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest


def _load_script():
    path = Path(__file__).resolve().parents[2] / "scripts/compare_ball_checkpoints.py"
    spec = importlib.util.spec_from_file_location("compare_ball_checkpoints", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixture(tmp_path):
    module = _load_script()
    incumbent = tmp_path / "old.pth"
    incumbent.write_bytes(b"old")
    run = tmp_path / "run"
    run.mkdir()
    candidate = run / "best.pth"
    candidate.write_bytes(b"new")
    training = run / "run-manifest.json"
    training.write_text(json.dumps({
        "status": "completed", "checkpoints": [
            {"relative_path": "best.pth", "sha256": module.sha256_file(candidate)},
        ],
    }))
    config = tmp_path / "config.json"
    config.write_text("{}")
    args = argparse.Namespace(
        incumbent=incumbent, candidate=candidate, training_manifest=training,
        config=config, dataset_dir=tmp_path / "dataset", output_dir=tmp_path / "comparison",
        threshold=0.74, resolutions=[896, 1024],
    )
    return module, args


def test_checkpoint_comparison_refuses_running_or_unpinned_candidate(tmp_path):
    module, args = _fixture(tmp_path)
    args.training_manifest.write_text(json.dumps({"status": "initialized"}))
    with pytest.raises(ValueError, match="finish"):
        module.compare(args)
    args.training_manifest.write_text(json.dumps({"status": "completed"}))
    with pytest.raises(ValueError, match="checksum"):
        module.compare(args)
    assert not args.output_dir.exists()


def test_checkpoint_comparison_runs_four_matched_validation_only_cases(tmp_path, monkeypatch):
    module, args = _fixture(tmp_path)
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        assert command[command.index("--split") + 1] == "valid"
        assert command[command.index("--thresholds") + 1] == "0.74"
        assert "--allow-test" not in command
        destination = Path(command[command.index("--output-dir") + 1])
        destination.mkdir()
        checkpoint = Path(command[command.index("--checkpoint") + 1])
        report = {
            "split": "valid", "best_threshold": 0.74, "annotation_sha256": "a" * 64,
            "model": {"checkpoint_sha256": module.sha256_file(checkpoint),
                      "prediction_source": "model_inference"},
            "best": {"true_positives": 1, "false_positives": 0, "false_negatives": 0,
                     "precision": 1, "recall": 1, "f1": 1, "center_error": {},
                     "recall_by_ball_visibility": {}},
        }
        (destination / "report.json").write_text(json.dumps(report))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = module.compare(args)
    assert result["status"] == "completed"
    assert len(calls) == 4
    assert [(row["checkpoint"], row["resolution"]) for row in result["results"]] == [
        ("incumbent", 896), ("incumbent", 1024), ("candidate", 896), ("candidate", 1024),
    ]
    assert (args.output_dir / "comparison.json").is_file()
    with pytest.raises(FileExistsError):
        module.compare(args)
