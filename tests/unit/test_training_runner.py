from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


def _load_training_script():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "train_rfdetr.py"
    spec = importlib.util.spec_from_file_location("train_rfdetr_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config(tmp_path, **overrides):
    value = {
        "task": "ball",
        "model": "small",
        "dataset_dir": "data/processed/football-ball-v1",
        "output_dir": "models/checkpoints/smoke",
        "device": "cuda",
        "resolution": 576,
        "model_init": {"gradient_checkpointing": True},
        "epochs": 1,
        "batch_size": 1,
        "class_names": ["ball"],
    }
    value.update(overrides)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def test_model_only_options_do_not_leak_into_training_arguments(tmp_path) -> None:
    runner = _load_training_script()
    config = runner._load_config(_config(tmp_path))
    train_args = runner._training_args(
        config,
        dataset_dir=tmp_path / "dataset",
        output_dir=tmp_path / "output",
    )

    assert runner._model_init_args(config) == {
        "device": "cuda",
        "resolution": 576,
        "gradient_checkpointing": True,
    }
    assert train_args["class_names"] == ["ball"]
    assert train_args["epochs"] == 1
    assert "device" not in train_args
    assert "resolution" not in train_args
    assert "model_init" not in train_args


@pytest.mark.parametrize("resolution", [0, 511, 577, True, "576"])
def test_invalid_model_resolution_is_rejected(tmp_path, resolution) -> None:
    runner = _load_training_script()

    with pytest.raises(ValueError, match="multiple of 32"):
        runner._load_config(_config(tmp_path, resolution=resolution))


def test_unknown_or_mistyped_model_init_options_are_rejected(tmp_path) -> None:
    runner = _load_training_script()
    with pytest.raises(ValueError, match="Unsupported model_init"):
        runner._load_config(_config(tmp_path, model_init={"gradient_checkpionting": True}))
    with pytest.raises(TypeError, match="true or false"):
        runner._load_config(_config(tmp_path, model_init={"gradient_checkpointing": 1}))


def test_run_test_must_be_boolean(tmp_path) -> None:
    runner = _load_training_script()

    with pytest.raises(TypeError, match="run_test must be true or false"):
        runner._load_config(_config(tmp_path, run_test="false"))


def test_fine_tuning_requires_pinned_checkpoint_and_fresh_optimizer(tmp_path):
    runner = _load_training_script()
    with pytest.raises(ValueError, match="provided together"):
        runner._load_config(_config(tmp_path, initial_checkpoint="ball.pth"))
    with pytest.raises(ValueError, match="mutually exclusive"):
        runner._load_config(_config(tmp_path, initial_checkpoint="ball.pth",
                                    initial_checkpoint_sha256="a" * 64, resume="last.ckpt"))
    config = runner._load_config(_config(tmp_path, initial_checkpoint="ball.pth",
                                        initial_checkpoint_sha256="a" * 64))
    assert runner._model_init_args(config)["pretrain_weights"] == "ball.pth"
    assert runner._model_init_args(config)["num_classes"] == 1
    args = runner._training_args(config, dataset_dir=tmp_path, output_dir=tmp_path)
    assert "initial_checkpoint" not in args
    assert args["notes"]["initial_checkpoint_sha256"] == "a" * 64


@pytest.mark.parametrize("key,value", [("epochs", 0), ("batch_size", True),
                                       ("grad_accum_steps", -1), ("seed", -1)])
def test_invalid_training_budget_or_seed_is_rejected(tmp_path, key, value):
    runner = _load_training_script()
    with pytest.raises(ValueError, match=key):
        runner._load_config(_config(tmp_path, **{key: value}))


def test_test_split_is_optional_until_final_evaluation(tmp_path, monkeypatch) -> None:
    runner = _load_training_script()
    dataset = tmp_path / "dataset"
    for split in ("train", "valid"):
        annotation_path = dataset / split / "_annotations.coco.json"
        annotation_path.parent.mkdir(parents=True)
        annotation_path.write_text("{}", encoding="utf-8")
    validated = []

    def fake_validate(path, *, require_reviewed, task):
        validated.append(Path(path).parent.name)
        assert require_reviewed is True
        assert task == "ball"
        return {"images": 1, "annotations": 1, "ball": 1}

    monkeypatch.setattr(runner, "validate_coco_file", fake_validate)

    summaries = runner._validate_dataset_splits(
        dataset, task="ball", run_test=False
    )

    assert list(summaries) == ["train", "valid"]
    assert validated == ["train", "valid"]


def test_final_evaluation_requires_reviewed_test_split(tmp_path, monkeypatch) -> None:
    runner = _load_training_script()
    dataset = tmp_path / "dataset"
    for split in ("train", "valid"):
        annotation_path = dataset / split / "_annotations.coco.json"
        annotation_path.parent.mkdir(parents=True)
        annotation_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        runner,
        "validate_coco_file",
        lambda path, **kwargs: {"images": 1, "annotations": 1, "ball": 1},
    )

    with pytest.raises(FileNotFoundError, match="Reviewed test split is missing"):
        runner._validate_dataset_splits(dataset, task="ball", run_test=True)


def test_empty_existing_output_accepts_initial_manifest(tmp_path) -> None:
    runner = _load_training_script()
    output = tmp_path / "output"
    output.mkdir()
    config_path = _config(tmp_path)
    config = runner._load_config(config_path)

    runner._write_run_manifest(
        output,
        config_path=config_path,
        config=config,
        summaries={"train": {"images": 1, "annotations": 1, "ball": 1}},
        dataset_dir=tmp_path / "dataset",
    )

    manifest = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_init"]["gradient_checkpointing"] is True
    assert manifest["model_init"]["resolution"] == 576


def test_run_manifest_records_failure_and_completion(tmp_path) -> None:
    runner = _load_training_script()
    output = tmp_path / "output"
    config_path = _config(tmp_path)
    config = runner._load_config(config_path)
    runner._write_run_manifest(
        output,
        config_path=config_path,
        config=config,
        summaries={"train": {"images": 1, "annotations": 1, "ball": 1}},
        dataset_dir=tmp_path / "dataset",
    )

    runner._update_run_manifest(output, status="failed", error=UnicodeEncodeError(
        "charmap", "✓", 0, 1, "cannot encode"
    ))
    failed = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["error_type"] == "UnicodeEncodeError"
    assert "failed_at" in failed

    metrics = output / "metrics.csv"
    metrics.write_text(
        "epoch,step,train/loss,val/mAP_50_95,val/mAP_50,val/AP/ball,val/precision\n"
        "0,9,1.2,,,,\n"
        "0,9,,0.25,0.50,0.25,0.40\n"
        "1,19,,0.35,0.45,0.35,not-a-number\n",
        encoding="utf-8",
    )
    checkpoint = output / "checkpoint_best_total.pth"
    checkpoint.write_bytes(b"known checkpoint")

    runner._update_run_manifest(
        output, status="completed", training_duration_seconds=12.34567
    )
    completed = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert completed["status"] == "completed"
    assert "completed_at" in completed
    assert completed["training_duration_seconds"] == 12.346
    assert completed["validation_metrics"]["validation_rows"] == 2
    assert completed["validation_metrics"]["final"] == {
        "epoch": 1,
        "step": 19,
        "values": {
            "val/mAP_50_95": 0.35,
            "val/mAP_50": 0.45,
            "val/AP/ball": 0.35,
        },
    }
    assert completed["validation_metrics"]["best"]["val/mAP_50_95"] == {
        "value": 0.35,
        "epoch": 1,
        "step": 19,
    }
    assert completed["validation_metrics"]["best"]["val/mAP_50"] == {
        "value": 0.5,
        "epoch": 0,
        "step": 9,
    }
    assert completed["checkpoints"] == [
        {
            "filename": "checkpoint_best_total.pth",
            "relative_path": "checkpoint_best_total.pth",
            "size_bytes": len(b"known checkpoint"),
            "sha256": hashlib.sha256(b"known checkpoint").hexdigest(),
        }
    ]


def test_malformed_metrics_do_not_block_completion_manifest(tmp_path) -> None:
    runner = _load_training_script()
    output = tmp_path / "output"
    config_path = _config(tmp_path)
    config = runner._load_config(config_path)
    runner._write_run_manifest(
        output,
        config_path=config_path,
        config=config,
        summaries={"train": {"images": 1, "annotations": 1, "ball": 1}},
        dataset_dir=tmp_path / "dataset",
    )
    (output / "metrics.csv").write_bytes(b"\xff\xfeinvalid")

    runner._update_run_manifest(output, status="completed")

    completed = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert completed["status"] == "completed"
    assert "validation_metrics" not in completed
    assert completed["checkpoints"] == []


def test_failure_manifest_does_not_collect_partial_training_artifacts(tmp_path) -> None:
    runner = _load_training_script()
    output = tmp_path / "output"
    config_path = _config(tmp_path)
    config = runner._load_config(config_path)
    runner._write_run_manifest(
        output,
        config_path=config_path,
        config=config,
        summaries={"train": {"images": 1, "annotations": 1, "ball": 1}},
        dataset_dir=tmp_path / "dataset",
    )
    (output / "partial.ckpt").write_bytes(b"partial")

    runner._update_run_manifest(output, status="failed", error=RuntimeError("boom"))

    failed = json.loads((output / "run-manifest.json").read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["error_type"] == "RuntimeError"
    assert failed["error"] == "boom"
    assert "training_duration_seconds" not in failed
    assert "validation_metrics" not in failed
    assert "checkpoints" not in failed
