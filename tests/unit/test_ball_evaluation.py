from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import asdict, replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from football_vision.common.config import DetectorConfig
from football_vision.evaluation.ball import (
    _validate_frozen_selection,
    evaluate_ball_predictions,
    evaluate_reviewed_ball_split,
    resolve_evaluation_split,
)


class _EmptyBallDetector:
    name = "fake-ball-detector"

    def detect(self, frame, *, frame_index, timestamp_seconds):
        return []


def _load_evaluation_script():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_ball_detector.py"
    spec = importlib.util.spec_from_file_location("evaluate_ball_detector_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _reviewed_coco() -> dict:
    return {
        "info": {"annotation_status": "reviewed", "annotation_task": "ball"},
        "categories": [
            {"id": 1, "name": "ball", "supercategory": "football_object"}
        ],
        "images": [
            {
                "id": 1,
                "file_name": "clear.jpg",
                "width": 100,
                "height": 100,
                "ball_visibility": "visible_clear",
                "review_status": "reviewed",
            },
            {
                "id": 2,
                "file_name": "blurred.jpg",
                "width": 100,
                "height": 100,
                "ball_visibility": "visible_blurred",
                "review_status": "reviewed",
            },
            {
                "id": 3,
                "file_name": "occluded.jpg",
                "width": 100,
                "height": 100,
                "ball_visibility": "occluded",
                "review_status": "reviewed",
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [10, 10, 10, 10],
                "area": 100,
                "iscrowd": 0,
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 1,
                "bbox": [50, 50, 10, 10],
                "area": 100,
                "iscrowd": 0,
            },
        ],
    }


def _fake_predictions() -> list[dict]:
    return [
        {"image_id": 1, "category_id": 1, "bbox": [10, 10, 10, 10], "score": 0.8},
        {"image_id": 1, "category_id": 1, "bbox": [11, 11, 10, 10], "score": 0.4},
        {"image_id": 3, "category_id": 1, "bbox": [20, 20, 8, 8], "score": 0.3},
    ]


def test_threshold_sweep_uses_one_to_one_matches_and_selects_best_f1() -> None:
    report = evaluate_ball_predictions(
        _reviewed_coco(), _fake_predictions(), thresholds=[0.2, 0.5, 0.9]
    )

    low, best, high = report["threshold_sweep"]
    assert (low["true_positives"], low["false_positives"], low["false_negatives"]) == (
        1,
        2,
        1,
    )
    assert low["precision"] == pytest.approx(1 / 3)
    assert low["recall"] == pytest.approx(0.5)
    assert best["confidence_threshold"] == 0.5
    assert best["precision"] == 1.0
    assert best["recall"] == 0.5
    assert best["f1"] == pytest.approx(2 / 3)
    assert high["f1"] == 0.0
    assert report["best_threshold"] == 0.5


def test_center_error_and_visibility_recall_include_negative_conditions() -> None:
    predictions = [
        {"image_id": 1, "category_id": 1, "bbox": [13, 10, 10, 10], "score": 0.8},
        {"image_id": 3, "category_id": 1, "bbox": [20, 20, 8, 8], "score": 0.8},
    ]
    row = evaluate_ball_predictions(
        _reviewed_coco(), predictions, thresholds=[0.5]
    )["best"]

    assert row["center_error"]["matched_boxes"] == 1
    assert row["center_error"]["mean_pixels"] == 3.0
    assert row["center_error"]["mean_image_diagonal_fraction"] == pytest.approx(
        3 / (100**2 + 100**2) ** 0.5
    )
    conditions = row["recall_by_ball_visibility"]
    assert conditions["visible_clear"]["recall"] == 1.0
    assert conditions["visible_blurred"]["recall"] == 0.0
    assert conditions["occluded"]["recall"] is None
    assert conditions["occluded"]["false_positives"] == 1


def test_test_split_is_locked_before_any_file_is_read(tmp_path) -> None:
    with pytest.raises(ValueError, match="test split is locked"):
        resolve_evaluation_split(tmp_path / "missing", split="test")

    annotation_path, image_dir = resolve_evaluation_split(
        tmp_path / "dataset", split="test", allow_test=True
    )
    assert annotation_path == image_dir / "_annotations.coco.json"


def test_reviewed_split_can_be_scored_from_injected_predictions_without_model(
    tmp_path,
) -> None:
    dataset_dir = tmp_path / "dataset"
    valid_dir = dataset_dir / "valid"
    valid_dir.mkdir(parents=True)
    annotation_path = valid_dir / "_annotations.coco.json"
    annotation_path.write_text(json.dumps(_reviewed_coco()), encoding="utf-8")
    output_dir = tmp_path / "evaluation"

    report = evaluate_reviewed_ball_split(
        dataset_dir,
        output_dir,
        detector_config=DetectorConfig(),
        thresholds=[0.5],
        prediction_records=_fake_predictions(),
    )

    assert report["model"]["name"] == "injected-predictions"
    assert report["split"] == "valid"
    assert json.loads((output_dir / "predictions.coco.json").read_text()) == _fake_predictions()
    saved_report = json.loads((output_dir / "report.json").read_text())
    assert saved_report["best_threshold"] == 0.5
    assert saved_report["annotation_sha256"]


def test_unlocked_test_split_rejects_threshold_selection_sweep(tmp_path) -> None:
    test_dir = tmp_path / "dataset" / "test"
    test_dir.mkdir(parents=True)
    (test_dir / "_annotations.coco.json").write_text(
        json.dumps(_reviewed_coco()), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="one frozen confidence threshold"):
        evaluate_reviewed_ball_split(
            tmp_path / "dataset",
            tmp_path / "evaluation",
            detector_config=DetectorConfig(),
            split="test",
            allow_test=True,
            thresholds=[0.3, 0.5],
            prediction_records=_fake_predictions(),
        )


def test_cli_builds_custom_checkpoint_config_at_explicit_resolution(tmp_path) -> None:
    runner = _load_evaluation_script()
    project = tmp_path / "project"
    config_dir = project / "configs"
    checkpoint = project / "models" / "ball.pth"
    config_dir.mkdir(parents=True)
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"fake-checkpoint")
    (project / "pyproject.toml").write_text("[project]\nname='fixture'\n")
    config_path = config_dir / "detector.json"
    config_path.write_text(
        json.dumps(
            {
                "ball_detector": {
                    "backend": "rfdetr",
                    "model_size": "small",
                    "checkpoint_path": "models/ball.pth",
                    "expected_class_names": ["ball"],
                    "class_map": {"0": "ball"},
                }
            }
        ),
        encoding="utf-8",
    )

    detector, root = runner._evaluation_detector_config(
        config_path,
        checkpoint_override=None,
        resolution=576,
        inference_floor=0.05,
    )

    assert root == project
    assert detector.checkpoint_path == str(checkpoint.resolve())
    assert detector.inference_resolution == 576
    assert detector.threshold == 0.05
    assert detector.class_thresholds == {0: 0.05}


@pytest.mark.parametrize("use_override", [False, True])
def test_checkpoint_provenance_distinguishes_factory_and_injected_detectors(
    tmp_path, monkeypatch, use_override,
) -> None:
    valid_dir = tmp_path / "dataset" / "valid"
    valid_dir.mkdir(parents=True)
    coco = _reviewed_coco()
    (valid_dir / "_annotations.coco.json").write_text(
        json.dumps(coco), encoding="utf-8"
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    for image in coco["images"]:
        assert cv2.imwrite(str(valid_dir / image["file_name"]), frame)
    checkpoint = tmp_path / "ball.pth"
    checkpoint.write_bytes(b"fake-checkpoint")
    detector_config = DetectorConfig(
        backend="rfdetr",
        checkpoint_path=str(checkpoint),
        expected_class_names=["ball"],
        inference_resolution=576,
        threshold=0.05,
        class_map={0: "ball"},
        class_thresholds={0: 0.05},
    )

    monkeypatch.setattr(
        "football_vision.evaluation.ball.create_detector",
        lambda config: _EmptyBallDetector(),
    )
    report = evaluate_reviewed_ball_split(
        tmp_path / "dataset",
        tmp_path / "evaluation",
        detector_config=detector_config,
        thresholds=[0.05],
        detector=_EmptyBallDetector() if use_override else None,
    )

    if use_override:
        assert report["model"]["prediction_source"] == "injected_detector"
        assert report["model"]["checkpoint_sha256"] is None
        assert report["model"]["checkpoint_path"] is None
        assert report["model"]["inference_resolution"] is None
    else:
        assert report["model"]["prediction_source"] == "model_inference"
        assert report["model"]["checkpoint_sha256"] == hashlib.sha256(
            b"fake-checkpoint"
        ).hexdigest()
        assert report["model"]["inference_resolution"] == 576
    assert report["prediction_sha256"] == hashlib.sha256(
        Path(report["prediction_file"]).read_bytes()
    ).hexdigest()


def test_locked_test_rejects_detector_override_before_reading_data(tmp_path) -> None:
    with pytest.raises(ValueError, match="Injected detectors"):
        evaluate_reviewed_ball_split(
            tmp_path / "missing-dataset", tmp_path / "output",
            detector_config=DetectorConfig(), detector=_EmptyBallDetector(),
            split="test", allow_test=True, thresholds=[0.5],
        )


def test_evaluation_reports_unmeasured_conditions_without_claiming_zero_recall() -> None:
    report = evaluate_ball_predictions(_reviewed_coco(), [], thresholds=[0.5])
    assert any("visible_stationary" in item for item in report["coverage_warnings"])
    assert report["best"]["recall_by_ball_visibility"]["visible_stationary"]["recall"] is None


def test_evaluation_rejects_decoded_image_dimension_mismatch(tmp_path) -> None:
    from football_vision.evaluation.ball import _predict_split

    assert cv2.imwrite(str(tmp_path / "clear.jpg"), np.zeros((50, 50, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="dimensions do not match"):
        _predict_split(
            _reviewed_coco(), image_dir=tmp_path, detector=_EmptyBallDetector(),
            nms_iou_threshold=0.3,
        )


def test_evaluation_does_not_silently_score_the_wrong_coco_category() -> None:
    coco = _reviewed_coco()
    coco["categories"][0]["name"] = "player"
    with pytest.raises(ValueError, match="one COCO category"):
        evaluate_ball_predictions(coco, [], thresholds=[0.5])
    coco = _reviewed_coco()
    coco["annotations"][0]["category_id"] = 2
    with pytest.raises(ValueError, match="Ground truth is not in the ball category"):
        evaluate_ball_predictions(coco, [], thresholds=[0.5])


def _frozen_validation_fixture(tmp_path):
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"frozen-model")
    annotations = tmp_path / "valid-annotations.json"
    annotations.write_text(json.dumps(_reviewed_coco()), encoding="utf-8")
    predictions = tmp_path / "valid-predictions.json"
    predictions.write_text(json.dumps(_fake_predictions()), encoding="utf-8")
    config = DetectorConfig(
        checkpoint_path=str(checkpoint), expected_class_names=["ball"],
        inference_resolution=896, class_map={0: "ball"}, threshold=0.05,
    )
    report = {
        "task": "ball_detection", "split": "valid",
        "annotation_file": str(annotations),
        "annotation_sha256": hashlib.sha256(annotations.read_bytes()).hexdigest(),
        "prediction_file": str(predictions),
        "prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "model": {
            "prediction_source": "model_inference",
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "expected_class_names": config.expected_class_names,
            "inference_resolution": config.inference_resolution,
            "nms_iou_threshold": config.nms_iou_threshold,
            "configured_detector": asdict(config),
        },
        **evaluate_ball_predictions(
            _reviewed_coco(), _fake_predictions(), thresholds=[0.2, 0.5, 0.9],
        ),
    }
    path = tmp_path / "validation-report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    return config, path, report


def test_test_evaluation_requires_validation_binding_before_accessing_test_data(tmp_path):
    with pytest.raises(ValueError, match="requires a frozen validation_report"):
        evaluate_reviewed_ball_split(
            tmp_path / "unread-test-data", tmp_path / "output",
            detector_config=DetectorConfig(), split="test", allow_test=True,
            thresholds=[0.5],
        )


def test_frozen_selection_reproduces_validation_choice(tmp_path):
    config, path, _ = _frozen_validation_fixture(tmp_path)
    frozen = _validate_frozen_selection(
        path, detector_config=config, confidence_threshold=0.5, iou_threshold=0.5,
    )
    assert frozen["report_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("change", ["checkpoint", "resolution", "nms", "tiling", "threshold"])
def test_frozen_selection_rejects_changed_inference_settings(tmp_path, change):
    config, path, _ = _frozen_validation_fixture(tmp_path)
    threshold = 0.5
    if change == "checkpoint":
        Path(config.checkpoint_path).write_bytes(b"different-model")
    elif change == "resolution":
        config = replace(config, inference_resolution=1024)
    elif change == "nms":
        config = replace(config, nms_iou_threshold=0.3)
    elif change == "tiling":
        config = replace(config, tiled_class_ids=[0])
    else:
        threshold = 0.2
    with pytest.raises(ValueError, match="does not match|do not match"):
        _validate_frozen_selection(
            path, detector_config=config, confidence_threshold=threshold, iou_threshold=0.5,
        )


@pytest.mark.parametrize("change", ["injected", "missing_settings", "predictions", "choice"])
def test_frozen_selection_rejects_unverifiable_validation_report(tmp_path, change):
    config, path, report = _frozen_validation_fixture(tmp_path)
    threshold = 0.5
    if change == "injected":
        report["model"]["prediction_source"] = "injected_detector"
    elif change == "missing_settings":
        report["model"].pop("configured_detector")
    elif change == "predictions":
        Path(report["prediction_file"]).write_text("[]", encoding="utf-8")
    else:
        threshold = 0.2
        report["best_threshold"] = threshold
        report["best"] = report["threshold_sweep"][0]
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        _validate_frozen_selection(
            path, detector_config=config, confidence_threshold=threshold, iou_threshold=0.5,
        )


def test_evaluation_refuses_to_overwrite_a_nonempty_output_directory(tmp_path) -> None:
    output_dir = tmp_path / "evaluation"
    output_dir.mkdir()
    (output_dir / "existing-report.json").write_text("do not replace", encoding="utf-8")

    with pytest.raises(ValueError, match="output directory is not empty"):
        evaluate_reviewed_ball_split(
            tmp_path / "missing-dataset",
            output_dir,
            detector_config=DetectorConfig(),
            prediction_records=[],
            thresholds=[0.5],
        )
