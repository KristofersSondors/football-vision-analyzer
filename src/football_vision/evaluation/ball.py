from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2

from football_vision.common.config import DetectorConfig
from football_vision.common.schemas import BoundingBox
from football_vision.detection import class_aware_nms
from football_vision.detection.base import Detector
from football_vision.detection.factory import create_detector
from football_vision.training import BALL_REVIEWED_STATES, validate_coco_file

DEFAULT_CONFIDENCE_THRESHOLDS: tuple[float, ...] = tuple(
    round(index * 0.05, 2) for index in range(1, 19)
)
REPORT_SCHEMA_VERSION = "1.1"


def resolve_evaluation_split(
    dataset_dir: str | Path,
    *,
    split: str = "valid",
    allow_test: bool = False,
) -> tuple[Path, Path]:
    """Resolve a prepared split without silently opening the locked test set."""
    if split not in {"valid", "test"}:
        raise ValueError("Ball detector evaluation split must be 'valid' or 'test'")
    if split == "test" and not allow_test:
        raise ValueError(
            "The test split is locked. Use allow_test=True only for the final, "
            "pre-registered evaluation."
        )
    split_dir = Path(dataset_dir).expanduser().resolve() / split
    return split_dir / "_annotations.coco.json", split_dir


def evaluate_ball_predictions(
    coco: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    *,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate COCO-format ball predictions with one-to-one box matching.

    This function is intentionally model-free. Predictions must use COCO ``xywh``
    boxes and scores; the returned report contains only aggregate statistics.
    """
    normalized_thresholds = _normalize_thresholds(thresholds)
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0, 1]")

    images = _index_images(coco)
    ground_truths = _index_ground_truths(coco, images)
    indexed_predictions = _index_predictions(predictions, images)
    sweep = [
        _evaluate_threshold(
            images,
            ground_truths,
            indexed_predictions,
            confidence_threshold=threshold,
            iou_threshold=iou_threshold,
        )
        for threshold in normalized_thresholds
    ]
    best = max(
        sweep,
        key=lambda row: (
            row["f1"],
            row["recall"],
            row["precision"],
            row["confidence_threshold"],
        ),
    )
    condition_image_counts: dict[str, int] = defaultdict(int)
    for image in images.values():
        condition_image_counts[image["ball_visibility"]] += 1

    return {
        "evaluation_protocol": {
            "iou_threshold": iou_threshold,
            "matching": "one-to-one, descending IoU",
            "threshold_selection": (
                "maximum F1; ties prefer recall, precision, then higher threshold"
            ),
            "center_error": "matched box-center distance",
        },
        "dataset": {
            "images": len(images),
            "ground_truth_balls": sum(len(items) for items in ground_truths.values()),
            "positive_images": sum(bool(items) for items in ground_truths.values()),
            "negative_images": sum(not items for items in ground_truths.values()),
            "images_by_ball_visibility": dict(sorted(condition_image_counts.items())),
        },
        "predictions": {
            "count_at_inference_floor": sum(
                float(prediction["score"]) >= normalized_thresholds[0]
                for prediction in predictions
            ),
            "inference_floor": normalized_thresholds[0],
        },
        "coverage_warnings": [
            f"No {condition} images: performance for this condition is not measured."
            for condition in sorted(BALL_REVIEWED_STATES)
            if condition_image_counts[condition] == 0
        ],
        "best_threshold": best["confidence_threshold"],
        "best": best,
        "threshold_sweep": sweep,
    }


def evaluate_reviewed_ball_split(
    dataset_dir: str | Path,
    output_dir: str | Path,
    *,
    detector_config: DetectorConfig,
    split: str = "valid",
    allow_test: bool = False,
    thresholds: Sequence[float] = DEFAULT_CONFIDENCE_THRESHOLDS,
    iou_threshold: float = 0.5,
    detector: Detector | None = None,
    prediction_records: Sequence[Mapping[str, Any]] | None = None,
    validation_report: str | Path | None = None,
) -> dict[str, Any]:
    """Run or score a reviewed ball split and persist COCO predictions/report.

    ``prediction_records`` is an injection seam for deterministic tests and offline
    rescoring. When supplied, no detector or image is loaded.
    """
    normalized_thresholds = _normalize_thresholds(thresholds)
    if split == "test" and len(normalized_thresholds) != 1:
        raise ValueError(
            "The locked test split accepts one frozen confidence threshold, not a sweep"
        )
    if split == "test" and prediction_records is not None:
        raise ValueError("Injected predictions are not permitted for the locked test split")
    if split == "test" and detector is not None:
        raise ValueError("Injected detectors are not permitted for the locked test split")
    frozen_validation = None
    if split == "test":
        if not allow_test:
            raise ValueError("The test split is locked; explicit allow_test=True is required")
        frozen_validation = _validate_frozen_selection(
            validation_report,
            detector_config=detector_config,
            confidence_threshold=normalized_thresholds[0],
            iou_threshold=iou_threshold,
        )
    target = Path(output_dir).expanduser().resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"Evaluation output directory is not empty: {target}")

    annotation_path, image_dir = resolve_evaluation_split(
        dataset_dir, split=split, allow_test=allow_test
    )
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Reviewed annotation file is missing: {annotation_path}")
    validate_coco_file(annotation_path, require_reviewed=True, task="ball")
    coco = json.loads(annotation_path.read_text(encoding="utf-8"))

    if prediction_records is None:
        _validate_detector_config(
            detector_config, inference_floor=normalized_thresholds[0]
        )
        checkpoint_sha256 = (
            _sha256(Path(detector_config.checkpoint_path).expanduser().resolve())
            if detector is None
            else None
        )
        selected_detector = detector or create_detector(detector_config)
        prediction_records = _predict_split(
            coco,
            image_dir=image_dir,
            detector=selected_detector,
            nms_iou_threshold=detector_config.nms_iou_threshold,
        )
        detector_name = selected_detector.name
        model_provenance = {
            "name": detector_name,
            "prediction_source": (
                "model_inference" if detector is None else "injected_detector"
            ),
            "checkpoint_path": detector_config.checkpoint_path if detector is None else None,
            "checkpoint_sha256": checkpoint_sha256,
            "expected_class_names": (
                detector_config.expected_class_names if detector is None else None
            ),
            "inference_resolution": (
                detector_config.inference_resolution if detector is None else None
            ),
            "nms_iou_threshold": detector_config.nms_iou_threshold,
            "configured_detector": asdict(detector_config),
        }
    else:
        detector_name = detector.name if detector is not None else "injected-predictions"
        model_provenance = {
            "name": detector_name,
            "prediction_source": "injected",
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "expected_class_names": None,
            "inference_resolution": None,
            "nms_iou_threshold": None,
        }

    serializable_predictions = [dict(record) for record in prediction_records]
    metrics = evaluate_ball_predictions(
        coco,
        serializable_predictions,
        thresholds=normalized_thresholds,
        iou_threshold=iou_threshold,
    )
    target.mkdir(parents=True, exist_ok=True)
    predictions_path = target / "predictions.coco.json"
    report_path = target / "report.json"
    _write_json(predictions_path, serializable_predictions)

    report = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "task": "ball_detection",
        "split": split,
        "annotation_file": str(annotation_path),
        "annotation_sha256": _sha256(annotation_path),
        "prediction_file": str(predictions_path),
        "prediction_sha256": _sha256(predictions_path),
        "model": model_provenance,
        "frozen_validation": frozen_validation,
        **metrics,
    }
    _write_json(report_path, report)
    return report


def _validate_frozen_selection(
    validation_report: str | Path | None,
    *,
    detector_config: DetectorConfig,
    confidence_threshold: float,
    iou_threshold: float,
) -> dict[str, Any]:
    """Bind test inference to a saved validation choice before accessing test data."""
    if validation_report is None:
        raise ValueError("Test evaluation requires a frozen validation_report")
    path = Path(validation_report).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frozen validation report does not exist: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("split") != "valid" or report.get("task") != "ball_detection":
        raise ValueError("Frozen selection must come from a ball detection validation report")
    model = report.get("model", {})
    if model.get("prediction_source") != "model_inference":
        raise ValueError("Frozen validation report must have model_inference provenance")
    _validate_detector_config(detector_config, inference_floor=confidence_threshold)
    checkpoint_hash = _sha256(Path(detector_config.checkpoint_path).expanduser().resolve())
    if model.get("checkpoint_sha256") != checkpoint_hash:
        raise ValueError("Test checkpoint does not match the frozen validation report")
    if (
        report.get("best_threshold") != confidence_threshold
        or report.get("best", {}).get("confidence_threshold") != confidence_threshold
    ):
        raise ValueError("Test threshold does not match the selected validation threshold")
    if report.get("evaluation_protocol", {}).get("iou_threshold") != iou_threshold:
        raise ValueError("Test IoU criterion does not match the frozen validation report")
    if (
        model.get("inference_resolution") != detector_config.inference_resolution
        or model.get("nms_iou_threshold") != detector_config.nms_iou_threshold
        or model.get("expected_class_names") != detector_config.expected_class_names
    ):
        raise ValueError("Test model settings do not match the frozen validation report")

    recorded_config = model.get("configured_detector")
    if recorded_config is None:
        raise ValueError(
            "Frozen validation report is missing full detector settings; "
            "rerun validation to record resolution, class mapping, NMS, and tiling"
        )
    if not isinstance(recorded_config, dict):
        raise TypeError("Frozen validation detector settings must be an object")
    actual_config = json.loads(json.dumps(asdict(detector_config)))
    for key in (
        "backend", "model_size", "expected_class_names", "inference_resolution",
        "nms_iou_threshold", "class_map", "tiled_class_ids", "tile_rows",
        "tile_columns", "tile_overlap_ratio",
    ):
        if key not in recorded_config or recorded_config[key] != actual_config[key]:
            raise ValueError(f"Test {key} does not match the frozen validation report")

    artifacts: dict[str, Path] = {}
    for label, path_key, hash_key in (
        ("predictions", "prediction_file", "prediction_sha256"),
        ("annotations", "annotation_file", "annotation_sha256"),
    ):
        artifact_value = report.get(path_key)
        if not artifact_value or not report.get(hash_key):
            raise ValueError(f"Frozen validation report is missing hashed {label}")
        artifact = Path(artifact_value).expanduser()
        if not artifact.is_absolute():
            artifact = path.parent / artifact
        if not artifact.is_file() or _sha256(artifact) != report[hash_key]:
            raise ValueError(f"Frozen validation {label} are missing or changed")
        artifacts[label] = artifact
    sweep = report.get("threshold_sweep", [])
    if not sweep or any("confidence_threshold" not in row for row in sweep):
        raise ValueError("Frozen validation report is missing its threshold selection sweep")
    rescored = evaluate_ball_predictions(
        json.loads(artifacts["annotations"].read_text(encoding="utf-8")),
        json.loads(artifacts["predictions"].read_text(encoding="utf-8")),
        thresholds=[row["confidence_threshold"] for row in sweep],
        iou_threshold=iou_threshold,
    )
    if report.get("best") != rescored["best"]:
        raise ValueError("Frozen threshold selection does not reproduce from validation data")
    return {"report_file": str(path), "report_sha256": _sha256(path)}


def _validate_detector_config(config: DetectorConfig, *, inference_floor: float) -> None:
    if config.backend != "rfdetr":
        raise ValueError("Ball checkpoint evaluation requires the RF-DETR backend")
    if config.checkpoint_path is None:
        raise ValueError("A custom RF-DETR checkpoint_path is required")
    if not Path(config.checkpoint_path).expanduser().resolve().is_file():
        raise FileNotFoundError(f"RF-DETR checkpoint does not exist: {config.checkpoint_path}")
    if config.expected_class_names != ["ball"]:
        raise ValueError("The custom checkpoint must declare expected_class_names=['ball']")
    if config.inference_resolution is None:
        raise ValueError("An explicit inference_resolution is required")
    if config.inference_resolution % 32:
        raise ValueError("inference_resolution must be a multiple of 32")
    if config.class_map != {0: "ball"}:
        raise ValueError("The one-class checkpoint requires class_map={0: 'ball'}")
    effective_threshold = config.class_thresholds.get(0, config.threshold)
    if effective_threshold > inference_floor:
        raise ValueError(
            "Detector inference threshold must be at or below the sweep's lowest threshold"
        )


def _predict_split(
    coco: Mapping[str, Any],
    *,
    image_dir: Path,
    detector: Detector,
    nms_iou_threshold: float,
) -> list[dict[str, int | float]]:
    predictions: list[dict[str, int | float]] = []
    images = sorted(coco.get("images", []), key=lambda image: int(image["id"]))
    for position, image in enumerate(images, start=1):
        image_path = image_dir / str(image["file_name"])
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise RuntimeError(f"Could not read evaluation image: {image_path}")
        if frame.shape[:2] != (int(image["height"]), int(image["width"])):
            raise ValueError(
                f"Evaluation image dimensions do not match its annotations: {image_path}"
            )
        detections = detector.detect(
            frame,
            frame_index=int(image.get("source_frame_index", image["id"])),
            timestamp_seconds=float(image.get("source_timestamp_seconds", 0.0)),
        )
        balls = class_aware_nms(
            [detection for detection in detections if detection.label == "ball"],
            iou_threshold=nms_iou_threshold,
        )
        for detection in balls:
            predictions.append(
                {
                    "image_id": int(image["id"]),
                    "category_id": 1,
                    "bbox": [
                        detection.bbox.x1,
                        detection.bbox.y1,
                        detection.bbox.width,
                        detection.bbox.height,
                    ],
                    "score": detection.confidence,
                }
            )
        if position % 25 == 0 or position == len(images):
            print(f"Evaluated {position}/{len(images)} reviewed images")
    return predictions


def _evaluate_threshold(
    images: Mapping[int, Mapping[str, Any]],
    ground_truths: Mapping[int, Sequence[BoundingBox]],
    predictions: Mapping[int, Sequence[tuple[BoundingBox, float]]],
    *,
    confidence_threshold: float,
    iou_threshold: float,
) -> dict[str, Any]:
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    center_errors: list[float] = []
    normalized_center_errors: list[float] = []
    condition_counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "images": 0,
            "ground_truth_balls": 0,
            "true_positives": 0,
            "false_negatives": 0,
            "false_positives": 0,
        }
    )

    for image_id, image in images.items():
        condition = str(image["ball_visibility"])
        gt_boxes = list(ground_truths[image_id])
        pred_boxes = [
            item for item in predictions[image_id] if item[1] >= confidence_threshold
        ]
        matches = _one_to_one_matches(gt_boxes, pred_boxes, iou_threshold=iou_threshold)
        image_tp = len(matches)
        image_fp = len(pred_boxes) - image_tp
        image_fn = len(gt_boxes) - image_tp
        true_positives += image_tp
        false_positives += image_fp
        false_negatives += image_fn

        counts = condition_counts[condition]
        counts["images"] += 1
        counts["ground_truth_balls"] += len(gt_boxes)
        counts["true_positives"] += image_tp
        counts["false_negatives"] += image_fn
        counts["false_positives"] += image_fp

        diagonal = math.hypot(float(image["width"]), float(image["height"]))
        for gt_index, pred_index in matches:
            error = _center_distance(gt_boxes[gt_index], pred_boxes[pred_index][0])
            center_errors.append(error)
            normalized_center_errors.append(error / diagonal)

    precision = _safe_ratio(true_positives, true_positives + false_positives)
    recall = _safe_ratio(true_positives, true_positives + false_negatives)
    f1 = _safe_ratio(2.0 * precision * recall, precision + recall)
    conditions: dict[str, dict[str, int | float | None]] = {}
    for condition in sorted(BALL_REVIEWED_STATES):
        counts = dict(condition_counts[condition])
        gt_count = counts["ground_truth_balls"]
        conditions[condition] = {
            **counts,
            "recall": (
                _safe_ratio(counts["true_positives"], gt_count) if gt_count else None
            ),
        }

    return {
        "confidence_threshold": confidence_threshold,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "center_error": _center_error_summary(center_errors, normalized_center_errors),
        "recall_by_ball_visibility": conditions,
    }


def _one_to_one_matches(
    ground_truths: Sequence[BoundingBox],
    predictions: Sequence[tuple[BoundingBox, float]],
    *,
    iou_threshold: float,
) -> list[tuple[int, int]]:
    candidates: list[tuple[float, float, int, int]] = []
    for gt_index, ground_truth in enumerate(ground_truths):
        for pred_index, (prediction, score) in enumerate(predictions):
            iou = _intersection_over_union(ground_truth, prediction)
            if iou >= iou_threshold:
                candidates.append((iou, score, gt_index, pred_index))
    matched_ground_truths: set[int] = set()
    matched_predictions: set[int] = set()
    matches: list[tuple[int, int]] = []
    for _, _, gt_index, pred_index in sorted(candidates, reverse=True):
        if gt_index in matched_ground_truths or pred_index in matched_predictions:
            continue
        matched_ground_truths.add(gt_index)
        matched_predictions.add(pred_index)
        matches.append((gt_index, pred_index))
    return matches


def _index_images(coco: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    images: dict[int, Mapping[str, Any]] = {}
    for image in coco.get("images", []):
        image_id = int(image["id"])
        if image_id in images:
            raise ValueError(f"Duplicate COCO image id: {image_id}")
        visibility = image.get("ball_visibility")
        if visibility not in BALL_REVIEWED_STATES:
            raise ValueError(f"Image {image_id} has invalid ball_visibility {visibility!r}")
        dimensions = (float(image.get("width", 0)), float(image.get("height", 0)))
        if any(not math.isfinite(value) or value <= 0 for value in dimensions):
            raise ValueError(f"Image {image_id} has invalid dimensions")
        images[image_id] = image
    if not images:
        raise ValueError("Evaluation dataset contains no images")
    return images


def _index_ground_truths(
    coco: Mapping[str, Any], images: Mapping[int, Mapping[str, Any]]
) -> dict[int, list[BoundingBox]]:
    categories = coco.get("categories", [])
    if (
        len(categories) != 1
        or categories[0].get("id") != 1
        or categories[0].get("name") != "ball"
    ):
        raise ValueError("Ball evaluation requires one COCO category: id=1, name='ball'")
    ground_truths = {image_id: [] for image_id in images}
    for annotation in coco.get("annotations", []):
        if int(annotation["category_id"]) != 1:
            raise ValueError("Ground truth is not in the ball category")
        image_id = int(annotation["image_id"])
        if image_id not in images:
            raise ValueError(f"Ground truth references unknown image id {image_id}")
        ground_truths[image_id].append(_xywh_box(annotation["bbox"], context="ground truth"))
    return ground_truths


def _index_predictions(
    predictions: Sequence[Mapping[str, Any]], images: Mapping[int, Mapping[str, Any]]
) -> dict[int, list[tuple[BoundingBox, float]]]:
    indexed = {image_id: [] for image_id in images}
    for index, prediction in enumerate(predictions):
        image_id = int(prediction["image_id"])
        if image_id not in images:
            raise ValueError(f"Prediction {index} references unknown image id {image_id}")
        if int(prediction.get("category_id", 1)) != 1:
            raise ValueError(f"Prediction {index} is not in the ball category")
        score = float(prediction["score"])
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"Prediction {index} has an invalid score")
        indexed[image_id].append(
            (_xywh_box(prediction["bbox"], context=f"prediction {index}"), score)
        )
    return indexed


def _xywh_box(values: Any, *, context: str) -> BoundingBox:
    if (
        not isinstance(values, (list, tuple))
        or len(values) != 4
        or not all(isinstance(value, (int, float)) for value in values)
    ):
        raise ValueError(f"{context} must have a numeric four-value COCO bbox")
    x, y, width, height = (float(value) for value in values)
    if not all(math.isfinite(value) for value in (x, y, width, height)):
        raise ValueError(f"{context} bbox must contain finite values")
    if width <= 0.0 or height <= 0.0:
        raise ValueError(f"{context} bbox width and height must be positive")
    return BoundingBox(x, y, x + width, y + height)


def _normalize_thresholds(thresholds: Sequence[float]) -> tuple[float, ...]:
    if not thresholds:
        raise ValueError("At least one confidence threshold is required")
    normalized = tuple(sorted({round(float(value), 6) for value in thresholds}))
    if any(not math.isfinite(value) or not 0.0 < value < 1.0 for value in normalized):
        raise ValueError("Confidence thresholds must be finite values in (0, 1)")
    return normalized


def _intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = width * height
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union > 0.0 else 0.0


def _center_distance(first: BoundingBox, second: BoundingBox) -> float:
    first_x = (first.x1 + first.x2) / 2.0
    first_y = (first.y1 + first.y2) / 2.0
    second_x = (second.x1 + second.x2) / 2.0
    second_y = (second.y1 + second.y2) / 2.0
    return math.hypot(first_x - second_x, first_y - second_y)


def _center_error_summary(
    errors: Sequence[float], normalized_errors: Sequence[float]
) -> dict[str, int | float | None]:
    if not errors:
        return {
            "matched_boxes": 0,
            "mean_pixels": None,
            "median_pixels": None,
            "p95_pixels": None,
            "mean_image_diagonal_fraction": None,
        }
    ordered = sorted(errors)
    p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    return {
        "matched_boxes": len(errors),
        "mean_pixels": statistics.fmean(errors),
        "median_pixels": statistics.median(errors),
        "p95_pixels": ordered[p95_index],
        "mean_image_diagonal_fraction": statistics.fmean(normalized_errors),
    }


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
