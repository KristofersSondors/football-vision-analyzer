from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from football_vision.common.config import DetectorConfig, load_config
from football_vision.evaluation import (
    DEFAULT_CONFIDENCE_THRESHOLDS,
    evaluate_reviewed_ball_split,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a custom RF-DETR ball checkpoint on reviewed validation data"
    )
    parser.add_argument("--config", type=Path, required=True, help="Pipeline JSON config")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Override ball_detector.checkpoint_path from the config",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        required=True,
        help="Explicit RF-DETR inference resolution (multiple of 32)",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=DEFAULT_CONFIDENCE_THRESHOLDS,
        help="Validation confidence sweep (default: 0.05 through 0.90)",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--split", choices=("valid", "test"), default="valid")
    parser.add_argument(
        "--validation-report", type=Path,
        help="For test only: validation report freezing checkpoint, settings and threshold",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicitly unlock the final test split; never needed for threshold selection",
    )
    return parser


def _find_project_root(config_path: Path) -> Path:
    for candidate in (config_path.parent, *config_path.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    return Path.cwd().resolve()


def _resolve_project_path(path: Path, project_root: Path) -> Path:
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (project_root / expanded).resolve()


def _evaluation_detector_config(
    config_path: Path,
    *,
    checkpoint_override: Path | None,
    resolution: int,
    inference_floor: float,
) -> tuple[DetectorConfig, Path]:
    if resolution < 32 or resolution % 32:
        raise ValueError("resolution must be a positive multiple of 32")
    project_root = _find_project_root(config_path)
    pipeline_config = load_config(config_path)
    detector = pipeline_config.ball_detector
    if detector is None:
        raise ValueError("The config must contain a ball_detector section")
    checkpoint_value = checkpoint_override or (
        Path(detector.checkpoint_path) if detector.checkpoint_path is not None else None
    )
    if checkpoint_value is None:
        raise ValueError("A custom checkpoint is required in config or via --checkpoint")
    checkpoint = _resolve_project_path(checkpoint_value, project_root)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"RF-DETR checkpoint does not exist: {checkpoint}")
    thresholds = {class_id: inference_floor for class_id in detector.class_map}
    return (
        replace(
            detector,
            checkpoint_path=str(checkpoint),
            inference_resolution=resolution,
            threshold=inference_floor,
            class_thresholds=thresholds,
        ),
        project_root,
    )


def _summary(report: dict[str, Any]) -> dict[str, Any]:
    best = report["best"]
    return {
        "split": report["split"],
        "images": report["dataset"]["images"],
        "best_threshold": report["best_threshold"],
        "precision": best["precision"],
        "recall": best["recall"],
        "f1": best["f1"],
        "mean_center_error_pixels": best["center_error"]["mean_pixels"],
        "report": str(Path(report["prediction_file"]).parent / "report.json"),
        "predictions": report["prediction_file"],
    }


def main() -> int:
    args = _parser().parse_args()
    thresholds = tuple(args.thresholds)
    if not thresholds:
        raise ValueError("At least one confidence threshold is required")
    config_path = args.config.expanduser().resolve()
    detector_config, project_root = _evaluation_detector_config(
        config_path,
        checkpoint_override=args.checkpoint,
        resolution=args.resolution,
        inference_floor=min(thresholds),
    )
    dataset_dir = _resolve_project_path(args.dataset_dir, project_root)
    output_dir = _resolve_project_path(args.output_dir, project_root)
    report = evaluate_reviewed_ball_split(
        dataset_dir,
        output_dir,
        detector_config=detector_config,
        split=args.split,
        allow_test=args.allow_test,
        thresholds=thresholds,
        iou_threshold=args.iou_threshold,
        validation_report=(
            _resolve_project_path(args.validation_report, project_root)
            if args.validation_report is not None else None
        ),
    )
    print(json.dumps(_summary(report), indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, TypeError, ValueError) as exc:
        raise SystemExit(f"Evaluation blocked: {exc}") from None
