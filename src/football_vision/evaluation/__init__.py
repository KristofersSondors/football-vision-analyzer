"""Reproducible model-evaluation helpers."""

from football_vision.evaluation.ball import (
    DEFAULT_CONFIDENCE_THRESHOLDS,
    evaluate_ball_predictions,
    evaluate_reviewed_ball_split,
    resolve_evaluation_split,
)

__all__ = [
    "DEFAULT_CONFIDENCE_THRESHOLDS",
    "evaluate_ball_predictions",
    "evaluate_reviewed_ball_split",
    "resolve_evaluation_split",
]
