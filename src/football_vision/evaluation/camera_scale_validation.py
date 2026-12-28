"""Two-view-set validation gates for a camera-scale detector trial."""

import numpy as np

from football_vision.evaluation.player_detection_diagnostics import (
    maximum_cardinality_matches,
    player_detection_counts,
)
from football_vision.training.expanded_players import bbox_iou_matrix


def camera_scale_counts(truth, measured, *, threshold, width, height, resolution=896):
    counts = player_detection_counts(
        truth, measured, threshold=threshold, width=width, height=height
    )
    truth = np.asarray(truth, float).reshape(-1, 4)
    measured = np.asarray(measured, float).reshape(-1, 5)
    selected = measured[measured[:, 4] >= threshold]
    matched, _ = maximum_cardinality_matches(bbox_iou_matrix(truth, selected[:, :4]))
    small = (truth[:, 3] - truth[:, 1]) * resolution / height < 32
    counts["input_tiny_total"] = int(small.sum())
    counts["input_tiny_matched"] = int(small[matched].sum())
    return counts


def camera_validation_guards(candidate, baseline):
    ordinary, aligned = candidate["valid"], candidate["aligned_valid"]
    old, old_aligned = baseline["valid"], baseline["aligned_valid"]
    return {
        "ordinary_coverage_at_least_99pct": ordinary["TP"] >= 0.99 * old["TP"],
        "ordinary_precision_within_half_point": ordinary["precision"] >= old["precision"] - 0.005,
        "aligned_precision_within_half_point": aligned["precision"]
        >= old_aligned["precision"] - 0.005,
        "aligned_misses_at_least_10pct_lower": aligned["FN"] <= 0.9 * old_aligned["FN"],
        "aligned_tiny_nondecreasing": aligned["tiny_matched"] >= old_aligned["tiny_matched"],
        "aligned_overlap_nondecreasing": aligned["overlap_matched"]
        >= old_aligned["overlap_matched"],
        "aligned_input_tiny_nondecreasing": aligned["input_tiny_matched"]
        >= old_aligned["input_tiny_matched"],
    }
