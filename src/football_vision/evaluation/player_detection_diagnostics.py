"""Validation-only player detection diagnostics, without tracker identities."""

from collections import Counter

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.training.expanded_players import bbox_iou_matrix


def maximum_cardinality_matches(iou, *, minimum_iou=0.5):
    """Prefer the number of valid pairs over any possible sum-of-IoU gain."""
    iou = np.asarray(iou, dtype=float)
    if iou.ndim != 2 or not np.isfinite(iou).all() or not 0 < minimum_iou <= 1:
        raise ValueError("Expected a finite IoU matrix and a valid matching threshold")
    if np.any(iou < 0) or np.any(iou > 1):
        raise ValueError("IoU values must be between zero and one")
    reward = max(1000, min(iou.shape, default=0) + 1)
    a, b = linear_sum_assignment(np.where(iou >= minimum_iou, reward + iou, 0), maximize=True)
    keep = iou[a, b] >= minimum_iou
    return a[keep], b[keep]


def player_detection_counts(truth_xyxy, predicted_xyxy_score, *, threshold, width, height):
    truth = np.asarray(truth_xyxy, dtype=float).reshape(-1, 4)
    predictions = np.asarray(predicted_xyxy_score, dtype=float).reshape(-1, 5)
    if not np.isfinite(truth).all() or not np.isfinite(predictions).all():
        raise ValueError("Detection measurements must be finite")
    if not 0 <= threshold <= 1 or width <= 0 or height <= 0:
        raise ValueError("Invalid confidence or image dimensions")
    if any(np.any(boxes[:, 2:4] <= boxes[:, :2]) for boxes in [truth, predictions]):
        raise ValueError("Detection and truth boxes must have positive area")
    if np.any(predictions[:, 4] < 0) or np.any(predictions[:, 4] > 1):
        raise ValueError("Confidence values must be probabilities")
    selected = predictions[predictions[:, 4] >= threshold]
    a, _ = maximum_cardinality_matches(bbox_iou_matrix(truth, selected[:, :4]))
    counts = Counter(TP=len(a), FP=len(selected) - len(a), FN=len(truth) - len(a))
    overlap = bbox_iou_matrix(truth, truth)
    np.fill_diagonal(overlap, 0)
    tiny = truth[:, 3] - truth[:, 1] < 40
    crowded = overlap.max(axis=1) >= 0.1 if len(truth) else np.zeros(0, bool)
    boundary = (
        (truth[:, 0] <= 0) | (truth[:, 1] <= 0) | (truth[:, 2] >= width) | (truth[:, 3] >= height)
    )
    for name, mask in [
        ("tiny", tiny),
        ("overlap", crowded),
        ("boundary", boundary),
        ("tiny_overlap", tiny & crowded),
    ]:
        counts[name + "_total"] = int(mask.sum())
        counts[name + "_matched"] = int(mask[a].sum())
    return counts


def complete_detection_counts(counts):
    values = dict(counts)
    values["precision"] = values["TP"] / max(1, values["TP"] + values["FP"])
    values["recall"] = values["TP"] / max(1, values["TP"] + values["FN"])
    for cohort in ["tiny", "overlap", "boundary", "tiny_overlap"]:
        values[cohort + "_recall"] = values[cohort + "_matched"] / max(1, values[cohort + "_total"])
    return values


def select_validation_candidate(rows, baseline, *, minimum_gain=0.02, precision_slack=0.005):
    """Validation screen only; lower-confidence diagnostics cannot relax ID births."""
    total = baseline["TP"] + baseline["FN"]
    required_tp = baseline["TP"] + int(np.ceil(minimum_gain * total))
    eligible = [
        row
        for row in rows
        if row["threshold"] >= 0.35
        and row["nms_iou"] in {0.4, 0.6}
        and row["counts"]["precision"] >= baseline["precision"] - precision_slack
        and row["counts"]["TP"] >= required_tp
        and all(
            row["counts"][name + "_matched"] >= baseline[name + "_matched"]
            for name in ["tiny", "overlap"]
        )
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row["counts"]["TP"],
            row["counts"]["precision"],
            -row["resolution"],
            -row["epoch"],
            -row["nms_iou"],
            row["threshold"],
        ),
    )
