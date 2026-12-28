"""Training-only hard case mining and reproducible mixed-cohort epoch draws."""

from collections import Counter

import numpy as np

from football_vision.training.expanded_players import bbox_iou_matrix


def difficult_context_cases(truth_xywh, predictions):
    """Return GT indices for tiny/overlap misses and unmatched prediction indices.

    Overlap means box geometry, not a fabricated visible/hidden label. Predictions
    contain xyxy plus their original score. Caller must exclude validation data.
    """
    boxes = np.asarray(truth_xywh, float).reshape(-1, 4)
    detections = np.asarray(predictions, float).reshape(-1, 5)
    if not np.isfinite(boxes).all() or not np.isfinite(detections).all():
        raise ValueError("Mining requires finite measurements")
    truth = boxes.copy()
    truth[:, 2:] += truth[:, :2]
    overlap = bbox_iou_matrix(truth, truth)
    np.fill_diagonal(overlap, 0)
    iou = bbox_iou_matrix(truth, detections[:, :4])
    support = (
        np.max(np.where(iou >= 0.5, detections[None, :, 4], 0), axis=1)
        if len(detections)
        else np.zeros(len(boxes))
    )
    result = {"tiny": [], "overlap": [], "negative": []}
    for index, box in enumerate(boxes):
        if box[3] < 40 and support[index] < 0.65:
            result["tiny"].append((index, float(1 - support[index] + max(0, 40 - box[3]) / 40)))
        maximum = overlap[index].max() if len(boxes) else 0
        if maximum >= 0.1 and support[index] < 0.65:
            result["overlap"].append((index, float(1 - support[index] + maximum)))
    for index, detection in enumerate(detections):
        maximum = iou[:, index].max() if len(boxes) else 0
        if detection[4] >= 0.35 and maximum < 0.1 and detection[3] - detection[1] >= 12:
            result["negative"].append((index, float(detection[4])))
    return result


def focused_bounds(box_xyxy, *, width, height, cohort, serial):
    if cohort not in {"tiny", "overlap", "negative"}:
        raise ValueError("Unknown training cohort")
    sizes = {
        "tiny": (1280, 768) if serial % 2 else (896, 640),
        "overlap": (768, 512),
        "negative": (896, 640),
    }
    crop_width, crop_height = sizes[cohort]
    crop_width, crop_height = min(crop_width, width), min(crop_height, height)
    x1, y1, x2, y2 = box_xyxy
    left = round(np.clip((x1 + x2) / 2 - crop_width / 2, 0, width - crop_width))
    top = round(np.clip((y1 + y2) / 2 - crop_height / 2, 0, height - crop_height))
    return [left, top, left + crop_width, top + crop_height]


def balanced_epoch_indices(cohorts, *, seed, epoch, quota=None):
    """Exact per-epoch quotas; rare hard examples repeat, replay remains present."""
    quota = quota or {"replay": 720, "tiny": 450, "overlap": 450, "negative": 180}
    if set(cohorts) != set(quota) or any(not rows for rows in cohorts.values()):
        raise ValueError("Every declared training cohort must have source examples")
    if any(type(n) is not int or n <= 0 for n in quota.values()):
        raise ValueError("Cohort quotas must be positive integers")
    flattened = [index for rows in cohorts.values() for index in rows]
    if len(flattened) != len(set(flattened)):
        raise ValueError("Dataset positions must belong to only one cohort")
    rng = np.random.default_rng(seed + epoch * 1009)
    selected = []
    for name, count in quota.items():
        pool = cohorts[name]
        selected.extend(int(i) for i in rng.choice(pool, count, replace=len(pool) < count))
    rng.shuffle(selected)
    if len(selected) != sum(quota.values()):
        raise ValueError("Mixed epoch has incorrect length")
    membership = {index: name for name, pool in cohorts.items() for index in pool}
    return selected, dict(Counter(membership[index] for index in selected))
