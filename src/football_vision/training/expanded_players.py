"""Publisher-box geometry for native detector crops and predicted-crop identity labels."""

from math import isfinite

import numpy as np


def project_player_boxes(rows, bounds, *, minimum_visible_fraction=0.25):
    """Clip every target box into a real crop; visibility means rectangle intersection only."""
    left, top, right, bottom = bounds
    if right <= left or bottom <= top or not 0 < minimum_visible_fraction <= 1:
        raise ValueError("Invalid crop bounds or geometric intersection fraction")
    result = []
    for row in rows:
        identity = int(row[1])
        x, y, width, height = map(float, row[2:6])
        if not all(isfinite(v) for v in (x, y, width, height)) or width <= 0 or height <= 0:
            raise ValueError("Publisher boxes must be finite and positive")
        x1, y1, x2, y2 = max(x, left), max(y, top), min(x + width, right), min(y + height, bottom)
        area = max(0, x2 - x1) * max(0, y2 - y1)
        if x2 - x1 >= 4 and y2 - y1 >= 8 and area >= minimum_visible_fraction * width * height:
            result.append((identity, [x1 - left, y1 - top, x2 - x1, y2 - y1]))
    return result


def bbox_iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Box coordinates must be finite")
    size_a = np.maximum(0, a[:, 2:] - a[:, :2])
    size_b = np.maximum(0, b[:, 2:] - b[:, :2])
    intersection = np.maximum(
        0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    ).prod(axis=2)
    union = size_a.prod(axis=1)[:, None] + size_b.prod(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def unambiguous_identity_matches(predicted_xyxy, truth_rows, *, minimum_iou=0.5, margin=0.15):
    """Training-only mutual-best publisher identities for actual detector-produced boxes."""
    if not 0 < minimum_iou <= 1 or not 0 <= margin < 1:
        raise ValueError("Invalid association thresholds")
    truth_rows = np.asarray(truth_rows)
    predicted = np.asarray(predicted_xyxy).reshape(-1, 4)
    if not len(truth_rows) or not len(predicted):
        return []
    truth = truth_rows[:, 2:6].copy()
    truth[:, 2:] += truth[:, :2]
    iou = bbox_iou_matrix(predicted, truth)
    matches = []
    for index, similarities in enumerate(iou):
        target = int(np.argmax(similarities))
        competitors = np.delete(similarities, target)
        next_best = float(competitors.max()) if len(competitors) else 0.0
        if (
            similarities[target] >= minimum_iou
            and similarities[target] - next_best >= margin
            and int(np.argmax(iou[:, target])) == index
        ):
            matches.append((index, int(truth_rows[target, 1]), float(similarities[target])))
    return matches


def native_crop_bounds(rows, *, width, height, frame_index, seed, crops=3):
    """Training-only GT-targeted tiny/overlap/uniform context. Never inference ROI logic."""
    if crops != 3 or width < 1280 or height < 768 or not len(rows):
        raise ValueError("Require three native crops and valid publisher rows")
    rng = np.random.default_rng(seed + frame_index * 1009)
    boxes = np.asarray(rows)[:, 2:6].astype(float)
    xyxy = boxes.copy()
    xyxy[:, 2:] += xyxy[:, :2]
    overlap = bbox_iou_matrix(xyxy, xyxy)
    np.fill_diagonal(overlap, 0)
    tiny = np.flatnonzero(boxes[:, 3] < 40)
    crowded = np.flatnonzero(overlap.max(axis=1) >= 0.1)
    chosen = []
    for cohort in (tiny, crowded, np.arange(len(rows))):
        options = cohort if len(cohort) else np.arange(len(rows))
        index = int(rng.choice(options))
        x, y, w, h = boxes[index]
        left = int(np.clip(x + w / 2 - 640 + rng.uniform(-180, 180), 0, width - 1280))
        top = int(np.clip(y + h / 2 - 384 + rng.uniform(-120, 120), 0, height - 768))
        for offset in (0, 32, -32, 64, -64):
            candidate_left = int(np.clip(left + offset, 0, width - 1280))
            candidate_top = int(np.clip(top + offset, 0, height - 768))
            if (
                candidate_left,
                candidate_top,
                candidate_left + 1280,
                candidate_top + 768,
            ) not in chosen:
                left, top = candidate_left, candidate_top
                break
        chosen.append((left, top, left + 1280, top + 768))
    # A small deterministic context share is not asserted to be a fully audited hard negative.
    if frame_index % 100 == 0:
        left = int(rng.integers(width - 1280 + 1))
        top = int(rng.integers(height - 768 + 1))
        chosen[-1] = (left, top, left + 1280, top + 768)
    return list(dict.fromkeys(chosen))
