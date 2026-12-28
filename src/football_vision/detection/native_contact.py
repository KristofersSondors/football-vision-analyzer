"""Strict native-window evidence for an existing short-lived ball track."""

from collections import defaultdict
from math import hypot

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.confirmed_recovery import box_iou


def filter_native_view(proposals, witness, *, last_box, old_scores, partial_scores):
    """Two checkpoints and two classifiers; preserve detector scores and boxes.

    Scores are uncalibrated evidence. The caller supplies actual crop detections
    mapped to native coordinates, never labels or a ground-truth search location.
    """
    last_area = last_box[2] * last_box[3]
    result = []
    for row, old, partial in zip(proposals, old_scores, partial_scores, strict=True):
        area = row["bbox"][2] * row["bbox"][3]
        if not .2 <= area / last_area <= 2.:
            continue
        agrees = any(q["score"] >= .5 and q.get("role") != "spare_ball"
                     and box_iou(row["bbox"], q["bbox"]) >= .25 for q in witness)
        if agrees and old >= .5 and partial >= .5 and row.get("role") != "spare_ball":
            result.append(dict(row, crop_verifier_ball_score=min(old, partial),
                old_verifier_score=old, partial_verifier_score=partial,
                contact_checkpoint_confirmed=True))
    return result


def confirm_native_track_candidates(baseline, candidates, *, cut_frames=()):
    """Associate actual observations only between nearby existing anchors.

    Positively on-field status, high-confidence same-track anchors <=.2 seconds
    away on both sides, size/path agreement and an actual adjacent observation
    are required. Foot-zone confidence remains >=.74. No baseline output is
    removed and no new identity or interpolated position is created.
    """
    anchors = [d for d in baseline if d.track_id is not None and d.confidence >= .74 and d.role != "spare_ball"]
    occupied = {d.frame_index for d in baseline}
    groups = defaultdict(list)
    for item in candidates:
        groups[item["frame_index"]].append(item)
    eligible = {frame: rows[0] for frame, rows in groups.items() if len(rows) == 1
        and rows[0]["on_field"] and rows[0]["score"] >= (.74 if rows[0]["foot_zone"] else .6)}
    additions, evidence = [], []
    for frame, row in sorted(eligible.items()):
        if frame in occupied:
            continue
        timestamp = row["timestamp_seconds"]
        before = [d for d in anchors if 0 < timestamp - d.timestamp_seconds <= .2 + 1e-9]
        after = [d for d in anchors if 0 < d.timestamp_seconds - timestamp <= .2 + 1e-9]
        if not before or not after:
            continue
        left, right = max(before, key=lambda d: d.timestamp_seconds), min(after, key=lambda d: d.timestamp_seconds)
        if left.track_id != right.track_id or any(left.frame_index < c <= right.frame_index for c in cut_frames):
            continue
        span = right.timestamp_seconds - left.timestamp_seconds
        fraction = (timestamp - left.timestamp_seconds) / span
        center = lambda d: ((d.bbox.x1 + d.bbox.x2) / 2, (d.bbox.y1 + d.bbox.y2) / 2)
        lx, ly = center(left)
        rx, ry = center(right)
        x, y, w, h = row["bbox"]
        diameter = (max(left.bbox.width, left.bbox.height) + max(right.bbox.width, right.bbox.height)) / 2
        expected_area = (left.bbox.width * left.bbox.height * right.bbox.width * right.bbox.height) ** .5
        if not .2 <= w * h / expected_area <= 2.:
            continue
        residual = hypot(x + w / 2 - (lx + fraction * (rx - lx)), y + h / 2 - (ly + fraction * (ry - ly)))
        if residual > max(4., .6 * diameter):
            continue
        neighbors = [d for d in anchors if abs(d.frame_index - frame) == 1]
        neighbor_boxes = [[d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height] for d in neighbors]
        neighbor_boxes += [eligible[f]["bbox"] for f in (frame - 1, frame + 1) if f in eligible]
        if not any(hypot(x + w / 2 - (b[0] + b[2] / 2), y + h / 2 - (b[1] + b[3] / 2))
                   <= 1.5 * max(w, h, b[2], b[3]) for b in neighbor_boxes):
            continue
        detection = Detection(f"native-contact-f{frame:08d}", frame, timestamp, "ball", row["score"],
            BoundingBox(x, y, x + w, y + h), role="ball", source_class_id=0,
            track_id=left.track_id, participant_status="on_field", field_filter_accepted=True)
        additions.append(detection)
        evidence.append({"candidate_id": detection.detection_id, "left_anchor_id": left.detection_id,
            "right_anchor_id": right.detection_id, "path_residual_pixels": residual,
            "foot_zone": row["foot_zone"], "position_interpolated": False, "confidence_changed": False,
            "candidate": row})
    return additions, evidence
