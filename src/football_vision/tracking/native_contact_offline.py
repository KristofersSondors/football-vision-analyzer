"""Conservative offline association of actual bidirectional native observations.

No search, image labels, confidence promotion, synthetic position or new identity
is introduced here. This opt-in research stage preserves the complete baseline.
"""

from collections import defaultdict
from math import hypot, isfinite

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.confirmed_recovery import box_iou


def _valid(row):
    b = row["bbox"]
    if (len(b) != 4 or not all(isfinite(v) for v in b) or min(b[2:]) <= 0
            or not isfinite(row["score"]) or not 0 <= row["score"] <= 1
            or not isfinite(row["timestamp_seconds"]) or row["timestamp_seconds"] < 0
            or type(row["frame_index"]) is not int or row["frame_index"] < 0):
        raise ValueError("Invalid actual native observation")
    return row.get("role") != "spare_ball"


def merge_directional_candidates(candidates):
    """Retain an actual highest-scored box, never average two observed boxes.

    If both search directions find distinct objects in a frame, abstain from
    that frame rather than selecting whichever happens to be closest.
    """
    groups = defaultdict(list)
    for row in candidates:
        if _valid(row):
            groups[row["frame_index"]].append(row)
    merged = []
    for _, group in sorted(groups.items()):
        if any(box_iou(a["bbox"], b["bbox"]) < .25 for a in group for b in group):
            continue
        selected = max(group, key=lambda p: p["score"])
        directions = sorted({direction for row in group for direction in row["directions"]})
        merged.append(dict(selected, directions=directions, directional_observations=[
            {"bbox": row["bbox"], "score": row["score"], "directions": row["directions"]} for row in group]))
    return merged


def _center(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def confirm_bidirectional_native_candidates(baseline, candidates, *, cut_frames=()):
    """Preserve existing observations; add only tightly corroborated gap boxes.

    Each search is bounded to .2s from observed anchors. Association can bridge
    <=.6s only with actual high-confidence same-track anchors <=.4s on EACH side,
    and at least one side <=.2s. Longer spans require eligible observations from
    both search directions in the gap. Candidate confidence at feet stays .74.
    Adjacency support must itself pass path/size/field/identity checks first.
    """
    anchors = [d for d in baseline if d.label == "ball" and d.track_id is not None
        and d.confidence >= .74 and d.role != "spare_ball" and d.field_filter_accepted]
    occupied = {d.frame_index for d in baseline if d.label == "ball" and d.track_id is not None}
    groups = defaultdict(list)
    for row in candidates:
        if _valid(row):
            groups[row["frame_index"]].append(row)
    eligible = {f: rows[0] for f, rows in groups.items() if len(rows) == 1 and f not in occupied
        and rows[0]["on_field"] and rows[0]["score"] >= (.74 if rows[0]["foot_zone"] else .6)
        and set(rows[0]["directions"]) <= {"forward", "reverse"} and rows[0]["directions"]}
    supported = {}
    for frame, row in sorted(eligible.items()):
        timestamp = row["timestamp_seconds"]
        before = [d for d in anchors if 0 < timestamp - d.timestamp_seconds <= .4 + 1e-9]
        after = [d for d in anchors if 0 < d.timestamp_seconds - timestamp <= .4 + 1e-9]
        if not before or not after:
            continue
        left, right = max(before, key=lambda d: d.timestamp_seconds), min(after, key=lambda d: d.timestamp_seconds)
        span = right.timestamp_seconds - left.timestamp_seconds
        if (left.track_id != right.track_id or span > .6 + 1e-9
                or min(timestamp - left.timestamp_seconds, right.timestamp_seconds - timestamp) > .2 + 1e-9
                or any(left.frame_index < cut <= right.frame_index for cut in cut_frames)):
            continue
        lx, ly = _center([left.bbox.x1, left.bbox.y1, left.bbox.width, left.bbox.height])
        rx, ry = _center([right.bbox.x1, right.bbox.y1, right.bbox.width, right.bbox.height])
        x, y, w, h = row["bbox"]
        diameter = (max(left.bbox.width, left.bbox.height) + max(right.bbox.width, right.bbox.height)) / 2
        expected_area = (left.bbox.width * left.bbox.height * right.bbox.width * right.bbox.height) ** .5
        if not .2 <= w * h / expected_area <= 2.:
            continue
        fraction = (timestamp - left.timestamp_seconds) / span
        residual = hypot(x + w / 2 - (lx + fraction * (rx - lx)), y + h / 2 - (ly + fraction * (ry - ly)))
        if residual <= max(4., .6 * diameter):
            supported[frame] = (row, left, right, residual)
    # First qualify adjacency. An otherwise isolated reverse observation must
    # not unlock a longer forward gap merely by being in the same interval.
    adjacent = {}
    for frame, item in sorted(supported.items()):
        row, left, right, residual = item
        x, y, w, h = row["bbox"]
        neighbor_boxes = [[d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height] for d in anchors
            if abs(d.frame_index - frame) == 1 and d.track_id == left.track_id]
        neighbor_boxes += [supported[f][0]["bbox"] for f in (frame - 1, frame + 1) if f in supported
            and supported[f][1].track_id == left.track_id]
        if any(hypot(x + w / 2 - _center(b)[0], y + h / 2 - _center(b)[1])
                <= 1.5 * max(w, h, b[2], b[3]) for b in neighbor_boxes):
            adjacent[frame] = item
    additions, evidence = [], []
    for frame, (row, left, right, residual) in sorted(adjacent.items()):
        span = right.timestamp_seconds - left.timestamp_seconds
        if span > .4 + 1e-9:
            directions = {direction for other, a, b, _ in adjacent.values()
                if a.detection_id == left.detection_id and b.detection_id == right.detection_id
                for direction in other["directions"]}
            if directions != {"forward", "reverse"}:
                continue
        x, y, w, h = row["bbox"]
        detection = Detection(f"native-bidirectional-f{frame:08d}", frame, row["timestamp_seconds"], "ball", row["score"],
            BoundingBox(x, y, x + w, y + h), role="ball", source_class_id=0, track_id=left.track_id,
            participant_status="on_field", field_filter_accepted=True)
        additions.append(detection)
        evidence.append({"candidate_id": detection.detection_id, "left_anchor_id": left.detection_id,
            "right_anchor_id": right.detection_id, "span_seconds": span, "path_residual_pixels": residual,
            "foot_zone": row["foot_zone"], "position_interpolated": False, "confidence_changed": False,
            "candidate": row})
    return additions, evidence
