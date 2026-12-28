"""Conservative offline association of actual, verified body-ball observations."""

from collections import defaultdict
from dataclasses import replace
from math import hypot


def _center(detection):
    box = detection.bbox
    return (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2


def confirm_partial_body_observations(observed, candidates, *, on_field_ids, foot_ids, cut_frames=()):
    """Require actual same-track anchors on both sides, never inferred positions.

    This offline-only pass cannot create a new identity, cross a camera cut,
    confirm a foot-zone candidate or fill a completely hidden frame. All input
    candidates must already have passed the trained partial-evidence cascade.
    A large, weak foot-zone trajectory outlier can be suppressed ONLY inside a
    window supported by a confirmed actual body-ball observation. Raw records
    remain available to the caller for audit/reversal.
    """
    balls = [d for d in observed if d.label == "ball" and d.track_id is not None]
    anchors = sorted((d for d in balls if d.confidence >= .74 and d.detection_id in on_field_ids
                      and d.detection_id not in foot_ids and d.role != "spare_ball"),
                     key=lambda d: (d.timestamp_seconds, d.detection_id))
    occupied = {d.frame_index for d in balls}
    grouped = defaultdict(list)
    for candidate in candidates:
        grouped[candidate.frame_index].append(candidate)
    additions, suppressed, evidence = [], set(), []
    for frame, group in sorted(grouped.items()):
        if len(group) != 1 or frame in occupied:
            continue
        candidate = group[0]
        if (candidate.label != "ball" or candidate.role == "spare_ball" or candidate.confidence < .6
                or candidate.detection_id not in on_field_ids or candidate.detection_id in foot_ids
                or "-partial-contact-" not in candidate.detection_id):
            continue
        before = [d for d in anchors if d.timestamp_seconds < candidate.timestamp_seconds]
        after = [d for d in anchors if d.timestamp_seconds > candidate.timestamp_seconds]
        if not before or not after:
            continue
        left, right = before[-1], after[0]
        if (sum(d.timestamp_seconds == left.timestamp_seconds for d in before) != 1
                or sum(d.timestamp_seconds == right.timestamp_seconds for d in after) != 1
                or left.track_id != right.track_id
                or any(left.frame_index < cut <= right.frame_index for cut in cut_frames)):
            continue
        span = right.timestamp_seconds - left.timestamp_seconds
        if not 0 < span <= .6:
            continue
        diameters = [max(d.bbox.width, d.bbox.height) for d in (left, right)]
        if max(diameters) > 2 * min(diameters):
            continue
        diameter = sum(diameters) / 2
        expected_area = (left.bbox.width * left.bbox.height * right.bbox.width * right.bbox.height) ** .5
        area = candidate.bbox.width * candidate.bbox.height
        if not .2 * expected_area <= area <= 2 * expected_area:
            continue
        lx, ly = _center(left)
        rx, ry = _center(right)
        def residual(d, left_time=left.timestamp_seconds, span=span, lx=lx, ly=ly, rx=rx, ry=ry):
            fraction = (d.timestamp_seconds - left_time) / span
            x, y = _center(d)
            return hypot(x - (lx + fraction * (rx - lx)), y - (ly + fraction * (ry - ly)))
        if residual(candidate) > diameter:
            continue
        additions.append(replace(candidate, track_id=left.track_id, field_filter_accepted=True,
                                 participant_status="on_field"))
        removed = []
        for observation in balls:
            if (observation.track_id == left.track_id and left.frame_index < observation.frame_index < right.frame_index
                    and observation.detection_id in foot_ids
                    and observation.confidence < min(left.confidence, right.confidence)
                    and observation.bbox.width * observation.bbox.height > 2 * expected_area
                    and residual(observation) > 3 * diameter):
                suppressed.add(observation.detection_id)
                removed.append(observation.detection_id)
        evidence.append({"candidate_id": candidate.detection_id, "left_anchor_id": left.detection_id,
            "right_anchor_id": right.detection_id, "span_seconds": span,
            "path_residual_pixels": residual(candidate), "support_tolerance_pixels": diameter,
            "suppressed_large_foot_outliers": removed, "position_interpolated": False,
            "confidence_changed": False, "uses_future_observations": True})
    result = [d for d in observed if d.detection_id not in suppressed] + additions
    return sorted(result, key=lambda d: (d.frame_index, d.detection_id)), {
        "added_observed_positions": len(additions), "suppressed_foot_outliers": len(suppressed),
        "evidence": evidence, "offline_only": True, "new_identity_started": False,
        "hidden_positions_invented": False}
