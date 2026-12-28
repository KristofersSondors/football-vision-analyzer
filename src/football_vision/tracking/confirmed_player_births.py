"""Offline confirmation of measured, previously unassigned strong birth observations."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from football_vision.tracking.tracklet_linking import _foot, _velocity


def confirm_player_births(forward, backward, *, minimum_confidence=0.55, maximum_backfill_frames=3):
    """Restore real boxes hidden by confirmation, not missing detector positions.

    Three consecutive strong forward anchors must agree on one reverse identity.
    A preceding unassigned measurement must agree with that reverse identity and
    short backward motion. Full-video reverse association uses future frames;
    the small local birth window is not a bounded-latency/live guarantee.
    """
    if (
        not 0.35 <= minimum_confidence <= 1
        or type(maximum_backfill_frames) is not int
        or maximum_backfill_frames < 1
    ):
        raise ValueError("Require a strong score floor and positive frame window")
    if len(forward) != len(backward) or len({r.detection_id for r in forward}) != len(forward):
        raise ValueError("Forward/reverse measurements must align uniquely")
    reverse, groups, occupied = {}, defaultdict(list), set()
    for a, b in zip(forward, backward, strict=True):
        if replace(b, track_id=a.track_id, raw_track_id=a.raw_track_id) != a:
            raise ValueError("Reverse pass changed a measured source field")
        reverse[a.detection_id] = b.track_id
        if a.label == "player" and a.track_id is not None:
            key = (a.frame_index, a.track_id)
            if key in occupied:
                raise ValueError("Duplicate forward identity in a frame")
            occupied.add(key)
            if a.field_filter_accepted and a.participant_status != "off_field":
                groups[a.track_id].append(a)
    births = defaultdict(list)
    for identity, rows in groups.items():
        anchors = sorted(rows, key=lambda row: row.frame_index)[:3]
        if len(anchors) != 3 or any(r.confidence < 0.35 for r in anchors):
            continue
        if [r.frame_index for r in anchors] != list(
            range(anchors[0].frame_index, anchors[0].frame_index + 3)
        ):
            continue
        reverse_ids = {reverse[r.detection_id] for r in anchors}
        if len(reverse_ids) != 1 or None in reverse_ids:
            continue
        births[next(iter(reverse_ids))].append((identity, anchors))
    replacements, audit = {}, []
    for row in forward:
        if (
            row.track_id is not None
            or row.label != "player"
            or row.confidence < minimum_confidence
            or not row.field_filter_accepted
            or row.participant_status == "off_field"
        ):
            continue
        candidates = []
        for identity, anchors in births.get(reverse[row.detection_id], []):
            first = anchors[0]
            if not 1 <= first.frame_index - row.frame_index <= maximum_backfill_frames:
                continue
            if (row.frame_index, identity) in occupied:
                continue
            dt = first.timestamp_seconds - row.timestamp_seconds
            if dt <= 0:
                raise ValueError("Birth source timestamps do not increase")
            expected = _foot(first) - _velocity(anchors) * dt
            error = np.linalg.norm(expected - _foot(row)) / min(row.bbox.height, first.bbox.height)
            ratio = max(
                row.bbox.height / first.bbox.height,
                first.bbox.height / row.bbox.height,
                row.bbox.width / first.bbox.width,
                first.bbox.width / row.bbox.width,
            )
            if error <= 0.5 and ratio <= 1.8:
                candidates.append(identity)
        if len(candidates) == 1:
            identity = candidates[0]
            occupied.add((row.frame_index, identity))
            replacements[row.detection_id] = replace(row, track_id=identity)
            audit.append(
                {
                    "source_id": row.detection_id,
                    "frame": row.frame_index,
                    "confirmed_identity": identity,
                    "reverse_identity": reverse[row.detection_id],
                }
            )
    output = [replacements.get(row.detection_id, row) for row in forward]
    for a, b in zip(forward, output, strict=True):
        if replace(b, track_id=a.track_id) != a:
            raise ValueError(
                "Birth confirmation changed source geometry, score or existing metadata"
            )
    return output, {
        "restored_actual_observations": len(replacements),
        "confirmations": audit,
        "limits": "Only previously unassigned strong measured boxes receive an ID. Existing IDs and every source field retained. Full reverse pass uses future observations; no new boxes, positions, scores, GT, roster cap or live claim.",
    }
