"""Offline, two-sided admission of real weak boxes without disturbing strong IDs."""

from collections import defaultdict
from dataclasses import replace
from itertools import pairwise
from math import isfinite

import numpy as np

from football_vision.evaluation.player_identity import box_iou_matrix


def recover_observed_player_bridges(
    strong_records,
    weak_records,
    *,
    maximum_gap_seconds=1.0,
    minimum_weak_confidence=0.15,
    minimum_iou=0.5,
    ambiguity_margin=0.1,
    minimum_run=3,
):
    """Admit measured boxes only inside short gaps of a strong observed identity.

    Linear interpolation is an internal gate, never an output observation.
    Strong boxes and IDs remain exactly unchanged. Recovery requires both
    endpoints, unique geometry in both directions and a contiguous weak run.
    No truth, image labels, pitch/player count or hypothetical hidden box enters
    the output. This offline fixed-camera experiment is not live tracking.
    """
    if not isfinite(maximum_gap_seconds) or maximum_gap_seconds <= 0:
        raise ValueError("Maximum gap must be finite and positive")
    if not 0 <= minimum_weak_confidence < 0.35 or not 0 < minimum_iou <= 1:
        raise ValueError("Invalid weak confidence or overlap threshold")
    if not 0 < ambiguity_margin <= 1 or type(minimum_run) is not int or minimum_run < 2:
        raise ValueError("Require an ambiguity margin and at least two consecutive observations")
    all_rows = [*strong_records, *weak_records]
    if len({r.detection_id for r in all_rows}) != len(all_rows):
        raise ValueError("Source observations must have unique IDs")
    grouped, strong_frames, weak_frames = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in strong_records:
        if (
            row.label == "player"
            and row.field_filter_accepted
            and row.participant_status != "off_field"
        ):
            strong_frames[row.frame_index].append(row)
            if row.track_id is not None:
                if row.confidence < 0.35:
                    raise ValueError("Strong path cannot be seeded by weak evidence")
                grouped[row.track_id].append(row)
    for row in weak_records:
        if row.track_id is not None or not row.confidence < 0.35:
            raise ValueError("Weak input cannot contain assigned IDs or strong scores")
        if (
            row.label == "player"
            and row.confidence >= minimum_weak_confidence
            and row.field_filter_accepted
            and row.participant_status != "off_field"
        ):
            weak_frames[row.frame_index].append(row)
    bridges, predicted = [], defaultdict(list)
    for identity, rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda row: row.frame_index)
        if len({r.frame_index for r in rows}) != len(rows):
            raise ValueError("A source identity occurs twice in a frame")
        for a, b in pairwise(rows):
            dt = b.timestamp_seconds - a.timestamp_seconds
            if dt <= 0:
                raise ValueError("Source timestamps must increase")
            if not (1 < b.frame_index - a.frame_index and dt <= maximum_gap_seconds):
                continue
            box_a = np.array([a.bbox.x1, a.bbox.y1, a.bbox.x2, a.bbox.y2])
            box_b = np.array([b.bbox.x1, b.bbox.y1, b.bbox.x2, b.bbox.y2])
            height = min(a.bbox.height, b.bbox.height)
            displacement = np.linalg.norm((box_b[:2] + box_b[2:] - box_a[:2] - box_a[2:]) / 2)
            size_ratio = max(
                a.bbox.height / b.bbox.height,
                b.bbox.height / a.bbox.height,
                a.bbox.width / b.bbox.width,
                b.bbox.width / a.bbox.width,
            )
            if displacement / height > 0.5 + 2 * dt or size_ratio > 1.8:
                continue
            index = len(bridges)
            bridges.append({"identity": identity, "before": a.frame_index, "after": b.frame_index})
            for frame in range(a.frame_index + 1, b.frame_index):
                weight = (frame - a.frame_index) / (b.frame_index - a.frame_index)
                predicted[frame].append((index, box_a * (1 - weight) + box_b * weight))
    provisional = defaultdict(list)
    for frame, endpoints in sorted(predicted.items()):
        candidates = weak_frames[frame]
        if not candidates:
            continue
        boxes = np.array([[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2] for r in candidates])
        overlaps = box_iou_matrix(np.array([box for _, box in endpoints]), boxes)
        high = strong_frames[frame]
        if high:
            other = box_iou_matrix(
                boxes, np.array([[r.bbox.x1, r.bbox.y1, r.bbox.x2, r.bbox.y2] for r in high])
            )
            overlaps[:, other.max(axis=1) >= 0.4] = 0
        for i, (bridge, _) in enumerate(endpoints):
            order = np.argsort(-overlaps[i])
            j = int(order[0])
            score = overlaps[i, j]
            reverse = np.sort(overlaps[:, j])[::-1]
            if score < minimum_iou or np.argmax(overlaps[:, j]) != i:
                continue
            if len(order) > 1 and score - overlaps[i, order[1]] < ambiguity_margin:
                continue
            if len(reverse) > 1 and score - reverse[1] < ambiguity_margin:
                continue
            provisional[bridge].append(candidates[j])
    additions, audit = [], []
    for index, rows in provisional.items():
        runs, current = [], []
        for row in rows:
            if current and row.frame_index != current[-1].frame_index + 1:
                runs.append(current)
                current = []
            current.append(row)
        if current:
            runs.append(current)
        accepted = [row for run in runs if len(run) >= minimum_run for row in run]
        for row in accepted:
            additions.append(replace(row, track_id=bridges[index]["identity"]))
        if accepted:
            audit.append({**bridges[index], "source_ids": [r.detection_id for r in accepted]})
    occupied = set()
    output = sorted([*strong_records, *additions], key=lambda r: (r.frame_index, r.detection_id))
    for row in output:
        if row.track_id is not None:
            key = (row.frame_index, row.track_id)
            if key in occupied:
                raise ValueError("Bridge assigned simultaneous observations to one ID")
            occupied.add(key)
    return output, {
        "added_actual_weak_observations": len(additions),
        "eligible_endpoint_gaps": len(bridges),
        "accepted_bridges": audit,
        "strong_records_unchanged": True,
        "limits": "Offline measured-only two-sided recovery. Interpolated gates are not exported. No original strong identity changed; no claim of new-player identification.",
    }
