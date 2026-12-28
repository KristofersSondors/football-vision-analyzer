"""Experimental offline ball recovery; not enabled in the production pipeline.

An unchanged primary stream is supplemented only by actual zoom observations,
confirmed at another scale and either another checkpoint or an adjacent frame.
Inputs use COCO xywh coordinates and original model confidence scores. No box
or confidence is interpolated. Call separately for each video/shot.
"""

from __future__ import annotations

from copy import deepcopy
from math import hypot
from typing import Any

Prediction = dict[str, Any]


def box_iou(a: list[float], b: list[float]) -> float:
    area = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    )
    union = a[2] * a[3] + b[2] * b[3] - area
    return area / union if union > 0 else 0.0


def confirmed_ball_recovery(
    primary: dict[int, list[Prediction]],
    zoom: dict[int, list[Prediction]],
    full: dict[int, list[Prediction]],
    independent: dict[int, list[Prediction]],
    allowed_zoom: dict[int, set[tuple[float, ...]]],
    *,
    frame_indices: list[int],
    cut_frames: set[int] | None = None,
) -> list[Prediction]:
    """Frozen v1: primary .5; zoom .6; support .05/IoU .25; neighbor 2 widths.

    ``allowed_zoom`` is an image-derived pitch gate for recovery ONLY. A missing
    gate entry fails closed. Neighbors must be one actual source frame apart;
    sparse sampling and camera cuts cannot provide motion evidence. At most one
    supplemental observation is selected per empty primary frame. The primary
    stream may contain multiple observations and is preserved without filtering.
    """
    if len(set(frame_indices)) != len(frame_indices) or frame_indices != sorted(frame_indices):
        raise ValueError("Source frame indices must be unique and sorted")
    cuts = cut_frames or set()
    available_frames = set(frame_indices)
    proposals: dict[int, Prediction] = {}
    for frame in frame_indices:
        choices = sorted(
            (
                p
                for p in zoom.get(frame, [])
                if p["score"] >= 0.6 and tuple(p["bbox"]) in allowed_zoom.get(frame, set())
            ),
            key=lambda p: -p["score"],
        )
        if not choices:
            continue
        candidate = deepcopy(choices[0])
        supports = [
            p
            for p in full.get(frame, [])
            if p["score"] >= 0.05 and box_iou(candidate["bbox"], p["bbox"]) >= 0.25
        ]
        if not supports:
            continue
        support = max(supports, key=lambda p: box_iou(candidate["bbox"], p["bbox"]))
        candidate["bbox"] = [(a + b) / 2 for a, b in zip(candidate["bbox"], support["bbox"])]
        candidate["recovery"] = {
            "policy": "confirmed-offline-v1",
            "original_zoom_bbox": deepcopy(choices[0]["bbox"]),
            "full_confirmation_score": support["score"],
        }
        proposals[frame] = candidate

    result = []
    for frame in frame_indices:
        first = [p for p in primary.get(frame, []) if p["score"] >= 0.5]
        if first:
            result.extend(deepcopy(first))
            continue
        candidate = proposals.get(frame)
        if candidate is None:
            continue
        witnesses = [
            p
            for p in independent.get(frame, [])
            if p["score"] >= 0.05 and box_iou(candidate["bbox"], p["bbox"]) >= 0.25
        ]
        neighbors = []
        for other in (frame - 1, frame + 1):
            if other not in available_frames:
                continue
            if max(frame, other) in cuts:
                continue
            # The development screen used the primary observations, where present,
            # as context; otherwise use a gated, scale-confirmed proposal.
            anchors = [p for p in primary.get(other, []) if p["score"] >= 0.5]
            if not anchors and other in proposals:
                anchors = [proposals[other]]
            a = candidate["bbox"]
            for anchor in anchors:
                b = anchor["bbox"]
                if hypot(
                    a[0] + a[2] / 2 - b[0] - b[2] / 2, a[1] + a[3] / 2 - b[1] - b[3] / 2
                ) <= 2 * max(a[2:]):
                    neighbors.append(other)
                    break
        if witnesses or neighbors:
            candidate["recovery"]["independent_checkpoint_confirmed"] = bool(witnesses)
            candidate["recovery"]["neighbor_frames"] = neighbors
            result.append(candidate)
    return result
