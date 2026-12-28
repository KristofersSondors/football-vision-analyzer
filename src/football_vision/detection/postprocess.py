from __future__ import annotations

from dataclasses import replace

from football_vision.common.schemas import BoundingBox, Detection


def _intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = width * height
    if intersection == 0.0:
        return 0.0
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union > 0.0 else 0.0


def class_aware_nms(detections: list[Detection], *, iou_threshold: float) -> list[Detection]:
    """Suppress duplicate boxes without allowing one class to suppress another."""

    kept: list[Detection] = []
    for candidate in sorted(detections, key=lambda item: item.confidence, reverse=True):
        duplicate = any(
            candidate.label == accepted.label
            and _intersection_over_union(candidate.bbox, accepted.bbox) > iou_threshold
            for accepted in kept
        )
        if not duplicate:
            kept.append(candidate)
    return sorted(kept, key=lambda item: item.detection_id)


def fuse_overlapping_detections(
    detections: list[Detection], *, iou_threshold: float
) -> list[Detection]:
    """Confidence-weighted geometry for one-frame, overlapping detector views.

    Confidence is retained from the strongest observation, never boosted because
    correlated tile views agree. Classes and non-overlapping people stay separate.
    """
    if not 0 <= iou_threshold <= 1:
        raise ValueError("Fusion IoU threshold must be in [0, 1]")
    if len({d.frame_index for d in detections}) > 1:
        raise ValueError("Fuse one video frame at a time")
    pending = sorted(detections, key=lambda d: d.confidence, reverse=True)
    result = []
    while pending:
        anchor, *remaining = pending
        cluster = [anchor]
        pending = []
        for d in remaining:
            if (
                d.label == anchor.label
                and _intersection_over_union(d.bbox, anchor.bbox) > iou_threshold
            ):
                cluster.append(d)
            else:
                pending.append(d)
        total = sum(max(d.confidence, 1e-6) for d in cluster)
        coordinates = [
            sum(getattr(d.bbox, key) * max(d.confidence, 1e-6) for d in cluster) / total
            for key in ("x1", "y1", "x2", "y2")
        ]
        result.append(replace(anchor, bbox=BoundingBox(*coordinates)))
    return sorted(result, key=lambda d: d.detection_id)
