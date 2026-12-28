"""Optional tiny/partial query support without weakening clean reference banks."""

import numpy as np

from football_vision.tracking.boxmot_memory import clean_person_flags
from football_vision.tracking.bytetrack_contrastive import ContrastiveByteTrack, _ContrastiveIoU
from football_vision.tracking.spatial_visibility import clear_crop_bands


class _QualityQueryIoU(_ContrastiveIoU):
    def _compute(self, boxes_1, boxes_2):
        owner = self.owner
        original = owner._current
        owner._current = {**original, **owner._quality_queries}
        try:
            return super()._compute(boxes_1, boxes_2)
        finally:
            owner._current = original


class QualityQueryByteTrack(ContrastiveByteTrack):
    """Only queries broaden to 20px / moderate overlap; references stay clean.

    Still an optional weak-edge constraint, not a learned visibility estimator.
    No new detections, lifecycle change, future frames or labelled runtime IDs.
    """

    def __init__(self, *args, **kwargs):
        self._quality_queries = {}
        self.quality_query_rows = 0
        super().__init__(*args, **kwargs)

    def _new_tracker(self):
        tracker = super()._new_tracker()
        tracker.iou = _QualityQueryIoU(self)
        return tracker

    def reset(self):
        super().reset()
        self._quality_queries.clear()

    def update(self, detections, *, timestamp_seconds, embeddings):
        values = np.asarray(embeddings, dtype=float)
        if values.ndim != 2 or len(values) != len(detections) or not np.isfinite(values).all():
            raise ValueError("Require finite row-aligned quality-query descriptors")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if len(values) and (norms < 1e-12).any():
            raise ValueError("Zero quality-query descriptor")
        values = values / np.maximum(norms, 1e-12)
        boxes = np.asarray(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections], float
        ).reshape(-1, 4)
        bands = clear_crop_bands(boxes, image_size=self.image_size)
        flags = clean_person_flags(detections, minimum_height=20, maximum_ioa=0.50)
        current = {}
        for d, value, flag, clear in zip(detections, values, flags, bands, strict=True):
            if (
                not flag
                or clear.sum() < 2
                or d.bbox.width < 6
                or d.role in {"referee", "staff"}
                or d.team_conflict
                or not d.field_filter_accepted
                or d.participant_status == "off_field"
            ):
                continue
            key = tuple(np.asarray([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2], np.float32))
            current[key] = value if key not in current else None
        self._quality_queries = current
        self.quality_query_rows += sum(value is not None for value in current.values())
        return super().update(
            detections, timestamp_seconds=timestamp_seconds, embeddings=embeddings
        )
