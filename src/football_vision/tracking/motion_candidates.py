"""Optional measured-only tracker controls; not a replacement for the selected backend."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import supervision as sv
from trackers import CBIoUTracker, OCSORTTracker
from trackers.utils.state_representations import XCYCWHStateEstimator, XYXYStateEstimator

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import Detection
from football_vision.tracking.association import recent_first_assignment, thresholded_assignment


class _ThresholdAwareCBIoU(CBIoUTracker):
    """Same C-BIoU lifecycle and costs, with invalid edges excluded before assignment."""

    def _get_associated_indices(self, similarity_matrix, min_similarity_thresh):
        return thresholded_assignment(similarity_matrix, min_similarity_thresh)


class _RecentFirstCBIoU(_ThresholdAwareCBIoU):
    """Same cost, but current tracks have first refusal before old lost tracks."""

    def _biou_matrix(self, tracklets, boxes, iou, tracklet_boxes_by_id):
        self._recent_rows = [bool(t.time_since_update <= 1) for t in tracklets]
        return super()._biou_matrix(tracklets, boxes, iou, tracklet_boxes_by_id)

    def _get_associated_indices(self, similarity_matrix, min_similarity_thresh):
        return recent_first_assignment(similarity_matrix, min_similarity_thresh, self._recent_rows)


class MotionCandidateTracker:
    """Pinned trackers 2.6.0 C-BIoU / OC-SORT with source-observation provenance.

    C-BIoU's unbuffered arm controls for its different lifecycle and score fusion.
    Neither backend receives ground truth, appearance embeddings or camera motion.
    """

    def __init__(
        self,
        config: TrackingConfig,
        *,
        frame_rate: float,
        method: str = "cbiou",
        buffer_first: float = 0.15,
        buffer_second: float = 0.30,
        gated_assignment: bool = False,
        recency_cascade: bool = False,
    ) -> None:
        if method not in {"cbiou", "ocsort"}:
            raise ValueError("Unknown motion candidate")
        if type(gated_assignment) is not bool or gated_assignment and method != "cbiou":
            raise ValueError("Threshold-aware association is a Boolean C-BIoU-only option")
        if type(recency_cascade) is not bool or recency_cascade and method != "cbiou":
            raise ValueError("Recency cascade is a Boolean C-BIoU-only option")
        if config.state_representation not in {"xyxy", "xcycwh"}:
            raise ValueError("Motion candidates support xyxy or xcycwh states")
        if any(not math.isfinite(v) or v < 0 for v in (buffer_first, buffer_second)):
            raise ValueError("Buffers must be finite and nonnegative")
        self._config, self._fps, self._method = config, frame_rate, method
        self._buffers = (buffer_first, buffer_second)
        self._gated_assignment = gated_assignment
        self._recency_cascade = recency_cascade
        self._offset, self._maximum_id = 0, -1
        self._last_timestamp: float | None = None
        self._tracker = self._new_tracker()

    def _new_tracker(self):
        c = self._config
        common = {
            "lost_track_buffer": c.lost_track_buffer,
            "frame_rate": self._fps,
            "minimum_consecutive_frames": c.minimum_consecutive_frames,
            "high_conf_det_threshold": c.high_confidence_threshold,
            "state_estimator_class": {
                "xyxy": XYXYStateEstimator,
                "xcycwh": XCYCWHStateEstimator,
            }[c.state_representation],
        }
        if self._method == "ocsort":
            return OCSORTTracker(
                **common,
                minimum_iou_threshold=c.minimum_iou_threshold,
                direction_consistency_weight=0.2,
                delta_t=3,
            )
        tracker_class = (
            _RecentFirstCBIoU
            if self._recency_cascade
            else _ThresholdAwareCBIoU
            if self._gated_assignment
            else CBIoUTracker
        )
        return tracker_class(
            **common,
            track_activation_threshold=c.track_activation_threshold,
            minimum_iou_threshold_first_assoc=c.minimum_iou_threshold,
            minimum_iou_threshold_second_assoc=0.5,
            minimum_iou_threshold_unconfirmed_assoc=c.minimum_iou_threshold,
            instant_first_frame_activation=False,
            buffer_ratio_first=self._buffers[0],
            buffer_ratio_second=self._buffers[1],
        )

    def reset(self) -> None:
        self._offset = self._maximum_id + 1
        self._last_timestamp = None
        self._tracker = self._new_tracker()

    def update(self, detections: list[Detection], *, timestamp_seconds: float) -> list[Detection]:
        if (
            not math.isfinite(timestamp_seconds)
            or timestamp_seconds < 0
            or self._last_timestamp is not None
            and timestamp_seconds <= self._last_timestamp
        ):
            raise ValueError("Timestamps must be finite, nonnegative and strictly increasing")
        if any(abs(d.timestamp_seconds - timestamp_seconds) > 1e-6 for d in detections):
            raise ValueError("Observation timestamp differs from current frame")
        if len({d.frame_index for d in detections}) > 1:
            raise ValueError("Pass one frame per update")
        if len({d.detection_id for d in detections}) != len(detections):
            raise ValueError("Duplicate source observation")
        self._last_timestamp = timestamp_seconds
        sources = [
            d
            for d in detections
            if d.label == "player"
            and d.field_filter_accepted
            and d.participant_status != "off_field"
        ]
        data = sv.Detections.empty()
        if sources:
            data = sv.Detections(
                xyxy=np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in sources],
                    dtype=np.float32,
                ),
                confidence=np.asarray([d.confidence for d in sources], dtype=np.float32),
                class_id=np.ones(len(sources), dtype=int),
                data={"source_index": np.arange(len(sources), dtype=int)},
            )
        result = self._tracker.update(data, timestamp=timestamp_seconds)
        if not len(result):
            return []
        indices = result.data["source_index"]
        if len(set(indices)) != len(indices):
            raise ValueError("Tracker duplicated a source observation")
        output, ids = [], set()
        for index, identity in zip(indices, result.tracker_id, strict=True):
            if int(index) != index or not 0 <= int(index) < len(sources):
                raise ValueError("Tracker returned a forecast or invalid source index")
            identity = int(identity)
            if identity >= 0:
                identity += self._offset
                if identity in ids:
                    raise ValueError("Duplicate identity in a frame")
                ids.add(identity)
                self._maximum_id = max(self._maximum_id, identity)
            output.append(
                replace(sources[int(index)], track_id=identity if identity >= 0 else None)
            )
        return output
