from __future__ import annotations

from dataclasses import replace

import numpy as np
import supervision as sv
from trackers import ByteTrackTracker
from trackers.utils.iou import IoU
from trackers.utils.state_representations import (
    XCYCSRStateEstimator,
    XCYCWHStateEstimator,
    XYXYStateEstimator,
)

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import Detection


class _ContinuationIoU(IoU):
    """Weak boxes may only match a recent confirmed track with strong geometry."""

    def __init__(self, owner):
        self.owner = owner

    def _compute(self, boxes_1, boxes_2):
        similarity = super()._compute(boxes_1, boxes_2)
        config = self.owner._config
        weak = [
            self.owner._source_confidences.get(tuple(box), 1.0) < config.high_confidence_threshold
            for box in boxes_2
        ]
        if not any(weak):
            return similarity
        for row, predicted in enumerate(boxes_1):
            matches = [
                t
                for t in self.owner._tracker.tracks
                if np.allclose(t.get_state_bbox(), predicted, atol=1e-5)
            ]
            eligible = (
                len(matches) == 1
                and matches[0].tracker_id >= 0
                and matches[0].time_since_update_seconds <= config.low_confidence_max_gap_seconds
            )
            if eligible and config.low_confidence_strong_anchor_seconds is not None:
                anchor = self.owner._last_strong_observation.get(matches[0].tracker_id)
                eligible = (
                    anchor is not None
                    and self.owner._current_timestamp - anchor
                    <= config.low_confidence_strong_anchor_seconds + 1e-9
                )
            for col, is_weak in enumerate(weak):
                if is_weak and (
                    not eligible or similarity[row, col] < config.minimum_low_confidence_iou
                ):
                    similarity[row, col] = 0
        return similarity


class ByteTrackAdapter:
    """Translate project detections to and from the standalone ByteTrack tracker."""

    def __init__(self, config: TrackingConfig, *, frame_rate: float) -> None:
        self._config = config
        self._frame_rate = frame_rate
        self._id_offset = 0
        self._maximum_track_id = -1
        self._source_confidences = {}
        self._last_strong_observation = {}
        self._current_timestamp = 0.0
        self._tracker = self._new_tracker()

    def _new_tracker(self) -> ByteTrackTracker:
        config = self._config
        tracker = ByteTrackTracker(
            lost_track_buffer=config.lost_track_buffer,
            frame_rate=self._frame_rate,
            track_activation_threshold=config.track_activation_threshold,
            high_conf_det_threshold=config.high_confidence_threshold,
            minimum_iou_threshold=config.minimum_iou_threshold,
            minimum_consecutive_frames=config.minimum_consecutive_frames,
            state_estimator_class={
                "xyxy": XYXYStateEstimator,
                "xcycwh": XCYCWHStateEstimator,
                "xcycsr": XCYCSRStateEstimator,
            }[config.state_representation],
        )
        if config.minimum_low_confidence_iou is not None:
            tracker.iou = _ContinuationIoU(self)
        return tracker

    def reset(self) -> None:
        """Forget pre-cut motion without recycling any already published identity."""
        self._id_offset = self._maximum_track_id + 1
        self._last_strong_observation.clear()
        self._tracker = self._new_tracker()

    @property
    def name(self) -> str:
        return "bytetrack-2.6.0"

    def update(self, detections: list[Detection], *, timestamp_seconds: float) -> list[Detection]:
        self._current_timestamp = timestamp_seconds
        # Rejected observations must not create tracks or steal an on-field identity.
        if not self._config.track_rejected_people:
            detections = [
                d
                for d in detections
                if d.field_filter_accepted and d.participant_status != "off_field"
            ]
        if detections:
            self._source_confidences = {
                tuple(
                    np.asarray([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2], dtype=np.float32)
                ): d.confidence
                for d in detections
            }
            tracker_input = sv.Detections(
                xyxy=np.asarray(
                    [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections],
                    dtype=np.float32,
                ),
                confidence=np.asarray([d.confidence for d in detections], dtype=np.float32),
                class_id=np.asarray(
                    [
                        d.source_class_id if d.source_class_id is not None else -1
                        for d in detections
                    ],
                    dtype=int,
                ),
                data={"source_index": np.arange(len(detections), dtype=int)},
            )
        else:
            self._source_confidences = {}
            tracker_input = sv.Detections.empty()

        tracked = self._tracker.update(tracker_input, timestamp=timestamp_seconds)
        if len(tracked) == 0:
            return []

        source_indices = tracked.data["source_index"]
        tracker_ids = tracked.tracker_id
        assert tracker_ids is not None
        result: list[Detection] = []
        for output_index, source_index in enumerate(source_indices):
            original = detections[int(source_index)]
            tracker_id = int(tracker_ids[output_index])
            if tracker_id >= 0:
                if original.confidence >= self._config.high_confidence_threshold:
                    self._last_strong_observation[tracker_id] = timestamp_seconds
                tracker_id += self._id_offset
                self._maximum_track_id = max(self._maximum_track_id, tracker_id)
            result.append(
                replace(
                    original,
                    track_id=tracker_id if tracker_id >= 0 else None,
                )
            )
        return result
