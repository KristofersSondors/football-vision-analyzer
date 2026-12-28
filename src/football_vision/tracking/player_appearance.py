"""Camera-stabilized ByteTrack with conservative torso-appearance association.

Appearance is a colour descriptor, not biometric/person re-identification. The
adapter returns only detector observations, never predicted boxes as detections.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np
from trackers.utils.iou import IoU

from football_vision.common.schemas import BoundingBox, Detection

from .bytetrack import ByteTrackAdapter


def shirt_descriptor(frame: np.ndarray, detection: Detection) -> np.ndarray | None:
    height, width = frame.shape[:2]
    b = detection.bbox
    x1, x2 = max(0, round(b.x1 + 0.22 * b.width)), min(width, round(b.x2 - 0.22 * b.width))
    y1, y2 = max(0, round(b.y1 + 0.15 * b.height)), min(height, round(b.y1 + 0.52 * b.height))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    turf = (hsv[..., 0] >= 35) & (hsv[..., 0] <= 80) & (hsv[..., 1] >= 60)
    valid = (hsv[..., 2] >= 45) & ~turf
    if np.count_nonzero(valid) < 12 or np.mean(valid) < 0.2:
        return None
    # Hue is unstable for near-white pixels; brightness changes with shadows.
    # Keep shirt colour rather than splitting an identity on illumination alone.
    hsv[..., 0][hsv[..., 1] < 55] = 0
    hsv[..., 2] = 128
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], valid.astype(np.uint8), [12, 4, 4], [0, 180, 0, 256, 0, 256]
    ).ravel()
    return hist / hist.sum()


def appearance_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(1 - np.sqrt(a * b).sum(), 0, 1))


class _AppearanceIoU(IoU):
    def __init__(self, owner):
        self.owner = owner

    def _compute(self, boxes_1, boxes_2):
        similarity = super()._compute(boxes_1, boxes_2)
        tracker = self.owner._tracker
        for row, predicted in enumerate(boxes_1):
            matches = [
                t for t in tracker.tracks if np.allclose(t.get_state_bbox(), predicted, atol=1e-4)
            ]
            # Coincident predicted tracks are ambiguous; do not invent a row identity.
            if len(matches) != 1:
                continue
            old = self.owner._appearance.get(matches[0].tracker_id)
            if old is None:
                continue
            for col, box in enumerate(boxes_2):
                current = self.owner._current.get(tuple(box))
                if current is None:
                    continue
                distance = appearance_distance(old, current)
                similarity[row, col] *= max(0, 1 - 0.75 * distance)
                if distance > 0.72:
                    similarity[row, col] = 0
        return similarity


class AppearanceByteTrackAdapter(ByteTrackAdapter):
    """Opt-in player backend: image motion + clean-crop appearance history."""

    def __init__(self, config, *, frame_rate):
        self._appearance = {}
        self._current = {}
        self._previous = None
        self._features = None
        self._to_reference = np.eye(3)
        self.motion_updates = 0
        self.motion_resets = 0
        super().__init__(config, frame_rate=frame_rate)

    def _new_tracker(self):
        tracker = super()._new_tracker()
        tracker.iou = _AppearanceIoU(self)
        return tracker

    @property
    def name(self):
        return "bytetrack-camera-shirt-v1"

    def reset(self):
        super().reset()
        self._appearance.clear()
        self._current.clear()
        self._previous = None
        self._features = None
        self._to_reference = np.eye(3)

    def _motion(self, frame, detections):
        scale_factor = min(1.0, 960 / frame.shape[1])
        if scale_factor < 1:
            frame = cv2.resize(
                frame, None, fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_AREA
            )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._previous is not None and self._previous.shape != gray.shape:
            self.reset()
            self.motion_resets += 1
        if self._previous is not None:
            motion = None
            if self._features is not None and len(self._features) >= 25:
                shift, response = cv2.phaseCorrelate(
                    self._previous.astype(np.float32), gray.astype(np.float32)
                )
                initial = None
                flags = 0
                if (
                    response > 0.15
                    and abs(shift[0]) < gray.shape[1] * 0.25
                    and abs(shift[1]) < gray.shape[0] * 0.25
                ):
                    initial = self._features + np.asarray(shift, np.float32)
                    flags = cv2.OPTFLOW_USE_INITIAL_FLOW
                moved, status, _ = cv2.calcOpticalFlowPyrLK(
                    self._previous,
                    gray,
                    self._features,
                    initial,
                    winSize=(31, 31),
                    maxLevel=3,
                    flags=flags,
                )
                if moved is not None and status is not None:
                    backward, back_status, _ = cv2.calcOpticalFlowPyrLK(
                        gray, self._previous, moved, None, winSize=(31, 31), maxLevel=3
                    )
                    good = (status.ravel() == 1) & (back_status.ravel() == 1)
                    good &= np.linalg.norm(backward - self._features, axis=2).ravel() < 2
                    if good.sum() >= 25:
                        affine, inliers = cv2.estimateAffinePartial2D(
                            self._features[good],
                            moved[good],
                            method=cv2.RANSAC,
                            ransacReprojThreshold=2,
                        )
                        if affine is not None and inliers.mean() >= 0.65:
                            scale = np.linalg.norm(affine[:, 0])
                            if 0.85 <= scale <= 1.18:
                                motion = np.vstack([affine, [0, 0, 1]])
            if motion is None:
                # Never associate old-reference tracks with unstabilized new boxes.
                self.reset()
                self.motion_resets += 1
            else:
                native = np.diag([1 / scale_factor, 1 / scale_factor, 1])
                motion = native @ motion @ np.linalg.inv(native)
                self._to_reference = self._to_reference @ np.linalg.inv(motion)
                self.motion_updates += 1
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([25, 40, 35]), np.array([95, 255, 255]))
        for d in detections:
            b = d.bbox
            cv2.rectangle(
                mask,
                (max(0, int(b.x1 * scale_factor) - 8), max(0, int(b.y1 * scale_factor) - 8)),
                (int(b.x2 * scale_factor) + 8, int(b.y2 * scale_factor) + 8),
                0,
                -1,
            )
        self._features = cv2.goodFeaturesToTrack(gray, 400, 0.01, 10, mask=mask)
        self._previous = gray

    def update(self, detections, *, timestamp_seconds, frame):
        self._motion(frame, detections)
        originals = {d.detection_id: d for d in detections}
        descriptors = {d.detection_id: shirt_descriptor(frame, d) for d in detections}
        clean = {}
        for d in detections:
            # Do not contaminate history with another player's overlapping torso.
            b = d.bbox
            area = b.width * b.height
            overlap = max(
                (
                    max(0, min(b.x2, o.bbox.x2) - max(b.x1, o.bbox.x1))
                    * max(0, min(b.y2, o.bbox.y2) - max(b.y1, o.bbox.y1))
                    / area
                    for o in detections
                    if o.detection_id != d.detection_id
                ),
                default=0,
            )
            clean[d.detection_id] = overlap < 0.25
        stabilized = []
        self._current = {}
        for d in detections:
            b = d.bbox
            corners = np.asarray(
                [[[b.x1, b.y1], [b.x2, b.y1], [b.x2, b.y2], [b.x1, b.y2]]], dtype=np.float32
            )
            warped = cv2.perspectiveTransform(corners, self._to_reference)[0]
            box = BoundingBox(*map(float, [*warped.min(axis=0), *warped.max(axis=0)]))
            stabilized.append(replace(d, bbox=box))
            if descriptors[d.detection_id] is not None and clean[d.detection_id]:
                key = tuple(np.asarray([box.x1, box.y1, box.x2, box.y2], dtype=np.float32))
                self._current[key] = descriptors[d.detection_id]
        tracked = super().update(stabilized, timestamp_seconds=timestamp_seconds)
        result = []
        active_ids = {t.tracker_id for t in self._tracker.tracks}
        self._appearance = {k: v for k, v in self._appearance.items() if k in active_ids}
        for item in tracked:
            original = originals[item.detection_id]
            descriptor = descriptors[item.detection_id]
            if item.track_id is not None and descriptor is not None and clean[item.detection_id]:
                raw_id = item.track_id - self._id_offset
                old = self._appearance.get(raw_id)
                self._appearance[raw_id] = (
                    descriptor if old is None else 0.9 * old + 0.1 * descriptor
                )
            result.append(replace(original, track_id=item.track_id))
        return result
