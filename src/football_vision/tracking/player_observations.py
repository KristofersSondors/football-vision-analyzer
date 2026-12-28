"""Conservative, opt-in player boundary continuity and overlap preservation.

No confidence/box fabrication, off-pitch births, or ground-truth-dependent logic.
This is not an implementation of OA-SORT: it tests one narrow occlusion mechanism.
"""

from __future__ import annotations

import math
from dataclasses import replace

import cv2
import numpy as np

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.postprocess import _intersection_over_union
from football_vision.tracking.bytetrack import ByteTrackAdapter


class _RecentPlayers:
    def __init__(self) -> None:
        self.history: dict[int, list[Detection]] = {}
        self.counts: dict[int, int] = {}
        self.inside: dict[int, float] = {}
        self._timestamp: float | None = None

    def clear(self) -> None:
        self.history.clear()
        self.counts.clear()
        self.inside.clear()
        self._timestamp = None

    def observe(self, rows: list[Detection], timestamp: float) -> None:
        _validate_frame(rows, timestamp, self._timestamp)
        identities = [d.track_id for d in rows if d.label == "player" and d.track_id is not None]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate player identity within a frame")
        self._timestamp = timestamp
        for identity in list(self.history):
            if timestamp - self.history[identity][-1].timestamp_seconds > 1.0:
                self.history.pop(identity)
                self.counts.pop(identity)
                self.inside.pop(identity, None)
        for d in rows:
            if d.label != "player" or d.track_id is None:
                continue
            identity = d.track_id
            self.history[identity] = (self.history.get(identity, []) + [d])[-2:]
            self.counts[identity] = self.counts.get(identity, 0) + 1
            if d.field_filter_accepted and d.participant_status == "on_field":
                self.inside[identity] = timestamp

    def predicted(self, timestamp: float, *, maximum_gap: float = 0.12) -> dict[int, BoundingBox]:
        result = {}
        for identity, history in self.history.items():
            last = history[-1]
            gap = timestamp - last.timestamp_seconds
            if self.counts[identity] < 4 or not 0 < gap <= maximum_gap + 1e-9:
                continue
            dx, dy = 0.0, 0.0
            if len(history) == 2:
                first = history[0]
                dt = last.timestamp_seconds - first.timestamp_seconds
                if dt > 0:
                    dx = (
                        (last.bbox.x1 + last.bbox.x2 - first.bbox.x1 - first.bbox.x2) / 2 * gap / dt
                    )
                    dy = (last.bbox.y2 - first.bbox.y2) * gap / dt
                    # Do not amplify a noisy partial-body box into an extreme prediction.
                    limit = last.bbox.height * 0.5
                    dx, dy = np.clip([dx, dy], -limit, limit)
            b = last.bbox
            result[identity] = BoundingBox(b.x1 + dx, b.y1 + dy, b.x2 + dx, b.y2 + dy)
        return result


def _validate_frame(rows: list[Detection], timestamp: float, previous: float | None) -> None:
    if (
        not math.isfinite(timestamp)
        or timestamp < 0
        or previous is not None
        and timestamp <= previous
    ):
        raise ValueError("Timestamps must be finite, nonnegative and strictly increasing")
    if len({d.detection_id for d in rows}) != len(rows):
        raise ValueError("Duplicate source observation")
    if len({d.frame_index for d in rows}) > 1:
        raise ValueError("Pass one frame per update")
    if any(abs(d.timestamp_seconds - timestamp) > 1e-6 for d in rows):
        raise ValueError("Source timestamp differs from current frame")


def _support(d: Detection, predictions: dict[int, BoundingBox]) -> int | None:
    scores = sorted(
        [
            (_intersection_over_union(d.bbox, box), identity)
            for identity, box in predictions.items()
        ],
        reverse=True,
    )
    if not scores or scores[0][0] < 0.3:
        return None
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.15:
        return None
    return scores[0][1]


class OcclusionAwarePlayerNMS:
    """Keep overlapping people only when distinct mature tracks support both boxes.

    Ordinary duplicate suppression still applies to new people and same-track
    tiled boxes. Above 0.75 IoU it always suppresses. No scores are boosted.
    """

    def __init__(self, *, iou_threshold: float = 0.4) -> None:
        if not math.isfinite(iou_threshold) or not 0 <= iou_threshold < 0.75:
            raise ValueError("NMS threshold must be finite and below 0.75")
        self.threshold = iou_threshold
        self._recent = _RecentPlayers()
        self.rescued = 0

    def reset(self) -> None:
        self._recent.clear()

    def observe(self, rows: list[Detection], *, timestamp_seconds: float) -> None:
        self._recent.observe(rows, timestamp_seconds)

    def filter(self, detections: list[Detection], *, timestamp_seconds: float) -> list[Detection]:
        predictions = self._recent.predicted(timestamp_seconds)
        support = {d.detection_id: _support(d, predictions) for d in detections}
        kept = []
        for d in sorted(detections, key=lambda x: (-x.confidence, x.detection_id)):
            suppressed = False
            rescued = False
            for other in kept:
                overlap = _intersection_over_union(d.bbox, other.bbox)
                if d.label != other.label or overlap <= self.threshold:
                    continue
                distinct = (
                    d.label == "player"
                    and overlap <= 0.75
                    and support[d.detection_id] is not None
                    and support[other.detection_id] is not None
                    and support[d.detection_id] != support[other.detection_id]
                )
                if not distinct:
                    suppressed = True
                    break
                rescued = True
            if not suppressed:
                kept.append(d)
                self.rescued += int(rescued)
        return sorted(kept, key=lambda d: d.detection_id)


class BoundaryContinuationTracker:
    """Continue a confirmed participant briefly outside the polygon, never start there.

    Off-pitch observations remain off-pitch and excluded from displayed/evaluated
    on-field counts. The low-confidence association input cannot spawn a new ID;
    the original detector score is restored in output. A strong on-field anchor
    expires after 0.6 seconds and cannot be refreshed by repeated sideline boxes.
    """

    def __init__(
        self,
        config: TrackingConfig,
        *,
        frame_rate: float,
        polygon: list[list[float]],
        width: int,
        height: int,
    ) -> None:
        if config.high_confidence_threshold <= 0.11 or config.track_activation_threshold <= 0.11:
            raise ValueError("Boundary recovery needs an unambiguous low-confidence band")
        self._weak_score = (
            min(config.high_confidence_threshold, config.track_activation_threshold) - 0.01
        )
        guarded = replace(
            config,
            track_rejected_people=True,
            minimum_low_confidence_iou=0.3,
            low_confidence_max_gap_seconds=0.12,
            low_confidence_strong_anchor_seconds=0.6,
        )
        self._tracker = ByteTrackAdapter(guarded, frame_rate=frame_rate)
        self._recent = _RecentPlayers()
        self._polygon = np.asarray([[x * width, y * height] for x, y in polygon], np.float32)
        if len(self._polygon) < 3:
            raise ValueError("Boundary recovery requires a fixed calibrated polygon")
        self.continuations = 0
        self._timestamp: float | None = None

    def reset(self) -> None:
        self._tracker.reset()
        self._recent.clear()
        self._timestamp = None

    def update(self, detections: list[Detection], *, timestamp_seconds: float) -> list[Detection]:
        _validate_frame(detections, timestamp_seconds, self._timestamp)
        self._timestamp = timestamp_seconds
        predictions = self._recent.predicted(timestamp_seconds)
        sources = {d.detection_id: d for d in detections if d.label == "player"}
        if len(sources) != sum(d.label == "player" for d in detections):
            raise ValueError("Duplicate source observation")
        accepted = [
            d
            for d in sources.values()
            if d.field_filter_accepted and d.participant_status != "off_field"
        ]
        occupied = {_support(d, predictions) for d in accepted}
        candidates: dict[int, list[Detection]] = {}
        for d in sources.values():
            if d in accepted:
                continue
            identity = _support(d, predictions)
            if identity is None or identity in occupied:
                continue
            anchor = self._recent.inside.get(identity)
            if anchor is None or timestamp_seconds - anchor > 0.6 + 1e-9:
                continue
            distance = cv2.pointPolygonTest(
                self._polygon,
                ((d.bbox.x1 + d.bbox.x2) / 2, d.bbox.y2),
                True,
            )
            if distance < -min(d.bbox.height, 60.0):
                continue
            candidates.setdefault(identity, []).append(d)
        weak = []
        for proposals in candidates.values():
            # A fork could be a coach or a tile duplicate: abstain, rather than guess.
            if len(proposals) == 1:
                weak.append(replace(proposals[0], confidence=self._weak_score))
        tracked = self._tracker.update(accepted + weak, timestamp_seconds=timestamp_seconds)
        output = [replace(sources[d.detection_id], track_id=d.track_id) for d in tracked]
        self.continuations += sum(
            d.track_id is not None and not d.field_filter_accepted for d in output
        )
        self._recent.observe(output, timestamp_seconds)
        return output
