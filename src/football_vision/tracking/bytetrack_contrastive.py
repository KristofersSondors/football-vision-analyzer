"""Research-only appearance constraints on weak ByteTrack geometry edges.

Strong geometry and all lifecycle settings remain unchanged. The evidence comes
only from recent clean predicted observations, never labels or future frames.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from trackers.utils.iou import IoU

from football_vision.tracking.bytetrack import ByteTrackAdapter
from football_vision.tracking.lookahead_verified import clean_view_flags


@dataclass(frozen=True)
class ContrastiveGateConfig:
    mode: str = "rank"
    strong_iou: float = 0.50
    minimum_similarity: float = 0.50
    minimum_margin: float = 0.08
    rank_weight: float = 0.50
    veto_similarity: float = 0.65
    veto_maximum_own_similarity: float = 0.40
    veto_margin: float = 0.15
    minimum_support: int = 3
    spacing_frames: int = 3
    capacity: int = 8
    history_seconds: float = 2.0

    def __post_init__(self):
        if self.mode not in {"off", "veto", "rank"}:
            raise ValueError("Unknown contrastive geometry gate")
        for value in [
            self.strong_iou,
            self.minimum_similarity,
            self.minimum_margin,
            self.rank_weight,
            self.veto_similarity,
            self.veto_maximum_own_similarity,
            self.veto_margin,
        ]:
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Contrastive thresholds must be finite in [0,1]")
        if (
            any(
                type(v) is not int or v < 1
                for v in [self.minimum_support, self.spacing_frames, self.capacity]
            )
            or self.minimum_support > self.capacity
        ):
            raise ValueError("Invalid contrastive bank support/spacing/capacity")
        if not isfinite(self.history_seconds) or self.history_seconds <= 0:
            raise ValueError("Appearance history must be finite and positive")


def constrain_weak_geometry(similarity, appearance, *, minimum_iou, config):
    """Only reduce already feasible weak edges with clear competing evidence.

    NaN appearance means unavailable evidence, not a negative identity match.
    Strong, infeasible, single-candidate and ambiguous appearances are unchanged.
    """
    original = np.asarray(similarity)
    scores = np.asarray(appearance)
    if original.shape != scores.shape or original.ndim != 2:
        raise ValueError("Appearance/geometry matrices must align")
    result = original.copy()
    if config.mode == "off":
        return result
    for col in range(original.shape[1]):
        eligible = np.flatnonzero(
            (original[:, col] >= minimum_iou)
            & (original[:, col] < config.strong_iou)
            & np.isfinite(scores[:, col])
        )
        if len(eligible) < 2:
            continue
        ordered = sorted(eligible, key=lambda r: (-scores[r, col], int(r)))
        best, runner = ordered[:2]
        best_score, margin = scores[best, col], scores[best, col] - scores[runner, col]
        if best_score < config.minimum_similarity or margin < config.minimum_margin:
            continue
        for row in ordered[1:]:
            difference = best_score - scores[row, col]
            if config.mode == "veto":
                if (
                    best_score >= config.veto_similarity
                    and scores[row, col] <= config.veto_maximum_own_similarity
                    and difference >= config.veto_margin
                ):
                    result[row, col] = 0
            else:
                penalty = min(1.0, difference / 0.20)
                result[row, col] *= 1 - config.rank_weight * penalty
    return result


class _ContrastiveIoU(IoU):
    def __init__(self, owner):
        self.owner = owner

    def _compute(self, boxes_1, boxes_2):
        original = super()._compute(boxes_1, boxes_2)
        owner = self.owner
        if owner.gate.mode == "off" or not original.size:
            return original
        scores = np.full(original.shape, np.nan)
        for row, predicted in enumerate(boxes_1):
            matches = [
                t
                for t in owner._tracker.tracks
                if np.allclose(t.get_state_bbox(), predicted, atol=1e-5)
            ]
            if len(matches) != 1 or matches[0].tracker_id < 0:
                continue
            identity = matches[0].tracker_id + owner._id_offset
            bank = owner._bank.get(identity, ())
            if len(bank) < owner.gate.minimum_support:
                continue
            gallery = np.asarray([v for _, v in bank])
            for col, box in enumerate(boxes_2):
                feature = owner._current.get(tuple(box))
                if feature is None:
                    continue
                similarity = np.sort(gallery @ feature)
                scores[row, col] = similarity[-min(3, len(gallery)) :].mean()
        result = constrain_weak_geometry(
            original, scores, minimum_iou=owner._config.minimum_iou_threshold, config=owner.gate
        )
        owner.modified_edges += int(np.count_nonzero(result < original - 1e-12))
        owner.visual_matrix_calls += 1
        if (result > original + 1e-12).any():
            raise ValueError("Appearance revived/boosted a geometry edge")
        return result


class ContrastiveByteTrack(ByteTrackAdapter):
    def __init__(self, config, *, frame_rate, image_size, gate=None):
        self.gate = gate or ContrastiveGateConfig()
        if config.minimum_low_confidence_iou is not None:
            raise ValueError("Research gate does not replace the optional weak-box safeguard")
        if len(image_size) != 2 or any(type(v) is not int or v < 1 for v in image_size):
            raise ValueError("Provide original image width and height")
        self.image_size = image_size
        self._bank, self._current = {}, {}
        self.modified_edges, self.visual_matrix_calls, self.clean_updates = 0, 0, 0
        self._last_timestamp = None
        super().__init__(config, frame_rate=frame_rate)

    def _new_tracker(self):
        tracker = super()._new_tracker()
        tracker.iou = _ContrastiveIoU(self)
        return tracker

    def reset(self):
        super().reset()
        self._bank.clear()
        self._current.clear()
        self._last_timestamp = None

    def update(self, detections, *, timestamp_seconds, embeddings):
        if (
            not isfinite(timestamp_seconds)
            or timestamp_seconds < 0
            or self._last_timestamp is not None
            and timestamp_seconds <= self._last_timestamp
        ):
            raise ValueError("Require increasing finite source timestamps")
        if len({d.frame_index for d in detections}) > 1 or any(
            abs(d.timestamp_seconds - timestamp_seconds) > 1e-6 for d in detections
        ):
            raise ValueError("Observations must align with current source time")
        if len({d.detection_id for d in detections}) != len(detections):
            raise ValueError("Duplicate source observation")
        values = np.asarray(embeddings, dtype=float)
        if values.ndim != 2 or len(values) != len(detections) or not np.isfinite(values).all():
            raise ValueError("Require one finite descriptor per source row")
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        if len(values) and ((norms < 1e-12).any() or values.shape[1] == 0):
            raise ValueError("Zero source descriptor")
        values = values / np.maximum(norms, 1e-12)
        self._last_timestamp = timestamp_seconds
        minimum = timestamp_seconds - self.gate.history_seconds
        self._bank = {
            i: [(t, v) for t, v in bank if t >= minimum]
            for i, bank in self._bank.items()
            if any(t >= minimum for t, _ in bank)
        }
        flags = clean_view_flags(detections)
        clean, keys = {}, {}
        width, height = self.image_size
        for d, flag, vector in zip(detections, flags, values, strict=True):
            if (
                flag
                and d.bbox.x1 >= 0
                and d.bbox.y1 >= 0
                and d.bbox.x2 <= width
                and d.bbox.y2 <= height
            ):
                clean[d.detection_id] = vector
                key = tuple(np.asarray([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2], np.float32))
                keys[key] = vector if key not in keys else None
        self._current = keys
        output = super().update(detections, timestamp_seconds=timestamp_seconds)
        for d in output:
            if d.track_id is None or d.detection_id not in clean:
                continue
            bank = self._bank.setdefault(d.track_id, [])
            if (
                not bank
                or (timestamp_seconds - bank[-1][0]) * self._frame_rate
                >= self.gate.spacing_frames - 1e-6
            ):
                bank.append((timestamp_seconds, clean[d.detection_id]))
                self._bank[d.track_id] = bank[-self.gate.capacity :]
                self.clean_updates += 1
        return output
