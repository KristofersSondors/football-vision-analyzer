"""Research-only masked spatial evidence on ambiguous weak ByteTrack edges."""

from math import isfinite

import numpy as np
from trackers.utils.iou import IoU

from football_vision.tracking.bytetrack import ByteTrackAdapter
from football_vision.tracking.bytetrack_contrastive import (
    ContrastiveGateConfig,
    constrain_weak_geometry,
)
from football_vision.tracking.spatial_visibility import (
    clear_crop_bands,
    masked_similarity,
    region_prototypes,
)


class _SpatialIoU(IoU):
    def __init__(self, owner):
        self.owner = owner

    def _compute(self, boxes_1, boxes_2):
        original = super()._compute(boxes_1, boxes_2)
        owner = self.owner
        if owner.gate.mode == "off" or not original.size:
            return original
        scores = np.full(original.shape, np.nan)
        # Evaluate only genuinely competing weak feasible edges, not every pair.
        for col, box in enumerate(boxes_2):
            candidates = np.flatnonzero(
                (original[:, col] >= owner._config.minimum_iou_threshold)
                & (original[:, col] < owner.gate.strong_iou)
            )
            query = owner._current.get(tuple(box))
            if len(candidates) < 2 or query is None:
                continue
            for row in candidates:
                predicted = boxes_1[row]
                matching = [
                    t
                    for t in owner._tracker.tracks
                    if np.allclose(t.get_state_bbox(), predicted, atol=1e-5)
                ]
                if len(matching) != 1 or matching[0].tracker_id < 0:
                    continue
                identity = matching[0].tracker_id + owner._id_offset
                reference = owner._prototype(identity)
                if reference is None:
                    continue
                qg, qp, qm = query
                rg, rp, rm = reference
                if owner.spatial:
                    value = masked_similarity(
                        qg[None], qp[None], qm[None], rg[None], rp[None], rm[None]
                    )[0, 0]
                else:
                    value = float(qg @ rg / max(np.linalg.norm(qg) * np.linalg.norm(rg), 1e-12))
                scores[row, col] = value
                owner.visual_pairs += 1
        result = constrain_weak_geometry(
            original, scores, minimum_iou=owner._config.minimum_iou_threshold, config=owner.gate
        )
        if (result > original + 1e-12).any():
            raise ValueError("Spatial evidence boosted a geometry edge")
        owner.modified_edges += int(np.count_nonzero(result < original - 1e-12))
        return result


class SpatialByteTrack(ByteTrackAdapter):
    """Keep measured outputs and lifecycle; use predicted, time-bounded banks only."""

    def __init__(self, config, *, frame_rate, image_size, gate=None, spatial=True):
        if config.minimum_low_confidence_iou is not None:
            raise ValueError("Spatial research gate cannot replace the optional weak-box guard")
        if len(image_size) != 2 or any(type(v) is not int or v <= 0 for v in image_size):
            raise ValueError("Provide native image dimensions")
        self.gate = gate or ContrastiveGateConfig()
        self.spatial, self.image_size = spatial, image_size
        self._bank, self._current, self._prototypes = {}, {}, {}
        self.modified_edges, self.visual_pairs, self.bank_updates = 0, 0, 0
        self._last_timestamp = None
        super().__init__(config, frame_rate=frame_rate)

    def _new_tracker(self):
        tracker = super()._new_tracker()
        tracker.iou = _SpatialIoU(self)
        return tracker

    def reset(self):
        super().reset()
        self._bank.clear()
        self._current.clear()
        self._prototypes.clear()
        self._last_timestamp = None

    def _prototype(self, identity):
        if identity in self._prototypes:
            return self._prototypes[identity]
        bank = self._bank.get(identity, ())
        value = None
        if len(bank) >= self.gate.minimum_support:
            _, g, p, m = region_prototypes(
                np.asarray([v[2] for v in bank]),
                np.asarray([v[3] for v in bank]),
                np.asarray([v[4] for v in bank]),
                np.zeros(len(bank), int),
                np.asarray([v[1] for v in bank]),
                minimum_moments=self.gate.minimum_support,
            )
            value = (g[0], p[0], m[0])
        self._prototypes[identity] = value
        return value

    def update(self, detections, *, timestamp_seconds, embeddings):
        if (
            not isfinite(timestamp_seconds)
            or timestamp_seconds < 0
            or self._last_timestamp is not None
            and timestamp_seconds <= self._last_timestamp
        ):
            raise ValueError("Require strictly increasing finite source timestamps")
        if len({d.frame_index for d in detections}) > 1 or any(
            abs(d.timestamp_seconds - timestamp_seconds) > 1e-6 for d in detections
        ):
            raise ValueError("Source rows do not align to this frame/time")
        if len({d.detection_id for d in detections}) != len(detections):
            raise ValueError("Repeated source observation")
        values = np.asarray(embeddings, dtype=np.float64)
        if values.shape != (len(detections), 2560) or not np.isfinite(values).all():
            raise ValueError("Require one finite global-plus-four-band descriptor per source row")
        if len(values) and not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-4):
            raise ValueError("Spatial descriptors must be unit-normalised")
        self._last_timestamp = timestamp_seconds
        minimum = timestamp_seconds - self.gate.history_seconds
        self._bank = {
            identity: [v for v in bank if v[0] >= minimum]
            for identity, bank in self._bank.items()
            if any(v[0] >= minimum for v in bank)
        }
        self._prototypes.clear()
        boxes = np.asarray(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections], dtype=float
        ).reshape(-1, 4)
        clear = clear_crop_bands(boxes, image_size=self.image_size)
        admitted, current = {}, {}
        for d, vector, mask in zip(detections, values, clear, strict=True):
            if (
                d.label != "player"
                or d.role in {"staff", "referee"}
                or not d.field_filter_accepted
                or d.participant_status == "off_field"
                or d.confidence < 0.35
                or d.bbox.height < 28
                or d.bbox.width < 6
            ):
                continue
            view = (
                vector[:512] / np.sqrt(0.5),
                vector[512:].reshape(4, 512) / np.sqrt(0.125),
                mask.copy(),
            )
            admitted[d.detection_id] = view
            key = tuple(np.asarray([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2], np.float32))
            current[key] = view if key not in current else None
        self._current = current
        output = super().update(detections, timestamp_seconds=timestamp_seconds)
        for d in output:
            if d.track_id is None or d.detection_id not in admitted:
                continue
            bank = self._bank.setdefault(d.track_id, [])
            if (
                not bank
                or (timestamp_seconds - bank[-1][0]) * self._frame_rate
                >= self.gate.spacing_frames - 1e-6
            ):
                g, p, m = admitted[d.detection_id]
                bank.append((timestamp_seconds, d.frame_index, g.copy(), p.copy(), m.copy()))
                self._bank[d.track_id] = bank[-self.gate.capacity :]
                self.bank_updates += 1
        return output
