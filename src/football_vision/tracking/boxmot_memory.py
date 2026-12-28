"""Optional clean-view first-pass appearance costs for the local BoxMOT research adapter.

This subclasses the optional AGPL dependency; it does not patch dependency files,
global functions or other tracker instances. No ground truth enters association.
"""

from __future__ import annotations

import numpy as np

from football_vision.tracking.appearance_memory import AppearanceMemory


def memory_botsort_class(base_class, memory: AppearanceMemory, mode: str):
    if mode not in {"topk", "centroid"}:
        raise ValueError("Unknown runtime appearance-memory mode")
    from boxmot.trackers.common.association.matching import fuse_score

    class MemoryBotSort(base_class):
        memory_cost_rows = 0
        memory_candidate_pairs = 0

        def _first_association_cost(self, tracks, detections):
            original = super()._first_association_cost(tracks, detections)
            eligible = [
                i for i, track in enumerate(tracks) if memory.sample_count(int(track.id)) >= 3
            ]
            if not eligible or not detections:
                return original
            if (
                self.config.fuse_iou
                or self.config.motion_fusion != "off"
                or self._mask_guidance is not None
            ):
                raise ValueError(
                    "Memory experiment requires unchanged plain IoU/confidence conditioning"
                )
            queries = np.asarray([d.curr_feat for d in detections], dtype=float)
            identities, similarity = memory.similarities(queries, mode=mode)
            bank_index = {identity: i for i, identity in enumerate(identities)}
            geometry_raw = self.association_distance(tracks, detections)
            geometry = (
                fuse_score(geometry_raw, detections)
                if self.fuse_first_associate
                else geometry_raw.copy()
            )
            candidate = original.copy()
            for row in eligible:
                appearance = np.maximum(0, 1 - similarity[:, bank_index[int(tracks[row].id)]])
                allowed = (geometry_raw[row] <= self.proximity_thresh) & (
                    appearance <= self.appearance_thresh
                )
                appearance = np.where(allowed, appearance, 1.0)
                candidate[row] = np.minimum(geometry[row], appearance)
                self.memory_candidate_pairs += int(allowed.sum())
            blocked = ~np.isfinite(original)
            candidate = self._condition_association(
                candidate, tracks, detections, threshold=self.match_thresh
            )
            # Only eligible rows may change; no previously forbidden edge is revived.
            result = original.copy()
            result[eligible] = candidate[eligible]
            result[blocked] = np.inf
            self.memory_cost_rows += len(eligible)
            return result

    return MemoryBotSort


def clean_person_flags(detections, *, minimum_height=28.0, maximum_ioa=0.25):
    """Only geometry, confidence and pitch flags; never identity ground truth."""
    if not detections:
        return []
    boxes = np.asarray([[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in detections])
    intersection = np.prod(
        np.maximum(
            0,
            np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
            - np.maximum(boxes[:, None, :2], boxes[None, :, :2]),
        ),
        axis=2,
    )
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    ioa = intersection / areas[:, None]
    np.fill_diagonal(ioa, 0)
    return [
        bool(
            d.label == "player"
            and d.field_filter_accepted
            and d.participant_status != "off_field"
            and d.confidence >= 0.35
            and d.bbox.height >= minimum_height
            and ioa[i].max() <= maximum_ioa
        )
        for i, d in enumerate(detections)
    ]
