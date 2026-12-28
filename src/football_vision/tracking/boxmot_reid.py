"""Optional local BoxMOT benchmark adapter; no bundled external code or weights.

The external implementation is AGPL-3.0. Keep this research integration optional;
review deployment licensing before incorporating it into a distributed product.
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from football_vision.common.schemas import Detection
from football_vision.tracking.appearance_memory import AppearanceMemory


class LearnedReIDTracker:
    def __init__(
        self,
        *,
        dependency_root: Path,
        weights: Path,
        with_reid: bool = True,
        memory_mode: str | None = None,
    ):
        if (
            memory_mode not in {None, "centroid", "topk"}
            or memory_mode is not None
            and not with_reid
        ):
            raise ValueError("Memory requires learned ReID and centroid or topk mode")
        root = dependency_root.resolve()
        for folder in [root / "reid-runtime", root / "BoxMOT"]:
            if not folder.is_dir():
                raise ValueError("Optional benchmark dependencies are not installed")
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        import boxmot
        from boxmot import BotSort, BotSortConfig, ReIDConfig

        if not Path(boxmot.__file__).resolve().is_relative_to(root / "BoxMOT"):
            raise ValueError("BoxMOT was imported from a different installation")

        if not weights.is_file():
            raise ValueError("Provide local learned-ReID weights; automatic downloads are disabled")
        self._memory = AppearanceMemory() if memory_mode else None
        self._memory_mode = memory_mode
        tracker_class = BotSort
        if self._memory is not None:
            from football_vision.tracking.boxmot_memory import memory_botsort_class

            tracker_class = memory_botsort_class(BotSort, self._memory, memory_mode)
        self._tracker = tracker_class(
            config=BotSortConfig(
                track_high_thresh=0.35,
                track_low_thresh=0.15,
                new_track_thresh=0.35,
                max_lost_frames=21,
                match_thresh=0.8,
                second_match_thresh=0.5,
                unconfirmed_match_thresh=0.7,
                proximity_thresh=0.5,
                appearance_thresh=0.25,
                use_cmc=False,
                use_embeddings=with_reid,
                det_thresh=0.15,
            ),
            reid=ReIDConfig(model=str(weights.resolve()), device="cuda:0", allow_download=False),
        )
        self.with_reid = with_reid
        self._offset = 0
        self._maximum_id = -1
        self.discarded_predictions = 0
        self._last_timestamp = None
        self.clean_memory_observations = 0

    @property
    def name(self):
        if getattr(self, "_memory_mode", None):
            return f"boxmot-botsort-osnet-clean-{self._memory_mode}"
        return "boxmot-botsort-osnet-msmt17" if self.with_reid else "boxmot-botsort-motion-control"

    def reset(self):
        self._offset = self._maximum_id + 1
        self._tracker.reset()
        if getattr(self, "_memory", None) is not None:
            self._memory.reset()
        self._last_timestamp = None

    def update(self, detections: list[Detection], *, frame, timestamp_seconds, embeddings=None):
        previous = getattr(self, "_last_timestamp", None)
        if (
            not math.isfinite(timestamp_seconds)
            or timestamp_seconds < 0
            or previous is not None
            and timestamp_seconds <= previous
        ):
            raise ValueError("Tracker timestamps must be finite, nonnegative and increasing")
        if len({d.frame_index for d in detections}) > 1 or any(
            abs(d.timestamp_seconds - timestamp_seconds) > 1e-6 for d in detections
        ):
            raise ValueError("Observations must share the current frame and timestamp")
        if len({d.detection_id for d in detections}) != len(detections):
            raise ValueError("Duplicate source observation")
        selected = [
            i
            for i, d in enumerate(detections)
            if d.label == "player"
            and d.field_filter_accepted
            and d.participant_status != "off_field"
        ]
        candidates = [detections[i] for i in selected]
        provided = None
        if embeddings is not None:
            features = np.asarray(embeddings, dtype=np.float32)
            if (
                features.ndim != 2
                or len(features) != len(detections)
                or not np.isfinite(features).all()
            ):
                raise ValueError("Provide one finite embedding vector per source observation")
            if len(features) and (np.linalg.norm(features, axis=1) < 1e-12).any():
                raise ValueError("Zero source embedding")
            provided = features[selected]
        memory = getattr(self, "_memory", None)
        if memory is not None and candidates and provided is None:
            raise ValueError("Memory experiment requires explicit source-aligned neural embeddings")
        self._last_timestamp = timestamp_seconds
        rows = np.asarray(
            [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2, d.confidence, 0] for d in candidates],
            dtype=np.float32,
        ).reshape(-1, 6)
        if provided is not None:
            import torch
            from boxmot.structures import Boxes, Detections

            batch = Detections(
                geometry=Boxes(torch.from_numpy(rows[:, :4].copy())),
                scores=torch.from_numpy(rows[:, 4].copy()),
                class_ids=torch.zeros(len(rows), dtype=torch.int64),
                embeddings=torch.from_numpy(provided.copy()),
            )
            output = self._tracker.update(batch, frame, timestamp_s=timestamp_seconds)
            tracked = np.column_stack(
                [
                    output.geometry.values.numpy(),
                    output.track_ids.numpy(),
                    output.scores.numpy(),
                    output.class_ids.numpy(),
                    output.detection_indices.numpy(),
                ]
            )
        else:
            tracked = self._tracker.update(rows, frame, timestamp_s=timestamp_seconds)
        clean = None
        if memory is not None:
            from football_vision.tracking.boxmot_memory import clean_person_flags

            clean = clean_person_flags(candidates)
        result, used, identities = [], set(), set()
        for row in tracked:
            if (
                len(row) != 8
                or not np.isfinite(row[[4, 7]]).all()
                or row[4] != int(row[4])
                or row[4] < 0
                or row[7] != int(row[7])
                or row[7] < -1
            ):
                raise ValueError("External tracker returned an invalid identity/observation row")
            source_index = int(row[7])
            if source_index < 0:
                self.discarded_predictions += 1
                continue  # Propagated positions are not detector observations.
            if source_index >= len(candidates) or source_index in used:
                raise ValueError("External tracker returned an invalid/repeated observation index")
            identity = int(row[4]) + self._offset
            if identity in identities:
                raise ValueError("External tracker repeated an ID within one frame")
            identities.add(identity)
            used.add(source_index)
            self._maximum_id = max(self._maximum_id, identity)
            # Retain original measured box and score, not the external Kalman box.
            result.append(replace(candidates[source_index], track_id=identity))
            if memory is not None and clean[source_index]:
                self.clean_memory_observations += int(
                    memory.add(
                        int(row[4]),
                        provided[source_index],
                        timestamp_seconds=timestamp_seconds,
                        clean=True,
                    )
                )
        if memory is not None:
            memory.retain(
                {int(t.id) for t in self._tracker.active_tracks + self._tracker.lost_stracks}
            )
        return result
