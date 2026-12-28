"""Explicit research association configuration; no changes to selected adapters."""

import math
import sys

from football_vision.tracking.boxmot_reid import LearnedReIDTracker


class DescriptorExperimentTracker(LearnedReIDTracker):
    """Shared BoT-SORT control with externally computed, row-aligned descriptors.

    Local optional AGPL dependency. All settings except the declared appearance
    threshold match the previous research adapter. No encoder fallback allowed.
    """

    def __init__(self, *, dependency_root, weights, with_reid=True, appearance_threshold=0.25):
        if not math.isfinite(appearance_threshold) or not 0 <= appearance_threshold <= 1:
            raise ValueError("Appearance distance threshold must be finite within [0,1]")
        for folder in [dependency_root / "reid-runtime", dependency_root / "BoxMOT"]:
            if not folder.is_dir():
                raise ValueError("Optional research dependencies missing")
            if str(folder) not in sys.path:
                sys.path.insert(0, str(folder))
        from boxmot import BotSort, BotSortConfig, ReIDConfig

        self._tracker = BotSort(
            config=BotSortConfig(
                track_high_thresh=0.35,
                track_low_thresh=0.15,
                new_track_thresh=0.35,
                max_lost_frames=21,
                match_thresh=0.8,
                second_match_thresh=0.5,
                unconfirmed_match_thresh=0.7,
                proximity_thresh=0.5,
                appearance_thresh=appearance_threshold,
                use_cmc=False,
                use_embeddings=with_reid,
                det_thresh=0.15,
            ),
            reid=ReIDConfig(model=str(weights.resolve()), device="cuda:0", allow_download=False),
        )
        self.with_reid = with_reid
        self._offset, self._maximum_id = 0, -1
        self.discarded_predictions = 0
        self._last_timestamp = None
        self.clean_memory_observations = 0

    def update(self, detections, *, frame=None, timestamp_seconds, embeddings=None):
        if self.with_reid and embeddings is None:
            raise ValueError(
                "Research comparison requires explicit descriptors; no encoder fallback"
            )
        return super().update(
            detections, frame=frame, timestamp_seconds=timestamp_seconds, embeddings=embeddings
        )
