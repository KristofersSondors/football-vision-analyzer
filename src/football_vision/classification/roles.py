from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import cv2
import numpy as np

from football_vision.common.config import RoleClassificationConfig
from football_vision.common.schemas import Detection


class GoalkeeperRoleAssigner:
    """Conservative per-goal role inference for unusual-kit tracks."""

    def __init__(self, config: RoleClassificationConfig) -> None:
        self._config = config
        self._totals: dict[int, int] = defaultdict(int)
        self._zone_hits: dict[int, list[int]] = defaultdict(
            lambda: [0 for _ in config.goal_zones]
        )
        self._zones = [np.asarray(zone, dtype=np.float32) for zone in config.goal_zones]
        self._observations: list[tuple[int, int, tuple[bool, ...]]] = []

    def observe(self, detection: Detection, *, width: int, height: int) -> None:
        if (
            detection.track_id is None
            or detection.label == "ball"
            or detection.role not in {"player", "goalkeeper"}
            or not detection.field_filter_accepted
            or detection.participant_status == "off_field"
        ):
            return
        track_id = detection.track_id
        self._totals[track_id] += 1
        foot = (
            float((detection.bbox.x1 + detection.bbox.x2) / 2 / width),
            float(detection.bbox.y2 / height),
        )
        for index, polygon in enumerate(self._zones):
            if cv2.pointPolygonTest(polygon, foot, measureDist=False) >= 0:
                self._zone_hits[track_id][index] += 1
        self._observations.append(
            (
                track_id,
                detection.frame_index,
                tuple(
                    cv2.pointPolygonTest(polygon, foot, measureDist=False) >= 0
                    for polygon in self._zones
                ),
            )
        )

    def assign(
        self,
        team_assignments: dict[int, tuple[str, float, bool]],
        *,
        track_id_resolver: Callable[[int, int], int] | None = None,
    ) -> dict[int, tuple[str, float]]:
        totals = self._totals
        zone_hits = self._zone_hits
        observation_frames: dict[int, set[int]] = defaultdict(set)
        for raw_track_id, frame_index, _ in self._observations:
            track_id = (
                track_id_resolver(raw_track_id, frame_index)
                if track_id_resolver is not None
                else raw_track_id
            )
            observation_frames[track_id].add(frame_index)
        if track_id_resolver is not None:
            totals = defaultdict(int)
            zone_hits = defaultdict(lambda: [0 for _ in self._config.goal_zones])
            for raw_track_id, frame_index, hits in self._observations:
                track_id = track_id_resolver(raw_track_id, frame_index)
                totals[track_id] += 1
                for zone_index, hit in enumerate(hits):
                    zone_hits[track_id][zone_index] += int(hit)

        roles: dict[int, tuple[str, float]] = {}
        for zone_index in range(len(self._zones)):
            candidates: list[tuple[float, int]] = []
            for track_id, total in totals.items():
                if total < self._config.minimum_observations:
                    continue
                team_label = team_assignments.get(track_id, ("unknown", 0.0, False))[0]
                if self._config.require_unknown_team and team_label != "unknown":
                    continue
                fraction = zone_hits[track_id][zone_index] / total
                if fraction >= self._config.minimum_goal_zone_fraction:
                    candidates.append((fraction, track_id))
            for confidence, track_id in candidates:
                # A goalkeeper can receive a fresh track ID after leaving view.
                # Only candidates visible together compete for the same role;
                # disconnected tracklets do not make each other ambiguous.
                competitors = [
                    other_confidence
                    for other_confidence, other_id in candidates
                    if other_id != track_id
                    and not observation_frames[track_id].isdisjoint(
                        observation_frames[other_id]
                    )
                ]
                # Equal concurrent evidence does not establish which person is the
                # goalkeeper. Track ID ordering must never break that tie.
                if competitors and max(competitors) >= confidence - 1e-9:
                    continue
                if confidence > roles.get(track_id, ("goalkeeper", -1.0))[1]:
                    roles[track_id] = ("goalkeeper", confidence)
        return roles
