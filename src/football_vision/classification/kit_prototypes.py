"""Match-calibrated kit/role prototypes; not a general learned role model."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from football_vision.tracking.player_appearance import appearance_distance, shirt_descriptor

from .identity import TeamEvidence


class PrototypeKitClassifier:
    def __init__(self, config):
        self._config = config
        profile = json.loads(Path(config.appearance_profile_path).read_text())
        self._prototypes = profile["prototypes"]
        if len(self._prototypes) < 2:
            raise ValueError("At least two kit prototypes are required")
        for item in self._prototypes:
            vector = np.asarray(item["descriptor"], dtype=np.float64)
            if vector.shape != (192,) or not np.isfinite(vector).all() or np.any(vector < 0):
                raise ValueError("Invalid appearance descriptor")
            if not np.isclose(vector.sum(), 1):
                raise ValueError("Appearance descriptor must sum to one")
            if item["team"] not in {config.light_team_label, config.green_team_label, "unknown"}:
                raise ValueError("Profile team does not match configured teams")
            if item["role"] not in {"player", "goalkeeper", "referee"}:
                raise ValueError("Invalid prototype role")
            item["descriptor"] = vector
        self._votes = defaultdict(lambda: np.zeros(len(self._prototypes)))
        self._counts = defaultdict(int)

    @property
    def name(self):
        return "match-calibrated-kit-role-prototypes-v1"

    def _prediction(self, frame, detection):
        descriptor = shirt_descriptor(frame, detection)
        if descriptor is None:
            return None
        distances = np.array(
            [appearance_distance(descriptor, p["descriptor"]) for p in self._prototypes]
        )
        order = np.argsort(distances)
        best = int(order[0])
        margin = float(distances[order[1]] - distances[best])
        if distances[best] > 0.55 or margin < 0.08:
            return None
        return best, margin

    def measure(self, frame, detection):
        prediction = self._prediction(frame, detection)
        if prediction is None:
            return TeamEvidence("unknown", 0, 0, 0, False)
        best, margin = prediction
        prototype = self._prototypes[best]
        label = prototype["team"]
        reliable = label != "unknown" and prototype["role"] == "player"
        return TeamEvidence(
            label if reliable else "unknown",
            int(label == self._config.green_team_label),
            margin,
            margin,
            reliable,
        )

    def classify(self, frame, detections):
        result = []
        for detection in detections:
            b = detection.bbox
            overlap = max(
                (
                    max(0, min(b.x2, o.bbox.x2) - max(b.x1, o.bbox.x1))
                    * max(0, min(b.y2, o.bbox.y2) - max(b.y1, o.bbox.y1))
                    / (b.width * b.height)
                    for o in detections
                    if o is not detection
                ),
                default=0,
            )
            prediction = self._prediction(frame, detection) if overlap < 0.25 else None
            if detection.track_id is not None and prediction is not None:
                best, margin = prediction
                self._votes[detection.track_id][best] += margin
                self._counts[detection.track_id] += 1
            assignment = self._assignment(detection.track_id)
            if assignment is None:
                result.append(replace(detection, team_label="unknown", team_confidence=0))
            else:
                prototype, confidence = assignment
                result.append(
                    replace(
                        detection,
                        team_label=prototype["team"],
                        team_confidence=confidence,
                        role=prototype["role"],
                        role_confidence=confidence,
                    )
                )
        return result

    def _assignment(self, track_id):
        if self._counts.get(track_id, 0) < self._config.lock_after_observations:
            return None
        votes = self._votes[track_id]
        best = int(votes.argmax())
        confidence = float(votes[best] / votes.sum())
        if confidence < 0.8:
            return None
        return self._prototypes[best], confidence

    def final_track_assignments(self):
        result = {}
        for track_id in self._votes:
            assignment = self._assignment(track_id)
            result[track_id] = (
                (assignment[0]["team"], assignment[1], False)
                if assignment
                else ("unknown", 0.0, True)
            )
        return result

    def final_role_assignments(self):
        return {
            track_id: (assignment[0]["role"], assignment[1])
            for track_id in self._votes
            if (assignment := self._assignment(track_id))
        }

    def locked_assignments(self):
        return {k: v[0] for k, v in self.final_track_assignments().items() if v[0] != "unknown"}
