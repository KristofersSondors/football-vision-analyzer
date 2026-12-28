from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from football_vision.common.config import TeamClassificationConfig
from football_vision.common.schemas import Detection

from .identity import TeamEvidence


@dataclass(slots=True)
class _TrackTeamState:
    scores: np.ndarray
    votes: np.ndarray
    observations: int = 1
    reliable_observations: int = 0
    locked_index: int | None = None
    locked_confidence: float = 0.0


class KitColorTeamClassifier:
    """Conservative configurable-color-vs-light kit baseline with track smoothing.

    This intentionally abstains on dark, mixed, tiny, or ambiguous crops. It is a
    footage baseline, not a general trained team/role recognition model.
    """

    def __init__(self, config: TeamClassificationConfig) -> None:
        self._config = config
        self._track_states: dict[int, _TrackTeamState] = {}

    @property
    def name(self) -> str:
        return "kit-color-configurable-v2"

    def classify(self, frame: np.ndarray, detections: list[Detection]) -> list[Detection]:
        return [self._classify_one(frame, detection) for detection in detections]

    def measure(self, frame: np.ndarray, detection: Detection) -> TeamEvidence:
        """Measure one crop without changing any track-level classifier state."""
        measured = self._measure(frame, detection)
        if measured is None:
            return TeamEvidence(
                label="unknown",
                best_index=0,
                best_score=0.0,
                margin=0.0,
                reliable=False,
            )
        _, evidence = measured
        return evidence

    def locked_assignments(self) -> dict[int, str]:
        """Return the stable label first locked for each sufficiently observed track."""
        labels = (self._config.light_team_label, self._config.green_team_label)
        return {
            track_id: labels[state.locked_index]
            for track_id, state in self._track_states.items()
            if state.locked_index is not None
        }

    def final_track_assignments(self) -> dict[int, tuple[str, float, bool]]:
        """Resolve one label per complete track for retrospective backfilling."""
        labels = (self._config.light_team_label, self._config.green_team_label)
        assignments: dict[int, tuple[str, float, bool]] = {}
        for track_id, state in self._track_states.items():
            total_vote = float(state.votes.sum())
            if (
                state.reliable_observations < self._config.lock_after_observations
                or total_vote <= 0
            ):
                assignments[track_id] = ("unknown", 0.0, False)
                continue
            if state.locked_index is not None:
                other_index = 1 - state.locked_index
                mixed_evidence = float(state.votes[other_index] / total_vote) >= 0.25
                signed_support = float(
                    (state.votes[state.locked_index] - state.votes[other_index])
                    / total_vote
                )
                confidence = min(1.0, max(0.0, signed_support))
                # A first lock is a continuity aid, not proof that the raw tracker
                # kept following the same person. Contradictory later evidence must
                # not be backfilled as a confident team across the complete track.
                if confidence < self._config.lock_confidence:
                    assignments[track_id] = ("unknown", 0.0, True)
                    continue
                assignments[track_id] = (
                    labels[state.locked_index],
                    confidence,
                    mixed_evidence,
                )
                continue
            best_index = int(np.argmax(state.votes))
            confidence = float(
                (state.votes[best_index] - state.votes[1 - best_index]) / total_vote
            )
            mixed_evidence = float(state.votes[1 - best_index] / total_vote) >= 0.25
            if confidence < self._config.lock_confidence:
                assignments[track_id] = ("unknown", 0.0, True)
            else:
                assignments[track_id] = (labels[best_index], confidence, mixed_evidence)
        return assignments

    def _classify_one(self, frame: np.ndarray, detection: Detection) -> Detection:
        measured = self._measure(frame, detection)
        if measured is None:
            state = self._track_states.get(detection.track_id)
            if state is not None and state.locked_index is not None:
                labels = (self._config.light_team_label, self._config.green_team_label)
                return replace(
                    detection,
                    team_label=labels[state.locked_index],
                    team_confidence=state.locked_confidence,
                    team_conflict=False,
                )
            return detection
        scores, evidence = measured
        raw_best_index = evidence.best_index
        raw_best_score = evidence.best_score
        raw_margin = evidence.margin

        if detection.track_id is None:
            return self._result_from_evidence(
                detection,
                raw_best_index,
                raw_best_score,
                raw_margin,
            )

        state = self._track_states.get(detection.track_id)
        if state is None:
            state = _TrackTeamState(scores=scores, votes=np.zeros(2, dtype=np.float64))
            self._track_states[detection.track_id] = state
        else:
            state.scores = (
                self._config.temporal_decay * state.scores
                + (1.0 - self._config.temporal_decay) * scores
            )
            state.observations += 1

        if evidence.reliable:
            state.votes[raw_best_index] += raw_best_score * raw_margin
            state.reliable_observations += 1

        if state.locked_index is not None:
            conflict = (
                raw_best_index != state.locked_index
                and raw_best_score >= self._config.minimum_pixel_fraction
                and raw_margin >= self._config.conflict_confidence
            )
            if conflict:
                return replace(
                    detection,
                    team_label="unknown",
                    team_confidence=0.0,
                    team_conflict=True,
                )
            labels = (self._config.light_team_label, self._config.green_team_label)
            return replace(
                detection,
                team_label=labels[state.locked_index],
                team_confidence=state.locked_confidence,
                team_conflict=False,
            )

        best_index, best_score, margin = self._score_summary(state.scores)
        if (
            state.reliable_observations < self._config.lock_after_observations
            or best_score < self._config.minimum_pixel_fraction
            or margin < self._config.lock_confidence
        ):
            return replace(detection, team_label="unknown", team_confidence=0.0)

        state.locked_index = best_index
        state.locked_confidence = margin
        return self._result_from_evidence(detection, best_index, best_score, margin)

    def _measure(
        self, frame: np.ndarray, detection: Detection
    ) -> tuple[np.ndarray, TeamEvidence] | None:
        crop = self._torso_crop(frame, detection)
        if crop.size == 0 or crop.shape[0] < 4 or crop.shape[1] < 3:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        valid = value >= 30
        valid_count = int(np.count_nonzero(valid))
        if valid_count < 12:
            return None

        # Keep the colored and light masks mutually exclusive. Bounds are footage
        # settings: for example, yellow shirts should not share a mask with grass.
        colored = (
            valid
            & (hue >= self._config.colored_hue_min)
            & (hue <= self._config.colored_hue_max)
            & (saturation >= self._config.colored_saturation_min)
        )
        light = (
            valid
            & ~colored
            & (saturation <= self._config.light_saturation_max)
            & (value >= self._config.light_value_min)
        )
        scores = np.asarray(
            [np.count_nonzero(light) / valid_count, np.count_nonzero(colored) / valid_count],
            dtype=np.float64,
        )

        raw_best_index, raw_best_score, raw_margin = self._score_summary(scores)
        labels = (self._config.light_team_label, self._config.green_team_label)
        reliable = (
            raw_best_score >= self._config.minimum_pixel_fraction
            and raw_margin >= self._config.minimum_margin
        )
        evidence = TeamEvidence(
            label=labels[raw_best_index] if reliable else "unknown",
            best_index=raw_best_index,
            best_score=raw_best_score,
            margin=raw_margin,
            reliable=reliable,
        )
        return scores, evidence

    def _result_from_evidence(
        self,
        detection: Detection,
        best_index: int,
        best_score: float,
        margin: float,
    ) -> Detection:
        if (
            best_score < self._config.minimum_pixel_fraction
            or margin < self._config.minimum_margin
        ):
            return replace(detection, team_label="unknown", team_confidence=0.0)

        labels = (self._config.light_team_label, self._config.green_team_label)
        confidence = min(1.0, max(0.0, margin))
        return replace(
            detection,
            team_label=labels[best_index],
            team_confidence=confidence,
        )

    @staticmethod
    def _score_summary(scores: np.ndarray) -> tuple[int, float, float]:
        total = float(scores.sum())
        normalized = scores / total if total > 0 else scores
        best_index = int(np.argmax(scores))
        best_score = float(scores[best_index])
        margin = float(normalized[best_index] - normalized[1 - best_index])
        return best_index, best_score, margin

    @staticmethod
    def _torso_crop(frame: np.ndarray, detection: Detection) -> np.ndarray:
        height, width = frame.shape[:2]
        box = detection.bbox.clipped(width, height)
        x1 = round(box.x1 + 0.20 * box.width)
        x2 = round(box.x2 - 0.20 * box.width)
        y1 = round(box.y1 + 0.12 * box.height)
        y2 = round(box.y1 + 0.58 * box.height)
        return frame[max(0, y1) : min(height, y2), max(0, x1) : min(width, x2)]
