from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from itertools import combinations

from football_vision.common.config import TeamClassificationConfig
from football_vision.common.schemas import BoundingBox, Detection


@dataclass(frozen=True, slots=True)
class TeamEvidence:
    """Stateless kit evidence measured for one detector observation."""

    label: str
    best_index: int
    best_score: float
    margin: float
    reliable: bool

    def __post_init__(self) -> None:
        if self.best_index not in (0, 1):
            raise ValueError("best_index must be 0 or 1")
        if not 0.0 <= self.best_score <= 1.0:
            raise ValueError("best_score must be between 0 and 1")
        if not 0.0 <= self.margin <= 1.0:
            raise ValueError("margin must be between 0 and 1")


@dataclass(frozen=True, slots=True)
class IdentitySwapEvent:
    """A retrospectively confirmed reciprocal identity switch."""

    raw_track_a: int
    raw_track_b: int
    stable_track_a: int
    stable_track_b: int
    stable_team_a: str
    stable_team_b: str
    contact_frame_index: int
    effective_frame_index: int
    confirmed_frame_index: int
    effective_timestamp_seconds: float
    confirmed_timestamp_seconds: float
    baseline_observations_a: int
    baseline_observations_b: int
    baseline_dominance_a: float
    baseline_dominance_b: float
    reciprocal_observations: int
    reciprocal_window_observations: int
    clean_confirmation_observations: int
    clean_mean_margin: float


@dataclass(frozen=True, slots=True)
class _TrackObservation:
    detection_id: str
    frame_index: int
    timestamp_seconds: float
    track_id: int
    bbox: BoundingBox
    evidence: TeamEvidence | None


@dataclass(frozen=True, slots=True)
class _PairedObservation:
    frame_index: int
    timestamp_seconds: float
    observation_a: _TrackObservation
    observation_b: _TrackObservation
    ioa: float


@dataclass(frozen=True, slots=True)
class _Baseline:
    label: str
    observations: int
    dominance: float


@dataclass(frozen=True, slots=True)
class _Candidate:
    raw_track_a: int
    raw_track_b: int
    stable_team_a: str
    stable_team_b: str
    contact_frame_index: int
    effective_frame_index: int
    confirmed_frame_index: int
    effective_timestamp_seconds: float
    confirmed_timestamp_seconds: float
    baseline_observations_a: int
    baseline_observations_b: int
    baseline_dominance_a: float
    baseline_dominance_b: float
    reciprocal_observations: int
    reciprocal_window_observations: int
    clean_confirmation_observations: int
    clean_mean_margin: float


class ReciprocalTeamSwapResolver:
    """Repair high-confidence ByteTrack identity swaps using offline kit evidence.

    A swap is accepted only when two tracks have long, opposing pre-contact kit
    histories and then exchange those appearances after close contact. Confirmation
    is retrospective and must include several low-overlap observations, preventing a
    merged or contaminated crop from changing an identity by itself.
    """

    _MINIMUM_CLEAN_MEAN_MARGIN = 0.30

    def __init__(self, config: TeamClassificationConfig) -> None:
        self._config = config
        self._observations_by_frame: dict[int, list[_TrackObservation]] = defaultdict(list)
        self._events: list[IdentitySwapEvent] = []
        self._finalized = False
        self._evaluated_pairs = 0
        self._contact_candidates = 0
        self._rejections: Counter[str] = Counter()

    def observe(
        self,
        detections: list[Detection],
        evidence_by_detection_id: Mapping[str, TeamEvidence],
    ) -> None:
        """Record one frame's raw tracker observations and stateless kit evidence."""
        if self._finalized:
            raise RuntimeError("cannot observe detections after identity repair is finalized")
        for detection in detections:
            if detection.track_id is None:
                continue
            self._observations_by_frame[detection.frame_index].append(
                _TrackObservation(
                    detection_id=detection.detection_id,
                    frame_index=detection.frame_index,
                    timestamp_seconds=detection.timestamp_seconds,
                    track_id=detection.track_id,
                    bbox=detection.bbox,
                    evidence=evidence_by_detection_id.get(detection.detection_id),
                )
            )

    def finalize(self) -> tuple[IdentitySwapEvent, ...]:
        """Find conservative reciprocal swaps and freeze the resolver."""
        if self._finalized:
            return tuple(self._events)
        self._finalized = True
        if not self._config.identity_repair_enabled:
            return ()

        by_track: dict[int, list[_TrackObservation]] = defaultdict(list)
        contact_pairs: set[tuple[int, int]] = set()
        for frame_index in sorted(self._observations_by_frame):
            frame = sorted(
                self._observations_by_frame[frame_index], key=lambda item: item.track_id
            )
            for observation in frame:
                by_track[observation.track_id].append(observation)
            for observation_a, observation_b in combinations(frame, 2):
                if observation_a.track_id == observation_b.track_id:
                    continue
                if (
                    _intersection_over_smaller_area(observation_a.bbox, observation_b.bbox)
                    >= self._config.identity_contact_ioa_threshold
                ):
                    contact_pairs.add((observation_a.track_id, observation_b.track_id))

        candidates: list[_Candidate] = []
        # Only touching pairs can trigger a repair. Materializing every co-visible
        # pair for a full match otherwise creates tens of millions of Python objects.
        for pair in sorted(contact_pairs):
            observations_b = {item.frame_index: item for item in by_track[pair[1]]}
            paired_observations = [
                _PairedObservation(
                    frame_index=observation_a.frame_index,
                    timestamp_seconds=max(
                        observation_a.timestamp_seconds, observation_b.timestamp_seconds
                    ),
                    observation_a=observation_a,
                    observation_b=observation_b,
                    ioa=_intersection_over_smaller_area(
                        observation_a.bbox, observation_b.bbox
                    ),
                )
                for observation_a in by_track[pair[0]]
                if (observation_b := observations_b.get(observation_a.frame_index)) is not None
            ]
            self._evaluated_pairs += 1
            candidate = self._candidate_for_pair(
                pair,
                paired_observations,
                by_track[pair[0]],
                by_track[pair[1]],
            )
            if candidate is not None:
                candidates.append(candidate)

        last_swap_by_track: dict[int, float] = {}
        for candidate in sorted(
            candidates,
            key=lambda item: (item.effective_frame_index, item.raw_track_a, item.raw_track_b),
        ):
            if any(
                candidate.effective_timestamp_seconds
                - last_swap_by_track.get(track_id, float("-inf"))
                < self._config.identity_swap_cooldown_seconds
                for track_id in (candidate.raw_track_a, candidate.raw_track_b)
            ):
                self._rejections["cooldown"] += 1
                continue
            stable_a = self._resolve_with_events(
                candidate.raw_track_a, candidate.effective_frame_index - 1
            )
            stable_b = self._resolve_with_events(
                candidate.raw_track_b, candidate.effective_frame_index - 1
            )
            if stable_a == stable_b:
                self._rejections["mapping_collision"] += 1
                continue
            self._events.append(
                IdentitySwapEvent(
                    raw_track_a=candidate.raw_track_a,
                    raw_track_b=candidate.raw_track_b,
                    stable_track_a=stable_a,
                    stable_track_b=stable_b,
                    stable_team_a=candidate.stable_team_a,
                    stable_team_b=candidate.stable_team_b,
                    contact_frame_index=candidate.contact_frame_index,
                    effective_frame_index=candidate.effective_frame_index,
                    confirmed_frame_index=candidate.confirmed_frame_index,
                    effective_timestamp_seconds=candidate.effective_timestamp_seconds,
                    confirmed_timestamp_seconds=candidate.confirmed_timestamp_seconds,
                    baseline_observations_a=candidate.baseline_observations_a,
                    baseline_observations_b=candidate.baseline_observations_b,
                    baseline_dominance_a=candidate.baseline_dominance_a,
                    baseline_dominance_b=candidate.baseline_dominance_b,
                    reciprocal_observations=candidate.reciprocal_observations,
                    reciprocal_window_observations=(
                        candidate.reciprocal_window_observations
                    ),
                    clean_confirmation_observations=(
                        candidate.clean_confirmation_observations
                    ),
                    clean_mean_margin=candidate.clean_mean_margin,
                )
            )
            for track_id in (candidate.raw_track_a, candidate.raw_track_b):
                last_swap_by_track[track_id] = candidate.effective_timestamp_seconds
        return tuple(self._events)

    def resolve(self, track_id: int, frame_index: int) -> int:
        """Map a raw ByteTrack ID to its retrospectively stable ID at one frame."""
        self.finalize()
        return self._resolve_with_events(track_id, frame_index)

    def repair_team_assignments(
        self,
        base: Mapping[int, tuple[str, float, bool]],
    ) -> dict[int, tuple[str, float, bool]]:
        """Keep stable identities attached to their strong pre-contact team labels."""
        self.finalize()
        repaired = dict(base)
        for event in self._events:
            repaired[event.stable_track_a] = (
                event.stable_team_a,
                event.baseline_dominance_a,
                False,
            )
            repaired[event.stable_track_b] = (
                event.stable_team_b,
                event.baseline_dominance_b,
                False,
            )
        return repaired

    def diagnostics(self) -> dict[str, object]:
        """Return JSON-compatible evidence for audit manifests and tests."""
        self.finalize()
        observed_tracks = {
            observation.track_id
            for frame in self._observations_by_frame.values()
            for observation in frame
        }
        return {
            "enabled": self._config.identity_repair_enabled,
            "frames_observed": len(self._observations_by_frame),
            "tracks_observed": len(observed_tracks),
            "evaluated_pairs": self._evaluated_pairs,
            "contact_candidates": self._contact_candidates,
            "accepted_swaps": len(self._events),
            "rejections": dict(sorted(self._rejections.items())),
            "events": [asdict(event) for event in self._events],
        }

    def _candidate_for_pair(
        self,
        pair: tuple[int, int],
        paired: list[_PairedObservation],
        track_a: list[_TrackObservation],
        track_b: list[_TrackObservation],
    ) -> _Candidate | None:
        contact_positions = [
            index
            for index, observation in enumerate(paired)
            if observation.ioa >= self._config.identity_contact_ioa_threshold
        ]
        if not contact_positions:
            self._rejections["no_contact"] += 1
            return None
        self._contact_candidates += 1

        for contact_position in contact_positions:
            contact = paired[contact_position]
            baseline_a = self._baseline_before(track_a, contact.frame_index)
            baseline_b = self._baseline_before(track_b, contact.frame_index)
            if baseline_a is None or baseline_b is None:
                continue
            if baseline_a.label == baseline_b.label:
                self._rejections["baseline_not_opposite"] += 1
                return None

            cutoff = contact.timestamp_seconds + self._config.identity_contact_window_seconds
            after_contact = [
                observation
                for observation in paired[contact_position + 1 :]
                if observation.timestamp_seconds <= cutoff
            ]
            candidate = self._reciprocal_candidate(
                pair,
                contact,
                after_contact,
                baseline_a,
                baseline_b,
            )
            if candidate is not None:
                return candidate

        self._rejections["unconfirmed_reciprocal_change"] += 1
        return None

    def _baseline_before(
        self, observations: list[_TrackObservation], frame_index: int
    ) -> _Baseline | None:
        labels = [
            observation.evidence.label
            for observation in observations
            if observation.frame_index < frame_index
            and self._is_usable(observation.evidence)
            and observation.evidence is not None
        ]
        if len(labels) < self._config.identity_baseline_observations:
            return None
        counts = Counter(labels)
        label, count = counts.most_common(1)[0]
        dominance = count / len(labels)
        if dominance < self._config.identity_baseline_dominance:
            return None
        return _Baseline(label=label, observations=len(labels), dominance=dominance)

    def _reciprocal_candidate(
        self,
        pair: tuple[int, int],
        contact: _PairedObservation,
        after_contact: list[_PairedObservation],
        baseline_a: _Baseline,
        baseline_b: _Baseline,
    ) -> _Candidate | None:
        candidate_starts = [
            index
            for index, observation in enumerate(after_contact)
            if self._is_reciprocal(observation, baseline_a.label, baseline_b.label)
        ]
        window_size = self._config.identity_reciprocal_window_observations
        for start in candidate_starts:
            usable_window = [
                observation
                for observation in after_contact[start:]
                if self._pair_has_usable_evidence(observation)
            ][:window_size]
            if len(usable_window) < window_size:
                continue
            reciprocal_count = sum(
                self._is_reciprocal(observation, baseline_a.label, baseline_b.label)
                for observation in usable_window
            )
            if reciprocal_count < self._config.identity_reciprocal_required_observations:
                continue

            clean = [
                observation
                for observation in after_contact[start:]
                if observation.ioa <= self._config.identity_clean_ioa_threshold
                and self._is_reciprocal(
                    observation, baseline_a.label, baseline_b.label
                )
            ]
            if len(clean) < self._config.identity_confirmation_observations:
                continue
            clean = clean[: self._config.identity_confirmation_observations]
            clean_mean_margin = sum(
                (
                    observation.observation_a.evidence.margin
                    + observation.observation_b.evidence.margin
                )
                / 2.0
                for observation in clean
                if observation.observation_a.evidence is not None
                and observation.observation_b.evidence is not None
            ) / len(clean)
            if clean_mean_margin < self._MINIMUM_CLEAN_MEAN_MARGIN:
                continue

            effective = after_contact[start]
            confirmed = clean[-1]
            return _Candidate(
                raw_track_a=pair[0],
                raw_track_b=pair[1],
                stable_team_a=baseline_a.label,
                stable_team_b=baseline_b.label,
                contact_frame_index=contact.frame_index,
                effective_frame_index=effective.frame_index,
                confirmed_frame_index=confirmed.frame_index,
                effective_timestamp_seconds=effective.timestamp_seconds,
                confirmed_timestamp_seconds=confirmed.timestamp_seconds,
                baseline_observations_a=baseline_a.observations,
                baseline_observations_b=baseline_b.observations,
                baseline_dominance_a=baseline_a.dominance,
                baseline_dominance_b=baseline_b.dominance,
                reciprocal_observations=reciprocal_count,
                reciprocal_window_observations=len(usable_window),
                clean_confirmation_observations=len(clean),
                clean_mean_margin=clean_mean_margin,
            )
        return None

    def _is_usable(self, evidence: TeamEvidence | None) -> bool:
        return bool(
            evidence is not None
            and evidence.reliable
            and evidence.label != "unknown"
            and evidence.margin >= self._config.identity_minimum_margin
        )

    def _pair_has_usable_evidence(self, observation: _PairedObservation) -> bool:
        return self._is_usable(
            observation.observation_a.evidence
        ) and self._is_usable(observation.observation_b.evidence)

    def _is_reciprocal(
        self,
        observation: _PairedObservation,
        baseline_label_a: str,
        baseline_label_b: str,
    ) -> bool:
        if not self._pair_has_usable_evidence(observation):
            return False
        evidence_a = observation.observation_a.evidence
        evidence_b = observation.observation_b.evidence
        assert evidence_a is not None and evidence_b is not None
        return (
            evidence_a.label == baseline_label_b
            and evidence_b.label == baseline_label_a
        )

    def _resolve_with_events(self, track_id: int, frame_index: int) -> int:
        mapping: dict[int, int] = {track_id: track_id}
        for event in self._events:
            if event.effective_frame_index > frame_index:
                break
            mapping.setdefault(event.raw_track_a, event.raw_track_a)
            mapping.setdefault(event.raw_track_b, event.raw_track_b)
            mapping[event.raw_track_a], mapping[event.raw_track_b] = (
                mapping[event.raw_track_b],
                mapping[event.raw_track_a],
            )
        return mapping[track_id]


def _intersection_over_smaller_area(box_a: BoundingBox, box_b: BoundingBox) -> float:
    intersection_width = max(0.0, min(box_a.x2, box_b.x2) - max(box_a.x1, box_b.x1))
    intersection_height = max(0.0, min(box_a.y2, box_b.y2) - max(box_a.y1, box_b.y1))
    intersection = intersection_width * intersection_height
    if intersection <= 0.0:
        return 0.0
    smaller_area = min(box_a.width * box_a.height, box_b.width * box_b.height)
    return intersection / smaller_area if smaller_area > 0.0 else 0.0
