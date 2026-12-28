from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot

from football_vision.common.config import BallTrackingConfig
from football_vision.common.schemas import BoundingBox, Detection


@dataclass(slots=True)
class _BallState:
    center_x: float
    center_y: float
    velocity_x: float
    velocity_y: float
    timestamp_seconds: float


@dataclass(slots=True)
class _PendingBall:
    center_x: float
    center_y: float
    timestamp_seconds: float


@dataclass(slots=True)
class _StartupBall:
    center_x: float
    center_y: float
    timestamp_seconds: float
    count: int


@dataclass(slots=True)
class _Challenger:
    x: float
    y: float
    first_x: float
    first_y: float
    timestamp: float
    count: int


def _center(box: BoundingBox) -> tuple[float, float]:
    return ((box.x1 + box.x2) / 2.0, (box.y1 + box.y2) / 2.0)


def _intersection_over_union(first: BoundingBox, second: BoundingBox) -> float:
    intersection_width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    intersection_height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = intersection_width * intersection_height
    if intersection == 0.0:
        return 0.0
    union = first.width * first.height + second.width * second.height - intersection
    return intersection / union if union > 0.0 else 0.0


class BallTracker:
    """Associate at most one observed match ball without inventing missing positions.

    Generic multi-object trackers depend heavily on box overlap. That is a poor fit for
    a football that can move farther than its own 6-12 pixel width between frames. This
    tracker instead uses a short constant-velocity prediction and a reserved ID namespace.
    """

    def __init__(
        self,
        config: BallTrackingConfig,
        *,
        frame_width: int,
        frame_height: int,
    ) -> None:
        self._config = config
        self._frame_area = float(frame_width * frame_height)
        self._frame_diagonal = hypot(frame_width, frame_height)
        self._state: _BallState | None = None
        self._pending: _PendingBall | None = None
        self._startup: list[_StartupBall] = []
        self._challengers: list[_Challenger] = []
        self._identity_lost = False

    @property
    def name(self) -> str:
        return "single-ball-motion-v1"

    def reset(self) -> None:
        """Clear image-coordinate motion and tentative evidence at a camera cut."""
        self._state = None
        self._pending = None
        self._startup = []
        self._challengers = []
        self._identity_lost = self._config.require_explicit_reselection_after_loss

    def mark_unavailable(self) -> None:
        """Explicitly lose the active target; only seed_target can choose a replacement."""
        self.reset()
        self._identity_lost = True

    def _recover_challenger(
        self,
        candidates: list[Detection],
        selected: Detection | None,
        timestamp: float,
        people: list[Detection],
        allowed_ids: set[str] | None,
    ) -> Detection | None:
        """Opt-in moving alternative after four observations; never infer a position.

        A healthy confident continuation wins. Alternatives must be on-field,
        outside the old association gate, materially stronger than a weak foot
        continuation, and moving. Multiple equally strong alternatives abstain.
        This reduces but cannot eliminate switching to a moving spare ball.
        """
        if (
            not self._config.challenger_recovery_enabled
            or self._state is None
            or (
                selected is not None
                and (
                    selected.confidence >= self._config.high_confidence_start
                    or not self._is_in_player_foot_zone(selected, people)
                )
            )
        ):
            self._challengers = []
            return None
        previous, self._challengers = self._challengers, []
        confirmed = []
        gate = self._config.maximum_distance_ratio * self._frame_diagonal
        for d in sorted(candidates, key=lambda d: (-d.confidence, d.detection_id)):
            x, y = _center(d.bbox)
            if (
                d.confidence < self._config.high_confidence_start
                or (selected is not None and d.confidence < selected.confidence + 0.15)
                or (
                    self._config.require_on_field_start
                    and d.detection_id not in (allowed_ids or set())
                )
                or hypot(x - self._state.center_x, y - self._state.center_y) <= gate
            ):
                continue
            choices = []
            for i, old in enumerate(previous):
                dt = timestamp - old.timestamp
                distance = hypot(x - old.x, y - old.y)
                if 0 < dt <= self._config.startup_confirmation_max_gap_seconds and distance <= min(
                    gate, self._config.maximum_speed_ratio_per_second * self._frame_diagonal * dt
                ):
                    choices.append((distance, i))
            hypothesis = _Challenger(x, y, x, y, timestamp, 1)
            if choices:
                old = previous.pop(min(choices)[1])
                hypothesis = _Challenger(x, y, old.first_x, old.first_y, timestamp, old.count + 1)
            self._challengers.append(hypothesis)
            if hypothesis.count >= 4 and hypot(
                x - hypothesis.first_x, y - hypothesis.first_y
            ) >= max(3, d.bbox.width):
                confirmed.append(d)
        if confirmed and (
            len(confirmed) == 1 or confirmed[0].confidence - confirmed[1].confidence >= 0.1
        ):
            return confirmed[0]
        return None

    def _confirmed_starters(self, candidates: list[Detection], timestamp: float) -> list[Detection]:
        """Confirm observed candidates across consecutive calls; never emit a prediction.

        Keep competing hypotheses until one qualifies. Greedy nearest matching is
        one-to-one, so duplicate boxes in a frame cannot manufacture confirmation.
        """
        if self._config.startup_confirmation_frames == 1:
            self._startup = []
            return candidates
        previous = list(self._startup)
        self._startup = []
        confirmed = []
        for candidate in sorted(candidates, key=lambda d: (-d.confidence, d.detection_id)):
            x, y = _center(candidate.bbox)
            choices = []
            for index, old in enumerate(previous):
                gap = timestamp - old.timestamp_seconds
                distance = hypot(x - old.center_x, y - old.center_y)
                limit = min(
                    self._config.maximum_distance_ratio * self._frame_diagonal,
                    self._config.maximum_speed_ratio_per_second * self._frame_diagonal * gap,
                )
                if (
                    0 < gap <= self._config.startup_confirmation_max_gap_seconds
                    and distance <= limit
                ):
                    choices.append((distance, index))
            count = 1
            if choices:
                _, index = min(choices)
                count += previous.pop(index).count
            self._startup.append(_StartupBall(x, y, timestamp, count))
            if count >= self._config.startup_confirmation_frames:
                confirmed.append(candidate)
        return confirmed

    def seed_target(self, box: BoundingBox, *, timestamp_seconds: float) -> None:
        """Set an explicitly chosen target; this does not emit a model detection."""
        self.reset()
        x, y = _center(box)
        self._identity_lost = False
        self._state = _BallState(x, y, 0.0, 0.0, timestamp_seconds)

    def _valid_candidates(
        self,
        detections: list[Detection],
        participant_detections: list[Detection],
        timestamp_seconds: float,
    ) -> list[Detection]:
        candidates: list[Detection] = []
        for detection in detections:
            if detection.label != self._config.label:
                continue
            if detection.role == "spare_ball":
                continue
            box = detection.bbox
            aspect_ratio = box.width / box.height
            if detection.confidence < self._config.minimum_confidence:
                continue
            if box.width * box.height / self._frame_area > self._config.maximum_area_ratio:
                continue
            if not (
                self._config.minimum_aspect_ratio
                <= aspect_ratio
                <= self._config.maximum_aspect_ratio
            ):
                continue
            center_x, center_y = _center(box)
            overlaps_player = any(
                participant.bbox.x1 <= center_x <= participant.bbox.x2
                and participant.bbox.y1 <= center_y <= participant.bbox.y2
                and (center_y - participant.bbox.y1) / participant.bbox.height
                <= self._config.player_overlap_upper_body_fraction
                for participant in participant_detections
            )
            if (
                overlaps_player
                and detection.confidence < self._config.low_confidence_player_overlap_threshold
            ):
                # A weak, partly occluded observation may CONTINUE an established
                # target, never start one. Tight residual/size gates prevent a
                # blanket relaxation around heads and keeper gloves.
                state = self._state
                gap = timestamp_seconds - state.timestamp_seconds if state else 0.0
                close_continuation = False
                if self._config.occlusion_continuation_enabled and state and (
                    0 < gap <= min(0.12, self._config.tentative_reacquisition_gap_seconds)
                ):
                    residual = hypot(
                        center_x - state.center_x - state.velocity_x * gap,
                        center_y - state.center_y - state.velocity_y * gap,
                    )
                    close_continuation = residual <= min(
                        max(3.0, min(box.width, box.height)),
                        0.005 * self._frame_diagonal,
                    )
                if not close_continuation:
                    continue
            candidates.append(detection)

        kept: list[Detection] = []
        for candidate in sorted(candidates, key=lambda item: item.confidence, reverse=True):
            if all(
                _intersection_over_union(candidate.bbox, accepted.bbox)
                <= self._config.nms_iou_threshold
                for accepted in kept
            ):
                kept.append(candidate)
        return kept

    def _is_in_player_foot_zone(
        self,
        detection: Detection,
        participant_detections: list[Detection],
    ) -> bool:
        center_x, center_y = _center(detection.bbox)
        return any(
            participant.bbox.x1 <= center_x <= participant.bbox.x2
            and participant.bbox.y1 <= center_y <= participant.bbox.y2
            and (center_y - participant.bbox.y1) / participant.bbox.height
            > self._config.player_overlap_upper_body_fraction
            for participant in participant_detections
        )

    def update(
        self,
        detections: list[Detection],
        *,
        timestamp_seconds: float,
        participant_detections: list[Detection] | None = None,
        allowed_start_ids: set[str] | None = None,
        allowed_tracking_ids: set[str] | None = None,
        spare_ball_boxes: list[BoundingBox] | None = None,
    ) -> list[Detection]:
        # A pitch boundary applies to every observation, not only the first one.
        # Filter before non-max suppression, or a confident spare ball can also
        # suppress the real in-field observation before association begins.
        if self._identity_lost:
            return []
        # Frame-local boxes only: never carry image coordinates over camera motion.
        if spare_ball_boxes:
            detections = [d for d in detections if not any(
                _intersection_over_union(d.bbox, spare) >= 0.3
                for spare in spare_ball_boxes
            )]
        if allowed_tracking_ids is not None:
            detections = [
                detection for detection in detections
                if detection.detection_id in allowed_tracking_ids
            ]
        candidates = self._valid_candidates(
            detections,
            participant_detections or [],
            timestamp_seconds,
        )

        if self._state is not None:
            gap = timestamp_seconds - self._state.timestamp_seconds
            if gap < 0.0 or gap > self._config.maximum_gap_seconds:
                if self._config.require_explicit_reselection_after_loss:
                    self.mark_unavailable()
                    return []
                self._state = None
                self._pending = None
                self._challengers = []
            elif gap > self._config.tentative_reacquisition_gap_seconds:
                candidates = [
                    candidate
                    for candidate in candidates
                    if candidate.confidence
                    >= self._config.foot_zone_reacquisition_minimum_confidence
                    or not self._is_in_player_foot_zone(candidate, participant_detections or [])
                ]
        if (
            self._pending is not None
            and timestamp_seconds - self._pending.timestamp_seconds
            > self._config.tentative_confirmation_window_seconds
        ):
            self._pending = None

        if not candidates:
            self._startup = []
            self._challengers = []
            return []

        selected: Detection | None = None
        if self._state is None:
            starters = [
                candidate
                for candidate in candidates
                if candidate.confidence >= self._config.high_confidence_start
                and (
                    not self._config.require_on_field_start
                    or candidate.detection_id in (allowed_start_ids or set())
                )
            ]
            starters = self._confirmed_starters(starters, timestamp_seconds)
            if starters:
                selected = max(starters, key=lambda item: item.confidence)
        else:
            gap = max(timestamp_seconds - self._state.timestamp_seconds, 1e-6)
            predicted_x = self._state.center_x + self._state.velocity_x * gap
            predicted_y = self._state.center_y + self._state.velocity_y * gap
            maximum_prediction_error = self._config.maximum_distance_ratio * self._frame_diagonal
            maximum_displacement = (
                self._config.maximum_speed_ratio_per_second * self._frame_diagonal * gap
            )
            scored: list[tuple[float, Detection]] = []
            for candidate in candidates:
                center_x, center_y = _center(candidate.bbox)
                prediction_error = hypot(center_x - predicted_x, center_y - predicted_y)
                displacement = hypot(
                    center_x - self._state.center_x,
                    center_y - self._state.center_y,
                )
                if prediction_error > maximum_prediction_error:
                    continue
                if displacement > maximum_displacement:
                    continue
                motion_score = 1.0 - prediction_error / maximum_prediction_error
                score = (
                    self._config.motion_weight * motion_score
                    + (1.0 - self._config.motion_weight) * candidate.confidence
                )
                scored.append((score, candidate))
            if scored:
                selected = max(scored, key=lambda item: item[0])[1]

        challenger = self._recover_challenger(
            candidates, selected, timestamp_seconds, participant_detections or [], allowed_start_ids
        )
        if challenger is not None:
            selected = challenger
            self._state = None
            self._pending = None
            self._challengers = []
        if selected is None:
            return []

        center_x, center_y = _center(selected.bbox)
        if (
            self._state is not None
            and timestamp_seconds - self._state.timestamp_seconds
            > self._config.tentative_reacquisition_gap_seconds
            and selected.confidence < self._config.high_confidence_start
        ):
            pending_gap = (
                timestamp_seconds - self._pending.timestamp_seconds
                if self._pending is not None
                else None
            )
            pending_displacement = (
                hypot(
                    center_x - self._pending.center_x,
                    center_y - self._pending.center_y,
                )
                if self._pending is not None
                else None
            )
            pending_is_confirmed = (
                pending_gap is not None
                and 0.0 < pending_gap <= self._config.tentative_confirmation_window_seconds
                and pending_displacement is not None
                and pending_displacement
                <= self._config.maximum_speed_ratio_per_second * self._frame_diagonal * pending_gap
            )
            if not pending_is_confirmed:
                self._pending = _PendingBall(
                    center_x=center_x,
                    center_y=center_y,
                    timestamp_seconds=timestamp_seconds,
                )
                return []
        self._pending = None
        self._startup = []

        if self._state is None:
            velocity_x = 0.0
            velocity_y = 0.0
        else:
            gap = max(timestamp_seconds - self._state.timestamp_seconds, 1e-6)
            measured_velocity_x = (center_x - self._state.center_x) / gap
            measured_velocity_y = (center_y - self._state.center_y) / gap
            velocity_x = 0.35 * measured_velocity_x + 0.65 * self._state.velocity_x
            velocity_y = 0.35 * measured_velocity_y + 0.65 * self._state.velocity_y
        self._state = _BallState(
            center_x=center_x,
            center_y=center_y,
            velocity_x=velocity_x,
            velocity_y=velocity_y,
            timestamp_seconds=timestamp_seconds,
        )
        return [replace(selected, track_id=self._config.track_id_offset, role="ball")]
