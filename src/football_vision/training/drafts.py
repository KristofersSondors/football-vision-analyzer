from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from football_vision.training.dataset import validate_coco_file

DRAFT_SCHEMA_VERSION = "1.0"
DRAFT_GENERATOR_VERSION = "1.1"


@dataclass(frozen=True)
class BallDraftConfig:
    """Conservative settings for temporal ball-review suggestions."""

    anchor_score: float = 0.75
    dominant_anchor_score_margin: float | None = None
    excluded_track_seed_annotation_ids: tuple[int, ...] = ()
    forced_proposal_annotation_ids: tuple[int, ...] = ()
    forced_no_box_image_ids: tuple[int, ...] = ()
    minimum_temporal_proposal_score: float = 0.20
    minimum_temporal_support: float = 0.90
    maximum_sequence_gap_seconds: float = 1.0
    maximum_interpolation_frames: int = 0
    maximum_interpolation_span_seconds: float = 0.75
    minimum_interpolation_confidence: float = 0.34
    motion_weight: float = 0.72
    velocity_weight: float = 0.34
    size_weight: float = 0.12
    appearance_weight: float = 0.08
    selection_change_penalty: float = 0.12

    def validate(self) -> None:
        for field in (
            "anchor_score",
            "minimum_temporal_proposal_score",
            "minimum_temporal_support",
            "minimum_interpolation_confidence",
        ):
            value = getattr(self, field)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{field} must be between zero and one")
        if self.dominant_anchor_score_margin is not None:
            margin = self.dominant_anchor_score_margin
            if (
                not isinstance(margin, (int, float))
                or isinstance(margin, bool)
                or not math.isfinite(margin)
                or not 0.0 <= margin <= 1.0
            ):
                raise ValueError(
                    "dominant_anchor_score_margin must be between zero and one"
                )
        for field in (
            "excluded_track_seed_annotation_ids",
            "forced_proposal_annotation_ids",
            "forced_no_box_image_ids",
        ):
            identifiers = getattr(self, field)
            if not isinstance(identifiers, tuple) or any(
                not isinstance(identifier, int)
                or isinstance(identifier, bool)
                or identifier <= 0
                for identifier in identifiers
            ):
                raise ValueError(f"{field} must be a tuple of positive integers")
            if len(set(identifiers)) != len(identifiers):
                raise ValueError(f"{field} IDs must be unique")
        if self.maximum_sequence_gap_seconds <= 0:
            raise ValueError("maximum_sequence_gap_seconds must be positive")
        if self.maximum_interpolation_frames < 0:
            raise ValueError("maximum_interpolation_frames cannot be negative")
        if self.maximum_interpolation_span_seconds <= 0:
            raise ValueError("maximum_interpolation_span_seconds must be positive")
        for field in (
            "motion_weight",
            "velocity_weight",
            "size_weight",
            "appearance_weight",
            "selection_change_penalty",
        ):
            if getattr(self, field) < 0:
                raise ValueError(f"{field} cannot be negative")


@dataclass(frozen=True)
class _Frame:
    image_id: int
    timestamp: float
    width: int
    height: int
    image_path: Path
    selection_ids: tuple[str, ...]


@dataclass(frozen=True)
class _PatchMeasurement:
    descriptor: tuple[float, ...]
    sharpness: float
    appearance_quality: float


@dataclass(frozen=True)
class _Candidate:
    annotation_id: int
    bbox: tuple[float, float, float, float]
    score: float
    effective_score: float
    center: tuple[float, float]
    area: float
    patch: _PatchMeasurement


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


def _finite_float(value: object, *, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
    ):
        raise ValueError(f"{field} must be a finite number")
    return float(value)


def _validate_bbox(value: object, frame: _Frame) -> tuple[float, float, float, float]:
    if not isinstance(value, list) or len(value) != 4:
        raise ValueError("Every ball proposal needs a COCO bbox")
    x, y, width, height = (
        _finite_float(item, field="proposal bbox coordinate") for item in value
    )
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("Every ball proposal bbox must have positive in-image dimensions")
    if x + width > frame.width + 1e-6 or y + height > frame.height + 1e-6:
        raise ValueError("A ball proposal bbox extends outside its image")
    return x, y, width, height


def _load_frame_image(frame: _Frame) -> np.ndarray:
    image = cv2.imread(str(frame.image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read review image: {frame.image_path}")
    if image.shape[1] != frame.width or image.shape[0] != frame.height:
        raise ValueError(f"Review image dimensions do not match metadata: {frame.image_path}")
    return image


def _patch_measurement(
    image: np.ndarray, bbox: tuple[float, float, float, float]
) -> _PatchMeasurement:
    image_height, image_width = image.shape[:2]
    x, y, width, height = bbox
    padding_x = max(3.0, width * 0.55)
    padding_y = max(3.0, height * 0.55)
    x1 = max(0, math.floor(x - padding_x))
    y1 = max(0, math.floor(y - padding_y))
    x2 = min(image_width, math.ceil(x + width + padding_x))
    y2 = min(image_height, math.ceil(y + height + padding_y))
    patch = image[y1:y2, x1:x2]
    if patch.size == 0:
        return _PatchMeasurement((0.0,) * 48, 0.0, 0.0)

    resized = cv2.resize(patch, (24, 24), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    colour_hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256])
    gray_hist = cv2.calcHist([gray], [0], None, [16], [0, 256])
    descriptor_array = np.concatenate((colour_hist.ravel(), gray_hist.ravel())).astype(
        np.float64
    )
    descriptor_sum = float(descriptor_array.sum())
    if descriptor_sum > 0:
        descriptor_array /= descriptor_sum

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    inner_x1 = max(0, math.floor(x))
    inner_y1 = max(0, math.floor(y))
    inner_x2 = min(image_width, math.ceil(x + width))
    inner_y2 = min(image_height, math.ceil(y + height))
    inner = image[inner_y1:inner_y2, inner_x1:inner_x2]
    inner_luma = float(cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY).mean()) if inner.size else 0.0

    patch_hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    green_mask = (
        (patch_hsv[:, :, 0] >= 28)
        & (patch_hsv[:, :, 0] <= 95)
        & (patch_hsv[:, :, 1] >= 35)
        & (patch_hsv[:, :, 2] >= 25)
    )
    green_context = float(green_mask.mean())
    patch_luma = float(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean())
    contrast = _clamp(abs(inner_luma - patch_luma) / 70.0)
    aspect = width / height
    shape_quality = math.exp(-abs(math.log(max(aspect, 1e-6))) / 1.3)
    appearance_quality = _clamp(
        0.42 * shape_quality + 0.34 * green_context + 0.24 * contrast
    )
    return _PatchMeasurement(
        descriptor=tuple(float(item) for item in descriptor_array),
        sharpness=sharpness,
        appearance_quality=appearance_quality,
    )


def _descriptor_similarity(left: _PatchMeasurement, right: _PatchMeasurement) -> float:
    # Histogram intersection is deliberately a weak signal: the ball can blur or rotate.
    return _clamp(sum(min(a, b) for a, b in zip(left.descriptor, right.descriptor, strict=True)))


def _spatial_quality(frame: _Frame, bbox: tuple[float, float, float, float]) -> float:
    _, y, width, height = bbox
    center_y = y + height / 2.0
    vertical = center_y / frame.height
    if vertical < 0.10:
        vertical_quality = 0.05
    elif vertical < 0.23:
        vertical_quality = 0.45
    else:
        vertical_quality = 1.0
    relative_side = max(width / frame.width, height / frame.height)
    size_quality = 1.0 if 0.001 <= relative_side <= 0.09 else 0.35
    return 0.72 * vertical_quality + 0.28 * size_quality


def _build_candidates(
    frame: _Frame, image: np.ndarray, annotations: list[dict[str, Any]]
) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    for annotation in sorted(annotations, key=lambda item: int(item["id"])):
        annotation_id = annotation.get("id")
        if not isinstance(annotation_id, int) or isinstance(annotation_id, bool):
            raise TypeError("Every proposal needs a unique integer ID")
        if not str(annotation.get("proposal_status", "")).startswith("unreviewed_"):
            raise ValueError("Temporal drafts accept only explicitly unreviewed proposals")
        score = _finite_float(annotation.get("score"), field="proposal score")
        if not 0.0 <= score <= 1.0:
            raise ValueError("Proposal scores must be between zero and one")
        bbox = _validate_bbox(annotation.get("bbox"), frame)
        patch = _patch_measurement(image, bbox)
        spatial = _spatial_quality(frame, bbox)
        effective_score = _clamp(
            0.82 * score + 0.10 * patch.appearance_quality + 0.08 * spatial,
            0.01,
            0.99,
        )
        x, y, width, height = bbox
        candidates.append(
            _Candidate(
                annotation_id=annotation_id,
                bbox=bbox,
                score=score,
                effective_score=effective_score,
                center=(x + width / 2.0, y + height / 2.0),
                area=width * height,
                patch=patch,
            )
        )
    return candidates


def _motion_quality(
    previous: _Candidate, current: _Candidate, previous_frame: _Frame, frame: _Frame
) -> float:
    diagonal = math.hypot(frame.width, frame.height)
    elapsed = max(frame.timestamp - previous_frame.timestamp, 1e-3)
    distance = math.dist(previous.center, current.center)
    tolerance = diagonal * (0.035 + 0.70 * elapsed)
    return math.exp(-0.5 * (distance / max(tolerance, 1.0)) ** 2)


def _velocity_quality(
    older: _Candidate,
    previous: _Candidate,
    current: _Candidate,
    older_frame: _Frame,
    previous_frame: _Frame,
    frame: _Frame,
) -> float:
    previous_elapsed = previous_frame.timestamp - older_frame.timestamp
    elapsed = frame.timestamp - previous_frame.timestamp
    if previous_elapsed <= 0 or elapsed <= 0:
        return 0.5
    velocity_x = (previous.center[0] - older.center[0]) / previous_elapsed
    velocity_y = (previous.center[1] - older.center[1]) / previous_elapsed
    predicted = (
        previous.center[0] + velocity_x * elapsed,
        previous.center[1] + velocity_y * elapsed,
    )
    residual = math.dist(predicted, current.center)
    diagonal = math.hypot(frame.width, frame.height)
    tolerance = diagonal * (0.055 + 0.55 * elapsed)
    return math.exp(-0.5 * (residual / max(tolerance, 1.0)) ** 2)


def _unary_score(candidate: _Candidate | None, candidates: list[_Candidate]) -> float:
    if candidate is None:
        maximum = max((item.effective_score for item in candidates), default=0.0)
        return math.log(max(1.0 - maximum, 0.015))
    return math.log(max(candidate.effective_score, 0.015))


def _transition_score(
    older: _Candidate | None,
    previous: _Candidate | None,
    current: _Candidate | None,
    older_frame: _Frame | None,
    previous_frame: _Frame | None,
    frame: _Frame,
    config: BallDraftConfig,
) -> float:
    if previous is None and current is None:
        return 0.0
    if previous is None or current is None:
        return -config.selection_change_penalty
    if previous_frame is None:
        return 0.0

    motion = _motion_quality(previous, current, previous_frame, frame)
    size = math.exp(-abs(math.log(max(current.area / previous.area, 1e-6))))
    appearance = _descriptor_similarity(previous.patch, current.patch)
    score = (
        config.motion_weight * (2.0 * motion - 1.0)
        + config.size_weight * (2.0 * size - 1.0)
        + config.appearance_weight * (2.0 * appearance - 1.0)
    )
    if older is not None and older_frame is not None:
        velocity = _velocity_quality(
            older,
            previous,
            current,
            older_frame,
            previous_frame,
            frame,
        )
        score += config.velocity_weight * (2.0 * velocity - 1.0)
    return score


def _solve_sequence(
    frames: list[_Frame],
    candidates_by_frame: list[list[_Candidate]],
    config: BallDraftConfig,
    *,
    forced_annotation_ids: dict[int, int] | None = None,
) -> list[_Candidate | None]:
    if not frames:
        return []
    forced = forced_annotation_ids or {}
    choices: list[list[int]] = []
    for frame, candidates in zip(frames, candidates_by_frame, strict=True):
        forced_id = forced.get(frame.image_id)
        if forced_id is None:
            choices.append([*range(len(candidates)), -1])
            continue
        matching = [
            index
            for index, candidate in enumerate(candidates)
            if candidate.annotation_id == forced_id
        ]
        if len(matching) != 1:
            raise ValueError(
                f"Forced annotation {forced_id} is not a proposal for image {frame.image_id}"
            )
        choices.append(matching)

    def candidate_at(frame_index: int, choice: int) -> _Candidate | None:
        return None if choice == -1 else candidates_by_frame[frame_index][choice]

    # State is (choice at i-1, choice at i); older histories with the same state collapse.
    states: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
    for choice in choices[0]:
        candidate = candidate_at(0, choice)
        states[(-1, choice)] = (
            _unary_score(candidate, candidates_by_frame[0]),
            (choice,),
        )

    for index in range(1, len(frames)):
        updated: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
        for (older_choice, previous_choice), (path_score, path) in states.items():
            older = candidate_at(index - 2, older_choice) if index >= 2 else None
            previous = candidate_at(index - 1, previous_choice)
            for current_choice in choices[index]:
                current = candidate_at(index, current_choice)
                score = path_score + _unary_score(current, candidates_by_frame[index])
                score += _transition_score(
                    older,
                    previous,
                    current,
                    frames[index - 2] if index >= 2 else None,
                    frames[index - 1],
                    frames[index],
                    config,
                )
                key = (previous_choice, current_choice)
                existing = updated.get(key)
                candidate_path = (*path, current_choice)
                if existing is None or score > existing[0] + 1e-12:
                    updated[key] = (score, candidate_path)
        states = updated

    _, best_path = max(states.values(), key=lambda item: item[0])
    return [candidate_at(index, choice) for index, choice in enumerate(best_path)]


def _same_sequence(previous: _Frame, current: _Frame, config: BallDraftConfig) -> bool:
    elapsed = current.timestamp - previous.timestamp
    if elapsed <= 0 or elapsed > config.maximum_sequence_gap_seconds:
        return False
    if previous.selection_ids and current.selection_ids:
        return previous.selection_ids == current.selection_ids
    return True


def _sequence_ranges(frames: list[_Frame], config: BallDraftConfig) -> list[tuple[int, int]]:
    starts = [0]
    for index in range(1, len(frames)):
        if not _same_sequence(frames[index - 1], frames[index], config):
            starts.append(index)
    starts.append(len(frames))
    return list(pairwise(starts))


def _excluded_track_annotation_ids(
    frames: list[_Frame],
    candidates_by_frame: list[list[_Candidate]],
    ranges: list[tuple[int, int]],
    config: BallDraftConfig,
) -> set[int]:
    """Propagate explicit spare/distractor seeds without crossing sequence boundaries."""

    seed_ids = config.excluded_track_seed_annotation_ids
    if not seed_ids:
        return set()
    locations: dict[int, tuple[int, _Candidate]] = {}
    for index, candidates in enumerate(candidates_by_frame):
        for candidate in candidates:
            locations[candidate.annotation_id] = (index, candidate)
    missing = sorted(set(seed_ids).difference(locations))
    if missing:
        formatted = ", ".join(str(seed) for seed in missing)
        raise ValueError(f"Excluded track seed annotations do not exist: {formatted}")

    range_by_index: dict[int, tuple[int, int]] = {}
    for start, end in ranges:
        for index in range(start, end):
            range_by_index[index] = (start, end)

    excluded: set[int] = set()
    for seed_id in seed_ids:
        seed_index, seed = locations[seed_id]
        sequence_range = range_by_index.get(seed_index)
        if sequence_range is None:
            raise ValueError(
                f"Excluded track seed annotation {seed_id} is outside every sequence"
            )
        start, end = sequence_range
        excluded.add(seed.annotation_id)
        for step, stop in ((-1, start - 1), (1, end)):
            current_index = seed_index
            current = seed
            neighbor_index = current_index + step
            while neighbor_index != stop:
                supported: list[tuple[float, _Candidate]] = []
                for candidate in candidates_by_frame[neighbor_index]:
                    support = (
                        _pair_support(
                            candidate,
                            current,
                            frames[neighbor_index],
                            frames[current_index],
                        )
                        if step < 0
                        else _pair_support(
                            current,
                            candidate,
                            frames[current_index],
                            frames[neighbor_index],
                        )
                    )
                    if support >= config.minimum_temporal_support:
                        supported.append((support, candidate))
                if not supported:
                    break
                _, current = max(
                    supported,
                    key=lambda item: (
                        item[0],
                        item[1].score,
                        item[1].effective_score,
                        -item[1].annotation_id,
                    ),
                )
                excluded.add(current.annotation_id)
                current_index = neighbor_index
                neighbor_index += step
    return excluded


def _resolve_forced_draft_curations(
    frames: list[_Frame],
    candidates_by_frame: list[list[_Candidate]],
    excluded_track_annotation_ids: set[int],
    config: BallDraftConfig,
) -> tuple[dict[int, _Candidate], set[int]]:
    """Validate exact final proposal/no-box overrides against this source batch."""

    known_image_ids = {frame.image_id for frame in frames}
    forced_no_box_image_ids = set(config.forced_no_box_image_ids)
    missing_images = sorted(forced_no_box_image_ids.difference(known_image_ids))
    if missing_images:
        formatted = ", ".join(str(image_id) for image_id in missing_images)
        raise ValueError(f"Forced no-box images do not exist: {formatted}")

    locations: dict[int, tuple[int, _Candidate]] = {}
    for frame, candidates in zip(frames, candidates_by_frame, strict=True):
        for candidate in candidates:
            locations[candidate.annotation_id] = (frame.image_id, candidate)
    missing_proposals = sorted(
        set(config.forced_proposal_annotation_ids).difference(locations)
    )
    if missing_proposals:
        formatted = ", ".join(str(annotation_id) for annotation_id in missing_proposals)
        raise ValueError(f"Forced proposal annotations do not exist: {formatted}")
    excluded_proposals = sorted(
        set(config.forced_proposal_annotation_ids).intersection(
            excluded_track_annotation_ids
        )
    )
    if excluded_proposals:
        formatted = ", ".join(str(annotation_id) for annotation_id in excluded_proposals)
        raise ValueError(f"Forced proposals are on excluded tracks: {formatted}")

    forced_proposals_by_image: dict[int, _Candidate] = {}
    for annotation_id in config.forced_proposal_annotation_ids:
        image_id, candidate = locations[annotation_id]
        if image_id in forced_proposals_by_image:
            raise ValueError(f"Multiple forced proposals belong to image {image_id}")
        forced_proposals_by_image[image_id] = candidate
    overlap = sorted(forced_no_box_image_ids.intersection(forced_proposals_by_image))
    if overlap:
        formatted = ", ".join(str(image_id) for image_id in overlap)
        raise ValueError(f"Images cannot force both a proposal and no box: {formatted}")
    return forced_proposals_by_image, forced_no_box_image_ids


def _highest_score_anchor(
    candidates: list[_Candidate], config: BallDraftConfig
) -> _Candidate | None:
    return max(
        (candidate for candidate in candidates if candidate.score >= config.anchor_score),
        key=lambda candidate: (
            candidate.score,
            candidate.effective_score,
            -candidate.annotation_id,
        ),
        default=None,
    )


def _supported_dominant_anchor_locks(
    frames: list[_Frame],
    candidates_by_frame: list[list[_Candidate]],
    selected: list[_Candidate | None],
    ranges: list[tuple[int, int]],
    config: BallDraftConfig,
) -> dict[int, int]:
    """Find stronger rival anchors that are coherent on both adjacent frames."""

    margin = config.dominant_anchor_score_margin
    if margin is None:
        return {}
    highest_anchors = [
        _highest_score_anchor(candidates, config) for candidates in candidates_by_frame
    ]
    locks: dict[int, int] = {}
    for start, end in ranges:
        for index in range(start + 1, end - 1):
            current = selected[index]
            dominant = highest_anchors[index]
            left = highest_anchors[index - 1]
            right = highest_anchors[index + 1]
            if (
                current is None
                or current.score < config.anchor_score
                or dominant is None
                or dominant.annotation_id == current.annotation_id
                or dominant.score - current.score <= margin
                or left is None
                or right is None
            ):
                continue
            if (
                _pair_support(left, dominant, frames[index - 1], frames[index])
                >= config.minimum_temporal_support
                and _pair_support(dominant, right, frames[index], frames[index + 1])
                >= config.minimum_temporal_support
            ):
                locks[frames[index].image_id] = dominant.annotation_id
    return locks


def _enforce_anchors_and_prune_low_confidence(
    frames: list[_Frame],
    candidates_by_frame: list[list[_Candidate]],
    selected: list[_Candidate | None],
    ranges: list[tuple[int, int]],
    config: BallDraftConfig,
) -> None:
    """Keep calibrated anchors and admit lower scores only along an anchored track."""

    for index, candidates in enumerate(candidates_by_frame):
        anchors = [candidate for candidate in candidates if candidate.score >= config.anchor_score]
        if anchors and (selected[index] is None or selected[index].score < config.anchor_score):
            selected[index] = max(
                anchors,
                key=lambda candidate: (candidate.effective_score, -candidate.annotation_id),
            )

    for start, end in ranges:
        reachable = {
            index
            for index in range(start, end)
            if selected[index] is not None and selected[index].score >= config.anchor_score
        }
        changed = True
        while changed:
            changed = False
            for index in range(start, end):
                if index in reachable:
                    continue
                supported: list[tuple[float, _Candidate]] = []
                for candidate in candidates_by_frame[index]:
                    if not (
                        config.minimum_temporal_proposal_score
                        <= candidate.score
                        < config.anchor_score
                    ):
                        continue
                    for neighbor_index in (index - 1, index + 1):
                        if neighbor_index not in reachable or not (start <= neighbor_index < end):
                            continue
                        neighbor = selected[neighbor_index]
                        if neighbor is None:
                            continue
                        support = (
                            _pair_support(
                                neighbor,
                                candidate,
                                frames[neighbor_index],
                                frames[index],
                            )
                            if neighbor_index < index
                            else _pair_support(
                                candidate,
                                neighbor,
                                frames[index],
                                frames[neighbor_index],
                            )
                        )
                        if support >= config.minimum_temporal_support:
                            supported.append(
                                (support + 0.18 * candidate.effective_score, candidate)
                            )
                if supported:
                    selected[index] = max(
                        supported,
                        key=lambda item: (item[0], -item[1].annotation_id),
                    )[1]
                    reachable.add(index)
                    changed = True
        for index in range(start, end):
            candidate = selected[index]
            if (
                candidate is not None
                and candidate.score < config.anchor_score
                and index not in reachable
            ):
                selected[index] = None


def _prune_weak_temporal_selections(
    frames: list[_Frame],
    selected: list[_Candidate | None],
    ranges: list[tuple[int, int]],
    config: BallDraftConfig,
) -> None:
    """Apply the high-precision gate measured on the untouched validation match."""

    for start, end in ranges:
        while True:
            rejected: list[int] = []
            for index in range(start, end):
                candidate = selected[index]
                if candidate is None or candidate.score >= config.anchor_score:
                    continue
                support = _temporal_support(index, frames, selected, start, end)
                if (
                    candidate.score < config.minimum_temporal_proposal_score
                    or support < config.minimum_temporal_support
                ):
                    rejected.append(index)
            if not rejected:
                break
            for index in rejected:
                selected[index] = None


def _pair_support(
    left: _Candidate, right: _Candidate, left_frame: _Frame, right_frame: _Frame
) -> float:
    motion = _motion_quality(left, right, left_frame, right_frame)
    size = math.exp(-abs(math.log(max(right.area / left.area, 1e-6))))
    appearance = _descriptor_similarity(left.patch, right.patch)
    return _clamp(0.68 * motion + 0.20 * size + 0.12 * appearance)


def _temporal_support(
    index: int,
    frames: list[_Frame],
    selected: list[_Candidate | None],
    sequence_start: int,
    sequence_end: int,
) -> float:
    current = selected[index]
    if current is None:
        return 0.0
    supports: list[float] = []
    if index > sequence_start and selected[index - 1] is not None:
        supports.append(
            _pair_support(selected[index - 1], current, frames[index - 1], frames[index])
        )
    if index + 1 < sequence_end and selected[index + 1] is not None:
        supports.append(
            _pair_support(current, selected[index + 1], frames[index], frames[index + 1])
        )
    return sum(supports) / len(supports) if supports else 0.35


def _screen_speed(
    index: int, frames: list[_Frame], selected: list[_Candidate | None]
) -> float | None:
    current = selected[index]
    if current is None:
        return None
    values: list[float] = []
    for neighbor_index in (index - 1, index + 1):
        if 0 <= neighbor_index < len(selected) and selected[neighbor_index] is not None:
            elapsed = abs(frames[neighbor_index].timestamp - frames[index].timestamp)
            if 0 < elapsed <= 1.0:
                values.append(math.dist(current.center, selected[neighbor_index].center) / elapsed)
    return sum(values) / len(values) if values else None


def _is_stationary(
    index: int,
    frames: list[_Frame],
    selected: list[_Candidate | None],
    sequence_start: int,
    sequence_end: int,
) -> bool:
    if index - 2 < sequence_start or index + 2 >= sequence_end:
        return False
    window = selected[index - 2 : index + 3]
    if any(candidate is None for candidate in window):
        return False
    centers = [candidate.center for candidate in window if candidate is not None]
    span = max(
        math.dist(centers[left], centers[right])
        for left in range(len(centers))
        for right in range(left + 1, len(centers))
    )
    elapsed = frames[index + 2].timestamp - frames[index - 2].timestamp
    return elapsed > 0 and span <= 4.0 and span / elapsed <= 6.0


def _direct_visibility(
    index: int,
    frames: list[_Frame],
    selected: list[_Candidate | None],
    sequence_start: int,
    sequence_end: int,
) -> str:
    candidate = selected[index]
    if candidate is None:  # pragma: no cover - guarded by caller
        raise ValueError("A direct visibility decision needs a selected candidate")
    x, y, width, height = candidate.bbox
    frame = frames[index]
    edge_margin = 1.5
    if (
        x <= edge_margin
        or y <= edge_margin
        or x + width >= frame.width - edge_margin
        or y + height >= frame.height - edge_margin
    ):
        return "visible_partial"
    if _is_stationary(index, frames, selected, sequence_start, sequence_end):
        return "visible_stationary"
    aspect = width / height
    maximum_aspect = max(aspect, 1.0 / aspect)
    # Calibrated on the held-out 1920x1080 validation match. Keep a small-image
    # floor so thumbnails and unit fixtures do not classify every box as blurred.
    scaled_blur_area = max(150.0, 1300.0 * frame.width * frame.height / (1920 * 1080))
    return (
        "visible_blurred"
        if candidate.area >= scaled_blur_area or maximum_aspect >= 1.6
        else "visible_clear"
    )


def _round_bbox(bbox: tuple[float, float, float, float]) -> list[float]:
    return [round(float(value), 3) for value in bbox]


def _interpolate_bbox(
    left: _Candidate, right: _Candidate, fraction: float
) -> tuple[float, float, float, float]:
    return tuple(
        left.bbox[position] + fraction * (right.bbox[position] - left.bbox[position])
        for position in range(4)
    )  # type: ignore[return-value]


def _bbox_inside(frame: _Frame, bbox: tuple[float, float, float, float]) -> bool:
    x, y, width, height = bbox
    return (
        x >= 0
        and y >= 0
        and width > 0
        and height > 0
        and x + width <= frame.width
        and y + height <= frame.height
    )


def _add_interpolated_drafts(
    drafts: dict[str, dict[str, Any]],
    frames: list[_Frame],
    selected: list[_Candidate | None],
    sequence_start: int,
    sequence_end: int,
    config: BallDraftConfig,
    *,
    protected_no_box_image_ids: set[int] | None = None,
) -> int:
    protected_no_box = protected_no_box_image_ids or set()
    interpolation_count = 0
    index = sequence_start
    while index < sequence_end:
        if selected[index] is not None:
            index += 1
            continue
        missing_start = index
        while index < sequence_end and selected[index] is None:
            index += 1
        missing_end = index
        missing_count = missing_end - missing_start
        left_index = missing_start - 1
        right_index = missing_end
        if (
            missing_count > config.maximum_interpolation_frames
            or left_index < sequence_start
            or right_index >= sequence_end
        ):
            continue
        left = selected[left_index]
        right = selected[right_index]
        if left is None or right is None:  # Defensive; bounds above imply direct choices.
            continue
        span = frames[right_index].timestamp - frames[left_index].timestamp
        diagonal = math.hypot(frames[left_index].width, frames[left_index].height)
        if span <= 0 or span > config.maximum_interpolation_span_seconds:
            continue
        if math.dist(left.center, right.center) / span > diagonal * 0.85:
            continue
        if max(left.area / right.area, right.area / left.area) > 2.6:
            continue

        endpoint_support = _pair_support(
            left, right, frames[left_index], frames[right_index]
        )
        for target_index in range(missing_start, missing_end):
            if frames[target_index].image_id in protected_no_box:
                continue
            fraction = (
                frames[target_index].timestamp - frames[left_index].timestamp
            ) / span
            bbox = _interpolate_bbox(left, right, fraction)
            if not _bbox_inside(frames[target_index], bbox):
                continue
            # Interpolation is rare; reload only its target instead of retaining all
            # full-resolution frames (hundreds of frames would otherwise consume GBs).
            patch = _patch_measurement(_load_frame_image(frames[target_index]), bbox)
            appearance = 0.5 * (
                _descriptor_similarity(left.patch, patch)
                + _descriptor_similarity(patch, right.patch)
            )
            confidence = _clamp(
                min(left.score, right.score)
                * (0.44 + 0.24 * endpoint_support + 0.18 * appearance),
                0.0,
                0.68,
            )
            if confidence < config.minimum_interpolation_confidence:
                continue
            speed = math.dist(left.center, right.center) / span
            visibility = "visible_blurred" if speed >= 25.0 else "visible_clear"
            drafts[str(frames[target_index].image_id)] = {
                "visibility": visibility,
                "bbox": _round_bbox(bbox),
                "source_annotation_id": None,
                "confidence": round(confidence, 4),
                "reason": (
                    "Temporal interpolation between neighboring trained-model proposals; "
                    f"motion_support={endpoint_support:.2f}, appearance_support={appearance:.2f}."
                ),
            }
            interpolation_count += 1
    return interpolation_count


def _predict_outside_at_sequence_edge(
    index: int,
    frames: list[_Frame],
    selected: list[_Candidate | None],
    sequence_start: int,
    sequence_end: int,
) -> bool:
    anchors: tuple[int, int] | None = None
    if index >= sequence_end - 2 and index - 2 >= sequence_start:
        anchors = (index - 2, index - 1)
    elif index < sequence_start + 2 and index + 2 < sequence_end:
        anchors = (index + 2, index + 1)
    if anchors is None or selected[anchors[0]] is None or selected[anchors[1]] is None:
        return False
    older_index, newer_index = anchors
    older = selected[older_index]
    newer = selected[newer_index]
    if older is None or newer is None:  # pragma: no cover - guarded above
        return False
    elapsed = frames[newer_index].timestamp - frames[older_index].timestamp
    target_elapsed = frames[index].timestamp - frames[newer_index].timestamp
    if elapsed == 0:
        return False
    predicted_x = newer.center[0] + (newer.center[0] - older.center[0]) * target_elapsed / elapsed
    predicted_y = newer.center[1] + (newer.center[1] - older.center[1]) * target_elapsed / elapsed
    frame = frames[index]
    return predicted_x < 0 or predicted_y < 0 or predicted_x > frame.width or predicted_y > frame.height


def _load_batch(
    batch_dir: Path,
) -> tuple[bytes, dict[str, Any], list[_Frame], list[list[dict[str, Any]]]]:
    annotation_path = batch_dir / "annotations.coco.json"
    images_dir = batch_dir / "images"
    if not annotation_path.is_file() or not images_dir.is_dir():
        raise ValueError("A draft batch needs annotations.coco.json and an images directory")
    source_bytes = annotation_path.read_bytes()
    source = json.loads(source_bytes)
    if source.get("info", {}).get("annotation_task") != "ball":
        raise ValueError("Temporal review drafts only support ball annotation batches")
    if source.get("info", {}).get("annotation_status") != "unreviewed":
        raise ValueError("Temporal review drafts require an unreviewed source batch")
    validate_coco_file(annotation_path, require_reviewed=False, task="ball")

    raw_images = source.get("images", [])
    ids: set[int] = set()
    frames: list[_Frame] = []
    for image in raw_images:
        image_id = image.get("id")
        if not isinstance(image_id, int) or isinstance(image_id, bool) or image_id in ids:
            raise ValueError("Draft images need unique integer IDs")
        ids.add(image_id)
        width = image.get("width")
        height = image.get("height")
        if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
            raise ValueError("Draft images need positive integer dimensions")
        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            raise ValueError("Draft images need file names")
        image_path = (images_dir / file_name).resolve()
        if image_path.parent != images_dir.resolve() or not image_path.is_file():
            raise ValueError(f"Missing or unsafe review image: {file_name}")
        timestamp = image.get("source_timestamp_seconds", image.get("source_frame_index", image_id))
        timestamp = _finite_float(timestamp, field="source image timestamp")
        raw_selection_ids = image.get("sampling_selection_ids", [])
        if not isinstance(raw_selection_ids, list) or not all(
            isinstance(value, str) for value in raw_selection_ids
        ):
            raise ValueError("sampling_selection_ids must be a string list")
        frames.append(
            _Frame(
                image_id=image_id,
                timestamp=timestamp,
                width=width,
                height=height,
                image_path=image_path,
                selection_ids=tuple(raw_selection_ids),
            )
        )
    frames.sort(key=lambda frame: (frame.timestamp, frame.image_id))
    frame_position = {frame.image_id: index for index, frame in enumerate(frames)}
    grouped: list[list[dict[str, Any]]] = [[] for _ in frames]
    proposal_ids: set[int] = set()
    for annotation in source.get("annotations", []):
        annotation_id = annotation.get("id")
        if not isinstance(annotation_id, int) or annotation_id in proposal_ids:
            raise ValueError("Ball proposals need unique integer IDs")
        proposal_ids.add(annotation_id)
        image_id = annotation.get("image_id")
        if image_id not in frame_position:
            raise ValueError("A ball proposal references an unknown image")
        grouped[frame_position[image_id]].append(annotation)
    return source_bytes, source, frames, grouped


def generate_ball_review_drafts(
    batch_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    replace: bool = False,
    config: BallDraftConfig | None = None,
) -> dict[str, Any]:
    """Create non-reviewed, temporally assisted review defaults in a separate sidecar.

    The source COCO proposals and review-state are never modified. A human must still
    save every decision before the batch can become training data.
    """

    settings = config or BallDraftConfig()
    settings.validate()
    batch = Path(batch_dir).expanduser().resolve()
    destination = (
        Path(output_path).expanduser().resolve()
        if output_path is not None
        else batch / "review-drafts.json"
    )
    reserved_paths = {
        (batch / "annotations.coco.json").resolve(),
        (batch / "annotations.reviewed.coco.json").resolve(),
        (batch / "review-state.json").resolve(),
        (batch / "batch-manifest.json").resolve(),
    }
    if destination in reserved_paths:
        raise ValueError("Draft output cannot replace annotations, review state, or manifest")
    if destination.exists() and not replace:
        raise ValueError(f"Draft sidecar already exists (use replace=True): {destination}")

    source_bytes, source, frames, grouped_annotations = _load_batch(batch)
    source_sha256 = _sha256_bytes(source_bytes)
    candidates_by_frame: list[list[_Candidate]] = []
    for frame, frame_annotations in zip(frames, grouped_annotations, strict=True):
        # Candidate measurements are tiny; the decoded full-HD frame is released on
        # every iteration so large review batches remain memory-bounded.
        candidates_by_frame.append(
            _build_candidates(frame, _load_frame_image(frame), frame_annotations)
        )
    ranges = _sequence_ranges(frames, settings)
    excluded_track_annotation_ids = _excluded_track_annotation_ids(
        frames, candidates_by_frame, ranges, settings
    )
    eligible_candidates_by_frame = [
        [
            candidate
            for candidate in candidates
            if candidate.annotation_id not in excluded_track_annotation_ids
        ]
        for candidates in candidates_by_frame
    ]
    forced_proposals_by_image, forced_no_box_image_ids = _resolve_forced_draft_curations(
        frames,
        candidates_by_frame,
        excluded_track_annotation_ids,
        settings,
    )
    selected: list[_Candidate | None] = [None] * len(frames)
    for start, end in ranges:
        selected[start:end] = _solve_sequence(
            frames[start:end], eligible_candidates_by_frame[start:end], settings
        )
    _enforce_anchors_and_prune_low_confidence(
        frames, eligible_candidates_by_frame, selected, ranges, settings
    )
    dominant_anchor_locks = _supported_dominant_anchor_locks(
        frames, eligible_candidates_by_frame, selected, ranges, settings
    )
    if dominant_anchor_locks:
        for start, end in ranges:
            sequence_image_ids = {
                frame.image_id for frame in frames[start:end]
            }
            if sequence_image_ids.isdisjoint(dominant_anchor_locks):
                continue
            selected[start:end] = _solve_sequence(
                frames[start:end],
                eligible_candidates_by_frame[start:end],
                settings,
                forced_annotation_ids=dominant_anchor_locks,
            )
        _enforce_anchors_and_prune_low_confidence(
            frames, eligible_candidates_by_frame, selected, ranges, settings
        )
    _prune_weak_temporal_selections(frames, selected, ranges, settings)
    for index, frame in enumerate(frames):
        if frame.image_id in forced_no_box_image_ids:
            selected[index] = None
        elif frame.image_id in forced_proposals_by_image:
            selected[index] = forced_proposals_by_image[frame.image_id]

    drafts: dict[str, dict[str, Any]] = {}
    selected_by_score = {"anchor": 0, "temporally_supported": 0, "forced_proposal": 0}
    for start, end in ranges:
        for index in range(start, end):
            frame = frames[index]
            candidate = selected[index]
            if candidate is None:
                forced_no_box = frame.image_id in forced_no_box_image_ids
                visibility = (
                    "out_of_frame"
                    if not forced_no_box
                    and _predict_outside_at_sequence_edge(
                        index, frames, selected, start, end
                    )
                    else "occluded"
                )
                drafts[str(frame.image_id)] = {
                    "visibility": visibility,
                    "bbox": None,
                    "source_annotation_id": None,
                    "confidence": 0.42 if visibility == "out_of_frame" else 0.32,
                    "reason": (
                        "manual_audit_override: forced no box for this image."
                        if forced_no_box
                        else "Short edge extrapolation places the ball outside the image."
                        if visibility == "out_of_frame"
                        else "No trained-model proposal was reliable enough after temporal checks."
                    ),
                }
                continue
            support = _temporal_support(index, frames, selected, start, end)
            confidence = _clamp(
                0.72 * candidate.score
                + 0.20 * support
                + 0.08 * candidate.patch.appearance_quality
            )
            forced_proposal = frame.image_id in forced_proposals_by_image
            if forced_proposal:
                confidence = min(confidence, 0.59)
            visibility = _direct_visibility(
                index,
                frames,
                selected,
                start,
                end,
            )
            selection_class = (
                "forced_proposal"
                if forced_proposal
                else "anchor"
                if candidate.score >= settings.anchor_score
                else "temporally_supported"
            )
            selected_by_score[selection_class] += 1
            drafts[str(frame.image_id)] = {
                "visibility": visibility,
                "bbox": _round_bbox(candidate.bbox),
                "source_annotation_id": candidate.annotation_id,
                "confidence": round(confidence, 4),
                "reason": (
                    "manual_audit_override: forced trained-model proposal; "
                    f"detector={candidate.score:.2f}, temporal_support={support:.2f}, "
                    f"appearance_quality={candidate.patch.appearance_quality:.2f}."
                    if forced_proposal
                    else f"Selected {selection_class.replace('_', ' ')} trained-model proposal; "
                    f"detector={candidate.score:.2f}, temporal_support={support:.2f}, "
                    f"appearance_quality={candidate.patch.appearance_quality:.2f}."
                ),
            }

    interpolation_count = 0
    for start, end in ranges:
        interpolation_count += _add_interpolated_drafts(
            drafts,
            frames,
            selected,
            start,
            end,
            settings,
            protected_no_box_image_ids=forced_no_box_image_ids,
        )

    visible_count = sum(draft["bbox"] is not None for draft in drafts.values())
    detector_provenance = source.get("info", {}).get("prelabel_detector")
    result = {
        "schema_version": DRAFT_SCHEMA_VERSION,
        "annotation_task": "ball",
        "source_annotations_sha256": source_sha256,
        "generated_at": _utc_now(),
        "generator": {
            "name": "football-vision-temporal-ball-drafter",
            "version": DRAFT_GENERATOR_VERSION,
            "method": (
                "per-sequence second-order Viterbi selection with detector confidence, "
                "screen-space motion, constant velocity, size, appearance, and conservative "
                "short-gap interpolation; optional seeded distractor-track exclusion and "
                "two-sided, score-dominant anchor constraints; optional exact final "
                "proposal/no-box curation"
            ),
            "parameters": asdict(settings),
            "source_detector": detector_provenance,
            "summary": {
                "images": len(frames),
                "source_proposals": sum(len(items) for items in grouped_annotations),
                "sequences": len(ranges),
                "direct_anchor_drafts": selected_by_score["anchor"],
                "direct_temporally_supported_drafts": selected_by_score[
                    "temporally_supported"
                ],
                "forced_proposal_drafts": selected_by_score["forced_proposal"],
                "forced_no_box_drafts": len(forced_no_box_image_ids),
                "excluded_track_seed_count": len(
                    settings.excluded_track_seed_annotation_ids
                ),
                "excluded_track_proposals": len(excluded_track_annotation_ids),
                "dominant_anchor_locks": len(dominant_anchor_locks),
                "interpolated_drafts": interpolation_count,
                "visible_box_drafts": visible_count,
                "no_box_drafts": len(frames) - visible_count,
            },
        },
        "drafts": drafts,
    }

    # Re-read just before writing: this guards against concurrent proposal mutation.
    if _sha256_bytes((batch / "annotations.coco.json").read_bytes()) != source_sha256:
        raise RuntimeError("Source proposals changed while temporal drafts were being generated")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)
    return {
        **result["generator"]["summary"],
        "draft_file": str(destination),
        "source_annotations_sha256": source_sha256,
    }
