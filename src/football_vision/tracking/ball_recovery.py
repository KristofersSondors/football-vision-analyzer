"""Experimental offline recovery: detect pixels in short, two-sided ball gaps.

Interpolation locates a search crop only. Every returned box comes from inference
on that actual frame; no interpolated box is ever published as an observation.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from math import hypot, isfinite

import numpy as np

from football_vision.common.schemas import BoundingBox, Detection


@dataclass(frozen=True)
class BallRecoveryConfig:
    maximum_gap_seconds: float = 0.6
    crop_size: int = 512
    crop_width_ratio: float | None = None
    minimum_confidence: float = 0.74
    minimum_anchor_confidence: float | None = None
    corridor_ratio: float = 0.015
    maximum_speed_ratio: float = 0.9
    maximum_area_ratio: float = 0.001

    def __post_init__(self) -> None:
        for name in (
            "maximum_gap_seconds",
            "corridor_ratio",
            "maximum_speed_ratio",
            "maximum_area_ratio",
        ):
            value = getattr(self, name)
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.crop_size) is not int or self.crop_size < 32:
            raise ValueError("crop_size must be an integer of at least 32")
        if self.crop_width_ratio is not None and not 0 < self.crop_width_ratio <= 1:
            raise ValueError("crop_width_ratio must be in (0, 1]")
        if not 0 < self.minimum_confidence < 1:
            raise ValueError("minimum_confidence must be between zero and one")
        if (
            self.minimum_anchor_confidence is not None
            and not 0 < self.minimum_anchor_confidence < 1
        ):
            raise ValueError("minimum_anchor_confidence must be between zero and one")

    def crop_pixels(self, frame_width: int) -> int:
        if self.crop_width_ratio is not None:
            return max(32, round(frame_width * self.crop_width_ratio))
        return self.crop_size


def center(item: Detection) -> np.ndarray:
    return np.array(
        [(item.bbox.x1 + item.bbox.x2) / 2, (item.bbox.y1 + item.bbox.y2) / 2], dtype=float
    )


def bounded_gaps(
    observations: list[Detection],
    *,
    stride: int,
    cuts: set[int],
    config: BallRecoveryConfig,
) -> list[tuple[Detection, Detection]]:
    """Never recover leading/trailing gaps, cuts, long gaps or ambiguous anchors."""
    if stride < 1:
        raise ValueError("stride must be positive")
    ordered = sorted(observations, key=lambda item: item.frame_index)
    if len({item.frame_index for item in ordered}) != len(ordered):
        raise ValueError("Recovery requires at most one ball observation per frame")
    result = []
    for left, right in pairwise(ordered):
        if left.label != "ball" or right.label != "ball":
            continue
        if left.track_id is None or left.track_id != right.track_id:
            continue
        gap = right.timestamp_seconds - left.timestamp_seconds
        if right.frame_index - left.frame_index <= stride:
            continue
        if not 0 < gap <= config.maximum_gap_seconds:
            continue
        anchor_threshold = (
            config.minimum_anchor_confidence
            if config.minimum_anchor_confidence is not None
            else config.minimum_confidence
        )
        if min(left.confidence, right.confidence) < anchor_threshold:
            continue
        if any(left.frame_index < cut <= right.frame_index for cut in cuts):
            continue
        result.append((left, right))
    return result


def recover_frame(
    frame: np.ndarray,
    *,
    detector,
    left: Detection,
    right: Detection,
    frame_index: int,
    timestamp_seconds: float,
    config: BallRecoveryConfig,
) -> tuple[Detection | None, list[Detection]]:
    """Return a uniquely preferred, size/motion-gated *actual* crop detection."""
    if not left.timestamp_seconds < timestamp_seconds < right.timestamp_seconds:
        raise ValueError("Recovery frame must lie strictly between its anchors")
    height, width = frame.shape[:2]
    diagonal = hypot(width, height)
    duration = right.timestamp_seconds - left.timestamp_seconds
    fraction = (timestamp_seconds - left.timestamp_seconds) / duration
    expected = center(left) * (1 - fraction) + center(right) * fraction
    crop_size = config.crop_pixels(width)
    size_x, size_y = min(crop_size, width), min(crop_size, height)
    x = max(0, min(width - size_x, round(expected[0] - size_x / 2)))
    y = max(0, min(height - size_y, round(expected[1] - size_y / 2)))
    crop = frame[y : y + size_y, x : x + size_x]
    local = detector.detect(crop, frame_index=frame_index, timestamp_seconds=timestamp_seconds)
    candidates = []
    ranked = []
    radius = max(12.0, config.corridor_ratio * diagonal)
    reference_size = max(left.bbox.width, left.bbox.height, right.bbox.width, right.bbox.height)
    for item in local:
        if item.label != "ball" or item.confidence < config.minimum_confidence:
            continue
        box = item.bbox
        # Reject crop-edge truncation unless that edge is the actual video edge.
        if (
            (box.x1 <= 1 and x > 0)
            or (box.y1 <= 1 and y > 0)
            or (box.x2 >= size_x - 1 and x + size_x < width)
            or (box.y2 >= size_y - 1 and y + size_y < height)
        ):
            continue
        box = BoundingBox(box.x1 + x, box.y1 + y, box.x2 + x, box.y2 + y)
        candidate = replace(
            item,
            detection_id=f"recovery-{item.detection_id}",
            bbox=box,
            track_id=left.track_id,
            role="ball",
        )
        candidates.append(candidate)
        size = max(box.width, box.height)
        if not 0.25 <= box.width / box.height <= 4:
            continue
        if box.width * box.height > config.maximum_area_ratio * width * height:
            continue
        if not 0.3 * reference_size <= size <= 3 * reference_size:
            continue
        distance = float(np.linalg.norm(center(candidate) - expected))
        if distance > radius:
            continue
        if any(
            np.linalg.norm(center(candidate) - center(anchor))
            > max(
                6.0,
                config.maximum_speed_ratio
                * diagonal
                * abs(timestamp_seconds - anchor.timestamp_seconds),
            )
            for anchor in (left, right)
        ):
            continue
        ranked.append((distance / radius - 0.25 * candidate.confidence, candidate))
    ranked.sort(key=lambda pair: pair[0])
    if not ranked:
        return None, candidates
    best = ranked[0][1]
    # Duplicate boxes on the same object are not competing balls.
    for score, other in ranked[1:]:
        if (
            np.linalg.norm(center(other) - center(best)) > max(4, reference_size)
            and score - ranked[0][0] < 0.15
        ):
            return None, candidates
    return best, candidates


def supported_recoveries(
    proposed: list[Detection],
    *,
    left: Detection,
    right: Detection,
    stride: int,
    diagonal: float,
    config: BallRecoveryConfig,
) -> list[Detection]:
    """Reject isolated crop hallucinations without treating proposals as anchors.

    Only contiguous chains connecting to an original endpoint survive. A single
    missing-frame recovery is supported by both original endpoints.
    """
    ordered = sorted([left, *proposed, right], key=lambda item: item.frame_index)
    chains: list[list[Detection]] = [[]]
    for item in ordered:
        previous = chains[-1][-1] if chains[-1] else None
        if previous is not None:
            elapsed = item.timestamp_seconds - previous.timestamp_seconds
            if (
                item.frame_index - previous.frame_index != stride
                or elapsed <= 0
                or np.linalg.norm(center(item) - center(previous))
                > max(6.0, config.maximum_speed_ratio * diagonal * elapsed)
            ):
                chains.append([])
        chains[-1].append(item)
    accepted = []
    for chain in chains:
        if (chain[0] is left or chain[-1] is right) and len(chain) >= 3:
            accepted.extend(item for item in chain if item is not left and item is not right)
    return accepted
