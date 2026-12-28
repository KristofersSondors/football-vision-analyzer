"""Conservative offline identity aliases from measured player tracklets.

This does not recover missing boxes, estimate off-camera positions, or establish
roster identity. It only joins temporally compatible detector-backed fragments.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import pairwise

import numpy as np

from football_vision.common.schemas import Detection


@dataclass(frozen=True)
class TrackletLinkConfig:
    maximum_gap_seconds: float = 0.48
    maximum_prediction_error_heights: float = 0.4
    ambiguity_margin: float = 0.12
    minimum_observations: int = 4
    endpoint_observations: int = 5
    maximum_size_ratio: float = 1.8

    def __post_init__(self):
        for name in ["maximum_gap_seconds", "maximum_prediction_error_heights", "ambiguity_margin"]:
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if any(
            type(value) is not int or value < 2
            for value in [self.minimum_observations, self.endpoint_observations]
        ):
            raise ValueError("At least two observations are required for motion")
        if not math.isfinite(self.maximum_size_ratio) or self.maximum_size_ratio < 1:
            raise ValueError("maximum_size_ratio must be finite and at least one")


@dataclass(frozen=True)
class _Fragment:
    raw_id: int
    rows: tuple[Detection, ...]

    @property
    def first(self):
        return self.rows[0]

    @property
    def last(self):
        return self.rows[-1]


def _foot(row):
    return np.array([(row.bbox.x1 + row.bbox.x2) / 2, row.bbox.y2])


def _velocity(rows):
    times = np.array([row.timestamp_seconds for row in rows])
    points = np.array([_foot(row) for row in rows])
    differences = np.diff(times)
    if np.any(differences <= 0):
        raise ValueError("Track timestamps must increase strictly")
    return np.median(np.diff(points, axis=0) / differences[:, None], axis=0)


def _compatible_team(first, second):
    if any(row.team_conflict for row in (*first, *second)):
        return False
    a = {r.team_label for r in first if r.team_label != "unknown" and r.team_confidence >= 0.8}
    b = {r.team_label for r in second if r.team_label != "unknown" and r.team_confidence >= 0.8}
    return not a or not b or (len(a) == len(b) == 1 and a == b)


def link_player_tracklets(
    records: list[Detection],
    config: TrackletLinkConfig,
    *,
    processed_frame_step: int = 1,
    scene_cut_frames: tuple[int, ...] = (),
) -> tuple[list[Detection], dict]:
    """Return original measurements with audited, mutual-best identity aliases.

    No ground truth, learned labels, camera geometry, or future predicted box is
    consumed. Future *observations* are used, so this is an offline operation.
    """
    if type(processed_frame_step) is not int or processed_frame_step < 1:
        raise ValueError("processed_frame_step must be a positive integer")
    if any(type(f) is not int or f < 0 for f in scene_cut_frames):
        raise ValueError("Scene cut frames must be nonnegative integers")
    cuts = sorted(set(scene_cut_frames))
    grouped = defaultdict(list)
    all_occupied = defaultdict(set)
    for row in records:
        if row.label == "player" and row.track_id is not None:
            all_occupied[row.track_id].add(row.frame_index)
        if (
            row.label == "player"
            and row.track_id is not None
            and row.field_filter_accepted
            and row.participant_status != "off_field"
        ):
            if type(row.track_id) is not int or row.track_id < 0:
                raise ValueError("Player identities must be nonnegative integers")
            grouped[row.track_id].append(row)
    fragments = []
    occupied = {}
    for identity, rows in sorted(grouped.items()):
        rows.sort(key=lambda r: r.frame_index)
        frames = [r.frame_index for r in rows]
        if len(frames) != len(set(frames)):
            raise ValueError("One player identity appears twice in a frame")
        if any(b.timestamp_seconds <= a.timestamp_seconds for a, b in pairwise(rows)):
            raise ValueError("Track timestamps must increase strictly")
        if any(frames[0] < cut <= frames[-1] for cut in cuts):
            raise ValueError("Source identity spans a scene cut; reset identities upstream first")
        occupied[identity] = set(all_occupied[identity])
        part = []
        for row in rows:
            if part and (
                row.frame_index - part[-1].frame_index != processed_frame_step
                or any(part[-1].frame_index < cut <= row.frame_index for cut in cuts)
            ):
                fragments.append(_Fragment(identity, tuple(part)))
                part = []
            part.append(row)
        if part:
            fragments.append(_Fragment(identity, tuple(part)))
    eligible = [f for f in fragments if len(f.rows) >= config.minimum_observations]
    starts = sorted(enumerate(eligible), key=lambda item: item[1].first.timestamp_seconds)
    start_times = [fragment.first.timestamp_seconds for _, fragment in starts]
    candidates = []
    for i, first in enumerate(eligible):
        lo = bisect_right(start_times, first.last.timestamp_seconds)
        hi = bisect_right(start_times, first.last.timestamp_seconds + config.maximum_gap_seconds)
        for j, second in starts[lo:hi]:
            if first.raw_id == second.raw_id or first.last.frame_index >= second.first.frame_index:
                continue
            dt = second.first.timestamp_seconds - first.last.timestamp_seconds
            if not 0 < dt <= config.maximum_gap_seconds:
                continue
            if any(first.last.frame_index < cut <= second.first.frame_index for cut in cuts):
                continue
            if occupied[first.raw_id] & occupied[second.raw_id]:
                continue
            if not _compatible_team(grouped[first.raw_id], grouped[second.raw_id]):
                continue
            a, b = first.last.bbox, second.first.bbox
            size_ratio = max(
                a.height / b.height, b.height / a.height, a.width / b.width, b.width / a.width
            )
            if size_ratio > config.maximum_size_ratio:
                continue
            height = min(a.height, b.height)
            start, end = _foot(first.last), _foot(second.first)
            if np.linalg.norm(end - start) / height > 0.5 + 2 * dt:
                continue
            forward = start + _velocity(first.rows[-config.endpoint_observations :]) * dt
            backward = end - _velocity(second.rows[: config.endpoint_observations]) * dt
            error = max(np.linalg.norm(forward - end), np.linalg.norm(backward - start)) / height
            if error > config.maximum_prediction_error_heights:
                continue
            cost = float(error + 0.1 * dt / config.maximum_gap_seconds + 0.1 * math.log(size_ratio))
            candidates.append((cost, i, j))
    outgoing, incoming = defaultdict(list), defaultdict(list)
    for cost, i, j in candidates:
        outgoing[i].append((cost, j))
        incoming[j].append((cost, i))
    for options in [*outgoing.values(), *incoming.values()]:
        options.sort()
    parent = {identity: identity for identity in grouped}

    def root(identity):
        while parent[identity] != identity:
            identity = parent[identity]
        return identity

    links = []
    for cost, i, j in sorted(candidates):
        ahead, behind = outgoing[i], incoming[j]
        if ahead[0][1] != j or behind[0][1] != i:
            continue
        if any(
            len(options) > 1 and options[1][0] - cost < config.ambiguity_margin
            for options in [ahead, behind]
        ):
            continue
        first, second = eligible[i], eligible[j]
        a, b = root(first.raw_id), root(second.raw_id)
        if a == b or occupied[a] & occupied[b]:
            continue
        target, source = sorted([a, b])
        parent[source] = target
        occupied[target] |= occupied[source]
        links.append(
            {
                "from_raw_id": first.raw_id,
                "to_raw_id": second.raw_id,
                "last_frame": first.last.frame_index,
                "first_frame": second.first.frame_index,
                "cost": cost,
            }
        )
    aliases = {identity: root(identity) for identity in grouped}
    result = []
    for row in records:
        if (
            row.label == "player"
            and row.track_id in aliases
            and row.field_filter_accepted
            and row.participant_status != "off_field"
            and aliases[row.track_id] != row.track_id
        ):
            result.append(
                replace(
                    row,
                    track_id=aliases[row.track_id],
                    raw_track_id=row.raw_track_id if row.raw_track_id is not None else row.track_id,
                )
            )
        else:
            result.append(row)
    return result, {
        "configuration": asdict(config),
        "links": links,
        "aliases": aliases,
        "measurements_added": 0,
        "observations_removed": 0,
        "mode": "offline observed-only; not live or roster identification",
    }
