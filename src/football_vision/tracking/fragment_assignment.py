"""Offline fragment-local ID recovery using measured endpoints and a global assignment."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import pairwise

import numpy as np
from scipy.optimize import linear_sum_assignment

from football_vision.tracking.tracklet_linking import TrackletLinkConfig


def _foot(row):
    return np.asarray([(row.bbox.x1 + row.bbox.x2) / 2, row.bbox.y2], float)


def _velocity(rows):
    if len(rows) < 2:
        return np.zeros(2)
    times = np.asarray([r.timestamp_seconds for r in rows])
    return np.median(
        np.diff(np.stack([_foot(r) for r in rows]), axis=0) / np.diff(times)[:, None], axis=0
    )


def assign_player_fragments(records, config: TrackletLinkConfig, *, jump_heights=0.75):
    """Keep every observation; recover identities on disjoint temporal fragments.

    Same-source continuity remains a default edge, even when cross-fragment
    evidence is absent. Cross-ID links require mutual endpoint support and
    ambiguity margins. Original raw IDs may coexist elsewhere: assigned chains
    themselves must never coexist. This uses future observations, not live IDs.
    """
    if not np.isfinite(jump_heights) or jump_heights <= 0:
        raise ValueError("Jump bound must be positive and finite")
    if len({r.detection_id for r in records}) != len(records):
        raise ValueError("Duplicate source observation IDs")
    grouped = defaultdict(list)
    for row in records:
        if (
            row.label == "player"
            and row.track_id is not None
            and row.field_filter_accepted
            and row.participant_status != "off_field"
        ):
            grouped[row.track_id].append(row)
    fragments, by_raw = [], defaultdict(list)
    for identity, rows in sorted(grouped.items()):
        rows = sorted(rows, key=lambda r: r.frame_index)
        if len({r.frame_index for r in rows}) != len(rows):
            raise ValueError("One source ID appears twice in a frame")
        part = []
        for row in rows:
            if part:
                previous = part[-1]
                if row.timestamp_seconds <= previous.timestamp_seconds:
                    raise ValueError("Source timestamps must increase")
                gap = row.frame_index - previous.frame_index != 1
                jump = (
                    np.linalg.norm(_foot(row) - _foot(previous))
                    / min(row.bbox.height, previous.bbox.height)
                    > jump_heights
                )
                if gap or jump:
                    by_raw[identity].append(len(fragments))
                    fragments.append((identity, tuple(part)))
                    part = []
            part.append(row)
        if part:
            by_raw[identity].append(len(fragments))
            fragments.append((identity, tuple(part)))
    count = len(fragments)
    if count == 0:
        return list(records), {
            "fragments": 0,
            "cross_id_links": 0,
            "limits": "Offline IDs only; no positions added.",
        }
    first = [rows[0] for _, rows in fragments]
    last = [rows[-1] for _, rows in fragments]
    incoming_velocity = [_velocity(rows[: config.endpoint_observations]) for _, rows in fragments]
    outgoing_velocity = [_velocity(rows[-config.endpoint_observations :]) for _, rows in fragments]
    costs = np.full((count, 2 * count), 1e6, np.float64)
    costs[np.arange(count), count + np.arange(count)] = 0.0
    edge_details = {}

    def motion_cost(i, j):
        dt = first[j].timestamp_seconds - last[i].timestamp_seconds
        height = min(last[i].bbox.height, first[j].bbox.height)
        forward = _foot(last[i]) + outgoing_velocity[i] * dt
        backward = _foot(first[j]) - incoming_velocity[j] * dt
        error = (
            max(
                np.linalg.norm(forward - _foot(first[j])), np.linalg.norm(backward - _foot(last[i]))
            )
            / height
        )
        a, b = last[i].bbox, first[j].bbox
        size = max(a.height / b.height, b.height / a.height, a.width / b.width, b.width / a.width)
        return (
            float(error + 0.1 * dt / config.maximum_gap_seconds + 0.1 * np.log(size)),
            float(error),
            float(size),
        )

    for indices in by_raw.values():
        for i, j in pairwise(indices):
            cost, error, size = motion_cost(i, j)
            costs[i, j] = -max(0.02, 1.05 - min(cost, 1.03))
            edge_details[i, j] = {
                "type": "existing-source-continuity",
                "cost": cost,
                "error_heights": error,
            }
    eligible = [
        i for i, (_, rows) in enumerate(fragments) if len(rows) >= config.minimum_observations
    ]
    starts = sorted(eligible, key=lambda i: first[i].timestamp_seconds)
    times = [first[i].timestamp_seconds for i in starts]
    proposals, outgoing, incoming = [], defaultdict(list), defaultdict(list)
    for i in eligible:
        lo = bisect_right(times, last[i].timestamp_seconds)
        hi = bisect_right(times, last[i].timestamp_seconds + config.maximum_gap_seconds)
        for j in starts[lo:hi]:
            if fragments[i][0] == fragments[j][0] or last[i].frame_index >= first[j].frame_index:
                continue
            dt = first[j].timestamp_seconds - last[i].timestamp_seconds
            height = min(last[i].bbox.height, first[j].bbox.height)
            if np.linalg.norm(_foot(first[j]) - _foot(last[i])) / height > 0.5 + 2 * dt:
                continue
            cost, error, size = motion_cost(i, j)
            if (
                size > config.maximum_size_ratio
                or error > config.maximum_prediction_error_heights
                or cost >= 1
            ):
                continue
            proposals.append((cost, i, j, error))
            outgoing[i].append((cost, j))
            incoming[j].append((cost, i))
    for candidates in [*outgoing.values(), *incoming.values()]:
        candidates.sort()
    for cost, i, j, error in proposals:
        a, b = outgoing[i], incoming[j]
        if a[0][1] != j or b[0][1] != i:
            continue
        if (len(a) > 1 and a[1][0] - cost < config.ambiguity_margin) or (
            len(b) > 1 and b[1][0] - cost < config.ambiguity_margin
        ):
            continue
        costs[i, j] = -(1 - cost)
        edge_details[i, j] = {"type": "new-fragment-link", "cost": cost, "error_heights": error}
    ends, starts_assigned = linear_sum_assignment(costs)
    predecessor, links = {}, []
    for i, j in zip(ends, starts_assigned):
        i, j = int(i), int(j)
        if j < count and costs[i, j] < 0:
            if last[i].frame_index >= first[j].frame_index:
                raise ValueError("Assigned chain overlaps in time")
            predecessor[j] = i
            links.append({"from_fragment": i, "to_fragment": j, **edge_details[i, j]})

    def root(index):
        visited = set()
        while index in predecessor:
            if index in visited:
                raise ValueError("Identity assignment cycle")
            visited.add(index)
            index = predecessor[index]
        return index

    base = 1 + max((r.track_id for r in records if r.track_id is not None), default=0)
    replacements, occupied = {}, defaultdict(set)
    for i, (_, rows) in enumerate(fragments):
        identity = base + root(i)
        for row in rows:
            if row.frame_index in occupied[identity]:
                raise ValueError("One assigned identity contains simultaneous players")
            occupied[identity].add(row.frame_index)
            replacements[row.detection_id] = replace(
                row,
                track_id=identity,
                raw_track_id=row.raw_track_id if row.raw_track_id is not None else row.track_id,
            )
    output = [replacements.get(r.detection_id, r) for r in records]
    for before, after in zip(records, output):
        if replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id) != before:
            raise ValueError("Recovery altered measured source fields")
    return output, {
        "fragments": count,
        "original_identities": len(grouped),
        "output_identities": len(occupied),
        "cross_id_links": sum(v["type"] == "new-fragment-link" for v in links),
        "links": links,
        "limits": "Global offline fragment-local identity assignment; future endpoints used, no gaps filled, no roster/player-count assumption.",
    }
