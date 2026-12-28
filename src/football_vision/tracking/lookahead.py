"""Opt-in bounded-lookahead two-player hypotheses on measured observations.

This is a motion-only research resolver, not a neural global tracker. It may
repair coexisting-ID swaps, unlike whole-track aliasing. No hidden boxes are
created and no detector confidence is changed. Ambiguous results abstain.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

import numpy as np

from football_vision.common.schemas import Detection
from football_vision.detection.postprocess import _intersection_over_union


@dataclass(frozen=True)
class LookaheadConfig:
    seconds: float = 1.0
    beam_per_orientation: int = 4
    minimum_history: int = 5
    maximum_missing_seconds: float = 0.2
    minimum_cost_gain: float = 0.05
    minimum_cost_margin: float = 0.03
    contact_distance_heights: float = 0.6
    separation_distance_heights: float = 0.8
    transition_penalty: float = 0.02

    def __post_init__(self):
        if not math.isfinite(self.seconds) or self.seconds < 0:
            raise ValueError("Lookahead seconds must be finite and nonnegative")
        for value in [self.beam_per_orientation, self.minimum_history]:
            if type(value) is not int or value < 1:
                raise ValueError("Require positive integer beam/history sizes")
        if not 2 <= self.minimum_history <= 5:
            raise ValueError("Motion history must contain between two and five observations")
        for value in [
            self.maximum_missing_seconds,
            self.minimum_cost_gain,
            self.minimum_cost_margin,
            self.contact_distance_heights,
            self.separation_distance_heights,
            self.transition_penalty,
        ]:
            if not math.isfinite(value) or value < 0:
                raise ValueError("Require finite nonnegative lookahead guards")


def _eligible(d):
    return (
        d.label == "player"
        and d.track_id is not None
        and d.field_filter_accepted
        and d.participant_status != "off_field"
    )


def _point(d):
    return (d.timestamp_seconds, (d.bbox.x1 + d.bbox.x2) / 2, d.bbox.y2, d.bbox.height)


def _distance(a, b):
    first, second = _point(a), _point(b)
    return math.hypot(first[1] - second[1], first[2] - second[2]) / ((first[3] + second[3]) / 2)


def _contact(a, b, config):
    return (
        _intersection_over_union(a.bbox, b.bbox) >= 0.1
        or _distance(a, b) <= config.contact_distance_heights
    )


def _compatible(a, b):
    if a.team_conflict or b.team_conflict:
        return False
    known = {d.team_label for d in [a, b] if d.team_label not in {"unknown", ""}}
    return (
        len(known) <= 1
        and a.role not in {"referee", "staff"}
        and b.role not in {"referee", "staff"}
    )


def _advance(history, row):
    point = _point(row)
    values = np.asarray(history, float)
    times = values[:, 0] - values[-1, 0]
    centered = times - times.mean()
    denominator = float(centered @ centered)
    velocity = (
        (centered[:, None] * values[:, 1:3]).sum(0) / denominator
        if denominator > 1e-12
        else np.zeros(2)
    )
    prediction = values[-1, 1:3] + velocity * (point[0] - values[-1, 0])
    error = (np.asarray(point[1:3]) - prediction) / max(point[3], values[-1, 3])
    cost = min(float(error @ error), 4.0)
    return (history + (point,))[-5:], cost


@dataclass(frozen=True)
class _Hypothesis:
    cost: float
    histories: tuple[tuple, tuple]
    orientations: tuple[int, ...]


def _solve(pair, window, anchors, config):
    """Keep competing pair orientations until the declared future boundary."""
    hypotheses = [_Hypothesis(0.0, anchors, ())]
    baseline = _Hypothesis(0.0, anchors, ())
    previous_contact = True
    for rows in window:
        lookup = {d.track_id: d for d in rows if _eligible(d)}
        observed = [lookup.get(identity) for identity in pair]
        current_contact = all(observed) and _contact(*observed, config)

        def extend(node, orientation, observations=observed):
            history = list(node.histories)
            cost = node.cost
            previous = node.orientations[-1] if node.orientations else 0
            if orientation != previous:
                cost += config.transition_penalty
            for source, row in enumerate(observations):
                if row is not None:
                    destination = source ^ orientation
                    history[destination], error = _advance(history[destination], row)
                    cost += error
            return _Hypothesis(cost, tuple(history), node.orientations + (orientation,))

        branches = []
        for node in hypotheses:
            previous = node.orientations[-1] if node.orientations else 0
            choices = [0, 1] if current_contact or previous_contact else [previous]
            branches.extend(extend(node, orientation) for orientation in choices)
        # Keep alternatives in both identity orientations, not just timing variants
        # of the currently cheapest explanation. This is a bounded beam, not exact MHT.
        hypotheses = []
        for orientation in [0, 1]:
            group = [h for h in branches if h.orientations[-1] == orientation]
            hypotheses.extend(
                sorted(group, key=lambda h: (h.cost, h.orientations))[: config.beam_per_orientation]
            )
        baseline = extend(baseline, 0)
        previous_contact = current_contact
    groups = {
        orientation: min(
            (h for h in hypotheses if h.orientations[-1] == orientation),
            key=lambda h: (h.cost, h.orientations),
            default=None,
        )
        for orientation in [0, 1]
    }
    best = min(hypotheses, key=lambda h: (h.cost, h.orientations))
    other = groups[1 - best.orientations[-1]]
    margin = other.cost - best.cost if other else 0.0
    gain = baseline.cost - best.cost
    # A transient swap-and-back is not settled by the final orientation evidence.
    # Only a clearly supported, persistent outgoing permutation may be committed.
    accepted = (
        best.orientations[-1] == 1
        and gain >= config.minimum_cost_gain
        and margin >= config.minimum_cost_margin
    )
    return best, {
        "accepted": accepted,
        "baseline_motion_cost": baseline.cost,
        "best_motion_cost": best.cost,
        "competing_orientation_margin": margin,
        "cost_gain": gain,
        "hypotheses_at_decision": len(hypotheses),
    }


def resolve_player_lookahead(
    records: list[Detection],
    *,
    frames: list[int],
    frame_rate: float,
    config: LookaheadConfig,
    scene_cut_frames: tuple[int, ...] = (),
):
    """Resolve two-person encounters with at most `seconds` of future evidence.

    Returns a new list in original observation order and a decision audit. At an
    incomplete end-of-clip horizon it abstains. This offline prototype is not yet
    a streaming video endpoint. Decisions use no image/GT/appearance information.
    """
    if (
        not math.isfinite(frame_rate)
        or frame_rate <= 0
        or not frames
        or frames != list(range(frames[0], frames[-1] + 1))
        or any(type(f) is not int or f < 0 for f in frames)
    ):
        raise ValueError("Require positive FPS and contiguous nonnegative source frames")
    if len({d.detection_id for d in records}) != len(records):
        raise ValueError("Source observation IDs must be unique")
    grouped = {f: [] for f in frames}
    identity_ranges = defaultdict(list)
    for d in records:
        if (
            d.frame_index not in grouped
            or abs(d.timestamp_seconds - d.frame_index / frame_rate) > 1e-6
        ):
            raise ValueError("Source observation frame/time differs")
        if d.label == "player" and d.track_id is not None:
            if not _eligible(d):
                raise ValueError(
                    "Tracked rejected players must be separated before this research resolver"
                )
            identity_ranges[d.track_id].append(d.frame_index)
        grouped[d.frame_index].append(d)
    for rows in grouped.values():
        identities = [d.track_id for d in rows if _eligible(d)]
        if len(identities) != len(set(identities)):
            raise ValueError("Duplicate player ID in a source frame")
    if any(
        min(indices) < cut <= max(indices)
        for indices in identity_ranges.values()
        for cut in scene_cut_frames
    ):
        raise ValueError("Source identity spans a camera cut; reset source tracking first")
    delay = math.floor(config.seconds * frame_rate + 1e-9)
    audit = {
        "lookahead_seconds": config.seconds,
        "lookahead_frames": delay,
        "events": [],
        "changed_observations": 0,
        "measured_only": True,
        "maximum_future_evidence_seconds": 0.0,
        "finalized_through_frame": frames[-1] - delay,
        "limits": "Bounded-beam two-person motion hypotheses, not general MHT or a live endpoint. "
        "No detector recovery, learned appearance, roster identity or hidden coordinates.",
    }
    if delay == 0:
        return list(records), audit
    histories, aliases, published = {}, {}, {}

    def emit(rows, orientation_pair=None, orientation=0):
        for d in rows:
            if not _eligible(d):
                published[d.detection_id] = d
                continue
            identity = aliases.get(d.track_id, d.track_id)
            if orientation_pair and d.track_id in orientation_pair and orientation:
                identity = aliases.get(
                    orientation_pair[1 - orientation_pair.index(d.track_id)],
                    orientation_pair[1 - orientation_pair.index(d.track_id)],
                )
            published[d.detection_id] = (
                replace(d, track_id=identity) if identity != d.track_id else d
            )

    def remember(rows):
        for d in rows:
            if _eligible(d):
                histories[d.track_id] = (histories.get(d.track_id, ()) + (_point(d),))[-5:]

    index = 0
    while index < len(frames):
        frame = frames[index]
        if frame in scene_cut_frames:
            histories.clear()
        people = sorted([d for d in grouped[frame] if _eligible(d)], key=lambda d: d.track_id)
        pairs = []
        for i, a in enumerate(people):
            for b in people[i + 1 :]:
                canonical = [aliases.get(d.track_id, d.track_id) for d in [a, b]]
                if (
                    _contact(a, b, config)
                    and _compatible(a, b)
                    and all(
                        len(histories.get(identity, ())) >= config.minimum_history
                        for identity in canonical
                    )
                    and all(
                        a.timestamp_seconds - histories[identity][-1][0] <= 1 / frame_rate + 1e-6
                        for identity in canonical
                    )
                ):
                    pairs.append((_distance(a, b), a, b, canonical))
        if not pairs:
            emit(grouped[frame])
            remember([published[d.detection_id] for d in grouped[frame]])
            index += 1
            continue
        _, a, b, canonical = min(pairs, key=lambda p: (p[0], p[1].track_id, p[2].track_id))
        stop = index + delay
        event = {"start_frame": frame, "source_ids": [a.track_id, b.track_id], "accepted": False}
        if stop >= len(frames):
            event["reason"] = "incomplete_future_horizon"
            audit["events"].append(event)
            emit(grouped[frame])
            remember([published[d.detection_id] for d in grouped[frame]])
            index += 1
            continue
        end = frames[stop]
        event.update(decision_frame=end, future_evidence_seconds=(end - frame) / frame_rate)
        window = [grouped[f] for f in frames[index : stop + 1]]
        pair = [a.track_id, b.track_id]
        reason = None
        if any(frame < cut <= end for cut in scene_cut_frames):
            reason = "camera_cut"
        missing = {identity: 0 for identity in pair}
        for rows in window:
            lookup = {d.track_id: d for d in rows if _eligible(d)}
            subjects = [lookup.get(identity) for identity in pair]
            for identity in pair:
                missing[identity] = 0 if identity in lookup else missing[identity] + 1
                if missing[identity] / frame_rate > config.maximum_missing_seconds + 1e-9:
                    reason = reason or "long_missing_subject"
            if all(subjects):
                if not _compatible(*subjects):
                    reason = reason or "team_or_role_conflict"
                others = [d for d in lookup.values() if d.track_id not in pair]
                if any(
                    _contact(subject, other, config) for subject in subjects for other in others
                ):
                    reason = reason or "third_person_interference"
        for rows in window[-5:]:
            lookup = {d.track_id: d for d in rows if _eligible(d)}
            if (
                not all(identity in lookup for identity in pair)
                or _distance(lookup[pair[0]], lookup[pair[1]]) < config.separation_distance_heights
            ):
                reason = reason or "outgoing_players_not_separated"
        if reason:
            event["reason"] = reason
            # This encounter is explicitly unresolved; do not pretend it was fixed.
            for rows in window:
                emit(rows)
                remember([published[d.detection_id] for d in rows])
        else:
            best, scores = _solve(pair, window, tuple(histories[i] for i in canonical), config)
            event.update(
                scores,
                reason="clear_future_motion"
                if scores["accepted"]
                else "insufficient_or_conflicting_future_evidence",
            )
            for rows, orientation in zip(window, best.orientations, strict=True):
                emit(rows, pair, orientation if scores["accepted"] else 0)
                remember([published[d.detection_id] for d in rows])
            if scores["accepted"]:
                aliases[pair[0]], aliases[pair[1]] = canonical[1], canonical[0]
        audit["maximum_future_evidence_seconds"] = max(
            audit["maximum_future_evidence_seconds"], (end - frame) / frame_rate
        )
        audit["events"].append(event)
        index = stop + 1
    output = [published[d.detection_id] for d in records]
    for before, after in zip(records, output, strict=True):
        if replace(after, track_id=before.track_id) != before:
            raise ValueError("Lookahead changed a source measurement beyond its ID")
    for frame in frames:
        identities = [d.track_id for d in output if d.frame_index == frame and _eligible(d)]
        if len(identities) != len(set(identities)):
            raise ValueError("Lookahead created an identity collision")
    audit["changed_observations"] = sum(
        a.track_id != b.track_id for a, b in zip(records, output, strict=True)
    )
    return output, audit
