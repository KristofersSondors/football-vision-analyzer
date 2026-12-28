"""Bounded two-target motion hypotheses that can follow newly born source IDs."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, replace

from football_vision.tracking.lookahead import (
    LookaheadConfig,
    _advance,
    _compatible,
    _contact,
    _distance,
    _eligible,
    _point,
    resolve_player_lookahead,
)


@dataclass(frozen=True)
class _Node:
    cost: float
    histories: tuple
    trace: tuple
    missing: tuple[int, int]


def _permutation(aliases, desired):
    """Complete desired current-frame assignments into a bijection, never aliases."""
    result = dict(aliases)
    for source, target in desired.items():
        result.setdefault(source, source)
        result.setdefault(target, target)
    for source, target in desired.items():
        owner = next((i for i, value in result.items() if value == target), target)
        result.setdefault(owner, owner)
        result[source], result[owner] = result[owner], result[source]
    if len(set(result.values())) != len(result):
        raise ValueError("Current-frame identity permutation collided")
    return result


def _solve(window, pair, canonical, anchors, incoming, aliases, first_seen, start, fps, config):
    nodes = [_Node(0.0, anchors, (), (0, 0))]
    baseline_cost = 0.0
    baseline_history = list(anchors)
    miss_penalty = 0.08
    for rows in window:
        lookup = {d.track_id: d for d in rows if _eligible(d)}
        permitted = {
            identity: d
            for identity, d in lookup.items()
            if identity in pair or first_seen[identity] >= start
        }
        # Any currently observed original identity must be accounted for. A beam
        # may not ignore an inconvenient measured original player to lower cost.
        mandatory = set(pair) & set(lookup)
        for target, identity in enumerate(pair):
            if identity in lookup:
                baseline_history[target], error = _advance(
                    baseline_history[target], lookup[identity]
                )
                baseline_cost += error
            else:
                baseline_cost += miss_penalty
        branches = []
        for node in nodes:
            options = []
            for target in [0, 1]:
                choices = []
                for identity, row in permitted.items():
                    origin_team = incoming[target].team_label
                    if (
                        row.team_conflict
                        or row.role in {"referee", "staff"}
                        or origin_team not in {"", "unknown"}
                        and row.team_label not in {"", "unknown", origin_team}
                    ):
                        continue
                    history, error = _advance(node.histories[target], row)
                    if error <= 0.6:
                        choices.append((error, identity, history))
                choices = sorted(choices, key=lambda c: (c[0], c[1]))[:4]
                if node.missing[target] / fps < config.maximum_missing_seconds:
                    choices.append((miss_penalty, None, node.histories[target]))
                options.append(choices)
            for first in options[0]:
                for second in options[1]:
                    chosen = (first[1], second[1])
                    used = {i for i in chosen if i is not None}
                    if len(used) != sum(i is not None for i in chosen) or not mandatory.issubset(
                        used
                    ):
                        continue
                    if all(i is not None for i in chosen) and not _compatible(
                        lookup[chosen[0]], lookup[chosen[1]]
                    ):
                        continue
                    missing = tuple(
                        0 if chosen[i] is not None else node.missing[i] + 1 for i in [0, 1]
                    )
                    if any(gap / fps > config.maximum_missing_seconds + 1e-9 for gap in missing):
                        continue
                    cost = node.cost + first[0] + second[0]
                    if node.trace:
                        cost += config.transition_penalty * sum(
                            a is not None and b is not None and a != b
                            for a, b in zip(node.trace[-1], chosen, strict=True)
                        )
                    branches.append(
                        _Node(cost, (first[2], second[2]), node.trace + (chosen,), missing)
                    )
        if not branches:
            return None, {"accepted": False, "reason": "no_feasible_measured_path"}
        # Keep up to two timing histories for each current assignment, then cap
        # total beam. No GT, future beyond the boundary, or detector-score boosts.
        groups = defaultdict(list)
        for node in sorted(branches, key=lambda n: (n.cost, str(n.trace))):
            if len(groups[node.trace[-1]]) < 2:
                groups[node.trace[-1]].append(node)
        representatives = [values[0] for values in groups.values()]
        others = [node for values in groups.values() for node in values[1:]]
        limit = 2 * config.beam_per_orientation
        nodes = (
            sorted(representatives, key=lambda n: (n.cost, str(n.trace)))
            + sorted(others, key=lambda n: (n.cost, str(n.trace)))
        )[:limit]
    settled = []
    for node in nodes:
        outgoing = node.trace[-1]
        if any(identity is None for identity in outgoing) or any(
            pairing != outgoing for pairing in node.trace[-5:]
        ):
            continue
        valid = True
        for rows in window[-5:]:
            lookup = {d.track_id: d for d in rows if _eligible(d)}
            if (
                not all(i in lookup for i in outgoing)
                or _distance(lookup[outgoing[0]], lookup[outgoing[1]])
                < config.separation_distance_heights
            ):
                valid = False
                break
        if valid:
            settled.append(node)
    if not settled:
        return None, {"accepted": False, "reason": "no_stable_separated_outgoing_pair"}
    best = min(settled, key=lambda n: (n.cost, str(n.trace)))
    alternatives = [n for n in settled if n.trace[-1] != best.trace[-1]]
    margin = min((n.cost - best.cost for n in alternatives), default=0.0)
    gain = baseline_cost - best.cost
    changed = any(
        identity is not None and aliases.get(identity, identity) != canonical[target]
        for chosen in best.trace
        for target, identity in enumerate(chosen)
    )
    accepted = changed and gain >= config.minimum_cost_gain and margin >= config.minimum_cost_margin
    # A previously established third person near the chosen paths makes this
    # local two-target explanation insufficient, even if its motion cost wins.
    for rows, chosen in zip(window, best.trace, strict=True):
        lookup = {d.track_id: d for d in rows if _eligible(d)}
        subjects = [lookup[i] for i in chosen if i is not None]
        outsiders = [d for i, d in lookup.items() if i not in pair and first_seen[i] < start]
        if any(_contact(subject, other, config) for subject in subjects for other in outsiders):
            return best, {"accepted": False, "reason": "established_third_person_interference"}
    return best, {
        "accepted": accepted,
        "reason": "clear_future_fragment_path" if accepted else "insufficient_path_margin_or_gain",
        "baseline_motion_cost": baseline_cost,
        "best_motion_cost": best.cost,
        "competing_outgoing_margin": margin,
        "cost_gain": gain,
        "outgoing_source_ids": list(best.trace[-1]),
        "hypotheses_at_decision": len(nodes),
    }


def resolve_fragment_lookahead(records, *, frames, frame_rate, config, scene_cut_frames=()):
    # Reuse source/timestamp/collision/cut validation, not the first resolver's decisions.
    resolve_player_lookahead(
        records,
        frames=frames,
        frame_rate=frame_rate,
        config=LookaheadConfig(seconds=0),
        scene_cut_frames=scene_cut_frames,
    )
    delay = math.floor(config.seconds * frame_rate + 1e-9)
    if delay == 0:
        return list(records), {
            "events": [],
            "changed_observations": 0,
            "maximum_future_evidence_seconds": 0.0,
            "finalized_through_frame": frames[-1],
        }
    grouped = {frame: [] for frame in frames}
    first_seen = {}
    for d in records:
        grouped[d.frame_index].append(d)
        if _eligible(d):
            first_seen[d.track_id] = min(first_seen.get(d.track_id, d.frame_index), d.frame_index)
    aliases, histories, published, events = {}, {}, {}, []

    def emit(rows, mapping):
        for d in rows:
            if not _eligible(d):
                published[d.detection_id] = d
            else:
                identity = mapping.get(d.track_id, d.track_id)
                result = replace(d, track_id=identity) if identity != d.track_id else d
                published[d.detection_id] = result
                histories[identity] = (histories.get(identity, ()) + (_point(result),))[-5:]

    index = 0
    while index < len(frames):
        frame = frames[index]
        if frame in scene_cut_frames:
            histories.clear()
        people = sorted([d for d in grouped[frame] if _eligible(d)], key=lambda d: d.track_id)
        candidates = []
        for i, a in enumerate(people):
            for b in people[i + 1 :]:
                canonical = tuple(aliases.get(d.track_id, d.track_id) for d in [a, b])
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
                    candidates.append((_distance(a, b), a, b, canonical))
        if not candidates:
            emit(grouped[frame], aliases)
            index += 1
            continue
        _, a, b, canonical = min(candidates, key=lambda c: (c[0], c[1].track_id, c[2].track_id))
        pair = (a.track_id, b.track_id)
        stop = index + delay
        if stop >= len(frames):
            events.append(
                {"start_frame": frame, "accepted": False, "reason": "incomplete_future_horizon"}
            )
            emit(grouped[frame], aliases)
            index += 1
            continue
        end = frames[stop]
        window = [grouped[f] for f in frames[index : stop + 1]]
        event = {
            "start_frame": frame,
            "decision_frame": end,
            "source_ids": list(pair),
            "future_evidence_seconds": (end - frame) / frame_rate,
        }
        if any(frame < cut <= end for cut in scene_cut_frames):
            best, evidence = None, {"accepted": False, "reason": "camera_cut"}
        else:
            best, evidence = _solve(
                window,
                pair,
                canonical,
                tuple(histories[i] for i in canonical),
                (a, b),
                aliases,
                first_seen,
                frame,
                frame_rate,
                config,
            )
        event.update(evidence)
        if evidence["accepted"]:
            for rows, chosen in zip(window, best.trace, strict=True):
                desired = {
                    identity: canonical[target]
                    for target, identity in enumerate(chosen)
                    if identity is not None
                }
                emit(rows, _permutation(aliases, desired))
            aliases = _permutation(
                aliases,
                {identity: canonical[target] for target, identity in enumerate(best.trace[-1])},
            )
        else:
            for rows in window:
                emit(rows, aliases)
        events.append(event)
        index = stop + 1
    output = [published[d.detection_id] for d in records]
    if any(replace(b, track_id=a.track_id) != a for a, b in zip(records, output, strict=True)):
        raise ValueError("Fragment lookahead changed a measured source beyond identity")
    for frame in frames:
        ids = [d.track_id for d in output if d.frame_index == frame and _eligible(d)]
        if len(ids) != len(set(ids)):
            raise ValueError("Fragment lookahead identity collision")
    return output, {
        "events": events,
        "changed_observations": sum(
            a.track_id != b.track_id for a, b in zip(records, output, strict=True)
        ),
        "maximum_future_evidence_seconds": max(
            (e.get("future_evidence_seconds", 0) for e in events), default=0.0
        ),
        "finalized_through_frame": frames[-1] - delay,
        "limits": "Bounded local two-target beam, allows new observed IDs. Not full-scene MHT, "
        "appearance-aware tracking, detection recovery or a streaming endpoint.",
    }
