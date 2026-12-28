"""Try increasing future horizons, retaining the earliest clear identity decision."""

from dataclasses import replace
from math import floor, isfinite

from football_vision.tracking.lookahead import (
    LookaheadConfig,
    _compatible,
    _contact,
    _distance,
    _eligible,
    _point,
    resolve_player_lookahead,
)
from football_vision.tracking.lookahead_fragments import _permutation, _solve


def resolve_adaptive_lookahead(
    records, *, frames, frame_rate, config, horizons=(1, 2, 3, 5, 10), scene_cut_frames=()
):
    """Only the patience schedule changes; motion, ambiguity and gap guards do not.

    Unresolved encounters advance by the shortest horizon, not by the maximum
    wait. This allows other provisional encounters to be considered. The audit
    records every attempted deadline; output is still offline and measured-only.
    """
    if (
        not horizons
        or list(horizons) != sorted(set(horizons))
        or any(not isfinite(h) or h <= 0 or h > config.seconds for h in horizons)
    ):
        raise ValueError("Require unique increasing positive horizons within the maximum delay")
    resolve_player_lookahead(
        records,
        frames=frames,
        frame_rate=frame_rate,
        config=LookaheadConfig(seconds=0),
        scene_cut_frames=scene_cut_frames,
    )
    steps = [floor(h * frame_rate + 1e-9) for h in horizons]
    if not steps[0]:
        raise ValueError("Shortest adaptive horizon must include at least one frame")
    grouped = {f: [] for f in frames}
    first_seen = {}
    for d in records:
        grouped[d.frame_index].append(d)
        if _eligible(d):
            first_seen[d.track_id] = min(first_seen.get(d.track_id, d.frame_index), d.frame_index)
    aliases, histories, published, events = {}, {}, {}, []

    def emit(frame, rows, mapping):
        if frame in scene_cut_frames:
            histories.clear()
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
            emit(frame, grouped[frame], aliases)
            index += 1
            continue
        _, a, b, canonical = min(candidates, key=lambda c: (c[0], c[1].track_id, c[2].track_id))
        pair = (a.track_id, b.track_id)
        event = {
            "start_frame": frame,
            "source_ids": list(pair),
            "accepted": False,
            "attempts": [],
            "incomplete_horizons": [],
        }
        accepted, chosen_stop, chosen_node = False, None, None
        for seconds, count in zip(horizons, steps, strict=True):
            stop = index + count
            if stop >= len(frames):
                event["incomplete_horizons"].append(seconds)
                continue
            end = frames[stop]
            window = [grouped[f] for f in frames[index : stop + 1]]
            attempt = {
                "seconds": seconds,
                "decision_frame": end,
                "future_evidence_seconds": (end - frame) / frame_rate,
            }
            if any(frame < cut <= end for cut in scene_cut_frames):
                node, evidence = None, {"accepted": False, "reason": "camera_cut"}
            else:
                node, evidence = _solve(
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
            attempt.update(evidence)
            event["attempts"].append(attempt)
            if evidence["accepted"]:
                accepted, chosen_stop, chosen_node = True, stop, node
                event.update(
                    accepted=True,
                    reason="earliest_clear_future_path",
                    chosen_seconds=seconds,
                    decision_frame=end,
                    outgoing_source_ids=evidence["outgoing_source_ids"],
                )
                break
            if evidence["reason"] == "camera_cut":
                break
        if accepted:
            for offset, chosen in enumerate(chosen_node.trace):
                f = frames[index + offset]
                desired = {
                    identity: canonical[target]
                    for target, identity in enumerate(chosen)
                    if identity is not None
                }
                emit(f, grouped[f], _permutation(aliases, desired))
            aliases = _permutation(
                aliases,
                {
                    identity: canonical[target]
                    for target, identity in enumerate(chosen_node.trace[-1])
                },
            )
            index = chosen_stop + 1
        else:
            event["reason"] = (
                "unresolved_after_available_horizons"
                if event["attempts"]
                else "incomplete_future_horizon"
            )
            stop = min(index + steps[0], len(frames) - 1) if event["attempts"] else index
            for f in frames[index : stop + 1]:
                emit(f, grouped[f], aliases)
            index = stop + 1
        events.append(event)
    result = [published[d.detection_id] for d in records]
    if any(replace(b, track_id=a.track_id) != a for a, b in zip(records, result, strict=True)):
        raise ValueError("Adaptive resolver changed a measured observation beyond identity")
    for frame in frames:
        ids = [d.track_id for d in result if d.frame_index == frame and _eligible(d)]
        if len(ids) != len(set(ids)):
            raise ValueError("Adaptive identity collision")
    return result, {
        "events": events,
        "changed_observations": sum(
            a.track_id != b.track_id for a, b in zip(records, result, strict=True)
        ),
        "maximum_future_evidence_seconds": max(
            (a["future_evidence_seconds"] for e in events for a in e["attempts"]), default=0
        ),
        "finalized_through_frame": frames[-1] - steps[-1],
        "limits": "Adaptive two-target motion beam, not streaming or full-scene MHT. "
        "Repeated horizon checks are correlated; acceptance margins are not calibrated probabilities.",
    }
