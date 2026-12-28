"""Experimental clean-view verification of motion-proposed identity corrections.

The scheduler is derived from the frozen adaptive resolver, kept separate so old
experiment hashes and outputs remain reproducible. No neural dependency here.
"""

from dataclasses import dataclass, replace
from math import floor, isfinite

import numpy as np

from football_vision.tracking.boxmot_memory import clean_person_flags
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


@dataclass(frozen=True)
class ViewVerificationConfig:
    minimum_similarity: float = 0.60
    minimum_margin: float = 0.04
    minimum_vote_fraction: float = 0.75
    minimum_support: int = 3
    spacing_frames: int = 3
    capacity: int = 8
    history_seconds: float = 2.0

    def __post_init__(self):
        for value in [self.minimum_similarity, self.minimum_margin, self.minimum_vote_fraction]:
            if not isfinite(value) or not 0 <= value <= 1:
                raise ValueError("View thresholds must be finite within [0, 1]")
        if (
            any(
                type(v) is not int or v < 1
                for v in [self.minimum_support, self.spacing_frames, self.capacity]
            )
            or self.minimum_support > self.capacity
        ):
            raise ValueError("Invalid clean-view support/spacing/capacity")
        if not isfinite(self.history_seconds) or self.history_seconds <= 0:
            raise ValueError("Clean-view history must be finite and positive")


def clean_view_flags(rows):
    """Conservative geometry proxy, not a learned visibility/pose estimator."""
    flags = clean_person_flags(rows, minimum_height=28, maximum_ioa=0.15)
    return [
        flag
        and row.bbox.width >= 6
        and not row.team_conflict
        and row.role not in {"referee", "staff"}
        for row, flag in zip(rows, flags, strict=True)
    ]


def _unit_vectors(features):
    result, dimension = {}, None
    for identity, vector in features.items():
        value = np.asarray(vector, dtype=float)
        if value.ndim != 1 or not value.size or not np.isfinite(value).all():
            raise ValueError("Clean descriptors must be finite nonempty vectors")
        norm = np.linalg.norm(value)
        if norm < 1e-12 or dimension is not None and dimension != len(value):
            raise ValueError("Zero or inconsistent clean descriptors")
        dimension = len(value)
        result[identity] = value / norm
    return result


def verify_changed_segments(node, window, canonical, aliases, galleries, features, config):
    """Verify each changed source-ID segment, including swap-and-back interiors.

    Endpoint similarity alone cannot validate a transient mid-window reassignment.
    An occluded/too-short segment lacks support and must abstain, not auto-pass.
    """
    evidence = {"accepted": False, "segments": []}
    if any(len(galleries.get(i, ())) < config.minimum_support for i in canonical):
        return {**evidence, "reason": "insufficient_clean_incoming_views"}
    banks = [np.asarray([vector for _, vector in galleries[i]]) for i in canonical]
    for target in [0, 1]:
        segments, current, previous = [], [], None
        for rows, assignment in zip(window, node.trace, strict=True):
            source = assignment[target]
            changed = source is not None and aliases.get(source, source) != canonical[target]
            if not changed or source != previous:
                if current:
                    segments.append(current)
                current = []
            if changed:
                row = next(d for d in rows if _eligible(d) and d.track_id == source)
                current.append(row)
            previous = source if changed else None
        if current:
            segments.append(current)
        for segment in segments:
            selected = []
            for row in segment:
                if row.detection_id not in features:
                    continue
                if (
                    not selected
                    or row.frame_index - selected[-1].frame_index >= config.spacing_frames
                ):
                    selected.append(row)
            if len(selected) > config.capacity:
                indices = np.linspace(0, len(selected) - 1, config.capacity, dtype=int)
                selected = [selected[i] for i in indices]
            receipt = {
                "target_identity": canonical[target],
                "source_id": segment[0].track_id,
                "start_frame": segment[0].frame_index,
                "stop_frame": segment[-1].frame_index,
                "clean_observation_ids": [d.detection_id for d in selected],
                "gallery_frames": [[f for f, _ in galleries[i]] for i in canonical],
            }
            evidence["segments"].append(receipt)
            if len(selected) < config.minimum_support:
                return {**evidence, "reason": "insufficient_clean_changed_segment"}
            query = np.asarray([features[d.detection_id] for d in selected])
            scores = []
            for bank in banks:
                similarities = query @ bank.T
                scores.append(np.sort(similarities, axis=1)[:, -min(3, len(bank)) :].mean(1))
            own, other = scores[target], scores[1 - target]
            margin = own - other
            receipt.update(
                median_similarity=float(np.median(own)),
                median_margin=float(np.median(margin)),
                vote_fraction=float(
                    np.mean((own >= config.minimum_similarity) & (margin >= config.minimum_margin))
                ),
            )
            if receipt["median_similarity"] < config.minimum_similarity:
                return {**evidence, "reason": "weak_clean_view_similarity"}
            if receipt["median_margin"] < config.minimum_margin:
                return {**evidence, "reason": "ambiguous_or_conflicting_clean_views"}
            if receipt["vote_fraction"] < config.minimum_vote_fraction:
                return {**evidence, "reason": "inconsistent_clean_view_votes"}
    if not evidence["segments"]:
        return {**evidence, "reason": "no_changed_segment_to_verify"}
    return {**evidence, "accepted": True, "reason": "clean_changed_segments_supported"}


def resolve_verified_lookahead(
    records,
    *,
    frames,
    frame_rate,
    config,
    clean_features,
    verification=None,
    horizons=(1, 2, 3, 5, 10),
    scene_cut_frames=(),
):
    """Motion still proposes; appearance can only veto, never create a new path."""
    verification = verification or ViewVerificationConfig()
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
        raise ValueError("Shortest horizon must include at least one frame")
    grouped, first_seen = {f: [] for f in frames}, {}
    for row in records:
        grouped[row.frame_index].append(row)
        if _eligible(row):
            first_seen[row.track_id] = min(
                first_seen.get(row.track_id, row.frame_index), row.frame_index
            )
    source_ids = {d.detection_id for d in records}
    if not set(clean_features) <= source_ids:
        raise ValueError("Descriptor ID not present in source observations")
    vectors = _unit_vectors(clean_features)
    permitted = set()
    for batch in grouped.values():
        permitted.update(
            d.detection_id
            for d, clean in zip(batch, clean_view_flags(batch), strict=True)
            if clean and _eligible(d)
        )
    if not set(vectors) <= permitted:
        raise ValueError("Descriptor supplied for a non-clean or ineligible source observation")
    aliases, histories, published, galleries, events = {}, {}, {}, {}, []

    def emit(frame, rows, mapping):
        if frame in scene_cut_frames:
            histories.clear()
            galleries.clear()
        for d in rows:
            if not _eligible(d):
                published[d.detection_id] = d
                continue
            identity = mapping.get(d.track_id, d.track_id)
            result = replace(d, track_id=identity) if identity != d.track_id else d
            published[d.detection_id] = result
            histories[identity] = (histories.get(identity, ()) + (_point(result),))[-5:]
            if d.detection_id in vectors:
                bank = galleries.setdefault(identity, [])
                if not bank or frame - bank[-1][0] >= verification.spacing_frames:
                    bank.append((frame, vectors[d.detection_id]))
                    galleries[identity] = bank[-verification.capacity :]
        minimum = frame - verification.history_seconds * frame_rate
        for identity in list(galleries):
            galleries[identity] = [(f, v) for f, v in galleries[identity] if f >= minimum]
            if not galleries[identity]:
                del galleries[identity]

    index = 0
    while index < len(frames):
        frame = frames[index]
        if frame in scene_cut_frames:
            histories.clear()
            galleries.clear()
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
                        and a.timestamp_seconds - histories[identity][-1][0]
                        <= 1 / frame_rate + 1e-6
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
        chosen_stop, chosen_node = None, None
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
            if evidence["accepted"]:
                view = verify_changed_segments(
                    node, window, canonical, aliases, galleries, vectors, verification
                )
                attempt["motion_accepted"] = True
                attempt["view_verification"] = view
                if not view["accepted"]:
                    attempt.update(accepted=False, reason=view["reason"])
            event["attempts"].append(attempt)
            if attempt["accepted"]:
                chosen_stop, chosen_node = stop, node
                event.update(
                    accepted=True,
                    chosen_seconds=seconds,
                    decision_frame=end,
                    reason="motion_and_clean_views_supported",
                    outgoing_source_ids=evidence["outgoing_source_ids"],
                )
                break
            if evidence["reason"] == "camera_cut":
                break
        if chosen_node is not None:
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
        raise ValueError("Verified lookahead changed a measured observation beyond identity")
    for frame in frames:
        ids = [d.track_id for d in result if d.frame_index == frame and _eligible(d)]
        if len(ids) != len(set(ids)):
            raise ValueError("Verified lookahead identity collision")
    return result, {
        "events": events,
        "changed_observations": sum(
            a.track_id != b.track_id for a, b in zip(records, result, strict=True)
        ),
        "maximum_future_evidence_seconds": max(
            (a["future_evidence_seconds"] for e in events for a in e["attempts"]), default=0
        ),
        "finalized_through_frame": frames[-1] - steps[-1],
        "limits": "Appearance only verifies motion-proposed changed segments. Geometry is a visibility proxy; "
        "same-kit views and already contaminated source histories can remain ambiguous. "
        "Not a new detector, global tracker, measured hidden trajectory or streaming endpoint.",
    }
