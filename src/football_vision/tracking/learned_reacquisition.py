"""Offline learned verification of observed-only, short-gap identity joins."""

from collections import defaultdict
from dataclasses import replace

import numpy as np

from football_vision.tracking.lookahead_verified import _unit_vectors
from football_vision.tracking.tracklet_linking import _foot, link_player_tracklets


def recover_player_fragments(
    records,
    motion_config,
    *,
    reference_features,
    query_features,
    minimum_similarity=0.65,
    minimum_margin=0.08,
    minimum_votes=0.75,
    scene_cut_frames=(),
):
    """Motion proposes aliases; independent learned endpoint evidence may veto.

    Future measured endpoint views are used. This is not a streaming tracker,
    position recovery, anatomical visibility model or verified roster identity.
    """
    for value in [minimum_similarity, minimum_margin, minimum_votes]:
        if not np.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Learned endpoint thresholds must be finite in [0,1]")
    reference_features, query_features = (
        _unit_vectors(reference_features),
        _unit_vectors(query_features),
    )
    ids = {d.detection_id for d in records}
    if not set(reference_features) <= ids or not set(query_features) <= ids:
        raise ValueError("Endpoint descriptor does not belong to measured source observations")
    dimensions = {len(v) for v in [*reference_features.values(), *query_features.values()]}
    if len(dimensions) > 1:
        raise ValueError("Reference/query feature dimensions differ")
    _, proposals = link_player_tracklets(records, motion_config, scene_cut_frames=scene_cut_frames)
    grouped, occupied = defaultdict(list), defaultdict(set)
    for row in records:
        if row.label == "player" and row.track_id is not None:
            occupied[row.track_id].add(row.frame_index)
            if row.field_filter_accepted and row.participant_status != "off_field":
                grouped[row.track_id].append(row)
    for rows in grouped.values():
        rows.sort(key=lambda d: d.frame_index)

    def endpoint(identity, frame, incoming, features):
        rows = (
            [r for r in grouped[identity] if frame - 24 <= r.frame_index <= frame]
            if incoming
            else [r for r in grouped[identity] if frame <= r.frame_index <= frame + 24]
        )
        if incoming:
            rows.reverse()
        consecutive, previous = [], None
        for row in rows:
            if previous is not None and abs(row.frame_index - previous) != 1:
                break
            consecutive.append(row)
            previous = row.frame_index
        selected = []
        for row in consecutive:
            if row.detection_id in features and (
                not selected or abs(row.frame_index - selected[-1].frame_index) >= 3
            ):
                selected.append(row)
        return selected[:8]

    def scores(query, bank):
        similarity = (
            np.asarray([query_features[d.detection_id] for d in query])
            @ np.asarray([reference_features[d.detection_id] for d in bank]).T
        )
        return np.sort(similarity, axis=1)[:, -min(3, len(bank)) :].mean(axis=1)

    parent = {identity: identity for identity in grouped}

    def root(identity):
        while parent[identity] != identity:
            identity = parent[identity]
        return identity

    audits, accepted = [], []
    for link in proposals["links"]:
        first, second = link["from_raw_id"], link["to_raw_id"]
        bank = endpoint(first, link["last_frame"], True, reference_features)
        query = endpoint(second, link["first_frame"], False, query_features)
        audit = {
            **link,
            "accepted": False,
            "reference_detection_ids": [d.detection_id for d in bank],
            "query_detection_ids": [d.detection_id for d in query],
        }
        audits.append(audit)
        if len(bank) < 3 or len(query) < 3:
            audit["reason"] = "insufficient_endpoint_support"
            continue
        own = scores(query, bank)
        rivals = []
        first_query = next(r for r in grouped[second] if r.frame_index == link["first_frame"])
        for other, rows in grouped.items():
            if other in {first, second} or occupied[other] & occupied[second]:
                continue
            previous = [r for r in rows if r.frame_index < link["first_frame"]]
            if not previous:
                continue
            last = previous[-1]
            dt = first_query.timestamp_seconds - last.timestamp_seconds
            if not 0 < dt <= motion_config.maximum_gap_seconds:
                continue
            if (
                np.linalg.norm(_foot(first_query) - _foot(last))
                / min(first_query.bbox.height, last.bbox.height)
                > 0.5 + 2 * dt
            ):
                continue
            competitor = endpoint(other, last.frame_index, True, reference_features)
            if len(competitor) >= 3:
                rivals.append(scores(query, competitor))
        margin = own - np.max(rivals, axis=0) if rivals else np.ones(len(own))
        votes = np.mean((own >= minimum_similarity) & (margin >= minimum_margin))
        audit.update(
            median_similarity=float(np.median(own)),
            median_margin=float(np.median(margin)),
            vote_fraction=float(votes),
            rival_count=len(rivals),
        )
        if (
            np.median(own) < minimum_similarity
            or np.median(margin) < minimum_margin
            or votes < minimum_votes
        ):
            audit["reason"] = "weak_or_ambiguous_endpoint_evidence"
            continue
        a, b = root(first), root(second)
        if a == b or occupied[a] & occupied[b]:
            audit["reason"] = "coexistence_or_existing_alias"
            continue
        target, source = sorted([a, b])
        parent[source] = target
        occupied[target] |= occupied[source]
        accepted.append(link)
        audit.update(accepted=True, reason="mutual_motion_and_learned_endpoint_support")
    aliases = {identity: root(identity) for identity in grouped}
    output = [
        replace(
            row,
            track_id=aliases[row.track_id],
            raw_track_id=row.raw_track_id if row.raw_track_id is not None else row.track_id,
        )
        if row.label == "player"
        and row.field_filter_accepted
        and row.participant_status != "off_field"
        and row.track_id in aliases
        and aliases[row.track_id] != row.track_id
        else row
        for row in records
    ]
    if any(
        replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id) != before
        for before, after in zip(records, output, strict=True)
    ):
        raise ValueError("Observed-only recovery altered a measurement")
    return output, {
        "motion_proposals": proposals["links"],
        "endpoint_checks": audits,
        "accepted_links": accepted,
        "aliases": aliases,
        "measurements_added": 0,
        "observations_removed": 0,
        "mode": "offline measured-only identity recovery",
    }
