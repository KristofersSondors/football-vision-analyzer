"""Offline reverse motion association and conservative two-pass identity consensus."""

from collections import Counter, defaultdict
from dataclasses import replace

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import Detection

from .bytetrack import ByteTrackAdapter
from .tracklet_linking import _compatible_team


def reverse_player_tracks(
    records: list[Detection],
    config: TrackingConfig,
    *,
    frame_rate: float,
    frames: list[int],
    scene_cut_frames: tuple[int, ...] = (),
) -> list[Detection]:
    """Reassociate observed boxes in reverse; input identities are never consumed."""
    if (
        not frames
        or frames != sorted(set(frames))
        or any(type(f) is not int or f < 0 for f in frames)
    ):
        raise ValueError("Provide sorted unique nonnegative source frames")
    if not 0 < frame_rate < float("inf"):
        raise ValueError("frame_rate must be finite and positive")
    if len({r.detection_id for r in records}) != len(records):
        raise ValueError("Detection IDs must be unique")
    grouped = {f: [] for f in frames}
    for row in records:
        if row.frame_index not in grouped:
            raise ValueError("Observation outside the supplied frame window")
        if (
            row.label == "player"
            and row.field_filter_accepted
            and row.participant_status != "off_field"
        ):
            grouped[row.frame_index].append(replace(row, track_id=None, raw_track_id=None))
    tracker = ByteTrackAdapter(config, frame_rate=frame_rate)
    identities = {}
    previous = None
    for frame in reversed(frames):
        if previous is not None and any(frame < cut <= previous for cut in scene_cut_frames):
            tracker.reset()
        for row in tracker.update(
            grouped[frame], timestamp_seconds=(frames[-1] - frame) / frame_rate
        ):
            identities[row.detection_id] = row.track_id
        previous = frame
    return [
        replace(row, track_id=identities[row.detection_id], raw_track_id=row.track_id)
        if row.detection_id in identities
        else row
        for row in records
    ]


def consensus_player_aliases(
    forward: list[Detection],
    backward: list[Detection],
    *,
    minimum_support: int = 4,
    minimum_agreement: float = 0.85,
    scene_cut_frames: tuple[int, ...] = (),
) -> tuple[list[Detection], dict]:
    """Merge non-coexisting forward IDs only if one reverse ID strongly supports both."""
    if type(minimum_support) is not int or minimum_support < 2 or not 0.5 < minimum_agreement <= 1:
        raise ValueError("Require integer support >=2 and agreement in (0.5,1]")
    if len(forward) != len(backward):
        raise ValueError("Both passes must contain the same observations")
    groups, votes, occupied = defaultdict(list), defaultdict(Counter), defaultdict(set)
    for a, b in zip(forward, backward, strict=True):
        if replace(b, track_id=a.track_id, raw_track_id=a.raw_track_id) != a:
            raise ValueError("Passes disagree on an observed box, score or timestamp")
        if (
            a.label != "player"
            or a.track_id is None
            or not a.field_filter_accepted
            or a.participant_status == "off_field"
        ):
            continue
        if a.frame_index in occupied[a.track_id]:
            raise ValueError("Duplicate player identity in one frame")
        occupied[a.track_id].add(a.frame_index)
        groups[a.track_id].append(a)
        if b.track_id is not None:
            votes[a.track_id][b.track_id] += 1
    # Rejected people stay untouched, but still reserve their original identities.
    # Otherwise a visible alias could collide with a rejected row of the same ID.
    for row in forward:
        if row.label == "player" and row.track_id in occupied:
            occupied[row.track_id].add(row.frame_index)
    supported = defaultdict(list)
    for identity, rows in groups.items():
        if votes[identity]:
            best, count = votes[identity].most_common(1)[0]
            if count >= minimum_support and count / len(rows) >= minimum_agreement:
                supported[best].append(identity)
    parent = {identity: identity for identity in groups}

    def root(identity):
        while parent[identity] != identity:
            identity = parent[identity]
        return identity

    merges = []
    for reverse_id, members in sorted(supported.items()):
        members.sort()
        for i, a in enumerate(members):
            for b in members[i + 1 :]:
                x, y = root(a), root(b)
                if (
                    x == y
                    or occupied[x] & occupied[y]
                    or not _compatible_team(groups[x], groups[y])
                ):
                    continue
                all_frames = occupied[x] | occupied[y]
                if any(min(all_frames) < cut <= max(all_frames) for cut in scene_cut_frames):
                    continue
                target, source = sorted([x, y])
                parent[source] = target
                occupied[target] |= occupied[source]
                groups[target].extend(groups[source])
                merges.append({"from": source, "to": target, "reverse_identity": reverse_id})
    aliases = {identity: root(identity) for identity in parent}
    output = [
        replace(
            row,
            track_id=aliases[row.track_id],
            raw_track_id=row.raw_track_id if row.raw_track_id is not None else row.track_id,
        )
        if row.label == "player"
        and row.track_id in aliases
        and aliases[row.track_id] != row.track_id
        and row.field_filter_accepted
        and row.participant_status != "off_field"
        else row
        for row in forward
    ]
    return output, {
        "minimum_support": minimum_support,
        "minimum_agreement": minimum_agreement,
        "aliases": aliases,
        "merges": merges,
        "measurements_added": 0,
        "mode": "offline two-pass observed-only; not live or roster identification",
    }
