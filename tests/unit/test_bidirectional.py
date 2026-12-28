from dataclasses import replace

import pytest

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.bidirectional import consensus_player_aliases, reverse_player_tracks


def track(identity, start, stop, *, offset=0):
    return [
        Detection(
            f"{identity}-{f}",
            f,
            f / 25,
            "player",
            0.9,
            BoundingBox(offset + f, 0, offset + f + 10, 30),
            track_id=identity,
        )
        for f in range(start, stop)
    ]


def test_reverse_uses_boxes_not_input_identities():
    source = track(99, 0, 10)
    changed_ids = [replace(row, track_id=991 - frame) for frame, row in enumerate(source)]
    a = reverse_player_tracks(source, TrackingConfig(), frame_rate=25, frames=list(range(10)))
    b = reverse_player_tracks(changed_ids, TrackingConfig(), frame_rate=25, frames=list(range(10)))
    assert [row.track_id for row in a] == [row.track_id for row in b]
    assert len({r.track_id for r in a if r.track_id is not None}) == 1
    for original, final in zip(source, a, strict=True):
        assert (
            replace(final, track_id=original.track_id, raw_track_id=original.raw_track_id)
            == original
        )


def test_reverse_preserves_ball_and_rejected_people():
    source = track(1, 0, 10)
    special = [
        replace(track(2, 4, 5)[0], label="ball"),
        replace(track(3, 4, 5)[0], participant_status="off_field"),
    ]
    final = reverse_player_tracks(
        source + special, TrackingConfig(), frame_rate=25, frames=list(range(10))
    )
    assert final[-2:] == special


def test_reverse_cuts_do_not_recycle_ids():
    source = track(1, 0, 12)
    final = reverse_player_tracks(
        source, TrackingConfig(), frame_rate=25, frames=list(range(12)), scene_cut_frames=(6,)
    )
    before = {r.track_id for r in final if r.frame_index < 6 and r.track_id is not None}
    after = {r.track_id for r in final if r.frame_index >= 6 and r.track_id is not None}
    assert before and after and not before & after


def test_consensus_merges_only_disjoint_supported_ids():
    forward = track(1, 0, 5) + track(2, 7, 12)
    backward = [replace(row, track_id=30) for row in forward]
    result, audit = consensus_player_aliases(forward, backward)
    assert {r.track_id for r in result} == {1}
    assert audit["merges"]
    assert result[-1].raw_track_id == 2


def test_consensus_does_not_join_coexisting_players():
    forward = track(1, 0, 8) + track(2, 5, 12, offset=100)
    backward = [replace(row, track_id=30) for row in forward]
    assert consensus_player_aliases(forward, backward)[0] == forward


def test_consensus_requires_whole_track_agreement():
    forward = track(1, 0, 10) + track(2, 11, 21)
    backward = [replace(row, track_id=30 if i < 15 else 40) for i, row in enumerate(forward)]
    assert consensus_player_aliases(forward, backward)[0] == forward


def test_consensus_cannot_change_observed_measurement():
    forward = track(1, 0, 5)
    backward = [replace(row, confidence=0.8) for row in forward]
    with pytest.raises(ValueError, match="observed box"):
        consensus_player_aliases(forward, backward)


def test_consensus_cannot_merge_known_opponents_or_cut():
    forward = [replace(row, team_label="white", team_confidence=0.9) for row in track(1, 0, 5)]
    forward += [replace(row, team_label="green", team_confidence=0.9) for row in track(2, 7, 12)]
    backward = [replace(row, track_id=30) for row in forward]
    assert not consensus_player_aliases(forward, backward)[1]["merges"]
    neutral = [replace(row, team_label="unknown") for row in forward]
    reverse = [replace(row, track_id=30) for row in neutral]
    assert not consensus_player_aliases(neutral, reverse, scene_cut_frames=(6,))[1]["merges"]


@pytest.mark.parametrize("frames", [[], [0, 0], [2, 1], [-1, 0]])
def test_invalid_frame_windows_rejected(frames):
    with pytest.raises(ValueError):
        reverse_player_tracks([], TrackingConfig(), frame_rate=25, frames=frames)
