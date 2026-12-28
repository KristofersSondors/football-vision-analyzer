from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.bidirectional import consensus_player_aliases
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets


def track(identity, start, stop):
    return [
        Detection(
            f"{identity}-{f}",
            f,
            f / 25,
            "player",
            0.9,
            BoundingBox(f, 0, f + 10, 30),
            track_id=identity,
        )
        for f in range(start, stop)
    ]


def test_rejected_observation_still_reserves_identity_in_its_frame():
    source = track(1, 0, 5) + track(2, 7, 12)
    source.append(replace(track(1, 8, 9)[0], participant_status="off_field"))
    assert not link_player_tracklets(source, TrackletLinkConfig())[1]["links"]
    reverse = [replace(row, track_id=30) for row in source]
    assert not consensus_player_aliases(source, reverse)[1]["merges"]


def test_known_team_conflict_abstains_from_identity_merging():
    source = track(1, 0, 5) + [replace(row, team_conflict=True) for row in track(2, 7, 12)]
    assert not link_player_tracklets(source, TrackletLinkConfig())[1]["links"]
    reverse = [replace(row, track_id=30) for row in source]
    assert not consensus_player_aliases(source, reverse)[1]["merges"]


def test_track_crossing_a_known_cut_requires_upstream_reset():
    with pytest.raises(ValueError, match="reset identities"):
        link_player_tracklets(track(1, 0, 12), TrackletLinkConfig(), scene_cut_frames=(6,))


@pytest.mark.parametrize("value", [True, 2.5, -1, 1])
def test_observation_counts_are_integers_at_least_two(value):
    with pytest.raises(ValueError):
        TrackletLinkConfig(minimum_observations=value)


def test_chain_aliases_have_no_duplicate_frame_ids():
    source = track(1, 0, 5) + track(2, 7, 12) + track(3, 14, 19)
    result, audit = link_player_tracklets(source, TrackletLinkConfig(maximum_gap_seconds=0.2))
    assert len(audit["links"]) == 2
    assert {r.track_id for r in result} == {1}
