from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.tracklet_linking import TrackletLinkConfig, link_player_tracklets


def track(identity, start, stop, *, offset=0, velocity=1, **changes):
    return [
        Detection(
            f"{identity}-{f}",
            f,
            f / 25,
            "player",
            0.9,
            BoundingBox(offset + velocity * f, 0, offset + velocity * f + 10, 30),
            track_id=identity,
            **changes,
        )
        for f in range(start, stop)
    ]


def test_link_agreeing_motion_without_adding_or_changing_measurements():
    source = track(7, 0, 5) + track(12, 7, 12)
    result, report = link_player_tracklets(source, TrackletLinkConfig())
    assert {d.track_id for d in result} == {7}
    assert len(result) == len(source)
    assert result[-1].raw_track_id == 12
    for a, b in zip(source, result):
        assert replace(b, track_id=a.track_id, raw_track_id=a.raw_track_id) == a
    assert len(report["links"]) == 1


def test_global_overlapping_identity_cannot_be_merged():
    source = track(1, 0, 5) + track(2, 7, 12) + track(1, 10, 16)
    result, report = link_player_tracklets(source, TrackletLinkConfig())
    assert result == source
    assert not report["links"]


def test_motion_disagreement_rejected():
    source = track(1, 0, 5) + track(2, 7, 12, offset=30, velocity=-1)
    assert not link_player_tracklets(source, TrackletLinkConfig())[1]["links"]


def test_ambiguous_successors_abstain():
    source = track(1, 0, 5) + track(2, 7, 12) + track(3, 7, 12, offset=1)
    assert not link_player_tracklets(source, TrackletLinkConfig())[1]["links"]


def test_different_known_teams_cannot_link():
    source = track(1, 0, 5, team_label="white", team_confidence=0.9)
    source += track(2, 7, 12, team_label="green", team_confidence=0.9)
    assert not link_player_tracklets(source, TrackletLinkConfig())[1]["links"]


def test_camera_cut_prohibits_link():
    source = track(1, 0, 5) + track(2, 7, 12)
    assert not link_player_tracklets(source, TrackletLinkConfig(), scene_cut_frames=(6,))[1][
        "links"
    ]


def test_long_gap_prohibits_link():
    source = track(1, 0, 5) + track(2, 40, 45)
    assert not link_player_tracklets(source, TrackletLinkConfig())[1]["links"]


def test_rejected_people_untracked_and_ball_remain_untouched():
    excluded = [
        replace(track(2, 7, 8)[0], participant_status="off_field"),
        replace(track(3, 7, 8)[0], label="ball"),
        replace(track(4, 7, 8)[0], track_id=None),
    ]
    source = track(1, 0, 5) + excluded
    result, _ = link_player_tracklets(source, TrackletLinkConfig())
    assert result == source


def test_single_observation_does_not_supply_velocity():
    assert not link_player_tracklets(track(1, 0, 5) + track(2, 7, 8), TrackletLinkConfig())[1][
        "links"
    ]


def test_duplicate_identity_frame_rejected():
    with pytest.raises(ValueError, match="twice"):
        link_player_tracklets(track(1, 0, 5) + track(1, 0, 1), TrackletLinkConfig())


@pytest.mark.parametrize("value", [-1, 0, float("nan"), float("inf")])
def test_invalid_gap_rejected(value):
    with pytest.raises(ValueError):
        TrackletLinkConfig(maximum_gap_seconds=value)
