from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.fragment_assignment import assign_player_fragments
from football_vision.tracking.tracklet_linking import TrackletLinkConfig


def player(frame, identity, x):
    return Detection(
        detection_id=f"{frame}-{identity}",
        frame_index=frame,
        timestamp_seconds=frame / 25,
        label="player",
        confidence=0.8,
        bbox=BoundingBox(x, 0, x + 20, 60),
        track_id=identity,
    )


def fixture(swapped):
    return [
        player(f, i, x)
        for f in [0, 1, 2, 3, 4, 8, 9, 10, 11, 12]
        for i, x in [(1, 100 if swapped and f >= 8 else 0), (2, 0 if swapped and f >= 8 else 100)]
    ]


def test_fragment_local_links_can_correct_ids_that_coexisted_earlier():
    original = fixture(True)
    output, audit = assign_player_fragments(
        original, TrackletLinkConfig(maximum_gap_seconds=1, maximum_prediction_error_heights=1)
    )
    assert audit["cross_id_links"] == 2
    assert len({r.track_id for r in output if r.bbox.x1 == 0}) == 1
    assert len({r.track_id for r in output if r.bbox.x1 == 100}) == 1
    assert len(output) == len(original)
    for before, after in zip(original, output):
        assert replace(after, track_id=before.track_id, raw_track_id=before.raw_track_id) == before


def test_correct_source_continuity_and_missing_frame_positions_are_preserved():
    original = fixture(False)
    output, audit = assign_player_fragments(
        original, TrackletLinkConfig(maximum_gap_seconds=1, maximum_prediction_error_heights=1)
    )
    assert audit["cross_id_links"] == 0
    assert len({r.track_id for r in output if r.bbox.x1 == 0}) == 1
    assert {r.frame_index for r in output} == {r.frame_index for r in original}


def test_short_gap_limit_does_not_force_a_new_cross_id_assignment():
    _, audit = assign_player_fragments(
        fixture(True),
        TrackletLinkConfig(maximum_gap_seconds=0.1, maximum_prediction_error_heights=1),
    )
    assert audit["cross_id_links"] == 0


def test_duplicate_source_or_simultaneous_identity_is_rejected():
    row = player(0, 1, 0)
    with pytest.raises(ValueError, match="Duplicate"):
        assign_player_fragments([row, row], TrackletLinkConfig())
    with pytest.raises(ValueError, match="twice"):
        assign_player_fragments([row, replace(row, detection_id="other")], TrackletLinkConfig())


def test_untracked_observations_remain_untracked_and_no_roster_is_imposed():
    rows = [replace(player(0, 1, 0), track_id=None)]
    output, _ = assign_player_fragments(rows, TrackletLinkConfig())
    assert output == rows
