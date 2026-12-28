from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.observed_player_bridges import recover_observed_player_bridges


def player(frame, *, identity=1, confidence=0.8, x=0):
    return Detection(
        f"{frame}-{identity}-{x}",
        frame,
        frame / 25,
        "player",
        confidence,
        BoundingBox(x, 0, x + 20, 60),
        track_id=identity,
    )


def weak(frame, x=0):
    return player(frame, identity=None, confidence=0.2, x=x)


def test_only_actual_supported_weak_boxes_are_added_and_strong_ids_unchanged():
    strong = [player(0), player(5)]
    candidates = [weak(f) for f in [1, 2, 3]]
    output, audit = recover_observed_player_bridges(strong, candidates)
    assert audit["added_actual_weak_observations"] == 3
    assert {r.frame_index for r in output} == {0, 1, 2, 3, 5}  # no invented frame4
    assert [r for r in output if r.confidence >= 0.35] == strong
    for row in output:
        if row.confidence < 0.35:
            source = next(r for r in candidates if r.detection_id == row.detection_id)
            assert replace(row, track_id=None) == source


def test_no_future_endpoint_means_no_recovery():
    output, audit = recover_observed_player_bridges([player(0)], [weak(f) for f in [1, 2, 3]])
    assert output == [player(0)]
    assert audit["added_actual_weak_observations"] == 0


def test_ambiguous_geometry_different_players_and_isolated_proposals_abstain():
    for strong, candidates in [
        ([player(0), player(5)], [weak(1)]),
        ([player(0), player(5)], [weak(f, 100) for f in [1, 2, 3]]),
        (
            [player(0), player(5), player(0, identity=2, x=1), player(5, identity=2, x=1)],
            [weak(f) for f in [1, 2, 3]],
        ),
    ]:
        output, audit = recover_observed_player_bridges(strong, candidates)
        assert len(output) == len(strong)
        assert audit["added_actual_weak_observations"] == 0


def test_low_scores_long_gaps_and_rejected_people_are_not_recovered():
    for strong, candidates in [
        ([player(0), player(100)], [weak(f) for f in [1, 2, 3]]),
        ([player(0), player(5)], [replace(weak(f), confidence=0.1) for f in [1, 2, 3]]),
        (
            [player(0), player(5)],
            [replace(weak(f), field_filter_accepted=False) for f in [1, 2, 3]],
        ),
    ]:
        output, _ = recover_observed_player_bridges(strong, candidates)
        assert len(output) == len(strong)


def test_duplicate_sources_or_weak_seeded_path_is_rejected():
    with pytest.raises(ValueError, match="unique"):
        recover_observed_player_bridges([player(0), player(0)], [])
    with pytest.raises(ValueError, match="seeded"):
        recover_observed_player_bridges([player(0, confidence=0.2)], [])
