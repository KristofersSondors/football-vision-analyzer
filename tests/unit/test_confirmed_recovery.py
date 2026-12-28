import copy

import pytest

from football_vision.detection.confirmed_recovery import confirmed_ball_recovery


def prediction(frame=1, score=0.8, x=100):
    return {"image_id": frame, "category_id": 1, "score": score, "bbox": [x, 100, 10, 10]}


def run(primary=None, zoom=None, full=None, independent=None, allowed=None, frames=None, cuts=None):
    return confirmed_ball_recovery(
        primary or {},
        zoom or {1: [prediction()]},
        full or {1: [prediction(score=0.1)]},
        independent or {},
        allowed if allowed is not None else {1: {(100, 100, 10, 10)}},
        frame_indices=frames or [1],
        cut_frames=cuts,
    )


def test_primary_preserved_even_outside_pitch_and_input_immutable():
    original = {1: [prediction(score=0.5), prediction(score=0.7, x=300)]}
    before = copy.deepcopy(original)
    assert run(primary=original, allowed={}) == original[1]
    assert original == before


def test_recovery_needs_pitch_scale_and_checkpoint_or_neighbor():
    assert not run()
    assert not run(independent={1: [prediction()]}, allowed={})
    assert not run(independent={1: [prediction()]}, full={1: [prediction(x=800)]})
    result = run(independent={1: [prediction()]})
    assert result[0]["score"] == 0.8
    assert result[0]["recovery"]["independent_checkpoint_confirmed"]


def test_adjacent_observation_support_without_invented_positions():
    result = run(primary={2: [prediction(frame=2, x=105)]}, frames=[1, 2])
    assert len(result) == 2
    assert result[0]["bbox"] == [100, 100, 10, 10]
    assert result[0]["recovery"]["neighbor_frames"] == [2]


def test_camera_cut_blocks_neighbor_support():
    result = run(primary={2: [prediction(frame=2)]}, frames=[1, 2], cuts={2})
    assert len(result) == 1 and result[0]["image_id"] == 2


def test_sparse_frames_do_not_supply_temporal_evidence():
    result = run(primary={3: [prediction(frame=3)]}, frames=[1, 3])
    assert len(result) == 1 and result[0]["image_id"] == 3


def test_invalid_frame_order_rejected():
    with pytest.raises(ValueError):
        run(frames=[2, 1])
