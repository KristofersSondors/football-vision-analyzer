from copy import deepcopy

import pytest

from football_vision.detection.native_consensus import three_observation_views


def observation(score=.8, x=50., frame=100, **extra):
    return {"image_id": frame, "bbox": [x, 50., 10., 10.], "score": score, **extra}


def views():
    return [{"size": size, "proposals": [observation()], "old_scores": [.9], "partial_scores": [.9],
        "trained_detail_witness": [] if size == 320 else [observation(.6)],
        "witness_old_scores": [] if size == 320 else [.9],
        "witness_partial_scores": [] if size == 320 else [.9]} for size in (320, 640)]


def run(items, **kwargs):
    return three_observation_views(items, last_box=kwargs.get("last_box", [50, 50, 10, 10]),
        output_checkpoint="output-sha", witness_checkpoint=kwargs.get("witness_checkpoint", "witness-sha"))


def test_three_actual_observations_preserve_position_score_and_inputs():
    items = views()
    before = deepcopy(items)
    result = run(items)
    assert [len(v) for v in result] == [1, 1]
    assert result[0][0]["bbox"] == [50, 50, 10, 10] and result[0][0]["score"] == .8
    assert items == before
    assert not result[0][0]["three_observation_evidence"]["position_interpolated"]


def test_a_missing_witness_in_both_scales_cannot_be_filled_by_motion():
    items = views()
    items[1].update(trained_detail_witness=[], witness_old_scores=[], witness_partial_scores=[])
    assert run(items) == [[], []]


@pytest.mark.parametrize("key", ["old_scores", "partial_scores", "witness_old_scores", "witness_partial_scores"])
def test_each_classifier_is_required_on_its_own_actual_box(key):
    items = views()
    if key.startswith("witness"):
        items[1][key] = [.49]
    else:
        items[0][key] = [.49]
    assert run(items) == [[], []]


def test_both_output_views_must_individually_meet_unchanged_foot_floor():
    items = views()
    items[0]["proposals"][0]["score"] = .739
    assert run(items) == [[], []]


def test_witness_cannot_be_the_same_checkpoint_or_another_frame():
    with pytest.raises(ValueError, match="distinct"):
        run(views(), witness_checkpoint="output-sha")
    items = views()
    items[1]["trained_detail_witness"][0]["image_id"] = 101
    with pytest.raises(ValueError, match="Cross-frame"):
        run(items)


def test_spare_is_not_a_witness():
    items = views()
    items[1]["trained_detail_witness"][0]["role"] = "spare_ball"
    assert run(items) == [[], []]


def test_distinct_competing_objects_abstain_instead_of_picking_higher_score():
    items = views()
    for v in items:
        v["proposals"].append(observation(.99, x=80.))
        v["old_scores"].append(.99)
        v["partial_scores"].append(.99)
    assert run(items) == [[], []]


def test_size_guard_or_explicit_anchor_free_spatial_screen():
    assert run(views(), last_box=[50, 50, 1, 1]) == [[], []]
    assert [len(v) for v in run(views(), last_box=None)] == [1, 1]


def test_other_scale_requires_geometric_agreement():
    items = views()
    items[1]["proposals"][0]["bbox"][0] = 58
    assert run(items) == [[], []]


@pytest.mark.parametrize("key,value", [("old_scores", float("inf")), ("partial_scores", 1.01),
    ("witness_old_scores", float("nan")), ("witness_partial_scores", -.1)])
def test_invalid_classifier_probabilities_fail_closed(key, value):
    items = views()
    items[1][key] = [value]
    with pytest.raises(ValueError, match="Invalid actual"):
        run(items)
