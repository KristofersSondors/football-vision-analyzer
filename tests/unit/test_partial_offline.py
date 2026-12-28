from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.tracking.partial_offline import confirm_partial_body_observations


def ball(identifier, frame, x, y, *, size=10, score=.8, track=10):
    return Detection(identifier, frame, frame / 25, "ball", score,
                     BoundingBox(x - size / 2, y - size / 2, x + size / 2, y + size / 2),
                     role="ball", track_id=track)


def fixture():
    observed = [ball("left", 0, 20, 20), ball("right", 10, 60, 20)]
    candidate = ball("f5-partial-contact-0", 5, 40, 20, score=.65, track=None)
    return observed, candidate, {"left", "right", candidate.detection_id}


def test_only_actual_candidate_position_is_associated_without_changing_confidence():
    observed, candidate, field = fixture()
    result, report = confirm_partial_body_observations(observed, [candidate], on_field_ids=field, foot_ids=set())
    added = next(d for d in result if d.detection_id == candidate.detection_id)
    assert added.bbox == candidate.bbox and added.confidence == candidate.confidence
    assert added.track_id == 10 and report["added_observed_positions"] == 1
    assert not report["evidence"][0]["position_interpolated"]
    assert {d.frame_index for d in result} == {0, 5, 10}  # Never fills unseen frames.


@pytest.mark.parametrize("failure", ["no_past", "no_future", "cut", "off_field", "foot", "spare", "ambiguous", "far", "different_identity", "long_gap"])
def test_unconfirmed_ambiguous_off_field_or_foot_candidates_abstain(failure):
    observed, candidate, field = fixture()
    candidates, foot, cuts = [candidate], set(), set()
    if failure == "no_past":
        observed = observed[1:]
    elif failure == "no_future":
        observed = observed[:1]
    elif failure == "cut":
        cuts = {4}
    elif failure == "off_field":
        field.remove(candidate.detection_id)
    elif failure == "foot":
        foot.add(candidate.detection_id)
    elif failure == "spare":
        candidates = [replace(candidate, role="spare_ball")]
    elif failure == "ambiguous":
        candidates.append(replace(candidate, detection_id="other-partial-contact-0"))
    elif failure == "far":
        candidates = [replace(candidate, bbox=BoundingBox(100, 100, 110, 110))]
    elif failure == "different_identity":
        observed[1] = replace(observed[1], track_id=11)
    elif failure == "long_gap":
        observed[1] = replace(observed[1], timestamp_seconds=1.)
    result, report = confirm_partial_body_observations(observed, candidates, on_field_ids=field, foot_ids=foot, cut_frames=cuts)
    assert result == observed and report["added_observed_positions"] == 0


def test_only_large_weak_foot_outlier_is_suppressed_inside_confirmed_window():
    observed, candidate, field = fixture()
    wrong = ball("large-foot", 6, 70, 80, size=20, score=.75)
    real_at_feet = ball("real-small-ball", 7, 48, 20, score=.79)
    unrelated = ball("unrelated-foot", 20, 90, 90, size=20, score=.75)
    observed += [wrong, real_at_feet, unrelated]
    field.update(d.detection_id for d in observed)
    result, report = confirm_partial_body_observations(observed, [candidate], on_field_ids=field,
        foot_ids={wrong.detection_id, real_at_feet.detection_id, unrelated.detection_id})
    ids = {d.detection_id for d in result}
    assert wrong.detection_id not in ids
    assert real_at_feet.detection_id in ids and unrelated.detection_id in ids
    assert report["suppressed_foot_outliers"] == 1
