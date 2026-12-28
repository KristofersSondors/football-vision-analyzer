import copy

import pytest

from football_vision.detection.confuser_guard import guard_ball_predictions


def prediction(score=0.1):
    return {
        "image_id": 1,
        "score": 0.8,
        "bbox": [100, 100, 10, 10],
        "crop_verifier_ball_score": score,
    }


def test_negative_crop_without_scale_confirmation_rejected():
    accepted, rejected = guard_ball_predictions([prediction()], [])
    assert not accepted and len(rejected) == 1


def test_confirmed_actual_ball_not_suppressed_even_with_negative_crop_score():
    p = prediction()
    before = copy.deepcopy(p)
    accepted, rejected = guard_ball_predictions(
        [p], [{"image_id": 1, "score": 0.5, "bbox": [100, 100, 10, 10]}]
    )
    assert not rejected and accepted[0]["score"] == 0.8
    assert p == before


def test_positive_stationary_ball_needs_no_motion_or_field_location_exception():
    accepted, _ = guard_ball_predictions([prediction(0.5)], [])
    assert len(accepted) == 1


def test_confirmation_on_different_object_cannot_rescue_mark():
    accepted, _ = guard_ball_predictions(
        [prediction()], [{"image_id": 1, "score": 0.9, "bbox": [400, 400, 10, 10]}]
    )
    assert not accepted


def test_missing_classifier_evidence_is_not_silently_accepted():
    p = prediction()
    p.pop("crop_verifier_ball_score")
    with pytest.raises(ValueError):
        guard_ball_predictions([p], [])


def test_ball_at_hands_or_feet_protected_by_independent_person_detection():
    p = prediction()
    accepted, rejected = guard_ball_predictions(
        [p], [], participants=[{"image_id": 1, "score": 0.8, "bbox": [100, 50, 20, 60]}]
    )
    assert not rejected and accepted[0]["confuser_guard"]["participant_protected"]


def test_distant_person_does_not_protect_penalty_spot():
    accepted, rejected = guard_ball_predictions(
        [prediction()], [], participants=[{"image_id": 1, "score": 0.9, "bbox": [400, 400, 20, 60]}]
    )
    assert not accepted and len(rejected) == 1
