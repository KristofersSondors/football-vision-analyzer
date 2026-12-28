from copy import deepcopy

import pytest

from football_vision.detection.detail_fallback import (
    DetailFallbackPolicy,
    select_corroborated_detail,
    select_detail_fallback,
)


def prediction(score=.8,box=None,**extra):
    return {"image_id":1,"score":score,"bbox":box or [20.,30.,10.,10.],**extra}


def test_primary_is_preserved_even_without_field_gate_or_verifier():
    primary = [prediction(),prediction(.6,[60.,50.,10.,10.])]
    old = deepcopy(primary)
    result = select_detail_fallback(primary,[prediction(.99)],[],allow_detail=False)
    assert result == old and primary == old
    result[0]["bbox"][0] = 99
    assert primary == old


def test_requires_detail_classifier_scale_and_eligibility():
    good = prediction(crop_verifier_ball_score=.7)
    assert not select_detail_fallback([], [good], [], allow_detail=True)
    assert not select_detail_fallback([], [prediction()], [prediction()], allow_detail=True)
    assert not select_detail_fallback([], [good], [prediction()], allow_detail=False)
    assert not select_detail_fallback([], [prediction(crop_verifier_ball_score=.1)],
                                      [prediction()],allow_detail=True)
    assert not select_detail_fallback([], [good], [prediction(.9,[80,80,10,10])],allow_detail=True)


def test_fusion_uses_only_same_frame_observations_and_original_score():
    detail = prediction(.7,crop_verifier_ball_score=.8)
    full = prediction(.2,[22.,30.,10.,10.])
    result = select_detail_fallback([], [detail], [full], allow_detail=True)
    assert len(result) == 1
    assert result[0]["bbox"] == [21.,30.,10.,10.]
    assert result[0]["score"] == .7
    assert not result[0]["detail_recovery"]["temporal_estimate"]
    assert detail["bbox"] == [20.,30.,10.,10.]


def test_choose_supported_lower_proposal_not_unsupported_highest():
    unsupported = prediction(.99,[80,80,10,10],crop_verifier_ball_score=.99)
    supported = prediction(.7,crop_verifier_ball_score=.8)
    result = select_detail_fallback([], [unsupported,supported], [prediction()],allow_detail=True)
    assert result[0]["score"] == .7


def test_spare_role_and_exclusion_box_are_not_recovered():
    detail = prediction(crop_verifier_ball_score=.8)
    assert not select_detail_fallback([], [dict(detail,role="spare_ball")], [prediction()],allow_detail=True)
    assert not select_detail_fallback([], [detail], [prediction()],allow_detail=True,
                                      spare_boxes=[[20,30,10,10]])


def test_mixed_frames_and_invalid_geometry_fail_closed():
    with pytest.raises(ValueError,match="One image"):
        select_detail_fallback([prediction()],[dict(prediction(),image_id=2)],[],allow_detail=True)
    with pytest.raises(ValueError,match="Invalid"):
        select_detail_fallback([prediction(box=[0,0,-1,10])],[],[],allow_detail=True)
    with pytest.raises(ValueError):
        DetailFallbackPolicy(crop_floor=float("nan"))


def test_missing_or_hidden_ball_does_not_create_interpolated_positions():
    assert select_detail_fallback([],[],[],allow_detail=True) == []


def test_second_checkpoint_required_only_for_recovery():
    p = prediction(crop_verifier_ball_score=.8)
    assert not select_corroborated_detail([], [p], [prediction()], [],allow_detail=True)
    assert select_corroborated_detail([prediction()], [], [], [],allow_detail=False) == [prediction()]
    result = select_corroborated_detail([], [p], [prediction()], [prediction(.1)],allow_detail=True)
    assert result[0]["detail_recovery"]["witness_score"] == .1


def test_witness_wrong_frame_or_spare_cannot_corroborate():
    p = prediction(crop_verifier_ball_score=.8)
    assert not select_corroborated_detail([], [p], [prediction()],
                                        [prediction(role="spare_ball")],allow_detail=True)
    with pytest.raises(ValueError,match="One image"):
        select_corroborated_detail([], [p], [prediction()],
                                  [dict(prediction(),image_id=2)],allow_detail=True)
