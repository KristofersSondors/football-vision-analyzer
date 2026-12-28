from copy import deepcopy

import pytest

from football_vision.detection.motion_detail import MotionDetailRecovery


def p(x=20.,score=.8,**extra):
    return {"image_id":1,"score":score,"bbox":[x,30.,10.,10.],**extra}


def anchors(recovery):
    for t in (0.,.04):
        recovery.update([p()],timestamp=t,observe_crops=lambda _:pytest.fail("Unexpected crop"))


def views(_):
    return [[p(score=.7,crop_verifier_ball_score=.8)], [p(score=.4)]]


def test_no_startup_from_a_single_ambiguous_frame():
    r = MotionDetailRecovery(1920,1080)
    assert r.update([],timestamp=0,observe_crops=lambda _:pytest.fail("No anchors")) == []
    r.update([p()],timestamp=.04,observe_crops=views)
    assert r.update([],timestamp=.08,observe_crops=lambda _:pytest.fail("Only one anchor")) == []


def test_only_actual_two_scale_observation_is_output():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    result = r.update([],timestamp=.08,observe_crops=views)
    assert result[0]["bbox"] == [20.,30.,10.,10.]
    assert result[0]["score"] == .7
    assert not result[0]["motion_detail"]["estimated"]


def test_same_ball_prefers_strong_actual_box_not_subpixel_motion_proximity():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    weak = p(x=20., score=.71, crop_verifier_ball_score=.9)
    strong = p(x=20.75, score=.82, crop_verifier_ball_score=.9)
    original = deepcopy([weak, strong])
    result = r.update([], timestamp=.08, observe_crops=lambda _: [[weak], [strong]])
    assert result[0]["bbox"] == strong["bbox"]
    assert result[0]["score"] == .82
    assert result[0]["motion_detail"]["scale_witness_score"] == .71
    assert [weak, strong] == original
    assert len(r.history) == 2


def test_stronger_observation_does_not_override_competing_object_abstention():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    a = p(x=20., score=.75, crop_verifier_ball_score=.9)
    b = p(x=45., score=.99, crop_verifier_ball_score=.99)
    assert not r.update([], timestamp=.08, observe_crops=lambda _: [[a, b], deepcopy([a, b])])


def test_recoveries_never_renew_stale_original_anchor_budget():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    assert r.update([],timestamp=.08,observe_crops=views)
    assert r.update([],timestamp=.16,observe_crops=views)
    assert not r.update([],timestamp=.30,observe_crops=lambda _:pytest.fail("Stale primary anchors"))


def test_cut_discards_prior_ball_and_does_not_search():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    assert not r.update([],timestamp=.08,cut=True,observe_crops=lambda _:pytest.fail("Camera cut"))


def test_boot_far_from_expected_ball_is_not_a_valid_recovery():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    assert not r.update([],timestamp=.08,observe_crops=lambda _: [[p(120.,crop_verifier_ball_score=.99)],[p(120.)]])


def test_ambiguous_two_objects_causes_abstention():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    candidates = [p(crop_verifier_ball_score=.9),p(45.,crop_verifier_ball_score=.9)]
    assert not r.update([],timestamp=.08,observe_crops=lambda _:[candidates,deepcopy(candidates)])


def test_primary_stream_is_unchanged_and_needs_no_crop_call():
    r = MotionDetailRecovery(1920,1080)
    rows = [p()]
    assert r.update(rows,timestamp=0,observe_crops=lambda _:pytest.fail("Primary present")) == rows


def test_monotonic_timestamps_and_spare_exclusion():
    r = MotionDetailRecovery(1920,1080)
    anchors(r)
    assert not r.update([],timestamp=.08,observe_crops=views,spare_boxes=[[20,30,10,10]])
    with pytest.raises(ValueError,match="strictly increase"):
        r.update([],timestamp=.08,observe_crops=views)
