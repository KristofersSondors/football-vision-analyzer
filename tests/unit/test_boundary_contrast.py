from unittest.mock import patch

import cv2
import numpy as np

from football_vision.calibration.boundary_contrast import (
    ContrastGuardPitchFilter,
    observed_line_turf_contrast,
)
from football_vision.calibration.field_region import DynamicPitchRegionFilter, PitchColorProfile
from football_vision.common.config import FieldFilterConfig
from football_vision.common.schemas import BoundingBox, Detection


def fixture():
    config = FieldFilterConfig(enabled=True, strategy="automatic")
    profile = PitchColorProfile(60, 40, 80, 40, 40, 1, 1, .8)
    return ContrastGuardPitchFilter(config, profile, width=640, height=360, fps=25)


def image(outer=False):
    hsv = np.full((360, 640, 3), (60, 180, 150), np.uint8)
    if outer:
        hsv[:110] = (0, 0, 50)
    else:
        # Global outside triangle has non-turf spectators, but the actual
        # internal painted line still has turf locally on both sides.
        hsv[:60] = (0, 0, 50)
    hsv[109:112, 40:600] = (0, 0, 240)
    turf = ((hsv[:, :, 0] == 60) & (hsv[:, :, 1] > 40)).astype(np.uint8) * 255
    return hsv, turf


def test_local_internal_marking_rejected_despite_non_turf_global_outside():
    hsv, turf = image()
    contrast = observed_line_turf_contrast(hsv, turf, (0., 110.))
    assert contrast["above_turf"] == 1 and contrast["below_turf"] == 1
    guard = fixture()
    with patch.object(DynamicPitchRegionFilter, "_detect_far_touchline", return_value=((0., 110.), .5, 1.)):
        assert guard._detect_far_touchline(hsv, turf, turf)[0] is None
    assert guard.contrast_rejections == 1


def test_genuine_outer_boundary_retained():
    hsv, turf = image(outer=True)
    guard = fixture()
    with patch.object(DynamicPitchRegionFilter, "_detect_far_touchline", return_value=((0., 110.), .5, 1.)):
        assert guard._detect_far_touchline(hsv, turf, turf) == ((0., 110.), .5, 1.)


def test_unsupported_extrapolated_line_cannot_cut_field():
    hsv, turf = image()
    guard = fixture()
    with patch.object(DynamicPitchRegionFilter, "_detect_far_touchline", return_value=((0., 200.), .5, 1.)):
        assert guard._detect_far_touchline(hsv, turf, turf)[0] is None


def test_oblique_internal_line_has_grass_both_sides():
    hsv, _ = image()
    cv2.line(hsv, (100, 300), (400, 90), (0, 0, 240), 3)
    turf = ((hsv[:, :, 0] == 60) & (hsv[:, :, 1] > 40)).astype(np.uint8) * 255
    guard = fixture()
    with patch.object(DynamicPitchRegionFilter, "_detect_far_touchline", return_value=((-0.7, 370.), .4, 1.)):
        assert guard._detect_far_touchline(hsv, turf, turf)[0] is None


def test_real_oblique_touchline_with_narrow_grass_apron_still_rejects_staff():
    frame = np.zeros((100, 200, 3), np.uint8)
    cv2.fillConvexPoly(frame, np.asarray([[100, 0], [199, 50], [199, 99], [0, 99], [0, 0]], np.int32), (30, 120, 30))
    cv2.line(frame, (80, 0), (199, 60), (245, 245, 245), 2)
    config = FieldFilterConfig(enabled=True, strategy="automatic", analysis_width=200,
        boundary_margin_pixels=2, include_uncertain=False, hue_radius=10,
        saturation_min=45, value_min=50, minimum_component_fraction=.2,
        maximum_component_fraction=.9, touchline_inset_ratio=.05, hold_last_seconds=.2)
    guard = ContrastGuardPitchFilter(config, PitchColorProfile(60, 50, 70, 45, 50, 2, 2, .7), width=200, height=100, fps=10)
    staff = Detection("staff", 0, 0., "player", .9, BoundingBox(155, 25, 165, 38))
    player = Detection("player", 0, 0., "player", .9, BoundingBox(155, 35, 165, 45))
    accepted, rejected = guard.partition([staff, player], frame=frame)
    assert [d.detection_id for d in accepted] == ["player"]
    assert [d.detection_id for d in rejected] == ["staff"]


def test_true_near_touchline_still_rejects_ball_on_outside_grass_apron():
    frame = np.full((540, 960, 3), (65, 65, 65), np.uint8)
    polygon = np.asarray([(0, 0), (959, 0), (959, 475), (0, 385)], np.int32)
    cv2.fillConvexPoly(frame, polygon, (30, 120, 30))
    cv2.line(frame, (0, 360), (959, 450), (245, 245, 245), 3)
    guard = ContrastGuardPitchFilter(FieldFilterConfig(enabled=True, strategy="automatic", near_touchline_ball_gate_enabled=True),
        PitchColorProfile(60, 50, 70, 45, 50, 2, 2, .7), width=960, height=540, fps=25)
    inside = Detection("inside", 0, 0., "ball", .8, BoundingBox(295, 300, 305, 310), role="ball")
    outside = Detection("spare-outside", 0, 0., "ball", .8, BoundingBox(295, 415, 305, 425), role="ball")
    accepted, rejected = guard.partition([inside, outside], frame=frame)
    assert [d.detection_id for d in accepted] == ["inside"]
    assert [d.detection_id for d in rejected] == ["spare-outside"]


def test_white_stadium_pixels_do_not_dilute_actual_internal_paint_evidence():
    hsv = np.full((360, 640, 3), (60, 180, 150), np.uint8)
    hsv[:30] = (0, 0, 50)
    # One fitted line crosses actual pitch paint and unrelated white pixels in
    # the stadium. Only columns with local turf BELOW may vote on its boundary.
    cv2.line(hsv, (0, 290), (639, -30), (0, 0, 240), 3)
    turf = ((hsv[:, :, 0] == 60) & (hsv[:, :, 1] > 40)).astype(np.uint8) * 255
    contrast = observed_line_turf_contrast(hsv, turf, (-.5, 290.))
    assert contrast["field_supported_columns"] < contrast["painted_columns"]
    assert contrast["above_turf"] >= .85 and contrast["below_turf"] == 1.
    guard = fixture()
    with patch.object(DynamicPitchRegionFilter, "_detect_far_touchline", return_value=((-0.5, 290.), .4, 1.)):
        assert guard._detect_far_touchline(hsv, turf, turf)[0] is None
