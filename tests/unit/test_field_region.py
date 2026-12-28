import cv2
import numpy as np

from football_vision.calibration import (
    DynamicPitchRegionFilter,
    PitchColorProfile,
    PitchRegionFilter,
    fit_pitch_color_profile,
)
from football_vision.common.config import FieldFilterConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.ingestion import probe_video


def _detection(detection_id: str, foot_y: float) -> Detection:
    return Detection(
        detection_id=detection_id,
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(40, foot_y - 30, 60, foot_y),
    )


def test_pitch_region_rejects_people_outside_and_keeps_boundary_uncertain() -> None:
    config = FieldFilterConfig(
        enabled=True,
        normalized_polygon=[[0.0, 0.4], [1.0, 0.4], [1.0, 1.0], [0.0, 1.0]],
        boundary_margin_pixels=5,
    )
    field_filter = PitchRegionFilter(config, width=100, height=100)

    accepted, rejected = field_filter.partition(
        [_detection("inside", 80), _detection("boundary", 42), _detection("outside", 25)]
    )

    assert [item.participant_status for item in accepted] == ["on_field", "uncertain"]
    assert [item.detection_id for item in rejected] == ["outside"]
    assert rejected[0].participant_status == "off_field"


def test_highview_polygon_rejects_staff_without_losing_edge_players() -> None:
    config = FieldFilterConfig(
        enabled=True,
        normalized_polygon=[
            [0.0, 0.36],
            [0.25, 0.285],
            [0.5, 0.3],
            [0.75, 0.315],
            [0.8, 0.335],
            [0.875, 0.35],
            [1.0, 0.37],
            [1.0, 1.0],
            [0.84, 1.0],
            [0.0, 0.845],
        ],
        boundary_margin_pixels=8,
        include_uncertain=False,
    )
    field_filter = PitchRegionFilter(config, width=1920, height=1080)

    detections = [
        Detection(
            detection_id="staff-27",
            frame_index=0,
            timestamp_seconds=0.0,
            label="player",
            confidence=0.8,
            bbox=BoundingBox(1709, 328, 1729, 358),
        ),
        Detection(
            detection_id="staff-29",
            frame_index=0,
            timestamp_seconds=0.0,
            label="player",
            confidence=0.8,
            bbox=BoundingBox(1604.5, 326, 1624.5, 356),
        ),
        Detection(
            detection_id="edge-player-19",
            frame_index=0,
            timestamp_seconds=0.0,
            label="player",
            confidence=0.8,
            bbox=BoundingBox(1248, 335, 1268, 375),
        ),
        Detection(
            detection_id="edge-player-33",
            frame_index=0,
            timestamp_seconds=0.0,
            label="player",
            confidence=0.8,
            bbox=BoundingBox(1520, 365, 1540, 405),
        ),
    ]

    accepted, rejected = field_filter.partition(detections)

    assert {item.detection_id for item in accepted} == {
        "edge-player-19",
        "edge-player-33",
    }
    assert {item.detection_id for item in rejected} == {"staff-27", "staff-29"}


def _automatic_config(**overrides) -> FieldFilterConfig:
    values = {
        "enabled": True,
        "strategy": "automatic",
        "analysis_width": 200,
        "boundary_margin_pixels": 2,
        "include_uncertain": False,
        "hue_search_min": 25,
        "hue_search_max": 95,
        "hue_radius": 10,
        "saturation_min": 45,
        "value_min": 50,
        "minimum_component_fraction": 0.2,
        "maximum_component_fraction": 0.9,
        "touchline_inset_ratio": 0.05,
        "hold_last_seconds": 0.2,
    }
    values.update(overrides)
    return FieldFilterConfig(**values)


def _synthetic_pitch_frame() -> np.ndarray:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    frame[25:, :] = (30, 120, 30)
    cv2.line(frame, (0, 40), (199, 40), (245, 245, 245), 2)
    return frame


def _oblique_pitch_without_visible_touchline() -> np.ndarray:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    cv2.fillConvexPoly(
        frame,
        np.asarray([[0, 0], [105, 0], [199, 72], [199, 99], [0, 99]], dtype=np.int32),
        (30, 120, 30),
    )
    return frame


def _oblique_pitch_with_outer_touchline() -> np.ndarray:
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    # Turf starts slightly outside the painted boundary, as it does around a real pitch.
    outer_turf = np.asarray(
        [[100, 0], [199, 50], [199, 99], [0, 99], [0, 0]], dtype=np.int32
    )
    cv2.fillConvexPoly(frame, outer_turf, (30, 120, 30))
    cv2.line(frame, (80, 0), (199, 60), (245, 245, 245), 2)
    return frame


def _full_pitch_with_internal_diagonal() -> np.ndarray:
    frame = np.full((100, 200, 3), (30, 120, 30), dtype=np.uint8)
    cv2.line(frame, (80, 0), (199, 60), (245, 245, 245), 1)
    return frame


def _profile() -> PitchColorProfile:
    return PitchColorProfile(
        hue_center=60,
        hue_low=50,
        hue_high=70,
        saturation_min=45,
        value_min=50,
        scanned_samples=2,
        requested_samples=2,
        broad_turf_fraction_mean=0.7,
    )


def test_opt_in_near_touchline_gate_rejects_ball_beyond_painted_edge() -> None:
    width, height = 960, 540
    frame = np.full((height, width, 3), (65, 65, 65), dtype=np.uint8)
    polygon = np.asarray([(0, 0), (959, 0), (959, 475), (0, 385)], dtype=np.int32)
    cv2.fillConvexPoly(frame, polygon, (30, 120, 30))
    cv2.line(frame, (0, 360), (959, 450), (245, 245, 245), 3)
    field_filter = DynamicPitchRegionFilter(
        FieldFilterConfig(
            enabled=True, strategy="automatic",
            near_touchline_ball_gate_enabled=True,
        ),
        _profile(), width=width, height=height, fps=25.0,
    )
    inside = Detection(
        "inside", 0, 0.0, "ball", 0.8, BoundingBox(295, 300, 305, 310), role="ball",
    )
    outside = Detection(
        "outside", 0, 0.0, "ball", 0.8, BoundingBox(295, 415, 305, 425), role="ball",
    )

    accepted, rejected = field_filter.partition([inside, outside], frame=frame)

    assert [item.detection_id for item in accepted] == ["inside"]
    assert [item.detection_id for item in rejected] == ["outside"]
    assert field_filter.diagnostics()["counters"]["near_touchline_ball_rejections"] == 1


def test_whole_video_prepass_learns_fixture_turf_hue(sample_video) -> None:
    config = _automatic_config()
    profile = fit_pitch_color_profile(sample_video, probe_video(sample_video), config)

    assert 55 <= profile.hue_center <= 65
    assert profile.scanned_samples >= 1
    assert profile.requested_samples >= profile.scanned_samples


def test_dynamic_touchline_rejects_staff_but_keeps_player_and_ball() -> None:
    config = _automatic_config()
    field_filter = DynamicPitchRegionFilter(
        config, _profile(), width=200, height=100, fps=10.0
    )
    staff = _detection("staff", 43)
    player = _detection("player", 60)
    ball = Detection(
        detection_id="ball",
        frame_index=0,
        timestamp_seconds=0.0,
        label="ball",
        confidence=0.8,
        bbox=BoundingBox(90, 37, 96, 43),
        role="ball",
    )

    accepted, rejected = field_filter.partition(
        [staff, player, ball], frame=_synthetic_pitch_frame()
    )

    assert {item.detection_id for item in accepted} == {"player", "ball"}
    assert {item.detection_id for item in rejected} == {"staff"}
    assert field_filter.diagnostics()["counters"]["direct_touchline_frames"] == 1


def test_dynamic_geometry_is_carried_briefly_then_fails_open_as_uncertain() -> None:
    config = _automatic_config()
    field_filter = DynamicPitchRegionFilter(
        config, _profile(), width=200, height=100, fps=10.0
    )
    player = _detection("player", 60)
    accepted, _ = field_filter.partition([player], frame=_synthetic_pitch_frame())
    assert accepted

    empty_frame = np.zeros((100, 200, 3), dtype=np.uint8)
    for _ in range(2):
        accepted, _ = field_filter.partition([player], frame=empty_frame)
        assert accepted
    accepted, rejected = field_filter.partition([player], frame=empty_frame)

    assert accepted[0].participant_status == "uncertain"
    assert not rejected


def test_scene_reset_does_not_apply_previous_pitch_geometry_to_new_shot() -> None:
    field_filter = DynamicPitchRegionFilter(
        _automatic_config(), _profile(), width=200, height=100, fps=10.0
    )
    outside_old_pitch = _detection("new-shot-person", 20)
    field_filter.partition([], frame=_synthetic_pitch_frame())

    field_filter.reset()
    accepted, rejected = field_filter.partition(
        [outside_old_pitch], frame=np.zeros((100, 200, 3), dtype=np.uint8)
    )

    assert not rejected
    assert accepted[0].participant_status == "uncertain"
    assert field_filter.diagnostics()["counters"]["carried_geometry_frames"] == 0


def test_dynamic_filter_uses_turf_boundary_when_touchline_is_not_visible() -> None:
    config = _automatic_config()
    field_filter = DynamicPitchRegionFilter(
        config, _profile(), width=200, height=100, fps=10.0
    )
    outside_wedge = Detection(
        detection_id="outside-wedge",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(165, 10, 185, 40),
    )
    player = Detection(
        detection_id="player",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(165, 55, 185, 85),
    )

    accepted, rejected = field_filter.partition(
        [outside_wedge, player], frame=_oblique_pitch_without_visible_touchline()
    )

    assert [item.detection_id for item in accepted] == ["player"]
    assert [item.detection_id for item in rejected] == ["outside-wedge"]
    counters = field_filter.diagnostics()["counters"]
    assert counters["direct_surface_frames"] == 1
    assert counters["surface_only_frames"] == 1
    assert counters["direct_touchline_frames"] == 0
    assert counters["manual_fallback_frames"] == 0


def test_dynamic_filter_accepts_a_valid_nearly_full_frame_pitch() -> None:
    config = _automatic_config(maximum_component_fraction=0.9)
    field_filter = DynamicPitchRegionFilter(
        config, _profile(), width=200, height=100, fps=10.0
    )
    full_pitch = np.full((100, 200, 3), (30, 120, 30), dtype=np.uint8)

    accepted, rejected = field_filter.partition(
        [_detection("player", 60)], frame=full_pitch
    )

    assert [item.detection_id for item in accepted] == ["player"]
    assert not rejected
    counters = field_filter.diagnostics()["counters"]
    assert counters["invalid_surface_frames"] == 0
    assert counters["direct_surface_frames"] == 1
    assert counters["surface_only_frames"] == 1


def test_oblique_outer_touchline_rejects_staff_and_keeps_edge_player() -> None:
    config = _automatic_config()
    field_filter = DynamicPitchRegionFilter(
        config, _profile(), width=200, height=100, fps=10.0
    )
    technical_area_staff = Detection(
        detection_id="technical-area-staff",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(155, 25, 165, 38),
    )
    edge_player = Detection(
        detection_id="edge-player",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(155, 35, 165, 45),
    )

    accepted, rejected = field_filter.partition(
        [technical_area_staff, edge_player],
        frame=_oblique_pitch_with_outer_touchline(),
    )

    assert [item.detection_id for item in accepted] == ["edge-player"]
    assert [item.detection_id for item in rejected] == ["technical-area-staff"]
    counters = field_filter.diagnostics()["counters"]
    assert counters["direct_touchline_frames"] == 1


def test_internal_diagonal_marking_is_not_used_as_outer_boundary() -> None:
    config = _automatic_config()
    field_filter = DynamicPitchRegionFilter(
        config, _profile(), width=200, height=100, fps=10.0
    )
    player_above_marking = Detection(
        detection_id="player-above-marking",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(155, 20, 165, 35),
    )

    accepted, rejected = field_filter.partition(
        [player_above_marking], frame=_full_pitch_with_internal_diagonal()
    )

    assert [item.detection_id for item in accepted] == ["player-above-marking"]
    assert not rejected
    counters = field_filter.diagnostics()["counters"]
    assert counters["direct_touchline_frames"] == 0
    assert counters["surface_only_frames"] == 1
