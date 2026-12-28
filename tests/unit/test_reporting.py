from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.reporting import TrackTrailRenderer, draw_detections
from football_vision.reporting.video import ball_status_text, draw_ball_status


def test_tracked_unknown_player_uses_neutral_color() -> None:
    frame = np.zeros((80, 80, 3), dtype=np.uint8)
    detection = Detection(
        detection_id="unknown-player",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(10, 20, 40, 70),
        track_id=21,
    )

    rendered = draw_detections(frame, [detection], show_confidence=False)

    assert tuple(rendered[20, 10]) == (160, 160, 160)


def test_france_and_united_states_use_distinct_team_colors() -> None:
    frame = np.zeros((80, 100, 3), dtype=np.uint8)
    france = Detection(
        detection_id="france-player",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(10, 20, 40, 70),
        track_id=1,
        team_label="France",
    )
    united_states = Detection(
        detection_id="us-player",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(60, 20, 90, 70),
        track_id=2,
        team_label="United States",
    )

    rendered = draw_detections(
        frame,
        [france, united_states],
        show_confidence=False,
    )

    assert tuple(rendered[20, 10]) == (255, 110, 30)
    assert tuple(rendered[20, 60]) == (255, 255, 255)


@pytest.mark.parametrize(
    ("accepted", "status"), [(False, "uncertain"), (True, "off_field")]
)
def test_filtered_participant_never_draws_a_box_or_trail(accepted, status) -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detection = Detection(
        detection_id="rejected-person",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(20, 30, 40, 80),
        track_id=4,
        participant_status=status,
        field_filter_accepted=accepted,
    )

    assert not draw_detections(frame, [detection]).any()
    assert not TrackTrailRenderer().draw(frame, [detection]).any()


def test_untracked_unknown_player_has_neutral_box() -> None:
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    detection = Detection(
        detection_id="untracked-person",
        frame_index=0,
        timestamp_seconds=0.0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(20, 30, 40, 80),
    )

    rendered = draw_detections(frame, [detection])

    assert tuple(rendered[30, 20]) == (160, 160, 160)


def test_trail_does_not_bridge_across_an_offscreen_projection() -> None:
    class PartialProjection:
        def rel_to_abs(self, points):
            return points

        def abs_to_rel(self, points):
            projected = points.copy()
            projected[projected[:, 0] > 80, 0] = -20
            return projected

    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    renderer = TrackTrailRenderer(smoothing_alpha=1.0)
    detection = Detection(
        detection_id="player",
        frame_index=0,
        timestamp_seconds=0,
        label="player",
        confidence=0.9,
        bbox=BoundingBox(15, 20, 25, 50),
        track_id=1,
    )
    renderer.draw(frame, [detection])
    renderer.draw(
        frame,
        [replace(detection, timestamp_seconds=0.1, bbox=BoundingBox(85, 20, 95, 50))],
    )
    rendered = renderer.draw(
        frame,
        [replace(detection, timestamp_seconds=0.2, bbox=BoundingBox(35, 20, 45, 50))],
        coord_transform=PartialProjection(),
    )

    assert not rendered[50, 30].any()
    assert rendered[50, 40].any()


def _trail_ball(frame_index, x):
    return Detection(detection_id=f"b{frame_index}", frame_index=frame_index,
                     timestamp_seconds=frame_index / 25, label="ball", confidence=0.9,
                     bbox=BoundingBox(x - 2, 48, x + 2, 52), track_id=1000000, role="ball")


def test_ball_trail_ends_at_observation_not_lagging_smoothed_position():
    renderer = TrackTrailRenderer(smoothing_alpha=0.1)
    frame = np.zeros((100, 1000, 3), np.uint8)
    renderer.draw(frame, [_trail_ball(0, 100)])
    rendered = renderer.draw(frame, [_trail_ball(1, 140)])
    assert rendered[50, 130].any()
    assert renderer._history[1000000][-1][1] == (140, 50)


def test_one_missing_processed_frame_breaks_ball_trail():
    renderer = TrackTrailRenderer()
    frame = np.zeros((100, 1000, 3), np.uint8)
    renderer.draw(frame, [_trail_ball(0, 100)])
    renderer.draw(frame, [])
    rendered = renderer.draw(frame, [_trail_ball(2, 140)])
    assert not rendered[50, 120].any()
    assert len(renderer._history[1000000]) == 1


def test_ball_trail_lifetime_bounded_independently_of_frame_rate():
    renderer = TrackTrailRenderer(trail_length=1000)
    frame = np.zeros((100, 1000, 3), np.uint8)
    for index in range(50):
        renderer.draw(frame, [_trail_ball(index, 100 + index)])
    trail = renderer._history[1000000]
    assert trail[-1][0] - trail[0][0] <= 0.4


def test_bad_camera_projection_cannot_join_ball_points_across_pitch():
    class BadProjection:
        def rel_to_abs(self, points):
            return points

        def abs_to_rel(self, points):
            result = points.copy()
            result[result[:, 0] < 110, 0] = 800
            return result

    renderer = TrackTrailRenderer()
    frame = np.zeros((100, 1000, 3), np.uint8)
    renderer.draw(frame, [_trail_ball(0, 100)])
    rendered = renderer.draw(frame, [_trail_ball(1, 120)], coord_transform=BadProjection())
    assert not rendered[50, 400].any()


def test_ball_status_does_not_claim_hidden_or_outside_without_evidence():
    assert ball_status_text([]) == "BALL: NOT DETECTED"
    assert ball_status_text([_trail_ball(0, 100)]) == "BALL: DETECTED"
    recovered = replace(_trail_ball(0, 100), detection_id="recovery-f0")
    assert ball_status_text([recovered]) == "BALL: DETECTED IN ZOOM PASS"
    assert ball_status_text([replace(recovered, field_filter_accepted=False)]) == "BALL: NOT DETECTED"
    assert ball_status_text([recovered, _trail_ball(0, 120)]) == "BALL: MULTIPLE CANDIDATES"


def test_missing_ball_status_does_not_place_a_fake_marker_on_the_pitch():
    frame = np.zeros((200, 400, 3), dtype=np.uint8)
    result = draw_ball_status(frame, [])
    assert result[160:].any()
    assert not result[:160].any()
    assert not frame.any()
