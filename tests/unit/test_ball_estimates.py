from football_vision.tracking.ball_estimates import bounded_ball_estimates


def sighting(frame, x, *, track=7):
    return {
        "frame_index": frame, "timestamp_seconds": frame / 25,
        "label": "ball", "track_id": track,
        "bbox": {"x1": x, "y1": 40, "x2": x+10, "y2": 50},
    }


def test_short_gap_is_explicitly_estimated_not_observed():
    result = bounded_ball_estimates([sighting(10, 20), sighting(12, 40)],
                                    frame_width=200, frame_height=100)
    assert len(result) == 1
    assert result[0]["frame_index"] == 11
    assert result[0]["bbox"] == {"x1": 30.0, "y1": 40.0,
                                 "x2": 40.0, "y2": 50.0}
    assert result[0]["label"] == "ball_estimate"
    assert result[0]["observed"] is False
    assert result[0]["anchor_frame_indices"] == [10, 12]


def test_long_gaps_track_switches_and_cuts_are_not_filled():
    assert not bounded_ball_estimates([sighting(1, 20), sighting(10, 40)],
                                      frame_width=200, frame_height=100)
    assert not bounded_ball_estimates([sighting(1, 20), sighting(3, 40, track=8)],
                                      frame_width=200, frame_height=100)
    assert not bounded_ball_estimates([sighting(1, 20), sighting(3, 40)],
                                      frame_width=200, frame_height=100,
                                      cut_frame_indices={2})


def test_implausible_motion_and_outside_frame_are_not_filled():
    assert not bounded_ball_estimates([sighting(1, 20), sighting(3, 190)],
                                      frame_width=250, frame_height=100,
                                      maximum_speed_pixels_per_frame=50)
    assert not bounded_ball_estimates([sighting(1, 20), sighting(3, 190)],
                                      frame_width=100, frame_height=100,
                                      maximum_speed_pixels_per_frame=200)
