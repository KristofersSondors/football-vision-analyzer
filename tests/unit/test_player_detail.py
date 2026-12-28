from dataclasses import replace

import numpy as np
import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.player_detail import detect_player_details, player_detail_windows


def person(x=200, **values):
    return replace(
        Detection("p", 1, 0.04, "player", 0.8, BoundingBox(x, 100, x + 20, 130)), **values
    )


def test_planning_is_deterministic_budgeted_and_ignores_sideline_anchors():
    rows = [
        person(),
        person(800, detection_id="q"),
        person(1400, detection_id="r"),
        person(1900, detection_id="staff", participant_status="off_field"),
    ]
    a = player_detail_windows(rows, width=2400, height=1080, maximum_windows=2)
    assert a == player_detail_windows(rows[::-1], width=2400, height=1080, maximum_windows=2)
    assert len(a) == 2
    assert all((x2 - x1, y2 - y1) == (512, 384) for x1, y1, x2, y2 in a)
    assert player_detail_windows([rows[-1]], width=2400, height=1080) == []


def test_no_anchor_means_no_invented_search_and_small_images_are_bounded():
    assert player_detail_windows([], width=200, height=150) == []
    assert player_detail_windows([person(50)], width=200, height=150) == [(0, 0, 200, 150)]
    with pytest.raises(ValueError):
        player_detail_windows([], width=100, height=100, maximum_windows=True)


def test_crops_use_actual_pixels_and_keep_original_score_time_and_offset():
    image = np.arange(800 * 1400 * 3, dtype=np.uint8).reshape(800, 1400, 3)
    anchors = [person(700)]
    window = player_detail_windows(anchors, width=1400, height=800)[0]

    class Detector:
        def detect(self, crop, *, frame_index, timestamp_seconds):
            x1, y1, x2, y2 = window
            assert np.array_equal(crop, image[y1:y2, x1:x2])
            return [
                Detection(
                    "local",
                    frame_index,
                    timestamp_seconds,
                    "player",
                    0.7654321,
                    BoundingBox(100, 30, 120, 60),
                )
            ]

    rows, windows = detect_player_details(
        Detector(), image, anchors, frame_index=1, timestamp_seconds=0.04
    )
    assert windows == [window]
    assert rows[0].bbox == BoundingBox(
        window[0] + 100, window[1] + 30, window[0] + 120, window[1] + 60
    )
    assert rows[0].confidence == 0.7654321 and rows[0].track_id is None
    assert rows[0].timestamp_seconds == 0.04


def test_patch_edge_truncation_is_not_published():
    class Detector:
        def detect(self, crop, *, frame_index, timestamp_seconds):
            return [
                Detection(
                    "edge",
                    frame_index,
                    timestamp_seconds,
                    "player",
                    0.9,
                    BoundingBox(0, 30, 15, 70),
                )
            ]

    rows, _ = detect_player_details(
        Detector(),
        np.zeros((800, 1400, 3), np.uint8),
        [person(700)],
        frame_index=1,
        timestamp_seconds=0.04,
    )
    assert rows == []
    with pytest.raises(ValueError, match="current"):
        detect_player_details(
            Detector(),
            np.zeros((800, 1400, 3), np.uint8),
            [person(700)],
            frame_index=2,
            timestamp_seconds=0.08,
        )
