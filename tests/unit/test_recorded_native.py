from copy import deepcopy

import numpy as np
import pytest

from football_vision.detection.recorded_native import RecordedNativeDetail


def fixture():
    return [{"frame_index": 3, "views": [{"extent": [320, 320], "origin": [100, 200],
        "proposals": [{"image_id": 3, "bbox": [120., 230., 10., 12.], "score": .8}]}]}]


def test_preserves_observed_box_score_time_and_exact_request_count():
    data = fixture()
    before = deepcopy(data)
    replay = RecordedNativeDetail(data, fps=25)
    with pytest.raises(ValueError, match="exactly"):
        replay.verify_complete()
    d = replay.detect(np.zeros((320, 320, 3), np.uint8), frame_index=3, timestamp_seconds=.12)[0]
    assert [d.bbox.x1, d.bbox.y1, d.bbox.width, d.bbox.height] == [20., 30., 10., 12.]
    assert d.confidence == .8 and d.timestamp_seconds == .12 and data == before
    replay.verify_complete()
    with pytest.raises(ValueError, match="repeated"):
        replay.detect(np.zeros((320, 320, 3), np.uint8), frame_index=3, timestamp_seconds=.12)


@pytest.mark.parametrize("bad", ["frame", "extent", "time", "observation_frame", "bounds"])
def test_rejects_drifted_requests(bad):
    data = fixture()
    index, shape, timestamp = 3, (320, 320, 3), .12
    if bad == "frame":
        index = 4
    elif bad == "extent":
        shape = (640, 640, 3)
    elif bad == "time":
        timestamp = .13
    elif bad == "observation_frame":
        data[0]["views"][0]["proposals"][0]["image_id"] = 4
    elif bad == "bounds":
        data[0]["views"][0]["proposals"][0]["bbox"] = [90., 230., 10., 12.]
    replay = RecordedNativeDetail(data, fps=25)
    with pytest.raises(ValueError):
        replay.detect(np.zeros(shape, np.uint8), frame_index=index, timestamp_seconds=timestamp)


def test_duplicate_window_and_invalid_fps_rejected():
    data = fixture()
    with pytest.raises(ValueError):
        RecordedNativeDetail(data, fps=0)
    data[0]["views"] *= 2
    with pytest.raises(ValueError, match="Ambiguous"):
        RecordedNativeDetail(data, fps=25)
