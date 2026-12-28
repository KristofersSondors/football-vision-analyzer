import numpy as np
import pytest

from football_vision.calibration.pitch_map import fit_pitch_map, project_record


def test_known_mapping():
    matrix = fit_pitch_map(
        [[0, 0], [210, 0], [210, 136], [0, 136]], [[0, 0], [105, 0], [105, 68], [0, 68]]
    )
    record = {
        "label": "player",
        "track_id": 4,
        "confidence": 0.9,
        "bbox": {"x1": 90, "x2": 110, "y1": 40, "y2": 80},
    }
    result = project_record(record, matrix)
    assert result["x"] == pytest.approx(50)
    assert result["y"] == pytest.approx(40)


@pytest.mark.parametrize(
    "points",
    [
        [[0, 0], [1, 0], [2, 0], [3, 0]],
        [[0, 0], [1, 0], [1, 1], [1, 1]],
        [[0, 0], [1, 0], [float("nan"), 1], [0, 1]],
    ],
)
def test_bad_calibration_rejected(points):
    with pytest.raises(ValueError):
        fit_pitch_map(points, [[0, 0], [105, 0], [105, 68], [0, 68]])


@pytest.mark.parametrize(
    "changes",
    [
        {"participant_status": "off_field"},
        {"field_filter_accepted": False},
        {"role": "referee"},
        {"track_id": None},
        {"bbox": {"x1": 120, "x2": 130, "y1": 10, "y2": 20}},
    ],
)
def test_exclusions(changes):
    record = {
        "label": "player",
        "track_id": 4,
        "confidence": 0.9,
        "bbox": {"x1": 10, "x2": 20, "y1": 10, "y2": 20},
    }
    record.update(changes)
    assert project_record(record, np.eye(3)) is None


def test_ball_uses_center_not_feet():
    record = {"label": "ball", "confidence": 0.8, "bbox": {"x1": 10, "x2": 20, "y1": 10, "y2": 20}}
    result = project_record(record, np.eye(3))
    assert result["y"] == 15
