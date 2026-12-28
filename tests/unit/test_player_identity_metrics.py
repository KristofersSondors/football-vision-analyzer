from pathlib import Path

import numpy as np
import pytest

from football_vision.common.config import TrackingConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.player_identity import box_iou_matrix, evaluate_identities

TRACKEVAL = Path(__file__).resolve().parents[2] / "outputs/dependencies/TrackEval"
metrics_available = pytest.mark.skipif(
    not (TRACKEVAL / "trackeval").is_dir(),
    reason="Optional official TrackEval checkout not installed",
)


def record(frame, identity, x):
    return Detection(
        f"{frame}-{identity}-{x}",
        frame,
        frame / 25,
        "player",
        0.9,
        BoundingBox(x, 0, x + 10, 30),
        track_id=identity,
    )


def truth():
    return {f: [(1, [0, 0, 10, 30]), (2, [30, 0, 40, 30])] for f in [0, 1]}


def test_iou_and_empty_dimensions():
    assert box_iou_matrix([[0, 0, 10, 10]], [[0, 0, 10, 10]])[0, 0] == 1
    assert box_iou_matrix([], [[0, 0, 10, 10]]).shape == (0, 1)
    assert box_iou_matrix([[0, 0, 10, 10]], []).shape == (1, 0)


@metrics_available
def test_perfect_ids_score_one_without_global_numpy_patch():
    rows = [record(f, identity, x) for f in [0, 1] for identity, x in [(10, 0), (20, 30)]]
    result = evaluate_identities(rows, truth(), [0, 1], trackeval_root=TRACKEVAL)
    assert result["IDF1"] == 1
    assert result["HOTA"] == 1
    assert result["IDSW"] == 0
    assert "float" not in np.__dict__


@metrics_available
def test_swaps_penalized_even_with_perfect_detection_coverage():
    rows = [record(0, 10, 0), record(0, 20, 30), record(1, 20, 0), record(1, 10, 30)]
    result = evaluate_identities(rows, truth(), [0, 1], trackeval_root=TRACKEVAL)
    assert result["IDF1"] == pytest.approx(0.5)
    assert result["CLR_TP"] == 4
    assert result["IDSW"] == 2
    assert result["HOTA"] < 1


@metrics_available
def test_duplicate_id_in_frame_rejected():
    with pytest.raises(ValueError, match="more than once"):
        evaluate_identities(
            [record(0, 10, 0), record(0, 10, 30)], truth(), [0, 1], trackeval_root=TRACKEVAL
        )


def test_duplicate_evaluation_frames_rejected():
    with pytest.raises(ValueError, match="unique"):
        evaluate_identities([], truth(), [0, 0], trackeval_root=TRACKEVAL)


@pytest.mark.parametrize("representation", ["xyxy", "xcycwh", "xcycsr"])
def test_supported_motion_representations(representation):
    assert (
        TrackingConfig(state_representation=representation).state_representation == representation
    )


def test_invalid_motion_representation_rejected():
    with pytest.raises(ValueError, match="state_representation"):
        TrackingConfig(state_representation="invalid")
