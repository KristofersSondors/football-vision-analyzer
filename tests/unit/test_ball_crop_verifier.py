import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("torchvision")
extract_ball_crop = pytest.importorskip(
    "football_vision.detection.ball_crop_verifier"
).extract_ball_crop


def test_crop_matches_training_preprocessing_even_at_boundary():
    frame = np.zeros((64, 128, 3), dtype=np.uint8)
    frame[:10, :10] = 255
    patch = extract_ball_crop(frame, [0, 0, 5, 5])
    assert patch.shape == (96, 96, 3) and patch.max() == 255


def test_invalid_box_or_empty_frame_is_rejected():
    with pytest.raises(ValueError):
        extract_ball_crop(np.zeros((0, 0, 3), np.uint8), [1, 1, 5, 5])
    with pytest.raises(ValueError):
        extract_ball_crop(np.zeros((20, 20, 3), np.uint8), [1, 1, -5, 5])
