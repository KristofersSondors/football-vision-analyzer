"""The panoramic preview must transform vertical and horizontal coordinates separately."""

import importlib.util
from pathlib import Path

import numpy as np


def test_wide_video_boxes_remain_aligned_after_resize(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/render_player_lookahead.py"
    spec = importlib.util.spec_from_file_location("preview_geometry_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rectangles = []
    monkeypatch.setattr(
        module.cv2, "rectangle", lambda image, a, b, *args: rectangles.append((a, b))
    )
    image = np.zeros((100, 400, 3), np.uint8)
    row = {"track_id": 1, "bbox": {"x1": 200, "y1": 25, "x2": 250, "y2": 45}}
    result = module.draw(image, [row], width=200, height=100)
    assert result.shape == (100, 200, 3)
    assert rectangles == [((100, 25), (125, 45))]


def test_zoom_crop_offsets_and_vertical_scale_are_both_applied(monkeypatch):
    path = Path(__file__).resolve().parents[2] / "scripts/render_player_lookahead.py"
    spec = importlib.util.spec_from_file_location("preview_geometry_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rectangles = []
    monkeypatch.setattr(
        module.cv2, "rectangle", lambda image, a, b, *args: rectangles.append((a, b))
    )
    image = np.zeros((100, 400, 3), np.uint8)
    row = {"track_id": 1, "bbox": {"x1": 200, "y1": 25, "x2": 250, "y2": 45}}
    module.draw(
        image, [row], width=200, height=100, left=100, top=10, crop_width=200, crop_height=50
    )
    assert rectangles == [((100, 30), (150, 70))]
