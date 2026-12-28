from pathlib import Path

import pytest

from scripts.prepare_infactory_research_review import _label_boxes


def test_published_yolo_boxes_convert_to_pixels(tmp_path: Path) -> None:
    label = tmp_path / "ball.txt"
    label.write_text("0 0.5 0.5 0.1 0.2\n0 0.25 0.25 0.05 0.05\n", encoding="utf-8")
    assert _label_boxes(label, 1000, 500) == [
        [450.0, 200.0, 100.0, 100.0],
        [225.0, 112.5, 50.0, 25.0],
    ]


def test_empty_visible_label_is_rejected(tmp_path: Path) -> None:
    label = tmp_path / "empty.txt"
    label.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="no published box"):
        _label_boxes(label, 720, 640)
