import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "evaluate_soccertrack_sample",
    Path(__file__).resolve().parents[2] / "scripts/evaluate_soccertrack_sample.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_identical_boxes_match_once():
    assert module.match_boxes([[0, 0, 10, 10]], [[0, 0, 10, 10], [0, 0, 10, 10]]) == [(0, 0)]


def test_disjoint_and_empty_do_not_match():
    assert module.match_boxes([[0, 0, 10, 10]], [[20, 20, 30, 30]]) == []
    assert module.match_boxes([], [[20, 20, 30, 30]]) == []


def test_reordered_boxes_keep_correspondence():
    boxes = [[0, 0, 10, 10], [20, 20, 30, 30]]
    assert module.match_boxes(boxes, boxes[::-1]) == [(0, 1), (1, 0)]
