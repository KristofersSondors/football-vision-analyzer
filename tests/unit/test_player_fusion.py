from dataclasses import replace

import pytest

from football_vision.common.schemas import BoundingBox, Detection
from football_vision.detection.postprocess import fuse_overlapping_detections


def box(identifier, x, confidence=0.8, label="player"):
    return Detection(identifier, 0, 0, label, confidence, BoundingBox(x, 0, x + 20, 40))


def test_fusion_combines_geometry_without_inventing_confidence():
    result = fuse_overlapping_detections([box("a", 0), box("b", 2, 0.6)], iou_threshold=0.5)
    assert len(result) == 1
    assert result[0].confidence == 0.8
    assert result[0].bbox.x1 == pytest.approx(2 * 0.6 / 1.4)
    assert result[0].detection_id == "a"


def test_separate_people_and_classes_do_not_fuse():
    result = fuse_overlapping_detections(
        [box("a", 0), box("b", 50), box("c", 0, label="ball")], iou_threshold=0.5
    )
    assert len(result) == 3


def test_mixed_frames_rejected():
    with pytest.raises(ValueError):
        fuse_overlapping_detections(
            [box("a", 0), replace(box("b", 0), frame_index=1)], iou_threshold=0.5
        )
