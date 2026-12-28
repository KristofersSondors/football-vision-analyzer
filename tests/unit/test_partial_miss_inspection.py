"""Geometry and diagnostic matching must not imply that nearby boots match balls."""
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def inspection():
    script = Path(__file__).resolve().parents[2] / "scripts/inspect_current_partial_misses.py"
    spec = importlib.util.spec_from_file_location("partial_inspection",script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_crop_bounds_preserve_size_and_clip_to_native_pixels(inspection):
    assert inspection.crop_bounds(1920,1080,[0,0,10,10],320) == (0,0,320,320)
    assert inspection.crop_bounds(1920,1080,[1910,1070,10,10],320) == (1600,760,1920,1080)
    assert inspection.crop_bounds(100,80,[20,20,10,10],320) == (0,0,100,80)


def test_iou_is_not_center_distance(inspection):
    assert inspection.iou([10,10,10,10],[10,10,10,10]) == 1
    assert inspection.iou([10,10,10,10],[20,10,10,10]) == 0
    assert inspection.iou([10,10,10,10],[12,12,6,6]) == pytest.approx(.36)


def test_matching_keeps_low_confidence_but_rejects_nearby_boot(inspection):
    predictions = [{"image_id":1,"bbox":[10,10,10,10],"score":.04},
                   {"image_id":1,"bbox":[22,10,10,10],"score":.95},
                   {"image_id":2,"bbox":[10,10,10,10],"score":.99}]
    result = inspection.candidates(predictions,1,[10,10,10,10])
    assert result["matching_score"] == .04
    assert result["best_iou"]["iou"] == 1


def test_no_matching_proposal_is_distinct_from_wrong_localization(inspection):
    result = inspection.candidates([{"image_id":1,"bbox":[10,10,2,2],"score":.9}],1,[10,10,10,10])
    assert result["matching_score"] is None
    assert result["best_iou"]["iou"] == pytest.approx(.04)
