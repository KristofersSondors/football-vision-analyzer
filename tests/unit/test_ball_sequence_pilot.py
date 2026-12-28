import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("sequence_pilot", Path(__file__).parents[2] / "scripts/prepare_ball_sequence_pilot.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_crop_preserves_edge_ball():
    assert module.crop_bounds([1268,710,12,10],1280,720) == (1024,464,256,256)


@pytest.mark.parametrize("box", [[-1,0,4,4], [0,0,0,4], [0,0,300,300], [float('nan'),0,4,4]])
def test_invalid_crops_rejected(box):
    with pytest.raises(ValueError):
        module.crop_bounds(box,1280,720)


def test_selection_inherits_only_existing_positive_labels():
    images = [{"id":i,"source_frame_index":i*10,"ball_visibility":"visible_partial"} for i in range(10)]
    data = {"images":images, "annotations":[{"image_id":i,"bbox":[1,2,3,4]} for i in range(9)]}
    selected = module.select_centres(data,3)
    assert [image["id"] for image,box in selected] == [0,4,8]
    assert all(box == [1,2,3,4] for image,box in selected)
