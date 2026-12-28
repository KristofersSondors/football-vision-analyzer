import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def crop_module():
    path=Path(__file__).resolve().parents[2]/"scripts/stage_balanced_partial_100_review.py"
    spec=importlib.util.spec_from_file_location("balanced_crop_review",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_review_uses_100_distinct_source_images(crop_module):
    assert len(crop_module.SELECTED)==len(set(crop_module.SELECTED))==100


@pytest.mark.parametrize("box,width,height",[([0,0,8,8],1920,1080),([1900,1060,20,20],1920,1080),
    ([40.1,30.2,12.3,13.4],100,80),([300,200,90,70],640,480)])
def test_native_crops_never_truncate_ball_or_leave_parent(crop_module,box,width,height):
    for key in range(20):
        x,y,w,h=crop_module.crop_box(box,width,height,key)
        bx,by,bw,bh=box
        assert 0<=x<=bx and 0<=y<=by
        assert bx+bw<=x+w<=width and by+bh<=y+h<=height
