import importlib.util
import json
from pathlib import Path

import pytest

from football_vision.training.integrity import _verify_review_export, sha256_file

spec = importlib.util.spec_from_file_location('positive_crops',Path(__file__).resolve().parents[2]/'scripts/prepare_ball_boot_positive_crops.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_crop_preserves_box_and_varies_position():
    box = [1000,600,10,6]
    a = module.crop_bounds(box,3840,1906,80)
    b = module.crop_bounds(box,3840,1906,81)
    assert a != b
    for x,y,w,h in (a,b):
        assert x<=1000 and y<=600 and x+w>=1010 and y+h>=606


def test_crop_rejects_invalid_box():
    with pytest.raises(ValueError):
        module.crop_bounds([-1,0,10,6],3840,1906,80)


def test_derived_review_guards_parent_and_translation(tmp_path):
    parent = tmp_path/'parent.json'
    parent.write_text(json.dumps({'images':[{'id':1,'width':1000,'height':1000,
        'source_frame_index':80,'ball_visibility':'visible_clear'}],
        'annotations':[{'image_id':1,'bbox':[300,300,8,6]}]}))
    state = tmp_path/'review-state.json'
    state.write_text('{}')
    audit = tmp_path/'audit.json'
    audit.write_text(json.dumps({'identity_recheck_frames':[],'tightness_recheck_frames':[]}))
    derived = {'info':{'derived_human_review':{'labels_path':str(parent),
        'labels_sha256':sha256_file(parent),'state_sha256':sha256_file(state),
        'audit_path':str(audit),'audit_sha256':sha256_file(audit)}},
        'images':[{'id':1,'parent_image_id':1,'width':512,'height':512,
        'source_frame_index':80,'ball_visibility':'visible_clear','source_crop_xywh':[100,100,512,512]}],
        'annotations':[{'image_id':1,'bbox':[200,200,8,6]}]}
    path = tmp_path/'derived.json'
    path.write_text(json.dumps(derived))
    _verify_review_export(path)
    derived['annotations'][0]['bbox'][0] += 1
    path.write_text(json.dumps(derived))
    with pytest.raises(ValueError,match='audited human box'):
        _verify_review_export(path)
    state.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='human review changed'):
        _verify_review_export(path)
