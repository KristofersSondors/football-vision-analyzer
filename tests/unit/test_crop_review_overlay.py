import copy
import json

import cv2
import numpy as np
import pytest

from football_vision.training.crop_review_overlay import apply_crop_reviews, verify_crop_overlay
from football_vision.training.integrity import sha256_file


def example():
    parent={"info":{},"images":[{"id":1,"file_name":"a.png","width":80,"height":60,
            "ball_visibility":"visible_partial"}],
            "annotations":[{"id":1,"image_id":1,"category_id":1,"bbox":[22,22,8,7],"area":56}],
            "categories":[{"id":1,"name":"ball"}]}
    review={"images":[{"id":10,"file_name":"crop.png","width":40,"height":30,
            "source_crop_xywh":[10,10,40,30],"ball_visibility":"visible_clear",
            "spare_balls":[],"play_state":"restart","ball_context":"feet_contact",
            "parent_image_sha256":"parent"}],
            "annotations":[{"image_id":10,"bbox":[3.5,5.5,8,7]}]}
    return parent,review,[{"parent_image_id":1,"review_image_id":10}]


def test_crop_corrections_project_to_parent_without_mutating_source():
    parent,review,mapping=example()
    before=copy.deepcopy(parent)
    corrected=apply_crop_reviews(parent,review,mapping)
    assert corrected["annotations"][0]["bbox"]==[13.5,15.5,8,7]
    assert corrected["images"][0]["ball_visibility"]=="visible_clear"
    assert corrected["images"][0]["play_state"]=="restart"
    assert corrected["images"][0]["ball_context"]=="feet_contact"
    assert parent==before


def test_crop_overlay_rejects_duplicate_parent_or_outside_geometry():
    parent,review,mapping=example()
    with pytest.raises(ValueError,match="duplicate"):
        apply_crop_reviews(parent,review,mapping*2)
    review["annotations"][0]["bbox"]=[39,5,8,7]
    with pytest.raises(ValueError,match="outside"):
        apply_crop_reviews(parent,review,mapping)


def test_overlay_verifies_parent_and_native_crop_pixels(tmp_path,monkeypatch):
    import football_vision.training.integrity as integrity
    monkeypatch.setattr(integrity,"_verify_review_export",lambda path:None)
    parent,review,mapping=example()
    for name in ("parent","review","overlay"):
        (tmp_path/name/"images").mkdir(parents=True)
    pixels=np.arange(80*60*3,dtype=np.uint8).reshape(60,80,3)
    for folder in ("parent","overlay"):
        assert cv2.imwrite(str(tmp_path/folder/"images/a.png"),pixels)
    assert cv2.imwrite(str(tmp_path/"review/images/crop.png"),pixels[10:40,10:50])
    review["images"][0]["parent_image_sha256"]=sha256_file(tmp_path/"parent/images/a.png")
    p,r,o=[tmp_path/name/"annotations.reviewed.coco.json" for name in ("parent","review","overlay")]
    p.write_text(json.dumps(parent),encoding="utf-8")
    r.write_text(json.dumps(review),encoding="utf-8")
    state=r.parent/"review-state.json"
    state.write_text("{}",encoding="utf-8")
    result=apply_crop_reviews(parent,review,mapping)
    result["info"]["human_crop_overlay"]={"parent_labels":str(p),"parent_labels_sha256":sha256_file(p),
        "review_labels":str(r),"review_labels_sha256":sha256_file(r),
        "review_state_sha256":sha256_file(state),"mapping":mapping}
    verify_crop_overlay(o,result)
    assert cv2.imwrite(str(tmp_path/"review/images/crop.png"),np.zeros((30,40,3),dtype=np.uint8))
    with pytest.raises(ValueError,match="crop pixels"):
        verify_crop_overlay(o,result)
