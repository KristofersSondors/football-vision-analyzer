"""Project approved crop labels onto original training images, with checked lineage."""
import copy
import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.training.integrity import sha256_file


def apply_crop_reviews(parent, review, mapping):
    result = copy.deepcopy(parent)
    images = {im["id"]: im for im in result["images"]}
    reviewed = {im["id"]: im for im in review["images"]}
    boxes = {a["image_id"]: a for a in result["annotations"]}
    new_boxes = {a["image_id"]: a for a in review["annotations"]}
    seen = set()
    for entry in mapping:
        pid, rid = entry["parent_image_id"], entry["review_image_id"]
        if pid in seen or pid not in images or rid not in reviewed:
            raise ValueError("Invalid or duplicate crop-review mapping")
        seen.add(pid)
        original, crop = images[pid], reviewed[rid]
        if crop.get("spare_balls") or crop.get("ball_visibility") not in {
            "visible_partial", "visible_clear", "visible_blurred", "visible_stationary", "visible_unspecified"}:
            raise ValueError("Crop overlay currently requires reviewed positives without spares")
        left,top,cw,ch = crop["source_crop_xywh"]
        if (crop["width"],crop["height"]) != (cw,ch) or not (
            0 <= left and 0 <= top and left+cw <= original["width"] and top+ch <= original["height"]
        ):
            raise ValueError("Review crop outside parent")
        x,y,w,h = new_boxes[rid]["bbox"]
        if not (0 <= x < x+w <= cw and 0 <= y < y+h <= ch):
            raise ValueError("Reviewed ball outside crop")
        if pid not in boxes:
            raise ValueError("Existing parent positive missing")
        boxes[pid].update(bbox=[round(x+left,3),round(y+top,3),w,h],area=round(w*h,3),
                         review_source="human_crop_recheck",box_source="reviewed_crop_projection")
        original.update(ball_visibility=crop["ball_visibility"],
                        play_state=crop.get("play_state","unknown"),
                        ball_context=crop.get("ball_context","unknown"),spare_balls=[],
                        crop_review_image_id=rid,review_source="human_crop_recheck",
                        sampling_parent_key=crop["parent_image_sha256"])
    return result


def verify_crop_overlay(path, data):
    # Imported lazily to avoid a module-level cycle with the integrity dispatcher.
    from football_vision.training.integrity import _verify_review_export

    spec = data["info"]["human_crop_overlay"]
    parent_path, review_path = Path(spec["parent_labels"]), Path(spec["review_labels"])
    if path.resolve() in {parent_path.resolve(), review_path.resolve()}:
        raise ValueError("Crop overlay cannot reference itself")
    for file,key in ((parent_path,"parent_labels_sha256"),(review_path,"review_labels_sha256"),
                     (review_path.parent/"review-state.json","review_state_sha256")):
        if sha256_file(file) != spec[key]:
            raise ValueError("Crop-overlay source review changed")
    _verify_review_export(parent_path)
    _verify_review_export(review_path)
    parent=json.loads(parent_path.read_text())
    review=json.loads(review_path.read_text())
    expected=apply_crop_reviews(parent,review,spec["mapping"])
    if any(data[key] != expected[key] for key in ("images","annotations","categories")):
        raise ValueError("Crop overlay differs from saved human decisions")
    original={im["id"]:im for im in parent["images"]}
    reviewed={im["id"]:im for im in review["images"]}
    for im in data["images"]:
        if sha256_file(path.parent/"images"/im["file_name"]) != sha256_file(parent_path.parent/"images"/im["file_name"]):
            raise ValueError("Overlay parent pixels changed")
    for entry in spec["mapping"]:
        crop=reviewed[entry["review_image_id"]]
        source=parent_path.parent/"images"/original[entry["parent_image_id"]]["file_name"]
        if sha256_file(source) != crop["parent_image_sha256"]:
            raise ValueError("Crop references different parent pixels")
        left,top,w,h=crop["source_crop_xywh"]
        pixels=cv2.imread(str(source))
        observed=cv2.imread(str(review_path.parent/"images"/crop["file_name"]))
        if pixels is None or observed is None or not np.array_equal(pixels[top:top+h,left:left+w],observed):
            raise ValueError("Review crop pixels differ from native parent")
