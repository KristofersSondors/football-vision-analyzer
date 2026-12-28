"""Apply a small, verified human re-review by replacing old labels in-place.

The original reviewed batch is never modified. A fork has the same image count
and image IDs, so corrected positives cannot coexist with contradictory old
negative copies during training.
"""

from __future__ import annotations

import copy
from typing import Any


def corrected_batch_contents(
    original: dict[str, Any],
    re_review: dict[str, Any],
    mapping: list[dict[str, int]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return expected images and annotations for a reviewed correction fork."""
    if not mapping or len({row["parent_image_id"] for row in mapping}) != len(mapping):
        raise ValueError("Correction mapping is empty or repeats parent images")
    if len({row["review_image_id"] for row in mapping}) != len(mapping):
        raise ValueError("Correction mapping repeats review images")
    images = copy.deepcopy(original["images"])
    annotations = copy.deepcopy(original["annotations"])
    old_images = {row["id"]: row for row in original["images"]}
    new_images = {row["id"]: row for row in re_review["images"]}
    new_annotations = {row["image_id"]: row for row in re_review["annotations"]}
    old_annotated = {row["image_id"] for row in annotations}
    output_images = {row["id"]: row for row in images}
    next_id = max((row["id"] for row in annotations), default=0) + 1
    for row in mapping:
        old_id, review_id = row["parent_image_id"], row["review_image_id"]
        old = old_images[old_id]
        reviewed = new_images[review_id]
        correction = new_annotations[review_id]
        if old_id in old_annotated or old["ball_visibility"] not in {"occluded", "out_of_frame"}:
            raise ValueError("Correction target is not a previously reviewed negative")
        if (reviewed.get("prior_reviewed_visibility") != old["ball_visibility"]
                or reviewed.get("prior_train_image_id") != row["train_image_id"]
                or reviewed["source_frame_index"] != old["source_frame_index"]
                or reviewed["width"] != old["width"]
                or reviewed["height"] != old["height"]
                or reviewed["ball_visibility"] not in {
                    "visible_clear", "visible_blurred", "visible_partial",
                    "visible_stationary", "visible_unspecified",
                }):
            raise ValueError("Re-review does not match the original source image")
        target = output_images[old_id]
        target["ball_visibility"] = reviewed["ball_visibility"]
        target["review_source"] = "corrected_human_re_review"
        target["correction_review_image_id"] = review_id
        x, y, w, h = correction["bbox"]
        annotations.append({
            "id": next_id,
            "image_id": old_id,
            "category_id": 1,
            "bbox": [x, y, w, h],
            "area": w * h,
            "iscrowd": 0,
            "box_source": "corrected_human_re_review",
        })
        next_id += 1
    return images, annotations
