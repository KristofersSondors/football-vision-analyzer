"""Freeze conservative assistant-checked visible balls from the new video.

IDs were manually screened in full-frame-plus-crop audit sheets. This is an
assistant-reviewed experimental subset, not a claim of human-verified ground
truth. Uncertain images remain in the parent review queue.
"""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/mettarfs-new-video-ball-300-20261001"
OUTPUT = ROOT / "data/annotations/mettarfs-assistant-clear-ball-v1"
IDS = {
    1, 2, 11, 21, 29, 36, 47, 48, 49, 50, 51, 52,
    64, 66, 72, 73, 74, 75, 76, 79, 80, 81, 82, 87, 90, 91, 92,
    98, 99, 105, 106, 110, 111, 112, 113, 115, 116, 118, 119, 120, 121, 122, 124,
    129, 130, 133, 135, 138, 139, 140, 141, 143, 147, 148, 149, 150, 157, 158,
    175, 176, 191, 197, 199, 201, 202, 207, 208, 209, 210, 211, 212, 213, 214, 215, 217, 218,
    219, 221, 225, 227, 228, 229, 230, 231, 232, 234, 235, 237, 238, 241, 244, 247, 248, 252, 253, 254,
    255, 256, 257, 258, 261, 263, 264, 265, 267, 268, 270, 274, 275, 276, 278, 280, 281, 282, 283, 284,
    288, 289, 290, 294, 295, 299, 300,
}


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError("Assistant-review subset already exists; refusing to overwrite")
    data = json.loads((SOURCE / "annotations.coco.json").read_text(encoding="utf-8"))
    original_drafts = json.loads((SOURCE / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    original_images = {image["id"]: image for image in data["images"]}
    original_proposals = {row["id"]: row for row in data["annotations"]}
    (OUTPUT / "images").mkdir(parents=True)
    images, proposals, drafts, provenance = [], [], {}, []
    for old_id in sorted(IDS):
        if str(old_id) not in original_drafts:
            raise ValueError(f"No model draft for visually screened image {old_id}")
        draft = original_drafts[str(old_id)]
        if draft["confidence"] < .85:
            continue
        old_image = original_images[old_id]
        old_proposal = original_proposals[draft["source_annotation_id"]]
        if old_proposal["image_id"] != old_id or old_proposal["bbox"] != draft["bbox"]:
            raise ValueError("Draft and proposal mismatch")
        new_id = len(images) + 1
        image = copy.deepcopy(old_image)
        image["id"] = new_id
        images.append(image)
        shutil.copy2(SOURCE / "images" / image["file_name"], OUTPUT / "images" / image["file_name"])
        proposal = copy.deepcopy(old_proposal)
        proposal.update(id=new_id, image_id=new_id)
        proposals.append(proposal)
        drafts[str(new_id)] = dict(visibility="visible_unspecified", bbox=draft["bbox"],
                                   source_annotation_id=new_id, confidence=draft["confidence"],
                                   reason="unverified_model_suggestion: assistant screened full frame and enlarged candidate crop")
        provenance.append(dict(new_image_id=new_id, source_image_id=old_id,
                               source_frame_index=old_image["source_frame_index"],
                               confidence=draft["confidence"],
                               image_sha256=sha256_file(OUTPUT / "images" / image["file_name"])))
    if len(images) < 70:
        raise ValueError(f"Only {len(images)} conservative visible examples selected")
    info = copy.deepcopy(data["info"])
    info.update(annotation_status="unreviewed", training_admitted=False,
                review_method="assistant_visual_contact_sheet_v1",
                review_limitation="Assistant screened full frames and enlarged crops; these are not human-confirmed labels.")
    _write_json_atomic(OUTPUT / "annotations.coco.json", dict(
        info=info, images=images, annotations=proposals, categories=data["categories"], licenses=[]))
    _write_json_atomic(OUTPUT / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(OUTPUT / "annotations.coco.json"),
        author="automatic_detector_plus_assistant_screen", human_approved=False,
        method="Conservative visually screened subset; inspect at native resolution before production admission.",
        drafts=drafts))
    _write_json_atomic(OUTPUT / "provenance.json", dict(
        source_batch=str(SOURCE.relative_to(ROOT)), source_annotations_sha256=sha256_file(SOURCE / "annotations.coco.json"),
        selection="Contact-sheet visual screening; obvious background/boot/person matches omitted; confidence >=0.85.",
        reviewer="assistant", human_approved=False, images=provenance))
    store = BallAnnotationReviewStore(OUTPUT)
    for image in images:
        image_id = image["id"]
        draft = drafts[str(image_id)]
        store.save_review(image_id, visibility="visible_clear", bbox=draft["bbox"],
                          source_annotation_id=image_id)
    store.finalize()
    labels = OUTPUT / "annotations.reviewed.coco.json"
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task="ball", require_reviewed=True)
    if counts["images"] != len(images) or counts["annotations"] != len(images):
        raise AssertionError(counts)
    print(json.dumps(dict(images=len(images), boxes=len(images), reviewer="assistant",
                          human_approved=False, source_match=info["source_match_id"],
                          labels_sha256=sha256_file(labels)), indent=2))


if __name__ == "__main__":
    main()
