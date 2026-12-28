"""Stage Chelsea partial-ball benchmark labels for an isolated accuracy audit.

This intentionally never edits the original validation set or admits its images to training.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-v1-valid-chelsea"
DEST = ROOT / "data/annotations/chelsea-partial-validation-audit-20260929"


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"Refusing to overwrite {DEST}")
    source_path = SOURCE / "annotations.reviewed.coco.json"
    original = json.loads(source_path.read_text(encoding="utf-8"))
    annotations = {int(row["image_id"]): row for row in original["annotations"]}
    selected = [row for row in original["images"] if row.get("ball_visibility") == "visible_partial"]
    if len(selected) != 17:
        raise ValueError(f"Expected 17 frozen partial examples, found {len(selected)}")
    (DEST / "images").mkdir(parents=True)
    images, drafts, ledger = [], {}, []
    for new_id, original_image in enumerate(selected, 1):
        old_id = int(original_image["id"])
        original_box = list(map(float, annotations[old_id]["bbox"]))
        shutil.copy2(SOURCE / "images" / original_image["file_name"],
                     DEST / "images" / original_image["file_name"])
        images.append(dict(original_image, id=new_id, ball_visibility="unreviewed",
                           review_status="unreviewed", original_validation_image_id=old_id,
                           intended_split="validation_audit_only"))
        drafts[str(new_id)] = dict(visibility="visible_partial", bbox=original_box,
                                   source_annotation_id=None,
                                   reason="Original Chelsea validation label. Verify whether the actual ball is visible and whether this box covers it; do not use this frame for training.")
        ledger.append(dict(audit_image_id=new_id, original_validation_image_id=old_id,
                           source_frame_index=original_image["source_frame_index"],
                           original_bbox=original_box))
    base = DEST / "annotations.coco.json"
    _write_json_atomic(base, dict(
        info=dict(annotation_task="ball", annotation_status="unreviewed",
                  description="Isolated audit of 17 partial-ball labels in the frozen Chelsea validation set",
                  source_sha256=original["info"]["source_sha256"],
                  source_validation_annotations_sha256=sha256_file(source_path),
                  intended_split="validation_audit_only", training_admitted=False,
                  warning="Never use these images or corrected labels for training. Do not alter the original benchmark until a versioned audit is approved."),
        images=images, annotations=[], categories=[dict(id=1, name="ball")], licenses=[]))
    _write_json_atomic(DEST / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(base),
        author="frozen_validation_label_copy", human_approved=False,
        method="Exact copy of original validation decisions and boxes; unverified audit draft",
        drafts=drafts))
    _write_json_atomic(DEST / "audit-ledger.json", dict(
        training_admitted=False, original_validation_unchanged=True,
        source_annotations_sha256=sha256_file(source_path), examples=ledger))
    progress = BallAnnotationReviewStore(DEST).session_payload()["progress"]
    if progress["total"] != 17 or progress["reviewed"] != 0:
        raise AssertionError(progress)
    print(json.dumps({"batch": str(DEST), "progress": progress}))


if __name__ == "__main__":
    main()
