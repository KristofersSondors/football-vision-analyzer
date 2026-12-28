"""Make a review desk for new-video frames not in the screened experiment."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/mettarfs-new-video-ball-300-20261001"
VERIFIED = ROOT / "data/annotations/mettarfs-assistant-clear-ball-v1/provenance.json"
OUTPUT = ROOT / "data/annotations/mettarfs-pending-review-182-v1"


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError("Remaining-frame review already exists")
    original = json.loads((SOURCE / "annotations.coco.json").read_text(encoding="utf-8"))
    original_drafts = json.loads((SOURCE / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    screened = {item["source_image_id"] for item in json.loads(VERIFIED.read_text(encoding="utf-8"))["images"]}
    if len(screened) != 118:
        raise ValueError("Expected 118 screened examples")
    (OUTPUT / "images").mkdir(parents=True)
    grouped: dict[int, list[dict]] = {}
    for proposal in original["annotations"]:
        grouped.setdefault(proposal["image_id"], []).append(proposal)
    images, proposals, drafts, provenance = [], [], {}, []
    for old in original["images"]:
        old_id = old["id"]
        if old_id in screened:
            continue
        new_id = len(images)+1
        image = copy.deepcopy(old)
        image["id"] = new_id
        images.append(image)
        shutil.copy2(SOURCE / "images" / image["file_name"], OUTPUT / "images" / image["file_name"])
        lookup = {}
        for row in grouped.get(old_id, []):
            proposed = copy.deepcopy(row)
            proposed.update(id=len(proposals)+1, image_id=new_id)
            lookup[row["id"]] = proposed["id"]
            proposals.append(proposed)
        if str(old_id) in original_drafts:
            draft = copy.deepcopy(original_drafts[str(old_id)])
            draft["source_annotation_id"] = lookup[draft["source_annotation_id"]]
            drafts[str(new_id)] = draft
        provenance.append(dict(image_id=new_id, original_image_id=old_id,
                               source_frame_index=image["source_frame_index"]))
    if len(images) != 182:
        raise AssertionError(f"Expected 182 remaining frames, got {len(images)}")
    info = copy.deepcopy(original["info"])
    info.update(annotation_status="unreviewed", training_admitted=False,
                note="New-video frames not admitted in assistant experiment; verify active ball before training.")
    _write_json_atomic(OUTPUT / "annotations.coco.json", dict(
        info=info, images=images, annotations=proposals,
        categories=original["categories"], licenses=[]))
    _write_json_atomic(OUTPUT / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(OUTPUT / "annotations.coco.json"),
        author="automatic_detector_not_visual_review", human_approved=False,
        method="Unverified model suggestions. Check box/visibility; no suggestion does not mean hidden.",
        drafts=drafts))
    _write_json_atomic(OUTPUT / "selection-audit.json", dict(
        images=provenance, source_batch=str(SOURCE.relative_to(ROOT)),
        excluded_assistant_screened_images=118, training_admitted=False,
        human_reviewed=False))
    progress = BallAnnotationReviewStore(OUTPUT).session_payload()["progress"]
    if progress["total"] != 182 or progress["reviewed"]:
        raise AssertionError(progress)
    print(json.dumps(dict(images=182, draft_choices=len(drafts), reviewed=0), indent=2))


if __name__ == "__main__":
    main()
