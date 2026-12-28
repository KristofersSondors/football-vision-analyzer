"""Publish detector suggestions for human review, never as test labels."""

from __future__ import annotations

import json
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"
PROPOSALS = ROOT / "outputs/watford-spaced-test-review-250-20260929-v1/model-proposals"


def main() -> None:
    source = BATCH / "annotations.coco.json"
    if (BATCH / "review-drafts.json").exists() or (BATCH / "review-state.json").exists():
        raise FileExistsError("Review has begun or drafts are already published")
    data = json.loads(source.read_text(encoding="utf-8"))
    if data["annotations"] or len(data["images"]) != 250:
        raise ValueError("Unexpected review source")
    manifest = json.loads((PROPOSALS / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((PROPOSALS / "status.json").read_text(encoding="utf-8"))
    if (status["status"] != "complete_unreviewed"
            or manifest["source_annotations_sha256"] != sha256_file(source)
            or status["processed_images"] != 250):
        raise ValueError("Proposal run is incomplete or points to different frames")
    by_id = {}
    for chunk in sorted(PROPOSALS.glob("proposals-*.json")):
        value = json.loads(chunk.read_text(encoding="utf-8"))
        if (value["source_annotations_sha256"] != manifest["source_annotations_sha256"]
                or value["checkpoint_sha256"] != manifest["checkpoint_sha256"]):
            raise ValueError("Proposal chunk provenance mismatch")
        for row in value["rows"]:
            image_id = int(row["image_id"])
            if image_id in by_id:
                raise ValueError("Duplicate image in proposal chunks")
            by_id[image_id] = row
    if set(by_id) != {item["id"] for item in data["images"]}:
        raise ValueError("Proposal chunks do not cover all review frames")
    annotations, drafts = [], {}
    for image in data["images"]:
        image_id = int(image["id"])
        hits = by_id[image_id]["proposals"]
        rows = []
        for hit in hits:
            box = hit["bbox"]
            annotation = {
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": 1,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
                "score": hit["score"],
                "proposal_status": "unreviewed_tiled_model_suggestion",
            }
            annotations.append(annotation)
            rows.append(annotation)
        if (rows and rows[0]["score"] >= 0.65
                and (len(rows) == 1 or rows[0]["score"] - rows[1]["score"] >= 0.15)):
            first = rows[0]
            drafts[str(image_id)] = {
                "visibility": "visible_clear",
                "bbox": first["bbox"],
                "source_annotation_id": first["id"],
                "confidence": first["score"],
                "reason": "Unverified model suggestion. Inspect the actual ball, active-ball identity, box, and clear/partial/blurred status. A boot or spare ball can score highly.",
            }
    data["annotations"] = annotations
    data["info"]["prelabel_model"] = "rfdetr-small-contact-v1-tiled-2x2-overlap-0.15"
    data["info"]["prelabel_checkpoint_sha256"] = manifest["checkpoint_sha256"]
    data["info"]["prelabel_threshold"] = manifest["threshold"]
    _write_json_atomic(source, data)
    _write_json_atomic(BATCH / "review-drafts.json", {
        "schema_version": "1.0",
        "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(source),
        "author": "automatic_detector_not_visual_review",
        "human_approved": False,
        "method": "Tiled current model proposes boxes. A score >=0.65 and >=0.15 lead makes a provisional visible-clear choice; every frame still needs visual confirmation. No absent-ball inference.",
        "drafts": drafts,
    })
    progress = BallAnnotationReviewStore(BATCH).session_payload()["progress"]
    if progress["reviewed"] != 0:
        raise ValueError("Unexpected existing review state")
    _write_json_atomic(BATCH / "review-preparation-result.json", {
        "status": "ready_for_human_review_not_ground_truth",
        "images": 250,
        "proposals": len(annotations),
        "provisional_choices": len(drafts),
        "undecided_frames": 250 - len(drafts),
        "source_annotations_sha256": sha256_file(source),
        "machine_drafts_sha256": sha256_file(BATCH / "review-drafts.json"),
        "training_admitted": False,
        "warning": "This is the one-time test match. Do not train on any frame, even after review.",
    })
    print(json.dumps({"images": 250, "proposals": len(annotations),
                      "ai_choices": len(drafts), "needs_decision": 250 - len(drafts)}))


if __name__ == "__main__":
    main()
