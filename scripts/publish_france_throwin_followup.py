"""Fork unreviewed throw-in frames into a separate, unapproved review batch.

Never change the live 7,200-frame review. Human-saved frames are omitted at
publication time, so the assistant cannot silently replace those decisions.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-france-2min-full-20260928-pending-v1"
DECISIONS = ROOT / "outputs/two-minute-france-20260928/assistant-throwin-358-857-unapproved.json"
DEST = ROOT / "data/annotations/ball-france-throwin-followup-assistant-20260928-v1"


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"Refusing to replace published review: {DEST}")
    source = BallAnnotationReviewStore(SOURCE)
    decisions = json.loads(DECISIONS.read_text(encoding="utf-8"))
    with source._transaction():
        source_state_hash = sha256_file(source.state_path)
        already_reviewed = set(map(int, source._state["reviews"]))
        selected = [image_id for image_id in range(534, 858) if image_id not in already_reviewed]
        source_data = json.loads(source.annotation_path.read_text(encoding="utf-8"))
        images = [image for image in source_data["images"] if int(image["id"]) in selected]
        annotations = [
            item for item in source_data["annotations"]
            if int(item["image_id"]) in selected
        ]
        if not images:
            print("No unreviewed frames remain in 534–857; nothing published.")
            return
        (DEST / "images").mkdir(parents=True)
        for image in images:
            name = image["file_name"]
            os.link(SOURCE / "images" / name, DEST / "images" / name)
        info = dict(source_data["info"])
        info.update({
            "description": "Assistant throw-in follow-up; only frames not saved in the parent review at publication",
            "annotation_status": "unreviewed",
            "training_admitted": False,
            "parent_review_batch": str(SOURCE),
            "parent_annotations_sha256": sha256_file(source.annotation_path),
            "parent_review_state_sha256_at_publication": source_state_hash,
            "assistant_decision_file_sha256": sha256_file(DECISIONS),
        })
        coco = {
            "info": info,
            "images": images,
            "annotations": annotations,
            "categories": source_data["categories"],
            "licenses": source_data.get("licenses", []),
        }
        _write_json_atomic(DEST / "annotations.coco.json", coco)
        drafts = {}
        for image_id in selected:
            decision = decisions["rows"][str(image_id)]["decision"]
            if decision is None:
                continue
            drafts[str(image_id)] = {
                "visibility": decision["visibility"],
                "bbox": decision["bbox"],
                "source_annotation_id": decision["source_annotation_id"],
                "reason": decision["method"] + "; provisional assistant suggestion, verify before saving",
            }
        _write_json_atomic(DEST / "review-drafts.json", {
            "schema_version": "1.0",
            "annotation_task": "ball",
            "source_annotations_sha256": sha256_file(DEST / "annotations.coco.json"),
            "author": "assistant_temporal_visual_pass",
            "human_approved": False,
            "method": "Time-ordered frame strips, inspected candidate close-ups, and constrained temporal pixel tracking. Uncertain frames deliberately blank.",
            "drafts": drafts,
        })
        progress = BallAnnotationReviewStore(DEST).session_payload()["progress"]
        assert progress["reviewed"] == 0
        assert sha256_file(source.state_path) == source_state_hash
    print(json.dumps({
        "batch": str(DEST),
        "frames": len(selected),
        "assistant_drafts": len(drafts),
        "undecided": len(selected) - len(drafts),
        "human_approved": 0,
        "training_admitted": False,
        "parent_reviewed_omitted": len(already_reviewed.intersection(range(534, 858))),
    }, indent=2))


if __name__ == "__main__":
    main()
