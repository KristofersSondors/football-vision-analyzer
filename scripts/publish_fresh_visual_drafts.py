"""Publish screened candidate boxes as unapproved drafts, never negative labels."""

import json
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]


def main():
    triage_path = ROOT / "outputs/fresh-hardcase-pool-v1/review/assistant-triage.json"
    triage = json.loads(triage_path.read_text(encoding="utf-8"))
    prepared = []
    for name, screened in triage["sources"].items():
        batch = ROOT / f"data/annotations/ball-fresh-{name}-100-v1"
        source = batch / "annotations.coco.json"
        if any((batch / f).exists() for f in ("review-drafts.json", "review-state.json")):
            raise ValueError(f"Refusing to overwrite existing review: {batch}")
        if sha256_file(source) != screened["annotations_sha256"]:
            raise ValueError("Screened annotations changed")
        data = json.loads(source.read_text(encoding="utf-8"))
        assert len(data["images"]) == 100
        annotations = {a["id"]: a for a in data["annotations"]}
        drafts = {}
        for decision in screened["decisions"]:
            if decision["decision"] != "likely_ball_verify_active_identity":
                continue
            annotation = annotations[decision["annotation_id"]]
            key = str(decision["image_id"])
            assert annotation["image_id"] == decision["image_id"]
            if key in drafts:
                raise ValueError(f"Multiple selected balls in image {key}")
            drafts[key] = {
                "visibility": "visible_clear",
                "bbox": annotation["bbox"],
                "source_annotation_id": annotation["id"],
                "reason": "audit_override_visual_candidate_screening_verify_active_ball_and_visibility",
            }
        prepared.append((batch, {
            "schema_version": "1.0",
            "annotation_task": "ball",
            "source_annotations_sha256": sha256_file(source),
            "author": "assistant_visual_review",
            "human_approved": False,
            "method": "Visual candidate crop screening. Visible-clear is provisional: verify visibility and active-ball identity. Uncertain frames have no draft, not an absent-ball label.",
            "triage_sha256": sha256_file(triage_path),
            "drafts": drafts,
        }))
    for batch, payload in prepared:
        _write_json_atomic(batch / "review-drafts.json", payload)
        session = BallAnnotationReviewStore(batch).session_payload()
        assert len(session["items"]) == 100
        assert session["progress"]["reviewed"] == 0
        print(json.dumps({"batch": batch.name, "frames": 100,
                          "draft_boxes": len(payload["drafts"]), "human_reviewed": 0}))


if __name__ == "__main__":
    main()
