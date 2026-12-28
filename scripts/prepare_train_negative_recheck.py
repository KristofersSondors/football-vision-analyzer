"""Stage tiled disagreements with existing train labels for explicit human re-review."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/football-ball-contact-v1/train"
MINING = ROOT / "outputs/training-experiments/contact-train-tiled-negative-mining-v1/candidates.json"
DEST = ROOT / "data/annotations/contact-train-negative-recheck-38-v1"


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"Refusing to replace review batch: {DEST}")
    mined = json.loads(MINING.read_text(encoding="utf-8"))
    parent_path = SOURCE / "_annotations.coco.json"
    if (mined["status"] != "requires_visual_identity_review_not_training_labels"
            or mined["split"] != "train"
            or mined["labels_sha256"] != sha256_file(parent_path)):
        raise ValueError("Mining no longer matches frozen train labels")
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    parent_images = {row["id"]: row for row in parent["images"]}
    if len(mined["records"]) != 38 or len({r["image_id"] for r in mined["records"]}) != 38:
        raise ValueError("Expected 38 distinct disagreement images")
    (DEST / "images").mkdir(parents=True)
    images, proposals, drafts, mapping = [], [], {}, []
    for new_id, record in enumerate(mined["records"], 1):
        original = parent_images[record["image_id"]]
        if original["ball_visibility"] not in {"occluded", "out_of_frame"}:
            raise ValueError("A candidate was not originally reviewed negative")
        image_path = SOURCE / original["file_name"]
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        shutil.copyfile(image_path, DEST / "images" / original["file_name"])
        image = dict(original)
        image["id"] = new_id
        image["ball_visibility"] = "unreviewed"
        image.pop("review_status", None)
        image["prior_train_image_id"] = original["id"]
        image["prior_reviewed_visibility"] = original["ball_visibility"]
        images.append(image)
        x, y, w, h = map(float, record["bbox"])
        proposals.append(dict(id=new_id, image_id=new_id, category_id=1,
                              bbox=[x, y, w, h], area=w * h, iscrowd=0,
                              score=record["score"],
                              proposal_source="tiled_detector_disagreement_not_ground_truth"))
        drafts[str(new_id)] = dict(
            visibility=original["ball_visibility"], bbox=None, source_annotation_id=None,
            reason="audit_override: Prior reviewed label says no visible active ball, but tiled detector points to the shown object. Inspect the entire frame. If it is the active ball, choose its box and correct visibility; otherwise confirm the negative.")
        mapping.append(dict(review_image_id=new_id, original_train_image_id=original["id"],
                            source_image_sha256=sha256_file(image_path),
                            proposal_score=record["score"],
                            prior_visibility=original["ball_visibility"]))
    _write_json_atomic(DEST / "annotations.coco.json", dict(
        info=dict(annotation_task="ball", annotation_status="unreviewed",
                  intended_split="train", training_admitted=False,
                  source="reviewed_contact_train_negatives_with_tiled_disagreement",
                  parent_train_annotations=str(parent_path),
                  parent_train_annotations_sha256=sha256_file(parent_path),
                  mining_sha256=sha256_file(MINING),
                  warning="Mixed source matches; partition by original source before any train admission."),
        images=images, annotations=proposals, categories=[dict(id=1, name="ball")]))
    _write_json_atomic(DEST / "review-drafts.json", dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(DEST / "annotations.coco.json"),
        author="prior_human_negative_with_model_disagreement",
        human_approved=False, drafts=drafts))
    _write_json_atomic(DEST / "source-mapping.json", dict(
        purpose="Recheck possible old false negatives and model hard negatives; do not train directly",
        parent_train_labels_sha256=sha256_file(parent_path),
        tiled_candidates_sha256=sha256_file(MINING), images=mapping))
    progress = BallAnnotationReviewStore(DEST).session_payload()["progress"]
    if progress["total"] != 38 or progress["reviewed"] != 0:
        raise ValueError(f"Unexpected review progress: {progress}")
    print(f"Prepared {progress['total']} train-only disagreements: {DEST}")


if __name__ == "__main__":
    main()
