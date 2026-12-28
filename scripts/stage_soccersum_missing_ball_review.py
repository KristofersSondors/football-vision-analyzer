"""Three manually inspected missing-label proposals; evaluation-only, never auto-trained."""

import hashlib
import json
import shutil

from stage_soccersum_evaluation import DEST as SOURCE
from stage_soccersum_evaluation import OUT, ROOT

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

DEST = ROOT / "data/annotations/soccersum-missing-ball-review-3-v1"
CHOICES = {
    546: {
        "visibility": "visible_clear",
        "bbox": [415.0, 369.5, 11.0, 10.0],
        "reason": "Assistant inspected the full source image and magnified candidate: isolated small football ahead of the chasing players. Publisher omitted the ball. Confirm exact box and active-ball identity.",
    },
    558: {
        "visibility": "visible_blurred",
        "bbox": [1038.5, 387.0, 17.0, 13.0],
        "reason": "Assistant inspected the full source image and magnifier: apparent airborne ball beside the goal/keeper, with horizontal blur. Confirm identity and full blurred extent; do not accept if it is background signage.",
    },
    705: {
        "visibility": "visible_clear",
        "bbox": [402.5, 341.5, 13.0, 12.0],
        "reason": "Assistant manually located the visible football beside the yellow player’s foot. Full source inspection and pixel crop confirm the publisher-negative label is missing a visible ball.",
    },
}


def main():
    original = SOURCE / "coco/valid/_annotations.coco.json"
    coco = json.loads(original.read_text())
    selected = [im for im in coco["images"] if im["id"] in CHOICES]
    images_dir = DEST / "images"
    images_dir.mkdir(parents=True, exist_ok=False)
    images = []
    annotations = []
    drafts = {}
    digest = hashlib.sha256()
    for im in selected:
        source = SOURCE / "coco/valid" / im["file_name"]
        actual = sha256_file(source)
        if actual != im["image_sha256"]:
            raise ValueError("Source image changed")
        shutil.copy2(source, images_dir / im["file_name"])
        digest.update(f"{im['id']}:{actual}".encode())
        images.append(
            dict(
                im,
                ball_visibility="unreviewed",
                published_ball_absent=True,
                training_admitted=False,
            )
        )
        choice = CHOICES[im["id"]]
        box = choice["bbox"]
        aid = len(annotations) + 1
        annotations.append(
            {
                "id": aid,
                "image_id": im["id"],
                "category_id": 1,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
                "proposal_status": "assistant_visual_unapproved",
            }
        )
        drafts[str(im["id"])] = dict(
            choice, source_annotation_id=aid, source="assistant_manual_visual_audit"
        )
    annotation = DEST / "annotations.coco.json"
    _write_json_atomic(
        annotation,
        {
            "info": {
                "description": "Three omitted-ball correction proposals; evaluation-only",
                "annotation_task": "ball",
                "annotation_status": "unreviewed",
                "source_dataset": "SoccerSum",
                "source_sha256": digest.hexdigest(),
                "source_collection_not_video": True,
                "is_single_match": False,
                "source_annotations_sha256": sha256_file(original),
                "intended_split": "external_evaluation_only",
                "training_admitted": False,
                "noncommercial_research_only": True,
                "note": "Same-source neighbors are NOT necessarily chronological. No fps inferred. All corrections need explicit human review; original source labels are untouched.",
            },
            "images": images,
            "annotations": annotations,
            "categories": [{"id": 1, "name": "ball"}],
            "licenses": [],
        },
    )
    _write_json_atomic(
        DEST / "review-drafts.json",
        {
            "schema_version": "1.0",
            "annotation_task": "ball",
            "source_annotations_sha256": sha256_file(annotation),
            "author": "assistant_manual_visual_audit",
            "human_approved": False,
            "method": "Full-frame visual inspection plus magnified raw pixels, not blind publisher-negative acceptance. Three proposals only; remaining 32 cases unresolved.",
            "drafts": drafts,
        },
    )
    validate_coco_file(annotation, task="ball", require_reviewed=False)
    store = BallAnnotationReviewStore(DEST)
    print(json.dumps(store.session_payload()["progress"], indent=2))
    _write_json_atomic(
        OUT / "negative-context-v1/dispositions.json",
        {
            "proposed_visible_image_ids": sorted(CHOICES),
            "remaining_unresolved": 32,
            "human_approved": False,
            "training_admitted": False,
            "review_batch": str(DEST),
            "ordering_warning": "Scoreboard clocks demonstrate some same-source stills jump seconds/minutes or go backwards. Do not treat consecutive image indices as video adjacency or infer hidden/out-of-picture from them.",
        },
    )


if __name__ == "__main__":
    main()
