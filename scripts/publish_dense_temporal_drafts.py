"""Publish only visually inspected ball-flight candidates as approval drafts.

All other frames remain undecided. This does not create reviewed labels or add
anything to a training dataset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


# Ordered time strips were visually inspected at a five-frame cadence. The
# boxes between inspections are detector/tracker continuations, not individually
# hand-verified labels. All require user approval.
TEMPORAL_RUNS = [
    (37276, 37345),
    (37549, 37639),
    (38189, 38210),
    (38327, 38364),
    (42538, 42603),
    (43022, 43071),
    (43093, 43151),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    args = parser.parse_args()
    batch = args.batch.expanduser().resolve()
    annotation_path = batch / "annotations.coco.json"
    draft_path = batch / "review-drafts.json"
    if draft_path.exists() or (batch / "review-state.json").exists():
        raise ValueError("Refusing to change an existing draft or review session")
    data = json.loads(annotation_path.read_text())
    if data["info"].get("annotation_status") != "unreviewed":
        raise ValueError("Batch is not unreviewed")
    images = {int(image["id"]): image for image in data["images"]}
    annotations = {int(item["id"]): item for item in data["annotations"]}
    by_image = {}
    for annotation in data["annotations"]:
        by_image.setdefault(int(annotation["image_id"]), []).append(annotation)

    drafts = {}
    seed = json.loads(args.seed.read_text())
    if seed.get("annotation_status") != "assistant_provisional_user_approval_required":
        raise ValueError("Seed track has unexpected status")
    for row in seed["rows"]:
        if row["bbox"] is None:
            continue
        image_id = int(row["image_id"])
        matching = [
            item for item in by_image.get(image_id, [])
            if item["bbox"] == row["bbox"]
        ]
        if len(matching) != 1:
            raise ValueError(f"Seeded box has no unique source proposal: {image_id}")
        annotation = matching[0]
        drafts[str(image_id)] = {
            "visibility": "visible_blurred",
            "bbox": annotation["bbox"],
            "source_annotation_id": annotation["id"],
            "reason": "Provisional moving-ball flight from visually checked temporal anchors; inspect this exact frame before saving.",
        }

    trace = json.loads(args.trace.read_text())
    if trace.get("review_annotations_sha256") != sha256_file(annotation_path):
        raise ValueError("Motion trace does not match current source proposals")
    for row in trace["rows"]:
        frame_index = int(row["source_frame_index"])
        if not any(start <= frame_index <= end for start, end in TEMPORAL_RUNS):
            continue
        image_id = int(row["image_id"])
        if image_id not in images or str(image_id) in drafts:
            continue
        annotation_id = row["candidate_annotation_id"]
        if annotation_id is None:
            continue
        annotation = annotations[int(annotation_id)]
        if annotation["image_id"] != image_id:
            raise ValueError("Motion trace proposal refers to a different image")
        drafts[str(image_id)] = {
            "visibility": "visible_blurred",
            "bbox": annotation["bbox"],
            "source_annotation_id": annotation["id"],
            "reason": "Provisional moving-ball candidate from a visually inspected five-frame-cadence run; verify this frame and box before saving.",
        }

    _write_json_atomic(
        draft_path,
        {
            "schema_version": "1.0",
            "annotation_task": "ball",
            "source_annotations_sha256": sha256_file(annotation_path),
            "author": "assistant_temporal_provisional_not_human_approved",
            "human_approved": False,
            "method": "Visually inspected temporal flight segments plus detector/tracker proposals; unselected frames undecided",
            "drafts": drafts,
        },
    )
    _write_json_atomic(
        batch / "uncertain-frames.json",
        {
            "annotation_status": "undecided_user_review_required",
            "image_ids": [
                image_id for image_id in images if str(image_id) not in drafts
            ],
            "training_admitted": False,
        },
    )
    store = BallAnnotationReviewStore(batch)
    if store.progress()["reviewed"] != 0:
        raise ValueError("Publishing drafts unexpectedly created reviewed labels")
    print(
        json.dumps(
            {
                "frames": len(images),
                "provisional_drafts": len(drafts),
                "uncertain": len(images) - len(drafts),
                "reviewed": 0,
                "training_admitted": False,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
