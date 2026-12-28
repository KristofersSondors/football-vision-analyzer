"""Freeze visually checked hard frames; leave uncertain mining frames out of training."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-hard-mining-22-v1"
# Visual audit of the original full-resolution frames, not model-score acceptance.
# A value of None denotes a reviewed no-visible-active-ball image.
CHOICES: dict[int, tuple[str, int | None]] = {
    2: ("visible_clear", 5),
    4: ("out_of_frame", None),
    5: ("visible_clear", 13),
    7: ("visible_partial", 19),
    9: ("visible_blurred", 24),
    10: ("visible_clear", 26),
    11: ("visible_clear", 28),
    12: ("visible_clear", 29),
    14: ("visible_clear", 36),
    15: ("out_of_frame", None),
    17: ("occluded", None),
    18: ("visible_clear", 45),
    19: ("out_of_frame", None),
    20: ("visible_clear", 51),
    22: ("visible_stationary", 57),
}


def main() -> None:
    target = BATCH / "annotations.reviewed.coco.json"
    if target.exists():
        raise FileExistsError("Visual audit export already exists; refusing overwrite")
    source = BATCH / "annotations.coco.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    by_image = {item["id"]: item for item in data["images"]}
    proposals = {item["id"]: item for item in data["annotations"]}
    if len(by_image) != 22 or len(CHOICES) != 15:
        raise ValueError("Mining inventory changed")
    images, annotations, audit = [], [], []
    for image_id, (visibility, proposal_id) in sorted(CHOICES.items()):
        image = copy.deepcopy(by_image[image_id])
        image.update(
            ball_visibility=visibility,
            review_status="reviewed",
            review_source="assistant_full_resolution_visual_audit_v1",
        )
        images.append(image)
        if proposal_id is not None:
            proposal = proposals[proposal_id]
            if proposal["image_id"] != image_id:
                raise ValueError(f"Proposal {proposal_id} belongs to another image")
            annotation = {
                key: copy.deepcopy(proposal[key])
                for key in ("id", "image_id", "category_id", "bbox", "area", "iscrowd")
            }
            annotations.append(annotation)
        audit.append(
            {
                "image_id": image_id,
                "frame": image["source_frame_index"],
                "visibility": visibility,
                "checked_proposal_id": proposal_id,
                "image_sha256": sha256_file(BATCH / "images" / image["file_name"]),
            }
        )
    reviewed = {
        "info": {
            **data["info"],
            "annotation_status": "reviewed",
            "review_tool": "assistant_full_resolution_visual_audit_v1",
            "source_annotations_sha256": sha256_file(source),
            "training_admitted": False,
            "review_limitation": "Assistant visually checked exact full-resolution frames; "
            "7 ambiguous frames were excluded, not labeled negative.",
        },
        "images": images,
        "annotations": annotations,
        "categories": data["categories"],
        "licenses": [],
    }
    _write_json_atomic(target, reviewed)
    counts = validate_coco_file(target, task="ball", require_reviewed=True)
    _write_json_atomic(
        BATCH / "visual-audit.json",
        {
            "source_annotations_sha256": sha256_file(source),
            "reviewed_annotations_sha256": sha256_file(target),
            "checked_images": audit,
            "excluded_ambiguous_image_ids": sorted(set(by_image) - set(CHOICES)),
            "counts": counts,
            "human_approved": False,
            "training_admitted": False,
        },
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
