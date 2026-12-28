"""Keep13 uncertain boxes human-reviewable and build a separate transfer probe."""

import copy
import shutil
from collections import defaultdict
from pathlib import Path

from prepare_downloaded_contact_training import PENDING
from stage_downloaded_partial_selections import OUT as ORIGINAL

from football_vision.training.dashboard import read_json
from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data/annotations/downloaded-contact-pending-13-20261027-v1"
TRANSFER = ROOT / "data/diagnostics/soccertrack-118575-contact-transfer-47-20261027-v1"


def main():
    if REVIEW.exists() or TRANSFER.exists():
        raise FileExistsError("Do not overwrite a review or diagnostic")
    data = read_json(ORIGINAL / "annotations.coco.json")
    original_drafts = read_json(ORIGINAL / "review-drafts.json")["drafts"]
    (REVIEW / "images").mkdir(parents=True)
    images, drafts = [], {}
    for im in data["images"]:
        if im["discovery_id"] not in PENDING:
            continue
        image = dict(im, id=len(images) + 1)
        shutil.copy2(ORIGINAL / "images" / im["file_name"], REVIEW / "images" / im["file_name"])
        images.append(image)
        draft = copy.deepcopy(original_drafts[str(im["id"])])
        draft["reason"] = "Needs exact ball-box check: overlapping boot/body or goalkeeper glove may be included. Ball visibility is preselected; adjust the rectangle if needed. This uncertain frame is NOT in the current training run."
        drafts[str(image["id"])] = draft
    assert len(images) == 13
    base = REVIEW / "annotations.coco.json"
    _write_json_atomic(base, {"info": {"annotation_task": "ball", "annotation_status": "unreviewed",
        "source_layout": "per_image", "intended_split": "train", "training_admitted": False,
        "description": "Only13 uncertain ball boxes excluded from the current69-frame addition."},
        "images": images, "annotations": [], "categories": [{"id": 1, "name": "ball"}]})
    _write_json_atomic(REVIEW / "review-drafts.json", {"schema_version": "1.0", "annotation_task": "ball",
        "source_annotations_sha256": sha256_file(base), "author": "assistant_uncertain_boxes_for_human_correction",
        "human_approved": False, "method": "Explicit visual triage; boxes require human precision check, not training truth.", "drafts": drafts})
    assert BallAnnotationReviewStore(REVIEW).session_payload()["progress"]["total"] == 13
    # A transfer diagnostic on another downloaded match, not a final test. That
    # match was used by a discarded prior experiment, so it is not engineering-
    # unseen. It is absent from the current candidate's admitted training data.
    source = ROOT / "data/annotations/soccertrack-118575-assistant-native-v1"
    positives, negatives = defaultdict(list), []
    for half in (1, 2):
        folder = source / f"half-{half}"
        coco = read_json(folder / "annotations.reviewed.coco.json")
        annotations = {a["image_id"]: a for a in coco["annotations"]}
        for im in coco["images"]:
            row = (folder, im, annotations.get(im["id"]))
            if row[2]:
                positives[(im["source_sha256"], im["source_frame_index"])].append(row)
            else:
                negatives.append(row)
    chosen = [min(group, key=lambda r: (abs(r[1]["width"] - 320), r[1]["file_name"])) for group in positives.values()] + negatives
    assert len(positives) == 44 and len(negatives) == 3 and len(chosen) == 47
    target = TRANSFER / "valid"
    target.mkdir(parents=True)
    images, annotations, provenance = [], [], []
    for folder, im, a in chosen:
        filename = f"{folder.name}-{im['file_name']}"
        shutil.copy2(folder / "images" / im["file_name"], target / filename)
        image = dict(im, id=len(images) + 1, file_name=filename, diagnostic_only=True, training_admitted=False)
        images.append(image)
        if a:
            annotations.append(dict(a, id=len(annotations) + 1, image_id=image["id"]))
        provenance.append({"source": str(folder / "images" / im["file_name"]), "sha256": sha256_file(target / filename),
            "source_frame": im["source_frame_index"], "source_sha256": im["source_sha256"]})
    labels = target / "_annotations.coco.json"
    _write_json_atomic(labels, {"info": {"annotation_task": "ball", "annotation_status": "reviewed",
        "reviewer_type": "assistant", "human_reviewed": False, "diagnostic_only": True,
        "description": "One existing checked native view per44 positive source frames plus3 crop-only boot negatives. Another downloaded match excluded from this new training run.",
        "limitations": "Previously used in a discarded training experiment and visually curated by the assistant, not genuinely unseen final-test truth. Native-crop diagnostic, not full-match tracking accuracy. Temporal groups and source-match correlation remain."},
        "images": images, "annotations": annotations, "categories": [{"id": 1, "name": "ball"}]})
    validate_coco_file(labels, task="ball", require_reviewed=True)
    _write_json_atomic(TRANSFER / "provenance.json", {"images": provenance, "native_views": 47,
        "source_frames": len({(im["source_sha256"], im["source_frame"]) for im in provenance}),
        "positive_frames": 44, "crop_only_negatives": 3, "annotations_sha256": sha256_file(labels),
        "training_admitted": False, "human_reviewed": False, "final_test_opened": False,
        "new_candidate_training_contains_this_match": False})
    print("Pending review13; separate transfer47 native views from44 ball frames and3 negative crops", flush=True)


if __name__ == "__main__":
    main()
