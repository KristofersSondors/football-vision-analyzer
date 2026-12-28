"""Identify the removed transfer errors without miscalling them boot errors."""

from collections import defaultdict
from pathlib import Path

import cv2

from football_vision.common.schemas import BoundingBox
from football_vision.detection.confirmed_recovery import box_iou
from football_vision.evaluation.ball import _one_to_one_matches
from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _review_matches_machine_draft, _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT / "outputs/experiments/downloaded-contact-69-transfer47-20261027-v1"
DATA = ROOT / "data/diagnostics/soccertrack-118575-contact-transfer-47-20261027-v1/valid"
REVIEW = ROOT / "data/annotations/downloaded-contact-pending-13-20261027-v1"
TRIAL = ROOT / "outputs/training-experiments/downloaded-contact-69-20261027-v1"


def box(values):
    x, y, w, h = values
    return BoundingBox(x, y, x + w, y + h)


def main():
    coco = read_json(DATA / "_annotations.coco.json")
    images = {im["id"]: im for im in coco["images"]}
    truth = defaultdict(list)
    for a in coco["annotations"]:
        truth[a["image_id"]].append(a["bbox"])
    predictions = {name: read_json(TRANSFER / name / "predictions.coco.json") for name in ("initial", "candidate")}
    by_image = defaultdict(list)
    for p in predictions["initial"]:
        if p["score"] >= .5:
            by_image[p["image_id"]].append(p)
    failures = []
    for iid, rows in by_image.items():
        matches = _one_to_one_matches([box(b) for b in truth[iid]], [(box(p["bbox"]), p["score"]) for p in rows], iou_threshold=.5)
        matched = {j for _, j in matches}
        for j, p in enumerate(rows):
            if j in matched:
                continue
            pixels = cv2.imread(str(DATA / images[iid]["file_name"]))
            for b in truth[iid]:
                x, y, w, h = b
                cv2.rectangle(pixels, (round(x), round(y)), (round(x + w), round(y + h)), (0, 220, 0), 1)
            x, y, w, h = p["bbox"]
            cv2.rectangle(pixels, (round(x), round(y)), (round(x + w), round(y + h)), (255, 0, 255), 1)
            target = TRANSFER / f"initial-unmatched-{iid}.png"
            cv2.imwrite(str(target), cv2.resize(pixels, (640, 640), interpolation=cv2.INTER_NEAREST))
            failures.append({"image_id": iid, "file_name": images[iid]["file_name"], "initial_prediction": p,
                "ground_truth": truth[iid], "best_initial_iou": max((box_iou(p["bbox"], b) for b in truth[iid]), default=0),
                "candidate_predictions_at_0_5": [q for q in predictions["candidate"] if q["image_id"] == iid and q["score"] >= .5],
                "visual": str(target)})
    _write_json_atomic(TRANSFER / "error-audit.json", {"removed_initial_unmatched_cases": failures,
        "limits": "Existing assistant-labelled native views. Unmatched at IoU.5 need not mean a non-ball object; inspect geometry before claiming boot/paint suppression."})
    state = read_json(REVIEW / "review-state.json")
    drafts = read_json(REVIEW / "review-drafts.json")["drafts"]
    unchanged = sum(_review_matches_machine_draft(r, drafts[iid]) for iid, r in state["reviews"].items())
    _write_json_atomic(TRIAL / "saved-review-13-audit.json", {"saved_reviews": len(state["reviews"]),
        "accepted_unchanged_drafts": unchanged, "adjusted_decisions_or_boxes": len(state["reviews"]) - unchanged,
        "review_state_sha256": sha256_file(REVIEW / "review-state.json"),
        "exported_labels_sha256": sha256_file(REVIEW / "annotations.reviewed.coco.json"),
        "included_in_completed_training_run": False,
        "limits": "Saved review-desk confirmations, not independent manually redrawn ground truth. The active69-frame dataset was not changed."})
    print("unmatched transfer cases", [(r["image_id"], r["best_initial_iou"]) for r in failures], flush=True)
    print("saved reviews", len(state["reviews"]), "unchanged drafts", unchanged, flush=True)


if __name__ == "__main__":
    main()
