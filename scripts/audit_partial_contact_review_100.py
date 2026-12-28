"""Safety gate for the contact-review batch before any training admission."""

from __future__ import annotations

import collections
import datetime as dt
import json
import math
from pathlib import Path

from football_vision.training.dataset import validate_coco_file
from football_vision.training.integrity import _verify_review_export, sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/partial-ball-review-100-20260929-v2"
MANIFEST = ROOT / "outputs/partial-ball-review-100-20260929-v2/manifest.json"
REPORT = ROOT / "outputs/partial-ball-review-100-20260929-v2/quality-gate.json"


def main() -> None:
    labels = BATCH / "annotations.reviewed.coco.json"
    _verify_review_export(labels)
    counts = validate_coco_file(labels, task="ball", require_reviewed=True)
    data = json.loads(labels.read_text(encoding="utf-8"))
    state = json.loads((BATCH / "review-state.json").read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {int(row["image_id"]): row for row in manifest}
    ann = {int(row["image_id"]): row for row in data["annotations"]}
    review_sources = dict(collections.Counter(row.get("review_source") for row in state["reviews"].values()))
    changed = [int(key) for key, row in state["reviews"].items()
               if row.get("review_source") != "accepted_machine_draft"]
    created = dt.datetime.fromisoformat(state["created_at"])
    updated = dt.datetime.fromisoformat(state["updated_at"])
    elapsed = (updated-created).total_seconds()
    jumps = []
    for image_id in range(2, counts["images"]+1):
        a, b = by_id[image_id-1], by_id[image_id]
        if a["source_seed_number"] != b["source_seed_number"]:
            continue
        left, right = ann[image_id-1]["bbox"], ann[image_id]["bbox"]
        dist = math.hypot((right[0]+right[2]/2)-(left[0]+left[2]/2),
                          (right[1]+right[3]/2)-(left[1]+left[3]/2))
        if dist > max(30, 2*max(left[2], left[3])):
            jumps.append(dict(from_image_id=image_id-1, to_image_id=image_id,
                              pixels=round(dist, 1)))
    weak_matches = [dict(image_id=row["image_id"], seed=row["source_seed_number"],
                         score=round(row["template_score"], 3))
                    for row in manifest if row["offset"] != 0 and row["template_score"] < .75]
    frame_85 = ann[85]["bbox"]
    prior_frame_85_box = [1311.0, 450.0, 19.0, 21.0]
    corrected_critical_frames = all(
        state["reviews"][str(image_id)].get("review_source") == "corrected_machine_draft"
        for image_id in (60, 61, 85)
    )
    critical_issue_remaining = frame_85 == prior_frame_85_box or bool(jumps) or not corrected_critical_frames
    report = dict(
        status="hold_for_targeted_visual_correction" if critical_issue_remaining else "experimental_train_candidate_with_weak_label_warnings",
        training_admitted=False,
        reviewed_labels_sha256=sha256_file(labels),
        images=counts["images"], annotations=counts["annotations"],
        visibility_counts=dict(collections.Counter(row["ball_visibility"] for row in data["images"])),
        source_moments=len(set(row["source_seed_number"] for row in manifest)),
        review_sources=review_sources,
        manually_changed_frames=changed,
        review_elapsed_seconds=round(elapsed, 1),
        weak_template_matches=weak_matches,
        large_temporal_box_jumps=jumps,
        visually_confirmed_example_issue={
            "image_id": 85,
            "issue": "Original saved box was above the ball; now corrected in the reviewed export.",
            "source_frame_index": 322067,
            "resolved": frame_85 != prior_frame_85_box,
        },
        assistant_corrected_critical_frames=[60, 61, 85] if corrected_critical_frames else [],
        rationale=(
            "Critical observed box-placement errors have been corrected, but most of the 100 labels still match propagated drafts. Remaining low-score matches and partial-vs-clear ambiguity make this suitable only for a reversible train-only candidate experiment, not automatic model promotion."
            if not critical_issue_remaining else
            "Critical box-placement errors remain. Do not train on this batch."
        ),
        next_step=(
            "Stage a frozen train-only candidate, retain Chelsea validation and locked Watford test, compare against the incumbent, and reject on regression."
            if not critical_issue_remaining else
            "Correct suspect ball boxes and visibility decisions, finalize, and rerun this audit."
        ),
    )
    _write_json_atomic(REPORT, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
