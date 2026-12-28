"""Add visually screened opening-sequence defaults without approving labels.

This only augments absent machine drafts for images 1..25. Saved reviews are
preserved. Stop the local review server before running, then restart it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"
DRAFTS = BATCH / "review-drafts.json"
TEMPORAL = BATCH / "review-drafts-temporal-v2.json"
STATE = BATCH / "review-state.json"
EXPECTED_ADDITIONS = {1, 3, 4, 6, 7, 13, 14, 18, 19, 20}


def main() -> None:
    old = json.loads(DRAFTS.read_text(encoding="utf-8"))
    temporal = json.loads(TEMPORAL.read_text(encoding="utf-8"))
    state = json.loads(STATE.read_text(encoding="utf-8"))
    if old["source_annotations_sha256"] != sha256_file(BATCH / "annotations.coco.json"):
        raise ValueError("Draft/source mismatch")
    if temporal["source_annotations_sha256"] != old["source_annotations_sha256"]:
        raise ValueError("Temporal/source mismatch")
    if state["machine_drafts_sha256"] != sha256_file(DRAFTS):
        raise ValueError("Review state has different machine drafts")
    missing = {image_id for image_id in range(1, 26) if str(image_id) not in old["drafts"]}
    if missing != EXPECTED_ADDITIONS:
        raise ValueError(f"Opening choices changed: {sorted(missing)}")
    for image_id in sorted(missing):
        choice = dict(temporal["drafts"][str(image_id)])
        if image_id == 20:
            # The detector missed the ball at the touchline player's foot in
            # source frame 114. The 108/114/120 source-frame crop was checked.
            choice = {
                "visibility": "visible_clear",
                "bbox": [1099.5, 330.5, 10.5, 11.0],
                "source_annotation_id": None,
                "confidence": 0.50,
            }
        elif choice["bbox"] is None:
            raise ValueError(f"Opening frame {image_id} has no ball box")
        choice["confidence"] = min(float(choice["confidence"]), 0.59)
        choice["reason"] = (
            "Assistant-screened opening sequence; provisional ball box. "
            "Check the active ball and exact box before saving."
        )
        old["drafts"][str(image_id)] = choice
    old["author"] = "detector_with_assistant_screened_opening_10"
    old["method"] += " Ten opening frames were added after assistant crop/sequence screening; all choices still need user verification."
    shutil.copy2(DRAFTS, DRAFTS.with_suffix(".json.before-opening-screen.bak"))
    shutil.copy2(STATE, STATE.with_suffix(".json.before-opening-screen.bak"))
    _write_json_atomic(DRAFTS, old)
    state["machine_drafts_sha256"] = sha256_file(DRAFTS)
    _write_json_atomic(STATE, state)
    store = BallAnnotationReviewStore(BATCH)
    session = store.session_payload()
    if session["progress"]["reviewed"] < 1 or session["machine_drafts"]["available"] != 115:
        raise RuntimeError("Opening-draft migration verification failed")
    print(json.dumps({"added": sorted(missing), "choices_available": 115,
                      "reviewed": session["progress"]["reviewed"]}))


if __name__ == "__main__":
    main()
