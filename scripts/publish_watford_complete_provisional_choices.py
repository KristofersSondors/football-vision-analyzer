"""Fill every Watford review slot with an explicitly unverified starting guess.

No saved review is changed, and no guess is admitted to evaluation/training.
Stop the local review server before running this migration.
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


def main() -> None:
    old = json.loads(DRAFTS.read_text(encoding="utf-8"))
    temporal = json.loads(TEMPORAL.read_text(encoding="utf-8"))
    state = json.loads(STATE.read_text(encoding="utf-8"))
    source_hash = sha256_file(BATCH / "annotations.coco.json")
    if old["source_annotations_sha256"] != source_hash or temporal["source_annotations_sha256"] != source_hash:
        raise ValueError("Drafts do not match the same source batch")
    if state["machine_drafts_sha256"] != sha256_file(DRAFTS):
        raise ValueError("Review state refers to different drafts")
    if len(temporal["drafts"]) != 250 or len(old["drafts"]) != 115:
        raise ValueError("Unexpected draft coverage; do not overwrite progress")

    added = 0
    for image_id in range(1, 251):
        key = str(image_id)
        if key in old["drafts"]:
            continue
        choice = dict(temporal["drafts"][key])
        choice["confidence"] = min(float(choice.get("confidence", 0.3)), 0.59)
        choice["reason"] = (
            "unverified_model_suggestion: temporal detector guess; no reliable "
            "active-ball identity guarantee. Visible boxes may be a boot, line, "
            "fixture, or spare ball; absent-ball states may hide a real ball. "
            "Check the full frame before saving."
        )
        old["drafts"][key] = choice
        added += 1
    if added != 135 or len(old["drafts"]) != 250:
        raise ValueError("All-frame coverage was not achieved")
    old["author"] = "detector_temporal_guesses_plus_assistant_screened_opening"
    old["human_approved"] = False
    old["method"] += (
        " Remaining blank slots filled by an unreviewed temporal model. "
        "These are UI starting choices only, not labels or ground truth."
    )
    shutil.copy2(DRAFTS, DRAFTS.with_suffix(".json.before-complete-prefill.bak"))
    shutil.copy2(STATE, STATE.with_suffix(".json.before-complete-prefill.bak"))
    _write_json_atomic(DRAFTS, old)
    state["machine_drafts_sha256"] = sha256_file(DRAFTS)
    _write_json_atomic(STATE, state)
    store = BallAnnotationReviewStore(BATCH)
    session = store.session_payload()
    if session["machine_drafts"]["available"] != 250 or session["progress"]["reviewed"] < 1:
        raise RuntimeError("Draft migration validation failed")
    print(json.dumps({"added": added, "prefilled": 250,
                      "saved_reviews": session["progress"]["reviewed"]}))


if __name__ == "__main__":
    main()
