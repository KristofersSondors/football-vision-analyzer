"""Prefill the 182 Metta/RFS review frames; never approve or train them.

The selections below are a visual screen of contact sheets, not ground truth.
They intentionally leave doubtful frames for the user to correct in the desk.
"""

from __future__ import annotations

import json
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-pending-review-182-v1"

# The leading proposal is a spare ball, wall fixture, boot, or graphic in these.
# Choose the second proposal only where the contact sheet gives a plausible
# match-ball location. Every such choice still needs human inspection.
SECOND = {
    1, 2, 18, 22, 24, 31, 36, 41, 42, 46, 58, 59, 62, 63, 65,
    68, 72, 77, 82, 92, 97, 101, 115, 117, 119, 128, 135, 137,
    139, 141, 143, 147, 148, 160, 165, 176,
}

# Cutaways and non-match shots; no credible active-ball box was visible in the
# contact sheet. This is a draft decision, not a verified absence annotation.
OUTSIDE = {
    5, 6, 10, 11, 13, 16, 17, 20, 23, 33, 34, 39, 106, 107,
    110, 111, 124, 125, 170, 180, 181, 182,
}

# Play is in view, but neither of the machine boxes was convincing. "occluded"
# is a review placeholder; the user should change it if the ball can be found.
HIDDEN = {
    7, 19, 25, 26, 28, 29, 30, 35, 49, 50, 55, 56, 64, 67,
    75, 83, 87, 88, 93, 96, 99, 100, 102, 103, 108, 112, 114,
    120, 126, 129, 130, 131, 142, 149, 150, 161, 162, 166,
    167, 168, 173, 174,
    # Selected-box magnification showed these were boots, shirts, people,
    # wall graphics, or spare balls rather than the active match ball.
    3, 8, 9, 12, 14, 15, 18, 24, 27, 31, 41, 42, 46, 52, 58, 59,
    62, 63, 65, 68, 77, 82, 92, 97, 101, 115, 118, 128, 132,
    135, 139, 143, 146, 147, 148, 160, 165, 171, 172, 176, 177,
}

# These boxes appear to contain only part of the ball or pass through netting.
PARTIAL = {40, 48, 80, 85, 86, 90, 127, 138}
BLURRED = {2, 4, 37, 38, 53, 54, 73, 74, 113, 116, 122, 123, 133, 134, 158, 159}
STATIONARY = {40, 61, 69, 70, 71, 81, 84, 91, 144}


def main() -> None:
    if (BATCH / "review-state.json").exists():
        raise RuntimeError("Reviews have already started; do not replace their drafts")
    source = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    images = source["images"]
    if len(images) != 182 or [image["id"] for image in images] != list(range(1, 183)):
        raise ValueError("Unexpected review batch; manual selection IDs need rechecking")
    proposals: dict[int, list[dict]] = {}
    for row in source["annotations"]:
        proposals.setdefault(row["image_id"], []).append(row)
    for rows in proposals.values():
        rows.sort(key=lambda row: row["score"], reverse=True)

    drafts = {}
    for image in images:
        image_id = image["id"]
        rows = proposals.get(image_id, [])
        reason = "assistant_contact_sheet_draft: verify active ball and visibility before saving"
        if image_id in OUTSIDE or image_id in HIDDEN:
            visibility = "out_of_frame" if image_id in OUTSIDE else "occluded"
            reason += "; no convincing active ball in screen; check for misses"
            draft = dict(visibility=visibility, bbox=None, source_annotation_id=None,
                         confidence=0.0, reason=reason)
        else:
            selection = 1 if image_id in SECOND else 0
            if len(rows) <= selection:
                raise ValueError(f"Image {image_id} has no proposal #{selection+1}")
            row = rows[selection]
            if image_id in PARTIAL:
                visibility = "visible_partial"
            elif image_id in BLURRED:
                visibility = "visible_blurred"
            elif image_id in STATIONARY:
                visibility = "visible_stationary"
            else:
                visibility = "visible_clear"
            if selection:
                reason += "; second proposal preferred over likely distractor"
            draft = dict(visibility=visibility, bbox=row["bbox"],
                         source_annotation_id=row["id"],
                         confidence=round(float(row["score"]), 6), reason=reason)
        drafts[str(image_id)] = draft
    payload = dict(
        schema_version="1.0", annotation_task="ball",
        source_annotations_sha256=sha256_file(BATCH / "annotations.coco.json"),
        author="assistant_contact_sheet_screen_unverified",
        human_approved=False,
        method="All 182 frames prefilled from source/contact sheets and proposals. "
               "This is not ground truth; user must inspect each frame before training.",
        drafts=drafts,
    )
    _write_json_atomic(BATCH / "review-drafts.json", payload)
    store = BallAnnotationReviewStore(BATCH)
    session = store.session_payload()
    assert session["machine_drafts"] == {"available": 182, "total": 182, "complete": True}
    assert session["progress"]["reviewed"] == 0
    counts = {}
    for draft in drafts.values():
        counts[draft["visibility"]] = counts.get(draft["visibility"], 0) + 1
    print(json.dumps({"drafts": len(drafts), "reviewed": 0, "decisions": counts}, indent=2))


if __name__ == "__main__":
    main()
