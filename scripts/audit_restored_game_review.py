"""Verify all100 staged review images against original video pixels and draft geometry."""

import xml.etree.ElementTree as ET
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import cv2
import numpy as np
from discover_restored_full_games import OUT as DISCOVERY
from refine_restored_review_geometry import OUT as REVIEW
from stage_restored_game_review import ROOT

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import BallAnnotationReviewStore, _write_json_atomic

OUT = ROOT / "outputs/discovery/restored-full-games-review-audit-20261027-v1.json"


def main():
    if OUT.exists():
        raise FileExistsError("Do not overwrite the first audit")
    data = read_json(REVIEW / "annotations.coco.json")
    drafts_file = REVIEW / "review-drafts.json"
    drafts_data = read_json(drafts_file)
    drafts = drafts_data["drafts"]
    if drafts_data["source_annotations_sha256"] != sha256_file(REVIEW / "annotations.coco.json"):
        raise ValueError("Drafts do not bind to the current annotation source")
    if len(data["images"]) != 100 or len(drafts) != 100 or data["annotations"]:
        raise ValueError("Unexpected batch contents")
    evidence = read_json(REVIEW / "selection-evidence.json")
    hashes = {r["review_id"]: r["image_sha256"] for r in evidence["selections"]}
    counts = Counter(d["visibility"] for d in drafts.values())
    if counts != {"visible_partial": 47, "visible_clear": 35, "visible_blurred": 5,
                  "visible_stationary": 3, "out_of_frame": 10}:
        raise ValueError("Unexpected draft decisions")
    plan = read_json(DISCOVERY / "frozen-plan.json")
    protected = plan["protected_inputs"]
    for path, expected in protected.items():
        if sha256_file(Path(path)) != expected:
            raise ValueError(f"Changed protected source: {path}")
    verified, sources = [], {}
    try:
        for image in sorted(data["images"], key=lambda im: (im["source_sha256"], im["source_frame_index"])):
            path = Path(image["source_video"])
            cap = sources.setdefault(str(path), cv2.VideoCapture(str(path)))
            frame = image["source_frame_index"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, pixels = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - (frame + 1)) > .5:
                raise ValueError("Source frame does not decode at requested index")
            left, top, width, height = image["source_crop_xywh"]
            crop = pixels[top:top + height, left:left + width]
            image_path = REVIEW / "images" / image["file_name"]
            actual = cv2.imread(str(image_path))
            if not np.array_equal(actual, crop) or sha256_file(image_path) != hashes[image["id"]]:
                raise ValueError("Saved pixels are not the exact stated native video crop")
            draft = drafts[str(image["id"])]
            box = draft.get("bbox")
            if image.get("detector_background_crop"):
                if box is not None or draft["visibility"] != "out_of_frame":
                    raise ValueError("Invalid crop-only negative")
            else:
                if not box or draft["visibility"] == "visible_unspecified":
                    raise ValueError("A visible review frame lacks an explicit box or decision")
                x, y, w, h = box
                if not all(np.isfinite(box)) or not (0 <= x < x + w <= width and 0 <= y < y + h <= height):
                    raise ValueError("Draft box leaves image bounds")
            verified.append({"id": image["id"], "source_sha256": image["source_sha256"],
                "source_frame": frame, "crop_xywh": image["source_crop_xywh"],
                "image_sha256": sha256_file(image_path), "visibility": draft["visibility"]})
    finally:
        for cap in sources.values():
            cap.release()
    protected_train = ROOT / "data/processed/football-ball-downloaded-contact-69-20261027-v1/train/_annotations.coco.json"
    protected_valid = ROOT / "data/processed/football-ball-downloaded-contact-69-20261027-v1/valid/_annotations.coco.json"
    if sha256_file(protected_train) != "3f1a271c2ab4f24703bcc35472e006eee342144913d94fbdaf0122c4136c8267":
        raise ValueError("Previous immutable training data changed")
    if sha256_file(protected_valid) != "55146daa7f2ab71431a83b2523d0f51976f4fb43ac3c313981662584ac266260":
        raise ValueError("Previous validation data changed")
    tests = ET.parse(ROOT / "outputs/restored-full-games-tests-20261027.xml").getroot().find("testsuite")
    if tests is None or tests.attrib["tests"] != "701" or tests.attrib["failures"] != "0" or tests.attrib["errors"] != "0":
        raise ValueError("Tests did not pass")
    if read_json(ROOT / "outputs/restored-full-games-lint-20261027.json"):
        raise ValueError("Lint failures remain")
    # This source-read audit does not approve or save any human review.
    progress = BallAnnotationReviewStore(REVIEW).session_payload()["progress"]
    evidence["geometry_check_pending"] = False
    evidence["assistant_geometry_reviewed"] = True
    evidence["all_100_native_crops_verified"] = True
    _write_json_atomic(REVIEW / "selection-evidence.json", evidence)
    record = {"created_at": datetime.now(UTC).isoformat(), "status": "ready_for_human_review",
        "review_batch": str(REVIEW), "review_url": "http://127.0.0.1:8836/?ai-drafts=1",
        "discovery_frames_visually_triaged": 180, "temporal_frames_inspected": 140,
        "review_images": 100, "positive_contact_event_groups": evidence["positive_event_groups"],
        "distinct_source_frames": len({(r["source_sha256"], r["source_frame"]) for r in verified}),
        "draft_decisions": dict(counts), "human_review_progress_at_audit": progress,
        "training_admitted": False, "new_training_started": False,
        "production_default_changed": False, "final_test_opened": False,
        "native_pixels_verified": verified, "protected_inputs": protected,
        "base_annotations_sha256": sha256_file(REVIEW / "annotations.coco.json"),
        "drafts_sha256": sha256_file(drafts_file), "tests_passed": 701,
        "source_code_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in
            [ROOT / f"scripts/{name}.py" for name in ("discover_restored_full_games",
                "mine_restored_contact_sequences", "stage_restored_game_review",
                "refine_restored_review_geometry", "audit_restored_game_review")]},
        "limits": "Visual assistant drafts, not approved truth. Correlated views of18 events are not90 independent plays. Ten absence decisions describe tight crops, not full-frame active-ball disappearance. Review first, then build a new dataset version. Prior datasets, human labels and held-out splits are not edited."}
    _write_json_atomic(OUT, record)
    print({k: record[k] for k in ("status", "review_images", "distinct_source_frames", "draft_decisions", "tests_passed")}, flush=True)


if __name__ == "__main__":
    main()
