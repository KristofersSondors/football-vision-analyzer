"""Verify exported69-frame pixels, exact box transforms and split boundaries."""

from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from mine_downloaded_partial_neighbors import OUT as DISC
from prepare_downloaded_contact_training import DATA, OUT, PENDING, TRIAL
from stage_downloaded_partial_selections import OUT as REVIEW

from football_vision.training.dashboard import read_json
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]


def main():
    discovered = {r["id"]: r for r in read_json(DISC / "discovery.json")["records"]}
    approved = read_json(OUT / "assistant-geometry-qc.json")["adjudications"]
    assert len(approved) == 69 and not ({r["discovery_id"] for r in approved} & PENDING)
    for name in ("france", "night", "amateur"):
        folder = OUT / name
        coco = read_json(folder / "annotations.reviewed.coco.json")
        annotations = {a["image_id"]: a for a in coco["annotations"]}
        for im in coco["images"]:
            row = discovered[im["discovery_id"]]
            assert im["human_reviewed"] is False and im["review_source"] == "assistant_visual_review"
            original = cv2.imread(str(DISC / "images" / row["file_name"]))
            pixels = cv2.imread(str(folder / "images" / im["file_name"]))
            left = im["source_crop_xywh"][0] - row["crop_xywh"][0]
            top = im["source_crop_xywh"][1] - row["crop_xywh"][1]
            assert np.array_equal(pixels, original[top:top + im["height"], left:left + im["width"]])
            box = annotations[im["id"]]["bbox"]
            proposal = row["proposals"][0]["bbox"]
            wanted = [proposal[0] - left, proposal[1] - top, *proposal[2:]]
            assert all(abs(a - b) <= .001 for a, b in zip(box, wanted, strict=True))
            assert sha256_file(folder / "images" / im["file_name"]) == sha256_file(REVIEW / "images" / im["file_name"])
    old_registry = read_json(ROOT / "data/annotations/balanced-hard-100-approved-v1/crop-training-splits.json")
    new_registry = read_json(OUT / "training-splits.json")
    assert all(old_registry["splits"][s] == new_registry["splits"][s] for s in ("valid", "test"))
    assert sha256_file(DATA / "valid/_annotations.coco.json") == "55146daa7f2ab71431a83b2523d0f51976f4fb43ac3c313981662584ac266260"
    data = read_json(DATA / "train/_annotations.coco.json")
    assert not any(b.get("source_match_id") == "soccertrack-v2-118575" for b in data["info"]["source_batches"])
    counts = Counter(r["visibility"] for r in approved)
    assert counts == {"visible_partial": 32, "visible_clear": 33, "visible_blurred": 4}
    result = {"status": "verified", "native_frames": 69, "visibility": dict(counts),
        "lossless_exported_pixels_match_discovery_crops": True, "bbox_coordinate_transforms_verified": True,
        "uncertain_discovery_ids_excluded": sorted(PENDING), "human_reviewed": False,
        "valid_test_metadata_unchanged": True, "final_test_images_opened": False,
        "other_match_118575_not_in_this_training_dataset": True,
        "new_labels_annotations_sha256": {name: sha256_file(OUT / name / "annotations.reviewed.coco.json") for name in ("france", "night", "amateur")},
        "training_annotations_sha256": sha256_file(DATA / "train/_annotations.coco.json"),
        "lineage_caution": "Amateur source-frame numbers are native to the60-second downloaded clip. Its parent full-match SHA is known, but no verified full-match frame offset is asserted. Do not treat the copied parent frame field as a measured full-match position or count these as new independent events.",
        "limits": "Geometry transform/pixel checks establish export integrity, not objective label accuracy. All new labels remain explicitly assistant-reviewed, and neighboring frames are correlated."}
    _write_json_atomic(TRIAL / "data-integrity-audit.json", result)
    print({k: result[k] for k in ("status", "native_frames", "visibility")}, flush=True)


if __name__ == "__main__":
    main()
