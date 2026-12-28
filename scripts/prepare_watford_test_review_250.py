"""Copy the untouched Watford test frames into a new, unreviewed review desk."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/ball-v1-test-watford"
DEST = ROOT / "data/annotations/watford-test-review-250-20260929-v1"


def main() -> None:
    if DEST.exists():
        raise FileExistsError("Test review already exists; do not overwrite it")
    original = SOURCE / "annotations.coco.json"
    data = json.loads(original.read_text(encoding="utf-8"))
    if data["info"].get("annotation_status") != "unreviewed" or len(data["images"]) != 250:
        raise ValueError("Unexpected source test batch")
    DEST.mkdir()
    (DEST / "images").mkdir()
    for image in data["images"]:
        source = SOURCE / "images" / image["file_name"]
        if not source.is_file():
            raise FileNotFoundError(source)
        shutil.copyfile(source, DEST / "images" / image["file_name"])
    data["info"] = {
        **data["info"],
        "description": "Independent Watford ball review; test-only, never training",
        "source_unreviewed_batch": str(SOURCE.relative_to(ROOT)),
        "source_unreviewed_annotations_sha256": sha256_file(original),
        "intended_split": "test",
        "training_admitted": False,
        "prelabel_model": "none_yet",
    }
    data["annotations"] = []
    _write_json_atomic(DEST / "annotations.coco.json", data)
    _write_json_atomic(DEST / "review-preparation.json", {
        "status": "unreviewed_test_frames_ready_for_model_proposals",
        "images": 250,
        "original_annotations_sha256": sha256_file(original),
        "training_admitted": False,
        "warning": "Old proposals are not ground truth. New suggestions require human verification before one-time test scoring.",
    })
    print(DEST)


if __name__ == "__main__":
    main()
