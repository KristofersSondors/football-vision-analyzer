"""Export assistant-visually-reviewed absent-ball crops, never detector pseudo-labels.

Decisions are specific to the verified 117092 source and inspection sheet. The
active ball is outside these crops, not necessarily outside the camera frame.
All new samples belong to training. No human approval is claimed.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2

from football_vision.training.dataset import BALL_CATEGORIES, validate_coco_file
from football_vision.training.integrity import sha256_file

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/external/soccertrack-v2/117092-mot/117092.mp4"
SOURCE_SHA = "a6e2d315b64a65bd659f3fd09c968bbc73563d122e6a9946c23175912d95ad44"
BATCH = ROOT / "data/annotations/soccertrack-117092-boot-negatives-v1"
PARENT_REGISTRY = ROOT / "data/annotations/ball-v3-corrections-france-r76/training-splits.json"
FRAMES = tuple(range(0, 221, 20))
# Tight crops are subsets of the inspected 384px crop; no extrapolated negatives.
TIGHT_X = (1500, 1500, 1500, 1500, 1500, 1500, 1500, 1500, 1500, 1500, 1530, 1620)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def run():
    if sha256_file(SOURCE) != SOURCE_SHA:
        raise ValueError("Source differs from visually reviewed footage")
    evidence = ROOT / "outputs/reports/boot-mining-negatives-context.jpg"
    if not evidence.is_file():
        raise ValueError("Visual review evidence is missing")
    registry = json.loads(PARENT_REGISTRY.read_text(encoding="utf-8"))
    for split, entry in registry["splits"].items():
        if split == "train":
            continue
        if any(SOURCE_SHA in (b.get("source_sha256"), b.get("parent_source_sha256"))
               for b in entry.get("batches", [entry])):
            raise ValueError("Source is assigned to an evaluation split")
    BATCH.mkdir(parents=True, exist_ok=False)
    (BATCH / "images").mkdir()
    capture = cv2.VideoCapture(str(SOURCE))
    images = []
    try:
        # Sequential decoding preserves exact zero-based source-frame identity.
        for index in range(max(FRAMES) + 1):
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"Decode failed at {index}")
            if index not in FRAMES:
                continue
            tight_x = TIGHT_X[FRAMES.index(index)]
            for crop in ((1500, 730, 384, 384), (tight_x, 730, 192, 192)):
                x, y, w, h = crop
                pixels = frame[y:y+h, x:x+w]
                if pixels.shape[:2] != (h, w):
                    raise ValueError("Invalid crop bounds")
                name = f"frame-{index:06d}-crop-{w}.png"
                if not cv2.imwrite(str(BATCH / "images" / name), pixels):
                    raise RuntimeError("Image export failed")
                images.append({
                    "id": len(images)+1, "file_name": name, "width": w, "height": h,
                    "source_frame_index": index, "source_timestamp_seconds": index/25,
                    "source_crop_xywh": list(crop), "review_status": "reviewed",
                    "ball_visibility": "out_of_frame", "visibility_reference": "crop",
                    "review_source": "assistant_visual_review", "human_approved": False,
                    "review_note": "Boots/player and reflective turf; no visible ball in crop."
                })
    finally:
        capture.release()
    info = {
        "annotation_task": "ball", "annotation_status": "reviewed",
        "annotation_kind": "reviewed_hard_negative_crops",
        "source_sha256": SOURCE_SHA, "parent_source_sha256": SOURCE_SHA,
        "source_match_id": "soccertrack-v2-117092",
        "review_source": "assistant_visual_review", "human_approved": False,
        "evidence_path": str(evidence.relative_to(ROOT)),
        "evidence_sha256": sha256_file(evidence),
        "limitations": "24 correlated crops from 12 source frames, not 24 independent scenes. Training-only; these negatives are not an evaluation benchmark.",
    }
    annotations = BATCH / "annotations.reviewed.coco.json"
    write_json(annotations, {"info": info, "images": images, "annotations": [],
                             "categories": list(BALL_CATEGORIES), "licenses": []})
    validate_coco_file(annotations, task="ball", allow_negative_only=True)
    registry["splits"]["train"]["batches"].append({
        "batch_dir": BATCH.relative_to(ROOT).as_posix(), "source_sha256": SOURCE_SHA,
        "parent_source_sha256": SOURCE_SHA, "source_match_id": info["source_match_id"],
        "images": len(images), "review_status": "reviewed", "negative_only": True,
        "review_source": "assistant_visual_review", "human_approved": False,
        "reviewed_annotations": 0, "reviewed_negatives": len(images),
    })
    write_json(BATCH / "training-splits.json", registry)
    write_json(BATCH / "export-provenance.json", {
        "source_sha256": SOURCE_SHA, "script_sha256": sha256_file(Path(__file__)),
        "parent_registry_sha256": sha256_file(PARENT_REGISTRY),
        "annotations_sha256": sha256_file(annotations), "images": len(images),
        "positive_images_added": 0, "human_approved": False,
    })
    print(f"Exported {len(images)} assistant-reviewed negative crops to {BATCH}")


if __name__ == "__main__":
    run()
