"""Create 250 test-only Watford frames spread across the full 60-second clip."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2

from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data/samples/watford-v-spurs-highview-24m23s-60s.mp4"
ORIGINAL = ROOT / "data/annotations/ball-v1-test-watford"
DEST = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"


def main() -> None:
    if DEST.exists():
        raise FileExistsError("Spaced Watford review already exists; do not overwrite it")
    source = json.loads((ORIGINAL / "annotations.coco.json").read_text(encoding="utf-8"))
    source_hash = source["info"]["source_sha256"]
    if sha256_file(VIDEO) != source_hash:
        raise ValueError("Watford source clip changed")
    capture = cv2.VideoCapture(str(VIDEO))
    if not capture.isOpened():
        raise FileNotFoundError(VIDEO)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if (width, height) != (1920, 1080) or fps <= 0 or total < 1400:
        raise ValueError("Unexpected Watford clip properties")
    indices = [round(i * (total - 1) / 249) for i in range(250)]
    if len(set(indices)) != 250:
        raise ValueError("Frame sample contains duplicates")
    DEST.mkdir()
    (DEST / "images").mkdir()
    images = []
    wanted = set(indices)
    frame_index = 0
    try:
        while True:
            okay, frame = capture.read()
            if not okay:
                break
            if frame_index in wanted:
                image_id = len(images) + 1
                filename = f"watford-f{frame_index:06d}.jpg"
                if not cv2.imwrite(str(DEST / "images" / filename), frame,
                                   [cv2.IMWRITE_JPEG_QUALITY, 94]):
                    raise RuntimeError(f"Could not write {filename}")
                images.append({
                    "id": image_id,
                    "file_name": filename,
                    "width": width,
                    "height": height,
                    "source_frame_index": frame_index,
                    "source_timestamp_seconds": frame_index / fps,
                    "ball_visibility": "unreviewed",
                    "source_sha256": source_hash,
                    "parent_source_sha256": json.loads(
                        (ORIGINAL / "parent-source-provenance.json").read_text(encoding="utf-8")
                    )["parent_source_sha256"],
                    "source_match_id": "watford-v-tottenham-hotspur",
                    "intended_split": "test",
                })
            frame_index += 1
    finally:
        capture.release()
    if len(images) != 250 or {item["source_frame_index"] for item in images} != wanted:
        raise RuntimeError("Video did not yield every sampled Watford frame")
    _write_json_atomic(DEST / "annotations.coco.json", {
        "info": {
            "description": "Watford one-time test review, evenly spaced across one minute",
            "annotation_status": "unreviewed",
            "annotation_task": "ball",
            "source_sha256": source_hash,
            "source_match_id": "watford-v-tottenham-hotspur",
            "intended_split": "test",
            "training_admitted": False,
            "source_video": str(VIDEO),
            "sampling_policy": "250 evenly spaced frames across all 60 seconds; frame positions frozen before model suggestions",
        },
        "images": images,
        "annotations": [],
        "categories": source["categories"],
    })
    shutil.copyfile(ORIGINAL / "parent-source-provenance.json",
                    DEST / "parent-source-provenance.json")
    _write_json_atomic(DEST / "sampling-manifest.json", {
        "source_video_sha256": source_hash,
        "frames": 250,
        "source_frame_indices": indices,
        "source_duration_seconds": total / fps,
        "training_admitted": False,
        "original_first_10s_test_labels_used": False,
    })
    print(json.dumps({"frames": 250, "first": indices[0], "last": indices[-1],
                      "duration": total / fps, "batch": str(DEST)}))


if __name__ == "__main__":
    main()
