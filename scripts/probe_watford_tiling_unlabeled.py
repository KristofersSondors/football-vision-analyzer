"""Compare frozen full/tiled ball outputs on Watford without claiming accuracy."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.detection import class_aware_nms, create_detector
from football_vision.training.integrity import sha256_file
from football_vision.training.review import _write_json_atomic


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/watford-spaced-test-review-250-20260929-v1"
OUT = ROOT / "outputs/watford-spaced-test-review-250-20260929-v1/unlabeled-comparison"
CHECKPOINT = ROOT / "models/checkpoints/rfdetr-small-contact-v1/checkpoint_best_total.pth"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("full", "tiled"), required=True)
    args = parser.parse_args()
    output = OUT / f"{args.mode}-896.json"
    if output.exists():
        raise FileExistsError("Unlabeled prediction already exists; preserve the first run")
    if sha256_file(CHECKPOINT) != "0295f9ff5b46ceb49863a5e5ab647667538eb0478c7bafbce1ec0d53a1adaa2a":
        raise ValueError("Frozen checkpoint changed")
    source = BATCH / "annotations.coco.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    if len(data["images"]) != 250 or data["info"]["annotation_status"] != "unreviewed":
        raise ValueError("Unexpected Watford source or reviewed labels already exist")
    config = load_config(ROOT / "configs/chelsea-trained-ball-validation.json").ball_detector
    config = replace(
        config, checkpoint_path=str(CHECKPOINT), inference_resolution=896,
        threshold=0.74, class_thresholds={0: 0.74}, nms_iou_threshold=0.3,
        tiled_class_ids=[0] if args.mode == "tiled" else [],
        tile_rows=2, tile_columns=2, tile_overlap_ratio=0.2,
    )
    detector = create_detector(config)
    rows = []
    for number, image in enumerate(data["images"], start=1):
        pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
        if pixels is None:
            raise RuntimeError(f"Cannot decode {image['file_name']}")
        detections = detector.detect(
            pixels,
            frame_index=image["source_frame_index"],
            timestamp_seconds=image["source_timestamp_seconds"],
        )
        balls = class_aware_nms([item for item in detections if item.label == "ball"],
                                iou_threshold=0.3)
        rows.append({
            "image_id": image["id"],
            "source_frame_index": image["source_frame_index"],
            "detections": [{
                "bbox": [float(item.bbox.x1), float(item.bbox.y1),
                         float(item.bbox.width), float(item.bbox.height)],
                "score": float(item.confidence),
            } for item in balls],
        })
        if number % 50 == 0:
            print(f"{args.mode}: {number}/250", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(output, {
        "status": "unlabeled_predictions_not_accuracy",
        "mode": args.mode,
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "source_annotations_sha256": sha256_file(source),
        "fixed_confidence": 0.74,
        "resolution": 896,
        "tile_rows": 2, "tile_columns": 2, "tile_overlap_ratio": 0.2,
        "images": rows,
        "warning": "No reviewed Watford labels exist. Detection counts are not TP/FP/recall metrics.",
    })
    print(output)


if __name__ == "__main__":
    main()
