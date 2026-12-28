"""Bounded player-only detail comparison on existing labelled development footage."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from evaluate_soccertrack_sample import match_boxes

from football_vision.common.config import DetectorConfig
from football_vision.detection import class_aware_nms
from football_vision.detection.rfdetr import RFDETRDetector
from football_vision.pipeline import sha256_file

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/player-tracking/night-detail-probe-v1"
VIDEO = Path("data/local/117092.mp4")
LABELS = ROOT / "data/external/soccertrack-v2/117092-mot/117092.txt"
SOURCE = ROOT / "data/external/soccertrack-v2/117092-mot/import-manifest.json"


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    source = json.loads(SOURCE.read_text())
    if (
        sha256_file(VIDEO) != source["video_sha256"]
        or sha256_file(LABELS) != source["labels_sha256"]
    ):
        raise ValueError("Source/label checksum mismatch")
    settings = DetectorConfig(
        model_size="small",
        inference_resolution=896,
        class_map={1: "player"},
        threshold=0.2,
        class_thresholds={1: 0.2},
        tiled_class_ids=[1],
        tile_rows=2,
        tile_columns=3,
        tile_overlap_ratio=0.15,
        nms_iou_threshold=0.5,
    )
    detector = RFDETRDetector(settings)
    ground_truth = np.loadtxt(LABELS, delimiter=",")
    counts = {
        name: {"matched": 0, "missed": 0, "unmatched_people": 0} for name in ["full896", "tiled896"]
    }
    cap = cv2.VideoCapture(str(VIDEO))
    cache = []
    try:
        for index in range(250):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Missing frame {index}")
            if index % 5:
                continue
            raw = detector.detect(frame, frame_index=index, timestamp_seconds=index / 25)
            variants = {
                "full896": [d for d in raw if "-tile" not in d.detection_id],
                "tiled896": raw,
            }
            gt = ground_truth[ground_truth[:, 0] == index, 2:6].copy()
            gt[:, 2:] += gt[:, :2]
            for name, candidates in variants.items():
                selected = class_aware_nms(candidates, iou_threshold=0.5)
                boxes = [[d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2] for d in selected]
                matches = match_boxes(gt, boxes)
                counts[name]["matched"] += len(matches)
                counts[name]["missed"] += len(gt) - len(matches)
                counts[name]["unmatched_people"] += len(selected) - len(matches)
            cache.append({"frame_index": index, "detections": [d.to_dict() for d in raw]})
            if index % 25 == 0:
                print(f"Detail inference {index}/250", flush=True)
            if index in [0, 125, 245]:
                annotated = frame.copy()
                for d in class_aware_nms(raw, iou_threshold=0.5):
                    b = d.bbox
                    cv2.rectangle(
                        annotated,
                        (round(b.x1), round(b.y1)),
                        (round(b.x2), round(b.y2)),
                        (0, 255, 255),
                        2,
                    )
                cv2.imwrite(str(OUT / f"frame-{index:03}.jpg"), annotated)
    finally:
        cap.release()
    for value in counts.values():
        value["recall"] = value["matched"] / (value["matched"] + value["missed"])
    report = {
        "counts": counts,
        "frames": list(range(0, 250, 5)),
        "detector_config": settings.__dict__ if hasattr(settings, "__dict__") else str(settings),
        "source_sha256": source["video_sha256"],
        "labels_sha256": source["labels_sha256"],
        "limits": "50 correlated development frames, same pretrained weights. "
        "Detector-only, not tracking accuracy. Unmatched people can be officials. "
        "No GT filtering, ball work, fine-tuning or default promotion.",
    }
    (OUT / "raw-cache.json").write_text(json.dumps(cache))
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    main()
