"""Measure training-fit on three matches and audited boot locations; never a test score.

The positive crops are deliberately the same pixels for every checkpoint. This
diagnostic measures whether new examples were learned, NOT unseen-video accuracy.
Boot locations are old assistant-reviewed proposals, not precise human boxes.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import cv2

from football_vision.common.config import load_config
from football_vision.detection import create_detector
from football_vision.training.integrity import _verify_review_export, sha256_file

ROOT = Path(__file__).resolve().parents[1]
BATCH_ROOT = ROOT / "data/annotations/multimatch-hard-crops-v2"
BOOT_ROOT = ROOT / "outputs/preprocessing-experiments/actual-boot-human-crops-v1"


def iou_xyxy(first, second):
    intersection = max(0, min(first[2], second[2]) - max(first[0], second[0])) * max(
        0, min(first[3], second[3]) - max(first[1], second[1])
    )
    union = (
        (first[2] - first[0]) * (first[3] - first[1])
        + (second[2] - second[0]) * (second[3] - second[1])
        - intersection
    )
    return intersection / union if union > 0 else 0.0


def observe(detector, path, frame, target, overlap):
    pixels = cv2.imread(str(path))
    if pixels is None:
        raise ValueError(f"Cannot decode {path}")
    detections = detector.detect(pixels, frame_index=frame, timestamp_seconds=0)
    matches = [
        d.confidence
        for d in detections
        if d.label == "ball"
        and iou_xyxy([d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2], target) >= overlap
    ]
    return {
        "score": max(matches, default=None),
        "pixel_file_sha256": sha256_file(path),
        "target_xyxy": target,
    }


def run(checkpoint, output):
    if output.exists():
        raise ValueError("Refusing to overwrite a diagnostic report")
    config_path = ROOT / "configs/chelsea-trained-ball-v3-validation.json"
    config = load_config(config_path).ball_detector
    if config is None:
        raise ValueError("Ball detector is missing")
    detector = create_detector(
        replace(
            config,
            checkpoint_path=str(checkpoint.resolve()),
            inference_resolution=896,
            tiled_class_ids=[],
            threshold=0.15,
            class_thresholds={0: 0.15},
        )
    )
    report = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_sha256": sha256_file(checkpoint),
        "script_sha256": sha256_file(Path(__file__)),
        "config_sha256": sha256_file(config_path),
        "protocol": {
            "resolution": 896,
            "confidence_floor": 0.15,
            "positive_iou": 0.5,
            "boot_proposal_iou": 0.3,
            "score_thresholds": [0.3, 0.74],
        },
        "limitations": "Training-fit only. Two correlated crop scales per frame. Positive crops do not exhaustively label every possible ball. Boot proposals are assistant-reviewed identity diagnostics, not exact human ball labels. No test footage or deployment.",
        "matches": {},
        "boot_locations": [],
    }
    for name in (
        "soccertrack-ball-boot-assisted-v1",
        "ball-v1-train-amateur",
        "ball-v3-train-france-usa",
    ):
        batch = BATCH_ROOT / name
        labels = batch / "annotations.reviewed.coco.json"
        _verify_review_export(labels)
        data = json.loads(labels.read_text(encoding="utf-8"))
        boxes = {a["image_id"]: a["bbox"] for a in data["annotations"]}
        rows = []
        for item in data["images"]:
            x, y, w, h = boxes[item["id"]]
            result = observe(
                detector,
                batch / "images" / item["file_name"],
                item["source_frame_index"],
                [x, y, x + w, y + h],
                0.5,
            )
            rows.append({"frame": item["source_frame_index"], "image": item["file_name"], **result})
        report["matches"][name] = {
            "labels_sha256": sha256_file(labels),
            "crops": len(rows),
            "matched_at_threshold": {
                str(t): sum(r["score"] is not None and r["score"] >= t for r in rows)
                for t in (0.3, 0.74)
            },
            "rows": rows,
        }
        print(name, report["matches"][name]["matched_at_threshold"], flush=True)
    boot_report_path = BOOT_ROOT / "comparison.json"
    old_report = json.loads(boot_report_path.read_text(encoding="utf-8"))
    sequence_root = ROOT / "data/derived/soccertrack-selected-candidate-sequences-v2"
    if sha256_file(sequence_root / "candidate-review.json") != old_report["review_sha256"]:
        raise ValueError("Audited boot-location review changed")
    sequence_path = sequence_root / "manifest.json"
    sequences = json.loads(sequence_path.read_text(encoding="utf-8"))
    proposals = {s["candidate"]["frame_index"]: s["candidate"] for s in sequences["sequences"]}
    report["boot_review_sha256"] = old_report["review_sha256"]
    report["boot_reference_report_sha256"] = sha256_file(boot_report_path)
    for row in old_report["results"]:
        if row["identity"] != "boot":
            continue
        frame = row["frame"]
        box = proposals[frame]["bbox"]
        x, y, _, _ = row["tile_xyxy"]
        target = [box["x1"] - x, box["y1"] - y, box["x2"] - x, box["y2"] - y]
        result = observe(
            detector, BOOT_ROOT / f"frame-{frame}-original-window.png", frame, target, 0.3
        )
        report["boot_locations"].append({"frame": frame, **result})
    report["boot_hits_at_threshold"] = {
        str(t): sum(r["score"] is not None and r["score"] >= t for r in report["boot_locations"])
        for t in (0.3, 0.74)
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print("boot hits", report["boot_hits_at_threshold"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.checkpoint, args.output)
