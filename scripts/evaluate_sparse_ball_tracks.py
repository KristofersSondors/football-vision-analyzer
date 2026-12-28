"""Retrospective score of a short video job against reviewed, sampled frames.

This is a diagnostic, not a new independent test when its match has already
been inspected or used to choose settings. No labels are added to training.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def iou_xywh_xyxy(truth: list[float], prediction: dict) -> float:
    x, y, width, height = truth
    left = max(x, prediction["x1"])
    top = max(y, prediction["y1"])
    right = min(x + width, prediction["x2"])
    bottom = min(y + height, prediction["y2"])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    predicted_area = (prediction["x2"] - prediction["x1"]) * (
        prediction["y2"] - prediction["y1"]
    )
    union = width * height + predicted_area - intersection
    return intersection / union if union > 0 else 0.0


def score(
    annotations: dict,
    detections: list[dict],
    *,
    first_frame: int,
    frame_count: int,
    iou_threshold: float = 0.5,
) -> dict:
    if frame_count < 1 or first_frame < 0:
        raise ValueError("Frame range must be nonnegative and nonempty")
    truth = {item["image_id"]: item["bbox"] for item in annotations["annotations"]}
    selected = [
        item for item in annotations["images"]
        if first_frame <= item["source_frame_index"] < first_frame + frame_count
    ]
    if not selected:
        raise ValueError("No reviewed frames in the requested video range")
    by_frame: dict[int, list[dict]] = {}
    for item in detections:
        if item.get("label") == "ball" and item.get("track_id") is not None:
            by_frame.setdefault(item["frame_index"], []).append(item)
    rows = []
    counts: Counter[str] = Counter()
    for image in selected:
        source_frame = image["source_frame_index"]
        clip_frame = source_frame - first_frame
        boxes = by_frame.get(clip_frame, [])
        if len(boxes) > 1:
            raise ValueError(f"More than one tracked ball in frame {clip_frame}")
        actual = truth.get(image["id"])
        predicted = boxes[0]["bbox"] if boxes else None
        overlap = iou_xywh_xyxy(actual, predicted) if actual and predicted else 0.0
        if actual and predicted and overlap >= iou_threshold:
            counts["tp"] += 1
            outcome = "correct"
        elif actual and predicted:
            counts["fp"] += 1
            counts["fn"] += 1
            outcome = "wrong_position"
        elif actual:
            counts["fn"] += 1
            outcome = "missed"
        elif predicted:
            counts["fp"] += 1
            outcome = "false_alarm"
        else:
            outcome = "correct_absence"
        counts[outcome] += 1
        rows.append({
            "source_frame": source_frame,
            "clip_frame": clip_frame,
            "visibility": image["ball_visibility"],
            "outcome": outcome,
            "iou": overlap if actual and predicted else None,
            "truth": actual,
            "prediction": predicted,
        })
    precision = counts["tp"] / (counts["tp"] + counts["fp"]) if counts["tp"] + counts["fp"] else 0.0
    recall = counts["tp"] / (counts["tp"] + counts["fn"]) if counts["tp"] + counts["fn"] else 0.0
    return {
        "reviewed_frames": len(selected),
        "visible_balls": sum(image["id"] in truth for image in selected),
        "true_positives": counts["tp"],
        "false_positives": counts["fp"],
        "false_negatives": counts["fn"],
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "outcomes": {key: counts[key] for key in (
            "correct", "wrong_position", "missed", "false_alarm", "correct_absence"
        )},
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--detections", type=Path, required=True)
    parser.add_argument("--first-frame", type=int, default=0)
    parser.add_argument("--frame-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    detections = [json.loads(line) for line in args.detections.read_text(encoding="utf-8").splitlines()]
    report = score(annotations, detections, first_frame=args.first_frame, frame_count=args.frame_count)
    report["inputs"] = {
        "annotations": str(args.annotations.resolve()),
        "detections": str(args.detections.resolve()),
        "first_frame": args.first_frame,
        "frame_count": args.frame_count,
    }
    report["limitation"] = (
        "Retrospective score on sparse reviewed frames. Frames between samples are not "
        "labelled; this does not measure continuous-track correctness."
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "rows"}, indent=2))


if __name__ == "__main__":
    main()
