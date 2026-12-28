"""Offline screen for a new-first detector with high-confidence old-model rescue."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions


def _best_by_image(path: Path) -> dict[int, dict]:
    records = json.loads(path.read_text(encoding="utf-8"))
    by_image: dict[int, list[dict]] = defaultdict(list)
    for item in records:
        by_image[item["image_id"]].append(item)
    return {
        image_id: max(items, key=lambda item: item["score"])
        for image_id, items in by_image.items()
    }


def screen(
    annotations: dict,
    new: dict[int, dict],
    old: dict[int, dict],
    *,
    new_threshold: float,
    old_rescue_threshold: float,
) -> dict:
    selected = []
    rescue_images = []
    for image in annotations["images"]:
        image_id = image["id"]
        candidate = new.get(image_id)
        if candidate is not None and candidate["score"] >= new_threshold:
            selected.append(candidate)
            continue
        rescue = old.get(image_id)
        if rescue is not None and rescue["score"] >= old_rescue_threshold:
            selected.append(rescue)
            rescue_images.append(image_id)
    result = evaluate_ball_predictions(
        annotations, selected, thresholds=[0.01], iou_threshold=0.5
    )["best"]
    return {
        "old_rescue_threshold": old_rescue_threshold,
        "true_positives": result["true_positives"],
        "false_positives": result["false_positives"],
        "false_negatives": result["false_negatives"],
        "f1": result["f1"],
        "rescue_images": rescue_images,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--new", type=Path, required=True)
    parser.add_argument("--old", type=Path, required=True)
    parser.add_argument("--new-threshold", type=float, default=0.5)
    parser.add_argument("--old-rescue-thresholds", type=float, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    new = _best_by_image(args.new)
    old = _best_by_image(args.old)
    rows = [
        screen(
            annotations, new, old,
            new_threshold=args.new_threshold,
            old_rescue_threshold=threshold,
        )
        for threshold in args.old_rescue_thresholds
    ]
    report = {
        "status": "offline_diagnostic_not_live",
        "new_threshold": args.new_threshold,
        "inputs": {
            "annotations": str(args.annotations.resolve()),
            "new": str(args.new.resolve()),
            "old": str(args.old.resolve()),
        },
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([{k: v for k, v in row.items() if k != "rescue_images"} for row in rows], indent=2))


if __name__ == "__main__":
    main()
