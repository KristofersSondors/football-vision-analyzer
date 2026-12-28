"""Break down one external holdout evaluation by source clip, never by vendor split."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions

CLIP_PATTERN = re.compile(r"([a-z0-9]{6})_0_mp4-")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.74)
    args = parser.parse_args()
    coco = json.loads((args.dataset / "valid" / "_annotations.coco.json").read_text())
    predictions = json.loads(args.predictions.read_text())
    if isinstance(predictions, dict):
        predictions = predictions["predictions"]
    results = {}
    for clip in sorted(
        {match[1] for image in coco["images"] if (match := CLIP_PATTERN.search(image["file_name"]))}
    ):
        images = [item for item in coco["images"] if f"{clip}_0_mp4-" in item["file_name"]]
        image_ids = {item["id"] for item in images}
        subset = {
            **coco,
            "images": images,
            "annotations": [item for item in coco["annotations"] if item["image_id"] in image_ids],
        }
        subset_predictions = [item for item in predictions if item["image_id"] in image_ids]
        metrics = evaluate_ball_predictions(
            subset, subset_predictions, thresholds=[args.threshold], iou_threshold=0.5
        )
        best = metrics["best"]
        results[clip] = {
            "images": len(images),
            "tp": best["true_positives"],
            "fp": best["false_positives"],
            "fn": best["false_negatives"],
            "f1": best["f1"],
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
