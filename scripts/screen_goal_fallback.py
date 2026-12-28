"""Development screen for high-confidence secondary recovery from cached inference."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
BASE = (
    ROOT
    / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
)
RESCUE = (
    ROOT / "outputs/training-experiments/ball-goal-v1/focused-external-1280/predictions.coco.json"
)
LABELS = (
    ROOT
    / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid/_annotations.coco.json"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--secondary", type=Path, default=RESCUE)
    parser.add_argument(
        "--output", type=Path, default=RESCUE.parent.parent / "fallback-screen.json"
    )
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.55, 0.6, 0.65, 0.7, 0.74])
    args = parser.parse_args()
    primary = defaultdict(list)
    secondary = defaultdict(list)
    for p in json.loads(BASE.read_text()):
        primary[p["image_id"]].append(p)
    for p in json.loads(args.secondary.read_text()):
        secondary[p["image_id"]].append(p)
    coco = json.loads(LABELS.read_text())
    rows = []
    for minimum in args.thresholds:
        selected = []
        rescued = []
        for im in coco["images"]:
            first = sorted(
                [p for p in primary[im["id"]] if p["score"] >= 0.5], key=lambda p: -p["score"]
            )
            if first:
                selected.extend(first)
                continue
            fallback = sorted(
                [p for p in secondary[im["id"]] if p["score"] >= minimum], key=lambda p: -p["score"]
            )
            if fallback:
                selected.append(fallback[0])
                rescued.append(im["id"])
        metrics = evaluate_ball_predictions(coco, selected, thresholds=[0.5], iou_threshold=0.5)[
            "best"
        ]
        rows.append({"secondary_threshold": minimum, "score": metrics, "rescued": rescued})
    _write_json_atomic(
        args.output, {"rows": rows, "primary_threshold": 0.5, "development_only": True}
    )
    print(
        json.dumps(
            [
                {
                    "threshold": r["secondary_threshold"],
                    "tp": r["score"]["true_positives"],
                    "fp": r["score"]["false_positives"],
                    "fn": r["score"]["false_negatives"],
                }
                for r in rows
            ],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
