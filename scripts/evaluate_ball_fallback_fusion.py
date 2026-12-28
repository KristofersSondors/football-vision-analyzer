"""Evaluate a conservative, one-ball full-frame/tiles fallback on frozen labels.

This is an offline experiment. It combines predictions that were already run
on the same images; it does not train a model or alter the live pipeline.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions


def load_predictions(path: Path) -> list[dict]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list):
        raise TypeError(f"Expected COCO prediction list: {path}")
    return value


def select_fallback(
    full: list[dict],
    tiled: list[dict],
    *,
    full_threshold: float,
    tiled_threshold: float,
    ambiguity_margin: float,
) -> tuple[list[dict], dict[str, int]]:
    """One candidate per image; never treat a proposed box as ground truth."""
    if not 0 < full_threshold < 1 or not 0 < tiled_threshold < 1:
        raise ValueError("Thresholds must lie strictly between zero and one")
    if not 0 <= ambiguity_margin < 1:
        raise ValueError("Ambiguity margin must be in [0, 1)")
    by_full: dict[int, list[dict]] = defaultdict(list)
    by_tiled: dict[int, list[dict]] = defaultdict(list)
    for item in full:
        by_full[item["image_id"]].append(item)
    for item in tiled:
        by_tiled[item["image_id"]].append(item)
    result = []
    counts = {"full": 0, "tiled_fallback": 0, "ambiguous_abstain": 0, "empty": 0}
    for image_id in sorted(by_full.keys() | by_tiled.keys()):
        full_candidates = sorted(by_full[image_id], key=lambda item: -item["score"])
        if full_candidates and full_candidates[0]["score"] >= full_threshold:
            result.append(full_candidates[0])
            counts["full"] += 1
            continue
        tile_candidates = sorted(
            (item for item in by_tiled[image_id] if item["score"] >= tiled_threshold),
            key=lambda item: -item["score"],
        )
        if not tile_candidates:
            counts["empty"] += 1
            continue
        if (
            len(tile_candidates) > 1
            and tile_candidates[0]["score"] - tile_candidates[1]["score"]
            < ambiguity_margin
        ):
            counts["ambiguous_abstain"] += 1
            continue
        result.append(tile_candidates[0])
        counts["tiled_fallback"] += 1
    return result, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--tiled", type=Path, required=True)
    parser.add_argument("--full-threshold", type=float, required=True)
    parser.add_argument("--tiled-threshold", type=float, required=True)
    parser.add_argument("--ambiguity-margin", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coco = json.loads(args.annotations.read_text(encoding="utf-8"))
    predictions, counts = select_fallback(
        load_predictions(args.full),
        load_predictions(args.tiled),
        full_threshold=args.full_threshold,
        tiled_threshold=args.tiled_threshold,
        ambiguity_margin=args.ambiguity_margin,
    )
    metrics = evaluate_ball_predictions(coco, predictions, thresholds=[0.01], iou_threshold=0.5)
    report = {
        "status": "offline_experiment_not_live",
        "inputs": {
            "annotations": str(args.annotations.resolve()),
            "full_predictions": str(args.full.resolve()),
            "tiled_predictions": str(args.tiled.resolve()),
        },
        "policy": {
            "full_threshold": args.full_threshold,
            "tiled_threshold": args.tiled_threshold,
            "ambiguity_margin": args.ambiguity_margin,
            "maximum_balls_per_image": 1,
        },
        "selection_counts": counts,
        "metrics": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    prediction_path = args.output.with_name(args.output.stem + ".predictions.coco.json")
    prediction_path.write_text(json.dumps(predictions, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "counts": counts,
                "tp": metrics["best"]["true_positives"],
                "fp": metrics["best"]["false_positives"],
                "fn": metrics["best"]["false_negatives"],
                "f1": metrics["best"]["f1"],
                "predictions": str(prediction_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
