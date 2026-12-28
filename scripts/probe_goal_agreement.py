"""Screen geometric agreement for zoom fallback without using labels for selection."""

import copy
import json
from collections import defaultdict
from pathlib import Path

from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/ball-goal-v1"
DATA = (
    ROOT
    / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid/_annotations.coco.json"
)


def load(path):
    result = defaultdict(list)
    for p in json.loads(path.read_text()):
        result[p["image_id"]].append(p)
    for v in result.values():
        v.sort(key=lambda p: -p["score"])
    return result


def center(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def overlap(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    inter = max(0, right - left) * max(0, bottom - top)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter) if inter else 0


def main():
    primary = load(
        ROOT
        / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
    )
    zoom = load(OUT / "focused-external-tiled-896/predictions.coco.json")
    full = load(OUT / "focused-external-1280/predictions.coco.json")
    coco = json.loads(DATA.read_text())
    results = []
    for threshold in [0.6, 0.7, 0.74]:
        for confirmation in [0.05, 0.1, 0.2]:
            for fuse in [False, True]:
                selected = []
                for im in coco["images"]:
                    first = [p for p in primary[im["id"]] if p["score"] >= 0.5]
                    if first:
                        selected.extend(first)
                        continue
                    choices = [p for p in zoom[im["id"]] if p["score"] >= threshold]
                    if not choices:
                        continue
                    candidate = choices[0]
                    supports = [
                        p
                        for p in full[im["id"]]
                        if p["score"] >= confirmation
                        and overlap(p["bbox"], candidate["bbox"]) >= 0.25
                    ]
                    if not supports:
                        continue
                    candidate = copy.deepcopy(candidate)
                    if fuse:
                        supporting = max(
                            supports, key=lambda p: overlap(p["bbox"], candidate["bbox"])
                        )
                        candidate["bbox"] = [
                            (a + b) / 2 for a, b in zip(candidate["bbox"], supporting["bbox"])
                        ]
                    selected.append(candidate)
                metrics = evaluate_ball_predictions(
                    coco, selected, thresholds=[0.01], iou_threshold=0.5
                )["best"]
                row = {
                    "zoom_threshold": threshold,
                    "confirmation": confirmation,
                    "fuse": fuse,
                    "tp": metrics["true_positives"],
                    "fp": metrics["false_positives"],
                    "fn": metrics["false_negatives"],
                    "recall": metrics["recall"],
                }
                results.append(row)
                if row["tp"] >= 129 and row["fp"] <= 9:
                    _write_json_atomic(
                        OUT / f"agreement-{threshold}-{confirmation}-{fuse}.predictions.json",
                        selected,
                    )
    _write_json_atomic(
        OUT / "agreement-screen.json",
        {"rows": results, "development_only": True, "baseline_tp": 116, "baseline_fp": 9},
    )
    print(json.dumps(results, indent=2))
    # Failure audit for the simpler primary + 0.74 zoom policy.
    labels = {a["image_id"]: a["bbox"] for a in coco["annotations"]}
    wrong = []
    for im in coco["images"]:
        if any(p["score"] >= 0.5 for p in primary[im["id"]]):
            continue
        fallback = [p for p in zoom[im["id"]] if p["score"] >= 0.74]
        if fallback and overlap(fallback[0]["bbox"], labels[im["id"]]) < 0.5:
            wrong.append({"image": im, "prediction": fallback[0], "truth": labels[im["id"]]})
    _write_json_atomic(OUT / "zoom-wrong-object-audit.json", {"frames": wrong})


if __name__ == "__main__":
    main()
