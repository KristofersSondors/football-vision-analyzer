"""Screen an image-derived pitch gate and cross-scale box consensus."""

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from probe_goal_agreement import load, overlap

from football_vision.calibration import DynamicPitchRegionFilter, PitchColorProfile
from football_vision.common.config import FieldFilterConfig
from football_vision.common.schemas import BoundingBox, Detection
from football_vision.evaluation.ball import evaluate_ball_predictions
from football_vision.training.review import _write_json_atomic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/training-experiments/ball-goal-v1"
DATA = ROOT / "outputs/training-experiments/hf-clip-group-v1/external-holdout-dataset/valid"


def main():
    coco = json.loads((DATA / "_annotations.coco.json").read_text())
    primary = load(
        ROOT
        / "outputs/training-experiments/infactory-reviewed-160-v1/external-896-sweep/predictions.coco.json"
    )
    zoom = load(OUT / "focused-external-tiled-896/predictions.coco.json")
    full = load(OUT / "focused-external-1280/predictions.coco.json")
    config = FieldFilterConfig(
        enabled=True,
        strategy="automatic",
        include_uncertain=True,
        hold_last_seconds=0,
        near_touchline_ball_gate_enabled=True,
    )
    groups = defaultdict(list)
    for im in coco["images"]:
        groups[im["file_name"].split("-")[2].split("_")[0]].append(im)
    filters = {}
    for group, images in groups.items():
        histogram = np.zeros(180)
        for im in images[:: max(1, len(images) // 12)]:
            px = cv2.imread(str(DATA / im["file_name"]))
            small = cv2.resize(px, (480, 270))
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            mask = (
                (hsv[:, :, 0] >= 25)
                & (hsv[:, :, 0] <= 95)
                & (hsv[:, :, 1] >= 35)
                & (hsv[:, :, 2] >= 25)
            )
            counts = np.bincount(hsv[:, :, 0][mask], minlength=180).astype(float)
            if counts.sum():
                histogram += counts / counts.sum()
        center = int(np.argmax(np.convolve(histogram, np.ones(9) / 9, mode="same")))
        profile = PitchColorProfile(
            center, max(0, center - 10), min(179, center + 10), 45, 50, 12, 12, 0
        )
        im = images[0]
        filters[group] = DynamicPitchRegionFilter(
            config, profile, width=im["width"], height=im["height"], fps=25
        )
    allowed = {}
    for im in coco["images"]:
        group = im["file_name"].split("-")[2].split("_")[0]
        px = cv2.imread(str(DATA / im["file_name"]))
        candidates = primary[im["id"]] + zoom[im["id"]] + full[im["id"]]
        ds = []
        for idx, p in enumerate(candidates):
            x, y, w, h = p["bbox"]
            ds.append(
                Detection(
                    str(idx), im["id"], 0, "ball", p["score"], BoundingBox(x, y, x + w, y + h)
                )
            )
        filters[group].reset()
        good, _bad = filters[group].partition(ds, frame=px)
        allowed[im["id"]] = {tuple(candidates[int(d.detection_id)]["bbox"]) for d in good}
    _write_json_atomic(
        OUT / "pitch-gate-allowed-boxes.json",
        {str(k): [list(box) for box in sorted(v)] for k, v in allowed.items()},
    )
    rows = []
    for gate_primary in [False, True]:
        for mode in ["mean", "union"]:
            for threshold in [0.6, 0.74]:
                selected = []
                for im in coco["images"]:
                    good = allowed[im["id"]]
                    first = [
                        p
                        for p in primary[im["id"]]
                        if p["score"] >= 0.5 and (not gate_primary or tuple(p["bbox"]) in good)
                    ]
                    if first:
                        selected.extend(first)
                        continue
                    choices = [
                        p
                        for p in zoom[im["id"]]
                        if p["score"] >= threshold and tuple(p["bbox"]) in good
                    ]
                    if not choices:
                        continue
                    candidate = dict(choices[0])
                    supports = [
                        p
                        for p in full[im["id"]]
                        if p["score"] >= 0.05 and overlap(p["bbox"], candidate["bbox"]) >= 0.25
                    ]
                    if not supports:
                        continue
                    support = max(supports, key=lambda p: overlap(p["bbox"], candidate["bbox"]))
                    a, b = candidate["bbox"], support["bbox"]
                    if mode == "mean":
                        candidate["bbox"] = [(x + y) / 2 for x, y in zip(a, b)]
                    else:
                        x, y = min(a[0], b[0]), min(a[1], b[1])
                        right, bottom = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
                        candidate["bbox"] = [x, y, right - x, bottom - y]
                    selected.append(candidate)
                metrics = evaluate_ball_predictions(
                    coco, selected, thresholds=[0.01], iou_threshold=0.5
                )["best"]
                row = {
                    "gate_primary": gate_primary,
                    "box": mode,
                    "zoom_threshold": threshold,
                    "tp": metrics["true_positives"],
                    "fp": metrics["false_positives"],
                    "fn": metrics["false_negatives"],
                }
                rows.append(row)
                _write_json_atomic(
                    OUT / f"field-consensus-{gate_primary}-{mode}-{threshold}.predictions.json",
                    selected,
                )
    _write_json_atomic(
        OUT / "field-consensus-screen.json", {"rows": rows, "development_only": True}
    )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
