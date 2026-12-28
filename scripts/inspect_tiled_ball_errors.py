"""Render tiled-detector false positives and missed partial balls for inspection."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/training-experiments/partial-contact-100"
LABELS = BASE / "chelsea-adjudicated-v1/_annotations.coco.json"
PREDICTIONS = BASE / "incumbent-tiled-896/predictions.coco.json"
IMAGES = ROOT / "data/processed/football-ball-partial-contact-100-experiment-v1/valid"
OUT = BASE / "tiled-error-audit"


def iou(first, second):
    ax, ay, aw, ah = map(float, first)
    bx, by, bw, bh = map(float, second)
    area = max(0, min(ax+aw, bx+bw)-max(ax, bx)) * max(0, min(ay+ah, by+bh)-max(ay, by))
    union = aw*ah + bw*bh - area
    return area/union if union > 0 else 0.0


def tile(frame, bbox, label):
    x, y, w, h = map(float, bbox)
    cx, cy = round(x+w/2), round(y+h/2)
    side = 240
    left = max(0, min(frame.shape[1]-side, cx-side//2))
    top = max(0, min(frame.shape[0]-side, cy-side//2))
    crop = frame[top:top+side, left:left+side].copy()
    cv2.rectangle(crop, (round(x-left), round(y-top)),
                  (round(x+w-left), round(y+h-top)), (255, 0, 255), 2)
    cv2.putText(crop, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4)
    cv2.putText(crop, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
    return cv2.resize(crop, (360, 360), interpolation=cv2.INTER_NEAREST)


def main() -> None:
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    predictions = json.loads(PREDICTIONS.read_text(encoding="utf-8"))
    images = {int(row["id"]): row for row in labels["images"]}
    gt = {int(row["image_id"]): row for row in labels["annotations"]}
    records, tiles = [], []
    for prediction in predictions:
        if prediction["score"] < 0.74:
            continue
        image_id = int(prediction["image_id"])
        truth = gt.get(image_id)
        if truth is not None and iou(prediction["bbox"], truth["bbox"]) >= 0.5:
            continue
        record = {"image_id": image_id, "file_name": images[image_id]["file_name"],
                  "score": prediction["score"], "predicted_bbox": prediction["bbox"],
                  "ground_truth_bbox": truth["bbox"] if truth else None,
                  "ground_truth_visibility": images[image_id]["ball_visibility"]}
        records.append(record)
        frame = cv2.imread(str(IMAGES / record["file_name"]))
        if frame is None:
            raise FileNotFoundError(record["file_name"])
        tiles.append(tile(frame, prediction["bbox"], f"FP id{image_id} s{prediction['score']:.2f}"))
    if tiles:
        columns = 3
        tiles += [np.zeros_like(tiles[0])] * ((-len(tiles)) % columns)
        sheet = np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0, len(tiles), columns)])
        OUT.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(OUT / "false-positives.jpg"), sheet):
            raise RuntimeError("Cannot write false-positive contact sheet")
    (OUT / "false-positives.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Rendered {len(records)} candidate false positives")


if __name__ == "__main__":
    main()
