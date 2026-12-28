"""Render unmatched development predictions without modifying labels."""

import json
from pathlib import Path

import cv2
import numpy as np

from football_vision.evaluation.ball import (
    _index_ground_truths,
    _index_images,
    _index_predictions,
    _one_to_one_matches,
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tiled-probe-20260914/false-positive-audit"


def main():
    dataset = ROOT / "data/processed/football-ball-reviewed-200-v1/valid"
    coco = json.loads((dataset / "_annotations.coco.json").read_text())
    predictions = json.loads(
        (ROOT / "outputs/tiled-probe-20260914/predictions.coco.json").read_text()
    )
    images = _index_images(coco)
    gt = _index_ground_truths(coco, images)
    indexed = _index_predictions(predictions, images)
    raw_gt = {i: [] for i in images}
    for a in coco["annotations"]:
        raw_gt[a["image_id"]].append(a["bbox"])
    panels = []
    findings = []
    for image_id, item in images.items():
        preds = [p for p in indexed[image_id] if p[1] >= 0.74]
        matched = {p for _, p in _one_to_one_matches(gt[image_id], preds, iou_threshold=0.5)}
        raw = [p for p in predictions if p["image_id"] == image_id and p["score"] >= 0.74]
        for n, p in enumerate(raw):
            if n in matched:
                continue
            frame = cv2.imread(str(dataset / item["file_name"]))
            if frame is None:
                raise ValueError(item["file_name"])
            x, y, w, h = p["bbox"]
            x0 = max(0, int(x + w / 2) - 100)
            y0 = max(0, int(y + h / 2) - 100)
            crop = frame[y0 : y0 + 200, x0 : x0 + 200].copy()
            marked = crop.copy()
            for box, color in [(p["bbox"], (255, 0, 255))] + [
                (b, (0, 255, 0)) for b in raw_gt[image_id]
            ]:
                bx, by, bw, bh = box
                cv2.rectangle(
                    marked,
                    (round(bx - x0), round(by - y0)),
                    (round(bx + bw - x0), round(by + bh - y0)),
                    color,
                    1,
                )
            panel = np.zeros((350, 640, 3), np.uint8)
            for offset, im in [(0, crop), (320, marked)]:
                panel[30:, offset : offset + 320] = cv2.resize(
                    im, (320, 320), interpolation=cv2.INTER_NEAREST
                )
            cv2.putText(
                panel,
                f"image {image_id} score {p['score']:.3f} GT green / predicted purple",
                (5, 20),
                0,
                0.43,
                (255, 255, 255),
                1,
            )
            panels.append(panel)
            findings.append(
                {
                    "image_id": image_id,
                    "prediction": p,
                    "ground_truth": raw_gt[image_id],
                    "visibility": item["ball_visibility"],
                }
            )
    if len(findings) != 14:
        raise ValueError(f"Expected 14 false positives, got {len(findings)}")
    OUT.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(panels), 4):
        chunk = panels[start : start + 4]
        chunk += [np.zeros_like(panels[0])] * (4 - len(chunk))
        cv2.imwrite(
            str(OUT / f"sheet-{start // 4 + 1}.jpg"),
            np.vstack([np.hstack(chunk[:2]), np.hstack(chunk[2:])]),
        )
    (OUT / "cases.json").write_text(json.dumps(findings, indent=2), encoding="utf-8")
    print("Rendered all 14 unmatched predictions")


if __name__ == "__main__":
    main()
