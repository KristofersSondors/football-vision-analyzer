"""Render held-out partial-ball validation cases for diagnosis, never training."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads(args.annotations.read_text(encoding="utf-8"))
    predicted = json.loads(args.predictions.read_text(encoding="utf-8"))
    by_image: dict[int, list[dict]] = {}
    for item in predicted:
        by_image.setdefault(int(item["image_id"]), []).append(item)
    ground_truth = {int(item["image_id"]): item for item in data["annotations"]}
    tiles = []
    for item in data["images"]:
        if item.get("ball_visibility") != "visible_partial":
            continue
        image_id = int(item["id"])
        pixels = cv2.imread(str(args.images / item["file_name"]))
        if pixels is None:
            raise FileNotFoundError(args.images / item["file_name"])
        x, y, w, h = map(float, ground_truth[image_id]["bbox"])
        cx, cy = x + w / 2, y + h / 2
        size = 180
        left = max(0, min(pixels.shape[1] - size, round(cx - size / 2)))
        top = max(0, min(pixels.shape[0] - size, round(cy - size / 2)))
        crop = pixels[top : top + size, left : left + size].copy()
        cv2.rectangle(crop, (round(x-left), round(y-top)),
                      (round(x+w-left), round(y+h-top)), (255, 0, 255), 2)
        nearest = None
        for detection in by_image.get(image_id, []):
            px, py, pw, ph = map(float, detection["bbox"])
            distance = math.hypot(px+pw/2-cx, py+ph/2-cy)
            if nearest is None or distance < nearest[0]:
                nearest = (distance, detection)
        nearest_score = 0.0
        if nearest is not None and nearest[0] <= 90:
            px, py, pw, ph = map(float, nearest[1]["bbox"])
            nearest_score = float(nearest[1]["score"])
            cv2.rectangle(crop, (round(px-left), round(py-top)),
                          (round(px+pw-left), round(py+ph-top)), (0, 255, 0), 2)
        tile = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_NEAREST)
        cv2.putText(tile, f"id {image_id} f{item.get('source_frame_index', '?')} s={nearest_score:.2f}",
                    (7, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4)
        cv2.putText(tile, f"id {image_id} f{item.get('source_frame_index', '?')} s={nearest_score:.2f}",
                    (7, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
        tiles.append(tile)
    if not tiles:
        raise ValueError("No partial-ball cases found")
    columns = 4
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * ((-len(tiles)) % columns)
    sheet = np.vstack([np.hstack(tiles[i:i+columns]) for i in range(0, len(tiles), columns)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError(f"Failed to write {args.output}")
    print(f"Rendered {len(ground_truth)} ground truth boxes; {sum(i.get('ball_visibility') == 'visible_partial' for i in data['images'])} partial cases")


if __name__ == "__main__":
    main()
