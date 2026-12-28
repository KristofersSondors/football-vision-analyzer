"""Render a few exact missed-ball and false-alarm crops from a held-out clip."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def _iou(a: list[float], b: list[float]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    h = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = w * h
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def _render(items, *, image_dir: Path, output: Path) -> None:
    page = np.full((5 * 220, 4 * 220, 3), 20, dtype=np.uint8)
    for position, (image, target, gt, predictions, tag) in enumerate(items[:20]):
        pixels = cv2.imread(str(image_dir / image["file_name"]))
        if pixels is None:
            raise ValueError(f"Cannot read {image['file_name']}")
        x, y, w, h = target
        center_x, center_y = x + w / 2, y + h / 2
        crop_size = max(160, round(max(w, h) * 8))
        crop_size = min(crop_size, min(pixels.shape[:2]))
        left = max(0, min(pixels.shape[1] - crop_size, round(center_x - crop_size / 2)))
        top = max(0, min(pixels.shape[0] - crop_size, round(center_y - crop_size / 2)))
        crop = pixels[top : top + crop_size, left : left + crop_size]
        crop = cv2.resize(crop, (200, 200))
        ratio = 200 / crop_size
        for box, color in [(gt, (0, 255, 255)), *[(p["bbox"], (255, 0, 255)) for p in predictions]]:
            x1 = round((box[0] - left) * ratio)
            y1 = round((box[1] - top) * ratio)
            x2 = round((box[0] + box[2] - left) * ratio)
            y2 = round((box[1] + box[3] - top) * ratio)
            if 0 <= x1 < 200 or 0 <= y1 < 200:
                cv2.rectangle(crop, (x1, y1), (x2, y2), color, 2)
        row, col = divmod(position, 4)
        page[row * 220 : row * 220 + 200, col * 220 : col * 220 + 200] = crop
        caption = f"{tag} {image['file_name'].split('_mp4-')[1][:4]} {len(predictions)}p"
        cv2.putText(
            page,
            caption,
            (col * 220 + 2, row * 220 + 215),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (230, 230, 230),
            1,
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), page, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"Could not write {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output directory already exists")
    coco = json.loads((args.dataset / "valid" / "_annotations.coco.json").read_text())
    images = {
        item["id"]: item for item in coco["images"] if f"{args.clip}_0_mp4-" in item["file_name"]
    }
    ground_truth = {item["image_id"]: item["bbox"] for item in coco["annotations"]}
    predictions = defaultdict(list)
    for item in json.loads(args.predictions.read_text()):
        if item["image_id"] in images and item["score"] >= 0.74:
            predictions[item["image_id"]].append(item)
    missed, false_alarms = [], []
    for image_id, image in sorted(images.items()):
        gt = ground_truth[image_id]
        candidates = predictions[image_id]
        matched = [item for item in candidates if _iou(gt, item["bbox"]) >= 0.5]
        if not matched:
            missed.append((image, gt, gt, candidates, "FN"))
        for item in candidates:
            if item not in matched:
                false_alarms.append((image, item["bbox"], gt, candidates, "FP"))
    spaced = [
        missed[round(index * (len(missed) - 1) / 19)] for index in range(min(20, len(missed)))
    ]
    _render(spaced, image_dir=args.dataset / "valid", output=args.output / "misses.jpg")
    _render(false_alarms, image_dir=args.dataset / "valid", output=args.output / "false-alarms.jpg")
    print(
        json.dumps(
            {
                "clip": args.clip,
                "images": len(images),
                "misses": len(missed),
                "false_alarms": len(false_alarms),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
