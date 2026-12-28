"""Contact sheets of tiled fallback choices, with yellow GT and magenta proposals."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def iou(first: list[float], second: list[float]) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    height = max(0, min(ay + ah, by + bh) - max(ay, by))
    intersection = width * height
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--fused", type=Path, required=True)
    parser.add_argument("--full-threshold", type=float, default=0.6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    coco = json.loads((args.dataset / "valid" / "_annotations.coco.json").read_text())
    images = {item["id"]: item for item in coco["images"]}
    ground_truth = defaultdict(list)
    for item in coco["annotations"]:
        ground_truth[item["image_id"]].append(item["bbox"])
    full = defaultdict(list)
    for item in json.loads(args.full.read_text()):
        full[item["image_id"]].append(item)
    fused = json.loads(args.fused.read_text())
    fallback = [
        item
        for item in fused
        if max((candidate["score"] for candidate in full[item["image_id"]]), default=0)
        < args.full_threshold
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"fallback": len(fallback), "matched": 0, "unmatched": 0}
    for offset in range(0, len(fallback), 20):
        page = np.full((5 * 240, 4 * 240, 3), 24, dtype=np.uint8)
        for position, item in enumerate(fallback[offset : offset + 20]):
            image = images[item["image_id"]]
            pixels = cv2.imread(str(args.dataset / "valid" / image["file_name"]))
            if pixels is None:
                raise ValueError(f"Cannot read {image['file_name']}")
            box = item["bbox"]
            cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
            crop_size = min(220, min(pixels.shape[:2]))
            left = max(0, min(pixels.shape[1] - crop_size, round(cx - crop_size / 2)))
            top = max(0, min(pixels.shape[0] - crop_size, round(cy - crop_size / 2)))
            crop = cv2.resize(pixels[top : top + crop_size, left : left + crop_size], (220, 220))
            ratio = 220 / crop_size
            for source_box, color in [
                *[(gt, (0, 255, 255)) for gt in ground_truth[item["image_id"]]],
                (box, (255, 0, 255)),
            ]:
                x, y, w, h = source_box
                cv2.rectangle(
                    crop,
                    (round((x - left) * ratio), round((y - top) * ratio)),
                    (round((x + w - left) * ratio), round((y + h - top) * ratio)),
                    color,
                    2,
                )
            matched = any(iou(box, gt) >= 0.5 for gt in ground_truth[item["image_id"]])
            tag = "TP" if matched else "FP"
            summary["matched" if matched else "unmatched"] += 1
            row, col = divmod(position, 4)
            page[row * 240 : row * 240 + 220, col * 240 : col * 240 + 220] = crop
            cv2.putText(
                page,
                f"{tag} #{item['image_id']} {item['score']:.2f}",
                (col * 240 + 3, row * 240 + 235),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (230, 230, 230),
                1,
            )
        path = args.output / f"fallback-{offset // 20 + 1:02d}.jpg"
        if not cv2.imwrite(str(path), page, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"Cannot write {path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
