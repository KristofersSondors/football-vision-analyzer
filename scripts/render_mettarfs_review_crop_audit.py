"""Render reviewed positive boxes enlarged to catch mislabeled boots/logos."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-pending-review-182-v1"
OUTPUT = ROOT / "outputs/mettarfs-reviewed-179-crop-audit"


def main() -> None:
    data = json.loads((BATCH / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
    images = {item["id"]: item for item in data["images"]}
    annotations = sorted(data["annotations"], key=lambda item: item["image_id"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(annotations), 20):
        page = np.full((5 * 220, 4 * 220, 3), 20, dtype=np.uint8)
        for position, annotation in enumerate(annotations[offset : offset + 20]):
            image = images[annotation["image_id"]]
            pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
            if pixels is None:
                raise RuntimeError(f"Cannot read {image['file_name']}")
            x, y, w, h = annotation["bbox"]
            center_x, center_y = x + w / 2, y + h / 2
            crop_size = max(96, round(max(w, h) * 4))
            left = max(0, min(pixels.shape[1] - crop_size, round(center_x - crop_size / 2)))
            top = max(0, min(pixels.shape[0] - crop_size, round(center_y - crop_size / 2)))
            crop = pixels[top : top + crop_size, left : left + crop_size]
            crop = cv2.resize(crop, (200, 200))
            ratio = 200 / crop_size
            x1, y1 = round((x - left) * ratio), round((y - top) * ratio)
            x2, y2 = round((x + w - left) * ratio), round((y + h - top) * ratio)
            cv2.rectangle(crop, (x1, y1), (x2, y2), (0, 255, 255), 2)
            row, col = divmod(position, 4)
            page[row * 220 : row * 220 + 200, col * 220 : col * 220 + 200] = crop
            caption = (
                f"{image['id']:03d} f{image['source_frame_index']} {image['ball_visibility'][8:]}"
            )
            cv2.putText(
                page,
                caption,
                (col * 220 + 2, row * 220 + 215),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.33,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )
        target = OUTPUT / f"page-{offset // 20 + 1:02d}.jpg"
        if not cv2.imwrite(str(target), page, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise RuntimeError(f"Could not save {target}")
        print(target)


if __name__ == "__main__":
    main()
