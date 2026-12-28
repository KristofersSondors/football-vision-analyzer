"""Render exact model proposals for visual review of the mined frame batch."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-hard-mining-22-v1"
OUTPUT = ROOT / "outputs/mettarfs-hard-mining-22-v1"


def main() -> None:
    data = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    grouped: dict[int, list[dict]] = {}
    for item in data["annotations"]:
        grouped.setdefault(item["image_id"], []).append(item)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for page_start in range(0, len(data["images"]), 4):
        sheet = np.full((768, 1280, 3), 20, dtype=np.uint8)
        for offset, image in enumerate(data["images"][page_start : page_start + 4]):
            pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
            if pixels is None:
                raise RuntimeError(f"Cannot read {image['file_name']}")
            sx, sy = 640 / pixels.shape[1], 360 / pixels.shape[0]
            tile = cv2.resize(pixels, (640, 360))
            candidates = sorted(grouped.get(image["id"], []), key=lambda item: -item["score"])
            for rank, item in enumerate(candidates, 1):
                x, y, w, h = item["bbox"]
                x1, y1 = round(x * sx), round(y * sy)
                x2, y2 = round((x + w) * sx), round((y + h) * sy)
                color = (0, 255, 255) if rank == 1 else (255, 128, 0)
                cv2.rectangle(tile, (x1, y1), (x2, y2), color, 2)
                cv2.putText(
                    tile,
                    f"{rank}:{item['score']:.2f}",
                    (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            top, left = (offset // 2) * 384, (offset % 2) * 640
            sheet[top : top + 360, left : left + 640] = tile
            cv2.putText(
                sheet,
                f"{image['id']:02d} frame {image['source_frame_index']} {image['mining_reason']}",
                (left + 8, top + 378),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
        target = OUTPUT / f"sheet-{page_start // 4 + 1:02d}.jpg"
        if not cv2.imwrite(str(target), sheet, [cv2.IMWRITE_JPEG_QUALITY, 94]):
            raise RuntimeError(f"Could not write {target}")
        print(target)


if __name__ == "__main__":
    main()
