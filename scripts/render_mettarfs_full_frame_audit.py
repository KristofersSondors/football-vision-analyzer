"""Chronological overview of every reviewed Metta/RFS frame for phase screening."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-pending-review-182-v1"
OUTPUT = ROOT / "outputs/training-experiments/mettarfs-reviewed-194-v1/full-frame-audit"


def main() -> None:
    coco = json.loads((BATCH / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
    positives = {item["image_id"] for item in coco["annotations"]}
    images = sorted(coco["images"], key=lambda item: item["file_name"])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for offset in range(0, len(images), 20):
        page = np.full((4 * 185, 5 * 260, 3), 24, dtype=np.uint8)
        for position, image in enumerate(images[offset : offset + 20]):
            pixels = cv2.imread(str(BATCH / "images" / image["file_name"]))
            if pixels is None:
                raise ValueError(f"Missing image: {image['file_name']}")
            pixels = cv2.resize(pixels, (256, 144))
            row, col = divmod(position, 5)
            page[row * 185 : row * 185 + 144, col * 260 : col * 260 + 256] = pixels
            frame = int(Path(image["file_name"]).stem[1:])
            caption = (
                f"#{image['id']} f{frame} {frame/60:.1f}s "
                f"{'BALL' if image['id'] in positives else 'NO BALL'}"
            )
            cv2.putText(
                page,
                caption,
                (col * 260 + 3, row * 185 + 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (230, 230, 230),
                1,
            )
        output = OUTPUT / f"page-{offset//20+1:02d}.jpg"
        if not cv2.imwrite(str(output), page, [cv2.IMWRITE_JPEG_QUALITY, 92]):
            raise RuntimeError(f"Cannot write {output}")
    print(f"Rendered {len(images)} frames into {(len(images)+19)//20} pages")


if __name__ == "__main__":
    main()
