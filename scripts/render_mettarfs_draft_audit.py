"""Render full-frame plus enlarged model-box contact sheets for visual auditing."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-new-video-ball-300-20261001"
DEST = ROOT / "outputs/mettarfs-new-video-ball-300-20261001-audit"


def main() -> None:
    if DEST.exists():
        raise FileExistsError("Audit sheets already exist")
    DEST.mkdir(parents=True)
    data = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    drafts = json.loads((BATCH / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    images = {image["id"]: image for image in data["images"]}
    tiles = []
    for image_id in sorted(map(int, drafts)):
        record = images[image_id]
        pixels = cv2.imread(str(BATCH / "images" / record["file_name"]))
        draft = drafts[str(image_id)]
        x, y, width, height = draft["bbox"]
        x1, y1, x2, y2 = round(x), round(y), round(x+width), round(y+height)
        context = pixels.copy()
        cv2.rectangle(context, (x1, y1), (x2, y2), (0, 0, 255), 3)
        context = cv2.resize(context, (320, 180))
        span = max(30, round(5 * max(width, height)))
        cx, cy = round(x + width/2), round(y + height/2)
        crop = pixels[max(0,cy-span):min(pixels.shape[0],cy+span),
                      max(0,cx-span):min(pixels.shape[1],cx+span)]
        crop = cv2.resize(crop, (180, 180), interpolation=cv2.INTER_NEAREST)
        tile = np.hstack([context, crop])
        tile = cv2.copyMakeBorder(tile, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, f"id {image_id} | {draft['confidence']:.2f} | {record['source_timestamp_seconds']:.0f}s",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1)
        tiles.append(tile)
    for start in range(0, len(tiles), 25):
        page = tiles[start:start+25]
        if len(page) < 25:
            page.extend([np.zeros_like(tiles[0]) for _ in range(25-len(page))])
        sheet = np.vstack([np.hstack(page[i:i+5]) for i in range(0, 25, 5)])
        cv2.imwrite(str(DEST / f"drafts-{start//25+1:02d}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Rendered {len(tiles)} drafts into {(len(tiles)+24)//25} sheets")


if __name__ == "__main__":
    main()
