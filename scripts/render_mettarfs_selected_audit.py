"""Contact sheets of the prefilled review choices for visual QA."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-pending-review-182-v1"
DEST = ROOT / "outputs/mettarfs-pending-review-182-audit"


def main() -> None:
    source = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    drafts = json.loads((BATCH / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    tiles = []
    for item in source["images"]:
        pixels = cv2.imread(str(BATCH / "images" / item["file_name"]))
        draft = drafts[str(item["id"])]
        context = pixels.copy()
        bbox = draft["bbox"]
        if bbox:
            x, y, w, h = bbox
            cv2.rectangle(context, (round(x), round(y)), (round(x+w), round(y+h)), (0, 255, 0), 3)
            span = max(28, round(4*max(w, h)))
            cx, cy = round(x+w/2), round(y+h/2)
            crop = pixels[max(0,cy-span):min(pixels.shape[0],cy+span),
                          max(0,cx-span):min(pixels.shape[1],cx+span)]
            crop = cv2.resize(crop, (225, 225), interpolation=cv2.INTER_NEAREST)
        else:
            crop = np.zeros((225, 225, 3), dtype=np.uint8)
            cv2.putText(crop, draft["visibility"], (8, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
        tile = np.hstack([cv2.resize(context, (400,225)), crop])
        tile = cv2.copyMakeBorder(tile, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(tile, f"{item['id']} {draft['visibility']} {draft['confidence']:.2f}",
                    (8, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 1)
        tiles.append(tile)
    for start in range(0, len(tiles), 12):
        page = tiles[start:start+12]
        while len(page) < 12:
            page.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(page[i:i+3]) for i in range(0,12,3)])
        cv2.imwrite(str(DEST/f"selected-{start//12+1:02d}.jpg"), sheet,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Rendered {len(tiles)} selected decisions")


if __name__ == "__main__":
    main()
