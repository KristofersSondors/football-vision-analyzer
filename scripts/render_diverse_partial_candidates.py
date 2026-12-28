"""Render contact sheets for visual screening of the 50 unreviewed drafts."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/diverse-partial-review-50-20260929-v2"
OUT = ROOT / "outputs/diverse-partial-review-50-20260929-v2"


def main() -> None:
    data = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    drafts = json.loads((BATCH / "review-drafts.json").read_text(encoding="utf-8"))["drafts"]
    tiles = []
    for image in data["images"]:
        frame = cv2.imread(str(BATCH / "images" / image["file_name"]))
        if frame is None:
            raise FileNotFoundError(image["file_name"])
        x, y, w, h = map(float, drafts[str(image["id"])]["bbox"])
        cx, cy = round(x+w/2), round(y+h/2)
        side = 120
        left = max(0, min(frame.shape[1]-side, cx-side//2))
        top = max(0, min(frame.shape[0]-side, cy-side//2))
        crop = frame[top:top+side, left:left+side]
        tile = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile, (round((x-left)*2.5), round((y-top)*2.5)),
                      (round((x+w-left)*2.5), round((y+h-top)*2.5)), (255, 0, 255), 2)
        cv2.putText(tile, f"{image['id']:02d} {image['source_match_id'][:7]} f{image['source_frame_index']}",
                    (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .52, (0, 0, 0), 3)
        cv2.putText(tile, f"{image['id']:02d} {image['source_match_id'][:7]} f{image['source_frame_index']}",
                    (5, 22), cv2.FONT_HERSHEY_SIMPLEX, .52, (255, 255, 255), 1)
        tiles.append(tile)
    for offset in range(0, len(tiles), 20):
        page = tiles[offset:offset+20]
        page += [np.zeros_like(tiles[0])] * (20-len(page))
        sheet = np.vstack([np.hstack(page[row:row+5]) for row in range(0, 20, 5)])
        path = OUT / f"contact-{offset//20+1:02d}.jpg"
        if not cv2.imwrite(str(path), sheet):
            raise RuntimeError(f"Cannot write {path}")
    print(f"Rendered {len(tiles)} drafts across {(len(tiles)+19)//20} sheets")


if __name__ == "__main__":
    main()
