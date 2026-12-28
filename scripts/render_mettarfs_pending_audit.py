"""Show every pending new-video frame with its model suggestions and zoom."""

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "data/annotations/mettarfs-pending-review-182-v1"
DEST = ROOT / "outputs/mettarfs-pending-review-182-audit"


def main() -> None:
    if DEST.exists():
        raise FileExistsError("Audit sheets already exist")
    DEST.mkdir(parents=True)
    source = json.loads((BATCH / "annotations.coco.json").read_text(encoding="utf-8"))
    grouped = {}
    for row in source["annotations"]:
        grouped.setdefault(row["image_id"], []).append(row)
    tiles = []
    for item in source["images"]:
        pixels = cv2.imread(str(BATCH / "images" / item["file_name"]))
        rows = sorted(grouped.get(item["id"], []), key=lambda row: row["score"], reverse=True)
        context = pixels.copy()
        for index, row in enumerate(rows[:2]):
            x, y, w, h = row["bbox"]
            color = (0, 0, 255) if index == 0 else (0, 255, 255)
            cv2.rectangle(context, (round(x),round(y)), (round(x+w),round(y+h)), color, 3)
        context = cv2.resize(context, (400, 225))
        if rows:
            x, y, w, h = rows[0]["bbox"]
            span = max(28, round(4*max(w,h)))
            cx, cy = round(x+w/2), round(y+h/2)
            crop = pixels[max(0,cy-span):min(pixels.shape[0],cy+span),
                          max(0,cx-span):min(pixels.shape[1],cx+span)]
            crop = cv2.resize(crop, (225,225), interpolation=cv2.INTER_NEAREST)
        else:
            crop = np.zeros((225,225,3), dtype=np.uint8)
            cv2.putText(crop,"NO MODEL BOX",(10,110),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1)
        tile = np.hstack([context,crop])
        tile = cv2.copyMakeBorder(tile, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        scores = "/".join(f"{row['score']:.2f}" for row in rows[:2]) if rows else "none"
        cv2.putText(tile, f"ID {item['id']} | {item['source_timestamp_seconds']:.0f}s | {scores}",
                    (8,23),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),1)
        tiles.append(tile)
    for start in range(0,len(tiles),12):
        page = tiles[start:start+12]
        while len(page) < 12:
            page.append(np.zeros_like(tiles[0]))
        sheet = np.vstack([np.hstack(page[i:i+3]) for i in range(0,12,3)])
        cv2.imwrite(str(DEST/f"all-{start//12+1:02d}.jpg"),sheet,[cv2.IMWRITE_JPEG_QUALITY,95])
    print(f"Rendered {len(tiles)} images into {(len(tiles)+11)//12} sheets")


if __name__ == "__main__":
    main()
