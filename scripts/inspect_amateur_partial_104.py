"""Visual audit sheets for reviewed, not-yet-trained partial-ball amateur frames."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/annotations/review-1000-20260928"
OUTPUT = ROOT / "outputs/partial-ball-amateur-104-20260929"


def candidates():
    for batch in sorted(SOURCE.glob("amateur-*-visual-v2")):
        if not (batch / "annotations.reviewed.coco.json").is_file():
            continue
        data = json.loads((batch / "annotations.reviewed.coco.json").read_text(encoding="utf-8"))
        annotations = {int(item["image_id"]): item for item in data["annotations"]}
        for image in data["images"]:
            if image.get("ball_visibility") == "visible_partial":
                yield batch, image, annotations[int(image["id"])]


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    records = []
    for batch, image, annotation in candidates():
        pixels = cv2.imread(str(batch / "images" / image["file_name"]))
        if pixels is None:
            raise FileNotFoundError(batch / "images" / image["file_name"])
        x, y, w, h = map(float, annotation["bbox"])
        cx, cy = round(x + w / 2), round(y + h / 2)
        left = max(0, min(pixels.shape[1] - 90, cx - 45))
        top = max(0, min(pixels.shape[0] - 90, cy - 45))
        crop = pixels[top:top + 90, left:left + 90]
        tile = np.zeros((330, 300, 3), dtype=np.uint8)
        tile[30:330] = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(tile,
                      (round((x - left) * 300 / 90), round(30 + (y - top) * 300 / 90)),
                      (round((x + w - left) * 300 / 90), round(30 + (y + h - top) * 300 / 90)),
                      (255, 0, 255), 2)
        label = f"{len(records)+1:03d} {batch.name[-12:]} f{image['source_frame_index']}"
        cv2.putText(tile, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (255, 255, 255), 1)
        tiles.append(tile)
        records.append({
            "number": len(records) + 1,
            "batch": batch.relative_to(ROOT).as_posix(),
            "source_image_id": image["id"],
            "source_frame_index": image["source_frame_index"],
            "source_timestamp_seconds": image["source_timestamp_seconds"],
            "source_file": image["file_name"],
            "bbox": annotation["bbox"],
        })
    for offset in range(0, len(tiles), 20):
        page = tiles[offset:offset + 20]
        page += [np.zeros_like(tiles[0])] * (20 - len(page))
        sheet = np.vstack([np.hstack(page[i:i + 5]) for i in range(0, 20, 5)])
        cv2.imwrite(str(OUTPUT / f"partial-{offset // 20 + 1:02d}.jpg"), sheet)
    (OUTPUT / "selection.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print(f"Rendered {len(records)} reviewed partial-ball samples in {OUTPUT}")


if __name__ == "__main__":
    main()
